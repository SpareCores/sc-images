"""Fetcher loop against a temp models dir; the network functions are mocked."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))
import fetcher  # noqa: E402

fetcher_download_real = fetcher.download
fetcher_size_real = fetcher.artifact_size
URL = {"id": "tiny", "url": "https://example.com/x/tiny.gguf"}
HF = {"id": "smol", "hf": "org/Smol"}


def entry(seq: int, holder: str, artifact: dict) -> dict:
    return {"seq": seq, "holder": holder, "artifact": artifact}


class FetcherTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.models = Path(tmp.name)
        self.fetch_dir = self.models / ".fetch"
        self.queue_dir = self.fetch_dir / "queue"
        self.queue_dir.mkdir(parents=True)
        self.downloads: list[str] = []
        self.free = 100 * fetcher.GIB
        patches = [
            mock.patch.object(fetcher, "download", self.fake_download),
            mock.patch.object(fetcher, "artifact_size", return_value=100),
            mock.patch.object(fetcher.time, "sleep"),
            mock.patch.object(fetcher.shutil, "disk_usage", lambda path: mock.Mock(free=self.free)),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def fake_download(self, artifact: dict, models_dir: Path) -> None:
        self.downloads.append(artifact["id"])
        target = fetcher.artifact_files(artifact, models_dir)[0]
        if "hf" in artifact:
            (target / "blobs").mkdir(parents=True)
            (target / "blobs" / "abc").write_bytes(b"x" * 10)
        else:
            target.write_bytes(b"x" * 10)

    def seed(self, *entries: dict) -> None:
        fetcher.seed_queue(self.queue_dir, list(entries))

    def ready(self, id: str) -> dict:
        return json.loads((self.fetch_dir / f"{id}.ready").read_text())

    def test_holder_may_contain_hyphens(self) -> None:
        self.seed(entry(999999, "vllm-setup-benchmark-vllm-cpu", HF))
        queue = fetcher.read_queue(self.queue_dir)
        self.assertEqual([id for id, _, _ in queue], ["smol"])
        self.assertEqual(list(fetcher.released_ids(self.fetch_dir, queue)), [])
        (self.fetch_dir / "smol--vllm-setup-benchmark-vllm-cpu.release").touch()
        self.assertEqual(list(fetcher.released_ids(self.fetch_dir, queue)), ["smol"])

    def test_seed_writes_queue_files_named_by_seq_id_holder(self) -> None:
        self.seed(entry(1, "llm__a", URL), entry(2, "llm__b", URL))
        names = sorted(p.name for p in self.queue_dir.iterdir())
        self.assertEqual(names, ["000001-tiny--llm__a.json", "000002-tiny--llm__b.json"])

    def test_seed_keeps_existing_files(self) -> None:
        self.seed(entry(1, "llm__a", URL))
        path = self.queue_dir / "000001-tiny--llm__a.json"
        path.write_text(json.dumps(entry(1, "llm__a", {"id": "tiny", "url": "https://changed/"})))
        self.seed(entry(1, "llm__a", URL))
        self.assertIn("changed", path.read_text())

    def test_downloads_in_name_order_once_per_id(self) -> None:
        self.seed(entry(2, "vllm__s", HF), entry(1, "llm__a", URL), entry(3, "llm__b", URL))
        while fetcher.run_once(self.models):
            pass
        self.assertEqual(self.downloads, ["tiny", "smol"])
        self.assertEqual(self.ready("tiny")["bytes"], 10)
        self.assertEqual(self.ready("tiny")["path"], str(self.models / "tiny.gguf"))
        self.assertEqual(self.ready("smol")["path"], str(self.models / "models--org--Smol"))

    def test_late_queue_file_is_picked_up_after_re_listing(self) -> None:
        self.seed(entry(1, "llm__a", URL))
        fetcher.run_once(self.models)
        self.seed(entry(999999, "vllm__s", HF))
        fetcher.run_once(self.models)
        self.assertEqual(self.downloads, ["tiny", "smol"])

    def test_ready_artifact_is_not_downloaded_again(self) -> None:
        self.seed(entry(1, "llm__a", URL))
        fetcher.run_once(self.models)
        self.seed(entry(2, "llm__b", URL))
        self.assertFalse(fetcher.run_once(self.models))
        self.assertEqual(self.downloads, ["tiny"])

    def test_failed_download_retries_three_times_then_writes_marker(self) -> None:
        self.seed(entry(1, "llm__a", URL))
        (self.models / "tiny.gguf.part").write_bytes(b"partial")
        with mock.patch.object(fetcher, "download", side_effect=OSError("boom")) as download:
            fetcher.run_once(self.models)
        self.assertEqual(download.call_count, 3)
        failed = json.loads((self.fetch_dir / "tiny.failed").read_text())
        self.assertEqual(failed, {"id": "tiny", "error": "boom"})
        self.assertFalse((self.models / "tiny.gguf.part").exists())
        self.assertFalse((self.fetch_dir / "tiny.ready").exists())

    def test_releases_are_processed_while_a_download_backs_off(self) -> None:
        self.seed(entry(1, "llm__a", URL))
        fetcher.run_once(self.models)
        self.seed(entry(2, "llm__b", {"id": "bad", "url": "https://example.com/x/bad.gguf"}))
        (self.fetch_dir / "tiny--llm__a.release").touch()
        deleted_during_backoff = []
        fetcher.time.sleep.side_effect = lambda seconds: deleted_during_backoff.append(
            not (self.models / "tiny.gguf").exists()
        )
        with mock.patch.object(fetcher, "download", side_effect=OSError("404")):
            fetcher.run_once(self.models)
        self.assertTrue(deleted_during_backoff[0])
        self.assertTrue((self.fetch_dir / "bad.failed").exists())

    def test_artifact_released_during_a_retry_wait_is_not_downloaded_again(self) -> None:
        self.seed(entry(1, "llm__a", URL))
        fetcher.time.sleep.side_effect = lambda seconds: (self.fetch_dir / "tiny--llm__a.release").touch()
        with mock.patch.object(fetcher, "download", side_effect=OSError("flaky")) as download:
            fetcher.run_once(self.models)
        self.assertEqual(download.call_count, 1)
        self.assertFalse((self.fetch_dir / "tiny.ready").exists())
        self.assertFalse((self.fetch_dir / "tiny.failed").exists())

    def test_download_succeeding_on_a_retry_is_ready(self) -> None:
        self.seed(entry(1, "llm__a", URL))
        calls = [OSError("flaky"), OSError("flaky"), None]

        def flaky(artifact: dict, models_dir: Path) -> None:
            outcome = calls.pop(0)
            if outcome:
                raise outcome
            self.fake_download(artifact, models_dir)

        with mock.patch.object(fetcher, "download", flaky):
            fetcher.run_once(self.models)
        self.assertTrue((self.fetch_dir / "tiny.ready").exists())

    def test_released_artifact_is_a_tombstone_and_is_not_fetched_again(self) -> None:
        self.seed(entry(1, "llm__a", URL), entry(2, "llm__b", URL))
        fetcher.run_once(self.models)
        (self.fetch_dir / "tiny--llm__a.release").touch()
        fetcher.run_once(self.models)
        self.assertTrue((self.models / "tiny.gguf").exists())
        (self.fetch_dir / "tiny--llm__b.release").touch()
        fetcher.run_once(self.models)
        self.assertFalse((self.models / "tiny.gguf").exists())
        self.assertFalse((self.fetch_dir / "tiny.ready").exists())
        self.assertEqual(len(list(self.queue_dir.iterdir())), 2)
        self.assertFalse(fetcher.run_once(self.models))  # restart-like loop: nothing to download
        self.assertEqual(self.downloads, ["tiny"])

    def test_unreleased_late_holder_after_release_downloads_again(self) -> None:
        self.seed(entry(1, "llm__a", URL))
        fetcher.run_once(self.models)
        (self.fetch_dir / "tiny--llm__a.release").touch()
        fetcher.run_once(self.models)
        self.seed(entry(999999, "llm__b", URL))
        fetcher.run_once(self.models)
        self.assertEqual(self.downloads, ["tiny", "tiny"])

    def test_hf_cache_folder_is_deleted_on_release(self) -> None:
        self.seed(entry(1, "vllm__s", HF))
        fetcher.run_once(self.models)
        (self.fetch_dir / "smol--vllm__s.release").touch()
        fetcher.run_once(self.models)
        self.assertFalse((self.models / "models--org--Smol").exists())

    def test_waits_when_releases_can_free_enough_space(self) -> None:
        self.seed(entry(1, "llm__a", URL), entry(2, "vllm__s", HF))
        fetcher.run_once(self.models)
        write = {"id": "tiny", "path": str(self.models / "tiny.gguf"), "bytes": 50 * fetcher.GIB}
        (self.fetch_dir / "tiny.ready").write_text(json.dumps(write))
        self.free = 10 * fetcher.GIB  # 100 bytes plus the 20 GiB headroom do not fit now, but fit after a release
        self.assertFalse(fetcher.run_once(self.models))
        self.assertEqual(self.downloads, ["tiny"])
        self.assertFalse((self.fetch_dir / "smol.failed").exists())
        self.free = 100 * fetcher.GIB
        self.assertTrue(fetcher.run_once(self.models))
        self.assertEqual(self.downloads, ["tiny", "smol"])

    def test_never_fitting_artifact_fails_and_the_next_one_goes_on(self) -> None:
        self.seed(entry(1, "vllm__s", HF), entry(2, "llm__a", URL))
        self.free = 10 * fetcher.GIB
        with mock.patch.object(fetcher, "artifact_size", side_effect=[10**12, 100]):
            self.assertTrue(fetcher.run_once(self.models))
        failed = json.loads((self.fetch_dir / "smol.failed").read_text())
        self.assertEqual(failed["error"], "insufficient disk")
        self.assertEqual(self.downloads, [])

    def test_needed_bytes_is_size_plus_ten_percent_plus_20_gib(self) -> None:
        self.assertEqual(fetcher.needed_bytes(10 * fetcher.GIB), int(11 * fetcher.GIB) + 20 * fetcher.GIB)
        self.assertEqual(fetcher.needed_bytes(None), 20 * fetcher.GIB)

    def test_url_with_query_or_fragment_fails(self) -> None:
        for url in ("https://example.com/m.gguf?download=true", "https://example.com/m.gguf#x"):
            self.seed(entry(1, "llm__a", {"id": "bad", "url": url}))
            fetcher.run_once(self.models)
            self.assertIn("query string", json.loads((self.fetch_dir / "bad.failed").read_text())["error"])
            (self.fetch_dir / "bad.failed").unlink()
        self.assertEqual(self.downloads, [])

    def test_url_target_is_the_last_path_segment(self) -> None:
        target = fetcher.artifact_files({"id": "x", "url": "https://h/a/b/model.Q4.gguf"}, self.models)[0]
        self.assertEqual(target, self.models / "model.Q4.gguf")

    def test_hf_resolve_url_is_parsed(self) -> None:
        url = "https://huggingface.co/org/repo/resolve/abc123/sub/dir/m.Q4.gguf"
        match = fetcher.HF_RESOLVE_URL.match(url)
        self.assertEqual((match["repo"], match["revision"], match["file"]), ("org/repo", "abc123", "sub/dir/m.Q4.gguf"))

    def test_other_urls_are_not_hf_resolve_urls(self) -> None:
        for url in (
            "https://example.com/org/repo/resolve/main/m.gguf",
            "https://huggingface.co/org/repo/blob/main/m.gguf",
            "https://huggingface.co/org/repo/resolve/main",
            "http://huggingface.co/org/repo/resolve/main/m.gguf",
        ):
            self.assertIsNone(fetcher.HF_RESOLVE_URL.match(url), url)

    def test_hf_resolve_url_downloads_with_hf_and_renames_to_the_target(self) -> None:
        artifact = {"id": "g", "url": "https://huggingface.co/org/repo/resolve/abc/sub/m.gguf"}
        target, _, tmp = fetcher.artifact_files(artifact, self.models)

        def fake_hf(cmd: list[str], **kwargs: object) -> None:
            (tmp / "sub").mkdir(parents=True)
            (tmp / "sub" / "m.gguf").write_bytes(b"x" * 7)
            (tmp / ".xet").mkdir()

        with mock.patch.object(fetcher, "download", fetcher_download_real):
            with mock.patch.object(fetcher.subprocess, "run", side_effect=fake_hf) as run, mock.patch.object(
                fetcher.urllib.request, "urlopen"
            ) as urlopen:
                fetcher.download(artifact, self.models)
        urlopen.assert_not_called()
        cmd, env = run.call_args.args[0], run.call_args.kwargs["env"]
        self.assertEqual(cmd, ["hf", "download", "org/repo", "sub/m.gguf", "--revision", "abc", "--local-dir", str(tmp)])
        self.assertEqual(env["HF_XET_CACHE"], str(tmp / ".xet"))
        self.assertEqual(target.read_bytes(), b"x" * 7)
        self.assertFalse(tmp.exists())

    def test_hf_url_with_slash_revision_uses_urllib(self) -> None:
        url = "https://huggingface.co/org/repo/resolve/refs/pr/3/m.gguf"
        self.assertIsNone(fetcher.HF_RESOLVE_URL.match(url))

    def test_hf_url_is_unquoted_for_hf_but_the_target_keeps_its_name(self) -> None:
        artifact = {"id": "g", "url": "https://huggingface.co/org/repo/resolve/abc/a%2Bb.gguf"}
        target, _, tmp = fetcher.artifact_files(artifact, self.models)
        self.assertEqual(target.name, "a%2Bb.gguf")

        def fake_hf(cmd: list[str], **kwargs: object) -> None:
            tmp.mkdir()
            (tmp / "a+b.gguf").write_bytes(b"x")

        with mock.patch.object(fetcher, "download", fetcher_download_real):
            with mock.patch.object(fetcher.subprocess, "run", side_effect=fake_hf) as run:
                fetcher.download(artifact, self.models)
        self.assertEqual(run.call_args.args[0][3], "a+b.gguf")
        self.assertEqual(run.call_args.kwargs["timeout"], fetcher.HF_DOWNLOAD_TIMEOUT_SEC)
        self.assertTrue(target.exists())

    def test_size_head_of_hf_url_sends_the_token_and_never_logs_it(self) -> None:
        hf = {"id": "g", "url": "https://huggingface.co/org/repo/resolve/abc/m.gguf"}
        other = {"id": "o", "url": "https://example.com/m.gguf"}
        resp = mock.MagicMock()
        resp.__enter__.return_value.headers = {"Content-Length": "5"}
        with mock.patch.dict(fetcher.os.environ, {"HF_TOKEN": "hf_secret"}):
            with mock.patch.object(fetcher.urllib.request, "urlopen", return_value=resp) as urlopen:
                self.assertEqual(fetcher_size_real(hf), 5)
                self.assertEqual(urlopen.call_args.args[0].get_header("Authorization"), "Bearer hf_secret")
                fetcher_size_real(other)
                self.assertIsNone(urlopen.call_args.args[0].get_header("Authorization"))
            with mock.patch.object(fetcher.urllib.request, "urlopen", side_effect=OSError("401")):
                with self.assertLogs("fetcher", "WARNING") as logs:
                    self.assertIsNone(fetcher_size_real(hf))
        self.assertNotIn("hf_secret", "\n".join(logs.output))

    def test_other_url_downloads_with_urllib(self) -> None:
        resp = mock.MagicMock()
        resp.__enter__.return_value.read.side_effect = [b"abc", b""]
        with mock.patch.object(fetcher, "download", fetcher_download_real):
            with mock.patch.object(fetcher.urllib.request, "urlopen", return_value=resp), mock.patch.object(
                fetcher.subprocess, "run"
            ) as run:
                fetcher.download(URL, self.models)
        run.assert_not_called()
        self.assertEqual((self.models / "tiny.gguf").read_bytes(), b"abc")

    def test_failed_hf_url_download_removes_the_temp_dir(self) -> None:
        artifact = {"id": "g", "url": "https://huggingface.co/org/repo/resolve/abc/m.gguf"}
        tmp = fetcher.artifact_files(artifact, self.models)[2]
        tmp.mkdir()
        (tmp / "m.gguf.incomplete").write_bytes(b"x")
        self.assertIn(tmp, fetcher.artifact_files(artifact, self.models))
        fetcher.remove(tmp)
        self.assertFalse(tmp.exists())

    def test_hf_download_uses_the_weight_patterns_and_size_counts_only_them(self) -> None:
        with mock.patch.object(fetcher.subprocess, "run") as run:
            with mock.patch.object(fetcher, "download", fetcher_download_real):
                fetcher.download(HF, self.models)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[:5], ["hf", "download", "org/Smol", "--cache-dir", str(self.models)])
        self.assertEqual(cmd.count("--include"), len(fetcher.DEFAULT_HF_INCLUDE))
        self.assertIn("*.safetensors", cmd)
        files = [("model.safetensors", 5), ("config.json", 1), ("onnx/model.onnx", 100), ("pytorch_model.bin", 50)]
        siblings = [mock.Mock(rfilename=n, size=s) for n, s in files]
        api = mock.Mock()
        api.return_value.model_info.return_value.siblings = siblings
        with mock.patch.dict(sys.modules, {"huggingface_hub": mock.Mock(HfApi=api)}):
            self.assertEqual(fetcher_size_real(HF), 6)

    def test_new_attempt_clears_queue_releases_and_failures_but_not_ready(self) -> None:
        self.seed(entry(1, "llm__a", URL))
        fetcher.run_once(self.models)
        fetcher.start_attempt(self.models, "run1/1")
        (self.fetch_dir / "tiny--llm__a.release").touch()
        (self.fetch_dir / "old.failed").write_text("{}")
        fetcher.start_attempt(self.models, "run1/1")  # same attempt: nothing is cleared
        self.assertTrue((self.fetch_dir / "old.failed").exists())
        fetcher.start_attempt(self.models, "run1/2")
        self.assertEqual(list(self.queue_dir.iterdir()), [])
        self.assertFalse((self.fetch_dir / "tiny--llm__a.release").exists())
        self.assertFalse((self.fetch_dir / "old.failed").exists())
        self.assertEqual((self.fetch_dir / "attempt").read_text(), "run1/2")
        self.assertTrue((self.fetch_dir / "tiny.ready").exists())  # its file is still there

    def test_start_drops_ready_markers_without_files(self) -> None:
        self.seed(entry(1, "llm__a", URL))
        fetcher.run_once(self.models)
        (self.models / "tiny.gguf").unlink()
        fetcher.start_attempt(self.models, "")
        self.assertFalse((self.fetch_dir / "tiny.ready").exists())

    def test_queue_file_without_artifact_key_is_ignored(self) -> None:
        (self.queue_dir / "000001-tiny--llm__a.json").write_text(json.dumps(URL))
        self.assertEqual(fetcher.read_queue(self.queue_dir), [])


if __name__ == "__main__":
    unittest.main()
