"""Fetcher loop against a temp models dir; the network functions are mocked."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))
import fetcher  # noqa: E402

URL = {"id": "tiny", "url": "https://example.com/x/tiny.gguf?download=true"}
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

    def test_failed_download_writes_marker_and_cleans_up(self) -> None:
        self.seed(entry(1, "llm__a", URL))
        (self.models / "tiny.gguf.part").write_bytes(b"partial")
        with mock.patch.object(fetcher, "download", side_effect=OSError("boom")):
            fetcher.run_once(self.models)
        failed = json.loads((self.fetch_dir / "tiny.failed").read_text())
        self.assertEqual(failed, {"id": "tiny", "error": "boom"})
        self.assertFalse((self.models / "tiny.gguf.part").exists())
        self.assertFalse((self.fetch_dir / "tiny.ready").exists())

    def test_deleted_only_after_every_holder_released(self) -> None:
        self.seed(entry(1, "llm__a", URL), entry(2, "llm__b", URL))
        fetcher.run_once(self.models)
        (self.fetch_dir / "tiny--llm__a.release").touch()
        fetcher.run_once(self.models)
        self.assertTrue((self.models / "tiny.gguf").exists())
        (self.fetch_dir / "tiny--llm__b.release").touch()
        fetcher.run_once(self.models)
        self.assertFalse((self.models / "tiny.gguf").exists())
        self.assertFalse((self.fetch_dir / "tiny.ready").exists())
        self.assertEqual(list(self.queue_dir.iterdir()), [])
        self.assertEqual(self.downloads, ["tiny"])  # the deleted artifact is not fetched again

    def test_hf_cache_folder_is_deleted_on_release(self) -> None:
        self.seed(entry(1, "vllm__s", HF))
        fetcher.run_once(self.models)
        (self.fetch_dir / "smol--vllm__s.release").touch()
        fetcher.run_once(self.models)
        self.assertFalse((self.models / "models--org--Smol").exists())

    def test_waits_for_disk_space_without_downloading(self) -> None:
        self.seed(entry(1, "llm__a", URL))
        self.free = 2 * fetcher.GIB  # 100 bytes plus the 2 GiB headroom do not fit
        self.assertFalse(fetcher.run_once(self.models))
        self.assertEqual(self.downloads, [])
        self.free = 100 * fetcher.GIB  # a release freed space
        self.assertTrue(fetcher.run_once(self.models))
        self.assertEqual(self.downloads, ["tiny"])

    def test_free_enough_needs_size_plus_ten_percent_plus_headroom(self) -> None:
        self.free = 10 * fetcher.GIB
        self.assertTrue(fetcher.free_enough(self.models, 7 * fetcher.GIB))
        self.assertFalse(fetcher.free_enough(self.models, 8 * fetcher.GIB))
        self.assertTrue(fetcher.free_enough(self.models, None))


if __name__ == "__main__":
    unittest.main()
