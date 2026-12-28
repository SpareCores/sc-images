"""Split GGUF support and the memory fit check of benchmark.py.

benchmark.py runs at import, so the tests execute it with `--version` (it stops after defining its
functions) or with a model list and fake `subprocess.run` and RAM, then look at what it did.
"""

import json
import multiprocessing
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRIPT = Path(__file__).resolve().parent.parent / "benchmark.py"
MB = 1024**2
URL = "https://example.test/org/repo/resolve/abc123/Model-Q4_K_M-{part:05d}-of-00003.gguf"
PARTS = [URL.format(part=n) for n in (1, 2, 3)]
FAKE_BENCH = subprocess.CompletedProcess([], 0, stdout=json.dumps({"avg_ts": 1.0}) + "\n", stderr="")


def run_script(argv, memory_mb=1000, bench=None):
    """Execute benchmark.py with `argv`; returns (globals of the script, exit code, llama-bench commands)."""
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        return bench or FAKE_BENCH

    namespace = {"__name__": "benchmark"}
    code = None
    with (
        mock.patch("sys.argv", ["benchmark.py", *argv]),
        mock.patch("os.chdir"),
        mock.patch("atexit.register"),
        mock.patch("subprocess.run", fake_run),
        mock.patch("psutil.virtual_memory", return_value=SimpleNamespace(total=memory_mb * MB)),
        mock.patch("sys.stdout"),
    ):
        try:
            exec(compile(SCRIPT.read_text(), str(SCRIPT), "exec"), namespace)
        except SystemExit as exit_:
            code = exit_.code
    return namespace, code, commands


def make_parts(models_dir, sizes_mb, present=(1, 2, 3)):
    """Sparse files, so the apparent size is the size and no disk is used."""
    for part, size_mb in zip((1, 2, 3), sizes_mb):
        if part in present:
            with open(Path(models_dir) / Path(URL.format(part=part)).name, "wb") as f:
                f.truncate(size_mb * MB)


class SplitGgufTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script, _, _ = run_script(["--version"])

    def test_parts_derived_from_any_part(self):
        for url in PARTS:
            self.assertEqual(self.script["get_part_urls"](url), PARTS)

    def test_plain_model_has_one_part(self):
        url = "https://example.test/repo/resolve/abc/Model-Q4_K_M.gguf"
        self.assertEqual(self.script["get_part_urls"](url), [url])

    def test_part_sizes_sum_all_files(self):
        with tempfile.TemporaryDirectory() as models_dir:
            make_parts(models_dir, [1, 20, 5])
            sizes = self.script["get_part_sizes"](PARTS, models_dir)
        self.assertEqual(sum(sizes.values()), 26)

    def test_fit_check_boundary(self):
        fits = self.script["fits_in_memory"]
        self.assertTrue(fits(100, 120))
        self.assertFalse(fits(100, 119.9))

    def test_vram_of_two_gpus_in_list_devices_format(self):
        output = (
            "ggml_cuda_init: found 2 CUDA devices:\n"
            "Available devices:\n"
            "  CUDA0: NVIDIA L40S (46068 MiB, 45000 MiB free)\n"
            "  CUDA1: NVIDIA L40S (46068 MiB, 45900 MiB free)\n"
            "  CPU: Intel(R) Xeon(R) (515000 MiB, 500000 MiB free)\n"
        )
        self.assertEqual(self.script["parse_vram_mb"](output), 2 * 46068)
        self.assertEqual(self.script["parse_vram_mb"]("Available devices:\n"), 0)

    def test_memory_is_ram_plus_vram_with_cuda(self):
        output = "  CUDA0: NVIDIA L4 (22478 MiB, 22000 MiB free)\n"
        with mock.patch.dict(
            self.script,
            cuda_available=lambda: True,
            virtual_memory=lambda: SimpleNamespace(total=1000 * MB),
            run=lambda *args, **kwargs: subprocess.CompletedProcess([], 0, stdout=output, stderr=""),
        ):
            self.assertEqual(self.script["get_memory_mb"].__wrapped__(), 1000 + 22478)

    def test_download_speed_is_weighted_by_size(self):
        stats = {"big": (1000, 10), "small": (1, 1)}  # 100 MB/s and 1 MB/s
        self.assertAlmostEqual(self.script["get_avg_download_speed"](stats), 1001 / 11)

    def test_size_request_failures_give_no_size(self):
        get_size = self.script["get_model_url_size"]
        with mock.patch.dict(self.script, urlopen=mock.Mock(side_effect=OSError("timed out"))):
            self.assertIsNone(get_size("https://example.test/m.gguf"))
        no_length = mock.MagicMock()
        no_length.__enter__.return_value.headers = {}
        with mock.patch.dict(self.script, urlopen=mock.Mock(return_value=no_length)):
            self.assertIsNone(get_size("https://example.test/m.gguf"))
        self.assertIsNone(self.script["get_model_size"]({"a": 10, "b": None}))
        self.assertEqual(self.script["get_model_size"]({"a": 10, "b": 5}), 15)


class MainLoopTest(unittest.TestCase):
    def run_models(self, models_dir, *extra, memory_mb=1000):
        return run_script(
            ["--model-urls", PARTS[0], "--models-dir", models_dir, "--no-download", *extra], memory_mb
        )

    def test_benchmarks_first_part_and_keeps_all_parts(self):
        with tempfile.TemporaryDirectory() as models_dir:
            make_parts(models_dir, [1, 20, 5])
            _, code, commands = self.run_models(models_dir, "--keep-models")
            self.assertIsNone(code)
            self.assertTrue(commands)
            first = str(Path(models_dir) / Path(PARTS[0]).name)
            self.assertTrue(all(cmd[cmd.index("-m") + 1] == first for cmd in commands))
            self.assertEqual(len(list(Path(models_dir).iterdir())), 3)

    def test_deletes_all_parts_without_keep_models(self):
        with tempfile.TemporaryDirectory() as models_dir:
            make_parts(models_dir, [1, 20, 5])
            _, code, _ = self.run_models(models_dir)
            self.assertIsNone(code)
            self.assertEqual(list(Path(models_dir).iterdir()), [])

    def test_missing_part_exits_4(self):
        with tempfile.TemporaryDirectory() as models_dir:
            make_parts(models_dir, [1, 20, 5], present=(1, 2))
            _, code, commands = self.run_models(models_dir, "--keep-models")
            self.assertEqual(code, 4)
            self.assertEqual(commands, [])

    def test_query_string_in_url_is_rejected(self):
        with tempfile.TemporaryDirectory() as models_dir:
            _, code, commands = run_script(
                ["--model-urls", PARTS[0] + "?download=true", "--models-dir", models_dir, "--no-download"]
            )
        self.assertEqual(code, 2)
        self.assertEqual(commands, [])

    def test_skipped_models_lose_their_parts_unless_keep_models(self):
        with tempfile.TemporaryDirectory() as models_dir:
            make_parts(models_dir, [1, 20, 5])
            _, code, _ = self.run_models(models_dir, memory_mb=31)  # too large
            self.assertEqual(code, 5)
            self.assertEqual(list(Path(models_dir).iterdir()), [])
            make_parts(models_dir, [1, 20, 5], present=(1, 3))  # part 2 missing
            _, code, _ = self.run_models(models_dir)
            self.assertEqual(code, 4)
            self.assertEqual(list(Path(models_dir).iterdir()), [])

    def test_too_large_for_memory_exits_5_without_benchmarking(self):
        with tempfile.TemporaryDirectory() as models_dir:
            make_parts(models_dir, [1, 20, 5])  # 26 MB x 1.2 = 31.2 MB
            _, code, commands = self.run_models(models_dir, "--keep-models", memory_mb=31)
            self.assertEqual(code, 5)
            self.assertEqual(commands, [])
            _, code, commands = self.run_models(models_dir, "--keep-models", memory_mb=32)
            self.assertIsNone(code)
            self.assertTrue(commands)


class WarmPageCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script, _, _ = run_script(["--version"])

    def warm(self, sizes_mb, **patches):
        """Run warm_page_cache on files of `sizes_mb` MB; returns (logged messages, files opened)."""
        opened = []
        real_open = open

        def spy_open(file, *args, **kwargs):
            opened.append(Path(file).name)
            return real_open(file, *args, **kwargs)

        with tempfile.TemporaryDirectory() as models_dir:
            make_parts(models_dir, sizes_mb)
            part_paths = [str(Path(models_dir) / Path(url).name) for url in PARTS[: len(sizes_mb)]]
            with (
                mock.patch.dict(self.script, open=spy_open, WARMUP_CHUNK_BYTES=MB, **patches),
                self.assertLogs("benchmark", "DEBUG") as logs,
            ):
                self.script["warm_page_cache"](part_paths)
        return [record.getMessage() for record in logs.records], opened

    def test_reads_every_part_and_logs_speed(self):
        messages, opened = self.warm([1, 3, 2])
        self.assertEqual(opened, [Path(url).name for url in PARTS])
        self.assertEqual(len(messages), 1)
        self.assertIn("Read 6.00 MB of the model into the page cache", messages[0])
        self.assertIn("MB/s", messages[0])

    def test_timeout_warns_and_continues(self):
        ticks = iter(range(0, 1000, 100))  # every call of time() is 100 sec later
        messages, opened = self.warm(
            [5, 5], time=lambda: next(ticks), WARMUP_MIN_TIMEOUT=120, WARMUP_MIN_MB_PER_SEC=1000
        )
        self.assertEqual(opened, [Path(PARTS[0]).name])  # stopped before the second part
        self.assertEqual(len(messages), 1)
        self.assertIn("continuing with the usual benchmark timeouts", messages[0])

    def test_slow_read_warns(self):
        ticks = iter([0, 10, 10, 10, 10, 10])  # 2 MB in 10 sec: 0.2 MB/s, within the timeout
        messages, _ = self.warm([1, 1], time=lambda: next(ticks), WARMUP_MIN_TIMEOUT=1000)
        self.assertIn("The disk is slow", messages[-1])

    def test_unreadable_file_warns_and_continues(self):
        with tempfile.TemporaryDirectory() as models_dir:
            with self.assertLogs("benchmark", "WARNING") as logs:
                self.script["warm_page_cache"]([str(Path(models_dir) / "missing.gguf")])
        self.assertIn("continuing with the usual benchmark timeouts", logs.output[0])

    def test_main_loop_warms_up_and_logs_memory(self):
        with tempfile.TemporaryDirectory() as models_dir:
            make_parts(models_dir, [1, 20, 5])
            with self.assertLogs("benchmark", "INFO") as logs:
                _, code, commands = run_script(
                    ["--model-urls", PARTS[0], "--models-dir", models_dir, "--no-download", "--keep-models"]
                )
        text = "\n".join(logs.output)
        self.assertIsNone(code)
        self.assertTrue(commands)
        self.assertIn("into the page cache", text)
        self.assertIn("1000.00 MB RAM + VRAM available for the fit check", text)


class DownloadModelsTest(unittest.TestCase):
    """download_models with fake HTTP: 3 parts of 10 MB."""

    @classmethod
    def setUpClass(cls):
        cls.script, _, _ = run_script(["--version"])

    def download(self, models_dir, memory_mb, present=()):
        make_parts(models_dir, [10, 10, 10], present=present)
        fetched = []

        def fake_urlretrieve(url, target):
            fetched.append(url)
            with open(target, "wb") as f:
                f.truncate(10 * MB)

        events = {Path(PARTS[0]).name: threading.Event()}
        with (
            mock.patch.dict(
                self.script,
                urlretrieve=fake_urlretrieve,
                get_model_url_size=lambda url: 10,
            ),
        ):
            speeds = {}
            self.script["download_models"]([PARTS[0]], models_dir, memory_mb, events, speeds)
        self.assertTrue(events[Path(PARTS[0]).name].is_set())
        return fetched

    def test_downloads_all_parts(self):
        with tempfile.TemporaryDirectory() as models_dir:
            self.assertEqual(self.download(models_dir, 1000), PARTS)
            self.assertEqual(len(list(Path(models_dir).iterdir())), 3)

    def test_downloads_only_missing_parts(self):
        with tempfile.TemporaryDirectory() as models_dir:
            self.assertEqual(self.download(models_dir, 1000, present=(1, 3)), [PARTS[1]])

    def test_unknown_size_is_not_downloaded(self):
        with tempfile.TemporaryDirectory() as models_dir:
            with mock.patch.dict(self.script, get_model_url_size=lambda url: None):
                events = {Path(PARTS[0]).name: threading.Event()}
                self.script["download_models"]([PARTS[0]], models_dir, 1000, events, {})
            self.assertTrue(events[Path(PARTS[0]).name].is_set())
            self.assertEqual(list(Path(models_dir).iterdir()), [])

    def test_too_large_for_memory_is_not_downloaded(self):
        with tempfile.TemporaryDirectory() as models_dir:
            self.assertEqual(self.download(models_dir, 35), [])  # 30 MB x 1.2 = 36 MB

    def test_background_download_without_fork_as_the_default(self):
        """Python 3.14 (the Arm64 image) starts processes with forkserver by default."""
        self.addCleanup(
            multiprocessing.set_start_method, multiprocessing.get_start_method(), force=True
        )
        multiprocessing.set_start_method("forkserver", force=True)
        with (
            tempfile.TemporaryDirectory() as source_dir,
            tempfile.TemporaryDirectory() as models_dir,
            mock.patch("shutil.disk_usage", return_value=SimpleNamespace(free=100 * 1024 * MB)),
            mock.patch("multiprocessing.Manager", side_effect=AssertionError("not forked")),
        ):
            model = Path(source_dir) / "model.gguf"
            model.write_bytes(b"0" * MB)
            _, code, commands = run_script(
                ["--model-urls", model.as_uri(), "--models-dir", models_dir, "--download-timeout", "10"]
            )
        self.assertIsNone(code)
        self.assertTrue(commands)


if __name__ == "__main__":
    unittest.main()
