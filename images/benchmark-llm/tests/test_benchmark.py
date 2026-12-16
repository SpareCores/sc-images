"""Split GGUF support and the memory fit check of benchmark.py.

benchmark.py runs at import, so the tests execute it with `--version` (it stops after defining its
functions) or with a model list and fake `subprocess.run` and RAM, then look at what it did.
"""

import json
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

    def test_too_large_for_memory_exits_5_without_benchmarking(self):
        with tempfile.TemporaryDirectory() as models_dir:
            make_parts(models_dir, [1, 20, 5])  # 26 MB x 1.2 = 31.2 MB
            _, code, commands = self.run_models(models_dir, "--keep-models", memory_mb=31)
            self.assertEqual(code, 5)
            self.assertEqual(commands, [])
            _, code, commands = self.run_models(models_dir, "--keep-models", memory_mb=32)
            self.assertIsNone(code)
            self.assertTrue(commands)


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

    def test_too_large_for_memory_is_not_downloaded(self):
        with tempfile.TemporaryDirectory() as models_dir:
            self.assertEqual(self.download(models_dir, 35), [])  # 30 MB x 1.2 = 36 MB


if __name__ == "__main__":
    unittest.main()
