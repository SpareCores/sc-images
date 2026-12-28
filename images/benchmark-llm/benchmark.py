#!/usr/bin/env python3

import atexit
import re
from argparse import ArgumentParser
from functools import cache
from logging import DEBUG, StreamHandler, basicConfig, getLogger
from multiprocessing import get_context
from os import chdir, environ, listdir, nice, path, rename, unlink
from shutil import disk_usage
from signal import SIGINT, SIGTERM, signal
from subprocess import TimeoutExpired, run
from sys import exit as sys_exit
from sys import stderr, stdout
from time import time
from typing import Optional
from urllib.request import Request, urlopen, urlretrieve

from psutil import cpu_count, virtual_memory

basicConfig(
    level=DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[StreamHandler(stderr)],
)
logger = getLogger("benchmark")

WARMUP_CHUNK_BYTES = 16 * 1024**2
WARMUP_MIN_MB_PER_SEC = 25  # the warm-up timeout assumes at least this disk speed
WARMUP_MIN_TIMEOUT = 120  # seconds

cli_parser = ArgumentParser(description="Benchmark LLM model inference speed")
cli_parser.add_argument(
    "--version",
    action="store_true",
    help="Print version information and exit",
)
cli_parser.add_argument(
    "--model-urls",
    nargs="+",
    type=str,
    default=[
        "https://huggingface.co/QuantFactory/SmolLM-135M-GGUF/resolve/b35f229108e4c5a4deeccccf9bf75cd46006fa7b/SmolLM-135M.Q4_K_M.gguf",  # 135 M / 100 MB
        "https://huggingface.co/Qwen/Qwen1.5-0.5B-Chat-GGUF/resolve/cfab082d2fef4a8736ef384dc764c2fb6887f387/qwen1_5-0_5b-chat-q4_k_m.gguf",  # 0.5 B / 400 MB
        "https://huggingface.co/mlabonne/gemma-2b-GGUF/resolve/8dd617a80664da2853999b6b1206595f1c33daa2/gemma-2b.Q4_K_M.gguf",  # 2B / 1.5 GB
        "https://huggingface.co/TheBloke/LLaMA-7b-GGUF/resolve/0a1200190c8c1baafaa0b496c599ba68ad3d4056/llama-7b.Q4_K_M.gguf",  # 7B / 4 GB
        "https://huggingface.co/microsoft/phi-4-gguf/resolve/b1e764cfdbdd0a3ed824d6a8424129eb0a2232ff/phi-4-q4.gguf",  # 14 B / 9 GB
        "https://huggingface.co/unsloth/Llama-3.3-70B-Instruct-GGUF/resolve/7bcd751e48e909680bd2168359dcf7fb53b12da8/Llama-3.3-70B-Instruct-Q4_K_M.gguf",  # 70 B / 42 GB
    ],
    help="List of URLs of quantized LLM models (gguf) to download and benchmark. A model split into multiple files (-00001-of-00003.gguf) is given by the URL of its first file: the other parts are derived from it.",
)
cli_parser.add_argument(
    "--models-dir",
    type=str,
    default="/models",
    help="Directory to cache/store downloaded models.",
)
cli_parser.add_argument(
    "--benchmark-timeout-scale",
    type=int,
    default=1,
    help="Scale the benchmark timeout by this factor. The default is 1, using a dynamic timeout for each benchmark secnario based on the model size (estimated time to load into memory/VRAM), the task (text generation is slower than prompt processing), and the number of tokens as requiring higher tokens/sec for larger number of tokens. Setting this to 2 means the timeout will be doubled etc.",
)
cli_parser.add_argument(
    "--download-timeout",
    type=int,
    default=60 * 15,
    help="Timeout for downloading models in seconds.",
)
cli_parser.add_argument(
    "--no-download",
    action="store_true",
    help="Do not download models: they must already exist in --models-dir (an external fetcher provides them), otherwise exit with code 4.",
)
cli_parser.add_argument(
    "--keep-models",
    action="store_true",
    help="Do not delete the models after the benchmark (an external fetcher owns them).",
)
cli_args = cli_parser.parse_args()
for url in cli_args.model_urls:
    # the file names come from the last path segment and the parts from the file name
    if "?" in url or "#" in url:
        cli_parser.error(f"--model-urls: a query string or fragment is not supported: {url}")

EXIT_STOP = 3  # the first (simplest) benchmark failed: skip the remaining models/subtasks
EXIT_MODEL_MISSING = 4  # --no-download and the model file (or one of its parts) does not exist
EXIT_MODEL_TOO_LARGE = 5  # --no-download and the model does not fit in RAM + VRAM: nothing was benchmarked

# #############################################################################

# default command for llama-bench
COMMAND = [
    "./llama-bench",
    # best performance is achieved with all physical cores
    "-t",
    str(cpu_count(logical=False)),
    # split by layer .. don't bother with rows, as although
    # it might be useful to harness smalerr GPUs, but much slower
    # and we don't want to benchmark very specific cases/needs
    "-sm",
    "layer",
    # flash attention is always faster
    "-fa",
    "on",
    # use default batch sizes
    "-ub",
    "512",
    "-b",
    "2048",
    # output to jsonl
    "-o",
    "jsonl",
]

BENCHMARKS = [
    {
        "name": "prompt processing",
        "iterations": [16, 128, 512, 1024, 4096, 16384],
        "iteration_param": "-p",
        "expected_tps": [2, 10, 25, 50, 250, 1000],
        "extra_params": ["-n", "0"],
    },
    {
        "name": "text generation",
        "iterations": [16, 128, 512, 1024, 4096],
        "iteration_param": "-n",
        "expected_tps": [1, 5, 25, 50, 250],
        "extra_params": ["-p", "0"],
    },
]

DISK_HEADROOM_MB = 20 * 1024  # free disk left untouched next to a model download
# a model needs its file size times this much RAM + VRAM (weights, KV cache and compute buffers)
MODEL_MEMORY_FACTOR = 1.2
HEAD_TIMEOUT = 30  # seconds for the HEAD request that reads a file's size
# a split GGUF: name-00001-of-00003.gguf
SPLIT_GGUF = re.compile(r"^(.+)-\d{5}-of-(\d{5})\.gguf$")

# #############################################################################


@cache
def get_llama_cpp_path():
    """Check if GPU/CUDA is available, if not, use CPU-build of llama.cpp."""
    llama_cpp_path = "/llama_cpp_gpu"
    # ARM64 doesn't have the CUDA binaries, so we need to use the CPU-build with early return
    if not path.exists(llama_cpp_path):
        logger.info("Using CPU-build of llama.cpp")
        return "/llama_cpp_cpu"
    # check if the CUDA binary can start and sees a CUDA device: since the llama.cpp
    # backends are loaded at runtime, the binary starts on servers without GPUs too
    result = run(
        ["./llama-cli", "--list-devices"],
        cwd=llama_cpp_path,
        capture_output=True,
        text=True,
        env=get_llama_env(llama_cpp_path),
    )
    if result.returncode != 0 or "CUDA" not in result.stdout:
        llama_cpp_path = "/llama_cpp_cpu"
        if result.stderr:
            logger.debug(f"GPU llama.cpp probe stderr:\n{result.stderr.strip()}")
        logger.info("Using CPU-build of llama.cpp")
    else:
        logger.info("Using GPU-build of llama.cpp")
    return llama_cpp_path


def cuda_available():
    return get_llama_cpp_path() == "/llama_cpp_gpu"


def get_llama_env(llama_cpp_path: str):
    env = dict(environ)
    existing_ld_library_path = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = (
        f"{llama_cpp_path}:{existing_ld_library_path}"
        if existing_ld_library_path
        else llama_cpp_path
    )
    return env


def log_cpu_details():
    """Log CPU model and flags to help diagnose binary compatibility issues."""
    cpu_model = "unknown"
    cpu_flags = "unknown"
    try:
        with open("/proc/cpuinfo") as cpuinfo:
            for line in cpuinfo:
                if line.startswith("model name") and cpu_model == "unknown":
                    cpu_model = line.split(":", 1)[1].strip()
                elif line.startswith("flags") and cpu_flags == "unknown":
                    cpu_flags = line.split(":", 1)[1].strip()
                if cpu_model != "unknown" and cpu_flags != "unknown":
                    break
    except Exception as e:
        logger.debug(f"Failed to read /proc/cpuinfo: {e}")
    logger.info(f"CPU model: {cpu_model}")
    logger.info(f"CPU flags: {cpu_flags}")


def get_model_url_size(model_url: str):
    """Use a HEAD request to get the size of an URL.

    Returns:
        float: The size of the file in MB, None if the request failed or the server sent no Content-Length.
    """
    try:
        with urlopen(Request(model_url, method="HEAD"), timeout=HEAD_TIMEOUT) as response:
            return int(response.headers["Content-Length"]) / 1024**2
    except Exception as e:
        logger.warning(f"Could not read the size of {model_url}: {e!r}")
        return None


def get_part_urls(model_url: str):
    """The URLs of all files of a model: a split GGUF (name-00001-of-00003.gguf) has one URL per part,
    derived from any part's URL, in order; any other model has only its own URL."""
    match = SPLIT_GGUF.match(model_url)
    if not match:
        return [model_url]
    return [f"{match[1]}-{part:05d}-of-{match[2]}.gguf" for part in range(1, int(match[2]) + 1)]


def get_part_path(part_url: str, models_dir: str):
    return path.join(models_dir, part_url.split("/")[-1])


def get_part_sizes(part_urls: list[str], models_dir: str):
    """Size of each part in MB: from the file when it exists in `models_dir`, else from the URL (None if unknown)."""
    sizes = {}
    for part_url in part_urls:
        part_path = get_part_path(part_url, models_dir)
        sizes[part_url] = (
            path.getsize(part_path) / 1024**2
            if path.exists(part_path)
            else get_model_url_size(part_url)
        )
    return sizes


def get_model_size(part_sizes: dict):
    """Total size of a model in MB, None if the size of any part is unknown."""
    if any(size is None for size in part_sizes.values()):
        return None
    return sum(part_sizes.values())


def get_avg_download_speed(download_stats: dict):
    """MB/s of the finished part downloads: all downloaded MB over all seconds, so a big part counts more than a small one."""
    return sum(mb for mb, _ in download_stats.values()) / sum(seconds for _, seconds in download_stats.values())


def parse_vram_mb(list_devices_output: str):
    """Total memory of the CUDA devices in MB from `llama-cli --list-devices`, lines like
    "  CUDA0: NVIDIA L4 (22478 MiB, 22000 MiB free)"."""
    return sum(
        int(vram) for vram in re.findall(r"CUDA\d+: .*\((\d+) MiB, \d+ MiB free\)", list_devices_output)
    )


@cache
def get_memory_mb():
    """MemTotal + total VRAM of the CUDA devices in MB: llama.cpp keeps the layers that do not fit in VRAM in RAM.
    A GPU with unified memory (the CPU and the GPU share one pool) is counted in both."""
    memory_mb = virtual_memory().total / 1024**2
    if cuda_available():
        llama_cpp_path = get_llama_cpp_path()
        result = run(
            ["./llama-cli", "--list-devices"],
            cwd=llama_cpp_path,
            capture_output=True,
            text=True,
            env=get_llama_env(llama_cpp_path),
        )
        memory_mb += parse_vram_mb(result.stdout)
    return memory_mb


def fits_in_memory(model_size_mb: float, memory_mb: float):
    return model_size_mb * MODEL_MEMORY_FACTOR <= memory_mb


def too_large_message(model_name: str, model_size_mb: float, memory_mb: float):
    return (
        f"Model {model_name} ({model_size_mb:.2f} MB in total) does not fit in memory: "
        f"{model_size_mb * MODEL_MEMORY_FACTOR:.2f} MB needed ({MODEL_MEMORY_FACTOR}x its size), "
        f"{memory_mb:.2f} MB RAM + VRAM available, skipping"
    )


def download_models(
    model_urls: list[str],
    models_dir: str,
    memory_mb: float,
    model_events: dict = {},
    download_stats: dict = {},
    renice: Optional[int] = None,
):
    """Download gguf models (all parts of a split model) from provided URLs."""
    if renice:
        nice(renice)
    for model_url in model_urls:
        model_name = model_url.split("/")[-1]
        part_urls = get_part_urls(model_url)
        sizes = get_part_sizes(part_urls, models_dir)
        model_size_mb = get_model_size(sizes)
        missing = [u for u in part_urls if not path.exists(get_part_path(u, models_dir))]
        skip_download = False
        if model_size_mb is None:
            # neither the memory nor the disk check is possible: the benchmark loop waits for the event and then
            # skips the model, as it was not downloaded
            logger.error(f"The size of model {model_name} is unknown, skipping download")
            skip_download = True
        elif not fits_in_memory(model_size_mb, memory_mb):
            logger.info(too_large_message(model_name, model_size_mb, memory_mb))
            skip_download = True
        elif not missing:
            logger.debug(f"Model {model_name} already exists, skipping download")
            skip_download = True
        else:
            # make sure we have enough disk space for the missing parts + 10% extra + headroom for the node (the
            # kubelet evicts pods when the disk is nearly full)
            model_size = sum(sizes[u] for u in missing) * 1.1 + DISK_HEADROOM_MB
            free = disk_usage(models_dir).free / 1024**2
            if free < model_size:
                logger.info(
                    f"Not enough free disk space for model {model_name} "
                    f"({free:.2f} MB free, {model_size:.2f} MB needed), skipping download"
                )
                skip_download = True
        if not skip_download:
            for part_url in missing:
                part_name = part_url.split("/")[-1]
                part_path = get_part_path(part_url, models_dir)
                logger.debug(f"Downloading model {part_name} from {part_url}")
                timer_start = time()
                temp_path = part_path + ".part"
                urlretrieve(part_url, temp_path)
                rename(temp_path, part_path)
                part_size = path.getsize(part_path) / 1024**2
                download_time = time() - timer_start
                download_stats[part_name] = (part_size, download_time)
                logger.debug(
                    f"Downloaded model {part_name} ({part_size:.2f} MB) in "
                    f"{download_time:.2f} sec ({part_size / download_time:.2f} MB/s)"
                )
        model_events[model_name].set()


def download_models_background(model_urls: list[str], models_dir: str, memory_mb: float):
    """Download gguf models from provided URLs in a background process.

    Returns:
        tuple[Process, dict[str, Event], dict[str, tuple[float, float]]]: The background process, model download completion events, and (MB, seconds) of each downloaded file.
    """
    # Python 3.14 no longer forks by default: a new process would run this whole script again, as it
    # has no __main__ guard, and crash.
    fork = get_context("fork")
    manager = fork.Manager()
    model_events = manager.dict()
    download_stats = manager.dict()

    for url in model_urls:
        model_name = url.split("/")[-1]
        model_events[model_name] = manager.Event()

    renice = 19
    process = fork.Process(
        target=download_models,
        args=(model_urls, models_dir, memory_mb, model_events, download_stats, renice),
    )
    process.start()
    return process, model_events, download_stats


def remove_models(models_dir: str):
    """Delete the downloaded models: the following benchmarks (vllm) need the disk space."""
    for filename in listdir(models_dir):
        if filename.endswith((".gguf", ".part")):
            unlink(path.join(models_dir, filename))


def cleanup_partially_downloaded_models(models_dir: str):
    """Remove all .part files in the models directory."""
    for filename in listdir(models_dir):
        if filename.endswith(".part"):
            try:
                unlink(path.join(models_dir, filename))
                logger.debug(f"Deleted partially downloaded model file: {filename}")
            except FileNotFoundError:
                pass
            except Exception as e:
                logger.error(f"Failed to remove {filename}: {e}")


def remove_model_parts(part_paths: list[str]):
    """Delete the files of one model right away (not at exit), unless --keep-models."""
    if cli_args.keep_models:
        return
    for part_path in part_paths:
        if path.exists(part_path):
            unlink(part_path)


def signal_handler(signum, frame):
    """Handle interrupt signals by cleaning up and exiting."""
    logger.info("Received interrupt signal, cleaning up...")
    if not cli_args.no_download:  # with --no-download the .part files belong to the fetcher
        cleanup_partially_downloaded_models(cli_args.models_dir)
    sys_exit(128 + signum)


def list_models(models_dir: str):
    """List all .gguf model files in the models directory."""

    return [
        f
        for f in listdir(models_dir)
        if path.isfile(path.join(models_dir, f)) and f.endswith(".gguf")
    ]


def warm_page_cache(part_paths: list[str]):
    """Read all files of a model once, so that llama-bench loads it from the page cache and its
    timeouts measure compute, not a cold disk (e.g. a file the fetcher wrote under a memory limit).
    Never fails the run: on a timeout or an error it warns and the benchmarks continue."""
    size_mb = read_mb = 0.0
    start = time()
    try:
        size_mb = sum(path.getsize(part_path) for part_path in part_paths) / 1024**2
        timeout = max(WARMUP_MIN_TIMEOUT, size_mb / WARMUP_MIN_MB_PER_SEC)
        for part_path in part_paths:
            with open(part_path, "rb") as f:
                while chunk := f.read(WARMUP_CHUNK_BYTES):
                    read_mb += len(chunk) / 1024**2
                    if time() - start > timeout:
                        raise TimeoutError(f"more than {timeout:.0f} sec")
    except (OSError, TimeoutError) as e:
        logger.warning(
            f"Reading the model into the page cache stopped after {read_mb:.2f} of {size_mb:.2f} MB ({e}), "
            "continuing with the usual benchmark timeouts."
        )
        return
    duration = time() - start
    speed = read_mb / duration if duration > 0 else float("inf")
    logger.info(
        f"Read {read_mb:.2f} MB of the model into the page cache in {duration:.2f} sec ({speed:.2f} MB/s)"
    )
    if speed < WARMUP_MIN_MB_PER_SEC:
        logger.warning(f"The disk is slow ({speed:.2f} MB/s), the first measurements may time out.")


def max_ngl(model: str, model_size_gb: float):
    """Find max ngl that doesn't fail so that we can offload as many layers as possible."""
    if not cuda_available():
        return 0
    for ngl in [999, 40, 24, 12]:
        try:
            result = run(
                COMMAND + ["-m", model, "-ngl", str(ngl), "-r", "1", "-t", "1"],
                capture_output=True,
                # 2 mins for CUDA startup and the tiny benchmark, plus loading the model with
                # 250 MB/s: a cold read of a 17+ GB model from a slow disk takes minutes
                timeout=120 + model_size_gb / 0.25,
            )
            if result.returncode == 0:
                return ngl
        except Exception as e:
            logger.debug(f"Error testing ngl {ngl} for model {model}: {e}")
            continue
    return 0


def get_llama_cpp_version():
    """Get the version of llama.cpp."""
    llama_cpp_path = get_llama_cpp_path()
    result = run(
        ["./llama-cli", "--version"],
        cwd=llama_cpp_path,
        capture_output=True,
        text=True,
        env=get_llama_env(llama_cpp_path),
    )
    if result.returncode == 0:
        # looking for the pattern like "version: 1.1.1-dev (build 13326, commit 0da2b846c)"
        match = re.search(r"version: .* \(build \d+, commit ([a-f0-9]+)\)", result.stderr)
        if match:
            return match.group(1)  # extract commit hash (0da2b846c)
    return "unknown"


# #############################################################################

log_cpu_details()
chdir(get_llama_cpp_path())
signal(SIGINT, signal_handler)
signal(SIGTERM, signal_handler)

if cli_args.version:
    version = get_llama_cpp_version()
    print(version)
    sys_exit(0)

if not cli_args.keep_models:
    atexit.register(remove_models, cli_args.models_dir)  # every exit path, including sys_exit and exceptions

if cli_args.no_download:
    models_download_process, models_downloaded, download_stats = None, {}, {}
else:
    models_download_process, models_downloaded, download_stats = (
        download_models_background(
            model_urls=cli_args.model_urls,
            models_dir=cli_args.models_dir,
            memory_mb=get_memory_mb(),
        )
    )


def stop_download():
    if models_download_process:
        models_download_process.terminate()
        models_download_process.join()

for model_url in cli_args.model_urls:
    model_name = model_url.split("/")[-1]
    part_urls = get_part_urls(model_url)
    part_paths = [get_part_path(part_url, cli_args.models_dir) for part_url in part_urls]
    logger.info(f"Benchmarking model {model_name} ({len(part_urls)} file(s)) ...")

    if cli_args.no_download:
        for part_path in part_paths:
            if not path.isfile(part_path):
                logger.error(f"Model file {part_path} does not exist and --no-download is set.")
                remove_model_parts(part_paths)
                sys_exit(EXIT_MODEL_MISSING)

    # the sum of all parts: the first part of a split model is tiny; None if a size could not be read
    model_size_mb = get_model_size(get_part_sizes(part_urls, cli_args.models_dir))
    if model_size_mb is None:
        logger.warning(f"The size of model {model_name} is unknown, skipping the memory and the download time checks.")
    else:
        logger.info(
            f"Model {model_name}: {model_size_mb:.2f} MB in total, {get_memory_mb():.2f} MB RAM + VRAM "
            f"available for the fit check ({MODEL_MEMORY_FACTOR}x its size needed)"
        )
    if model_size_mb is not None and not fits_in_memory(model_size_mb, get_memory_mb()):
        logger.info(too_large_message(model_name, model_size_mb, get_memory_mb()))
        remove_model_parts(part_paths)
        if cli_args.no_download:
            sys_exit(EXIT_MODEL_TOO_LARGE)
        continue

    # models are downloaded in the background, so hopefully the model is already downloaded,
    # but if not, we estimate if we can finish downloading it without timing out
    if (
        not cli_args.no_download
        and model_size_mb is not None
        and len(download_stats)
        and not models_downloaded[model_name].is_set()
    ):
        downloaded_file_size = 0
        for part_path in part_paths:
            for file_path in (part_path, part_path + ".part"):
                if path.exists(file_path):
                    downloaded_file_size += path.getsize(file_path) / 1024**2
        target_file_size = model_size_mb
        avg_download_speed = get_avg_download_speed(download_stats)
        remaining_file_size = target_file_size - downloaded_file_size
        # estimate if we can finish downloading the model in time
        if remaining_file_size > avg_download_speed * cli_args.download_timeout:
            logger.error(
                f"Downloading {model_name} ({remaining_file_size:.2f} MB remaining out of {target_file_size:.2f} MB) "
                f"would take too long with {avg_download_speed:.2f} MB/s, giving up."
            )
            stop_download()
            sys_exit(0)
        logger.info(
            f"Waiting for {model_name} to be downloaded ({remaining_file_size:.2f} MB) ... ETA: {remaining_file_size / avg_download_speed:.2f} sec"
        )

    if not cli_args.no_download and not models_downloaded[model_name].wait(
        timeout=cli_args.download_timeout
    ):
        logger.error(f"{model_name} was not downloaded in time.")
        stop_download()
        sys_exit(0)

    # llama.cpp loads a split model from its first part and finds the others next to it
    model_path = part_paths[0]

    try:
        model_size_gb = sum(path.getsize(part_path) for part_path in part_paths) / 1024**3
    except FileNotFoundError:
        logger.error(f"Model {model_name} was not downloaded, skipping benchmark.")
        remove_model_parts(part_paths)
        continue

    logger.debug(f"Model {model_name} found at {model_path} ({model_size_gb:.2f} GB)")
    warm_page_cache(part_paths)
    ngl = max_ngl(model_path, model_size_gb)
    logger.debug(f"Using ngl {ngl} for model {model_name}")

    cmd = COMMAND + ["-m", model_path, "-ngl", str(ngl)]
    for benchmark in BENCHMARKS:
        for i, iteration in enumerate(benchmark["iterations"]):
            start_time = time()
            timeout = round(
                (
                    # conservative estimate for loading the model into memory/VRAM with 250 MB/s
                    model_size_gb / 0.25
                    # 1 sec overhead
                    + 1
                    # 5 repeats in a benchmark
                    + (5 * iteration)
                    # make sure to stop at max allowed tokens/sec
                    / benchmark["expected_tps"][i]
                )
                * cli_args.benchmark_timeout_scale
            )
            logger.debug(
                f"Benchmarking {benchmark['name']} with {iteration} tokens for max {timeout} sec"
            )
            try:
                result = run(
                    cmd
                    + [benchmark["iteration_param"], str(iteration)]
                    + benchmark["extra_params"],
                    timeout=timeout,
                    capture_output=True,
                    text=True,
                )
            except TimeoutExpired as e:
                logger.error(f"Error: {e}")
                if e.stdout:
                    logger.error(
                        f"llama-bench partial stdout before timeout:\n{e.stdout.strip()}"
                    )
                if e.stderr:
                    logger.error(
                        f"llama-bench partial stderr before timeout:\n{e.stderr.strip()}"
                    )
                if i == 0:
                    logger.info(
                        "Benchmarking failed with simplest task, so skipping larger models."
                    )
                    stop_download()
                    sys_exit(EXIT_STOP if cli_args.no_download else 0)
                elif i != len(benchmark["iterations"]) - 1:
                    logger.info(
                        f"Skipping {benchmark['name']} benchmarks "
                        f"with {iteration}+ tokens due to time constraints."
                    )
                break
            except Exception as e:
                logger.error(f"Error: {e}")
                if i == 0:
                    logger.info(
                        "Benchmarking failed with simplest task, so skipping larger models."
                    )
                    stop_download()
                    sys_exit(EXIT_STOP if cli_args.no_download else 0)
                elif i != len(benchmark["iterations"]) - 1:
                    logger.info(
                        f"Skipping {benchmark['name']} benchmarks "
                        f"with {iteration}+ tokens due to time constraints."
                    )
                break

            # keep benchmark jsonl output in stdout artifacts
            if result.stdout:
                print(result.stdout, end="", file=stdout)

            if result.returncode != 0:
                logger.error(
                    f"llama-bench exited with code {result.returncode} "
                    f"for model={model_name} benchmark={benchmark['name']} iteration={iteration}"
                )
                if result.stderr:
                    logger.error(f"llama-bench stderr:\n{result.stderr.strip()}")
                if result.stdout:
                    logger.error(
                        f"llama-bench stdout (non-zero exit):\n{result.stdout.strip()}"
                    )
                if i == 0:
                    logger.info(
                        "Benchmarking failed with simplest task, so skipping larger models."
                    )
                    stop_download()
                    sys_exit(EXIT_STOP if cli_args.no_download else 0)
                elif i != len(benchmark["iterations"]) - 1:
                    logger.info(
                        f"Skipping {benchmark['name']} benchmarks "
                        f"with {iteration}+ tokens due to non-zero exit."
                    )
                break
            # finish early if we're unlikely to finish in time,
            # as speedups are less likely to happen with 1024+ tokens
            if i != len(benchmark["iterations"]) - 1 and iteration >= 1024:
                if time() - start_time > (
                    timeout
                    # adjust for expected tokens/sec increase
                    * (benchmark["expected_tps"][i] / benchmark["expected_tps"][i + 1])
                    # adjust for potential small speedup when using more tokens
                    * 1.1
                ):
                    logger.error(
                        f"Skipping {benchmark['name']} benchmarks with {iteration}+ tokens "
                        f"as it's unlikely to hit the expected {benchmark['expected_tps'][i + 1]} tokens/sec."
                    )
                    break

    # free the disk for the next models: they are downloaded in the background ahead of the benchmarks
    remove_model_parts(part_paths)
