# Usage

How to run the llama.cpp image on CPUs and GPUs, the disk space its models
need, how long a run takes, the `docker run` option it recommends, and the
options it accepts.

## CPU Run

To measure the default models on the CPU, with the results in `results.jsonl`
and the log in `run.log`:

```bash
docker run --rm ghcr.io/sparecores/benchmark-llm:main > results.jsonl 2> run.log
```

No options or environment variables are required. The `:main` tag has variants
for AMD64 and Arm64, and Docker pulls the variant for the host's architecture.
The Arm64 variant always uses the CPU build of llama.cpp, and the AMD64 variant
uses it when the CUDA (Compute Unified Device Architecture) build finds no CUDA
device, for example without GPUs.

Production uses the `:llama-b4753` tag, so use it instead of `:main` to
reproduce the Navigator's results. `:main` uses a newer llama.cpp build, whose
results are not comparable; see
[Fixed Models and Build](./limitations.md#fixed-models-and-build).

The `--version` option prints the commit hash of the llama.cpp build,
`0da2b846c`, and exits:

```bash
docker run --rm ghcr.io/sparecores/benchmark-llm:main --version
```

## GPU Run

To run on NVIDIA GPUs, with the NVIDIA driver and the NVIDIA Container Toolkit
on the host:

```bash
docker run --rm --gpus all ghcr.io/sparecores/benchmark-llm:main > results.jsonl
```

Only the AMD64 variant of `:main` includes the CUDA build. At startup,
[`benchmark.py`](../benchmark.py) runs `llama-cli --list-devices` from the CUDA
build. If it succeeds and lists a CUDA device, this benchmark uses the CUDA
build. If it fails or lists none, for example on a non-NVIDIA GPU, without
GPUs, or with NVIDIA driver issues, this benchmark uses the CPU build. This
fallback runs inside the container, so it does not replace the host
requirements above. The choice is logged to stderr, and each output line
records it in `backends` (`CUDA` or `CPU`).

With the CUDA build, this benchmark then finds how many layers of each model
fit on the GPUs; see [GPU Layers](./workloads.md#gpu-layers).

## Model Downloads and Disk Space

This benchmark downloads models from Hugging Face while it runs. It needs
network access to `huggingface.co` and to the download hosts it redirects to,
which can change, unless the files are already in `--models-dir` (default:
`/models`). Downloads run one at a time in the
background while this benchmark measures models that have already finished
downloading. Each file is first saved as `<file>.part` and renamed when the
download completes.

The `/models` folder is a Docker volume. Without a mount, Docker creates an
anonymous volume on its data disk, and `--rm` removes it with the container.

> [!CAUTION]
> This benchmark deletes each model file after measuring it. When it finishes,
> it also deletes every `.gguf` and `.part` file in `--models-dir`, including
> files that were there before the run and files not in `--model-urls`.
>
> Do not mount a directory that holds files to keep on `/models`.

Because of this cleanup, the next run downloads the models again.

To move the models to another disk, mount a host directory on `/models`, where
`<dir>` is the absolute path of a directory on that disk:

```bash
docker run --rm -v <dir>:/models ghcr.io/sparecores/benchmark-llm:main > results.jsonl
```

A different `--models-dir` needs its own mount.

The six default models range from \~100 MB to \~42 GB. Before each download,
this benchmark reads the file size from Hugging Face and skips the model if the
free space in `--models-dir` is less than (file size × 1.1) + 20 GiB. It checks
once per model when that model's background download starts, while earlier
models can still be on disk awaiting measurement. With less than about 20 GiB
free, it skips every model that is not already in `--models-dir`, logging each
skip. If none is, it exits with code 0 and an empty `results.jsonl`.

The `--download-timeout` option (default: 900s) limits the wait for each
model. Once at least one download has finished, this benchmark also estimates
from the average download speed whether the next model can finish downloading
within that time. If a model would miss that limit, or is still downloading
when the wait ends, this benchmark stops the downloads and exits with code 0,
skipping that model and all larger ones. This benchmark stops the downloads
only after it has measured all earlier models, so their results are complete.

When `benchmark.py` itself receives `SIGINT` or `SIGTERM`, it deletes the
incomplete `.part` files (not with `--no-download`, where they belong to the
fetcher) and exits with code 128 plus the signal number. In the container,
`resource-tracker` receives these signals instead and exits with code 0 (see
[Results](../README.md#results)).

### Split Models

Large models are published as a split GGUF: several files named
`<name>-00001-of-00003.gguf`, `<name>-00002-of-00003.gguf`, and so on. Pass the
URL of the first part to `--model-urls`; this benchmark derives the URLs of the
other parts from the file name, in the same repository and revision. It
downloads the parts that are not yet in `--models-dir` (with `--no-download`,
every part must be there, otherwise it exits with code 4). It passes the first
part to `llama-bench`, which loads the others from the same directory, and
deletes every part when the model is done (unless `--keep-models`).

The memory check, the download estimate, and the
[timeouts](./workloads.md#timeouts-and-early-stops) use the total size of all
parts, because the first part alone is only a few MB. The disk space check
counts only the parts not yet in `--models-dir`.

### Memory Check

Before it downloads or measures a model, this benchmark checks that the model
fits: the total size of its files times 1.2 (room for the KV (key-value) cache
and compute buffers) must not exceed `MemTotal` (the RAM, as the kernel reports
it) plus the total memory of the CUDA devices, because llama.cpp keeps the
layers that do not fit on the GPUs in RAM. A GPU that shares its memory with
the CPU (unified memory) is counted twice, so the check is lenient there. No
option changes the factor. A model that does not fit is not downloaded, since
`llama-bench` would only page it in from the disk until the timeout. The log
line says why:

```text
Model Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf (31373.82 MB in total) does not fit in memory: 37648.58 MB needed (1.2x its size), 15989.00 MB RAM + VRAM available, skipping
```

Without `--no-download`, the run continues with the next model, and the files
of the skipped model, if any, are deleted right away (unless `--keep-models`).
With `--no-download`, a caller runs one model per process and has already
downloaded the model, so the process exits with code 5 and prints no results
for that model, which tells the caller that the model was skipped for memory,
not that it failed.

If the size of a file cannot be read (the HEAD request fails after 30 seconds
or has no `Content-Length`), this benchmark cannot check the memory or the
disk: it does not download that model, and skips it as not downloaded.

## Run Duration

Before the GPU layer probe and the measurements, this benchmark reads each
model once to fill the page cache, and logs the duration and speed of that
read. It also logs the RAM + VRAM total of the memory check for every model,
including those that fit.

Run time depends on the download speed, on the server's speed, and on how many
models and token counts fit within the timeouts; see
[Timeouts and Early Stops](./workloads.md#timeouts-and-early-stops).

To give slower servers more time, raise `--benchmark-timeout-scale`, which
multiplies every measurement's timeout without changing the `llama-bench`
options. Such a run can then measure models and token counts that a default
run skips. To give slow downloads more time, raise `--download-timeout`
(default: 900s).

## Docker Options

On hosts with NVIDIA GPUs, we recommend the following `docker run` option:

- `--gpus all`: passes the NVIDIA GPUs to the container. The option also needs
  the NVIDIA driver and the NVIDIA Container Toolkit on the host. Without the
  option, the CUDA build cannot start, so this benchmark falls back to the CPU
  build, even on a server with GPUs.

To learn how the Navigator runs the images, see
[Under the hood](https://docs.sparecores.com/under-the-hood/).

## Options

Pass the following options after the image name. This benchmark has no
environment variables of its own. See [Results](../README.md#results) for the
output fields.

| Option | Meaning | Default |
| --- | --- | --- |
| `--model-urls` | URLs of GGUF (GGML Universal File) model files to download and measure, in order, separated by spaces after one flag. For a [split model](#split-models) (`-00001-of-00003.gguf`), the URL of its first part. A URL with a query string or fragment stops the run at startup with exit code 2. Order them from smallest to largest: a model that fails its first measurement stops the run. | The six [default models](./workloads.md#models) |
| `--models-dir` | Directory to download the models to. Every `.gguf` and `.part` file in it is deleted on exit, unless `--keep-models` is passed. | `/models` |
| `--benchmark-timeout-scale` | Integer that multiplies every measurement's timeout. | `1` |
| `--download-timeout` | Maximum wait for each model download in seconds. This benchmark also stops the run, skipping that model and all later ones, when its remaining download, at the average speed of the earlier downloads, would take longer. | `900` |
| `--no-download` | Production/fetcher flag, used together with `--keep-models`. Skips the download: the model files must already exist in `--models-dir`, otherwise this benchmark exits with code 4. A failed first measurement exits with code 3 instead of 0, so the caller can skip the remaining models, and a model that does not fit in RAM + VRAM (see [Memory Check](#memory-check)) exits with code 5. | Off |
| `--keep-models` | Production/fetcher flag. Keeps the model files: this benchmark deletes none, neither after measuring each model nor at exit. | Off |
| `--version` | Print the llama.cpp commit hash and exit; `unknown` if it cannot be read. | Off |

Production passes `--no-download` and `--keep-models` on every run. Without
`--keep-models`, as in every command on these pages, this benchmark deletes
each model after measuring it and, at exit, every `.gguf` and `.part` file in
`--models-dir`; `--keep-models` turns off both deletions. A killed process
(`SIGKILL`, for example from the out-of-memory killer) skips the deletion at
exit and leaves the files in `--models-dir`. So does a stopped container
(`docker stop` or Ctrl+C): `resource-tracker` exits, and the kernel then kills
`benchmark.py` with `SIGKILL`.

To measure other models, pass their URLs after one `--model-urls` flag. For
example, the following command measures only the two smallest default models:

```bash
docker run --rm ghcr.io/sparecores/benchmark-llm:main --model-urls \
  https://huggingface.co/QuantFactory/SmolLM-135M-GGUF/resolve/b35f229108e4c5a4deeccccf9bf75cd46006fa7b/SmolLM-135M.Q4_K_M.gguf \
  https://huggingface.co/Qwen/Qwen1.5-0.5B-Chat-GGUF/resolve/cfab082d2fef4a8736ef384dc764c2fb6887f387/qwen1_5-0_5b-chat-q4_k_m.gguf \
  > results.jsonl
```
