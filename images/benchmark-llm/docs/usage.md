# Usage

How to run the llama.cpp image on CPUs and GPUs, the disk space its models
need, how long a run takes, how production runs it, and its options.

## CPU Run

Run the image via Docker without options to measure the default models on the
CPU:

```bash
docker run --rm ghcr.io/sparecores/benchmark-llm:main > results.jsonl
```

No options or environment variables are required. The `:main` tag has variants
for AMD64 and Arm64, and Docker pulls the variant for the host's architecture.
The Arm64 variant always uses the CPU build of llama.cpp, and the AMD64 variant
uses it when the CUDA (Compute Unified Device Architecture) build finds no CUDA
device, for example without GPUs.

The `--version` option prints the commit hash of the llama.cpp build,
`0da2b846c`, and exits:

```bash
docker run --rm ghcr.io/sparecores/benchmark-llm:main --version
```

## GPU Run

To run on NVIDIA GPUs, the host needs the NVIDIA driver and the
NVIDIA Container Toolkit. Pass the GPUs to the container:

```bash
docker run --rm --gpus all ghcr.io/sparecores/benchmark-llm:main > results.jsonl
```

Only the AMD64 variant of `:main` includes the CUDA build. At startup,
[`benchmark.py`](../benchmark.py) runs `llama-cli --list-devices` from the CUDA
build. If it succeeds and lists a CUDA device, this benchmark uses the CUDA build.
If it fails or lists none, for example on a non-NVIDIA GPU, without GPUs or with
NVIDIA driver issues, this benchmark uses the CPU build. This fallback runs inside the container, so it does not
replace the host requirements above. The choice is logged to stderr, and each
output line records it in `backends` (`CUDA` or `CPU`).

With the CUDA build, this benchmark then finds how many layers of each model
fit on the GPUs; see [GPU Layers](./workloads.md#gpu-layers).

## Model Downloads and Disk Space

This benchmark downloads models from Hugging Face while it runs. It needs
network access to `huggingface.co` and to the Hugging Face CDN (Content
Delivery Network), such as `us.aws.cdn.hf.co`, unless the files are already in
`--models-dir` (default: `/models`). Downloads run one at a time in the
background while the benchmark measures models that have already finished
downloading. Each file is first saved as `<file>.part` and renamed when the
download completes.

The `/models` folder is a Docker volume, so a plain run downloads the models
again each time. To reuse them across runs, mount a host directory on it:

```bash
docker run --rm -v "$PWD/models:/models" ghcr.io/sparecores/benchmark-llm:main > results.jsonl
```

Together, the six default models take \~58 GB, the largest \~42 GB. Before each
download, this benchmark reads the file size from Hugging Face and skips the
model if the free space is less than the file size plus 10%. The check reads
the free space of the container's root filesystem (`/`), not of
`--models-dir`, so with a separately mounted models directory, it does not
reflect that directory's free space. Check the free space of the mounted
directory yourself.

The `--download-timeout` option (default: 900s) limits the wait for each
model. Once at least one download has finished, this benchmark also estimates
from the average download speed whether the next model can finish downloading
within that time. If a model would miss that limit, or is still downloading
when the wait ends, this benchmark stops the downloads and exits with code 0,
skipping that model and all larger ones. The check runs only after all
earlier models have been measured, so their results are complete.

### Split Models

Large models are published as a split GGUF: several files named
`<name>-00001-of-00003.gguf`, `<name>-00002-of-00003.gguf`, and so on. Pass the
URL of the first part to `--model-urls`; this benchmark derives the URLs of the
other parts from the file name, in the same repository and revision. It
downloads every part (or, with `--no-download`, requires every part in
`--models-dir`, otherwise exit with code 4), passes the first part to `llama-bench`,
which loads the others from the same directory, and deletes every part when the model
is done (unless `--keep-models`). The disk space check, the download estimate and the
[timeouts](./workloads.md#timeouts-and-early-stops) use the sum of the sizes of all
parts, because the first part alone is only a few MB.

### Memory Check

Before it downloads or measures a model, this benchmark checks that the model
fits: the total size of its files times 1.2 (room for the KV (key-value) cache
and compute buffers) must not exceed `MemTotal` (the RAM, as the kernel reports
it) plus the total memory of the CUDA devices, because llama.cpp keeps the layers
that do not fit on the GPUs in RAM. A GPU that shares its memory with the CPU
(unified memory) is counted twice, so the check is lenient there. The factor is
fixed: changing it changes which models run on which servers, so the Inspector
must bump the `revision` of its `llm_v2` tasks (the Inspector's way to rerun a task)
when it changes. A
model that does not fit is not downloaded, since `llama-bench` would only page it in
from the disk until the timeout. The log line says why:

```text
Model Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf (31372.83 MB in total) does not fit in memory: 37647.40 MB needed (1.2x its size), 15989.00 MB RAM + VRAM available, skipping
```

Without `--no-download`, the run continues with the next model, and the files
of the skipped model, if any, are deleted right away (unless `--keep-models`). With
`--no-download`, a caller runs one model per process and has already downloaded the
model, so the process exits with code 5 and prints no results, which tells the caller
that the model was skipped for memory, not that it failed.

If the size of a file cannot be read (the HEAD request fails after 30 seconds or has no
`Content-Length`), this benchmark cannot check the memory or the disk: it does not
download that model, and skips it as not downloaded.

On `SIGINT` or `SIGTERM`, this benchmark deletes the incomplete `.part` files
and exits with code 128 plus the signal number.

## Run Duration

Before the GPU layer probe and the measurements, this benchmark reads each model
once to fill the page cache, and logs the duration and speed of that read. It also logs
the RAM + VRAM total of the memory check for every model, including those that fit.

Run time depends on the download speed, on the server's speed, and on how many
models and token counts fit in their timeouts; see
[Timeouts and Early Stops](./workloads.md#timeouts-and-early-stops). Sample
production runs on AWS (Amazon Web Services) took the following times. Each
server type links to its LLM scores in
[Spare Cores Navigator](https://docs.sparecores.com/overview), and each run to
its production output:

- [`c7g.large`](https://sparecores.com/server/aws/c7g.large#llm_prompt_chart):
  18 min, stopped at the 7B model
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/c7g.large/0/llm/meta.json))
- [`c9g.48xlarge`](https://sparecores.com/server/aws/c9g.48xlarge#llm_prompt_chart):
  26 min, stopped at the 70B model's download
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/c9g.48xlarge/0/llm/meta.json))
- [`m7i.2xlarge`](https://sparecores.com/server/aws/m7i.2xlarge#llm_prompt_chart):
  31 min
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/m7i.2xlarge/0/llm/meta.json))
- [`g4dn.xlarge`](https://sparecores.com/server/aws/g4dn.xlarge#llm_prompt_chart)
  with an NVIDIA GPU: 30 min
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/g4dn.xlarge/0/llm/meta.json))

To give slower servers more time, raise `--benchmark-timeout-scale`, which
multiplies every measurement's timeout without changing the `llama-bench`
options. Such a run can then measure models and token counts that a default
run skips.

## Production Setup

The Navigator's Inspector
([`sc-inspector`](https://github.com/SpareCores/sc-inspector)) runs this image
on every server type except those on the
[`inspector_rules.py`](https://github.com/SpareCores/sc-crawler/blob/main/src/sc_crawler/inspector_rules.py)
blocklist, with the following settings:

| Setting | Production | Plain `docker run` |
| --- | --- | --- |
| Privileges | Privileged | Not privileged |
| Networking | Host networking | Docker's default bridge network |
| GPUs | All GPUs, as with `--gpus all`. If that run fails or times out, it is retried without GPUs. | None, unless `--gpus` is passed |
| Overall timeout | 1.5 hours | None, only per-measurement and download timeouts |
| Memory minimum | Skips servers with less than 1 GiB | None |
| Options | None, so the default models and timeouts | As passed |

To reproduce the container settings above, run the following command on a
server with GPUs. Omit `--gpus all` on a server without GPUs:

```bash
docker run --rm --privileged --network host --gpus all ghcr.io/sparecores/benchmark-llm:main > results.jsonl
```

We investigate failed production runs, manually or semi-automatically, and
then run them again. Until then, a server type's latest result in
`sc-inspector-data` can be a failed or partial run.

## Options

Pass the following options after the image name. This benchmark has no
environment variables of its own. See [Results](../README.md#results) for the
output fields.

| Option | Meaning | Default |
| --- | --- | --- |
| `--model-urls` | URLs of GGUF (GGML Universal File) model files to download and measure, in order, separated by spaces after one flag. For a [split model](#split-models) (`-00001-of-00003.gguf`), the URL of its first part. A URL must not have a query string or fragment. Order them from smallest to largest: a model that fails its first measurement stops the run. | The six [default models](./workloads.md#models) |
| `--models-dir` | Directory to download and cache the models in. | `/models` |
| `--benchmark-timeout-scale` | Integer that multiplies every measurement's timeout. | `1` |
| `--download-timeout` | Maximum wait for each model download in seconds. This benchmark also gives up a model when its remaining download, at the average speed of the earlier downloads, would take longer. | `900` |
| `--no-download` | Do not download: the model files must already exist in `--models-dir` (an external fetcher provides them), otherwise exit with code 4. A failed first measurement exits with code 3 instead of 0, and a model that does not fit in RAM + VRAM (see [Memory Check](#memory-check)) with code 5, so the caller can skip the remaining models. | Off |
| `--keep-models` | Do not delete the model files when done. | Off |
| `--version` | Print the llama.cpp commit hash and exit; `unknown` if it cannot be read. | Off |

To measure other models, pass their URLs after one `--model-urls` flag. For
example, the following command measures only the two smallest default models:

```bash
docker run --rm ghcr.io/sparecores/benchmark-llm:main --model-urls \
  https://huggingface.co/QuantFactory/SmolLM-135M-GGUF/resolve/b35f229108e4c5a4deeccccf9bf75cd46006fa7b/SmolLM-135M.Q4_K_M.gguf \
  https://huggingface.co/Qwen/Qwen1.5-0.5B-Chat-GGUF/resolve/cfab082d2fef4a8736ef384dc764c2fb6887f387/qwen1_5-0_5b-chat-q4_k_m.gguf \
  > results.jsonl
```
