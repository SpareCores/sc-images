# llama.cpp

This benchmark measures single-stream LLM inference with `llama-bench` from
llama.cpp. It downloads six 4-bit quantized models, ranging from 135 million
to 70 billion parameters, and tests them from smallest to largest. It uses
NVIDIA GPUs when the CUDA (Compute Unified Device Architecture) build of
llama.cpp finds a CUDA device; otherwise, it runs on the CPU.

This benchmark reports speed in tokens per second for two tasks, prompt
processing and text generation, each at several token counts. It prints one
JSON line per model, task, and token count, with the values of five
repetitions and their average.

## Purpose

[Spare Cores Navigator](https://docs.sparecores.com/overview) publishes
empirical performance measurements for more than 5,000 cloud server types,
including LLM inference speed from this benchmark: one score in tokens per
second for each server type, model, task, and token count. In the
[Navigator's Web UI](https://sparecores.com/servers), you can order the server
list by one of these scores, and each server's details page charts all of
them, for example
[for `m7i.2xlarge`](https://sparecores.com/server/aws/m7i.2xlarge#llm_prompt_chart).

We needed one method that could run on every server type, from hosts with less
than 1 GB of RAM to hosts with terabytes of memory, hundreds of CPU cores, and
several GPUs. We chose llama.cpp because it runs inference on both CPUs and
GPUs with minimal tuning. The project also publishes container images for
AMD64 and Arm64, a CUDA build, and the configurable `llama-bench` tool.

For a single user, llama.cpp is often the fastest self-hosted option, so
this benchmark measures one request stream at a time. For shared serving
with many concurrent requests, vLLM is preferred; the
[vLLM benchmarks](../../vllm-common/README.md) cover that case, but the
Navigator does not show their results yet.

## Limitations

These results compare single-stream LLM inference speed across server types.
Note the following limitations:

- **[Concurrent Serving](./docs/limitations.md#concurrent-serving):** This
  benchmark runs one `llama-bench` process at a time and sends no concurrent
  requests, so it does not measure serving throughput under load.
- **[Output Quality](./docs/limitations.md#output-quality):** This benchmark
  measures speed in tokens per second, not the quality or accuracy of the
  model output.
- **[Fixed Models and Build](./docs/limitations.md#fixed-models-and-build):**
  Every run of an image tag uses the same models, 4-bit quantization, and
  llama.cpp build (`b4753` for `:llama-b4753`, `b13326` for `:llama-b13326`).
  Other models, quantization levels, and builds are not covered.
- **[CPU or GPU Results](./docs/limitations.md#cpu-or-gpu-results):**
  On a GPU server, a score can come from the GPU or from the CPU fallback, and
 the Navigator does not mark which. Only NVIDIA GPUs are used, and only on
  AMD64. See also [GPU Coverage](./docs/limitations.md#gpu-coverage).
- **[Missing Results](./docs/limitations.md#missing-results):** On slow
  servers, timeouts skip larger token counts and models, and the run still
  exits with code 0. The Navigator shows "no data" for the skipped results.
- **[Downloads and Disk Space](./docs/limitations.md#downloads-and-disk-space):**
  The models are downloaded during the run, so a slow download can skip the
  largest models, even on a fast server. A model is also skipped if the disk has
  too little free space for it.

## Usage

Run the image via Docker. Without GPU access, it runs the CPU build of
llama.cpp:

```bash
docker run --rm ghcr.io/sparecores/benchmark-llm:main > results.jsonl
```

The image downloads the models from Hugging Face while it runs, so it needs
network access. To run all six models, have at least 80 GiB of free disk space
after pulling the image: this benchmark skips the models that do not fit on the
disk, and still exits with code 0. It also deletes the models; see
[Model Downloads and Disk Space](./docs/usage.md#model-downloads-and-disk-space)
before mounting a directory on `/models`.

To run on NVIDIA GPUs, the host needs the NVIDIA driver and the
NVIDIA Container Toolkit. Pass the GPUs to the container. Only the AMD64
variant of `:main` includes the CUDA build:

```bash
docker run --rm --gpus all ghcr.io/sparecores/benchmark-llm:main > results.jsonl
```

If the CUDA build finds no CUDA device in the container, for example on a
non-NVIDIA GPU or with NVIDIA driver issues, this benchmark falls back to the
CPU build. The fallback does not replace the host requirements above. See
[GPU Run](./docs/usage.md#gpu-run) for how it picks the build and the GPU
layers.

The Navigator's scores of the six default models come from llama.cpp build
`b4753`. To compare with them, use the `:llama-b4753` tag instead of `:main`, whose
newer build gives different results; see
[Fixed Models and Build](./docs/limitations.md#fixed-models-and-build).

Sample production runs took about 18 to 31 minutes. Run time depends on
the download speed, on the server's speed, and on how many models and token
counts fit in their timeouts. See [Run Duration](./docs/usage.md#run-duration)
for the timeouts.

### Settings

Pass options after the image name. The following options are the most common;
see the [full option reference](./docs/usage.md#options) for all options and
defaults:

- `--model-urls` replaces the default model list with URLs of GGUF (GGML
  Universal File) model files, separated by spaces and ordered from smallest to
  largest. A model split into several files is given by the URL of its first
  file (`-00001-of-00003.gguf`).
- `--models-dir` sets the download directory (default: `/models`). This
  benchmark deletes every `.gguf` and `.part` file in it on exit, unless
  `--keep-models` is passed.
- `--benchmark-timeout-scale` multiplies every per-scenario timeout by an
  integer (default: 1).
- `--download-timeout` sets the maximum wait for each model download
  (default: 900s).
- `--version` prints the commit hash of llama.cpp build `b13326`, `0da2b846c`,
  and exits.

### Results

The process prints JSON Lines to stdout: one line per model, task, and token
count, in the order the measurements finish. Logs go to stderr. The main fields
of each line are the following:

- `samples_ts` lists the speeds of the five repetitions in tokens per second,
  `avg_ts` their average, and `stddev_ts` their standard deviation.
- `n_prompt` and `n_gen` identify the task: a prompt processing line has
  `n_gen: 0` and `n_prompt` tokens, and a text generation line has
  `n_prompt: 0` and `n_gen` tokens.
- `model_filename`, `model_size` (in bytes), and `model_n_params` identify the
  model.
- `n_gpu_layers` is the number of model layers requested on the GPUs: 999 means
  all layers. With 0 layers, only prompts of 32 or more tokens used the GPU, or
  nothing if `gpu_info` is empty. The `gpu_info`, `cpu_info`, and `n_threads`
  fields describe the hardware used.
- `samples_ns` gives the time of each repetition in nanoseconds, and
  `avg_ns` their average.

For example, on an AWS (Amazon Web Services)
[`m7i.2xlarge`](https://sparecores.com/server/aws/m7i.2xlarge#llm_prompt_chart),
the 7B model processed a 512-token prompt at 53.75 tokens/s and generated 128
tokens at 7.71 tokens/s
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/m7i.2xlarge/0/llm/stdout)).

<!-- embed -->
[LLM Prompt Processing of m7i.2xlarge](https://sparecores.com/embed/server/aws/m7i.2xlarge/llm_prompt)

The process exits with code 0 even when it skipped models or token counts (with
`--no-download`, see the [options](./docs/usage.md#options) for exit codes 3 to 5), so
check which lines are present, and the reasons logged to stderr.
Resource usage is
recorded with `resource-tracker`, which
[streams it](https://sparecores.com/article/resource-tracker-rs#streaming-to-sentinel)
to the [Spare Cores Sentinel](https://sentinel.sparecores.com/) platform only
when `SENTINEL_API_TOKEN` is set, as in production. It is not published.

## Workloads

Each model runs the following two tasks, in this order:

- **[Prompt Processing](./docs/workloads.md#prompt-processing):** processes a
  prompt of 16 to 16,384 tokens without generating any (`-p <n> -n 0`).
- **[Text Generation](./docs/workloads.md#text-generation):** generates 16 to
  4,096 tokens without a prompt (`-n <n> -p 0`).

Each token count runs as a separate `llama-bench` process with its own timeout.
See [Models](./docs/workloads.md#models) for the six default models, and
[Timeouts and Early Stops](./docs/workloads.md#timeouts-and-early-stops) for
how slow servers skip larger token counts and models.

## Design History

We selected widely used LLMs ranging from 135 million to 70 billion
parameters. Their 4-bit quantized versions use less memory and load faster.
We chose llama.cpp because it runs on CPUs and GPUs across the full range of
server types. Results from different builds are not comparable, so each build has
its own image tag: `:llama-b4753` is frozen at build `b4753` for the six models
above, and `:llama-b13326` (also `:main`) uses build `b13326`, which supports newer
model architectures such as the mixture-of-experts models Gemma 4 26B-A4B and
Qwen4 35B-A3B. Running a new build on the existing models would need a rerun on
every server type already measured, potentially costing tens of thousands of US
dollars.

Long prompts can take hours to process on slow servers. We therefore expect
speed to increase with token count: 1 token/s may be acceptable for a short
response, but not for batch processing long inputs. In experiments across
several cloud server types, speed usually increased with token count up to
1,024 tokens, so early stops begin at that size.

When all six models run in one container, speed and download time limit how many
models a server completes. On an AWS
[`c7g.large`](https://sparecores.com/server/aws/c7g.large),
the 7B model timed out on its first scenario
([recorded log](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/c7g.large/0/llm/stderr)),
and on a
[`c9g.48xlarge`](https://sparecores.com/server/aws/c9g.48xlarge),
this benchmark gave up the 70B model's download at
25.7 MiB/s
([recorded log](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/c9g.48xlarge/0/llm/stderr)).
See the [LLM inference speed](https://sparecores.com/article/llm-inference-speed)
article for the methodology and results in more detail.

## References

This image's [Glossary](./docs/references.md) defines its own terms.

## Contributing

To change or rebuild this image, see the
[contributor guide](./docs/contributors.md).
