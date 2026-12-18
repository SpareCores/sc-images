# llama.cpp

This benchmark measures single-stream LLM inference with `llama-bench` from
llama.cpp. It downloads six 4-bit quantized models, ranging from 135 million
to 70 billion parameters, and tests them from smallest to largest. It uses
NVIDIA GPUs when the CUDA (Compute Unified Device Architecture) build of
llama.cpp starts successfully; otherwise, it runs on the CPU.

This benchmark reports speed in tokens per second for two tasks, prompt
processing and text generation, each at several token counts. It prints one
JSON line per model, task, and token count, with the values of five
repetitions and their average.

## Purpose

[Spare Cores Navigator](https://docs.sparecores.com/overview) publishes
empirical performance measurements for cloud server types, including LLM
inference speed from this benchmark: one score in tokens per second for each
server type, model, task, and token count. In the
[Navigator's Web UI](https://sparecores.com/servers), the server list can be
ordered by one of these scores, and each server's details page charts all of
them, for example
[for `m7i.2xlarge`](https://sparecores.com/server/aws/m7i.2xlarge#llm_prompt_chart).

We needed one method that could run on every server type, from hosts with less
than 1 GB of RAM to hosts with terabytes of memory, hundreds of CPU cores, and
several GPUs. We chose llama.cpp because it runs inference on both CPUs and
GPUs with minimal tuning. The project also publishes container images for
AMD64 and Arm64, as well as a CUDA build. The llama.cpp project includes the
configurable `llama-bench` tool.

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
  servers, timeouts skip larger token counts and models, and a run without
  `--no-download` still exits with code 0. The Navigator shows "no data" for
  the skipped results.
- **[Downloads and Disk Space](./docs/limitations.md#downloads-and-disk-space):**
  Without `--no-download`, the models are downloaded during the run. A slow,
  failed, or timed-out download, or too little free disk space, can skip a
  model, even on a fast server and in production.

## Usage

> [!CAUTION]
> At exit, this benchmark deletes every `.gguf` and `.part` file in `/models`,
> including files that were there before the run.
>
> Do not mount a directory that holds files to keep on `/models`.

To measure the default models on the CPU, with the results in `results.jsonl`
and the log in `run.log`:

```bash
docker run --rm ghcr.io/sparecores/benchmark-llm:main > results.jsonl 2> run.log
```

The image downloads the models from Hugging Face while it runs, so it needs
network access. Before each download, it skips the model if the free space in
`/models` is less than (file size × 1.1) + 20 GiB; without a mount on
`/models`, that is the free space of Docker's data disk. With less than about
20 GiB free, it skips every model and exits with code 0 and no results. The
largest default model is \~42 GB.

This benchmark deletes each model after measuring it. At exit, it also deletes
every `.gguf` and `.part` file in `/models`, so the next run downloads the
models again. See
[Model Downloads and Disk Space](./docs/usage.md#model-downloads-and-disk-space)
for details.

To run on NVIDIA GPUs, with the NVIDIA driver and the NVIDIA Container Toolkit
on the host:

```bash
docker run --rm --gpus all ghcr.io/sparecores/benchmark-llm:main > results.jsonl
```

Only the AMD64 variant of `:main` includes the CUDA build. If the CUDA build
cannot start inside the container, for example on a non-NVIDIA GPU or with
NVIDIA driver issues, this benchmark falls back to the CPU build. See
[GPU Run](./docs/usage.md#gpu-run) for how the build is chosen and how GPU
layers work.

On hosts with NVIDIA GPUs, see
[Docker Options](./docs/usage.md#docker-options) for the recommended
`docker run` option.

To reproduce the Navigator's results, use the production tag `:llama-b4753`
instead of `:main`; see [CPU Run](./docs/usage.md#cpu-run).

Run time depends on the download speed, on the server's speed, and on how many
models and token counts fit within the timeouts. See
[Run Duration](./docs/usage.md#run-duration) for the timeouts.

### Settings

Pass options after the image name. The following options are the most common;
see the [full option reference](./docs/usage.md#options) for all options and
defaults:

- `--model-urls` replaces the default model list with URLs of GGUF (GGML
  Universal File) model files, separated by spaces and ordered from smallest to
  largest. A model split into several files is given by the URL of its first
  file (`-00001-of-00003.gguf`).
- `--models-dir` sets the download directory (default: `/models`). On exit,
  this benchmark deletes every `.gguf` and `.part` file in it, unless
  `--keep-models` is passed. A killed process (`SIGKILL`) leaves them behind.
- `--benchmark-timeout-scale` multiplies every measurement's timeout by an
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
- `backends` names the llama.cpp build, `CUDA` or `CPU`, and `n_gpu_layers`
  is the number of model layers offloaded to the GPUs, which can be 0 with the
  CUDA build. The `gpu_info`, `cpu_info`, and `n_threads`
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

Check which output lines are present, and read the reasons logged to stderr
(`run.log` in the first example). A default run prints at most 11 lines per
model: six for prompt processing and five for text generation.

When the run ends on its own, the container exits with this benchmark's exit
code, which does not show skips. Without `--no-download`, it is 0 on success
and also when this benchmark skipped models or token counts. With
`--no-download`, codes 3 to 5 mark a failed first measurement, a missing model
file, and a model too large for memory (see the
[options](./docs/usage.md#options)). An interrupted run (`docker stop`,
Ctrl+C) exits with code 0, with partial or no output, because
`resource-tracker`, the container's entry point, receives the signal and exits
with 0.

In production runs, `resource-tracker` records the resource usage and
[streams it](https://sparecores.com/article/resource-tracker-rs#streaming-to-sentinel)
to the [Spare Cores Sentinel](https://sentinel.sparecores.com/) monitoring
platform for the Spare Cores team's own use; a plain `docker run` sends
nothing to Sentinel. The resource usage is not published.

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

We selected LLMs ranging from 135 million to 70 billion parameters. Their
4-bit quantized versions use less memory and load faster than the unquantized
models.
We chose llama.cpp because it runs on CPUs and GPUs across the full range of
server types. Results from different builds are not comparable, so each build
has its own image tag: `:llama-b4753` is frozen at build `b4753` for the six
models above, and `:llama-b13326` (also `:main`) uses build `b13326`, which
supports newer model architectures such as the mixture-of-experts models
Gemma 4 26B-A4B and Qwen4 35B-A3B. Running a new build on the existing models
would need a rerun on every server type already measured, potentially costing
tens of thousands of US dollars.

Long prompts can take hours to process on slow servers. The timeouts
therefore assume a minimum speed that rises with the token count: 1 token/s may
be acceptable for a short response, but not for batch processing long inputs.
In experiments across several cloud server types, speed usually increased with
token count up to 1,024 tokens, so
[early stops](./docs/workloads.md#timeouts-and-early-stops) begin at that size.

Until December 2026, production measured all six models in one run, so speed
and download time limited how many models a server completed. In April 2025, on
an AWS [`c7g.large`](https://sparecores.com/server/aws/c7g.large), the 7B model
timed out on its first measurement
([recorded log](https://github.com/SpareCores/sc-inspector-data/blob/cf9ba716ea75e012a8f404346a5a6eb0b7868639/data/aws/c7g.large/0/llm/stderr)).
In August 2026, on a
[`c9g.48xlarge`](https://sparecores.com/server/aws/c9g.48xlarge), this
benchmark gave up downloading the 70B model at 25.7 MiB/s
([recorded log](https://github.com/SpareCores/sc-inspector-data/blob/cf9ba716ea75e012a8f404346a5a6eb0b7868639/data/aws/c9g.48xlarge/0/llm/stderr)).
See the [LLM inference speed](https://sparecores.com/article/llm-inference-speed)
article for the methodology and results in more detail. The
[Changelog](./CHANGELOG.md) lists later changes to the image.

## References

This benchmark's [Glossary](./docs/references.md) defines its own terms.
Common terms are defined in the
[Spare Cores Glossary](https://docs.sparecores.com/glossary).

## Contributing

To change or rebuild this image, see the
[contributor guide](./docs/contributors.md).
