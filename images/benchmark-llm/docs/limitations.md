# Limitations

This page describes what the llama.cpp benchmark does and does not cover.
It explains its scope and design constraints, from concurrent serving and
output quality to fixed models and builds, CPU or GPU execution, and disk requirements.

## Disclaimer: What This Benchmark Does *Not* Deliver

### Concurrent Serving

This benchmark runs one `llama-bench` process at a time, and the
[harness](../benchmark.py) sends no concurrent requests. The results show the
speed a single user gets from a model, *not* the throughput of a server that
answers many requests at once, such as a shared LLM service.

For a single user, llama.cpp is often the fastest self-hosted option, but it
does not scale as well to many concurrent requests, where vLLM is preferred.
The [vLLM benchmarks](../../../vllm-common/README.md) measure that case;
[Spare Cores Navigator](https://docs.sparecores.com/overview) does not show
their results yet.

### Output Quality

This benchmark measures speed in tokens per second. It does *not* check the
quality or accuracy of the model output.

## Scope Decisions

### Fixed Models and Build

Every run of an image tag uses the same llama.cpp build and 4-bit quantized
models. `:llama-b4753` uses build `b4753` (commit `51f311e0`) and is frozen; it
ran the six default models, from 135 million to 70 billion parameters, whose
quantized versions need much less memory and load faster. `:llama-b13326`
(also `:main`) uses build `b13326` (commit `0da2b846c`) and the same six
default models; given with `--model-urls`, it also runs newer architectures,
such as the mixture-of-experts models Gemma 4 26B-A4B and Qwen4 35B-A3B. See
[Models](./workloads.md#models) for the default list.

Other quantization levels and llama.cpp builds are not covered. Results of the
two builds are not comparable: `b13326` is faster on the same model, especially
at prompt processing. The published results show the differences between
server types within one build.

The `--model-urls` option replaces the model list for custom runs; the
results of such a run are not comparable with the Navigator's.

### CPU or GPU Results

On AMD64, this benchmark first tries the CUDA (Compute Unified Device
Architecture) build of llama.cpp, and falls back to the CPU build if it cannot
start, for example on a non-NVIDIA GPU or with NVIDIA driver issues. It does
not retry a failed GPU run with the CPU build. See
[GPU Run](./usage.md#gpu-run) and
[Docker Options](./usage.md#docker-options).

The Navigator publishes the score measured on a server type, without marking
whether it came from the GPU or the CPU. Each output line names the llama.cpp
build in `backends` (`CUDA` or `CPU`), but this field is not published. With
the CUDA build, `n_gpu_layers` gives how many layers ran on the GPUs, and it is
0 when no layer count worked; see [GPU Layers](./workloads.md#gpu-layers).

### GPU Coverage

Only NVIDIA GPUs are used, through CUDA. The Arm64 variant has no CUDA build, so
it always runs on the CPU.

When a model does not fit in GPU memory, this benchmark offloads fewer of its
layers to the GPUs, and the remaining layers stay on the CPU. Such a score
depends on both the GPU and the CPU, and `n_gpu_layers` in the output shows how
many layers were offloaded. See [GPU Layers](./workloads.md#gpu-layers).

## Design Constraints

### Missing Results

A slow server cannot spend hours on long prompts or large models, so every
measurement has a timeout. The following rules skip measurements or models:

- If the first, 16-token measurement of either task fails or times out, this
  benchmark stops: the rest of that model and all larger models are skipped.
- If a later token count fails or times out, the remaining token counts of that
  task are skipped for that model.
- If a measurement of 1,024 or more tokens takes too long to meet the next
  token count's expected speed, the remaining token counts of that task are
  skipped.
- Without `--no-download`, if a model would not finish downloading within
  `--download-timeout`, the run stops, so that model and all larger ones are
  skipped.
- Without `--no-download`, if the disk has too little free space for a model,
  only that model is skipped, and the run continues with the next model. The
  next default models are larger, so they may be skipped too.
- If the total size of a model's files times 1.2 is more than the RAM plus the
  memory of the CUDA devices, the model is not downloaded or measured (see
  [Memory Check](./usage.md#memory-check)). Without `--no-download`, the run
  continues with the next model.

In all of these cases, a run without `--no-download` exits with code 0, so a
run with missing results looks like a successful run. With `--no-download` (a
caller that runs one model per process), a failed first measurement exits with
code 3 and a model that does not fit in memory with code 5; see
[Options](./usage.md#options). See
[Timeouts and Early Stops](./workloads.md#timeouts-and-early-stops) for the
timeouts.

The Navigator shows "no data" for a missing score, because the cause is not
recorded: the server can be too slow, the run can have failed, or the model
can have been skipped.

The Navigator's LLM
[workload profile](https://docs.sparecores.com/benchmarks/workload-profile)
includes a penalty when the smaller models have scores but the larger ones are
missing, because then the larger models could not load or finish in time. For
example, as of December 2026, the AWS (Amazon Web Services)
[`c7g.large` page](https://sparecores.com/server/aws/c7g.large) has scores for
the smaller models only.

<!-- embed -->
[Workload Profiles of c7g.large](https://sparecores.com/embed/server/aws/c7g.large/workload_profile)

### Cold Disk Reads

The measurement timeouts assume that a model loads at 0.25 GiB/s (4 seconds
per GiB). A model file that is not in the page cache, for example one that a
fetcher wrote under a memory limit on a node with a slow disk, can load slower
and time out the first measurement. To avoid this, this benchmark first reads
every file of a model once (see
[Timeouts and Early Stops](./workloads.md#timeouts-and-early-stops)). On a
disk slower than 25 MiB/s, that read can still time out, and the first
measurements can too.

### Downloads and Disk Space

Without `--no-download`, the models are downloaded from Hugging Face during the
run, not built into the image, so download speed affects which models a run
reaches. Production results measured before December 2026, when production ran
all six models in one run, are affected too. In August 2026, an AWS
[`c9g.48xlarge`](https://sparecores.com/server/aws/c9g.48xlarge) downloaded at
25.7 MiB/s and gave up downloading the 70B model, whose file is \~42 GB
([recorded log](https://github.com/SpareCores/sc-inspector-data/blob/cf9ba716ea75e012a8f404346a5a6eb0b7868639/data/aws/c9g.48xlarge/0/llm/stderr)).
As of December 2026, its
[LLM scores](https://sparecores.com/server/aws/c9g.48xlarge#llm_prompt_chart)
stop at the 14B model.

<!-- embed -->
[LLM Prompt Processing of c9g.48xlarge](https://sparecores.com/embed/server/aws/c9g.48xlarge/llm_prompt)

In current production, the models are downloaded before each run, so the
download give-up and the disk check of this benchmark do not apply. A model can
still be missing when its download times out, fails, or finds too little disk
space.

Before each download, this benchmark skips the model if the free space of
`--models-dir` is less than (file size × 1.1) + 20 GiB; see
[Model Downloads and Disk Space](./usage.md#model-downloads-and-disk-space).
