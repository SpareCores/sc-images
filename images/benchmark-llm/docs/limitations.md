# Limitations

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
models. `:llama-b4753` uses build `b4753` (commit `51f311e0`) and is frozen; it ran
the six default models, widely used LLMs from 135 million to 70 billion parameters,
whose quantized versions need much less memory and load faster. `:llama-b13326`
(also `:main`) uses build `b13326` (commit `0da2b846c`) and the same default models;
with `--model-urls`, it also runs newer architectures, such as the
mixture-of-experts models Gemma 4 26B-A4B and Qwen4 35B-A3B. See
[Models](./workloads.md#models) for the default list.

Other quantization levels and llama.cpp builds are not covered. Results of the two
builds are not comparable: `b13326` is faster on the same model, especially at
prompt processing. The published results show the differences between server types
within one build.

The `--model-urls` option replaces the model list for your own runs. The
results of such a run are not comparable with the Navigator's.

### CPU or GPU Results

On AMD64, this benchmark first tries the CUDA (Compute Unified Device
Architecture) build of llama.cpp, and falls back to the CPU build if it finds no
CUDA device, for example on a non-NVIDIA GPU or with NVIDIA driver issues. See
[GPU Run](./usage.md#gpu-run).

The Navigator publishes the score measured on a server type, without marking
whether it came from the GPU or the CPU. In the output lines,
`gpu_info` is empty if only the CPU was used, but this field is not published. With a GPU
and `n_gpu_layers` 0, only prompts of 32 or more tokens used the GPU.

### GPU Coverage

Only NVIDIA GPUs are used, through CUDA. The Arm64 image has no CUDA build, so
it always runs on the CPU.

When a model does not fit in GPU memory, this benchmark offloads fewer of its
layers to the GPUs, and the remaining layers stay on the CPU. Such a score
depends on both, and `n_gpu_layers` in the output shows how many layers were
offloaded.
See [GPU Layers](./workloads.md#gpu-layers).

## Design Constraints

### Missing Results

A slow server cannot spend hours on long prompts or large models, so every
measurement has a timeout, and the following rules skip the rest of a run:

- If the first, 16-token measurement of either task fails or times out, this
  benchmark stops and skips all larger models.
- If a later token count fails or times out, the remaining token counts of that
  task are skipped for that model.
- If a measurement of 1,024 or more tokens takes too long to meet the next
  token count's expected speed, the remaining token counts of that task are
  skipped.
- If a model would not finish downloading within `--download-timeout`, the
  run stops, so that model and all larger ones are skipped.
- If the disk has too little free space for a model, only that model is
  skipped, and the run continues with the next one. The next default models
  are larger, so they are skipped too.
- If the total size of a model's files times 1.2 is more than the RAM plus the
  memory of the CUDA devices, the model is not downloaded or measured, and the run
  continues with the next one (see [Memory Check](./usage.md#memory-check)).

These paths exit with code 0, so a run with missing results looks like a
successful run. With `--no-download` (a caller that runs one model per process), a
failed first measurement exits with code 3 and a model that does not fit in memory
with code 5; see [Options](./usage.md#options). See
[Timeouts and Early Stops](./workloads.md#timeouts-and-early-stops) for the
timeouts.

The Navigator shows "no data" for a missing score, because the cause is not
recorded: the server can be too slow, the run can have failed, or the model
can have been skipped.
The Navigator's LLM workload profile includes a penalty when the smaller models
have scores but the larger ones are missing, because then the larger models
could not load or finish in time. For example, the
[AWS (Amazon Web Services) `c7g.large` page](https://sparecores.com/server/aws/c7g.large)
has scores for the smaller models only.

<!-- embed -->
[Workload Profiles of c7g.large](https://sparecores.com/embed/server/aws/c7g.large/workload_profile)

### Cold Disk Reads

The measurement timeouts assume that a model loads at 0.25 GiB/s. A model file that
is not in the page cache, for example one that a fetcher wrote under a memory limit
on a node with a slow disk, can load slower and time out the first measurement. To
avoid this, this benchmark first reads every file of a model once (see
[Timeouts and Early Stops](./workloads.md#timeouts-and-early-stops)). On a disk
slower than 25 MiB/s, that read can still time out, and the first measurements can
too.

### Downloads and Disk Space

The models are downloaded from Hugging Face during the run, not built into the
image, so download speed affects which models a run reaches. For example, an
AWS
[`c9g.48xlarge`](https://sparecores.com/server/aws/c9g.48xlarge)
downloaded at 25.7 MiB/s and gave up the 70B model, whose
file is \~42 GB
([recorded log](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/c9g.48xlarge/0/llm/stderr)).
Its [LLM scores](https://sparecores.com/server/aws/c9g.48xlarge#llm_prompt_chart)
stop at the 14B model.

<!-- embed -->
[LLM Prompt Processing of c9g.48xlarge](https://sparecores.com/embed/server/aws/c9g.48xlarge/llm_prompt)

Together, the six default models take \~58 GB of disk space, but this benchmark
needs more free space to download them all; see
[Model Downloads and Disk Space](./usage.md#model-downloads-and-disk-space).
