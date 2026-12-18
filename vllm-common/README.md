# vLLM

The vLLM benchmarks measure how fast CPUs and NVIDIA GPUs serve LLMs under
many concurrent requests. Each run starts the
[default models](./docs/workloads.md#models) with vLLM (`vllm serve`), from the
smallest to the largest. GuideLLM sends synthetic
requests to each model's server over HTTP, from one request at a time up to
peak load. Three images run the same [harness](./benchmark.py), each on its
own hardware.

The vLLM benchmarks write one JSON line per model, workload, load stage,
metric, and statistic. The lines report the following metrics:

- **Latency:** in milliseconds, each as the 50th, 95th, and 99th percentile
  (p50, p95, p99) and the mean:
  - TTFT (Time to First Token)
  - TPOT (Time per Output Token)
  - ITL (Inter-Token Latency)
  - E2EL (End-to-End Request Latency)
- **Throughput:** each as the mean of the rate distribution that GuideLLM
  reports for a load stage, in TPS (Tokens per Second) or RPS (Requests per
  Second):
  - Output TPS: output tokens generated
  - Total TPS: prompt and output tokens
  - RPS: requests served

## Purpose

[Spare Cores Navigator](https://docs.sparecores.com/overview) publishes
empirical performance measurements for over 5000 cloud server types, among
them [LLM inference speed](../images/benchmark-llm/README.md): how fast
`llama.cpp` processes prompts and generates text for one request at a time.

The vLLM benchmarks measure LLM *serving* instead: the latency and throughput
of a vLLM server under concurrent load, from one request at a time up to peak
load. In its note on the LLM inference speed scores, the Navigator points
readers who need high concurrency to the vLLM benchmarks, but it does not
show their results yet.

The harness runs in the following images, in the order that production tries
them:

- [`benchmark-vllm-gpu`](../images/benchmark-vllm-gpu/README.md): NVIDIA GPUs
  with CUDA (Compute Unified Device Architecture) compute capability 8.0 or
  newer
- [`benchmark-vllm-cpu`](../images/benchmark-vllm-cpu/README.md): AMD64 CPUs
  with AVX2 (Advanced Vector Extensions 2) or AVX-512 (Advanced Vector
  Extensions 512), and Arm64 CPUs
- [`benchmark-vllm-cpu-avx2`](../images/benchmark-vllm-cpu-avx2/README.md):
  AMD64 CPUs with AVX2 but without AVX-512, on
  [vLLM built from source](../images/vllm-cpu-base-avx2/README.md)

Each image's own page covers what differs: its base image, its supported
hardware and startup checks, and its run command. This manual covers the
shared methodology, with CPU and GPU sections where they differ.

## Limitations

These results compare LLM serving under load. Note the following limitations
of all vLLM benchmarks; the image pages add the hardware limits of each
image:

- **[Load Follows vCPU Count](./docs/workloads.md#load-settings):**
  Concurrency, GuideLLM workers, and the number of load stages scale with the
  host's vCPU count, on GPUs too.
  - **On GPUs:** the maximum concurrency is also multiplied by the number of
    model replicas, but does not follow the GPU model or GPU memory.
  - **On CPUs:** the vLLM batch limits (`--max-num-seqs` and
    `--max-num-batched-tokens`) scale with the vCPU count as well.
- **[Data Type Follows the CPU](./docs/workloads.md#data-type):** On CPUs,
  models run in bfloat16 where the CPU supports it, and in float32
  otherwise, so two server types can serve the same model in different data
  types.
- **[vLLM Server Defaults on GPUs](./docs/workloads.md#load-settings):** On
  GPUs, vLLM runs with its own batch limits and data type. Of the vLLM server
  settings recorded in the `tuning` field of each output line, only the memory
  fraction (`gpu_memory_util`) is passed to `vllm serve`.
- **[One Thread per Physical Core](./docs/workloads.md#cpu-parallelism):** On
  CPUs, vLLM runs with one thread on each physical core, so it does not use
  the second SMT (Simultaneous Multithreading) thread of a core. The threads
  of each vLLM worker stay on one NUMA (Non-Uniform Memory Access) node.
- **[GPU Layout](./docs/workloads.md#gpu-parallelism):** Each model runs with
  the smallest layout that leaves room on each GPU for 16 full-context
  sequences, preferring one that uses every GPU, or else the smallest layout
  that fits at all.
  - **Pipeline parallelism:** the harness adds it when tensor parallelism
    alone does not fit or would leave GPUs idle. The 4-bit `bitsandbytes`
    build of [`llama-70b`](./docs/workloads.md#models), which only `--models`
    selects, uses pipeline parallelism only.
  - **Data parallelism:** the GPUs that one copy of the model does not use run
    more copies.
- **[Skipped Models and Workloads](./docs/workloads.md#cpu-memory-fit):** A
  model or workload is skipped when it does not fit in the memory of each NUMA
  node on CPUs, or of each GPU on GPUs; see also
  [GPU Memory Fit](./docs/workloads.md#gpu-memory-fit).
  - **Never on CPUs:** the 4-bit `llama-70b-awq` model and the
    [`long`](./docs/workloads.md#prompt-and-output-lengths) workload.
  - **Exit code:** the run still exits with code 0 as long as another model or
    workload wrote results. With `BENCHMARK_VLLM_KEEP_MODELS=1`, a model whose
    server fails (code 1) or that stops the run (code 3) still sets the code;
    see [Exit Codes](./docs/usage.md#exit-codes).
- **[No Failed-Request Count](./docs/usage.md#output-fields):** The lines do
  not record how many requests failed. Their scores cover the successful
  requests where GuideLLM gives separate statistics for them, and all requests
  otherwise, so a run with many failed requests looks like any other.
- **[One Host, Synthetic Prompts](./docs/workloads.md#guidellm-sweep):** The
  vLLM benchmarks measure serving latency and throughput on one host, with
  synthetic prompts of fixed lengths, sent by GuideLLM from the same container
  as the server.
  - **Not measured:** the network latency between a client and the server, and
    the quality of the model output.

## Usage

Each image's page gives its `docker run` command. Every image needs the
following:

- **Shared memory:** `--shm-size=4g`, because the vLLM benchmarks fail with
  Docker's default 64 MiB `/dev/shm`.
- **Hugging Face access token, for the gated models:** export your Hugging
  Face [access token](https://huggingface.co/docs/hub/security-tokens) as
  `HF_TOKEN` in the shell, and pass it with `-e HF_TOKEN`.
- **GPUs, for `benchmark-vllm-gpu` only:** `--gpus all`, with the NVIDIA
  driver and the NVIDIA Container Toolkit on the host.

Production also runs the container with privileged mode, host networking,
and a memory limit. See [Production Setup](./docs/usage.md#production-setup)
before comparing results with production.

The vLLM benchmarks download the models from Hugging Face while they run, and
use `HF_TOKEN` for the downloads and the model metadata. Two
[default models](./docs/workloads.md#models),
[`gemma-2b`](https://huggingface.co/google/gemma-2-2b-it) and
[`llama-8b`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), are
gated models: they need an access token from an account that has accepted
their licenses. Without such a token, the vLLM benchmarks skip them and run the
other models.

The harness downloads the models to `/models`, a Docker volume, and deletes
each one after its run; see
[Hugging Face Access and Model Cache](./docs/usage.md#hugging-face-access-and-model-cache)
for the disk space a run needs.

The harness fits the models and workloads into a 2-hour time budget. Earlier
production runs of all default models in one container, as a plain
`docker run` runs them, took from 28 minutes to 1 hour 40 minutes, before the
latency probe and `llama-70b-awq` changed the GPU runs; see
[Run Duration](./docs/usage.md#run-duration).

### Settings

Pass options after the image name, and environment variables with `-e` before
it. The following settings are the most common; see the
[full option and variable reference](./docs/usage.md#options) for all of them
and their defaults:

- `--models` replaces the default models with Hugging Face model IDs or the
  short names of the default models, separated by spaces, as in
  `--models qwen-0.5b <owner>/<model>`. It also takes `llama-70b`, the
  bitsandbytes build outside the default list.
- `BENCHMARK_VLLM_WORKLOADS` selects workloads by name, separated by
  commas, from `chat`, `rag`, and `long`.
- `BENCHMARK_VLLM_CPU_TP` and `BENCHMARK_VLLM_GPU_TP` override the
  tensor-parallel size.
- `BENCHMARK_VLLM_CPU_DP` and `BENCHMARK_VLLM_GPU_DP` override the
  data-parallel size.
- `VLLM_CPU_DTYPE` overrides the data type on CPUs (default: `bfloat16` or
  `float32`, depending on the CPU).
- `VLLM_GPU_MEMORY_UTILIZATION` sets the fraction of each GPU's memory that
  vLLM may use (default: the fraction that leaves 3 GiB of the smallest GPU
  free, between 0.5 and 0.92).
- `--plan-only` prints the host's resources and whether each model fits in
  memory, as JSON, without starting vLLM.
- `--version` prints the pinned versions, `vllm=0.27.1 guidellm=0.7.3`, and
  exits.

### Results

The process prints one JSON line to stdout per model, workload, GuideLLM load
stage, metric, and statistic. Logs go to stderr, including the load settings,
each `vllm serve` command, and the cause when a server fails to start. The
vLLM server's own log goes to a
[temporary file](./docs/usage.md#exit-codes) inside the container, not to
stdout or stderr. The main fields of each line are the following:

| Field | Meaning |
| --- | --- |
| `measurement` | The metric: `ttft`, `tpot`, `itl`, and `e2el` for latency, and `output_throughput`, `total_throughput`, and `request_throughput` for throughput |
| `percentile` | `p50`, `p95`, `p99`, or `mean` for latency, and `null` for throughput |
| `score` | The value |
| `unit` | `ms`, `tokens/sec`, or `requests/sec` |
| `model` | The short name, such as `llama-8b`; for a `--models` entry outside the default list, the last part of its Hugging Face ID |
| `model_id` | The Hugging Face model ID |
| `workload` | The workload name: `chat`, `rag`, or `long` |
| [`strategy`](./docs/workloads.md#guidellm-sweep) | The GuideLLM load stage, `synchronous`, `throughput`, or `constant` |
| `concurrency` | The mean number of concurrent requests of the stage |
| `target_rate` | The request rate of a `constant` stage, and `null` when GuideLLM gives no rate, as in production `synchronous` stages |
| `mode` | `cpu` or `gpu` |
| `arch` | `amd64` or `arm64` |
| `tensor_parallel`, `pipeline_parallel`, `data_parallel` | The model's split across the NUMA nodes or GPUs; on GPUs, `idle_gpus`, `kv_headroom_sequences`, and `layout_choice` explain the layout |
| `tuning` | The load and vLLM server settings of the run, such as the maximum concurrency in `max_concurrency` |
| `vllm_version`, `guidellm_version` | The pinned versions |

To compare servers, use the `synchronous` lines for the baseline latency and
the `throughput` lines for the peak throughput; see
[GuideLLM Sweep](./docs/workloads.md#guidellm-sweep). For example, this is the
first line that a `c8a.12xlarge` wrote in production
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/006e4d0e7b07d5788f9287e0979eb58d35509bb9/data/aws/c8a.12xlarge/0/vllm__smol_135m/stdout)),
shown over several lines:

```json
{
  "benchmark": "vllm_serving",
  "model": "smol-135m",
  "model_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
  "workload": "chat",
  "prompt_tokens": 256,
  "output_tokens": 128,
  "profile": "sweep",
  "mode": "cpu",
  "arch": "amd64",
  "max_model_len": 2048,
  "tuning_version": 9,
  "tuning": {
    "tuning_version": 9,
    "autoconfig": true,
    "sweep_size": 3,
    "max_concurrency": 74,
    "max_requests": null,
    "max_workers": 9,
    "rampup_duration": 8.0,
    "warmup": "10",
    "max_seconds_per_strategy": 80,
    "per_run_budget_sec": 240,
    "max_num_seqs": 16,
    "max_num_batched_tokens": 2048,
    "dtype": "bfloat16",
    "kv_memory_util": 0.20397299990786405,
    "gpu_memory_util": 0.92,
    "max_model_len": 2048
  },
  "model_weight_gib": 0.2506,
  "model_metadata_source": "huggingface:file-metadata+config",
  "kv_bytes_per_token_per_tp_rank": 23040,
  "runtime_memory": {},
  "avx512": true,
  "avx2_only_image": false,
  "vllm_version": "0.27.1",
  "guidellm_version": "0.7.3",
  "tensor_parallel": 1,
  "pipeline_parallel": 1,
  "data_parallel": 3,
  "omp_threads_bind": "0-15|16-31|32-46",
  "gpu_count": 0,
  "gpu_model": null,
  "total_vram_gb": 0.0,
  "strategy": "synchronous",
  "target_rate": null,
  "concurrency": 0.9998156128935187,
  "measurement": "ttft",
  "percentile": "p50",
  "score": 29.30426597595215,
  "unit": "ms"
}
```

See [Output Fields](./docs/usage.md#output-fields) for the CPU-only and
GPU-only fields. For full examples, see the production output of the following
server types:

- AWS (Amazon Web Services)
  [`c8a.12xlarge`](https://sparecores.com/server/aws/c8a.12xlarge) on CPUs
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/c8a.12xlarge/0/vllm/stdout))
- AWS [`g5.16xlarge`](https://sparecores.com/server/aws/g5.16xlarge) with one
  NVIDIA A10G GPU, before the GPU layout search and the latency probe, so
  without the layout fields
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/g5.16xlarge/0/vllm/stdout))

The process exits with code 0 even when it skipped models or workloads, so
check which lines are present in stdout and which reasons are logged to
stderr. It exits with code 1 when no model could run or no line was written;
see [Exit Codes](./docs/usage.md#exit-codes) for the other cases of code 1 and
the log messages of skipped models.

In production, [`resource-tracker`](../images/resource-tracker/README.md)
records the resource usage and
[streams it](https://sparecores.com/article/resource-tracker-rs#streaming-to-sentinel)
to the [Spare Cores Sentinel](https://sentinel.sparecores.com/) platform for
the Spare Cores team's own monitoring. The resource usage is not published. A
`docker run` without `SENTINEL_API_TOKEN` sends nothing to Sentinel.

## Workloads

Each model runs the following workloads of fixed synthetic prompt and output
lengths. The vLLM benchmarks restart `vllm serve` for each workload, with a
context length that fits it:

- **[`chat`](./docs/workloads.md#prompt-and-output-lengths):** 256 prompt
  tokens and 128 output tokens, with a context of 2,048 tokens.
- **[`rag`](./docs/workloads.md#prompt-and-output-lengths):** 1,024 prompt
  tokens and 256 output tokens, with a context of 4,096 tokens.
- **[`long`](./docs/workloads.md#prompt-and-output-lengths):** 4,096 prompt
  tokens and 512 output tokens, with a context of 8,192 tokens. Only GPU runs
  include it.

Each workload runs one GuideLLM sweep: a synchronous stage of one request at a
time, a throughput stage at the highest concurrency allowed, and, when the
time budget allows, constant-rate stages between the two. On CPUs, hosts with
fewer than 8 vCPUs run no constant-rate stages.

See [Models](./docs/workloads.md#models) for the six default models, from 135
million to 70 billion parameters. Five of them run on CPUs. See
[Run Sequence](./docs/workloads.md#run-sequence) for when a model is skipped
or stops the run.

Before it starts the server for each model, the harness does the following:

- It splits the model across the NUMA nodes and CPU cores, or across the
  GPUs; see [CPU Parallelism](./docs/workloads.md#cpu-parallelism) and
  [GPU Parallelism](./docs/workloads.md#gpu-parallelism).
- It checks that the model fits in the memory of each NUMA node or each GPU;
  see [CPU Memory Fit](./docs/workloads.md#cpu-memory-fit) and
  [GPU Memory Fit](./docs/workloads.md#gpu-memory-fit).
- It checks that the model's weights plus 20 GB fit in the free space of
  `/models`, and downloads the weights before the model's first server; see
  [Run Sequence](./docs/workloads.md#run-sequence).
- On CPUs, it picks a data type that the CPU supports; see
  [Data Type](./docs/workloads.md#data-type).
- It derives the load, and on CPUs also the vLLM batch limits, from the host's
  vCPU count; see [Load Settings](./docs/workloads.md#load-settings).

## Design History

The harness first ran fixed load settings on every host. It now derives the
load from the host's vCPU count and fits all runs into a 2-hour budget, so
that a host with hundreds of vCPUs gets more load without running for days.
The fixed settings remain as
[Legacy Settings](./docs/workloads.md#legacy-settings) for comparisons with
older results.

An early version also scaled the throughput stage's ramp-up with the vCPU
count. On hosts with more than 96 vCPUs, the ramp-up left almost no time at
peak concurrency. The ramp-up is now a share of the stage, capped at 8 seconds
on CPUs and 10 seconds on GPUs. See the [changelog](./CHANGELOG.md) for the
details of both changes.

## References

The terms of the vLLM benchmarks, such as `--max-model-len`, are defined in
this manual's [Glossary](./docs/references.md).
Common terms, such as GuideLLM, TTFT, and tensor parallelism, are defined in
the [Spare Cores Glossary](https://docs.sparecores.com/glossary).

## Contributing

To change or rebuild the vLLM images, see the
[contributor guide](./docs/contributors.md).
