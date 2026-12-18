# Usage

The Docker options, Hugging Face access, and run duration of the vLLM
benchmarks, their plan and probe modes, their output fields and exit codes,
and the options and environment variables they take.

## Shared Memory, Mode, and Versions

The vLLM benchmarks fail with Docker's default 64 MiB `/dev/shm`, so pass
`--shm-size=4g`. On CPUs, when the harness runs in Docker, it logs a warning
if `/dev/shm` is smaller than 1 GiB; on GPUs, it does not warn before it
starts the server. When a vLLM server fails to start on CPUs, the error in
the log suggests `--privileged` and `--shm-size=4g`. Only `--shm-size=4g` is
required; `--privileged` matches production.

Each image's `Dockerfile` sets `BENCHMARK_VLLM_MODE`, so the
[harness](../benchmark.py) always runs in that image's mode: `gpu` in
[`benchmark-vllm-gpu`](../../images/benchmark-vllm-gpu/README.md), even
without GPUs, and `cpu` in
[`benchmark-vllm-cpu`](../../images/benchmark-vllm-cpu/README.md) and
[`benchmark-vllm-cpu-avx2`](../../images/benchmark-vllm-cpu-avx2/README.md),
even on a server with GPUs. Each image's page says which hardware it supports
and which checks it runs at startup.

To print the pinned vLLM and GuideLLM versions, run:

```bash
docker run --rm ghcr.io/sparecores/benchmark-vllm-cpu:main --version
```

It prints `vllm=0.27.1 guidellm=0.7.3`, read from the version files
[`VLLM_VERSION`](../VLLM_VERSION) and [`GUIDELLM_VERSION`](../GUIDELLM_VERSION)
built into the image. All three images take their versions from the same files
in `vllm-common/`.

## Hugging Face Access and Model Cache

The container needs network access to Hugging Face: the harness reads each
model's metadata and downloads its weights from it. Pass an
[access token](https://huggingface.co/docs/hub/security-tokens) in
`HF_TOKEN`, which the harness uses for both; production passes the host's
access token too.

The [default models](./workloads.md#models)
[`gemma-2b`](https://huggingface.co/google/gemma-2-2b-it) and
[`llama-8b`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) are gated
models, so they need an access token from an account that has accepted their
licenses. The harness needs such a token to read a gated model's metadata.
Without the token, it logs `metadata lookup failed for <model_id>`, skips the
model unless `BENCHMARK_VLLM_ALLOW_ESTIMATED_METADATA` is set, and continues
with the next model.

The harness keeps the models it downloads in `/models`, the Hugging Face
cache that the images set (`HF_HOME` and `HUGGINGFACE_HUB_CACHE`). To put the
downloads on another disk, mount a host directory there with `-v`, such as an
empty `models` directory:

> [!CAUTION]
> After each model's run, the harness deletes the model's folder in
> `/models`. If a mounted Hugging Face cache already holds a default
> model, the harness deletes that model from it.
>
> To keep an existing cache, mount an empty directory instead.

```bash
docker run --rm --shm-size=4g -e HF_TOKEN -v "$PWD/models:/models" ghcr.io/sparecores/benchmark-vllm-cpu:main > results.jsonl 2> results.log
```

If `/models` has less than 1 GB of free space at startup, the harness exits
with code 1. Before each model, it checks that the model's weights plus 20 GB
fit in the free space of `/models`, and skips the model otherwise. After a
model's run, it tries to delete the model's folder in `/models`, so a run
needs room for its largest model plus 20 GB: 49.3 GB on CPUs for `phi-4`
(29.3 GB), and 59.5 GB on GPUs for `llama-70b` (39.5 GB), which runs only
when `--models` names it. A default GPU run needs room for the weights of
`llama-70b-awq`, its largest model, plus 20 GB.
Production logs show these sizes
([CPU log](https://github.com/SpareCores/sc-inspector-data/blob/a8d9ac0b626c1f9154f7decb1edbaea417f8c229/data/aws/c5.12xlarge/0/vllm/stderr),
[GPU log](https://github.com/SpareCores/sc-inspector-data/blob/8c5e5755d5dda11efec2d0addfc728358fe80451/data/ovh/h100-380/0/vllm/stderr)).
The harness ignores deletion errors and logs the folder as removed anyway, so
a failed deletion leaves the files in `/models`, where they take up space in
later runs. The harness also caches the memory
footprint it computes for each model in `.vllm-footprints/` under `/models`.

## Run Duration

A run has a 2-hour budget, which it splits across the runnable models and
workloads; see [Time Budget](./workloads.md#time-budget). Earlier production
runs of all default models in one container, as a plain `docker run` runs
them, took the following times, before the latency probe and `llama-70b-awq`
changed the GPU runs:

| Server type | Image | Duration |
| --- | --- | --- |
| AWS (Amazon Web Services) [`c8a.large`](https://sparecores.com/server/aws/c8a.large) | `benchmark-vllm-cpu` | 28 minutes ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/c8a.large/0/vllm/meta.json)) |
| AWS [`c8a.16xlarge`](https://sparecores.com/server/aws/c8a.16xlarge) | `benchmark-vllm-cpu` | 1 hour 5 minutes ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/c8a.16xlarge/0/vllm/meta.json)) |
| AWS [`g5.16xlarge`](https://sparecores.com/server/aws/g5.16xlarge), one NVIDIA A10G GPU | `benchmark-vllm-gpu` | 1 hour 14 minutes ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/g5.16xlarge/0/vllm/meta.json)) |
| UpCloud [`GPU-32xCPU-384GB-3xL40S`](https://sparecores.com/server/upcloud/GPU-32xCPU-384GB-3xL40S), three NVIDIA L40S GPUs | `benchmark-vllm-gpu` | 1 hour 40 minutes ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/upcloud/GPU-32xCPU-384GB-3xL40S/0/vllm/meta.json)) |

The `--benchmark-timeout-scale` option takes a whole number of 1 or more, and
extends the time limit of each GuideLLM process and of each sweep, up to 240
seconds per sweep before the latency probe on GPUs; see
[Time Budget](./workloads.md#time-budget). With `BENCHMARK_VLLM_AUTOCONFIG=0`,
it also multiplies the time limit of each stage, with no 240-second cap.

## Plan and Probe Modes

The following options run part of the harness only:

- `--plan-only` prints one JSON object with the host's resources, such as its
  vCPUs, memory, NUMA (Non-Uniform Memory Access) nodes, and GPUs. For each
  model, the object shows whether it fits in memory (`runnable`) at the
  shortest workload context and, if not, why, in `reason`:

  - `unsupported serve configuration for mode`
  - `authoritative Hugging Face weight/config metadata unavailable`
  - `weight+minimum-KV footprint exceeds host resources`

  See [CPU Memory Fit](./workloads.md#cpu-memory-fit) and
  [GPU Memory Fit](./workloads.md#gpu-memory-fit). It reads the model
  metadata from Hugging Face but starts no vLLM server. On CPUs, it reads the
  host's memory, not the container's `--memory` limit. To print the plan of a
  CPU host:

  ```bash
  docker run --rm -e HF_TOKEN ghcr.io/sparecores/benchmark-vllm-cpu:main --plan-only
  ```

- `--probe-only` starts the probe model, set by `VLLM_PROBE_MODEL`
  (default: `smol-135m`, the smallest), and exits with code 0 if the server
  started, and 1 otherwise. Production uses it to choose the vLLM image; see
  [Production Setup](#production-setup).
  - **Wait:** the harness polls the server's `/health` endpoint (the health
    check) every 2 seconds, for up to 15 minutes on CPUs and 8 minutes on
    GPUs.
  - **Longer wait:** the wait is longer than in a benchmark run, because the
    server downloads the probe model within it.

  With `--plan-only` as well, a started probe server is followed by one JSON
  line on stdout for the Inspector's setup step (see
  [Production Setup](#production-setup)); a manual run does not need this
  line. In this line, `env` holds `BENCHMARK_VLLM_PER_RUN_BUDGET_SEC`, the
  per-run budget computed for the full model list (with
  `BENCHMARK_VLLM_AUTOCONFIG=0`, `env` is empty), and `skip` maps the model
  IDs that cannot run on the host (unsupported host type or insufficient
  memory) to the reason.

## Output Fields

Each JSON line has the main fields listed in
[Results](../README.md#results). The following fields are specific to CPU or
GPU runs, or read differently on each:

| Field | On CPUs | On GPUs |
| --- | --- | --- |
| `mode` | `cpu` | `gpu` |
| `avx512` | Whether an AMD64 CPU has AVX-512 (Advanced Vector Extensions 512); `null` on Arm64 | Describes CPU runs; ignore it |
| `avx2_only_image` | `true` only when `BENCHMARK_VLLM_ALLOW_AVX2_ONLY` is set, as in [`benchmark-vllm-cpu-avx2`](../../images/benchmark-vllm-cpu-avx2/README.md) | Describes CPU runs; ignore it |
| `tensor_parallel`, `data_parallel` | The model's split across the NUMA nodes; see [CPU Parallelism](./workloads.md#cpu-parallelism) | The model's split across the GPUs; see [GPU Parallelism](./workloads.md#gpu-parallelism) |
| `pipeline_parallel` | Always 1 | The number of pipeline stages of one replica: 1 unless tensor parallelism alone does not fit or would leave GPUs idle. For the non-default `llama-70b`, the smallest stage count that fits |
| `idle_gpus` | `null` | The number of GPUs the layout leaves unused. Without a `BENCHMARK_VLLM_GPU_DP` override, they are too few for another replica |
| `kv_headroom_sequences` | `null` | The number of full-context sequences that fit in the key-value cache of one replica, next to the weights |
| `layout_choice` | `null` | How the harness chose the layout; see the values below this table |
| `omp_threads_bind` | The CPUs of each vLLM worker, separated by vertical bars, such as `0-15\|16-31\|32-46` for three workers | `null` |
| `gpu_count` | 0 | The number of GPUs |
| `gpu_model`, `total_vram_gb` | Describe GPU runs; ignore them | The name of the first GPU, and the memory of all GPUs together in GiB |
| `tuning` | The GuideLLM load, and the vLLM server settings passed to `vllm serve`; see below this table | The GuideLLM load, and the vLLM server settings, of which only `gpu_memory_util` is passed to `vllm serve`; see below this table |

The `layout_choice` field has one of the following values:

- `fits_well`: the layout leaves room for 16 sequences.
- `fallback`: the layout is the smallest that fits at all.
- `override`: `BENCHMARK_VLLM_GPU_TP` or `BENCHMARK_VLLM_GPU_DP` set the
  layout.
- `none_fits`: no layout fits.

The `tuning` field holds the following:

- On CPUs: the GuideLLM load, such as `max_concurrency` and `sweep_size`, and
  the vLLM server settings `max_num_seqs`, `max_num_batched_tokens`, `dtype`,
  and `kv_memory_util`, passed to `vllm serve`; see
  [Load Settings](./workloads.md#load-settings). `gpu_memory_util` is not
  used on CPUs; `kv_memory_util` is the value passed as
  `--gpu-memory-utilization`.
- On GPUs: the GuideLLM load, and the vLLM server settings, of which only
  `gpu_memory_util` is passed to `vllm serve`, as `--gpu-memory-utilization`;
  the others are computed but not passed; see
  [On GPUs](./workloads.md#on-gpus).
  - `probe_latency_sec`: the seconds that `max_num_seqs` requests per replica
    took to finish together before GuideLLM started.
  - `sweep_size` and `max_seconds_per_strategy`: those of the run, after the
    probe.

The following fields read the same in both modes:

| Field | Meaning |
| --- | --- |
| `tuning_version` | The version of the rules that compute the `tuning` settings, 12 in the current harness, and 0 with `BENCHMARK_VLLM_AUTOCONFIG=0`. Versions 10 to 12 changed only the GPU rules, so CPU rows of versions 9 to 12 use the same settings. |
| `model_weight_gib` | The size of the model weights in GiB |
| `model_torch_dtype` | The data type in the model's configuration |
| `model_metadata_source` | Where the harness read the metadata from (`huggingface:file-metadata+config` or `declared-fallback`) |
| `kv_bytes_per_token_per_tp_rank` | The size in bytes of one token's key-value cache on each vLLM worker of a tensor-parallel group, in the serving data type on CPUs |
| `runtime_memory` | The key-value cache sizes read from the server's log; see below this table |

The `runtime_memory` field holds the following lists, each with one value per
matching line of the server's log, such as `[4.25]`; a list is left out when
the log has no match, and the field is empty when the log has none:

- `kv_cache_gib_per_worker`: the key-value cache size per vLLM worker in GiB
- `kv_cache_tokens_per_worker`: the same size in tokens
- `suggested_kv_cache_memory_bytes`: the `--kv-cache-memory-bytes` value that
  vLLM suggests

Where GuideLLM gives separate statistics of successful requests for a
metric, the scores of that metric cover only those requests; otherwise, they
cover all requests, failed ones included. The output does not record how many
requests failed.

## Exit Codes

Exit code 0 does not mean that every model ran, so check which lines are
present in stdout and which of the messages below are in stderr. The harness
exits with one of the following codes:

- **0:** it wrote at least one JSON line, even if it skipped models or
  workloads, or stopped early.
- **1:** one of the following cases applies:
  - `/models` has less than 1 GB of free space.
  - The `guidellm` command is missing.
  - No model could run, for example because none fits in memory.
  - No JSON line was written.
  - On GPUs, any visible GPU has a compute capability below 8.0; see
    [GPU Requirements](../../images/benchmark-vllm-gpu/README.md#gpu-requirements)
    in `benchmark-vllm-gpu`.
  - With `BENCHMARK_VLLM_KEEP_MODELS=1`, the server of a model did not become
    healthy. The caller records the failure of that model and runs the next
    ones.
- **3:** with `BENCHMARK_VLLM_KEEP_MODELS=1`, a model stopped the run
  because its peak output throughput was below the minimum, or the 2-hour
  limit was reached, so the caller skips the remaining models.
  - **Without that variable:** the run stops at the same point and exits with
    code 0 if it wrote a JSON line.

The following messages in stderr explain a skipped model or an early stop:

- `metadata lookup failed for <model_id>`: the model's Hugging Face metadata
  could not be read; see
  [Hugging Face Access and Model Cache](#hugging-face-access-and-model-cache).
- `Skipping <model> — insufficient memory`: the model does not fit in the
  memory of each NUMA node or each GPU; see
  [CPU Memory Fit](./workloads.md#cpu-memory-fit) and
  [GPU Memory Fit](./workloads.md#gpu-memory-fit).
- `Skipping <model> — GPU-only serve config on CPU (e.g. bitsandbytes)`: on
  CPUs, `--models` named `llama-70b`, which runs on GPUs only; see
  [Models](./workloads.md#models).
- `Skipping <model> — insufficient disk space`: the model's weights plus 20 GB
  do not fit in the free space of `/models`; see
  [Hugging Face Access and Model Cache](#hugging-face-access-and-model-cache).
- `weight file list failed for <model>` or
  `weight download failed for <model>`, as a warning: the harness could not
  download the weights before starting the server. The server starts anyway
  and downloads them itself; see [Run Sequence](./workloads.md#run-sequence).
- `Server failed to become healthy for <model>; stopping ladder`: the model's
  server did not start, and no larger model runs; see
  [Run Sequence](./workloads.md#run-sequence).
- `Skipping <model> workload=<name> — insufficient KV cache headroom`: the
  workload's key-value cache did not fit in memory, or, on GPUs, the layout
  needs more GPUs than the host has; see
  [CPU Memory Fit](./workloads.md#cpu-memory-fit) and
  [GPU Memory Fit](./workloads.md#gpu-memory-fit).
  - **Too many GPUs:** for example after too high a `BENCHMARK_VLLM_GPU_TP` or
    `BENCHMARK_VLLM_GPU_DP`.
  - **Line before it:** on GPUs, the line follows
    `No GPU layout fits <model> max_model_len=<n>` or
    `GPU resource plan rejected <model> max_model_len=<n> plan=<dict>`.
- `Overall timeout reached`: the run reached its 2-hour stop, and the
  remaining models did not run; see [Time Budget](./workloads.md#time-budget).

Each vLLM server writes its log to `/tmp/vllm-serve-*.log` in the container.
The harness does not delete these logs; `--rm` removes them with the
container. The ERROR line of a failed server quotes up to six matched error
lines and the last eight lines of that log.

## Production Setup

The [Inspector](https://docs.sparecores.com/overview#how-it-works) of
Spare Cores Navigator runs the three vLLM images with the following settings:

| Setting | Production | Plain `docker run` |
| --- | --- | --- |
| Image | [`benchmark-vllm-gpu`](../../images/benchmark-vllm-gpu/README.md) first, then [`benchmark-vllm-cpu`](../../images/benchmark-vllm-cpu/README.md), then [`benchmark-vllm-cpu-avx2`](../../images/benchmark-vllm-cpu-avx2/README.md); see the rules below the table | Only the image passed to `docker run`, with no setup step first and no fallback to another image |
| GPUs | All GPUs | As passed with `--gpus` |
| Shared memory | 4 GiB | 64 MiB, unless `--shm-size` is passed |
| Privileges | Privileged | Not privileged, unless `--privileged` is passed |
| Networking | Host networking | Docker's default bridge network, unless `--network host` is passed |
| Memory limit | 85% of the memory that Kubernetes can allocate on the node | None, unless `--memory` is passed |
| Environment | The host's `HF_TOKEN` and the `resource-tracker` settings, among other task settings | As passed with `-e`, such as `-e HF_TOKEN`, without the `resource-tracker` settings |
| Other tasks | Not run in parallel with other benchmarks | Whatever else runs on the host at the same time |

Production picks the image as follows:

- The GPU image is skipped on servers without GPUs or with GPUs below compute
  capability 8.0, and `benchmark-vllm-cpu-avx2` is skipped on Arm64.
- Each image first runs a setup step with `--probe-only --plan-only`.
- The first image whose setup step succeeds runs the benchmark, with no
  fallback after that.

To come close to the memory limit, pass `--memory=<limit>`, with `<limit>` set
to 85% of the host's memory and written with a unit: for example, on a host
with 40 GiB, pass `--memory=34g`.

With `--network host`, the vLLM server listens on port 8000 of the host, so
that port must be free. The port cannot be changed.

Production stores the results of all three images in one folder per model,
`data/<vendor>/<server>/<variant>/vllm__<model>/`, such as `vllm__llama_8b`, of
[`sc-inspector-data`](https://github.com/SpareCores/sc-inspector-data), where
`<variant>` is a numbered folder, `0` for most server types. The task tries the
fastest image first, so the result of a server type comes from the fastest
image that runs on it.

To learn how the Navigator runs the images, see
[Under the hood](https://docs.sparecores.com/under-the-hood/).

## Options

Pass the following options after the image name. See
[Environment Variables](#environment-variables) for the settings passed with
`-e`.

| Option | Meaning | Default |
| --- | --- | --- |
| `--models` | Hugging Face model IDs, or short names of the [default models](./workloads.md#models), to run instead of the default models, separated by spaces, as in `qwen-0.5b <owner>/<model>`; the non-default `llama-70b` (bitsandbytes build) is also a short name | The six default models on GPUs, and the five that run on CPUs |
| `--benchmark-timeout-scale` | Whole number of 1 or more that multiplies the time limits of GuideLLM and of each sweep; see [Time Budget](./workloads.md#time-budget) | `1` |
| `--probe-only` | Start the probe model, wait for its health check, and exit | Off |
| `--plan-only` | Print the host's resources and whether each model fits in memory, as JSON, without starting vLLM | Off |
| `--version` | Print the pinned vLLM and GuideLLM versions and exit | Off |

## Environment Variables

A default marked "legacy" applies with `BENCHMARK_VLLM_AUTOCONFIG=0`; see
[Legacy Settings](./workloads.md#legacy-settings). If a row lists two
variables and both are set, the first wins.

| Variable | Meaning | Default |
| --- | --- | --- |
| `HF_TOKEN` | Hugging Face access token for the model metadata and downloads | Unset |
| `BENCHMARK_VLLM_MODE` | `gpu` or `cpu` mode | Set by each image |
| `BENCHMARK_VLLM_WORKLOADS` | Comma-separated workload names; a value that matches no workload of the mode, such as `long` on CPUs, runs all of them | `chat,rag,long` on GPUs, `chat,rag` on CPUs |
| `BENCHMARK_VLLM_AUTOCONFIG` | `0`, `false`, or `no` uses the legacy static settings | `1` |
| `BENCHMARK_VLLM_PER_WORKLOAD_SERVER` | Restart vLLM for each workload with its context length; `0`, `false`, or `no` turns this off, so one server with the context length of the longest workload runs all workloads | Same as `BENCHMARK_VLLM_AUTOCONFIG` |
| `BENCHMARK_VLLM_ALLOW_ESTIMATED_METADATA` | Any non-empty value, even `0`, runs a model with the size estimated from the parameter count in the default model table when its Hugging Face metadata cannot be read | Unset, so the model is skipped |
| `BENCHMARK_VLLM_VCPUS` | Host vCPU count used for the load settings | The CPUs the process may run on |
| `BENCHMARK_VLLM_MAX_NUM_SEQS` | Passed to vLLM as `--max-num-seqs`; on GPUs, also the latency probe's requests per replica | Computed on CPUs; unset on GPUs, so vLLM's default |
| `BENCHMARK_VLLM_MAX_NUM_BATCHED_TOKENS` | Passed to vLLM as `--max-num-batched-tokens` | Computed on CPUs; unset on GPUs, so vLLM's default |
| `BENCHMARK_VLLM_RAMPUP` | Ramp-up of the throughput stage in seconds | Computed |
| `BENCHMARK_VLLM_ALLOW_AVX2_ONLY` | On CPUs: `1`, `true`, or `yes` sets `avx2_only_image` to `true` in the results | Unset; `true` in `benchmark-vllm-cpu-avx2` |
| `BENCHMARK_VLLM_CPU_TP`, `VLLM_CPU_TENSOR_PARALLEL_SIZE` | On CPUs: tensor-parallel size | The NUMA node count if it divides the model's attention heads, otherwise 1 |
| `BENCHMARK_VLLM_CPU_DP`, `VLLM_CPU_DATA_PARALLEL_SIZE` | On CPUs: data-parallel size | Computed; see [CPU Parallelism](./workloads.md#cpu-parallelism) |
| `VLLM_CPU_OMP_THREADS_BIND` | On CPUs: CPUs of each vLLM worker; any value other than `auto` is passed to vLLM as is | `auto`, set by the CPU images, so the harness computes it |
| `BENCHMARK_VLLM_NUMA_NODES` | On CPUs: NUMA node count | Read from the host |
| `BENCHMARK_VLLM_CPU_TOPOLOGY` | On CPUs: logical CPUs of each NUMA node, as CPU lists separated by vertical bars | Read from the host |
| `BENCHMARK_VLLM_CPU_PHYSICAL_TOPOLOGY` | On CPUs: one logical CPU per physical core of each NUMA node, in the same format | Read from the host |
| `VLLM_CPU_GPU_MEMORY_UTILIZATION` | On CPUs: value of `--gpu-memory-utilization` for each vLLM worker | Computed |
| `VLLM_CPU_KVCACHE_SPACE` | On CPUs: passed to vLLM, the key-value cache size of its CPU backend in GiB | Unset |
| `VLLM_CPU_DTYPE` | On CPUs: value of `--dtype` | `bfloat16` or `float32`, depending on the CPU |
| `BENCHMARK_VLLM_GPU_TP`, `VLLM_GPU_TENSOR_PARALLEL_SIZE` | On GPUs: tensor-parallel size; the harness does not check it against the model's head counts, and only logs a warning when it exceeds the GPU count | Chosen by the layout search; ignored for the non-default `llama-70b`; see [GPU Parallelism](./workloads.md#gpu-parallelism) |
| `BENCHMARK_VLLM_GPU_DP`, `VLLM_GPU_DATA_PARALLEL_SIZE` | On GPUs: data-parallel size | The GPU count / (tensor-parallel size × pipeline-parallel size) |
| `VLLM_GPU_MEMORY_UTILIZATION` | On GPUs: value of `--gpu-memory-utilization`, also used by the memory fit check; with `BENCHMARK_VLLM_AUTOCONFIG=0`, vLLM gets a fixed 0.90, and this variable applies to the fit check only | `1 - 3 GiB / memory of the smallest GPU`, rounded down to 2 decimals, at most `0.92` and at least `0.5`; see [GPU Memory Fit](./workloads.md#gpu-memory-fit) |
| `BENCHMARK_VLLM_PER_RUN_BUDGET_SEC` | Fixed time budget of each model and workload run in seconds, instead of the one computed from the models of this run | Computed |
| `BENCHMARK_VLLM_KEEP_MODELS` | `1`: an external fetcher owns the model files, so the harness neither downloads nor deletes them (the config lookups of the plan use a temporary cache, not `/models`), and exits with code 3 when a model stops the run, so the caller skips the remaining models, or with code 1 when its server does not become healthy; see [Exit Codes](#exit-codes) | Unset |
| `VLLM_PROBE_MODEL` | Model of `--probe-only` | `smol-135m` |
| `VLLM_PROBE_HEALTH_TIMEOUT_CPU_SEC` | On CPUs: health check wait of `--probe-only` in seconds | `900` |
| `VLLM_PROBE_HEALTH_TIMEOUT_GPU_SEC` | On GPUs: health check wait of `--probe-only` in seconds | `480` |
| `GUIDELLM_CPU_SWEEP_SIZE`, `GUIDELLM_GPU_SWEEP_SIZE`, `GUIDELLM_SWEEP_SIZE` | Number of sweep stages, at least 2; the CPU or GPU variable applies in its mode, and wins over `GUIDELLM_SWEEP_SIZE` | Computed; legacy: 3 |
| `GUIDELLM__MAX_CONCURRENCY` | Maximum concurrent requests | Computed |
| `GUIDELLM__MAX_WORKER_PROCESSES` | GuideLLM worker processes | Computed |
| `GUIDELLM_MAX_REQUESTS`, `GUIDELLM_MAX_REQUESTS_CPU` | Adds a request cap (`max_requests` constraint) to each GuideLLM stage; with `BENCHMARK_VLLM_AUTOCONFIG=0`, only `GUIDELLM_MAX_REQUESTS_CPU` applies on CPUs | Unset; legacy: 25 on CPUs, 120 on GPUs |
| `GUIDELLM_PROFILES`, `GUIDELLM_CPU_PROFILES` | Any of `legacy`, `sync-throughput`, or `sync` (all three do the same) runs one synchronous and one throughput stage instead of a sweep, with autoconfig on or off; the CPU variable applies on CPUs only | Unset |
| `GUIDELLM_THROUGHPUT_RATE` | Concurrency of the throughput stage; applies only with `GUIDELLM_PROFILES` or `GUIDELLM_CPU_PROFILES` | `8` on CPUs, `16` on GPUs |
| `TRACKER_QUIET` | Quiet output of `resource-tracker` | `true`, set by the images |
