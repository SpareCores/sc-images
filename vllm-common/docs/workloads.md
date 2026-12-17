# Workloads

How a run of the vLLM benchmarks works: its prompts, models, run sequence,
GuideLLM sweep, load settings, and time budget, and how the harness fits each
model to the CPUs or GPUs and their memory.

## Prompt and Output Lengths

Each workload sends synthetic prompts of a fixed length and requests a fixed
number of output tokens. The harness starts `vllm serve` with a context
length (`--max-model-len`) that fits the workload. A shorter context length
needs a smaller key-value cache:

| Workload | Prompt tokens | Output tokens | Context length | Runs on |
| --- | --- | --- | --- | --- |
| `chat` | 256 | 128 | 2,048 | CPUs and GPUs |
| `rag` | 1,024 | 256 | 4,096 | CPUs and GPUs |
| `long` | 4,096 | 512 | 8,192 | GPUs only |

Set `BENCHMARK_VLLM_WORKLOADS` to run fewer workloads, as in
`BENCHMARK_VLLM_WORKLOADS=chat`.

## Models

The six default models run from smallest to largest:

| Short name | Hugging Face model | Parameters | Attention heads |
| --- | --- | --- | --- |
| `smol-135m` | `HuggingFaceTB/SmolLM2-135M-Instruct` | 135 million | 9 |
| `qwen-0.5b` | `Qwen/Qwen2.5-0.5B-Instruct` | 0.5 billion | 14 |
| `gemma-2b` | `google/gemma-2-2b-it` | 2 billion | 8 |
| `llama-8b` | `meta-llama/Llama-3.1-8B-Instruct` | 8 billion | 32 |
| `phi-4` | `microsoft/phi-4` | 14 billion | 40 |
| `llama-70b-awq` | `casperhansen/llama-3.3-70b-instruct-awq` | 70 billion | From its `config.json` |

The `gemma-2b` and `llama-8b` models are gated models; see
[Hugging Face Access and Model Cache](./usage.md#hugging-face-access-and-model-cache).
The head counts above are fallbacks: the harness reads each model's head count
from its `config.json` on Hugging Face first.

The `llama-70b-awq` model is 4-bit quantized with AWQ (Activation-aware
Weight Quantization). It can use tensor parallelism, and it runs on GPUs only,
so five default models run on CPUs. On CPUs, `--models llama-70b-awq` skips
the model without a log line; with no other model, the run exits with code 1.

The `--models` option replaces this list with Hugging Face model IDs or the
short names above, or the short name of a model outside the default list:

| Short name | Hugging Face model | Parameters |
| --- | --- | --- |
| `llama-70b` | `unsloth/Llama-3.3-70B-Instruct-bnb-4bit` | 70 billion |

The `llama-70b` model is 4-bit quantized with `bitsandbytes`, and vLLM serves
it with `--quantization bitsandbytes --load-format bitsandbytes`. The harness
treats these serve options as GPU-only, so it never runs that model on CPUs.
Unlike `llama-70b-awq`, it cannot use tensor parallelism.

## Run Sequence

For each model, the harness first checks that the model fits in memory; see
[CPU Memory Fit](#cpu-memory-fit) and [GPU Memory Fit](#gpu-memory-fit). It
then checks that the model's weights plus 20 GB fit in the free space of
`/models`; see
[Hugging Face Access and Model Cache](./usage.md#hugging-face-access-and-model-cache).
Then it runs the following steps for each workload:

1. Computes the [load settings](#load-settings) for the workload's context
   length.
2. Skips the workload if the model's memory plan for that context length does
   not fit.
3. Before the model's first workload that passes step 2, downloads the
   model's weight files from Hugging Face to `/models`, for up to 30 minutes.
   - **Health check:** the download does not count toward the server's health
     check wait (the wait for its `/health` endpoint, which the harness polls
     every 2 seconds).
   - **Failure:** if the download fails, the harness logs a warning and starts
     the server anyway, and the server downloads the files itself.
4. Starts `vllm serve` and waits for its health check, up to 10 minutes on
   CPUs and 5 minutes on GPUs.
5. Runs one [GuideLLM sweep](#guidellm-sweep), and converts its results into
   JSON lines.
6. Stops the server: it sends `SIGTERM` to the server's process group, and
   `SIGKILL` after 30 seconds.

With [`BENCHMARK_VLLM_PER_WORKLOAD_SERVER`](./usage.md#environment-variables)
off (the default of [legacy runs](#legacy-settings)), the harness instead
starts one server per model, at the context length of its longest workload,
runs all workloads on it, and stops it after the last one.

After the model's runs, the harness deletes the model's cache from `/models`,
even when the model failed.

With `BENCHMARK_VLLM_KEEP_MODELS=1`, an external fetcher owns the model files,
so the harness skips the disk check, the download in step 3, and the cache
deletion; see [Environment Variables](./usage.md#environment-variables).

The following rules skip models or stop the run early:

- If a model does not fit in memory, it is skipped, and the run continues with
  the next model.
- If a model's weights plus 20 GB do not fit in the free space of `/models`,
  it is skipped, and the run continues with the next model.
- If a model's server fails its health check, the run stops, and no larger
  model is tried.
- If a model's highest mean output throughput is above 0 but below 1 token per
  second, the run stops after that model.
- If a GuideLLM run fails or times out, the harness still writes the lines
  of any partial results that GuideLLM saved.

In all of these cases, the run exits with code 0 as long as it wrote at least
one JSON line; see [Exit Codes](./usage.md#exit-codes).

## GuideLLM Sweep

GuideLLM runs in the same container as the vLLM server and sends its requests
to `http://127.0.0.1:8000` through vLLM's OpenAI-compatible
`/v1/completions` endpoint, so the results include no network latency between
hosts. The prompts are synthetic text of the workload's token counts. GuideLLM
generates them from a fixed random seed (42), the starting value of its random
number generator, so every run sends the same prompts.

The sweep size, `N`, is the number of load stages in a GuideLLM sweep. The
output records each stage as a `strategy`:

1. `synchronous`: one request at a time, for the baseline latency.
2. `throughput`: as many concurrent requests as the maximum concurrency
   allows, for the peak throughput.
3. `constant`: `N - 2` stages at constant request rates between the
   synchronous and throughput stages.

Each stage stops at its time limit, and the throughput stage ramps up its
concurrency at the start. By default, a stage has a request cap only when
`GUIDELLM_MAX_REQUESTS` or `GUIDELLM_MAX_REQUESTS_CPU` sets one. See
[Legacy Settings](#legacy-settings) for the caps of legacy runs. The
GuideLLM command and its options are in the [harness](../benchmark.py).

For example, on an AWS (Amazon Web Services)
[`c8a.12xlarge`](https://sparecores.com/server/aws/c8a.12xlarge) CPU server,
each sweep had a size of 3, with 80 seconds per stage
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/c8a.12xlarge/0/vllm/stdout)).

Before the latency probe, on an AWS
[`g5.16xlarge`](https://sparecores.com/server/aws/g5.16xlarge)
with one NVIDIA A10G GPU, the `chat` sweep had a size
of 6: one synchronous, one throughput, and four constant-rate stages
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/g5.16xlarge/0/vllm/stdout)).

## Load Settings

By default (`BENCHMARK_VLLM_AUTOCONFIG=1`), the harness uses the host's vCPU
count (`v`) to set the GuideLLM load for both CPU and GPU runs. On GPUs, it
also multiplies the maximum concurrency by the number of model replicas; see
[GPU Parallelism](#gpu-parallelism). It does not derive the load from the GPU
model or GPU memory. Set
`BENCHMARK_VLLM_VCPUS` to use a different vCPU count. Each output line's
`tuning` object records the settings below. See
[Environment Variables](./usage.md#environment-variables) to override them.

### On CPUs

On CPUs, the harness uses the following formulas for the load, where
`workers`, the number of vLLM workers, is the tensor-parallel size times the
data-parallel size:

- **Maximum concurrency:** max(`min_concurrency`, (6 × `v`^0.65) rounded down),
  where `min_concurrency` is max(1, min(32, 4 × `v`), 4 × `workers`)
- **GuideLLM worker processes:** max(1, min(32, `v`,
  (`max_concurrency` / 8) rounded down))
- **Sweep size:** max(2, min(4, 2 + (log₂(`v`) / 3) rounded down)), that is, 2
  below 8 vCPUs, 3 from 8 to 63 vCPUs, and 4 from 64 vCPUs, then reduced (to
  no less than 2) as long as the stages would otherwise be shorter than their
  minimum
- **Seconds per stage:** the [time limit](#time-budget) of the sweep divided
  by the sweep size, at most 240 seconds, and at least 25 seconds for `chat`
  and 44 seconds for `rag`, a minimum that grows with the context length
- **Throughput-stage ramp-up:** 15% of the seconds per stage, between 2 and 8
  seconds, and short enough to leave at least 25 seconds of the stage at peak
  concurrency
- **Warmup:** `10`, passed to GuideLLM as `warmup`

On CPUs, the harness also computes the following vLLM server settings and
passes them to `vllm serve`:

- **`--max-num-seqs`:** the most requests that vLLM processes at once, with
  the rest waiting in a queue; it grows sub-linearly with `v`, and is capped
  by the CPU cores of each vLLM worker and by the key-value cache that fits in
  memory
- **`--max-num-batched-tokens`:** the most tokens, prompt and generated
  together, that vLLM processes in one step:
  min(`max_model_len`, max(2048, (64 × √`v`) rounded down)), where
  `max_model_len` is the workload's context length
- **`--dtype`:** the data type; see [Data Type](#data-type)
- **`--gpu-memory-utilization`:** the memory fraction of each vLLM worker; see
  [CPU Memory Fit](#cpu-memory-fit)
- **`--tensor-parallel-size` and `--data-parallel-size`:** see
  [CPU Parallelism](#cpu-parallelism)

### On GPUs

On GPUs, the harness uses the following formulas for the load:

- **Maximum concurrency:** max(64, (8 × `v`^0.60) rounded down)
- **GuideLLM worker processes:**
  min(max(8, (3 × √`v`) rounded down), max(4, `v`))
- **Sweep size:** max(2, min(3 + (log₂(`v`) / 2) rounded down,
  6 + (log₂(`v`) / 3) rounded down)), then reduced until the sweep fits the
  [time budget](#time-budget) of the run
- **Seconds per stage:** the [time limit](#time-budget) of the sweep divided
  by the sweep size, at least
  max(25, 22 × `max_model_len` / 2048), and at most 240 before the latency
  probe
- **Latency probe:** after the server is healthy and before GuideLLM, the
  harness sends requests of the workload's lengths at once and measures the
  seconds until all finish:
  - **Requests:** as many as the `max_num_seqs` value of `tuning` times the
    number of replicas. On GPUs, that value is not passed to vLLM unless
    `BENCHMARK_VLLM_MAX_NUM_SEQS` sets it.
  - **Result:** the seconds, recorded as `probe_latency_sec` in `tuning`.
  - **Longer stages:** GuideLLM's throughput stage queues more requests than
    that and sees a longer latency, so a stage must last 5 times the probe.
    When it does not, the stage gets that length, at most 600 seconds divided
    by the sweep size.
  - **Smaller sweep:** the sweep shrinks first to keep the run budget, down to
    two stages. With two stages, the run may exceed its budget, up to 600
    seconds of stages.
  - **No shorter stages:** a stage never gets shorter, and a sweep size set
    with `GUIDELLM_GPU_SWEEP_SIZE` or `GUIDELLM_SWEEP_SIZE` stays.
  - **Failures:** a failed probe leaves the settings unchanged, and a timeout
    (300 seconds) counts as 300 seconds.
  - **When it runs:** on GPUs only, and not with
    `BENCHMARK_VLLM_AUTOCONFIG=0`.
  - **Examples:** a model with a probe of a few seconds keeps its stages. The
    bitsandbytes `llama-70b` on four GPUs took 28 to 112 seconds, before
    `llama-70b-awq` became the default.
- **Throughput-stage ramp-up in seconds:**
  min(10, max(2, 0.15 × seconds per stage before the latency probe)); the
  `autoconfig` log line also shows the values from before the probe
- **Warmup:** `0.05`, so GuideLLM leaves the first 5% of each stage out of
  the results, to exclude startup effects
  ([GuideLLM](https://github.com/vllm-project/guidellm/blob/v0.7.3/README.md))

Production runs before the latency probe and `llama-70b-awq` used the
following settings. The workload columns give the sweep size times the
seconds per stage:

| Server type | vCPUs | Maximum concurrency | GuideLLM workers | `chat` | `rag` | `long` |
| --- | --- | --- | --- | --- | --- | --- |
| AWS `g5.16xlarge` | 64 | 97 | 24 | 6 x 40s | 5 x 48s | 2 x 120s |
| AWS `g5.8xlarge` | 32 | 64 | 16 | 5 x 48s | 5 x 48s | 2 x 120s |

The `long` workload also ran two stages of 120 seconds on the UpCloud
[`GPU-32xCPU-384GB-3xL40S`](https://sparecores.com/server/upcloud/GPU-32xCPU-384GB-3xL40S)
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/upcloud/GPU-32xCPU-384GB-3xL40S/0/vllm/stdout)).
The `long` workload's minimum of 88 seconds per stage leaves room for only two
stages in the sweep's time limit of 240 seconds.

On GPUs, the harness also computes the vLLM server settings `max_num_seqs`,
`max_num_batched_tokens`, `dtype`, and `kv_memory_util`, and records them in
the `tuning` object, but does not pass them to `vllm serve`, which uses its
own defaults. Set `BENCHMARK_VLLM_MAX_NUM_SEQS` or
`BENCHMARK_VLLM_MAX_NUM_BATCHED_TOKENS` to pass `--max-num-seqs` or
`--max-num-batched-tokens`.

## Time Budget

A run has an overall budget of 2 hours. The harness splits it as follows:

1. It reserves 600 seconds. It also reserves time for each server start, one
   per runnable model and workload: 120 seconds on CPUs and 60 seconds on GPUs.
2. It divides the rest by the number of sweeps, one per model and workload.
3. It limits each sweep to 45 to 240 seconds. On GPUs, the latency probe can
   lengthen it later, up to 600 seconds; see [On GPUs](#on-gpus).

For example, on the `g5.16xlarge`, the log shows
`overall=7200s reserve=1320s runs=12 per_run=240s`
([recorded log](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/g5.16xlarge/0/vllm/stderr)).

Before it starts each model, workload, and GuideLLM process, the harness
checks the elapsed time. After 2 hours, it starts nothing new: it logs
"Overall timeout reached" before the next model, and the models it has not
reached do not run. This early stop can happen, for example, when the
45-second minimum per sweep pushes the plan past 2 hours.

The `--benchmark-timeout-scale` option takes a whole number, and values below
1 act as 1. It multiplies the following limits:

- The time limit of each sweep, up to 240 seconds, so its stages get longer
  only when the unscaled limit was below 240 seconds.
- The time limit of each GuideLLM process.
- With `BENCHMARK_VLLM_AUTOCONFIG=0`, the time limit of each stage.

## CPU Parallelism

On CPUs, the harness does not run one vLLM worker across the whole host. It
splits each model across the NUMA (Non-Uniform Memory Access) nodes and CPU
cores as follows:

- **Tensor parallelism:** The tensor-parallel size is the NUMA node count when
  that count divides the model's attention head count, and 1 otherwise.
- **Data parallelism:** The data-parallel size is the number of model
  replicas, each with a full copy of the weights. The harness sets it as
  follows:
  - At least one replica per NUMA node when the tensor-parallel size is below
    the NUMA node count.
  - On every host, more replicas if physical core count / (tensor-parallel
    size × cores per worker for the model size) gives more; see the table
    below.
  - At most 32 replicas, and only as many as fit in the memory of each NUMA
    node.
- **Thread binding:** The harness sets `VLLM_CPU_OMP_THREADS_BIND` to an
  explicit CPU list for each worker, with one logical CPU per physical core,
  all from one NUMA node. A `VLLM_CPU_OMP_THREADS_BIND` value other than
  `auto` replaces these lists.
  - **SMT siblings:** the harness finds the SMT (Simultaneous Multithreading)
    siblings of each core in sysfs (`thread_siblings_list`) and leaves them
    out.
  - **Frontend CPU:** on hosts with at least 2 vCPUs, it keeps one CPU free for
    the server's frontend process.

The cores per worker depend on the model size:

| Model size | Physical cores per worker |
| --- | --- |
| Up to 0.5 billion parameters | 16 |
| Up to 2 billion parameters | 32 |
| Up to 8 billion parameters | 64 |
| Larger | 128 |

For example, on the `c8a.12xlarge`, `smol-135m` ran as three replicas: 48
physical cores divided by 16 cores per worker. They were bound to
`0-15|16-31|32-46`, that is, 16, 16, and 15 cores, with one CPU left for the
frontend
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/c8a.12xlarge/0/vllm/stdout)).

## GPU Parallelism

On GPUs, the harness does not always use every GPU of the server. A layout has
three sizes: the tensor-parallel size (`tp`) and the number of pipeline stages
(`pp`) of one copy of the model, and the number of copies (`dp`). One copy uses
`tp × pp` GPUs. The harness picks the layout for each workload's context length
as follows:

- **Candidates:**
  - **Tensor-parallel sizes:** all sizes from 1 up to the GPU count that
    divide the model's attention head count, its key-value head count, and its
    intermediate size (`intermediate_size` in `config.json`, when the config
    gives it), not only powers of two.
    Unknown head counts allow a tensor-parallel size of 1 only.
  - **Pipeline-parallel sizes:** any size up to the GPU count and the layer
    count.
  - **World size:** a layout's *world size* is its tensor-parallel size times
    its pipeline-parallel size.
  - **`llama-70b`:** the 4-bit build, which only `--models` selects, is
    quantized with `bitsandbytes`, and vLLM does not support tensor
    parallelism for such a pre-quantized checkpoint, so it uses pipeline
    stages only.
- **Fitting well:** a layout *fits well* when each GPU holds its share of the
  weights plus the key-value cache of 16 full-context sequences (see
  [GPU Memory Fit](#gpu-memory-fit)). The 16 sequences match the lower bound
  of the `max_num_seqs` value that the harness computes for GPUs at a context
  length of 2,048 tokens and records in `tuning`.
- **Choice:** the harness takes the first layout that meets one of the
  following conditions, checked in order:

  1. It fits well, and its world size divides the GPU count, so that no GPU
     is idle.
  2. It fits well.
  3. It fits at all, and its world size divides the GPU count.
  4. It fits at all.

  Each step takes the smallest world size, tensor parallelism before pipeline
  parallelism at the same size, so pipeline parallelism is used only when it
  is needed or uses the GPUs better.
- **Server options:** the server starts with
  `--tensor-parallel-size <size> --gpu-memory-utilization <fraction>`, where
  the fraction is described in [GPU Memory Fit](#gpu-memory-fit), plus
  `--pipeline-parallel-size <stages>` when the stage count is above 1.
- **No fit:** the harness skips the workload before any server starts and
  logs `No GPU layout fits <model> max_model_len=<n>`.
- **No fit with one server:** without a per-workload server
  ([`BENCHMARK_VLLM_PER_WORKLOAD_SERVER`](./usage.md#environment-variables)
  off), the search runs at the largest context length, and when no layout
  fits, the one server for all workloads still starts:
  - **Layout:** a tensor-parallel size of 1, or, for `llama-70b`, pipeline
    stages on all GPUs.
  - **Outcome:** `layout_choice` is `none_fits`, and vLLM reports the failure.
- **Data parallelism:** The GPUs that one copy does not use run further whole
  copies of the model, so the data-parallel size is the GPU count divided by
  `tp × pp`, passed as `--data-parallel-size` when above 1. To turn data
  parallelism off, set `BENCHMARK_VLLM_GPU_DP=1`.
  - **Idle GPUs:** when the GPU count is not a multiple of `tp × pp`, the
    remainder stays idle: the harness logs a warning and records `idle_gpus`.
  - **Load:** the maximum concurrency of the load is multiplied by the
    replica count, so each replica gets the load of a single-GPU run (unless
    `GUIDELLM__MAX_CONCURRENCY` is set). The results are those of the whole
    server, as GuideLLM measures them from the client side.
- **Overrides:** `BENCHMARK_VLLM_GPU_TP` and `BENCHMARK_VLLM_GPU_DP` override
  the sizes; `llama-70b` ignores the tensor-parallel override.
- **Output:** `tensor_parallel`, `pipeline_parallel`, and `data_parallel` give
  the layout, `kv_headroom_sequences` the full-context sequences that fit in
  the key-value cache of one replica, and `layout_choice` whether it fits well
  (`fits_well`), is the smallest that fits at all (`fallback`), or comes from
  an override.

A server with one GPU always runs with a tensor-parallel size of 1 and no
pipeline or data parallelism.

For example, the harness picks the following layouts:

- **Eight 80 GB GPUs:** every model up to `phi-4` fits well on one GPU, so it
  runs as eight replicas with a tensor-parallel size of 1.
- **Four 32 GB GPUs:** `phi-4` (40 attention heads, 10 key-value heads) leaves
  less than one sequence of room on one GPU, and 4 does not divide 10, so it
  runs as two replicas with a tensor-parallel size of 2.
- **Eight 24 GB GPUs with a context of 8,192 tokens:** a tensor-parallel size
  of 5 fits `phi-4` well but would leave three GPUs idle, so it runs as two
  replicas of tensor-parallel size 2 times two pipeline stages.
- **Three 16 GB GPUs:** no tensor-parallel size fits `phi-4`, so it runs with
  `--pipeline-parallel-size 3`.
- **Eight 141 GB GPUs:** `llama-70b-awq` fits on one GPU and runs as eight
  replicas.

## CPU Memory Fit

Before it starts any server, the harness checks each model against the memory
of the host, using the model's metadata from Hugging Face. The check reads the
host's memory, not the container's `--memory` limit, so the plan can count on
memory that the container cannot use. The check works as follows:

- A model runs when at least one tensor- and data-parallel layout fits: the
  weights and a minimum key-value cache of each vLLM worker must fit in the
  free memory of the NUMA node that the worker runs on.
- When the serving data type is wider than the data type in the model's
  configuration, the check scales the size of the weights by the same ratio.
  For example, it doubles the weights of a bfloat16 model that runs in
  float32; see [Data Type](#data-type).
- Before each workload, the same check runs with the workload's context
  length, and a workload whose key-value cache does not fit is skipped.
- If the Hugging Face metadata cannot be read and
  `BENCHMARK_VLLM_ALLOW_ESTIMATED_METADATA` is unset, the model is skipped.

On CPUs, despite its name, vLLM's `--gpu-memory-utilization` option sets the
fraction of the NUMA node's total memory that each worker reserves for itself.
What is left after the weights and intermediate results goes to the key-value
cache, so a larger fraction lets a worker hold more requests at once. By
default, the harness splits the fraction among the workers that share a NUMA
node, so that together they reserve at most 70% of the node's free memory, and
caps each worker's fraction at 0.50. It leaves 0.8 GiB of each node for
startup, and when several workers share a node, it multiplies the 70% budget by
0.90.

The harness records the fraction in the `kv_memory_util` field of each line's
`tuning` object. Set `VLLM_CPU_GPU_MEMORY_UTILIZATION` to override the
fraction. Run the image with `--plan-only` to see the plan of each model on a
host.

## GPU Memory Fit

Before it starts any server, the harness estimates how much memory each model
needs on each GPU, without downloading the weights:

- The weight size comes from the file metadata on Hugging Face. The layer
  count, attention and key-value head counts, hidden size, and data type come
  from the model's `config.json`.
- Each GPU needs the following, added together:
  - the weights of the heaviest pipeline stage × 1.1, divided by the
    tensor-parallel size (see the stage rule below this list, and
    [GPU Parallelism](#gpu-parallelism) for the layout)
  - the key-value cache of one sequence of the full context length, rounded
    up to blocks of 16 tokens, for the layers of the heaviest pipeline stage
    (the layout search requires room for 16 sequences; this fit check
    requires room for one)
  - a fixed 0.5 GiB
- A model fits when every GPU it uses has that much memory, both within the
  memory fraction of its total memory and within 95% of its free memory. The
  check applies to each GPU on its own, not to the total memory of all GPUs.
- The memory fraction, also the vLLM `--gpu-memory-utilization`, aims to
  leave 3 GiB of the smallest GPU free, as vLLM needs that memory for the CUDA
  context, NCCL, and graph buffers. The bounds in the formula change that at
  both ends: a 4 GiB GPU keeps 2 GiB free, and an 80 GiB GPU 6.4 GiB. One
  fraction applies to every GPU. `VLLM_GPU_MEMORY_UTILIZATION` overrides it.
  - **Formula:** `1 - 3 GiB / memory of the smallest GPU`, rounded down to 2
    decimals, at most 0.92 and at least 0.5.
  - **Examples:** 0.86 on an L4 (22.04 GiB) or an A10G (22.06 GiB), 0.90 on an
    RTX PRO 4500 (31.9 GiB), and 0.92 on 48 GB and larger GPUs.

With pipeline parallelism, the harness estimates the heaviest stage as
ceil(layers / stages) of the model's layers, without the embedding and the
output layer (LM head, the language model head), plus both the embedding and
the LM head; a model that ties the two, sharing one weight matrix, counts it
once. The estimate is conservative: no stage holds more layers than that, and
the first and the last stage each hold only one of the two matrices. Without
pipeline parallelism, the stage is the whole model.

A model that does not fit is skipped, and the run continues with the next one.
Before each workload, the same check runs with the workload's context length,
and a workload that does not fit is skipped. If the Hugging Face metadata
cannot be read and `BENCHMARK_VLLM_ALLOW_ESTIMATED_METADATA` is unset, the
model is skipped.

For example, on the `g5.16xlarge`, whose A10G GPU has 22.06 GiB of memory,
`phi-4` and `llama-70b` were skipped for insufficient memory, before
`llama-70b-awq` replaced `llama-70b` among the default models
([recorded log](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/g5.16xlarge/0/vllm/stderr)).
Run the image with `--plan-only` to see the plan of each model on a host.

## Data Type

On CPUs, the harness runs the models in bfloat16 when `/proc/cpuinfo` lists
the `bf16` flag on Arm64 or `avx512_bf16` on AMD64, and in float32 otherwise.
It passes the data type to `vllm serve` as `--dtype`, and records it in the
`dtype` field of each line's `tuning` object. Set `VLLM_CPU_DTYPE`, as in
`-e VLLM_CPU_DTYPE=bfloat16`, to use another data type; the
[memory check](#cpu-memory-fit) then uses that data type.

At startup, the harness logs to stderr one `cpu_flag_<name>=yes` line for each
of the following flags that the CPU has: `avx512f`, `avx512_bf16`, `avx2`,
`asimd`, and `bf16`. A separate line, `cpu_bf16=True` or `cpu_bf16=False`,
shows whether the CPU has either bfloat16 flag, `bf16` or `avx512_bf16`.

Two server types can therefore serve the same model in different data types.
An AMD64 CPU without AVX-512 has no `avx512_bf16` flag, so it runs the models
in float32, which takes 4 bytes per weight, twice as many as bfloat16. Such a
host can fit fewer models than a host with the same memory that supports
bfloat16.

The harness does not fall back to float16: on AWS Graviton2 CPUs, which lack
`bf16`, the vLLM server hangs with float16, as recorded in the
[harness](../benchmark.py#L1461-L1470).

On GPUs, the harness does not pass `--dtype`, so vLLM picks the data type.

## Legacy Settings

With `BENCHMARK_VLLM_AUTOCONFIG=0`, the harness uses static settings instead
of the formulas in [Load Settings](#load-settings):

| Setting | On CPUs | On GPUs |
| --- | --- | --- |
| Sweep size | 3 | 3 |
| Maximum concurrency | 512 | 512 |
| GuideLLM worker processes | 10 | 10 |
| Throughput-stage ramp-up | None | None |
| Seconds per stage | `45 + 12 × <parameters in billions>` | `40 + 8 × <parameters in billions>` |
| Request cap per stage | 25, set with `GUIDELLM_MAX_REQUESTS_CPU` | 120, set with `GUIDELLM_MAX_REQUESTS` |
| Memory fraction per worker (`--gpu-memory-utilization`) | 0.8 × the host's available share of memory, between 0.12 and 0.45, not split among workers | 0.90 |

Legacy runs also use one vLLM server for all workloads, unless
`BENCHMARK_VLLM_PER_WORKLOAD_SERVER` is set.

With autoconfig on or off, set `GUIDELLM_PROFILES`, or on CPUs
`GUIDELLM_CPU_PROFILES`, to any of `legacy`, `sync-throughput`, or `sync` (all
three do the same) to run one synchronous and one throughput stage instead of
a sweep. The throughput stage runs at a concurrency of
`GUIDELLM_THROUGHPUT_RATE` (default: 8 on CPUs, 16 on GPUs).
