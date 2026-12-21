# Workloads

The prompt lengths, models, and run sequence of the vLLM images, and how they
set load, parallelism, and memory fit on CPUs and GPUs.

## Prompt and Output Lengths

Each workload sends synthetic prompts of a fixed length and asks for a fixed
number of output tokens. The harness starts `vllm serve` with a context
length (`--max-model-len`). Each workload gets a context length that fits it,
because a shorter one needs a smaller key-value cache:

| Workload | Prompt tokens | Output tokens | Context length | Runs on |
| --- | --- | --- | --- | --- |
| `chat` | 256 | 128 | 2,048 | CPUs and GPUs |
| `rag` | 1,024 | 256 | 4,096 | CPUs and GPUs |
| `long` | 4,096 | 512 | 8,192 | GPUs only |

Set `BENCHMARK_VLLM_WORKLOADS` to run fewer workloads, such as
`BENCHMARK_VLLM_WORKLOADS=chat`.

## Models

The six default models run from smallest to largest, in BF16 (bfloat16), FP8
(8-bit floating point) or AWQ (Activation-aware Weight Quantization). Every model
is pinned to a Hugging Face commit, so the weights cannot change under a run:

| Short name | Hugging Face model | Format | Runs on | Attention heads |
| --- | --- | --- | --- | --- |
| `gemma-4-e2b` | `google/gemma-4-E2B-it` | BF16 | CPUs | 8 |
| `qwen3.5-9b` | `Qwen/Qwen3.5-9B` | BF16 | GPUs | 16 |
| `gemma-4-26b-a4b-fp8` | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` | FP8 | GPUs | 16 |
| `gemma-4-26b-a4b` | `google/gemma-4-26B-A4B-it` | BF16 | CPUs | 16 |
| `gemma-4-31b` | `RedHatAI/gemma-4-31B-it-FP8-dynamic` | FP8 | GPUs | 32 |
| `llama-70b-awq` | `casperhansen/llama-3.3-70b-instruct-awq` | AWQ 4-bit | GPUs | 64 |

Each model is there for the following reason:

- `gemma-4-e2b`: a small dense model (about 2 billion effective parameters)
  that fits servers with 16 GB of memory, from vLLM's own list of models
  validated on CPUs.
- `qwen3.5-9b`: a dense model of the 8 billion class, the reference for
  servers with a 24 GB GPU. It mixes linear-attention (Gated DeltaNet) layers
  with full-attention layers, which vLLM does not validate on CPUs.
- `gemma-4-26b-a4b-fp8` and `gemma-4-26b-a4b`: a compact mixture-of-experts
  (MoE) model with about 4 billion active parameters, on vLLM's CPU list. Each
  checkpoint is its own model, so that a model name always means one
  checkpoint: the FP8 one for GPUs, and the original BF16 one for CPUs and the
  main model of the CPU runs. The FP8 model pairs with `gemma-4-31b` to
  compare an MoE with a dense model of the same family.
- `gemma-4-31b`: the largest dense model that fits a 48 GB GPU in FP8, and the
  middle dense tier. vLLM does not validate it on CPUs.
- `llama-70b-awq`: Llama 3.3 70B is an older model, kept on purpose. No major
  lab has released a newer dense model of about 70 billion parameters, so it
  remains the reference large dense model, the only one that tests tensor
  parallelism on 2 x 24 GB GPUs, and the link between these results and
  earlier ones.

The head counts above are fallbacks: the harness reads each model's head count
from its `config.json` on Hugging Face first. None of the default models is
gated on Hugging Face, so a default run needs no `HF_TOKEN`; see
[Hugging Face Access and Model Cache](./usage.md#hugging-face-access-and-model-cache).

### Formats

The models use the formats that production vLLM servers use for their size.
GPUs run `gemma-4-26b-a4b-fp8` and `gemma-4-31b` in FP8 (8-bit floating point
weights and activations, a RedHatAI checkpoint of the original model, with
per-channel weight scales and dynamic per-token activation scales), because
FP8 halves their weights. CPUs run `gemma-4-26b-a4b` in BF16, the original
Google checkpoint, which is the one on vLLM's CPU model list. `llama-70b-awq` is 4-bit quantized with
AWQ, which vLLM serves with its Marlin kernels, without extra serve options. It
can use tensor parallelism. Results of a model in different formats are not
comparable, and neither are vLLM and llama.cpp results, which use different
formats.

### Run Settings That Affect Speed

The same settings apply to every model:

- **Text only:** The server starts with `--language-model-only`, so the
  vision and audio encoders of the Gemma 4 and Qwen3.5 models take no memory
  and no profiling time, and the memory fit checks count the weights of the
  text model only, from the tensor sizes in the safetensors headers. The disk
  check counts all weight files.
- **Thinking off:** GuideLLM sends its synthetic prompts to the
  `/v1/completions` endpoint, which applies no chat template, so the models
  never start a reasoning phase, and every request generates the workload's
  fixed number of output tokens.
- **No speculative decoding:** The harness passes no speculative decoding
  option, so the multi-token prediction (MTP) head of Qwen3.5 stays off, and
  every model generates one token per step.
- **Pinned versions:** vLLM 0.35.0 and GuideLLM 0.7.3, set in the
  `VLLM_VERSION` and `GUIDELLM_VERSION` files of the `vllm-common` folder.

### Why a Model May Be Missing

A server's results can lack a model for one of the following reasons:

- The model does not run on the server's type: `gemma-4-e2b` runs on CPUs
  and `gemma-4-26b-a4b` on CPUs only, and `qwen3.5-9b`, `gemma-4-26b-a4b-fp8`,
  `gemma-4-31b` and `llama-70b-awq` on GPUs only.
- The model does not fit in memory; see [CPU Memory Fit](#cpu-memory-fit) and
  [GPU Memory Fit](#gpu-memory-fit). Large servers also run the small models,
  so the only limit is a lower one.
- The server has not enough free disk for the weight files.
- An earlier model stopped the run: its server failed its health check, or
  its output was below 1 token per second.
- The 2-hour time budget ran out.

The `--models` option replaces the list with Hugging Face model IDs or the
short names above. A model ID that is not in the list runs unpinned, on any
host type.

## Run Sequence

For each model, the harness first checks that the model fits in memory; see
[CPU Memory Fit](#cpu-memory-fit) and [GPU Memory Fit](#gpu-memory-fit). Then
it runs the following steps for each workload:

1. Computes the [load settings](#load-settings) for the workload's context
   length.
2. Skips the workload if the model's memory plan for that context length does
   not fit.
3. Starts `vllm serve` and waits for its health check, up to 10 minutes on
   CPUs and 5 minutes on GPUs, plus 10 seconds for each GiB of weights.
4. Runs one [GuideLLM sweep](#guidellm-sweep), and converts its results into
   JSON lines.
5. Stops the server: it sends `SIGTERM` to the server's process group, and
   `SIGKILL` after 30 seconds.

The following rules skip models or stop the run early:

- If a model does not fit in memory, it is skipped, and the run continues with
  the next model.
- If a model's server fails its health check, the run stops, and no larger
  model is tried.
- If a model's highest mean output throughput is above 0 but below 1 token per
  second, the run stops after that model.
- If a GuideLLM run fails or times out, the lines of its partial results are
  still written, if it saved any.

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
concurrency first. A stage has a request cap only when `GUIDELLM_MAX_REQUESTS`
or, on CPUs, `GUIDELLM_MAX_REQUESTS_CPU` sets one. The GuideLLM command and
its options are in the [harness](../benchmark.py).

For example, on an AWS (Amazon Web Services)
[`c8a.12xlarge`](https://sparecores.com/server/aws/c8a.12xlarge) CPU server,
each sweep had a size of 3, with 80 seconds per stage
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/c8a.12xlarge/0/vllm/stdout)).

On an AWS
[`g5.16xlarge`](https://sparecores.com/server/aws/g5.16xlarge)
with one NVIDIA A10G GPU, the `chat` sweep had a size
of 6: one synchronous, one throughput, and four constant-rate stages
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/g5.16xlarge/0/vllm/stdout)).

## Load Settings

By default (`BENCHMARK_VLLM_AUTOCONFIG=1`), the harness uses the host's vCPU
count (`v`) to set the GuideLLM load for both CPU and GPU runs. It does not
derive the load from GPU count, model, or memory. Set
`BENCHMARK_VLLM_VCPUS` to use a different vCPU count. Each output line's
`tuning` object records the settings below. See
[Environment Variables](./usage.md#environment-variables) to override them.

### On CPUs

On CPUs, the harness uses the following formulas for the load, where
`workers`, the number of vLLM workers, is the tensor-parallel size times the
data-parallel size:

- **Maximum concurrency:** `max(min_concurrency, int(6 * v ** 0.65))`, where
  `min_concurrency` is `max(1, min(32, 4 * v), 4 * workers)`
- **GuideLLM worker processes:** `max(1, min(32, v, max_concurrency // 8))`
- **Sweep size:** `max(2, min(4, 2 + floor(log2(v) / 3)))`, that is, 2 below
  8 vCPUs, 3 from 8 to 63 vCPUs, and 4 from 64 vCPUs, then reduced, down to
  2, while the stages would be shorter than their minimum
- **Seconds per stage:** the [time limit](#time-budget) of the sweep divided
  by the sweep size, at most 240 seconds, and at least 25 seconds for `chat`
  and 44 seconds for `rag`, a minimum that grows with the context length
- **Throughput-stage ramp-up:** 15% of the seconds per stage, between 2s and
  8s, and short enough to leave at least 25s of the stage at peak concurrency
- **Warmup:** `10`, passed to GuideLLM as `warmup`

On CPUs, the harness also computes the following vLLM server settings and
passes them to `vllm serve`:

- **`--max-num-seqs`:** the most requests that vLLM processes at once, with
  the rest waiting in a queue; it grows sub-linearly with `v`, and is capped
  by the CPU cores of each vLLM worker and by the key-value cache that fits in
  memory
- **`--max-num-batched-tokens`:** the most tokens, prompt and generated
  together, that vLLM processes in one step:
  `min(max_model_len, max(2048, int(64 * v ** 0.5)))`, where `max_model_len`
  is the workload's context length
- **`--dtype`:** the data type; see [Data Type](#data-type)
- **`--gpu-memory-utilization`:** the memory fraction of each vLLM worker; see
  [CPU Memory Fit](#cpu-memory-fit)
- **`--tensor-parallel-size` and `--data-parallel-size`:** see
  [CPU Parallelism](#cpu-parallelism)

### On GPUs

On GPUs, the harness uses the following formulas for the load:

- **Maximum concurrency:** `max(64, int(8 * v ** 0.60))`
- **GuideLLM worker processes:** `min(max(8, int(3 * v ** 0.50)), max(4, v))`
- **Sweep size:** `max(2, min(3 + floor(log2(v) / 2), 6 + floor(log2(v) / 3)))`,
  then reduced until the sweep fits the [time budget](#time-budget) of the run
- **Seconds per stage:** the run budget divided by the sweep size, at least
  `max(25, 22 * max_model_len / 2048)`, and at most 240
- **Throughput-stage ramp-up in seconds:**
  `min(10, max(2, 0.15 * seconds per stage))`
- **Warmup:** `0.05`, so GuideLLM leaves the first 5% of each stage out of
  the results, to exclude startup effects
  ([GuideLLM](https://github.com/vllm-project/guidellm/blob/v0.7.3/README.md))

Production runs used the following settings. The workload columns give the
sweep size times the seconds per stage:

| Server type | vCPUs | Maximum concurrency | Workers | `chat` | `rag` | `long` |
| --- | --- | --- | --- | --- | --- | --- |
| AWS `g5.16xlarge` | 64 | 97 | 24 | 6 x 40s | 5 x 48s | 2 x 120s |
| AWS `g5.8xlarge` | 32 | 64 | 16 | 5 x 48s | 5 x 48s | 2 x 120s |

The `long` workload also ran two stages of 120 seconds on the UpCloud
[`GPU-32xCPU-384GB-3xL40S`](https://sparecores.com/server/upcloud/GPU-32xCPU-384GB-3xL40S)
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/upcloud/GPU-32xCPU-384GB-3xL40S/0/vllm/stdout)).
Its minimum of 88 seconds per stage leaves room for only two stages in a run
budget of 240 seconds.

On GPUs, the harness passes `--max-num-seqs` to `vllm serve`: the maximum
concurrency, or fewer sequences when the key-value cache of a replica holds
fewer at the workload's context length, as with `llama-70b-awq` at 8192 tokens.
GuideLLM then sends no more requests than all replicas take at once
(`max_concurrency` is the number of replicas times `--max-num-seqs`), so that
no request waits in a queue or is preempted for lack of cache. The harness
also computes `max_num_batched_tokens`, `dtype`, and `kv_memory_util`, and
records them in the `tuning` object, but does not pass them to `vllm serve`,
which uses its own defaults. Set `BENCHMARK_VLLM_MAX_NUM_SEQS` or
`BENCHMARK_VLLM_MAX_NUM_BATCHED_TOKENS` to pass another `--max-num-seqs` or
`--max-num-batched-tokens`.

### Latency Probe

On CPUs and GPUs, after the server is healthy and before GuideLLM, the
harness sends `max_num_seqs` times the number of replicas requests of the
workload's lengths at once and measures the seconds until all finish; it
records them as `probe_latency_sec` in `tuning`. A stage must last 5 times the
probe to complete a few requests under load, which a slow host needs: a 70B
model on four GPUs took 28 to 190 seconds, and Gemma 4 E2B in float32 on 32
AVX2 cores took minutes. When the stage is shorter, it gets that length, at
most 600 seconds divided by the sweep size, and the sweep shrinks first to
keep the run budget, down to two stages. With two stages, the run may exceed
its budget by up to the 600 seconds. On GPUs, a stage that stays shorter than
5 times the probe sends fewer concurrent requests, in that proportion: the
throughput stage starts all its requests at once, and with long prompts the
prefill alone takes most of the stage (`llama-70b-awq` with 4096-token prompts
at about 820 prompt tokens per second: 48 requests took 250 seconds before
they started to decode), which leaves no completed request to count. A stage
never gets shorter, and a sweep
size set with `GUIDELLM_GPU_SWEEP_SIZE`, `GUIDELLM_CPU_SWEEP_SIZE` or
`GUIDELLM_SWEEP_SIZE` stays. A failed probe leaves the settings unchanged, a
timeout (300 seconds) counts as 300 seconds, and the probe does not run with
`BENCHMARK_VLLM_AUTOCONFIG=0`. A model with a probe of a few seconds keeps its
stages.

## Time Budget

A run has an overall budget of 2 hours. The harness splits it as follows:

1. It reserves 600 seconds, plus time for each server start, one per runnable
   model and workload: 120 seconds on CPUs and 60 seconds on GPUs.
2. It divides the rest by the number of sweeps, one per model and workload.
3. It limits each sweep to 45 to 240 seconds.

For example, on the `g5.16xlarge`, the log shows
`overall=7200s reserve=1320s runs=12 per_run=240s`
([recorded log](https://github.com/SpareCores/sc-inspector-data/blob/0fb49e72ead66078c2ea01d11b2c2229b73f3632/data/aws/g5.16xlarge/0/vllm/stderr)).

Before it starts each model, workload, and GuideLLM process, the harness
checks the elapsed time. After 2 hours, it starts nothing new: it logs
"Overall timeout reached" before the next model, and the models it has not
reached do not run. This can happen, for example, when the 45-second minimum
per sweep pushes the plan past 2 hours.

The `--benchmark-timeout-scale` option takes a whole number, and values below
1 act as 1. It multiplies the following limits:

- The overall budget, before the split above. Each sweep stays limited to 240
  seconds, so its stages get longer only when its budget was below 240
  seconds without the scale.
- The time limit of each GuideLLM process.
- With `BENCHMARK_VLLM_AUTOCONFIG=0`, the time limit of each stage.

The option leaves the 2-hour stop as it is, so a value above 1 does not let a
run go on longer.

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
  all from one NUMA node. It finds the SMT (Simultaneous Multithreading)
  siblings of each core in sysfs (`thread_siblings_list`) and leaves them out.
  On hosts with at least 2 vCPUs, it keeps one CPU free for the server's
  frontend process. A `VLLM_CPU_OMP_THREADS_BIND` value other than `auto`
  replaces these lists.

The cores per worker depend on the model size:

| Model size | Physical cores per worker |
| --- | --- |
| Up to 0.5 billion parameters | 16 |
| Up to 2 billion parameters (`gemma-4-e2b`) | 32 |
| Up to 8 billion parameters | 64 |
| Larger | 128 |

For example, a server with one NUMA node and 96 physical cores runs
`gemma-4-e2b` (2 billion effective parameters) as three replicas of 32 cores,
and `gemma-4-26b-a4b` as one replica, as long as the memory holds the copies
of the weights.

## GPU Parallelism

On GPUs, the harness does not always use every GPU of the server. A layout is
`tp` GPUs times `pp` pipeline stages for one copy of the model, and `dp` copies.
The harness picks it for each workload's context length as follows:

- **Candidates:** the tensor-parallel sizes are all sizes from 1 up to the GPU
  count that divide the model's attention head count, its key-value head count
  and its intermediate size (when the config gives it), not only powers of two.
  Unknown head counts allow a tensor-parallel size of 1 only.
  vLLM also accepts more ranks than key-value heads, but the harness does not
  use that. The pipeline-parallel size is any size up to the GPU count and the
  layer count. A layout's *world size* is its tensor-parallel size times its
  pipeline-parallel size.
- **Choice:** a layout *fits well* when each GPU holds its share of the weights
  plus the key-value cache of 16 full-context sequences (see
  [GPU Memory Fit](#gpu-memory-fit)). The harness takes the first layout that
  fits well and whose world size divides the GPU count, so that no GPU is
  idle; otherwise the first that fits well; otherwise the first of the same two
  that fits at all. Each step takes the smallest world size, tensor
  parallelism before pipeline parallelism at the same size, so pipeline
  parallelism is used only when it is needed or uses the GPUs better. The
  server starts with `--tensor-parallel-size <size> --gpu-memory-utilization <fraction>`,
  where the fraction is described in [GPU Memory Fit](#gpu-memory-fit),
  plus `--pipeline-parallel-size <stages>` above 1. When no layout fits, the
  server still starts with a tensor-parallel size of 1, `layout_choice` is `none_fits`, and vLLM reports the
  failure. Without a per-workload server, the search runs at the largest
  context length.
- **Data parallelism:** The GPUs that one copy leaves over host whole copies
  of the model, so the data-parallel size (the replica count) is the GPU count
  divided by `tp × pp`; `BENCHMARK_VLLM_GPU_DP=1` turns it off. When the GPU count is not a multiple of `tp × pp`, the
  remainder stays idle: the harness logs a warning and records `idle_gpus`.
  Above 1, the harness starts one independent `vllm serve` per replica, each
  in its own process group, on its own consecutive GPUs
  (`CUDA_VISIBLE_DEVICES`) and its own port, and serves the usual port itself
  with the [vLLM Router](https://github.com/vllm-project/router) (the `vllm-router`
  package of the GPU image, the vLLM project's own load balancer), started once
  every replica is healthy. The router sends each request to the replica with the
  fewest requests in flight (`least_load`) and streams the response through, so
  GuideLLM sees one server. It does not retry (a failed request is a failure of
  the measurement, not a slow success) and has no request timeout below a day.
  A replica that stops answering its health check (every 5 s, three failures,
  30 s to answer) gets no new requests; the requests sent to it in that time
  fail. When the client goes away, the router closes its connection to the
  replica, so that vLLM aborts the request as it does for a direct connection.
  The router parses and rewrites the body of each `/v1/completions` request (it
  drops `stream_options.continuous_usage_stats` and adds default fields); the
  token counts are not affected. If the router or a replica exits during the
  run, the harness stops with an error instead of recording empty stages. Each replica has its own
  vLLM compile cache directory, as the replicas compile at the same time.
  The harness does not use vLLM's `--data-parallel-size`: vLLM runs the ranks
  of a mixture-of-experts model in lockstep, gathering and scattering the
  tokens of all ranks at every MoE layer. The peak chat throughput that
  GuideLLM measured for Gemma 4 26B-A4B (FP8) on four L40S was 2.5 times that
  of one L40S with the flag and 4.2 times with independent servers. A replica
  that exits or does not become healthy fails the whole server, and stopping
  the server waits for the processes of every replica to exit.
  The maximum concurrency of the load is multiplied by the replica count, so
  each replica gets the load of a single-GPU run (unless
  `GUIDELLM__MAX_CONCURRENCY` is set).
  The results are those of the whole server, as GuideLLM measures them from
  the client side.
- **Overrides:** `BENCHMARK_VLLM_GPU_TP` and `BENCHMARK_VLLM_GPU_DP` override
  the sizes.
- **Output:** `tensor_parallel`, `pipeline_parallel` and `data_parallel` give
  the layout, `kv_headroom_sequences` the full-context sequences that fit in
  the key-value cache of one replica, and `layout_choice` whether it fits well
  (`fits_well`), is the smallest that fits at all (`fallback`), or comes from
  an override.

A server with one GPU always runs with a tensor-parallel size of 1 and no
pipeline or data parallelism.

For example, on a server with eight 80 GB GPUs, every default model fits well
on one GPU, so it runs as eight replicas with a tensor-parallel size of 1. On
four 32 GB GPUs, `gemma-4-26b-a4b-fp8` leaves less than 16 sequences of room on one
GPU, so it runs as two replicas with a tensor-parallel size of 2, `gemma-4-31b`
runs as one replica with a tensor-parallel size of 4, and `llama-70b-awq` runs
as two replicas with a tensor-parallel size of 2. On three 16 GB GPUs, no
tensor-parallel size fits `qwen3.5-9b`, `gemma-4-26b-a4b-fp8` or `gemma-4-31b`
(3 does not divide their head counts), so they run with
`--pipeline-parallel-size 3`, and `llama-70b-awq` is skipped.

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

On CPUs, vLLM reuses its `--gpu-memory-utilization` option, despite the name,
to set the fraction of the NUMA node's total memory that each worker reserves
for itself. What is left after the weights and intermediate results goes to
the key-value cache, so a larger fraction lets a worker hold more requests at
once. The harness splits
the fraction among the workers that share a NUMA node, so that together they
reserve at most 70% of the node's free memory, and caps each worker's
fraction at 0.50. It leaves 0.8 GiB of each node for startup, and when several
workers share a node, it lowers the 70% budget by a further 10%.

Set `VLLM_CPU_GPU_MEMORY_UTILIZATION` to override the fraction. Run the image
with `--plan-only` to see the plan of each model on a host.

## GPU Memory Fit

Before it starts any server, the harness estimates how much memory each model
needs on each GPU, without downloading the weights:

- The weight size comes from the tensor sizes in the safetensors headers on
  Hugging Face, without the vision and audio encoders and the MTP head, which
  a text-only server does not load. The layer count, attention and key-value
  heads, hidden size, and data type come from the model's `config.json`.
- Each GPU needs the following, added together:
  - the weights of the heaviest pipeline stage × 1.1, divided by the
    tensor-parallel size. Without pipeline parallelism that is the weight size
    × 1.1 / tensor-parallel size. With it, the stage holds
    ceil(layers / stages) layers of the weights without the embedding and
    the LM head (vLLM gives the remainder layers to the front stages), plus
    the embedding and, when the model does not tie them, the LM head, both
    counted on one stage, as the first and the last stage each hold one. See
    [GPU Parallelism](#gpu-parallelism) for the layout
  - the key-value cache of one sequence of the full context length, rounded
    up to blocks of 16 tokens, for the layers of the heaviest pipeline stage;
    layers of linear attention (in `qwen3.5-9b`, three of every four) have
    no per-token cache, and the sliding-window layers of the Gemma 4 models
    count in full, a conservative size; the
    layout search asks for 16 sequences, and this fit check for one
  - 0.5 GiB
- A model fits when every GPU it uses has that much memory, both within the
  memory fraction of its total memory and within 95% of its free memory. The
  memory fraction, also the vLLM `--gpu-memory-utilization`, leaves a fixed 3 GiB
  of each GPU unused, as vLLM needs it for the CUDA context, NCCL, and graph
  buffers: `1 - 3 GiB / memory of the smallest GPU`, rounded down to 2 decimals,
  at most 0.92 and at least 0.5. That is 0.86 on an L4 (22.0 GiB), 0.86 on an
  A10G (22.5 GiB), 0.90 on an RTX PRO 4500 (31.9 GiB), and 0.92 on 48 GB and
  larger GPUs. On four 22.5 GiB GPUs, `llama-70b-awq` ran out of memory at
  startup with a flat 0.92. `VLLM_GPU_MEMORY_UTILIZATION` overrides it. Each GPU is checked on its
  own, not the total memory of all GPUs.

A model that does not fit is skipped, and the run continues with the next one.
Before each workload, the same check runs with the workload's context length,
and a workload that does not fit is skipped. If the Hugging Face metadata
cannot be read and `BENCHMARK_VLLM_ALLOW_ESTIMATED_METADATA` is unset, the
model is skipped.

For example, on a server with one 24 GB GPU, `qwen3.5-9b` runs, and
`gemma-4-26b-a4b-fp8`, `gemma-4-31b` and `llama-70b-awq` are skipped for
insufficient memory. Run the image with `--plan-only` to see the plan of each model on a host.

## Data Type

On CPUs, the harness runs the models in bfloat16 when `/proc/cpuinfo` lists
the `bf16` flag on Arm64 or `avx512_bf16` on AMD64, and in float32 otherwise.
It passes the data type to `vllm serve` as `--dtype`, and records it in the
`dtype` field of each line's `tuning` object. Set `VLLM_CPU_DTYPE`, such as
`-e VLLM_CPU_DTYPE=bfloat16`, to use another data type; the
[memory check](#cpu-memory-fit) then uses the data type set.

Two server types can therefore serve the same model in different data types.
An AMD64 CPU without AVX-512 has no `avx512_bf16` flag, so it runs the models
in float32, which takes 4 bytes per weight, twice as many as bfloat16. Such a
host can fit fewer models than a host with the same memory that supports
bfloat16.

The harness does not fall back to float16: on AWS Graviton2 CPUs, which lack
`bf16`, the vLLM server hangs with float16, as recorded in the
[harness](../benchmark.py).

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
| Seconds per stage | `45 + 12 * <parameters in billions>` | `40 + 8 * <parameters in billions>` |
| Request cap per stage | 25, set with `GUIDELLM_MAX_REQUESTS_CPU` | 120, set with `GUIDELLM_MAX_REQUESTS` |

Legacy runs also use one vLLM server for all workloads, unless
`BENCHMARK_VLLM_PER_WORKLOAD_SERVER` is set.

With autoconfig on or off, set `GUIDELLM_PROFILES`, or on CPUs
`GUIDELLM_CPU_PROFILES`, to any of `legacy`, `sync-throughput`, or `sync` (all
three do the same) to run one synchronous and one throughput stage instead of
a sweep, with the throughput stage at a concurrency of
`GUIDELLM_THROUGHPUT_RATE` (default: 8 on CPUs, 16 on GPUs).
