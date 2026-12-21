# Changelog

## 2026-12-17: vLLM 0.35.0 and the DEV-1297 model lineup

The default models changed to Gemma 4 E2B, Qwen3.5-9B, Gemma 4 26B-A4B (FP8 on
GPUs), Gemma 4 31B (FP8) and Llama 3.3 70B (AWQ), each pinned to a Hugging
Face commit. Decisions behind it:

- **Text-only serving.** Gemma 4 and Qwen3.5 are multimodal, but the workloads
  only send text, so every server starts with `--language-model-only`, which
  leaves the encoders' memory to the key-value cache. The memory fit check
  counts only the text weights (from the safetensors headers) and the disk
  check the full download.
- **One checkpoint, one model.** Google publishes no FP8 checkpoints, so GPUs
  run the RedHatAI FP8-dynamic build as `gemma-4-26b-a4b-fp8` and CPUs the
  original BF16 checkpoint as `gemma-4-26b-a4b`. Each has one Hugging Face ID,
  so the Inspector's subtask, artifact and skip key of a model stay one to
  one.
- **Pinned revisions.** Results must not change when a repository changes, so
  `revision` is passed to `hf download` and to `vllm serve`.
- **Health timeout.** Large checkpoints loaded from a network disk take
  minutes, so the wait for the server grows by 10 s per GiB of weights.
- **Replicas are independent servers.** With `--data-parallel-size 4`, vLLM
  runs the ranks of a mixture-of-experts model in lockstep and gathers and
  scatters the tokens of all ranks at every MoE layer ("Falling back to
  AllGather+ReduceScatter dispatch/combine" in its log; `--enable-expert-parallel`
  did not help). On 4 L40S, chat on Gemma 4 26B-A4B FP8 reached 1.8 times one
  GPU with the flag and 4.1 times with four independent servers (a closed-loop
  client of ours: 2,769 against 6,258 tokens/s; one GPU 1,529), and the GuideLLM
  peak of the harness was 2.5 times (2,007 tokens/s) and then 4.1 times (3,284,
  behind the router) that of one GPU (793), while the dense Qwen3.5-9B was
  unchanged. Replicas are therefore separate `vllm serve` processes, one per
  GPU group (`CUDA_VISIBLE_DEVICES`), behind the vLLM Router (vllm-router
  0.1.18.1, `least_load`) on the public port, for dense models too, so that
  there is one code path. The router is the vLLM project's own load balancer.
  With 8 fake streaming backends it relayed 184,000 tokens/s on 512 streams and
  7,700 requests/s of 8 tokens, and it closes the connection to the replica
  when the client leaves, also before the first token (the backend saw it at
  once). It is started with no retries and no circuit breaker, so that a failed
  request reaches GuideLLM as a failure, and with a health check that takes a
  dead replica out of rotation after three failures (15 s, during which the
  requests sent to it fail) but waits 30 s for the answer of a busy replica. It
  parses and rewrites the bodies of `/v1/completions` requests (it drops
  `stream_options.continuous_usage_stats` and adds default fields); the token
  counts are unaffected. It is installed in its own directory, because its wheel
  registers vLLM plugins and brings its own web packages. A router or replica
  that exits fails the run as a server failure, not as a model that is too big;
  failures of the server start are reported for the replica that exited. The
  replicas have separate vLLM compile caches. The vLLM output of each replica
  is kept (first and last lines) in the run's log instead of being dropped,
  which fills `runtime_memory` of the results (one entry per worker, replica
  by replica); request lines with a 4xx or 5xx status stay in it.
- **Stopped servers.** The process groups of a stopped server are waited for
  together, and zombies do not count: `resource-tracker`, PID 1 of the image,
  does not reap them, which cost 60 s per replica.
- **Stopped CPU servers.** A stopped server holds its memory for some seconds,
  and the next workload of a 47 GiB model saw too little free memory and was
  skipped, so the harness waits until the memory is back.
- **No bitsandbytes.** The 4-bit extra models and the pipeline-parallel-only
  rules they needed are gone; the lineup has no model that needs them.
- **Thinking mode.** The harness uses the completions API, which applies no
  chat template, so there is no thinking mode to turn off.
- **AVX2 images retired.** `benchmark-vllm-cpu-avx2` and its source-built base
  `vllm-cpu-base-avx2` existed because the official CPU image of vLLM 0.27.1 did
  not run on AMD64 CPUs without AVX-512. The official 0.35.0 image ships the
  AVX2 variant of the CPU extension (`_C_AVX2`), and its Dockerfile changed so
  much that the patch script of the source build no longer applies. A run of
  `benchmark-vllm-cpu` on an AVX2-only AMD EPYC Zen 3 server (c6a) started and
  measured Gemma 4 E2B in float32 (the vLLM server maps only `_C_AVX2`), so the source build and the `avx2_only_image` result
  field (which only marked that image) are gone. The frozen `:vllm-0.27.1`
  images stay published for the old k8s-inspector task.
- **Qwen4** needs vLLM 0.36 or later and is not part of the lineup yet.

## 2026-11-05: Family manual

`README.md` became the manual of the vLLM benchmarks, with
`docs/workloads.md`, `docs/usage.md`, and `docs/contributors.md`, which
replace the image docs' copies of the shared methodology. The notes below are
from the earlier `README.md`, the maintainers' notes on the harness. They are
kept as written, for the history of the design. Some of their numbers predate
the current harness (`tuning_version` 9); the manual describes the current
rules.

### Autoconfig (budget-first)

When `BENCHMARK_VLLM_AUTOCONFIG=1` (default), the harness derives GuideLLM
load and vLLM server knobs from **vCPU count and RAM**, then **fits them into
the 2h overall time budget** (see `OVERALL_TIMEOUT_SEC` in `benchmark.py`).
Load scales **sub-linearly** with vCPU (open-ended — no hard 500/512 caps),
but **wall time per run is capped** so a 896 vCPU box does not run for days.

| Knob | Scales with vCPU | Bounded by |
|------|------------------|------------|
| `max_concurrency` | sub-linear (~vCPU^0.55–0.65), floored by DP replicas on CPU, at 64 on GPU | `GUIDELLM__MAX_CONCURRENCY` env override |
| `max_seconds` per strategy | workload ctx (2048 vs 4096) + budget / sweep | rag gets ≥2× chat floor before sweep shrink; **only** per-stage limit in autoconfig |
| `--rampup` | **not** vCPU — 15% of `max_seconds`, cap 8s on CPU, 2–10s on GPU | CPU: must leave ≥25s of the throughput stage at peak concurrency |
| `sweep_size` | log(vCPU) capped at 4 on CPU, then **shrunk** to fit `per_run_budget` | `per_run_budget_sec` (45–240s); fewer steps for rag/long ctx |
| CPU TP / DP | NUMA + model size (small models get more DP replicas) | `MAX_CPU_DP`, RAM for weight copies, `BENCHMARK_VLLM_CPU_TP` / `_DP` |
| `max_num_seqs`, KV fraction | sub-linear + model RAM | available memory |
| dtype (CPU) | CPU flags, not model or arch | bfloat16 with `bf16` / `avx512_bf16`, else float32 |

Example CPU load at different sizes (8 model×workload runs, 2h budget,
SmolLM2-135M):

| vCPU (NUMA) | DP | max_conc | sweep | rampup | sec/strategy | measure window |
|------------:|---:|---------:|------:|-------:|-------------:|---------------:|
| 1 (1) | 1 | 6 | 2 | 8s | 120 | 112s |
| 96 (2) | 6 | 116 | 4 | 8s | 60 | 52s |
| 192 (4) | 12 | 182 | 4 | 8s | 60 | 52s |
| 896 (8) | 32 | 497 | 4 | 8s | 60 | 52s |

`measure window` is `--max-seconds` minus throughput-stage `--rampup`.
GuideLLM counts rampup **inside** the stage budget; vCPU-scaled rampup (old
`v/4`, 24s at 96 cores / 30s at ≥128 with ~40s stages) left almost no time at
peak concurrency — that was the sharp drop after 96 CPUs. Extra DP keeps small
models at ~16 threads/rank instead of one giant OpenMP team.

Autoconfig runs `guidellm run --profile kind=sweep,...` with a
`--constraint kind=max_duration` (no max-requests by default). Sweep step
count and throughput ramp-up are profile attributes (`sweep_size`,
`rampup_duration`) — GuideLLM 0.7+ CLI shape. A 192-vCPU metal run can
schedule ~182 concurrent streams; a 1-vCPU box caps at 6. Subprocess wall time
adds warmup, rampup, one extra stage for in-flight drain, and margin so heavy
rag sweeps are not killed early.

Per workload (chat / rag / long), autoconfig restarts `vllm serve` with that
workload's `max_model_len` (2048 / 4096 / 8192) so small-RAM hosts do not
reserve KV for unused long-context headroom. Before starting a workload,
`workload_kv_fits()` skips combos that would KV-OOM on CPU (weights-only
`model_fits` is not enough for long ctx). Budget planning includes the extra
startup time. Host vCPU/RAM come from the `server` table when querying the DB.

### Tensor / data parallelism

**CPU (multi-NUMA):** vLLM's `VLLM_CPU_OMP_THREADS_BIND=auto` drops SMT on x86
(one logical CPU per physical core) and, with a single rank, binds only to NUMA
node 0. The harness therefore writes an **explicit** bind string with one
logical CPU per physical core, partitioned NUMA-locally across TP×DP ranks.
Dockerfile `ENV …=auto` means "let the harness decide".

Divides `--gpu-memory-utilization` by the number of ranks sharing a NUMA node.
On CPU that flag is a fraction of the rank's **own memory node**, and every
worker reserves it independently, so an undivided 0.50 with DP=2 asks for 100%
of the node and kills a rank with `Available memory on node 0 … is less than
requested memory for kv`. Their sum stays under `CPU_NODE_MEMORY_BUDGET` (with
an extra multi-rank derate) so sequential KV allocation still fits; if that
leaves too little KV cache the workload is skipped by `workload_kv_fits()`
rather than crashed.

Resource sizing no longer relies on parameter-count rules of thumb when the
Hub is reachable. `--plan-only` resolves:

- exact selected weight-file bytes from Hugging Face file metadata (using the
  safetensors/bin index to avoid counting duplicate formats);
- layers, attention/KV heads, hidden size, and dtype from `config.json`;
- KV bytes/token as `2 × layers × KV-heads-per-TP-rank × head_dim × dtype_bytes`;
- actual per-NUMA-node memory from sysfs and per-device VRAM from CUDA.

Every CPU layout is checked on the node where each worker's first bound CPU
causes vLLM to allocate. Thus `nobind` correctly places every worker on one
node and is rejected when that node cannot hold all weight copies plus minimum
KV cache, even if aggregate host RAM is ample.

This preflight is deliberately conservative but is not a replacement for
vLLM initialization: GPU non-KV memory (CUDA graphs, NCCL, peak activations)
is profiled only after the worker starts. The harness therefore also extracts
vLLM's runtime `Available KV cache memory`, KV token capacity, and suggested
`--kv-cache-memory-bytes` values into each JSONL row's `runtime_memory`.
Context requirements are rounded to vLLM cache blocks (CPU 128, GPU 16), and
the 70B bitsandbytes entry is planned with the same pipeline parallelism used
by the server.

On a **2-GPU** host, default ladder TP:

| Model | Attention heads | TP | GPUs used |
|-------|-----------------|----|-----------|
| SmolLM2-135M | 9 | 1 | GPU 0 only (9 % 2 ≠ 0) |
| Qwen2.5-0.5B | 14 | 2 | both |
| Gemma-2-2B | 8 | 2 | both |
| Llama-3.1-8B | 32 | 2 | both |
| Phi-4 | 40 | 2 | both |
| Llama-3.3-70B bnb-4bit | — | pipeline-parallel-size 2 | both |

SmolLM on 2×GPU is still a real GPU run (`mode=gpu` in JSONL); `nvidia-smi
pmon` showing ~95% SM (Streaming Multiprocessor) use on one GPU and idle on the
other is expected for TP=1.

### Images and version bumps

Inspector tries GPU → Hub CPU → AVX2 CPU; first successful probe runs the full
benchmark.

Bump versions: edit `VLLM_VERSION` / `GUIDELLM_VERSION`, push to `main`; CI
rebuilds `vllm-cpu-base-avx2` (when pinned) and `benchmark-vllm-*`. For GPU,
confirm `vllm/vllm-openai:v{VLLM_VERSION}` is multi-arch on
[Docker Hub](https://hub.docker.com/r/vllm/vllm-openai/tags) before merging.
