# vLLM CPU

This benchmark measures how fast AMD64 and Arm64 CPUs serve LLMs under many
concurrent requests. It is one of the two CPU images of the vLLM benchmarks,
with [`benchmark-vllm-cpu-avx2`](../benchmark-vllm-cpu-avx2/README.md). It
starts each [default model](../../vllm-common/docs/workloads.md#models) that
runs on CPUs in a vLLM server (`vllm serve`) and sends synthetic requests to
it with GuideLLM, from one request at a time up to peak load.

The [vLLM family manual](../../vllm-common/README.md) describes the
methodology, settings, and output that all vLLM benchmarks share, and this
page covers only what this benchmark does differently. For each model, this
benchmark reports latency and throughput metrics under load; see the
manual's [Results](../../vllm-common/README.md#results).

## Purpose

This benchmark runs vLLM on CPUs, with the
[official vLLM CPU server images](https://hub.docker.com/r/vllm/vllm-openai-cpu)
from Docker Hub. In production, the
[Inspector](https://docs.sparecores.com/overview#how-it-works) of
[Spare Cores Navigator](https://docs.sparecores.com/overview) tries this
image when the
[`benchmark-vllm-gpu`](../benchmark-vllm-gpu/README.md) image is skipped
or its setup step fails; see
[Production Setup](../../vllm-common/docs/usage.md#production-setup).

This benchmark also runs on AMD64 CPUs with AVX2 (Advanced Vector
Extensions 2) but without AVX-512 (Advanced Vector Extensions 512). The
[`benchmark-vllm-cpu-avx2`](../benchmark-vllm-cpu-avx2/README.md) image was
made for such CPUs. Either image works on these CPUs, and both run the models
in float32 by default. In production, this image runs first on such CPUs, and
`benchmark-vllm-cpu-avx2` only when this image's setup step fails.

See the manual's [Purpose](../../vllm-common/README.md#purpose) for how the
vLLM benchmarks relate to the
[LLM inference speed](../benchmark-llm/README.md) that the Navigator
publishes.

## Limitations

The results of this benchmark share the
[limitations](../../vllm-common/README.md#limitations) of the vLLM benchmarks
on CPUs. In addition, `benchmark-vllm-cpu` has the following limitation:

- **[No AVX2 Check](#requirements-and-versions):** On AMD64 CPUs without AVX2,
  vLLM 0.27.1 loads its AVX2 build anyway. Such CPUs are not supported,
  although the server can still start on them. This benchmark does not check
  for AVX2, but its stderr log has the line `cpu_flag_avx2=yes` when the CPU
  has the flag. To check before a run, look for that line in the stderr of a
  [`--plan-only` run](../../vllm-common/docs/usage.md#plan-and-probe-modes).

## Usage

Export a Hugging Face access token as `HF_TOKEN` first; without it, the run
skips the
[gated `gemma-2b` and `llama-8b` models](../../vllm-common/docs/usage.md#hugging-face-access-and-model-cache).
Then, to run this benchmark with 4 GiB of shared memory:

```bash
docker run --rm --shm-size=4g -e HF_TOKEN ghcr.io/sparecores/benchmark-vllm-cpu:main > results.jsonl 2> results.log
```

To run it with the container settings of production instead, with `<limit>`
set as the manual's
[Production Setup](../../vllm-common/docs/usage.md#production-setup)
describes:

```bash
docker run --rm --privileged --network host --shm-size=4g --memory=<limit> -e HF_TOKEN ghcr.io/sparecores/benchmark-vllm-cpu:main > results.jsonl 2> results.log
```

The manual describes the following for this benchmark:

- [the Hugging Face access token and the model cache](../../vllm-common/docs/usage.md#hugging-face-access-and-model-cache)
- [the 2-hour time budget](../../vllm-common/docs/workloads.md#time-budget)
- the [options](../../vllm-common/docs/usage.md#options)
- the
  [environment variables](../../vllm-common/docs/usage.md#environment-variables)

### Requirements and Versions

The image is built on `vllm/vllm-openai-cpu:v0.27.1-x86_64` for AMD64 and
`vllm/vllm-openai-cpu:v0.27.1-arm64` for Arm64. Its `:main` tag has a variant
for each architecture. Production runs its `:vllm-0.27.1` tag, which stays on
vLLM 0.27.1 and also has a variant for each architecture.

On AMD64, vLLM 0.27.1 ships three builds of the vLLM CPU extension: one for
AVX-512 with AMX (Advanced Matrix Extensions), one for AVX-512, and one for
AVX2. At startup, vLLM loads one of them, chosen by the CPU flags as follows
([`cpu.py`](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/platforms/cpu.py#L435-L454)):

- the AVX-512 with AMX build on CPUs with the `avx512_bf16` flag
- the AVX-512 build on other CPUs with AVX-512
- the AVX2 build on all other CPUs

So the image runs on AMD64 CPUs with AVX2, with or without AVX-512. vLLM has
no build for AMD64 CPUs without AVX2. On Arm64, this benchmark does not check
the CPU generation.

The data type depends on the CPU flags. By default, this benchmark runs the
models in the following data types; see
[Data Type](../../vllm-common/docs/workloads.md#data-type):

- bfloat16 on Arm64 CPUs with the `bf16` flag
- bfloat16 on AMD64 CPUs with the `avx512_bf16` flag
- float32 on all other CPUs

### Results

The JSON lines in stdout have the fields that the manual's
[Results](../../vllm-common/README.md#results) and
[Output Fields](../../vllm-common/docs/usage.md#output-fields) describe for
CPU runs. In this benchmark, the following fields have these values:

- `arch` is `amd64` or `arm64`.
- `avx512` tells whether an AMD64 CPU has AVX-512 (the `avx512f` flag), and
  is `null` on Arm64.
- `avx2_only_image` is `false`.

For the exit codes, see the manual's
[Exit Codes](../../vllm-common/docs/usage.md#exit-codes).

## Workloads

This benchmark runs the `chat` and `rag` workloads of the vLLM benchmarks on
the five default models that run on CPUs, all but the GPU-only `llama-70b-awq`;
see the manual's [Workloads](../../vllm-common/README.md#workloads).

## References

The terms of the vLLM benchmarks, such as `--max-model-len`, are defined in
their [Glossary](../../vllm-common/docs/references.md).
Common terms, such as GuideLLM, AVX-512, and float32, are defined in the
[Spare Cores Glossary](https://docs.sparecores.com/glossary). To change or
rebuild this image, see the
[contributor guide](../../vllm-common/docs/contributors.md) of the vLLM
benchmarks.
