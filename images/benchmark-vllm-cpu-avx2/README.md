# vLLM CPU AVX2

This benchmark measures how fast AMD64 CPUs with AVX2 (Advanced Vector
Extensions 2) but without AVX-512 (Advanced Vector Extensions 512) serve LLMs
to many concurrent requests. It runs the vLLM benchmarks on vLLM built from
source: it starts each of the five
[default models](../../vllm-common/docs/workloads.md#models) that run on CPUs
with `vllm serve` and sends synthetic requests to it with GuideLLM, from one
request at a time up to peak load.

The [vLLM family manual](../../vllm-common/README.md) describes the
methodology, settings, and output that all vLLM benchmarks share, and this
page covers only what this image does differently.

Like the other vLLM benchmarks, this benchmark reports the latency and
throughput metrics of each model under load; see the manual's
[Results](../../vllm-common/README.md#results). Each JSON line in stdout also
identifies the AVX2 image and the data type that the model ran in; see
[Results](#results).

## Purpose

This image runs the same measurements as
[`benchmark-vllm-cpu`](../benchmark-vllm-cpu/README.md), on vLLM built from
source instead of the
[official vLLM CPU server image](https://hub.docker.com/r/vllm/vllm-openai-cpu)
from Docker Hub. Production tries this image after `benchmark-vllm-cpu`; see
the manual's
[Production Setup](../../vllm-common/docs/usage.md#production-setup).
See the manual's
[Purpose](../../vllm-common/README.md#purpose) for how the vLLM benchmarks
relate to the LLM inference speed that Spare Cores Navigator publishes.

## Limitations

The results of this image share the
[limitations](../../vllm-common/README.md#limitations) of the vLLM benchmarks
on CPUs. Note the following limitations of this image in addition:

- **[Data Type and Memory](#data-type):** On CPUs without AVX-512, the models
  run in float32 by default, so a host fits fewer models; see the manual's
  [CPU Memory Fit](../../vllm-common/docs/workloads.md#cpu-memory-fit).
- **[Separate vLLM Build](#requirements-and-versions):** This image runs vLLM
  built from source, not the official Docker Hub image that
  `benchmark-vllm-cpu` runs. Both images use the same vLLM version.

## Usage

Run the image via Docker with the container settings of production, with
`<limit>` set as the manual's
[Production Setup](../../vllm-common/docs/usage.md#production-setup)
describes:

```bash
docker run --rm --privileged --network host --shm-size=4g --memory=<limit> --memory-swap=<limit> --memory-swappiness=0 -e HF_TOKEN ghcr.io/sparecores/benchmark-vllm-cpu-avx2:main > results.jsonl 2> results.log
```

A minimal run needs only `--shm-size=4g` and `-e HF_TOKEN`; the other
options of the first command only reproduce production:

```bash
docker run --rm --shm-size=4g -e HF_TOKEN ghcr.io/sparecores/benchmark-vllm-cpu-avx2:main > results.jsonl 2> results.log
```

To check that this image starts on a server type before a full run, use the
[`--probe-only`](../../vllm-common/docs/usage.md#plan-and-probe-modes) option:

```bash
docker run --rm --shm-size=4g -e HF_TOKEN ghcr.io/sparecores/benchmark-vllm-cpu-avx2:main --probe-only
```

See the manual's [Usage](../../vllm-common/README.md#usage) for the Hugging
Face token, the model cache, and the 2-hour time budget.

### Requirements and Versions

This image is built on
[`vllm-cpu-base-avx2`](../vllm-cpu-base-avx2/README.md), which builds vLLM
from source, including a variant of its CPU extension for AVX2. This image
and its base are published for AMD64 only. This image and `benchmark-vllm-cpu`
take the vLLM version from the same pin, 0.27.1.

The [`Dockerfile`](./Dockerfile) sets `BENCHMARK_VLLM_ALLOW_AVX2_ONLY=true`,
which sets `avx2_only_image` to `true` in each result line and changes nothing
else; see [Results](#results).

At startup, the harness logs to stderr which of the CPU flags `avx512f`,
`avx512_bf16`, `avx2`, `asimd`, and `bf16` the CPU has, each as
`cpu_flag_<name>=yes`. For example, the log has `cpu_flag_avx2=yes` on a CPU
with AVX2, and `cpu_bf16=False` on a CPU without bfloat16 support. On a CPU
without AVX-512, the log has no `cpu_flag_avx512f` line.

### Settings

This image takes the
[options and environment variables](../../vllm-common/docs/usage.md#options)
of the vLLM benchmarks. The only default that differs from
`benchmark-vllm-cpu` is `BENCHMARK_VLLM_ALLOW_AVX2_ONLY`, which this image sets
to `true`.

### Results

The JSON lines in stdout have the fields that the manual's
[Results](../../vllm-common/README.md#results) and
[Output Fields](../../vllm-common/docs/usage.md#output-fields) describe for
CPU runs. The following fields read differently in this image:

- `avx2_only_image` is `true`, because this image sets
  `BENCHMARK_VLLM_ALLOW_AVX2_ONLY`.
- `avx512` is `false` on CPUs without AVX-512.
- `mode` is `cpu`, and `arch` is `amd64`.
- `tuning` holds the data type in `dtype`, which is `float32` by default on
  CPUs without AVX-512.

The process exits with the codes of the manual's
[Exit Codes](../../vllm-common/docs/usage.md#exit-codes).

## Workloads

This benchmark runs the `chat` and `rag` workloads of the vLLM benchmarks on
the five default models that run on CPUs, unchanged; see the manual's
[Workloads](../../vllm-common/README.md#workloads).

### Data Type

An AMD64 CPU without AVX-512 has no `avx512_bf16` flag, so on such a CPU, this
image runs the models in float32 by default; see the manual's
[Data Type](../../vllm-common/docs/workloads.md#data-type) for what this
changes in the memory check.

To see which models fit on a host before a full run, use the
[`--plan-only`](../../vllm-common/docs/usage.md#plan-and-probe-modes) option:

```bash
docker run --rm -e HF_TOKEN ghcr.io/sparecores/benchmark-vllm-cpu-avx2:main --plan-only
```

## References

The terms of the vLLM benchmarks, such as `--max-model-len`, are defined in
their [Glossary](../../vllm-common/docs/references.md).
Common terms, such as AVX2, AVX-512, and float32, are defined in the
[Spare Cores Glossary](https://docs.sparecores.com/glossary). To change or
rebuild this image, see the
[contributor guide](../../vllm-common/docs/contributors.md) of the vLLM
benchmarks.
