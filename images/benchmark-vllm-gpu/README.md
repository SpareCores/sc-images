# vLLM GPU

This benchmark measures how fast NVIDIA GPUs serve many concurrent requests
to LLMs. It is the GPU image of the vLLM benchmarks: it starts each
[default model](../../vllm-common/docs/workloads.md#models) with vLLM
(`vllm serve`), from the smallest to the largest, and sends synthetic requests
to it with GuideLLM, from one request at a time up to peak load.

The [vLLM family manual](../../vllm-common/README.md) describes the
methodology, settings, and output that all vLLM benchmarks share. This page
covers only what this benchmark does differently.

Like the other vLLM benchmarks, this benchmark reports the latency and
throughput metrics of each model under load; see the manual's
[Results](../../vllm-common/README.md#results).

## Purpose

On NVIDIA GPUs, `benchmark-vllm-gpu` runs the vLLM benchmarks with the
[official vLLM server image](https://hub.docker.com/r/vllm/vllm-openai) from
Docker Hub. See the manual's [Purpose](../../vllm-common/README.md#purpose)
for how the vLLM benchmarks relate to the
[LLM inference speed](../benchmark-llm/README.md) that
[Spare Cores Navigator](https://docs.sparecores.com/overview) publishes.

## Limitations

The results of this benchmark share the
[limitations](../../vllm-common/README.md#limitations) of the vLLM benchmarks
on GPUs. In addition, `benchmark-vllm-gpu` has the following limitation:

- **[NVIDIA GPUs Only](#gpu-requirements):** This benchmark needs NVIDIA GPUs
  with CUDA (Compute Unified Device Architecture) compute capability 8.0 or
  newer, the Ampere generation or later. If no GPU is visible or the GPUs are
  older, it exits with code 1.

## Usage

To run this benchmark on all GPUs, with 4 GiB of shared memory and a
Hugging Face access token in `HF_TOKEN`:

```bash
docker run --rm --gpus all --shm-size=4g -e HF_TOKEN ghcr.io/sparecores/benchmark-vllm-gpu:main > results.jsonl 2> results.log
```

See the manual's [Usage](../../vllm-common/README.md#usage) for the
Hugging Face access token, the model cache, the 2-hour time budget, and the
[options](../../vllm-common/docs/usage.md#options) and
[environment variables](../../vllm-common/docs/usage.md#environment-variables)
that this benchmark takes.

### GPU Requirements

The [`Dockerfile`](./Dockerfile) builds the image on `vllm/vllm-openai:v0.27.1`
from Docker Hub. The `:main` tag has variants for AMD64 and Arm64; the Arm64
variant is built but has not run in production.

The host needs the NVIDIA driver and the NVIDIA Container Toolkit for the
`docker run` option `--gpus`.

At startup, this benchmark reads the CUDA compute capability of each visible
GPU. It needs GPUs with compute capability 8.0 or newer (the Ampere
generation or later), such as the NVIDIA A10G or L40S. The older T4G is not
supported. If the GPUs have compute capability below 8.0, this benchmark logs
an error and exits with code 1. On a T4G, the error starts with
`GPU compute capability (7, 5) is below 8.0 required by benchmark-vllm-gpu`.

If no GPU is visible (for example, when `--gpus` is missing) or the GPUs'
compute capability cannot be read, the capability check passes. In either
case, the later [GPU memory
check](../../vllm-common/docs/workloads.md#gpu-memory-fit) rejects every model,
so this benchmark logs each one as skipped for insufficient memory and exits
with code 1.

To check that the container sees the GPUs and which models fit before a run,
run the image with `--plan-only`, which starts no vLLM server; see
[Plan and Probe Modes](../../vllm-common/docs/usage.md#plan-and-probe-modes).

### Results

The JSON lines in stdout have the fields that the manual's
[Results](../../vllm-common/README.md#results) and
[Output Fields](../../vllm-common/docs/usage.md#output-fields) describe for
GPU runs.

## Workloads

This benchmark runs the three workloads of the vLLM benchmarks (`chat`,
`rag`, and `long`) on the six default models; see the manual's
[Workloads](../../vllm-common/README.md#workloads). The
[Load Settings](../../vllm-common/docs/workloads.md#load-settings) section
gives the GPU load formulas, with production examples.

## References

The terms of the vLLM benchmarks, such as `--max-model-len`, are defined in
their [Glossary](../../vllm-common/docs/references.md).
Common terms, such as GuideLLM, CUDA, and tensor parallelism, are defined in
the [Spare Cores Glossary](https://docs.sparecores.com/glossary). To change
or rebuild `benchmark-vllm-gpu`, see the
[contributor guide](../../vllm-common/docs/contributors.md) of the vLLM
benchmarks.
