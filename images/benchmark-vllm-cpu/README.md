# vLLM CPU

This benchmark measures how fast AMD64 and Arm64 CPUs serve LLMs to many
concurrent requests. It is
the CPU image of the vLLM benchmarks: it starts each default model with vLLM
(`vllm serve`) on the CPU and sends synthetic requests to it with GuideLLM,
from one request at a time up to peak load.

The [vLLM family manual](../../vllm-common/README.md) describes the
methodology, settings, and output that all vLLM benchmarks share, and this
page covers only what this image does differently.

Like the other vLLM benchmarks, this benchmark reports the latency and
throughput [metrics](../../vllm-common/README.md) of each model under load;
see the manual's [Results](../../vllm-common/README.md#results).

## Purpose

This image runs the vLLM benchmarks on CPUs, with the
[official vLLM CPU server images](https://hub.docker.com/r/vllm/vllm-openai-cpu)
from Docker Hub. Production tries it on every server type where
[`benchmark-vllm-gpu`](../benchmark-vllm-gpu/README.md) does not run.

It also runs on AMD64 CPUs with AVX2 (Advanced Vector Extensions 2) but
without AVX-512 (Advanced Vector Extensions 512), such as AMD EPYC Zen 3. See
the manual's
[Purpose](../../vllm-common/README.md#purpose) for how the vLLM benchmarks
relate to the LLM inference speed that Spare Cores Navigator publishes.

## Limitations

The results of this image share the
[limitations](../../vllm-common/README.md#limitations) of the vLLM benchmarks
on CPUs. Note the following limitations of this image in addition:

- **[Float32 Without AVX-512](../../vllm-common/docs/workloads.md#data-type):**
  An AMD64 CPU without AVX-512 has no `avx512_bf16` flag, so it runs the models
  in float32, with twice the memory per weight of bfloat16. Such a server type
  fits fewer models, and its results are not comparable with those of a
  server type that runs bfloat16.

- **[No CPU Feature Check](#requirements-and-versions):** On AMD64, vLLM needs
  at least AVX2, but this benchmark does not check for it. On a CPU without
  AVX2, the vLLM server fails to start.

## Usage

Run the image via Docker with the container settings of production, with
`<limit>` set as the manual's
[Production Setup](../../vllm-common/docs/usage.md#production-setup)
describes:

```bash
docker run --rm --privileged --network host --shm-size=4g --memory=<limit> --memory-swap=<limit> --memory-swappiness=0 -e HF_TOKEN ghcr.io/sparecores/benchmark-vllm-cpu:main > results.jsonl 2> results.log
```

A minimal run needs only `--shm-size=4g` and `-e HF_TOKEN`; the other
options of the first command only reproduce production:

```bash
docker run --rm --shm-size=4g -e HF_TOKEN ghcr.io/sparecores/benchmark-vllm-cpu:main > results.jsonl 2> results.log
```

See the manual's [Usage](../../vllm-common/README.md#usage) for the Hugging
Face token, the model cache, the 2-hour time budget, and the
[settings](../../vllm-common/docs/usage.md#options) that this image takes.

### Requirements and Versions

The image is built on the official vLLM CPU server images from Docker Hub,
`vllm/vllm-openai-cpu:v0.35.0-x86_64` for AMD64 and
`vllm/vllm-openai-cpu:v0.35.0-arm64` for Arm64, and its `:main` tag has
variants for both.

On AMD64, vLLM 0.35.0 ships three variants of its CPU extension: for
AVX-512 with BF16 (and AMX, Advanced Matrix Extensions), for AVX-512, and for
AVX2. It loads the best one that the CPU supports at startup
([`cpu.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/platforms/cpu.py#L689-L722)),
so the image runs on AMD64 CPUs with AVX2, with or without AVX-512. A CPU
without AVX2 is not supported, and this benchmark does not check for AVX2.

This benchmark does not check the Arm64 CPU generation either. On CPUs
without the `bf16` flag on Arm64 or the `avx512_bf16` flag on AMD64, it runs
the models in float32; see
[Data Type](../../vllm-common/docs/workloads.md#data-type).

### Results

The JSON lines in stdout have the fields that the manual's
[Results](../../vllm-common/README.md#results) and
[Output Fields](../../vllm-common/docs/usage.md#output-fields) describe for
CPU runs. In this image, `arch` is `amd64` or `arm64`, and `avx512` tells
whether an AMD64 CPU has AVX-512 and is `null` on Arm64.

The process exits with the codes of the manual's
[Exit Codes](../../vllm-common/docs/usage.md#exit-codes).

## Workloads

This benchmark runs the `chat` and `rag` workloads of the vLLM benchmarks on
the two default models that run on CPUs; see the manual's
[Workloads](../../vllm-common/README.md#workloads).

## References

The terms of the vLLM benchmarks, such as `--max-model-len`, are defined in
their [Glossary](../../vllm-common/docs/references.md).
Common terms, such as GuideLLM, NUMA (Non-Uniform Memory Access), and
AVX-512, are defined in the
[Spare Cores Glossary](https://docs.sparecores.com/glossary). To change or
rebuild this image, see the
[contributor guide](../../vllm-common/docs/contributors.md) of the vLLM
benchmarks.
