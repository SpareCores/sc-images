# Contributor Guide

How the vLLM images are laid out and built, the build arguments they take,
how to change their vLLM and GuideLLM versions, and their unit tests.

## Image Layout

The three vLLM images differ only in their `Dockerfile` and base image. Each
`Dockerfile` installs `psutil` and `guidellm[recommended]`, at the pinned
GuideLLM version, with pip. It also copies the following files:

- the `resource-tracker` binary, from the image set by `RESOURCE_TRACKER_IMAGE`
- [`benchmark.py`](../benchmark.py), [`VLLM_VERSION`](../VLLM_VERSION), and
  [`GUIDELLM_VERSION`](../GUIDELLM_VERSION) from `vllm-common/`, to `/`

The images share the [harness](../benchmark.py) and the version files, so
their build context is the root of the
[`sc-images` repository](https://github.com/SpareCores/sc-images), as each
image's [`CONTEXT`](../../images/benchmark-vllm-gpu/CONTEXT) file sets. The
[container entrypoint](../../images/benchmark-vllm-gpu/Dockerfile#L22) of each
image is `resource-tracker -- python3 /benchmark.py`.

| Image | Base image | Architectures |
| --- | --- | --- |
| [`benchmark-vllm-gpu`](../../images/benchmark-vllm-gpu/Dockerfile) | `vllm/vllm-openai:v<VLLM_VERSION>` from Docker Hub | `amd64`, `arm64` |
| [`benchmark-vllm-cpu`](../../images/benchmark-vllm-cpu/Dockerfile) | `vllm/vllm-openai-cpu:v<VLLM_VERSION>-x86_64` for `amd64` and `vllm/vllm-openai-cpu:v<VLLM_VERSION>-arm64` for `arm64` from Docker Hub, selected by the `TARGETARCH` build argument | `amd64`, `arm64` |
| [`benchmark-vllm-cpu-avx2`](../../images/benchmark-vllm-cpu-avx2/Dockerfile) | `ghcr.io/sparecores/vllm-cpu-base-avx2:main-amd64`, vLLM built from source for AVX2 by [`vllm-cpu-base-avx2`](../../images/vllm-cpu-base-avx2/README.md) | `amd64` |

The images set the environment variables in the following table. The `/models`
path is a volume. The `USER`, `HOME`, and `TORCHINDUCTOR_CACHE_DIR` variables
are for runs as a non-root user with `--user`; no `Dockerfile` has a `USER`
instruction.

| Variable | `benchmark-vllm-gpu` | `benchmark-vllm-cpu` | `benchmark-vllm-cpu-avx2` |
| --- | --- | --- | --- |
| `BENCHMARK_VLLM_MODE` | `gpu` | `cpu` | `cpu` |
| `BENCHMARK_VLLM_ALLOW_AVX2_ONLY` | Unset | Unset | `true` |
| `VLLM_CPU_OMP_THREADS_BIND` | Unset | `auto` | `auto` |
| `TRACKER_QUIET` | `true` | `true` | `true` |
| `HF_HOME`, `HUGGINGFACE_HUB_CACHE` | `/models` | `/models` | `/models` |
| `USER` | `benchmark` | `benchmark` | `benchmark` |
| `HOME` | `/tmp` | `/tmp` | `/tmp` |
| `TORCHINDUCTOR_CACHE_DIR` | `/tmp/torch_inductor` | `/tmp/torch_inductor` | `/tmp/torch_inductor` |

## Build Arguments

| Argument | Meaning | Default |
| --- | --- | --- |
| `VLLM_VERSION` | `benchmark-vllm-gpu` and `benchmark-vllm-cpu`: tag of the base image, without the `v` prefix and the architecture suffix | `0.27.1` |
| `VLLM_CPU_BASE_AMD64` | `benchmark-vllm-cpu-avx2`: the AVX2 base image | `ghcr.io/sparecores/vllm-cpu-base-avx2:main-amd64` |
| `GUIDELLM_VERSION` | GuideLLM version installed with pip | `0.7.3` |
| `RESOURCE_TRACKER_IMAGE` | Image to copy the `resource-tracker` binary from. CI passes the image for the target architecture, `ghcr.io/sparecores/resource-tracker:main-<arch>`. | `ghcr.io/sparecores/resource-tracker:main` |

CI reads `VLLM_VERSION` and `GUIDELLM_VERSION` from the files in
`vllm-common/`, and builds each image for its architectures, after the
`resource-tracker` image it depends on. The `Dockerfile` defaults match the
files. The `benchmark-vllm-cpu-avx2` image takes its vLLM version from its
base image, which `vllm-cpu-base-avx2` builds from the same
`VLLM_VERSION` file. On a maintenance branch
(`tag/benchmark-vllm-cpu-avx2/<TAG>`), CI does not rebuild the base: in the
branch's `Dockerfile`, set `VLLM_CPU_BASE_AMD64` to the base image that the
frozen tag was built from, pinned by digest
(`ghcr.io/sparecores/vllm-cpu-base-avx2@sha256:<digest>`), or the build uses
the base's current `main`. A base tag such as `:<TAG>-amd64` is not enough: the
two images' `TAG` files can differ, and a tag can still follow `main`; see
[Fixing a Frozen Tag](../../docs/ci.md#fixing-a-frozen-tag).

To build an image locally, run the following command from the root of the
`sc-images` repository, with the image's folder name, such as
`benchmark-vllm-cpu`:

```bash
docker build -f images/<image>/Dockerfile -t <image> .
```

To check the rebuilt image, print the pinned versions:

```bash
docker run --rm <image> --version
```

## Version Changes

The `VLLM_VERSION` and `GUIDELLM_VERSION` files in `vllm-common/` pin the vLLM
and GuideLLM versions for all vLLM images. Before changing
`VLLM_VERSION`, confirm on Docker Hub that the new tags exist for both
architectures, because CI builds the images for both:

- [`vllm/vllm-openai`](https://hub.docker.com/r/vllm/vllm-openai/tags), for
  both the `linux/amd64` and `linux/arm64` platforms
- [`vllm/vllm-openai-cpu`](https://hub.docker.com/r/vllm/vllm-openai-cpu/tags),
  as both the `-x86_64` and `-arm64` tags

Each vLLM image folder, and `images/vllm-cpu-base-avx2/`, has a `TAG` file
with the release tag that CI also publishes the image under. Change it in the
same commit as `VLLM_VERSION`, or CI publishes the new vLLM under the old tag;
see [Release Tags](../../docs/ci.md#release-tags) and
[When to Change TAG](../../docs/ci.md#when-to-change-tag). To fix an image
whose tag no longer follows `main`, push a `tag/<folder>/<TAG>` maintenance
branch; see [Fixing a Frozen Tag](../../docs/ci.md#fixing-a-frozen-tag).

Changing either version makes new results incomparable with earlier ones, so
every server type would need a rerun. We do not plan to change the pinned
versions.

## Tests

The unit tests of [`benchmark.py`](../benchmark.py) are in
[`test_benchmark.py`](../test_benchmark.py) in `vllm-common/`. They include
GPU cases for the data-parallel override, the memory fit check of each GPU,
and the compute capability check.
