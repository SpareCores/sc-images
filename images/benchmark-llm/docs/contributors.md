# Contributor Guide

This guide documents the llama.cpp image layout and its build arguments,
explaining how to build the image and configure it for maintainers' needs.

## Image Layout

The [`Dockerfile`](../Dockerfile) builds the image from the official llama.cpp
container images, at the build set by `LLAMA_CPP_BUILD`:

- **AMD64:** the final stage is `ghcr.io/ggml-org/llama.cpp:full-cuda-<build>`,
  with its llama.cpp build moved to `/llama_cpp_gpu`. That build also contains
  the CPU backends for every x86-64 CPU generation, so `/llama_cpp_cpu` is a
  symbolic link to it, used on servers without a CUDA device. The separate CPU
  image (`full-<build>`) is not used on AMD64, because it needs a newer glibc
  than the CUDA image has.
- **Arm64:** the final stage is `ghcr.io/ggml-org/llama.cpp:full-<build>`, with
  its llama.cpp build moved to `/llama_cpp_cpu`. There is no CUDA build.

The image installs `psutil` with pip (with `--break-system-packages`, as the
base images have an externally managed Python), copies the `resource-tracker`
binary, and declares `/models` as a volume. The container entrypoint is
`resource-tracker -- /benchmark.py`, with `TRACKER_QUIET=true`.

## Build Arguments

| Argument | Meaning | Default |
| --- | --- | --- |
| `LLAMA_CPP_BUILD` | Tag of the llama.cpp container images. Both the AMD64 and the Arm64 images must exist for the tag. | `b13326` |
| `RESOURCE_TRACKER_IMAGE` | Image to copy the `resource-tracker` binary from. CI passes the image for the target architecture, `ghcr.io/sparecores/resource-tracker:main-<arch>`. | `ghcr.io/sparecores/resource-tracker:main` |

On pushes to `main`, CI builds the image for `amd64` and `arm64`, after the
`resource-tracker` image it depends on.

To build the image locally, run the following command from the root of the
[`sc-images`](https://github.com/SpareCores/sc-images) repository; the image
folder is the build context:

```bash
docker build --build-arg LLAMA_CPP_BUILD=b13326 -t benchmark-llm images/benchmark-llm
```

To check the rebuilt image, print the llama.cpp commit hash:

```bash
docker run --rm benchmark-llm --version
```

Changing `LLAMA_CPP_BUILD` or the default models makes new results
incomparable with the published ones. Comparable results would need a rerun on
every server type; see
[Fixed Models and Build](./limitations.md#fixed-models-and-build).

Such a change also needs a new value in the image's `TAG` file (set to
`llama-b13326`), so that each published tag keeps its llama.cpp build.
`:llama-b4753` is frozen at the build that production measured; fixes to it go
on the `tag/benchmark-llm/llama-b4753` branch. See
[Release Tags](../../../docs/ci.md#release-tags) for the full rules.
