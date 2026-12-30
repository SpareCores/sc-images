# sc-images

Spare Cores container images collect details about cloud server hardware and
benchmark server performance for the
[Spare Cores Navigator](https://docs.sparecores.com/overview). The Navigator's
[Inspector](https://github.com/SpareCores/sc-inspector) runs these images on
cloud servers and publishes the results in the Navigator, which lists more
than 5,000 cloud server types.

Each image is built for `amd64` and `arm64` unless its docs say otherwise. The
docs of each image can be found linked from the [image list](#images),
published at `https://docs.sparecores.com/images/<image>/`.

## Usage

Run an image via Docker:

```shell
docker run --rm ghcr.io/sparecores/<image>:main
```

Some images have no default command. Append a command after the image name.
For example, run `benchmark` with a script such as `openssl.sh`. The
`stress-ng` image uses `sh` as its entrypoint, so pass the stressor with
`-c 'stress-ng --cpu 1'`.

Other images need extra parameters, such as environment variables or Docker
options. See the production commands and parameters in
[`inspector/tasks.py`](https://github.com/SpareCores/sc-inspector/blob/main/inspector/tasks.py)
in the `sc-inspector` repository. Where an image has docs, its main page
lists its settings, its output, and any extra Docker options it needs;
otherwise, see its `Dockerfile`.

Some images need the following extra Docker options:

- **GPUs:** `--gpus all` for `benchmark-vllm-gpu`, `nvbandwidth`, and
  `llama.cpp`, and for the GPU runs of `benchmark-llm` and `benchmark-ffmpeg`.
- **Shared memory:** `--shm-size=4g` for benchmarks of the
  [vLLM family](vllm-common), which fail with Docker's default 64 MiB
  `/dev/shm`.
- **Privileged mode:** `--privileged` for `dmidecode`, `hwinfo`, and `virtualization`,
  and for the images that raise their priority with `nice -n -20`:
  `benchmark`, `benchmark-passmark`, `benchmark-pgbench-postgres`,
  `benchmark-postgres-server`, `benchmark-redis`, and `benchmark-web`. Without
  it, the `nice` images run at normal priority, and `benchmark-web` also needs
  `--ulimit nofile=1048576` to start. The narrower `--cap-add=SYS_NICE` is enough
  to raise the priority.
- **Production conditions:** k8s-inspector runs the benchmark Pods privileged,
  with host networking (`benchmark-redis` and `benchmark-web` use their own Pod
  network namespace instead, because the host's netfilter rules slow loopback
  traffic), and leaves the kernel's CPU vulnerability mitigations on, as the
  earlier VM-based inspector did. Booting with `mitigations=off` would raise
  loopback- and syscall-heavy results by about 10-19 %, but then no result
  would be comparable with the earlier ones. The measurements are in the
  [k8s-inspector node profile](https://github.com/SpareCores/k8s-inspector/blob/main/docs/explanation/node-profile.md#measurement-conditions).
- **Disk access:** `--privileged --pid=host` for `benchmark-storage`. It
  unmounts and overwrites every disk it may write to, so do not run it on a
  machine with data you need.

Benchmark images run their workload under
[`resource-tracker`](https://github.com/SpareCores/resource-tracker-rs), which
samples CPU, memory, disk, network, and GPU usage once per second. An interrupted
run (`docker stop`, Ctrl+C) exits with code 0, with partial or no output, because
`resource-tracker` receives the signal.

## Images

The following tables list the images by their `CATEGORY`. Where an image has
docs, its main page covers what the image measures, how to run it, and how to
read its output.

### Benchmarks

| Image | Description | Docs |
| ----- | ----------- | ---- |
| [`benchmark`](images/benchmark) | General CPU, memory, and compression benchmarks, including Geekbench 6, OpenSSL, and LMbench. | [Docs](https://docs.sparecores.com/images/benchmark/) |
| [`benchmark-ffmpeg`](images/benchmark-ffmpeg) | Measures FFmpeg video and audio transcoding speed on CPUs and NVIDIA GPUs. | [Docs](https://docs.sparecores.com/images/benchmark-ffmpeg/) |
| [`benchmark-llm`](images/benchmark-llm) | Measures single-stream LLM inference speed with llama.cpp on CPUs and NVIDIA GPUs. | [Docs](https://docs.sparecores.com/images/benchmark-llm/) |
| [`benchmark-passmark`](images/benchmark-passmark) | Measures CPU and memory performance with PassMark PerformanceTest. | [Docs](https://docs.sparecores.com/images/benchmark-passmark/) |
| [`benchmark-pgbench-postgres`](images/benchmark-pgbench-postgres) | PostgreSQL benchmark with pgbench that measures read-only transaction speed and latency on a local or remote server. | [Docs](https://docs.sparecores.com/images/benchmark-pgbench-postgres/) |
| [`benchmark-redis`](images/benchmark-redis) | Measures Redis throughput and latency with memtier_benchmark, one server and client pair per CPU. | [Docs](https://docs.sparecores.com/images/benchmark-redis/) |
| [`benchmark-storage`](images/benchmark-storage) | Measures raw disk speed and latency with fio, for single disks and groups of identical disks. | [Docs](https://docs.sparecores.com/images/benchmark-storage/) |
| [`benchmark-vllm-cpu`](images/benchmark-vllm-cpu) | Measures LLM serving speed and latency with vLLM on Arm64 CPUs and on AMD64 CPUs with AVX2 or AVX-512. | [Docs](https://docs.sparecores.com/images/benchmark-vllm-cpu/) |
| [`benchmark-vllm-cpu-avx2`](images/benchmark-vllm-cpu-avx2) | Measures LLM serving speed and latency with vLLM on AMD64 CPUs with AVX2 but without AVX-512. | [Docs](https://docs.sparecores.com/images/benchmark-vllm-cpu-avx2/) |
| [`benchmark-vllm-gpu`](images/benchmark-vllm-gpu) | Measures LLM serving speed and latency with vLLM on NVIDIA GPUs. | [Docs](https://docs.sparecores.com/images/benchmark-vllm-gpu/) |
| [`benchmark-web`](images/benchmark-web) | Static web server benchmark, serving files with binserve and measuring throughput and latency with wrk. | [Docs](https://docs.sparecores.com/images/benchmark-web/) |
| [`membench`](https://github.com/SpareCores/sc-membench) | Measures memory bandwidth and latency with the Spare Cores membench tool. | [Docs](https://github.com/SpareCores/sc-membench#readme) |
| [`nvbandwidth`](images/nvbandwidth) | Measures memory copy bandwidth and latency between CPUs and NVIDIA GPUs, and between GPUs, with nvbandwidth. | [Docs](https://docs.sparecores.com/images/nvbandwidth/) |
| [`stress-ng`](images/stress-ng) | Measures CPU, memory, and kernel performance with stress-ng, from one worker up to all CPUs. | [Docs](https://docs.sparecores.com/images/stress-ng/) |
| [`stress-ng-longrun`](images/stress-ng-longrun) | Measures how sustained CPU throughput changes over 24 hours with stress-ng, under a CPU load that rises during the run. | [Docs](https://docs.sparecores.com/images/stress-ng-longrun/) |

### Hardware Discovery

| Image | Description | Docs |
| ----- | ----------- | ---- |
| [`dmidecode`](images/dmidecode) | Reports a server's hardware details, such as memory devices and firmware, with dmidecode. | [Docs](https://docs.sparecores.com/images/dmidecode/) |
| [`hwinfo`](images/hwinfo) | Reports a server's CPU, memory, disk, and topology details with lshw, lscpu, and other hardware tools. | [Docs](https://docs.sparecores.com/images/hwinfo/) |
| [`virtualization`](images/virtualization) | Checks with kvm-ok whether a server supports KVM hardware virtualization. | [Docs](https://docs.sparecores.com/images/virtualization/) |

### Services

| Image | Description | Docs |
| ----- | ----------- | ---- |
| [`benchmark-postgres-server`](images/benchmark-postgres-server) | PostgreSQL 18 server with default settings, used as the remote target of the pgbench PostgreSQL benchmark. | [Docs](https://docs.sparecores.com/images/benchmark-postgres-server/) |

### Base Images

| Image | Description | Docs |
| ----- | ----------- | ---- |
| [`llama.cpp`](images/llama.cpp) | Runs llama.cpp's server on NVIDIA GPUs, built from source. | [Docs](https://docs.sparecores.com/images/llama.cpp/) |
| [`resource-tracker`](images/resource-tracker) | Provides the Resource Tracker binary, which other images copy and run their workloads under. | [Docs](https://docs.sparecores.com/images/resource-tracker/) |
| [`vllm-cpu-base-avx2`](images/vllm-cpu-base-avx2) | Provides a vLLM build for AMD64 CPUs with AVX2 but without AVX-512, for benchmark-vllm-cpu-avx2 to use as a base. | [Docs](https://docs.sparecores.com/images/vllm-cpu-base-avx2/) |

The following docs cover more than one image. Where a covered image has a main
page of its own, that page describes only what differs:

- The [vLLM family manual](vllm-common) in `vllm-common/`, which is not
  a published image, covers the vLLM family's benchmarks.
- The `benchmark-pgbench-postgres` docs cover `benchmark-postgres-server`.
- The `stress-ng` docs cover `stress-ng-longrun`.

### Internal

The following images are not part of the Navigator, so they have no page on
the docs site.

| Image | Description |
| ----- | ----------- |
| [`fetcher`](images/fetcher) | Node-level artifact fetcher of the Spare Cores Inspector: downloads the model files that benchmark tasks need into the node's shared models directory, ahead of the benchmarks and at idle priority, and deletes them when every task that needs them is done. |
| [`frankenscube-cp-agent`](images/frankenscube-cp-agent) | Control-plane node agent of the frankenscube cluster: the S3 lease that elects the one active headscale, its restore, certificate and bootstrap, and the node's heartbeats and directives. |
| [`frankenscube-derper`](images/frankenscube-derper) | Tailscale DERP relay (derper), built from a pinned tailscale version, serving the DERP regions of the frankenscube cluster's headscale. |

## Contributing

See the following pages for maintaining and extending the
[`sc-images`](https://github.com/SpareCores/sc-images) repository:

- [Adding an Image](docs/contributors.md): the folder layout, the metadata
  files that control each image's build, and how dependencies are ordered.
- [CI and Build Internals](docs/ci.md): how CI builds, caches, tracks, and
  publishes the images.

## License

The `sc-images` repository is licensed under the
[Mozilla Public License 2.0](LICENSE).
