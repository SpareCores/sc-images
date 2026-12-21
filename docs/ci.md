# CI and Build Internals

How CI builds and tags the images: the resource-tracker binary they copy,
their release tags, build tracking, CI runners, the vLLM source builds, and
layer compression.

## resource-tracker

Benchmark images and the
[`benchmark-postgres-server`](../images/benchmark-postgres-server) service
image copy the
[resource-tracker](https://github.com/SpareCores/resource-tracker-rs) binary
from [`ghcr.io/sparecores/resource-tracker`](../images/resource-tracker). The
release version is defined in
[`images/resource-tracker/RESOURCE_TRACKER_VERSION`](../images/resource-tracker/RESOURCE_TRACKER_VERSION).

CI publishes per-arch tags (`main-amd64`, `main-arm64`) during the build matrix;
the per-level `merge` step then creates the `main` multi-arch manifest.
Benchmark image builds use
`RESOURCE_TRACKER_IMAGE=ghcr.io/sparecores/resource-tracker:main-<arch>` so
they can resolve the binary without waiting for the merged tag.

To rebuild resource-tracker and all its consumer images without registry
cache, use one of the following:

- For push builds, set the `FORCE_REBUILD_RESOURCE_TRACKER` env var in
  [`.github/workflows/push.yml`](../.github/workflows/push.yml) to `"true"`,
  and set it back to `"false"` once the consumers have been rebuilt.
- For a manual build, run **Actions → Build and publish Spare Cores images →
  Run workflow**. It rebuilds without cache by default; untick
  `force_rebuild_resource_tracker` to use the cache.

## Release Tags

An image folder may contain a `TAG` file with one Docker tag, e.g.
`images/benchmark-vllm-gpu/TAG` containing `vllm-0.27.1`. A build from `main` then
publishes the image as `:main` and also as `:<TAG>`, with the same per-arch tags
(`<TAG>-amd64`, `<TAG>-arm64`) and merged multi-arch manifest as `main`. So
`:<TAG>` follows `main` for as long as the `TAG` file keeps its value. When the
value changes, CI stops pushing the old tag, which stays frozen at its last build.

The value must be a valid Docker tag, must not be `main`, start with `main-` or
`buildcache`, or end in `-amd64` or `-arm64`
([`read-image-tag.sh`](../.github/scripts/read-image-tag.sh)).

### When to Change TAG

Change the value only when the image's benchmark results would change, e.g. a new
vLLM version, so that sc-inspector can keep running (and results stay comparable
with) the frozen image. Do not change it for fixes and changes that leave the results
alone; they reach `:<TAG>` through `main`.

### Guard

[`check-image-tags.sh`](../.github/scripts/check-image-tags.sh) stops a frozen tag from
being pushed again. For each `TAG` whose `:<TAG>` already exists in GHCR, it reads the
`org.opencontainers.image.revision` label of that image and passes only when that
commit is an ancestor of the checked commit and the `TAG` file has not changed since.
Otherwise the tag was frozen (the value moved away and came back, or was set to an
older value), or was built on a maintenance branch, and the check fails. A tag that
does not exist yet, including one of a folder that has not been published yet, passes.

It runs on every pull request
([`check-image-tags.yml`](../.github/workflows/check-image-tags.yml)), on the `TAG`
files the PR changed, and before the builds of every push to `main`, on all `TAG`
files, so it does not depend on the PR check having passed. An invalid `TAG` file or a
registry error in any folder blocks all builds on `main`. A `TAG` that keeps its value
keeps pushing, including on force-rebuilds and manual runs. Re-running a whole push
workflow after a build published a new `TAG` value passes, because that image was built
from this commit.

### Fixing a Frozen Tag

Push a maintenance branch named `tag/<folder>/<TAG>`, e.g.
`tag/benchmark-vllm-gpu/vllm-0.27.1`, created from the last commit that built the
frozen image (the `org.opencontainers.image.revision` label of the image names it)
with the fix committed on top. A push to it, or a manual run on it, builds only
`<folder>` and publishes only `:<TAG>`, `:<TAG>-amd64` and `:<TAG>-arm64`, never
`:main`. It overwrites the existing tag, which is the point of the branch. The
build fails when `images/<folder>/TAG` does not equal `<TAG>` in the branch name.
Do not use a maintenance branch for the tag that `main` still publishes (the `TAG`
file of `main` has that value): the guard then fails the next push to `main`, because
the image was built from a commit outside its history. Fix such an image on `main`.
The branch has its own build cache (`buildcache-<TAG>-<arch>`), so `main`'s is
untouched.

Images this folder depends on (`DEPENDS_ON`) are not rebuilt. Where `BUILD_ARGS` or
a Dockerfile `ARG` refers to them as `ghcr.io/sparecores/<image>:main-<arch>`, the
build pulls their current `main`, not the version the frozen image was built with.
Pin the reference in the branch's commit to the tag of that image, for example in
`images/benchmark-vllm-cpu-avx2/Dockerfile`:

```
ARG VLLM_CPU_BASE_AMD64=ghcr.io/sparecores/vllm-cpu-base-avx2:vllm-0.27.1-amd64
```

For that, the dependency needs a `TAG` of its own with the same value
(`vllm-cpu-base-avx2` has one for this reason). If it must be fixed too, push its
maintenance branch first. A dependency without a `TAG`, such as `resource-tracker`,
comes from `main`; tag it first if its newer version could change the results.

## CI Build Tracking

Every image build job runs `resource-tracker` in **standalone mode** (no
wrapped command, no `--pid`) while `docker buildx build` runs in parallel.
The `docker buildx` command only drives `buildkitd` over the API, so compiles
do not appear in a shell-wrapper process tree. Without a tracked PID,
`resource-tracker` collects system-wide CPU, memory, disk, and network (see
[`Usage.md`](https://github.com/SpareCores/resource-tracker-rs/blob/main/resource-tracker-rs-book/src/Usage.md):
*"Leave unset [pid] to collect system-wide metrics only"*). Metrics are sent
to [Sentinel](https://sentinel.sparecores.com) when the repo secret
**`SENTINEL_API_TOKEN`** is set (Settings → Secrets and variables → Actions →
Secrets). Without the token, tracking runs locally only and Sentinel upload is
skipped.

Job metadata (mirrors [sc-inspector](https://github.com/SpareCores/sc-inspector)
benchmark runs):

| Variable | CI default |
|----------|------------|
| `TRACKER_PROJECT_NAME` | `sc-images` |
| `TRACKER_JOB_NAME` | matrix entry name, e.g. `benchmark-vllm-gpu (arm64)` |
| `TRACKER_TASK_NAME` | image folder, e.g. `benchmark-vllm-gpu` |
| `TRACKER_STAGE_NAME` | workflow name |
| `TRACKER_EXTERNAL_RUN_ID` | `github.run_id`-`github.run_attempt` |
| `TRACKER_CONTAINER_IMAGE` | `ghcr.io/sparecores/<folder>:main-<arch>` |
| `TRACKER_ORCHESTRATOR` | `github-actions` |
| `TRACKER_ENV` | `ci` |
| `TRACKER_QUIET` | `true` (no metric spam in build logs) |

Scripts:
[`install-resource-tracker.sh`](../.github/scripts/install-resource-tracker.sh),
[`run-with-resource-tracker.sh`](../.github/scripts/run-with-resource-tracker.sh),
[`build-push-image.sh`](../.github/scripts/build-push-image.sh).

## CI Runners

Push builds use GitHub-hosted runners (`ubuntu-latest` for amd64,
`ubuntu-24.04-arm` for arm64). The exception is
[`vllm-cpu-base-avx2`](../images/vllm-cpu-base-avx2), which always builds on
`[self-hosted, Linux, X64, workhorse]`
([`build-level.yml`](../.github/workflows/build-level.yml)).

Manual **Run workflow** checkboxes (default: off):

| Input | When enabled |
|-------|----------------|
| `self_hosted_x64` | amd64 → `[self-hosted, Linux, X64]` |
| `self_hosted_arm64` | arm64 → `[self-hosted, Linux, Arm64]` |

Images with a `ZRAM` metadata file run
[`.github/scripts/setup-zram.sh`](../.github/scripts/setup-zram.sh) before the
build (`PERCENT=125` by default → compressed swap ≈ 1.25× RAM). Currently
enabled for [`vllm-cpu-base-avx2`](../images/vllm-cpu-base-avx2)
(source-compiled CPU image) and [`benchmark-ffmpeg`](../images/benchmark-ffmpeg).
On **GitHub-hosted** Azure kernels, `zram` is in
`linux-modules-extra-$(uname -r)`
([Launchpad #1762756](https://bugs.launchpad.net/ubuntu/bionic/+source/linux-azure/+bug/1762756));
the script installs that package when needed. If the extra-modules deb is
missing from `apt` (kernel/image drift), it keeps the default `/swapfile`.
Tune the default percent via workflow `env` `ZRAM_PERCENT`, or override per
image with a numeric `ZRAM` value.

[`vllm-cpu-base-avx2`](../images/vllm-cpu-base-avx2) compile parallelism is
computed by
[`.github/scripts/compute-build-parallelism.sh`](../.github/scripts/compute-build-parallelism.sh)
(RAM-linear on self-hosted, conservative on GitHub-hosted). GPU images use the
multi-arch Hub [`vllm/vllm-openai`](https://hub.docker.com/r/vllm/vllm-openai/tags)
base, so there is no in-repo CUDA source build.

## vLLM Source Builds

The following subsections apply only to source-built vLLM images, currently
[`vllm-cpu-base-avx2`](../images/vllm-cpu-base-avx2) on the self-hosted
`workhorse` runner.

### sccache

Images with a `SCCACHE` metadata file compile C++/CUDA through
[sccache](https://github.com/mozilla/sccache) with an S3 backend (bucket in
`us-west-2`, 90-day lifecycle).

Repo configuration (set by Pulumi after `pulumi up`):

| Name | Kind | Purpose |
|------|------|---------|
| `SCCACHE_BUCKET` | Actions variable | S3 bucket name |
| `SCCACHE_REGION` | Actions variable | Bucket region (`us-west-2`) |
| `SC_IMAGES_GHA_ROLE_ARN` | Actions secret | OIDC role for read/write on the bucket |

Each build uses prefix `{folder}/{arch}/` (e.g. `vllm-cpu-base-avx2/amd64/`)
via `SCCACHE_S3_KEY_PREFIX`. Docker layer cache is exported to **GHCR**
(`buildcache-<arch>`) and **GitHub Actions cache** (`type=gha`, scope
`{folder}-{arch}` or `{folder}-{arch}-v{VLLM_VERSION}` for source-built vLLM
CPU base). The `sccache` tool caches compiler objects inside the vLLM source
compile steps.

Coverage when enabled:

| Stage | Mechanism |
|-------|-----------|
| `rust-build` | `RUSTC_WRAPPER=/usr/local/bin/sc-rust-wrap` for `cargo`, a script that runs `sccache`; `CC`/`CXX` absolute paths for build-script C compiles (`openssl-sys`, etc.) |
| `csrc-build` / `vllm-build` wheel | CMake compiler launchers via `setup.py`, which the build rewrites from `CMAKE_*_COMPILER_LAUNCHER=sccache` to `/usr/local/bin/sccache-wrapper`; `RUSTC_WRAPPER` unset so C++ is not double-wrapped |

Version 0.15.0 of `sccache` is installed to `/usr/bin/sccache`. By default,
the build sets `SCCACHE_IGNORE_SERVER_IO_ERROR=1`, so errors of the S3 storage
do not fail the build. With `SCCACHE_VERBOSE=1`, it sets the variable to `0`:
the vLLM build still falls back to a plain compile on the errors that
`sccache-wrapper` lists, but the Rust build has no fallback.

Currently enabled for `vllm-cpu-base-avx2`.

### Sharing the Layer Cache Between GitHub- and Self-Hosted Runners

A slow image can be pre-warmed on a self-hosted runner and then finished
quickly on a GitHub-hosted one, but only if both produce identical BuildKit
cache keys. Two things break that by default, and both are handled for
source-built images:

- **Floating base tags and per-runner build args.** `ARG max_jobs` and
  `ENV CARGO_BUILD_JOBS` are baked to the 64 GiB reference values and
  `FROM ubuntu:22.04` is pinned by digest, so the Dockerfile is byte-identical
  everywhere
  ([`.github/scripts/tune-vllm-cpu-dockerfile.sh`](../.github/scripts/tune-vllm-cpu-dockerfile.sh)
  prints its `sha256`). Actual parallelism is injected at build time through
  the `vllm_parallelism` BuildKit secret, whose *content* is excluded from the
  cache key.
- **Build context ownership.** BuildKit hashes local contexts with a V1 tarsum
  covering name, mode, uid, gid, size, and content. It excludes `mtime` but not
  uid/gid. GitHub-hosted runners check out as `runner`, self-hosted ones as
  `ubuntu`, so identical sources would hash differently and every `COPY` (plus
  the entire graph below it) would miss.
  [`.github/scripts/normalize-context-ownership.sh`](../.github/scripts/normalize-context-ownership.sh)
  chowns the context to a canonical `0:0` before the build; `build-level.yml`
  reclaims workspace ownership on persistent runners before `actions/checkout`
  cleans it.

Changing any of the above invalidates the published `buildcache-<arch>`, so
re-warm once on a self-hosted runner before relying on it from GitHub-hosted
runners.

## Layer Compression

Published images use **zstd** layer compression (`oci-mediatypes=true`,
`force-compression=true`) so pulls on sc-inspector VMs decompress faster than
gzip (Docker's default). Requires Docker Engine ≥ 23.0 on pull clients.
Implemented in [`build-push-image.sh`](../.github/scripts/build-push-image.sh);
override with `BUILD_COMPRESSION=gzip` to revert to the legacy format.

CI push compression runs inside BuildKit's Go zstd encoder
([moby/buildkit#2345](https://github.com/moby/buildkit/issues/2345)); there is
no `zstd -T` equivalent exposed on `docker buildx build`. It uses limited
block-level concurrency (tied to `GOMAXPROCS` in the `buildkitd` container),
not `libzstd`'s multi-threaded mode.
