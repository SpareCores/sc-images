# Contributor Guide

The PassMark image can be built locally, and its build source and terminal
libraries are part of that setup. Contributor guidance explains where the
PassMark build comes from and which terminal libraries it uses.

## Local Development

Build the image locally from the `sc-images` root:

```bash
docker build -t benchmark-passmark:local images/benchmark-passmark
```

CI builds the image for `amd64` and `arm64`, the default platforms, because
the image has no `PLATFORMS` file. It copies the `resource-tracker` binary from
the image set by the `RESOURCE_TRACKER_IMAGE` build argument: the
[`Dockerfile`](../Dockerfile) defaults to
`ghcr.io/sparecores/resource-tracker:main`, and CI sets
`ghcr.io/sparecores/resource-tracker:main-${ARCH}` in
[`BUILD_ARGS`](../BUILD_ARGS).

## PassMark Archives

The image installs PassMark PerformanceTest for Linux 11.0 build 1004 from the
archives in [`pkgs/`](../pkgs):

- amd64: `PerformanceTest_Linux_x86-64_11.0.1004.zip`
- arm64: `PerformanceTest_Linux_ARM64_11.0.1004.zip`

The binary is installed as `/usr/local/bin/pt_linux`.

`passmark.com` publishes no versioned download URLs and serves only the latest
release, so the build does not download PassMark. To change the PassMark
build, replace the archives, update the two `COPY` lines in the
[`Dockerfile`](../Dockerfile) that name them, and check `Version.Build` in the
results. See
[PassMark Version](../README.md#passmark-version) for how this affects
results.

## Terminal Libraries

The image installs the legacy `libtinfo5` and `libncurses5` terminal libraries
for PassMark from `.deb` files in [`pkgs/`](../pkgs), because they might be
deleted from the package mirrors:

- amd64: version `6.4-2`
- arm64: version `6.2-0ubuntu2.1`
