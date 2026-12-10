# Legacy Benchmarks

This image bundles four independent benchmarking tools that measure general
CPU and memory performance: OpenSSL's `openssl speed`, LMbench's `bw_mem`
(memory bandwidth tool), a set of Python compression libraries, and
Geekbench 6. Each tool has its own script, and each run of the image runs one
script. These are the legacy benchmarks: the first ones Spare Cores collected,
before each new benchmark got an image of its own.

The tools report the following:

- **OpenSSL speed:** Throughput in bytes per second per algorithm and block
  size.
- **`bw_mem`:** Memory bandwidth in MB/s per operation and buffer size.
- **Compression:** Ratio and throughput per compressor, level, and thread
  count.
- **Geekbench:** Single-Core and Multi-Core scores.

## Purpose

[Spare Cores Navigator](https://docs.sparecores.com/overview) publishes
empirical performance measurements for cloud server types. This image
provides several of the Navigator's general-purpose measurements:
OpenSSL speed, memory bandwidth, compression algorithms, and Geekbench scores.

Each script is a separate production task that the Navigator's Inspector runs
on its own, so a result from one script does not depend on the others.

## Limitations

These results compare CPU and memory performance on fixed, synthetic workloads,
not disk, network, or application throughput. The main limitations are the
following:

- **Disk and Network:** The scripts measure CPU and memory, not disk or
  network performance. The compression benchmark reads its input into memory
  before it starts timing.
- **Application Performance:** Each script runs a fixed, synthetic workload:
  one hash or cipher at a time, one memory access pattern, one compressor on
  one file, or Geekbench's fixed suite. The results compare server types on
  these workloads; they do not predict the throughput of a specific
  application.
- **[Compression Input](./docs/compression.md#compression-input):** The
  compression benchmark uses one text file of the Silesia corpus, not the whole
  corpus, so its results describe text only.
- **[Parallelism](./docs/compression.md#cpu-count):** OpenSSL speed and
  `bw_mem` run one process per logical CPU, while the compression benchmark
  runs at most one process per physical core.
- **[Geekbench Server Range](./docs/geekbench.md#server-range):** Production
  runs Geekbench only on servers with up to 32 vCPUs and at least 2.1 GiB of
  memory. The image enforces neither.
- **[Tool Versions](./docs/compression.md#library-versions):** The image builds
  OpenSSL 3.4.0 with many algorithms disabled and installs the Python
  compression libraries unpinned, so library versions can change between
  builds. See also [OpenSSL Build](./docs/openssl.md#openssl-build).

## Usage

Run the image via Docker with one script as the command; the image has no
default command.

To run the OpenSSL speed benchmark:

```shell
docker run --rm --privileged ghcr.io/sparecores/benchmark:main openssl.sh
```

To run the memory bandwidth benchmark:

```shell
docker run --rm --privileged ghcr.io/sparecores/benchmark:main bw_mem.sh
```

To run the compression benchmark:

```shell
docker run --rm --privileged ghcr.io/sparecores/benchmark:main python /usr/local/bin/compress.py
```

To run Geekbench:

```shell
docker run --rm --privileged ghcr.io/sparecores/benchmark:main geekbench.sh
```

The `openssl.sh` and `bw_mem.sh` scripts run their tools at high priority with
`nice -n -20`, which requires `--privileged`. Production also runs
`compress.py` and `geekbench.sh` at high priority. See
[Docker Options](./docs/usage.md#docker-options) before comparing results with
those published by the Navigator.

The `geekbench.sh` script does not upload results to the Geekbench Browser: it
captures Geekbench's upload on a local HTTPS server inside the container. See
[Upload Capture](./docs/geekbench.md#upload-capture) for how the capture works.

### Settings

The scripts take no arguments; their benchmark settings are fixed in the
scripts. The only optional setting is `BENCHMARK_SECRETS_PASSPHRASE`. It
decrypts a Geekbench license shipped in the image. Geekbench runs without a
license if the variable is unset.

According to Geekbench, the license does not affect the scores. See the
[environment-variable reference](./docs/usage.md#environment-variables) for
all variables.

### Results

Each script prints its results to stdout in its own format:

- [`openssl.sh`](./docs/openssl.md#output) prints raw `openssl speed -mr`
  output for each algorithm, after a delimiter line `ALGO: <args> ---...`.
- [`bw_mem.sh`](./docs/bw-mem.md#output) prints one line per successful run,
  `<op> <size> <bandwidth>`, with the buffer size in MB and the bandwidth in
  MB/s summed over all processes.
- [`compress.py`](./docs/compression.md#output) prints one JSON object with
  `ratio`, `compress`, and `decompress` per compressor, level, thread count,
  and extra arguments.
- [`geekbench.sh`](./docs/geekbench.md#output) prints Geekbench's console
  report to stdout, and the full result document as JSON to stderr.

Each link leads to the fields and units of that format.

The container returns the script's exit code (`0` on success). An interrupted
run (`docker stop`, Ctrl+C) leaves partial or no output and returns code `0`.
The `geekbench.sh` exit code comes from a filter, not Geekbench; see
[Upload Capture](./docs/geekbench.md#upload-capture).

## Workloads

The image runs the following benchmarks, one per script, each with its own
page:

- **[OpenSSL Speed](./docs/openssl.md) (`openssl.sh`):** Measures the throughput
  of 11 hash and cipher algorithms with one process per logical CPU.
- **[Memory Bandwidth](./docs/bw-mem.md) (`bw_mem.sh`):** Measures read, write,
  and read-write bandwidth over 11 buffer sizes from `16k` to `512M`, with one
  process per logical CPU.
- **[Compression](./docs/compression.md) (`compress.py`):** Measures eight
  compressors at several levels on one thread and with at most one process per
  physical core.
- **[Geekbench](./docs/geekbench.md) (`geekbench.sh`):** Runs Geekbench 6.7.1's
  own Single-Core and Multi-Core suites.

## Design History

The way production collects Geekbench results changed several times, without
affecting the scores:

1. Production first used Geekbench Pro, which can save results locally in a
   machine-readable format, for easy data ingestion.
2. Geekbench Pro does not support the Arm preview build, so production
   uploaded the results to the Geekbench Browser and parsed them from the
   result page, first on Arm, then on all servers.
3. When the Geekbench Browser added Cloudflare bot detection, production
   switched to parsing the results Geekbench prints locally, as a backfill
   for results it could not parse.
4. The image now captures the upload on a local HTTPS server inside the
   container; see [Upload Capture](./docs/geekbench.md#upload-capture).

Production still runs the `x86_64` build with the Pro license, and the Arm
preview build without a license.

See this image's [changelog](./CHANGELOG.md) for its history.

## References

This image's [Glossary](./docs/references.md) defines its own terms.
