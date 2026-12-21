# Web Server

This benchmark measures how fast one `binserve` process serves static files
over HTTP, with `wrk` as the load generator. Server and client run in the same
container and talk over loopback. It sweeps five file sizes, from 1 KiB to
512 KiB, and the number of `wrk` threads and connections, which scale with the
number of CPUs. Each of the 69 configurations runs once for 10 seconds.

It reports the requests per second and the average latency of each
configuration, together with the CPU time the server and the client used.

## Purpose

[Spare Cores Navigator](https://docs.sparecores.com/overview) publishes
requests per second, throughput in bytes per second, and latency for each file
size and number of connections per vCPU. It also publishes extrapolated
requests per second and throughput, which estimate how fast `binserve` would
serve if `wrk` did not share the CPUs with it; see [Results](#results). The
[Static Web Server Workloads](https://sparecores.com/article/benchmark-static-webserver)
article presents the first results.

This benchmark shows how fast static files can be served over HTTP on a server
type, and how throughput and latency change with the file size and the number
of concurrent connections.

We serve the files with `binserve` because it is a single binary that needs no
tuning. Web servers such as nginx have many settings, and tuning them for each
server type would make like-for-like comparisons difficult.

The web server and the load generator run side by side in the same
container: `wrk` sends its requests to `binserve` at `localhost:8080`, over
the loopback interface, so the requests never reach a network card or leave
the server.

This setup needs only the server under test, not a separate client machine,
which reduces provisioning and benchmark costs. It also keeps network latency
out of the results. However, `wrk` uses CPU time that `binserve` could
otherwise use. This benchmark records both processes' CPU time so the
Navigator can estimate `binserve` performance without the client's CPU cost;
see [Results](#results).

## Limitations

These results compare static file serving by one `binserve` process on one
host, not the capacity of a tuned production web server. The main limitations
are the following:

- **[Shared CPUs](#results):** `binserve` and `wrk` share the same CPUs, and
  `wrk` runs up to four threads per CPU, so `rps` is not the maximum a
  dedicated server would reach. The Navigator also publishes extrapolated
  scores, which correct for the client's CPU time.
- **Large Servers:** This benchmark does not scale well on servers with 100 or
  more vCPUs because of a listener bottleneck in the single `binserve`
  process.
- **[Static Files Over HTTP](#workload):** This benchmark serves five static
  files, filled with zero bytes, from `binserve`'s in-memory file cache over
  plain HTTP. It does not measure dynamic content or HTTPS.
- **[Loopback Only](#purpose):** `wrk` and `binserve` exchange requests over
  the loopback interface of the same machine, so no traffic crosses a network
  card or a real network. Results do not include network throughput or
  latency, and a server type's network performance does not affect them.
- **Untuned Server:** `binserve` runs with the settings in
  [`binserve.json`](./binserve/binserve.json) and its defaults otherwise.
  Results do not show how a tuned web server, such as nginx, would perform on
  the same server type.
- **Single, Short Runs:** Each configuration runs once for 10 seconds, with no
  warmup and no repetitions.
- **CPU Count:** The thread and connection counts follow the CPUs the
  container may run on. Docker's `--cpuset-cpus` changes them, but `--cpus`
  does not: with `--cpus`, this benchmark still uses the host's CPU count.
- **Error Checks:** `failed` counts only responses with a status other than
  2xx or 3xx, and `wrk`'s connect, read, write, and timeout errors are not
  recorded. If `wrk`'s output cannot be parsed, this benchmark prints the error
  to stderr, writes the row with an `rps` of 0, and still exits with code 0, as
  if the run had succeeded. The Navigator publishes such a row only if every
  row in its [group](#results) (same file size and connections per vCPU) has
  an `rps` of 0.

## Usage

The image is built for AMD64 and Arm64 hosts. To run it via Docker:

```bash
docker run --rm --privileged --ulimit nofile=1048576 ghcr.io/sparecores/benchmark-web:main
```

The container entrypoint runs this benchmark under `resource-tracker`, which
samples resource usage during the run. The data that `resource-tracker`
collects is not published.

Measurement takes about 12 minutes: 69 configurations of 10 seconds each, plus
server startup.

The image builds `binserve` from commit
[`1e32f94`](https://github.com/mufeedvh/binserve/commit/1e32f94) and `wrk`
from version [4.2.0](https://github.com/wg/wrk/releases/tag/4.2.0).

### Docker Options

The image needs or recommends the following `docker run` options:

- `--privileged` (or `--cap-add=SYS_NICE`): The default command in the
  [`Dockerfile`](./Dockerfile) runs the harness, and with it `binserve` and
  `wrk`, at the highest scheduling priority (`nice -n -20`), which needs the
  `CAP_SYS_NICE` capability. Without it, `nice` prints
  `nice: cannot set niceness: Permission denied` to stderr and this benchmark
  runs at normal priority.
- `--ulimit nofile=1048576`: The harness raises its open-file limit to
  1,048,576 at startup and does not catch a failure. Without this option, the
  run can stop with `ValueError: not allowed to raise maximum limit` before it
  prints any output, and the container exits with code 1.

With the command above, the traffic stays on loopback inside the container.
With host networking (`--network host`), `binserve` listens on port 8080 of
the host's loopback interface, so that port must be free. The readiness check
in [Workload](#workload) tests only that `HEAD /1k` gets a `200 OK` answer,
not which program sends it. If another program holds the port and answers
that request, this benchmark measures that program instead of `binserve`.
If that program refuses the connection or answers with an error, this
benchmark stops with `Couldn't start server` and exit code 1. If it accepts
the connection but never answers, the run stalls: the request has no timeout.

Keep Docker's default network mode, as in the command above: with
`--network host`, every loopback packet passes the host's netfilter rules
(kube-proxy, VPN, and similar). Those rules can lower the request rate by 20 to
30% at low connection counts.

See [Under the hood](https://docs.sparecores.com/under-the-hood/) for how the
Navigator runs the images.

### Settings

This benchmark reads no environment variables or command-line options. The
file sizes, thread and connection counts, and run time are fixed in
[`benchmark.py`](./benchmark.py); see [Workload](#workload). To change the
thread and connection counts, limit the container's CPUs with
`--cpuset-cpus`. To run the sweep on four CPUs of the host, numbered 0 to 3:

```bash
docker run --rm --privileged --ulimit nofile=1048576 --cpuset-cpus 0-3 ghcr.io/sparecores/benchmark-web:main
```

### Results

This benchmark prints a comma-separated table to stdout: a header row with
quoted column names, then one row per configuration.

```text
"size","threads","connections","rps","latency","failed","server_usr","server_sys","client_usr","client_sys"
"1k",2,2,43808,0.000047020,0,4.44,6.45,2.38,6.71
```

The columns mean the following:

- `size` is the label of the served file, which gives its size in KiB, such as
  `"1k"`.
- `threads` and `connections` are the `wrk` thread count and the number of
  open connections.
- `rps` is the requests per second that `wrk` reports, as an integer.
- `latency` is the average latency in seconds, from `wrk`'s thread statistics.
- `failed` is the number of responses with a status other than 2xx or 3xx.
- `server_usr` and `server_sys` are the user and system CPU seconds that
  `binserve` used during the configuration.
- `client_usr` and `client_sys` are the user and system CPU seconds that
  `wrk` used during the configuration.

The container exits with this benchmark's exit code: `0` after the sweep, even
when `wrk`'s output fails to parse (see [Error Checks](#limitations)), and
`1` if this benchmark stops at startup (`Couldn't start server`, or the
open-file limit cannot be raised; see [Docker Options](#docker-options)). An
interrupted run (`docker stop`, Ctrl+C) exits `0` with partial or no output.

For example, on an
[`aws/m5.large`](https://sparecores.com/server/aws/m5.large) (2 vCPUs),
serving the `1k` file with two threads, `rps` increases from 43,808 with two
connections to 64,606 with 32 connections. Average `latency` also increases
from 0.05 ms to 0.55 ms
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/main/data/aws/m5.large/0/static_web/stdout)).

<!-- embed -->
[Static Web Server Performance of m5.large](https://sparecores.com/embed/server/aws/m5.large/static_web)

The Navigator groups the rows by file size and by connections per vCPU
(`connections` divided by the server's vCPU count), so that servers with
different vCPU counts can be compared. In each group, it keeps the row with the
highest `rps`, whatever its thread count, and publishes the following five
scores from it:

- **`static_web:rps`:** `rps` in requests per second.
- **`static_web:rps-extrapolated`:** `rps` × (`server_usr` + `server_sys` +
  `client_usr` + `client_sys`) / (`server_usr` + `server_sys`), in requests
  per second.
- **`static_web:throughput` and `static_web:throughput-extrapolated`:** the
  two scores above multiplied by the file size, in bytes per second.
- **`static_web:latency`:** `latency` of the same row in seconds; lower is
  better.

In the `aws/m5.large` example, for the `1k` file at 16 connections per vCPU,
the row with two threads (64,606 requests/s) is kept over those with
four and eight threads. The published latency is that of the
highest-`rps` row, not the lowest latency in the group. The Navigator's Web UI
shows these scores with charts on the page of each server type that ran this
benchmark, for example
[`aws/g5g.xlarge`](https://sparecores.com/server/aws/g5g.xlarge).

## Workload

This benchmark runs one workload: a sweep of file sizes, `wrk` threads, and
connections against one `binserve` process. [`benchmark.py`](./benchmark.py)
first runs the following steps:

1. Create five files in `/usr/local/binserve/data/`, with sizes of 1, 16, 64,
   256, and 512 KiB, filled with zero bytes.
2. Start one `binserve` process with
   [`binserve.json`](./binserve/binserve.json), which listens on
   `127.0.0.1:8080`, maps the paths `/1k` through `/512k` to the files, turns on
   the in-memory file cache, and turns off logging. This process serves every
   configuration.
3. Wait for `binserve` to be ready: send a `HEAD /1k` request up to 10 times,
   1 second apart, until it answers `200 OK`. If it never does, print
   `Couldn't start server` and exit with code 1. The request has no timeout,
   so a server that accepts the connection but never answers stalls the run.

Then, for each file size from the smallest to the largest, the harness runs
`wrk` once for each combination of the following counts:

- **Threads:** 1, 2, or 4 per CPU.
- **Connections:** 1, 2, 4, 8, 16, or 32 per CPU, but at most 16 per CPU for
  the 256 KiB and 512 KiB files. A comment in `benchmark.py` says smaller files
  likely need more connections to saturate the machine.

The CPU count in these items is the number of CPUs that the container may run
on ([CPU Count](#limitations)). The Navigator divides `connections` by the
server's vCPU count instead ([Results](#results)).

Combinations with fewer connections than threads are skipped. This leaves 15
configurations for each of the three smaller files and 12 for each of the two
larger ones, 69 in all, regardless of the CPU count. The configurations run
one after another, with no warmup, each with the following command:

```bash
wrk -d 10 -t <threads> -c <connections> http://localhost:8080/<size>
```

Before and after each run, the harness records the CPU times of `binserve` and
of `wrk`, which give the CPU columns of the row.

## References

Common terms, such as `binserve`, `wrk`, and HTTP, are defined in the
[Spare Cores Glossary](https://docs.sparecores.com/glossary).

See this image's [changelog](./CHANGELOG.md) for its history.
