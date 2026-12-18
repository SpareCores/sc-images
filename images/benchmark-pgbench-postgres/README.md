# PostgreSQL (pgbench)

This benchmark uses `pgbench` to measure database performance, focusing on
CPU and memory rather than disk. It supports two modes:

- In standalone mode, the image starts a local PostgreSQL 18 server.
- In remote mode, it connects to a configured host without checking or
  enforcing the server version.

The image can run on the same node as the database or on a separate machine.

This benchmark reports throughput in TPM (Transactions Per Minute) and latency
at several client counts. Together, they show peak performance and how it
scales with load. Runs against self-managed and managed PostgreSQL on the same
hardware compare the two deployment models; see the
[early results on AWS Graviton](https://sparecores.com/article/pgbench-early-results-graviton#benchmark-results).

## Purpose

[Spare Cores Navigator](https://docs.sparecores.com/overview) publishes
empirical performance measurements for cloud server types. We needed an RDBMS
(Relational Database Management System) benchmark that measures database
throughput and latency directly rather than relying on proxies. The
[Measuring PostgreSQL Performance at Scale](https://sparecores.com/article/benchmark-pgbench-postgres)
article introduces this benchmark.

The Navigator previously used proxies:
[PassMark database operations](../benchmark-passmark/README.md), which do not
scale to 32 or more vCPUs; [Redis](../benchmark-redis/README.md), which is not
relational; and raw CPU speed and
[memory bandwidth](../benchmark/docs/bw-mem.md), which are useful stand-ins but
not database workloads.

The main design goal is one methodology that scales across server sizes, from
small instances (for example, 1 vCPU and 2 GiB of RAM) to large nodes with
hundreds of vCPUs.

This benchmark measures two deployment models:

- **IaaS (Infrastructure as a Service):** Self-hosted PostgreSQL, with the
  client and database on the same node.
- **DBaaS (Database as a Service):** Provider-managed PostgreSQL, with a
  separate client VM; the provider provisions, manages, and tunes the database
  engine.

## Limitations

These results compare PostgreSQL server CPU and memory performance, not
application throughput. The main limitations are:

- **[Workload](./docs/limitations.md#disclaimer-what-this-benchmark-does-not-deliver):**
  `pgbench_ro` uses synthetic transactions and uniform data, so the results
  compare server types rather than predict any given application's throughput.
- **[Disk and Network](./docs/limitations.md#disk-io-speed):** The score
  excludes [disk I/O](../benchmark-storage/README.md) (Input/Output)
  performance and does not measure network throughput or latency. See also
  [Network Performance](./docs/limitations.md#network-performance).
- **[Memory](./docs/limitations.md#memory-fit-small-dataset):** The dataset
  takes about 303 MiB, and production runs this benchmark only on servers with
  at least 2 GiB of RAM. The image enforces no minimum, so on smaller hosts disk
  reads can influence the score.
- **[Single Sample](./docs/limitations.md#a-single-5-minute-sample):** Each
  concurrency point is measured once, for 5 minutes. In earlier tests with
  BenchBase's Wikipedia workload and `pgbench -S`, repeated runs on the same
  server type varied by about 0.5-4%. No such figures exist for `pgbench_ro`.
- **[Engine Tuning](./docs/usage.md#standalone-mode):** When `SC_DB_HOST` is
  unset, the image starts PostgreSQL locally and tunes it with `pgtune`'s rules
  (ported in [`pgtune_leopard.py`](./pgtune_leopard.py)). A remote `SC_DB_HOST`
  target is not tuned, apart from the `pgbench_ro` workload settings on the
  benchmark database. See also
  [Engine Configuration](./docs/limitations.md#engine-configuration) for why
  managed engines are left untuned.

**Note:** Only the PostgreSQL major version is fixed; minor versions may vary
between builds of the image and on DBaaS providers that do not support
pinning. See
[Minor Engine Versions](./docs/limitations.md#minor-engine-versions) for
details.

## Usage

Run the image via Docker. Without `SC_DB_HOST`, it starts a local PostgreSQL 18
server in the container (standalone mode). The server needs the `seccomp` and
`nofile` options for `io_uring`, and it fails to start otherwise:

```bash
docker run --rm \
  --security-opt seccomp=unconfined \
  --ulimit nofile=1048576 \
  --ulimit memlock=-1 \
  ghcr.io/sparecores/benchmark-pgbench-postgres:main
```

Do not limit memory with `--memory`: the local server is tuned for the host's
full memory. See [Standalone Mode](./docs/usage.md#standalone-mode).

Use `--privileged` to let the harness start `postgres` at a higher priority
(`nice -n -20`); without it, `postgres` runs at normal priority. See
[Docker Options](./docs/usage.md#docker-options) before comparing scores with
the Navigator's production results.

Set `SC_DB_HOST` to benchmark a remote PostgreSQL server instead, such as a
managed instance or the
[`benchmark-postgres-server`](../benchmark-postgres-server/README.md) image. A
remote run needs more setup: database privileges, a disposable benchmark
database, and the server's vCPU count. Follow
[Remote Mode](./docs/usage.md#remote-mode) for more details and settings.

Both modes need outbound HTTPS access to the Spare Cores CDN (Content Delivery
Network) to download the dataset; the run fails if the CDN is unreachable.

A default run takes about 25 minutes on servers with 4 or more vCPUs: a 2-minute
warmup, three 1-minute settle periods, and 5 minutes of measurement at each of
four client counts. The [settings](#settings) below change these durations.

### Settings

Common settings for `pgbench_ro` are listed here; see the
[full environment-variable reference](./docs/usage.md#environment-variables)
for all options and defaults:

- `SC_DB_HOST`, `SC_DB_PORT`, `SC_DB_USER`, and `SC_DB_PASSWORD` configure a
  remote connection; leave `SC_DB_PORT` and `SC_DB_USER` unset in standalone
  mode, where `SC_DB_PASSWORD` becomes the local server's `POSTGRES_PASSWORD`,
  so any non-empty value works.
- `SC_DB_SSLMODE` sets the SSL (Secure Sockets Layer) mode for the dataset
  restore and dump connections and for the connection that drops and recreates
  the benchmark database. The `pgbench` tool, the `psql` setup, and the `SHOW`
  queries use the PostgreSQL client default (`prefer`) instead. To require SSL
  for them, pass `-e PGSSLMODE=require`. With `disable`, the connection that
  recreates the database can still use SSL; pass `-e PGSSLMODE=disable` as
  well to turn SSL off everywhere.
- `SC_DB_VCPUS` sets the database vCPU count used to derive the concurrency
  points and, in standalone mode, the local server settings. For remote
  targets, set it to the database server's vCPU count. The default is the
  client host's logical CPU count.
- `SC_CPU_SCALE` multiplies the work in each `pgbench_ro` transaction. It must
  be a whole number; the harness passes it to `pgbench` as the `N` in
  `-D scale=N`.
- `SC_RUN_SECONDS`, `SC_WARMUP_SECONDS`, and `SC_SETTLE_SECONDS` set the
  measurement, warmup, and settle durations.

### Results

The process prints nothing until the run ends, then prints one JSON object to
stdout; a default run can stay silent for about 25 minutes. Errors go to
stderr. The container returns this benchmark's exit code (`0` on success). An
interrupted run (`docker stop`, Ctrl+C) also returns `0` with no JSON output.
In standalone mode, the PostgreSQL server log is written to
`/tmp/pg-server.log` inside the container. To keep it after the run, drop
`--rm`, then copy it out with `docker cp <container>:/tmp/pg-server.log .`. The
JSON object's main fields are the following:

- `score` is the highest TPM result; `score_unit` is `tpm`, and
  `peak_concurrency` is the client count for that result.
- Each `sizes[]` entry represents a workload size and has its own score and
  `profile`. In `pgbench_ro` output, each entry records its `cpu_scale`; in
  `pgbench_tpcb` output, its `scalefactor`. A `pgbench_ro` run has exactly
  one entry.
- Each `profile[]` entry is one concurrency measurement. The `concurrency` field
  is the client count, and `jobs` is the number of `pgbench` worker threads
  (`-j`). For `pgbench_ro`, [`benchmark.py`](./benchmark.py) derives the points
  `1`, `V/2` (rounded down), `V`, and `2·V` from the database vCPU count (`V`).
  If `V` is below 4, some of these points coincide and are measured once.
  `pgbench_ro` caps worker jobs at 32; `pgbench_tpcb` runs one job per client.
  For how `pgbench_tpcb` picks its client counts, see
  [`pgbench_tpcb`](./docs/workloads.md#pgbench_tpcb).
- `latency_ms` contains the keys `p50`, `p95`, `p99` (50th, 95th, and 99th
  percentile latency), `avg` (the average), and `samples` (the sample count).
  Latencies are in milliseconds. The harness samples the latency of 1% of
  transactions. Without samples, a `profile[]` entry has no `latency_ms`. If
  that entry is the best point, the `sizes[]` entry and the top level show
  `latency_ms` as `null`.
- `schema_gib` (`0.17`) in `pgbench_ro` output is a legacy constant, not the
  dataset size; the restored database is about 303 MiB.

## Workloads

The image supports the following workloads with different transaction patterns:

- **[`pgbench_ro`](./docs/workloads.md#pgbench_ro) (default):** Runs a custom,
  read-only transaction over a fixed schema, spreading work across eight
  PostgreSQL subsystems. The `SC_CPU_SCALE` variable changes transaction work
  without resizing the schema.
- **[`pgbench_tpcb`](./docs/workloads.md#pgbench_tpcb):** Runs
  `pgbench`'s built-in `tpcb-like` transaction mix against a schema initialized
  at one or more scale factors. This workload is disk-limited and not used in
  production.

For more information on available workloads, see
[Workloads](./docs/workloads.md).

## Design History

We first compared `sysbench`, TPROC-C (HammerDB's transaction processing
workload), BenchBase, and `pgbench`. The experiments showed that storage and
WAL (Write-Ahead Logging) limited the write-heavy workloads.

On `tmpfs`, write-heavy OLTP (Online Transaction Processing) results improved
by about 10-25% or more. This showed how much disk behavior could influence a
score. But `tmpfs` was unavailable for DBaaS, and sizing by warehouse count
(TPROC-C's dataset-size unit) or scale factor could not cover the range from 1
vCPU to hundreds. We chose `pgbench` as a simpler, more scalable basis for a
cross-provider benchmark.

Early `pgbench -S` runs were dominated by network latency, and profiling found
that the first custom transaction over-weighted regex work. A set of 21
PostgreSQL configuration experiments on a host with 32 vCPUs showed that tuning
could improve throughput by about 20%.

The `pgbench_ro` redesign uses a fixed, cache-resident schema and spreads CPU
work across PostgreSQL subsystems. The `pgbench_tpcb` workload is kept as a
conventional reference workload, but it is disk-limited and unused in
production.

See the [changelog](./CHANGELOG.md) for experiment results, validation, and
calibration details.

## References

This image's [Glossary](./docs/references.md) defines its own terms.
