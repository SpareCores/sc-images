# Usage

This page explains how to run the benchmark in standalone and remote mode and
describes its workload settings, Docker options, and environment variables.

## Standalone Mode

Leave `SC_DB_HOST` empty to automatically start a local PostgreSQL server inside
the Docker container, with the [Docker options](#docker-options) it needs:

```bash
docker run --rm \
  --security-opt seccomp=unconfined \
  --ulimit nofile=1048576 \
  --ulimit memlock=-1 \
  ghcr.io/sparecores/benchmark-pgbench-postgres:main
```

**Note:** Docker `--memory`, `--cpus`, and `--cpuset-cpus` limits do not change
the tuning. With `--memory`, PostgreSQL is still sized for the host's memory and
can be killed for running out of memory; with `--cpus` or `--cpuset-cpus`, set
`SC_DB_VCPUS` to match.

At startup, the harness tunes the local server based on its vCPU count and
memory size, using the algorithm from
[`pgtune_leopard.py`](../pgtune_leopard.py):

- Take the host memory, `M`, from `MemTotal` in `/proc/meminfo`, rounded down to
  whole GiB (at least `1`); Docker `--memory` limits are ignored.
- Take the vCPU count, `C`, from the optional `SC_DB_VCPUS` environment
  variable, which defaults to the host's logical CPU count, even when Docker
  limits the container's CPUs.
- Generate PostgreSQL settings with the same form defaults as `pgtune`:
  PostgreSQL 18, Linux, web application, SSD storage, database size mid-RAM, and
  an automatic connection count.
- Set `shared_buffers` to `M/4` and `effective_cache_size` to `3M/4`.
- Set `huge_pages` to `try` when `shared_buffers` is at least 2 GiB, otherwise
  `off`.
- Set `maintenance_work_mem` to `M/16`, capped at 8 GiB. Set
  `autovacuum_work_mem` to 2 GiB when `maintenance_work_mem` reaches 2 GiB.
- Set `work_mem` to `(M - shared_buffers) / (3 × (200 + W))`, with a 4 MiB
  minimum, where `W` is `C` when `C` ≥ 4 and 1 otherwise.
- Set `wal_buffers` to 3% of `shared_buffers`, with a 32 KiB minimum and a
  16 MiB cap; values between 14 and 16 MiB are rounded up to 16 MiB.
- Use fixed values for the following settings:

    - `min_wal_size`: `1 GB`
    - `max_wal_size`: `4 GB`
    - `checkpoint_completion_target`: `0.9`
    - `default_statistics_target`: `100`
    - `random_page_cost`: `1.1`
    - `effective_io_concurrency`: `200`
    - `jit`: `off`
    - `wal_compression`: `lz4`
    - `io_method`: `io_uring`

- When `C` ≥ 4, set `max_worker_processes` and `max_parallel_workers` to `C`,
  and `max_parallel_workers_per_gather` and `max_parallel_maintenance_workers`
  to `C`/2 rounded up, capped at 4.
- Set `autovacuum_max_workers` to 4 when `C` ≥ 16 and to 5 when `C` ≥ 32;
  otherwise, keep the PostgreSQL default.
- Override `pgtune`'s `max_connections` of 200 with 3,122 (3,072, the top of the
  client-count ladder, plus 50 reserved connections). The `work_mem` setting is
  still sized for 200 connections.
- Set `synchronous_commit` to `off` when `SC_DURABILITY=async`, and `on`
  otherwise.

The output records the generated settings in `postgres.requested_gucs` and a
`pgtune` form link in `pgtune_share_url`. The link shows `pgtune`'s default of
200 connections, not the 3,122 override. The `pgbench_ro` workload applies
further [workload settings](#workload-settings) on top of these.

## Remote Mode

Set `SC_DB_HOST` to benchmark an existing PostgreSQL 18 server, such as a DBaaS
(Database as a Service) instance or the
[`benchmark-postgres-server`](../../benchmark-postgres-server/README.md) image,
from the same or a separate machine. Before running, check the following
prerequisites:

- The `SC_DB_USER` role can create databases (`CREATEDB`) and terminate other
  sessions on the benchmark database: it must be a superuser, a member of
  `pg_signal_backend`, or the role those sessions run as.
- The benchmark database, `SC_PGBENCH_DB` (default: `pgbench`), is disposable.
- The `SC_DB_USER` role owns the benchmark database or is a superuser, so it can
  set the `pgbench_ro` [workload settings](#workload-settings).
- The client can reach `SC_CDN_BASE_URL` over HTTPS. The image restores a cached
  dataset dump from there and builds the dataset itself only when no dump exists
  for it; the run fails if the CDN (Content Delivery Network) is unreachable.
- `SC_DB_VCPUS` is set to the database server's vCPU count. Without it, the
  image uses the logical CPU count of the machine it runs on, so on a separate
  client machine it picks concurrency points for the wrong server size.

> [!CAUTION]
> A remote run deletes the data in the benchmark database, `SC_PGBENCH_DB`.
> Restoring a cached dump drops and recreates the whole database; building the
> dataset instead drops and recreates its benchmark tables.
>
> To keep existing data, set `SC_PGBENCH_DB` to the name of a new or disposable
> database.

To benchmark a remote server and record its vCPU and memory sizes:

```bash
docker run --rm \
  -e SC_DB_HOST=<postgres-host> \
  -e SC_DB_USER=<username> \
  -e SC_DB_PASSWORD=<password> \
  -e SC_DB_VCPUS=<database-vcpus> \
  -e SC_DB_MEM_GIB=<database-memory-gib> \
  -e SC_WORKLOAD=pgbench_ro \
  ghcr.io/sparecores/benchmark-pgbench-postgres:main
```

The image uses `SC_DB_MEM_GIB` only to record its value in the output. For a
remote server, the field is `null` unless the variable is set.

The image does not tune a remote server's configuration; the only settings it
changes are the [workload settings](#workload-settings) on the benchmark
database.

## Workload Settings

In both modes, [`benchmark.py`](../benchmark.py) sets the following for
`pgbench_ro` on its benchmark database with `ALTER DATABASE ... SET`, after
building or restoring the dataset:

- `jit`: `off`
- `work_mem`: `64MB`
- `max_parallel_workers_per_gather`: `0`

They apply to every `pgbench` session and override the server-level values,
including the standalone `pgtune` settings. The `pgbench_tpcb` workload changes
no settings.

## Docker Options

Standalone mode starts the local server and needs or recommends these
`docker run` options. Remote mode needs none of them:

- `--security-opt seccomp=unconfined`: required. The local server uses
  `io_uring` (`io_method`), which Docker's default seccomp profile blocks.
- `--ulimit nofile=1048576`: required, also for `io_uring`. Without it, the
  server fails to start with too many open files.
- `--ulimit memlock=-1`: recommended. It lifts the locked-memory limit
  (`memlock`) for huge pages and `io_uring`. The server also started without
  it in a local test.
- `--privileged` (or `--cap-add=SYS_NICE`): recommended. It lets the harness
  start `postgres` at a higher priority (`nice -n -20`); without it, the server
  runs at normal priority.

When the required options are missing, the server does not start. After 120
seconds, the run fails with
`TimeoutError: local postgres did not become ready`, followed by the last
connection error. The server's own error is only in
`/tmp/pg-server.log` inside the container, which `--rm` deletes with the
container. To read it, drop `--rm` and copy it out with
`docker cp <container>:/tmp/pg-server.log .`.

In the Navigator, IaaS (Infrastructure as a Service) runs place the client and
database on the same server. DBaaS runs use a separate client VM that reaches
the database over private VPC (Virtual Private Cloud) addresses. On AWS, both
are in the same availability zone. For other vendors, the client and database
may be in different zones of the same region.

See [Under the hood](https://docs.sparecores.com/under-the-hood/) for how the
Spare Cores Navigator runs the images.

## Environment Variables

| Variable | Meaning | Default |
| --- | --- | --- |
| `SC_WORKLOAD` | Workload: `pgbench_ro` or `pgbench_tpcb`. | `pgbench_ro` |
| `SC_DB_HOST` | Remote database host; empty starts local PostgreSQL. | Empty |
| `SC_DB_PORT` | Database port. Remote mode only: leave it unset in standalone mode, which always uses `5432`. | `5432` |
| `SC_DB_USER` | Database role. Remote mode only: leave it unset in standalone mode, which always uses `postgres`. | `postgres` |
| `SC_DB_PASSWORD` | Database password. | `postgres` |
| `SC_DB_NAME` | Admin database used for setup and settings queries. | `postgres` |
| `SC_PGBENCH_DB` | Database used by this benchmark; its contents are dropped and recreated. | `pgbench` |
| `SC_DB_SSLMODE` | SSL (Secure Sockets Layer) mode for the dataset restore, `pg_dump`, and the connection that drops and recreates the benchmark database.<br>The `pgbench` tool, the `psql` setup, and the `SHOW` queries use the PostgreSQL client default (`prefer`) instead; pass `-e PGSSLMODE=require` to require SSL for them.<br>With `disable`, the connection that recreates the database omits the setting and can still use SSL; pass `-e PGSSLMODE=disable` as well to turn SSL off everywhere. | `prefer` |
| `SC_CPU_SCALE` | `pgbench_ro` transaction work multiplier, passed to `pgbench` as `N` in `-D scale=N`; a whole number up to 166.<br>Above 166, a `random()` range in [`ro_cpu_txn.sql`](../ro_cpu_txn.sql) is empty and `pgbench` fails. | `1` |
| `SC_SCALEFACTORS` | Comma-separated `pgbench_tpcb` scale factors. | Unset |
| `SC_SCALEFACTOR` | `pgbench_tpcb` scale factor when `SC_SCALEFACTORS` is unset or empty. | `65` |
| `SC_PROFILE_VUS` | Comma-separated `pgbench_ro` concurrency points. For `pgbench_tpcb`, it only sets the default `SC_PROFILE_MAX_CLIENTS`. | Derived from database vCPUs |
| `SC_PROFILE_SEARCH` | Allow the [adaptive search](./workloads.md#pgbench_tpcb) of `pgbench_tpcb`; forced off for `pgbench_ro`. | True for `pgbench_tpcb`; false for `pgbench_ro` |
| `SC_PROFILE_IMPROVE_PCT` | Throughput improvement threshold, in percent, for the `pgbench_tpcb` [search](./workloads.md#pgbench_tpcb). | `5.0` |
| `SC_PROFILE_MAX_CLIENTS` | Client-count limit for the planned points. The `pgbench_tpcb` [search](./workloads.md#pgbench_tpcb) can extend past it. | Highest concurrency point for `pgbench_ro`; highest anchor for `pgbench_tpcb` |
| `SC_PROFILE_HARD_MAX_CLIENTS` | `pgbench_tpcb` only: the highest client count the [search](./workloads.md#pgbench_tpcb) can reach. Has no effect on `pgbench_ro`. | Highest concurrency point for `pgbench_ro`; `3072` for `pgbench_tpcb` |
| `SC_RUN_SECONDS` | Measurement duration per concurrency point. | `300` |
| `SC_WARMUP_SECONDS` | Initial warmup duration. | `120` |
| `SC_SETTLE_SECONDS` | Settle duration between concurrency points. | `60` |
| `SC_WARMUP_ONCE` | Use one full warmup, then settle between concurrency points. | `true` |
| `SC_DB_VCPUS` | Database vCPU count used for concurrency points and local tuning. Set it for remote databases: the default is the client host's logical CPU count. | `os.cpu_count()` or `2` |
| `SC_CLIENT_VCPUS` | Client vCPU count recorded in output. | `os.cpu_count()` or `2` |
| `SC_DB_MEM_GIB` | Database memory in GiB recorded in output. Set it for remote databases. | Detected locally; unset for remote databases |
| `SC_DURABILITY` | Local server durability; `async` disables `synchronous_commit`. | `durable` |
| `SC_TOPOLOGY` | Topology recorded in output. | `single_vm` locally; otherwise `multi_vm` |
| `SC_CDN_BASE_URL` | CDN base URL for cached dataset dumps. | `https://cdn.sparecores.net/sc-inspector` |
| `SC_CDN_DATASET_POST_B64` | Upload configuration for dataset dumps: a presigned POST, base64-encoded. When it is unset, the run uploads nothing. | Unset |
| `SC_CDN_UPLOAD` | Permit dataset upload when a valid upload configuration is supplied. | `1` |

See [Results](../README.md#results) for the output fields.
