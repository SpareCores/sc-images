# Limitations

The pgbench benchmark's limitations, scope decisions, and design constraints show
what its results can and cannot represent. They cover its test data,
transaction design, engine settings, and single five-minute sample.

## Disclaimer: What This Benchmark Does *Not* Deliver

### A Production Workload

Transactions are synthetic proxies: deliberately balanced mixes of PostgreSQL
subsystems. See [Workloads](./workloads.md) for details.

This benchmark does *not* predict the specific performance of any given
application. It instead gives a general sense of the relative RDBMS (Relational
Database Management System) performance expected of a server type.

### Disk I/O Speed

The scores do *not* measure [storage I/O](../../benchmark-storage/README.md)
(Input/Output) performance. Database throughput usually hinges first on disk
IOPS (Input/Output Operations Per Second), then on bandwidth. In the cloud, that
disk is almost always network-attached block storage, provisioned independently
of the server type and entirely up to the user, so its speed says little about
the server type.

Deploying volumes with enough IOPS to never limit throughput on every server
type that [Spare Cores Navigator](https://docs.sparecores.com/overview) tracks
would also be prohibitively expensive. Because of this, we exclude disk speed
from the measurement and score the database engine's CPU and memory
performance.

### Network Performance

The scores say nothing about a server's network throughput or latency. With a
remote client, both bandwidth and especially RTT (Round-Trip Time) between
client and server can dominate workloads with many round trips. Placing the
client close to the server is not enough on its own: occasional latency
glitches still distort the results of lightweight workloads.

The workload keeps the remaining RTT negligible compared with server work; see
[CPU-Heavy Transactions](#cpu-heavy-transactions).

### Uniform Data

Data distribution is uniform rather than Zipfian. Order items reference only the
first 5,000 of the 20,000 products. Customer, order, and order-item values are
spread evenly with modular arithmetic, not with a power-law distribution in
which a few customers account for most activity.

## Scope Decisions

Most published database benchmarks focus on storage, network throughput, a
single database operation, or one production workload. Our approach focuses on
the CPU and memory speed of the server instead: we keep the workload and the
PostgreSQL major version constant and vary the hardware across thousands of
server types.

### Minor Engine Versions

Only the PostgreSQL major version is fixed. DBaaS (Database as a Service)
providers may apply minor PostgreSQL upgrades automatically. This benchmark does
not check or enforce the version of a remote target; version selection and
pinning are deployment responsibilities. Standalone runs use whichever
PostgreSQL 18 minor release the `postgres:18` base image had when the image was
built.

### Instance Size Range

The same workload must produce meaningful, comparable numbers on every server
size, from small instances (e.g. 1 vCPU and 2 GiB of RAM) to large nodes with
hundreds of vCPUs.

TPROC-C (HammerDB's transaction processing workload) and similar suites size
their datasets by warehouse count; `pgbench` uses scale factor. Neither
sizing scheme covers this range with one dataset.

Because of this, we chose a fixed-size workload that can run on every server
type in the [Navigator's Web UI](https://sparecores.com/servers) with at least
2 GiB of RAM. Larger servers get more concurrent clients, not a larger dataset.

### Engine Configuration

The vendor tunes the managed engine, and the harness cannot assume superuser
access or GUC (Grand Unified Configuration) control on DBaaS. For this
benchmark, we do not tune the DBaaS engine. Its tuning is part of what the
score measures, so the score reflects the vendor's configuration.

### JIT and Parallel Query

For `pgbench_ro`, the harness disables PostgreSQL's JIT (Just-in-Time
Compilation) and parallel query, and sets `work_mem` to `64MB`; see
[Workload Settings](./usage.md#workload-settings). These database settings are
not applied to `pgbench_tpcb`.

This benchmark measures raw engine and CPU behavior. It does not measure JIT
compilation variance or parallel-query scaling; we test those separately.

### A Single Monolithic Statement

The `pgbench_ro` transaction uses a single `SELECT` statement with eight query
blocks. The blocks are CTEs (Common Table Expressions) combined with
`UNION ALL`, so each transaction takes one network round trip. This makes the
workload resilient to RTT simulated with `netem` (Network Emulator); see
[Latency and Pipelining](../CHANGELOG.md#latency-and-pipelining) for the
experiments.

The tradeoff is that per-block planner GUCs (e.g. forcing Merge Join
specifically) are not possible without affecting every block.

### Pre-Calibrated Weights

The time shares of the eight query blocks in the `pgbench_ro` transaction were
manually calibrated and remain fixed for all runs. See the
[block timings](../CHANGELOG.md#current-pgbench_ro-workload-v2-subsystem-rebalance)
and the [recalibration procedure](../CHANGELOG.md#recalibration-procedure) for
details.

## Design Constraints

We identified the following core principles over many iterations with different
tools and configurations, aided by the [benchANT](https://benchant.com) team.

### Memory-Fit, Small Dataset

The benchmark uses a dataset of about 303 MiB. On servers with less than
2 GiB of RAM, `shared_buffers`, which is set to about a quarter of the RAM, is
smaller than the dataset, and disk reads can add overhead. Production therefore
runs this benchmark only on servers with at least 2 GiB of RAM, as reported by
the vendor. A server sold with 2 GiB reports a little less, so its
`shared_buffers` is still smaller than the dataset, which then relies on the OS
page cache as well.

There, the dataset is meant to stay in memory (`shared_buffers` plus the OS
page cache), so that the disk is not read again after warmup. Because the
dataset is small by design, large instances are exercised through concurrency
rather than data volume.

### Read-Only Workload

The measured `pgbench_ro` transaction writes no data, so in the steady state of
this benchmark, the transaction generates no WAL (Write-Ahead Logging) records.

### CPU-Heavy Transactions

In production runs at one client, a transaction takes roughly 200 to 600 ms on
most server types, with a median of about 400 ms, and over 1 second on small
shared-core types. With RTTs of 1 to 5 ms, network time is a small fraction of
each transaction and does not dominate. Experiments showed that
lightweight read-only transactions are sensitive to network delay, so the
default workload uses a heavier cached transaction; see
[Latency and Pipelining](../CHANGELOG.md#latency-and-pipelining) for the
results.

### A Single 5-Minute Sample

Each concurrency point is measured once, for 5 minutes by default
(`SC_RUN_SECONDS`). In tests, longer windows moved mean throughput by less than
2% and did not reduce run-to-run variation. That variation comes from load, the
OS, and noisy neighbors, not from the windows being too short.

Repeated runs on the same server type varied by a CV (Coefficient of Variation)
of about 0.5-4%, so treat smaller differences between server types as noise.
These figures come from BenchBase's Wikipedia workload and `pgbench -S`, not
from `pgbench_ro`; see
[Measurement Duration](../CHANGELOG.md#measurement-duration) for the results.
