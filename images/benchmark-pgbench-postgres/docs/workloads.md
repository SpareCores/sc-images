# Workloads

The `pgbench_ro` and `pgbench_tpcb` workloads define the benchmark's test data
and transactions. Their descriptions show what data each workload uses and
how its transactions run.

## `pgbench_ro`

The `pgbench_ro` workload is a custom read-only workload with one transaction
composed of eight query blocks. They exercise joins, aggregation, indexes,
full-text search, arrays, and other PostgreSQL subsystems to emphasize CPU work
rather than disk I/O (Input/Output). The setup script,
[`ro_cpu_setup.sql`](../ro_cpu_setup.sql), creates the following test data,
which takes about 303 MiB including indexes on PostgreSQL 18:

- 20,000 products
- 50,000 customers
- 250,000 orders
- 750,000 order items

<p align="center">
  <img
    width="600"
    title="pgbench_ro schema"
    alt="Entity-relationship diagram of the four pgbench_ro tables:
    ro_cpu_customer, ro_cpu_order, ro_cpu_order_item, and ro_cpu_product, with
    their columns, types, and foreign keys"
    src="pgbench-workload-schema-output.webp"/>
</p>

The harness invokes `pgbench` with `-f` [`ro_cpu_txn.sql`](../ro_cpu_txn.sql)
and `-D scale=N`, where `N` is `SC_CPU_SCALE` (a whole number, default: `1`).
The `-D scale=N` option multiplies most block widths inside the transaction
(wider slices, larger joins) without changing the underlying dataset, so a
single fixed schema can represent a range of CPU intensities. Total work grows
sub-linearly, because some blocks have fixed costs.

The workload uses fixed concurrency points `{1, V/2, V, 2·V}`, where `V` is the
database vCPU count, instead of a geometric search. This choice followed the
[latency and pipelining experiments](../CHANGELOG.md#latency-and-pipelining).
Throughput tends to peak near `V/2` on servers with SMT (Simultaneous
Multithreading) and near `V` on servers without it; see the
[SMT comparison](https://sparecores.com/article/pgbench-early-results-graviton#coming-soon).
The code that sets the points is [`benchmark.py`](../benchmark.py).

`SC_PROFILE_VUS` replaces these points. The benchmark drops points above
`max_connections` minus 50; this can matter for remote targets with a low
connection limit. The `max_connections_client_cap` output field shows this cap,
and the summary `profile_vus` lists the points that remain.

The transaction is intentionally a single SQL (Structured Query Language)
statement whose eight blocks each touch a different PostgreSQL subsystem:

- `q_idx`: B-tree index scan, nested loop, and window aggregate
- `q_hashjoin`: hash join and hash aggregate over a time slice
- `q_regex`: regular expressions and `md5()`
- `q_fts`: full-text search using `tsvector` and GIN (Generalized Inverted
  Index)
- `q_array`: array containment using GIN
- `q_stats`: ordered-set and statistical aggregates
- `q_toast`: fetch and decompression of TOAST (The Oversized-Attribute Storage
  Technique) values
- `q_seqscan`: plain sequential scan and aggregate

The setup also creates a BRIN (Block Range Index) on the
`ro_cpu_order.ordered_at` column; the planner may use it for the time slice in
`q_hashjoin`.

At the end of each transaction, the script combines the eight block outputs with
`UNION ALL` and hashes them into one `md5(string_agg(...))` checksum. The
checksum makes the result depend on the block outputs and prevents the planner
from optimizing away their work; it is not this benchmark's score. The harness
then converts `pgbench` throughput to TPM (Transactions Per Minute); the highest
TPM is the published score.

## `pgbench_tpcb`

This workload is `pgbench`'s built-in `tpcb-like` script (`-b tpcb-like`) with a
standard schema initialized by `pgbench -i -s N`, where `N` is the scale
factor. It is a standard OLTP (Online Transaction
Processing) mix in the style of TPC-B (Transaction Processing Performance
Council Benchmark B): mostly write-heavy and
sensitive to disk, network, and locking. Because it is disk-limited, it is kept
for possible later use but not run in production.

The workload takes its client counts from the following ladder of rungs: 1, 2,
3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1,024,
1,536, 2,048, and 3,072. A value between two rungs is rounded to the nearer
rung, and a tie goes to the smaller one.

For each scale factor, the workload measures the anchors `{1, V/4, V/2, V}`,
each rounded to a rung, where `V` is the smaller of the database vCPU count and
the scale factor. Anchors above `SC_PROFILE_MAX_CLIENTS` are dropped, and
client counts never exceed the scale factor.

Its adaptive search adds the rungs above the highest remaining anchor, up to
`SC_PROFILE_MAX_CLIENTS` and the scale factor. The search stops at the first
added point whose TPM falls below the previous peak × (1 +
`SC_PROFILE_IMPROVE_PCT`/100); anchor points never stop it. While the last
point is an added rung that clears this threshold, the search adds the next
rung, up to the lowest of `SC_PROFILE_HARD_MAX_CLIENTS`, the scale factor, and
`max_connections` minus 50.

At the default scale factor of 65 and the default `SC_PROFILE_MAX_CLIENTS`, the
search adds no points. Raising `SC_PROFILE_MAX_CLIENTS` adds points only when a
rung lies between the highest anchor and the scale factor.

See the
[`pgbench` documentation](https://www.postgresql.org/docs/current/pgbench.html)
for details of the built-in scripts.
