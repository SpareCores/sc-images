# Redis

This benchmark measures Redis 7.4.0 `SET` throughput and latency with
`memtier_benchmark`. It starts one `redis-server` and one `memtier_benchmark`
client for each CPU, all in the same container and connected over loopback,
and runs every configuration for 10 seconds.

It reports the total operations per second and the average latency of the
Redis SET command at six pipeline depths, from 1 to 512, together with the CPU
time the Redis servers and the clients used.
[Spare Cores Navigator](https://docs.sparecores.com/overview) publishes these
as Redis server+client speed, Redis server (extrapolated) speed, and Redis
latency.

## Purpose

This benchmark shows how fast a server type serves a simple in-memory
key-value workload, and how throughput and latency change as each client
connection sends more requests at once.

Because each Redis server shares its CPU with its `memtier_benchmark` client,
this benchmark records the CPU time of the servers and the clients separately,
so the CPU time of the servers can be told apart from that of the clients. See
[Results](#results) for how the Navigator uses these CPU times.

## Limitations

These results compare Redis `SET` performance on one host, not the throughput
of a production Redis deployment. The main limitations are the following:

- **[Shared CPUs](#results):** Each Redis server shares its CPU with a client,
  so `rps` is not the maximum a dedicated Redis server would reach.
- **[SET Only](#workload):** Only the `SET` command is measured, with
  `memtier_benchmark`'s default key pattern, key range, value size, and
  connection count. `GET` and mixed workloads are not measured.
- **Loopback Only:** Clients and servers run on the same host and talk over
  loopback, so this benchmark does not measure network throughput or latency.
- **Untuned Servers:** Each `redis-server` starts with only a data directory
  and a port, so Redis 7.4.0 defaults apply, including persistence, memory, and
  threading settings.
- **Single Short Run:** Each configuration runs once for 10s, with no warmup
  and no repetitions.
- **CPU Count:** The number of server and client pairs follows the CPUs the
  container may run on. Docker's `--cpuset-cpus` changes it, but `--cpus` does
  not: with `--cpus`, this benchmark still starts one pair per host CPU.
- **Error Checks:** The harness does not check `memtier_benchmark` exit codes,
  and it continues even if some servers do not answer the flush before a
  configuration. A client that prints no result adds nothing to `rps` and
  lowers `latency`: it contributes no latency but still counts in the average.
  The output holds no per-client values or client count, so such a client
  cannot be seen in it.

## Usage

To run this benchmark with its fixed settings:

```bash
docker run --rm --privileged ghcr.io/sparecores/benchmark-redis:main
```

The container entrypoint runs this benchmark under `resource-tracker`, which
samples resource usage during the run. The collected data is not published.

Measurement takes 60 seconds (six configurations of 10 seconds each), plus
server startup and a flush of all servers before each configuration. The
harness prints no progress lines. When the container has no TTY (a
`docker run` without `-t`), the CSV rows can appear only when the run ends.

### Docker Options

The image recommends the following `docker run` option:

- `--privileged` (or `--cap-add=SYS_NICE`): the default command,
  `nice -n -20 python /usr/local/bin/benchmark.py`
  ([`Dockerfile`](./Dockerfile)), runs the harness at the highest scheduling
  priority, and the Redis servers and clients inherit it. Without it,
  `nice` prints a permission warning and this benchmark runs at normal
  priority. A run that replaces the default command also loses this priority.

Keep Docker's default network mode, so the container has its own network
namespace. The traffic stays on loopback inside the container, but with
`--network host` every loopback packet passes the host's netfilter rules
(kube-proxy, VPN, and similar), which can lower the `SET` request rate by 20 to
30% at low pipeline depths.

To learn how the Navigator runs the images, see
[Under the hood](https://docs.sparecores.com/under-the-hood/).

### Settings

This benchmark reads no environment variables or command-line options. The
operation, pipeline depths, run time, and ports are fixed in
[`benchmark.py`](./benchmark.py); see [Workload](#workload). To change the
number of server and client pairs, limit the container's CPUs with
`--cpuset-cpus`.

### Results

This benchmark prints a comma-separated table to stdout: a header row with
quoted column names, then one row per pipeline depth. Apart from this table, it
writes only Redis data under `/data` in the container.

The container exits with this benchmark's exit code, `0` on success. The
harness does not check `memtier_benchmark` exit codes (see
[Limitations](#limitations)), so a failed client does not change the exit
code. An interrupted run (`docker stop`, Ctrl+C) exits `0` with partial or no
output.

```text
"operation","threads","pipeline","rps","latency","server_usr","server_sys","client_usr","client_sys"
```

The columns mean the following:

- `operation` is always `"SET"`.
- `threads` is the `memtier_benchmark` thread count per client, always `1`.
- `pipeline` is the `memtier_benchmark` `--pipeline` value: how many requests
  each connection sends before waiting for replies.
- `rps` is the sum of `SET` operations per second over all clients, as an
  integer.
- `latency` is the average `SET` latency in milliseconds: the mean of each
  client's average latency, not weighted by its operation count.
- `server_usr` and `server_sys` are the user and system CPU seconds that all
  Redis servers used during the configuration.
- `client_usr` and `client_sys` are the user and system CPU seconds that all
  `memtier_benchmark` clients used during the configuration.

For example, on an
[`aws/m5.large`](https://sparecores.com/server/aws/m5.large) (2 vCPUs), `rps`
increases from 69,962 at pipeline depth 1 to 685,686 at pipeline depth 512.
Average `latency` also increases from 1.43 ms to 74.36 ms
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/main/data/aws/m5.large/0/redis/stdout)).

<!-- embed -->
[Redis Speed of m5.large](https://sparecores.com/embed/server/aws/m5.large/redis)

The Navigator publishes the following three scores for each pipeline depth:

- **Redis server+client speed:** `rps` in operations per second.
- **Redis server (extrapolated) speed:** `rps` × ((`server_usr` +
  `server_sys` + `client_usr` + `client_sys`) / (`server_usr` +
  `server_sys`)), in operations per second.
- **Redis latency:** `latency` in milliseconds; lower is better. The Navigator
  records it during the same run as Redis server+client speed, and recommends
  using it only as a filter on the throughput scores, not to compare servers by
  latency alone.

Each score carries a note with the server and client CPU seconds. Production
records the Redis version from `redis-server -v`. The `memtier_benchmark` tool
is installed from the Redis package repository without a version pin, so a
rebuild of the image can change it, and production does not record its
version.

## Workload

This benchmark runs one workload: a sweep of pipeline depths with Redis
pipelining for `SET` operations. The harness, [`benchmark.py`](./benchmark.py),
starts one `redis-server` per CPU, on ports 7000 and up, each with its own
data directory under `/data`. The servers run until the container exits.

For each pipeline depth (1, 4, 16, 64, 256, and 512), in this order, the
harness runs the following steps:

1. Flush every server with `redis-cli flushall`, trying up to 10 times,
   1 second apart, until all servers answer. This is also the only wait for
   the servers to start.
2. Record the servers' CPU times and the total CPU time of all child processes
   that have finished so far.
3. Start one client per server, all at once:

   ```bash
   memtier_benchmark -4 -p <port> --ratio=1:0 --test-time=10 --hide-histogram -t 1 --pipeline=<depth>
   ```

   The options mean the following:

   - `-4` connects over IPv4.
   - `-p <port>` is the port of the client's server.
   - `--ratio=1:0` sends `SET` operations only.
   - `--test-time=10` runs the client for 10 seconds.
   - `--hide-histogram` leaves the latency histogram out of the output.
   - `-t 1` runs one `memtier_benchmark` thread.
   - `--pipeline=<depth>` sets how many requests each connection sends before
     waiting for replies.
4. Wait for every client to exit, read the `SET` results from each client's
   summary table, and record the CPU times again. The row's CPU columns hold
   the differences between the two records.

## Design History

An earlier version of the harness also ran each pipeline depth with two and four
`memtier_benchmark` threads per client, which produced 18 rows instead of six.
In August 2024, we reduced each client to one thread: with one server and
client pair per CPU, more threads do not improve performance. As of November
2026, a few published results still come from the earlier version, for example
[`aws/c6g.16xlarge`](https://sparecores.com/server/aws/c6g.16xlarge)
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/main/data/aws/c6g.16xlarge/0/redis/stdout)).

For each pipeline depth, the Navigator keeps the row with the highest `rps`,
regardless of the thread count.

## References

This image's [Glossary](./docs/references.md) defines its own terms, and the
[Spare Cores Glossary](https://docs.sparecores.com/glossary) defines common
terms, such as Redis and `memtier_benchmark`.
