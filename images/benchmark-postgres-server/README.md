# PostgreSQL Server

This image runs a PostgreSQL 18 server that the
[PostgreSQL (pgbench) benchmark](../benchmark-pgbench-postgres/README.md) can
connect to in remote mode. It is the upstream
[`postgres:18`](https://hub.docker.com/_/postgres) image with `resource-tracker`
added; the image starts the server with `nice -n -20` and default settings.

The current benchmarks do not use this image. It runs no benchmark and
produces no benchmark results, though
`resource-tracker` samples the server's resource usage (see [Output](#output)).
Its container log contains only the PostgreSQL server log. The
[PostgreSQL (pgbench) manual](../benchmark-pgbench-postgres/README.md)
describes how the benchmark runs `pgbench` against this server in remote mode
and how to read its results. This page covers only how to run the server.

## Usage

Start the server in the background via Docker:

```bash
docker run -d --rm --name postgres-server --cap-add=SYS_NICE -p 5432:5432 \
  -e POSTGRES_PASSWORD=<password> \
  ghcr.io/sparecores/benchmark-postgres-server:main
```

Replace `<password>` with a password of your choice. See
[Docker Options](#docker-options) for what each option does.

The benchmark does not wait for the server to accept connections. If started
too early, it exits with an error and prints no JSON. Before starting the
benchmark, read the server log with `docker logs postgres-server`. On an empty
data directory, the server starts listening for network connections only after
the log shows `PostgreSQL init process complete; ready for start up.`

To run the benchmark in
[remote mode](../benchmark-pgbench-postgres/docs/usage.md#remote-mode) against
this server from the same or another machine and save its JSON result:

```bash
docker run --rm \
  -e SC_DB_HOST=<server-host> \
  -e SC_DB_PASSWORD=<password> \
  -e SC_DB_VCPUS=<server-vcpus> \
  ghcr.io/sparecores/benchmark-pgbench-postgres:main > result.json
```

Fill in the following placeholders:

- `<server-host>`: the hostname or IP (Internet Protocol) address of the
  machine that runs the server container. Port 5432 of that machine must be
  reachable from the benchmark machine. When both containers run on the same
  machine, use an IP address of the host, such as its private IP address. Do
  not use `localhost`: inside the benchmark container, it points to that
  container.
- `<password>`: the `POSTGRES_PASSWORD` value of the server container.
- `<server-vcpus>`: the vCPU count of the server machine, as `nproc` prints it
  on that machine. The benchmark derives its concurrency points from that count.

`SC_DB_PORT` and `SC_DB_USER` keep their defaults, `5432` and `postgres`. When
`POSTGRES_USER` is set on the server, set `SC_DB_USER` to the same value. When
both containers run on one machine, add `-e SC_TOPOLOGY=single_vm` to the
benchmark command; otherwise, the benchmark records `topology` as `multi_vm` in
its output. The setting only labels the result; no other benchmark code reads
it.

Stop the server with `docker stop postgres-server`. Because of `--rm`, this
also removes the container and its database. The container exits with code `0`,
but PostgreSQL does not shut down cleanly. `resource-tracker` exits on the stop
signal without forwarding it, so the kernel kills the server.

### Docker Options

The image needs or recommends the following `docker run` options:

- `-e POSTGRES_PASSWORD=<password>`: required. Without it, the upstream
  `postgres:18` entrypoint exits with code 1 on the first start with an empty
  data directory.
- `-p 5432:5432`: publishes the server port. Without it, a benchmark on
  another machine cannot connect to the server.
- `--cap-add=SYS_NICE` (or `--privileged`, which grants more): lets
  `nice -n -20` raise the server's priority. Without it, `nice` prints
  a permission warning to stderr and the server runs at normal priority.

To learn how the Navigator runs the images, see
[Under the hood](https://docs.sparecores.com/under-the-hood/).

### Settings

This image sets no PostgreSQL settings. It adds only the environment variable
`TRACKER_QUIET` (default: `true`), which turns off the output of
`resource-tracker`. The upstream `postgres:18` entrypoint reads the other
variables, such as `POSTGRES_PASSWORD`, `POSTGRES_USER`, and `PGDATA`; see the
[`postgres` image docs](https://hub.docker.com/_/postgres) on Docker Hub.

To change a server setting, append the server command, `postgres`, and one
`-c <name>=<value>` pair per setting after the image name.

The benchmark drops the concurrency points above the server's
`max_connections` minus 50. Its highest default point is twice the vCPU
count, so set `max_connections` to at least (2 × vCPU count) + 50 to keep all
points. The benchmark does not log a message about the points it drops; the
`max_connections_client_cap` field of `result.json` shows the cap, and points
above it are not measured.

PostgreSQL's default `max_connections` is 100, unless `initdb` lowers it for
the host's kernel limits. A value of 100 leaves room for 50 clients. The
default points are 1, half the vCPU count, the vCPU count, and twice the vCPU
count. The benchmark therefore drops every point above 50: twice the vCPU
count on servers with more than 25 vCPUs, the vCPU count on servers with more
than 50 vCPUs, and half the vCPU count on servers with 102 or more vCPUs.

For a server with 96 vCPUs, the following command raises `max_connections` to
242 (2 × 96 + 50):

```bash
docker run -d --rm --name postgres-server --cap-add=SYS_NICE -p 5432:5432 \
  -e POSTGRES_PASSWORD=<password> \
  ghcr.io/sparecores/benchmark-postgres-server:main \
  postgres -c max_connections=242
```

### Output

The container log holds the PostgreSQL server log. Read it with
`docker logs postgres-server`.

The `resource-tracker` tool samples the server's resource usage, such as CPU,
memory, disk, and network, once per second. It
[streams these samples](https://sparecores.com/article/resource-tracker-rs#streaming-to-sentinel)
to the [Spare Cores Sentinel](https://sentinel.sparecores.com/) platform only
when `SENTINEL_API_TOKEN` is set. A plain `docker run` sends nothing.

## Differences from the Upstream Image

The image differs from the upstream `postgres:18` image in the following ways:

- **Process Tree:** The [`Dockerfile`](./Dockerfile) starts
  `resource-tracker -- nice -n -20 docker-entrypoint.sh postgres`. The upstream
  entrypoint and server run unchanged under `resource-tracker`.
- **No Tuning:** The image adds no configuration files, initialization
  scripts, or settings, so the server runs with the defaults of the upstream
  `postgres:18` image. In
  [standalone mode](../benchmark-pgbench-postgres/docs/usage.md#standalone-mode),
  the benchmark instead tunes its local server to the host's memory and
  vCPUs.
- **Unpinned Minor Version:** The image builds on `postgres:18`, so only the
  major version is fixed. Minor versions vary between builds, as described in
  [Minor Engine Versions](../benchmark-pgbench-postgres/docs/limitations.md#minor-engine-versions).
  The benchmark's result does not record the server's version;
  `docker exec postgres-server printenv PG_VERSION` prints the PostgreSQL
  package version that the image was built with, such as `18.7-1.pgdg13+5`.

## References

The terms on this page are defined in the following places:

- The [Glossary](../benchmark-pgbench-postgres/docs/references.md) of the
  [PostgreSQL (pgbench) manual](../benchmark-pgbench-postgres/README.md)
  defines the terms of the benchmark, such as concurrency points.
- The [Spare Cores Glossary](https://docs.sparecores.com/glossary) defines
  common terms, such as `nice` and `resource-tracker`.
