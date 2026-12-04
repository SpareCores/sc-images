# Storage

This benchmark measures the raw block device performance of a cloud server's
bundled disks with `fio`. It finds the host's disks, groups identical ones, and
runs random, sequential, and mixed read and write tests on one disk per group.
Groups of two or more disks also run a few tests on all their disks at once.
All I/O (Input/Output) goes directly to the raw device, bypassing the
filesystem and the page cache.

This benchmark reports IOPS (Input/Output Operations Per Second), bandwidth,
and latency percentiles for each test, at block sizes from 512 B to
16 MiB. It also records a disk inventory and before-and-after health
snapshots. It overwrites every disk it is allowed to write to, so run it only
on ephemeral servers.

## Purpose

[Spare Cores Navigator](https://docs.sparecores.com/overview) publishes
empirical performance measurements for cloud server types, such as
[raw CPU speed](../stress-ng/README.md),
[memory bandwidth](../benchmark/docs/bw-mem.md), and
[LLM inference speed](../benchmark-llm/README.md). This benchmark adds storage
performance: the Navigator will publish bandwidth and IOPS at different block
sizes, both per disk and for each group of identical disks.

This benchmark focuses on a server type's bundled storage: the disk or disks
provisioned with the server type by default, regardless of whether an HDD (Hard
Disk Drive), an SSD, or network-attached storage backs them. Results reflect the
storage as provisioned, including any provider-imposed IOPS or bandwidth limit.

Network storage attached on demand is out of scope, because its performance is
not a property of the server type. See
[Disk Scope](./docs/limitations.md#disk-scope).

SSDs handle short bursts of writes faster than sustained writes, because they
first write to fast caches and to flash that holds no data yet. To make results
comparable across vendors, this benchmark preconditions each writable disk
before measuring it, and runs write tests for longer than read tests. See
[Preconditioning](./docs/workloads.md#preconditioning) for the steps.

## Limitations

These results describe raw block devices under synthetic `fio` load, not
filesystem or application performance. The following are the main
limitations:

- **[Destructive](./docs/usage.md#disk-safety):** This benchmark overwrites
  every disk that is not in use, and unmounts and overwrites disks whose mounts
  are not protected and can be unmounted. It never remounts them.
- **[Raw Devices Only](./docs/limitations.md#raw-block-io):** Tests bypass the
  filesystem and the page cache, so results exclude filesystem overhead and
  caching.
- **[Bundled Storage Is Not Detected](./docs/limitations.md#disk-scope):** The
  image tests every real block device it finds, including any volume attached on
  demand.
- **[Partial Preconditioning](./docs/limitations.md#partial-fill):** The
  sequential fill is capped at 300s total. Drives that take longer to fill are
  only partly filled, which inflates random-write results.
- **[Disks in Use Are Read-Only](./docs/limitations.md#read-only-disks):** The
  boot disk and other disks in use get read tests only, on whatever data they
  already hold.
- **[No Single Score](./docs/limitations.md#a-single-score):** The output has
  one record per test, and no headline metric is defined yet.

## Usage

Run the image via Docker on an ephemeral server that can be wiped.

> [!CAUTION]
> Every filesystem this benchmark unmounts is destroyed, together with the
> data on every disk that is not in use. Never run it on production or
> similar systems.
>
> Set `SC_STORAGE_UMOUNT=0` to leave mounted disks alone; disks that are not
> in use are still overwritten. See [Disk Safety](./docs/usage.md#disk-safety)
> for which disks this benchmark writes to.

```bash
docker run --rm --privileged --pid=host ghcr.io/sparecores/benchmark-storage:main > storage.json
```

Both flags are required. `--privileged` gives the container raw access to the
host's disks. `--pid=host` lets it read the host's mount table from
`/proc/1/mountinfo` and unmount filesystems in the host's mount namespace, which
the disk safety checks depend on. When this benchmark detects that it runs in a
container without the host's PID (Process Identifier) namespace, it refuses to
run and prints the reason to stderr. See
[Disk Safety](./docs/usage.md#disk-safety) for how the check works.

See [Docker Options](./docs/usage.md#docker-options) to learn what each option
does.

This benchmark shortens or drops tests when the estimated test time exceeds
2,400 seconds.
See [Run Duration](./docs/usage.md#run-duration) for how the time is spent.

### Settings

The following are the common settings; see the
[full environment-variable reference](./docs/usage.md#environment-variables)
for all options and defaults:

- `SC_STORAGE_UMOUNT=0` keeps every mounted disk read-only instead of
  unmounting it.
- `SC_STORAGE_PURGE=0` skips the discard (`blkdiscard`) before the fill.
- `SC_STORAGE_RUNTIME_S` and `SC_STORAGE_WRITE_RUNTIME_S` set the measured
  seconds per read test (default: `10`) and per write test (default: `30`).
- `SC_STORAGE_FILL_BUDGET_S` sets the total sequential-fill time (default:
  `300`), and `SC_STORAGE_BUDGET_S` the target for the estimated test time
  (default: `2400`).

### Results

This benchmark prints one JSON document to stdout when the run ends, and a
timestamped progress log with per-test IOPS, MiB/s, and 99th-percentile latency
to stderr. The JSON document's main fields are the following:

- `inventory` lists each disk with its model, size, and transport. The `mode`
  field is `read_write` or `read_only`, and `mode_reason` explains why.
- `groups` lists the groups of identical disks, each with its members and the
  `representative` that runs the single-disk tests.
- Each `benchmarks[]` entry is one test, named
  `<kind>_<block size>_qd<queue depth>`, for example `randread_4k_qd256`.
  The `scope` field is `single` or `group`.
- `read` and `write` hold `iops`, `bw_bytes` (bytes per second), and `lat_ns`,
  whose `percentiles` are latencies in nanoseconds. The `iops_interval` and
  `bw_bytes_interval` fields summarize 500 ms windows, including `tail_mean`,
  the mean of the second half of the run.
- `preconditioning` holds the fill and random-write steps. The `filled_fraction`
  field shows how much of each disk the fill wrote.
- `skipped` lists every test that did not run, with the reason.

When the benchmark finishes, the container returns its exit code (`0` on
success). If the benchmark refuses to run, it returns a non-zero code. An
interrupted run (`docker stop`, Ctrl+C) prints no JSON, because the benchmark
writes it only after every test has finished. After `docker stop`, the
container returns `0`.

See [Output](./docs/usage.md#output) for every field and its unit.

## Workloads

[`benchmark.py`](./benchmark.py) runs the following kinds of tests for each
group of identical disks:

- **[Preconditioning](./docs/workloads.md#preconditioning):** Discards and fills
  each writable disk sequentially, and later writes it randomly before the
  random-write tests.
- **[Single-Disk Tests](./docs/workloads.md#single-disk-tests):** Run random
  reads and writes at eight block sizes, sequential reads and writes, and 70/30
  mixed I/O on one representative disk.
- **[Group Tests](./docs/workloads.md#group-tests):** Run random and sequential
  reads on all disks of a group at once, and writes when at least two disks are
  writable.

For more information on test order and `fio` settings, see
[Workloads](./docs/workloads.md).

## Design History

The first version measured disks without preconditioning them. Partial fills
and short write runs measured the drives' write-buffer burst rather than their
sustained performance. The current version discards and fills each writable
disk, runs write tests for longer than read tests (30 seconds compared with
10 seconds), and records best-effort health snapshots, so that results are
comparable across vendors.

The fill is still capped by time. On the first production servers, it wrote
about a quarter to a third of each NVMe drive. See
[Partial Fill](./docs/limitations.md#partial-fill).

See this image's [changelog](./CHANGELOG.md) for its history.

## References

This image's [Glossary](./docs/references.md) defines its own terms.
