# Changelog

## Run Duration Moved From the Usage Docs

In December 2026, the production run times moved here from the usage docs.

In October 2026, a run took about 21 minutes on GCP (Google Cloud Platform)
[`c4a-standard-16-lssd`](https://sparecores.com/server/gcp/c4a-standard-16-lssd)
([recorded output](https://github.com/SpareCores/sc-inspector-data/tree/04391b85cfeef3671492eba799d947eecd98e6cb/data/gcp/c4a-standard-16-lssd/0/storage)),
with four local NVMe (Non-Volatile Memory Express) drives. It took about 22
minutes on OVHcloud
[`i1-90`](https://sparecores.com/server/ovh/i1-90)
([recorded output](https://github.com/SpareCores/sc-inspector-data/tree/04391b85cfeef3671492eba799d947eecd98e6cb/data/ovh/i1-90/0/storage)),
with two NVMe drives.

## Host PID Namespace Check

This benchmark now refuses to run when it detects that it runs in a container
without the host's PID namespace (`--pid=host`). In such a container,
`/proc/1/mountinfo` is the container's own mount table, so disks in use on the
host may look free. `SC_STORAGE_ALLOW_NO_HOST_PID=1` turns the refusal into a
warning. Before this change, the image did not check whether it ran in the
host's PID namespace.

## Renamed to `benchmark-storage`

The image was renamed from `storage-benchmark` to `benchmark-storage`.

## Drive Preconditioning and Health Snapshots

Partial fills and short write runs were measuring write-buffer burst instead of
sustained media performance. This change added the following:

- a discard (`blkdiscard`) and a sequential fill of each writable disk before
  testing
- longer write tests
- best-effort SMART and NVMe health snapshots before and after the run

Together, these make results comparable across vendors.

## Initial Version

The first version built `fio` 3.43 and ran a disk inventory and a single-disk
and group test plan against the host's real disks, for the upcoming production
task.
