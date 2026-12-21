# stress-ng Long Run

This benchmark measures how the sustained CPU throughput of a server type
changes over 24 hours. Once a minute, it runs the `cpu` stressor of
`stress-ng` with the stress-ng div16 method and one worker per vCPU (all vCPUs
available to the container). The load lasts 5 seconds per minute in the first
hour and rises to 55 seconds per minute from about the 11th hour on.

For each one-minute sample, this benchmark reports stress-ng bogo ops/s
(bogus operations per second) measured over wall-clock (real) time, along with
the sample's end time and load time. A full run has 1,440 samples.

The [stress-ng manual](../stress-ng/README.md) describes `stress-ng`, its
stressors, and their results, and this page covers only what this image does
differently.

## Purpose

[Spare Cores Navigator](https://docs.sparecores.com/overview) measures CPU
speed with the [`stress-ng`](../stress-ng/README.md) image, which runs each
stress-ng stressor for 15 seconds or less. A run that short does not show
effects that build up over time. This benchmark loads the CPU once a minute
for 24 hours, so that its results can expose the following effects:

- changes in sustained CPU throughput over time
- CPU-credit throttling on shared-core server types
- noisy-neighbor variance by time of day

The load rises during the run to test whether a higher sustained load triggers
throttling or another penalty. These runs are experimental: a run of 24 hours
costs far more than a standard run of a few minutes, so production runs this
benchmark on only eight server types.

## Limitations

Two limitations of the `stress-ng` image also apply to this benchmark:
[bogo ops/s compare only for the same stressor](../stress-ng/docs/limitations.md#cross-stressor-comparison),
and the
[worker count is one per vCPU, not per physical core](../stress-ng/docs/limitations.md#worker-count).
This benchmark also has the following limitations:

- **[Older `stress-ng` Version](#design-history):** This image pins
  `stress-ng` 0.17.08, while the `stress-ng` image uses 0.20.01, and bogo ops/s
  compare only within one `stress-ng` version.
- **[CPU Only](#workload):** Every sample runs the same `cpu` stressor with
  the div16 method, so this benchmark measures CPU throughput, not
  [disk](../benchmark-storage/README.md) or network performance.
- **[No Cause Attribution](#workload):** Within a run, sample load times and
  time of day both vary, and no recorded field shows the cause of a change,
  such as a CPU credit balance. The samples show throughput drops, but this
  benchmark does not attribute them to a specific cause, such as CPU credits
  or a neighboring server.
- **[Eight Server Types](#purpose):** Production runs this benchmark
  on only eight server types, and its completed runs are from 2024.
- **[Loop Not in the Image](#usage):** The image contains `stress-ng` and
  `resource-tracker` only. The loop of 24 hours is a command that the caller
  passes, and production, not the image, collects the samples.

## Usage

The image has no default command: its [entrypoint](./Dockerfile) runs `sh`
under `resource-tracker`, so pass the command to run with `-c`. To run one
sample with 5 seconds of load and one worker per vCPU and save its stress-ng
YAML report from stderr:

```bash
docker run --rm ghcr.io/sparecores/stress-ng-longrun:main \
  -c 'stress-ng --metrics --cpu $(nproc) --cpu-method div16 -t 5 -Y /dev/stderr' 2> sample.yaml
```

To run the full 24-hour loop and save stdout and stderr:

```bash
docker run --rm --privileged ghcr.io/sparecores/stress-ng-longrun:main \
  -c "nice -n -20 sh -c 'for i in \$(seq 1 1440); do SPM=\$((\$((\$i / 60 + 1)) * 5)); SPM=\$(( \$SPM > 55 ? 55 : \$SPM )); stress-ng --metrics --cpu \$(nproc) --cpu-method div16 -t \$SPM -Y /dev/stderr; sleep \$((60 - \$(date +%-S) )); done'" > longrun.log 2> longrun.yaml
```

In `bash` and other `sh`-compatible shells, the backslashes keep the host shell
from expanding the `$` signs; the shell in the container evaluates them.

### Docker Options

The image recommends the following `docker run` option:

- `--privileged` (or `--cap-add=SYS_NICE`): lets a command run under
  `nice -n -20`, as the loop above does, for the highest priority. Without it,
  `nice` prints a permission warning to stderr and the loop runs at normal
  priority. The image itself does not set a priority.

See [Under the hood](https://docs.sparecores.com/under-the-hood/) for how the
Navigator runs the images.

### Results

Each sample prints a stress-ng metrc table to stdout, along with other `info`
lines. The bogo ops/s (real time) column holds the headline result, as in the
first sample of a production run on
[`c7g.large`](https://sparecores.com/server/aws/c7g.large)
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/main/data/aws/c7g.large/0/stressnglongrun/stdout)):

```text
stress-ng: metrc: [9] stressor       bogo ops real time  usr time  sys time   bogo ops/s     bogo ops/s CPU used per       RSS Max
stress-ng: metrc: [9]                           (secs)    (secs)    (secs)   (real time) (usr+sys time) instance (%)          (KB)
stress-ng: metrc: [9] cpu               15177      5.00      9.91      0.00      3035.31        1531.58        99.09          1192
```

The container returns the exit code of the command passed with `-c` (`0` on
success). The loop above ignores failed stress-ng samples, so its status comes
from the last `sleep`. An interrupted run (`docker stop`, Ctrl+C) returns `0`
with partial or no output.

Each sample also writes one stress-ng YAML report to stderr. The report's
`system-info` section describes the run and system, including the
`stress-ng` version and the time at the end of the sample. Its `metrics`
section holds the following main fields of the `cpu` stressor:

- `bogo-ops-per-second-real-time`: the headline result: the bogo ops/s over
  wall-clock (real) time, summed across all workers
- `wall-clock-time`: the load time of the sample, the duration of the
  stress-ng run in seconds
- `bogo-ops-per-second-usr-sys-time`: the bogo ops/s over the user and system
  CPU time of all workers
- `bogo-ops`, `user-time`, and `system-time`: the count and times behind the
  result

The image does not extract a time series from the YAML reports; it leaves
that to the caller. The Navigator's Inspector extracts the time series with its
[`parse.stressnglongrun`](https://github.com/SpareCores/sc-inspector/blob/main/inspector/parse.py)
parser. The parser writes one line per sample to
[`parsed.csv`](https://github.com/SpareCores/sc-inspector-data/blob/main/data/aws/c7g.large/0/stressnglongrun/parsed.csv),
which has no header. Each line holds the sample's end time, `wall-clock-time`,
and `bogo-ops-per-second-real-time`. For example, the first line of a
production run on `c7g.large` is:

```text
2024-07-09T12:07:32,5.000142,3035.313593
```

See the full
[`parsed.csv`](https://github.com/SpareCores/sc-inspector-data/blob/main/data/aws/c7g.large/0/stressnglongrun/parsed.csv),
[`stdout`](https://github.com/SpareCores/sc-inspector-data/blob/main/data/aws/c7g.large/0/stressnglongrun/stdout),
and
[`stderr`](https://github.com/SpareCores/sc-inspector-data/blob/main/data/aws/c7g.large/0/stressnglongrun/stderr)
of that run.

## Workload

The loop of the `stressnglongrun` task in
[`inspector/tasks.py`](https://github.com/SpareCores/sc-inspector/blob/main/inspector/tasks.py)
runs 1,440 samples, one per minute. Each sample runs the `cpu` stressor with
the div16 method (`--cpu-method div16`) and one worker per vCPU (`nproc`, all
vCPUs available to the container), then waits until the start of the next
minute. The load time for each sample depends on its sample number:

| Samples | Load time |
| ------- | --------- |
| 1-59 | 5s |
| 60-119 | 10s |
| 120-539 | 15s-45s, 5s more every 60 samples |
| 540-599 | 50s |
| 600-1,440 | 55s |

The load times total 62,750 seconds, about 17.4 hours of the 24-hour run.
There is no warm-up: the first sample, with 5 seconds of load, counts like
the others.

The load time and the time of day change together during a run, so its samples
do not show the separate effects of load time and time of day.

## Design History

This image pins `stress-ng` 0.17.08: its [`Dockerfile`](./Dockerfile)
compiles the upstream `V0.17.08` source tag, set in the `STRESSNG_TAG` build
argument, on `debian:bookworm-slim`. It does not use the upstream
`ghcr.io/colinianking/stress-ng` image for 0.17.08: that image is based on
Alpine Linux, which does not use glibc (GNU C Library). The `resource-tracker`
binary is linked against glibc, so it cannot start there. The `stress-ng`
image used 0.17.08 until its update to 0.20.01 (see the
`stress-ng` [changelog](../stress-ng/CHANGELOG.md#stressor-suite-and-stress-ng-02001)).
The completed production runs from 2024 used this version, and we keep it so
that new runs stay comparable with them. We do not plan to update it.

See this image's [changelog](./CHANGELOG.md) for its history.

## References

The terms on this page are defined in the following places:

- The [Glossary](../stress-ng/docs/references.md) of the
  [stress-ng manual](../stress-ng/README.md) defines the terms of `stress-ng`,
  such as stress-ng bogo ops/s.
- This image's [Glossary](./docs/references.md) defines the stress-ng YAML
  report and stress-ng bogo ops/s (real time).
- The [Spare Cores Glossary](https://docs.sparecores.com/glossary) defines
  common terms, such as CPU-credit throttling and shared-core.
