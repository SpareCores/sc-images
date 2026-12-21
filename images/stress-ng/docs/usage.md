# Usage

The stress-ng image runs a suite of stressors (tests that exercise system
resources) and a CPU scaling loop that changes the worker count. Its
recommended `docker run` options and environment variables configure runs, and
its output details help interpret the results.

## Running the Image

The container entrypoint runs `sh` under `resource-tracker`, and has no default
command. Pass the command to run with `-c`:

```bash
docker run --rm ghcr.io/sparecores/stress-ng:main \
  -c 'python3 /usr/local/bin/run_stressng_benchmarks.py' > stress-ng.json
```

The stressor suite needs no environment variables. It runs every stressor
with one worker, then with one worker per vCPU (all vCPUs available to the
container).

The CPU scaling loop runs the `cpu` stressor at each worker count that
[`count.awk`](../count.awk) prints for the vCPU count:

```bash
docker run --rm --cap-add=SYS_NICE ghcr.io/sparecores/stress-ng:main \
  -c 'for ncpu in $(awk -f /usr/local/bin/count.awk $(nproc)); do echo -n "$ncpu,"; nice -n -20 stress-ng --metrics --cpu $ncpu --cpu-method div16 -t 10 | egrep "metrc.*cpu" | awk "{print \$9}"; done'
```

The image includes `stress-ng` itself, so `-c` also accepts any `stress-ng`
command, such as `-c 'stress-ng --cpu 1 -t 10 --metrics'`.

## Docker Options

The image runs without extra `docker run` options. It recommends the following
option:

- `--cap-add=SYS_NICE` (or `--privileged`): lets a command run under
  `nice -n -20` at the highest priority, as in the CPU scaling loop above.
  Without it, `nice` prints `nice: cannot set niceness: Permission denied` to
  stderr and the command runs at normal priority. The exit code is not
  affected. The image itself does not set a priority.

See [Under the hood](https://docs.sparecores.com/under-the-hood/) for how the
Navigator runs the images.

## Output

### Stressor Suite

The stressor suite prints nothing while it runs: it captures the output of
each `stress-ng` run and prints one JSON document to stdout at the end,
indented with two spaces. It has the following fields:

| Field | Type | Meaning |
| ----- | ---- | ------- |
| `stressors.<name>."1"` | object or `null` | Result with one worker |
| `stressors.<name>."<N>"` | object or `null` | Result with N workers, where N is `meta.physical_cpus`; present only when N is greater than 1 |
| `stressors.<name>.<workers>.bogo_ops_per_sec` | float | Throughput in stress-ng bogo ops/s (bogus operations per second), in real time, the total across all workers |
| `categories.<category>` | list of strings | The stressors of each category that `stress-ng --stressors` lists, in category order |
| `meta.timeout_sec_per_stressor` | integer | Seconds per stressor run: `5`; does not reflect the 15s of `stream` |
| `meta.physical_cpus` | integer | Worker count of the multi-worker runs: all vCPUs available to the container |
| `meta.stressor_count` | integer | Number of stressors run |

The following is an excerpt from a production run on a server with 2 vCPUs:

```json
"atomic": {"1": {"bogo_ops_per_sec": 869.33}, "2": {"bogo_ops_per_sec": 868.79}}
```

The value is the bogo ops/s (real time) column of the stress-ng metrc line
that `stress-ng --metrics-brief` prints for each stress-ng stressor. For a
full document, see a run on a Hetzner Cloud
[`ccx13`](https://sparecores.com/server/hcloud/ccx13)
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/main/data/hcloud/ccx13/0/stressng_benchmarks/stdout)).

The container exits with the benchmark's exit code, `0` on success. The script
exits with code 0 even when some stressors fail. If `stress-ng` cannot list its
stressors, the script prints `{"error": "could not get stressor list"}` to
stderr and exits with code 1. An interrupted run (`docker stop`, Ctrl+C) exits
`0` with partial or no output.

### CPU Scaling Loop

The CPU scaling loop prints one `<workers>,<bogo ops/s>` line per worker count,
for example:

```text
1,3059.78
2,3062.79
```

For a production example, see a run on a Hetzner Cloud
[`ccx13`](https://sparecores.com/server/hcloud/ccx13)
([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/main/data/hcloud/ccx13/0/stressngfull/stdout)).

## Environment Variables

| Variable | Meaning | Default |
| -------- | ------- | ------- |
| `TRACKER_QUIET` | Set in the image to quiet `resource-tracker`. | `true` |
