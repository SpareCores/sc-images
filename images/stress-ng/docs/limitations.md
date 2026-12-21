# Limitations

The stress-ng benchmark's results are limited for cross-stressor comparisons
and application-performance estimates. Scope decisions and design constraints
also affect run length, worker count, and missing results.

## Disclaimer: What This Benchmark Does *Not* Deliver

### Cross-Stressor Comparison

Bogo ops/s (bogus operations per second) results are *not* comparable
across stressors. Each stress-ng stressor counts how many times it completes
its own unit of work per second, and defines that unit differently. Compare
a stressor only with itself, on the same `stress-ng` version. The image's base
image tag pins `stress-ng` 0.20.01. Results from other versions are labeled
with that version, and a rerun of all servers on 0.20.01 is planned.

### A Single Score

The stressor suite reports one value per stressor and worker count, and does
*not* combine them into a category or overall score. It also does not
attribute the results of the `hypervisor` stressors to a specific cause, such
as the hypervisor or the CPU.

### Application Performance

The stressors are synthetic loops. Results show how fast a server runs each
loop, *not* how fast a given application runs. This benchmark does not
measure disk or network performance. For disk performance, see the
[`benchmark-storage`](../../benchmark-storage/README.md) image.

## Scope Decisions

### Run Length

Each stressor runs once, for 5 seconds (15 seconds for `stream`), with no
warm-up and no repetitions. A single short run does not show variance
between runs or effects that build up over time, such as CPU-credit throttling
on shared-core server types. The
[`stress-ng-longrun`](../../stress-ng-longrun/README.md) image covers sustained
load in an experimental 24-hour run.

### Worker Count

The multi-worker run uses one worker per vCPU: all vCPUs available to the
container, not one per physical core. The image does not install the `psutil`
Python package, so the script cannot count physical cores. On a server with SMT
(Simultaneous Multithreading), the worker count includes both threads of each
core, even though the output field is named `physical_cpus`.

## Design Constraints

### Missing Results

A stressor run that fails, takes 30 seconds longer than its duration, or
prints no result is recorded as `null`, and the script still exits with code 0.
The following stressors are `null` in some or all production runs:

- `ipsec-mb` has been `null` in every successful production run so far.
- `tsc`, `usersyscall`, and `x86syscall` are x86-only. On Arm servers,
  `stress-ng` still lists them, so they run and return `null`.
- `l1cache`, `vm`, `zlib`, and `cpu` were `null` in a few production runs.
- `vdso` and `atomic` may report `null` on some builds or architectures.

Because these stressors are still listed, `meta.stressor_count` counts them.
Check each entry for `null` instead of relying on the count.
