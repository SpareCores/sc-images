# Contributor Guide

The stress-ng image includes settings for shortening runs during testing.
Those settings are for maintainers, not regular use, and the contributor
guidance explains how to apply them.

## Settings for Testing

| Variable | Meaning | Default |
| -------- | ------- | ------- |
| `STRESSNG_QUICK` | `1` runs each stressor for 2s instead of 5s; `stream` still runs for 15s. Any other value keeps 5s. | unset |
| `STRESSNG_LIMIT` | Runs only the first N stressors in alphabetical order. A value that is not an integer is ignored. | unset (all stressors) |

For a quick check, the following command runs the first five stressors for 2
seconds each:

```bash
docker run --rm -e STRESSNG_QUICK=1 -e STRESSNG_LIMIT=5 \
  ghcr.io/sparecores/stress-ng:main \
  -c 'python3 /usr/local/bin/run_stressng_benchmarks.py'
```

With `STRESSNG_QUICK=1`, `meta.timeout_sec_per_stressor` is `2`.
`meta.stressor_count` counts the stressors run after `STRESSNG_LIMIT`. The
`categories` field is not shortened by `STRESSNG_LIMIT`, so it can list
stressors that did not run.
