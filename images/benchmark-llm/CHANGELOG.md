# Changelog

## Page Cache Warm-Up

In December 2026, this benchmark started to read each model once into the page
cache before the GPU layer probe and the measurements, so that a model file
that is not cached no longer times out the first measurement. See
[Timeouts and Early Stops](./docs/workloads.md#timeouts-and-early-stops).

## Split Models and Memory Check

In December 2026, this benchmark started to accept models split into several
GGUF files, given by the URL of their first file; see
[Split Models](./docs/usage.md#split-models). It also stopped downloading or
measuring a model whose total size times 1.2 exceeds the RAM plus the memory
of the CUDA devices, with exit code 5 under `--no-download`; see
[Memory Check](./docs/usage.md#memory-check).

## llama.cpp Build b13326

In December 2026, the image moved from llama.cpp build `b4753` to `b13326`, for
newer model architectures, and builds from `main` started to publish it also
as `:llama-b13326`; `:llama-b4753` stays at build `b4753`. On AMD64 servers
without a CUDA device, this benchmark now runs the CPU backends of the CUDA
build, which replaced the `extract-shared-cpu-libs.sh` script. See
[Fixed Models and Build](./docs/limitations.md#fixed-models-and-build).

## Production Tag Added

In December 2026, builds from `main` started to publish the image also as
`:llama-b4753`, the tag that production uses. See
[CPU Run](./docs/usage.md#cpu-run).

## Production Download Options Added

In December 2026, this benchmark gained the `--no-download` and
`--keep-models` options, which production uses, and exit codes 3 and 4. See
[Options](./docs/usage.md#options).

## Production Setup Removed From the Docs

In December 2026, the Production Setup section, on how production runs the
image, left the usage docs and gave way to
[Under the hood](https://docs.sparecores.com/under-the-hood/).

## Run Duration Moved From the Usage Docs

In December 2026, the production run times moved here from the usage docs.

Sample production runs on AWS (Amazon Web Services) between April 2025 and
November 2026 took about 18 to 31 minutes. Each server type links to its LLM
scores in
[Spare Cores Navigator](https://docs.sparecores.com/overview), and each run to
its production output:

- [`c7g.large`](https://sparecores.com/server/aws/c7g.large#llm_prompt_chart):
  18 min in April 2025, stopped at the 7B model
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/tree/04391b85cfeef3671492eba799d947eecd98e6cb/data/aws/c7g.large/0/llm))
- [`c9g.48xlarge`](https://sparecores.com/server/aws/c9g.48xlarge#llm_prompt_chart):
  26 min in August 2026, stopped at the 70B model's download
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/tree/04391b85cfeef3671492eba799d947eecd98e6cb/data/aws/c9g.48xlarge/0/llm))
- [`m7i.2xlarge`](https://sparecores.com/server/aws/m7i.2xlarge#llm_prompt_chart):
  31 min in April 2025
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/tree/04391b85cfeef3671492eba799d947eecd98e6cb/data/aws/m7i.2xlarge/0/llm))
- [`g4dn.xlarge`](https://sparecores.com/server/aws/g4dn.xlarge#llm_prompt_chart)
  with an NVIDIA GPU: 30 min in November 2026
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/tree/522378147bccd6625e8caa83bd3fba0f30cb85ea/data/aws/g4dn.xlarge/0/llm))

## Model Deletion and Disk Check

This benchmark now deletes each model after measuring it. When it exits, it
also deletes every `.gguf` and `.part` file in `--models-dir`, so that the
benchmarks that run after it have the disk space. A killed process (`SIGKILL`,
for example from the out-of-memory killer) skips this cleanup, and the
`--keep-models` option, added later, turns off both deletions. Its disk check
now reads the free space of `--models-dir` and adds 20 GiB of headroom.

Before this change, the models stayed in `--models-dir`, so a host directory
mounted on `/models` let later runs reuse them. The disk check read the free
space of the container's root filesystem (`/`) and required the file size plus
10%.
