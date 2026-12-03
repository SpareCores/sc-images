# Changelog

## Run Duration Moved From the Usage Docs

In December 2026, the production run times moved here from the usage docs.

As of November 2026, sample production runs on AWS (Amazon Web Services) took
about 18 to 31 minutes, with the following times. Each server type links to
its LLM scores in
[Spare Cores Navigator](https://docs.sparecores.com/overview), and each run to
its production output:

- [`c7g.large`](https://sparecores.com/server/aws/c7g.large#llm_prompt_chart):
  18 min, stopped at the 7B model
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/main/data/aws/c7g.large/0/llm/meta.json))
- [`c9g.48xlarge`](https://sparecores.com/server/aws/c9g.48xlarge#llm_prompt_chart):
  26 min, stopped at the 70B model's download
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/main/data/aws/c9g.48xlarge/0/llm/meta.json))
- [`m7i.2xlarge`](https://sparecores.com/server/aws/m7i.2xlarge#llm_prompt_chart):
  31 min
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/main/data/aws/m7i.2xlarge/0/llm/meta.json))
- [`g4dn.xlarge`](https://sparecores.com/server/aws/g4dn.xlarge#llm_prompt_chart)
  with an NVIDIA GPU: 30 min
  ([recorded output](https://github.com/SpareCores/sc-inspector-data/blob/main/data/aws/g4dn.xlarge/0/llm/meta.json))

## Model Deletion and Disk Check

This benchmark now deletes each model after measuring it and, when it exits,
every `.gguf` and `.part` file in `--models-dir`, so that the benchmarks that
run after it have the disk space. Its disk check now reads the free space of
`--models-dir` and adds 20 GiB of headroom.

Before this change, the models stayed in `--models-dir`, so a host directory
mounted on `/models` let later runs reuse them. The disk check read the free
space of the container's root filesystem (`/`) and required the file size plus
10%.
