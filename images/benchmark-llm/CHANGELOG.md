# Changelog

## Model Deletion and Disk Check

This benchmark now deletes each model after measuring it and, when it exits,
every `.gguf` and `.part` file in `--models-dir`, so that the benchmarks that
run after it have the disk space. Its disk check now reads the free space of
`--models-dir` and adds 20 GiB of headroom.

Before this change, the models stayed in `--models-dir`, so a host directory
mounted on `/models` let later runs reuse them. The disk check read the free
space of the container's root filesystem (`/`) and required the file size plus
10%.
