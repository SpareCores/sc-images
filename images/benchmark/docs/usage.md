# Usage

The Legacy Benchmarks image provides commands for running each script and
identifies the Docker option it needs. Its environment-variable table shows
the settings available for those runs.

## Running a Script

The image has no default command. Pass one script as the command; the
scripts are in `/usr/local/bin`, which is on `PATH`.

To run the OpenSSL speed benchmark:

```shell
docker run --rm --privileged ghcr.io/sparecores/benchmark:main openssl.sh
```

To run the memory bandwidth benchmark:

```shell
docker run --rm --privileged ghcr.io/sparecores/benchmark:main bw_mem.sh
```

To run the compression benchmark:

```shell
docker run --rm --privileged ghcr.io/sparecores/benchmark:main python /usr/local/bin/compress.py
```

To run Geekbench:

```shell
docker run --rm --privileged ghcr.io/sparecores/benchmark:main geekbench.sh
```

The scripts take no arguments; all benchmark settings are fixed in the
scripts. Each script has its own page, with what it runs and what it prints:

- [OpenSSL Speed](./openssl.md): `openssl.sh`
- [Memory Bandwidth](./bw-mem.md): `bw_mem.sh`
- [Compression](./compression.md): `compress.py`
- [Geekbench](./geekbench.md): `geekbench.sh`

The container entrypoint runs every command under Resource Tracker
(`resource-tracker`), which samples the container's resource usage. Its metrics
are not published.

## Docker Options

The image recommends the following `docker run` option:

- `--privileged` (or `--cap-add=SYS_NICE`): `openssl.sh` and `bw_mem.sh` run
  their tools under `nice -n -20`. Without it, `nice` cannot raise the
  priority, so they run at normal priority, and `bw_mem.sh` can print the
  `nice` warning inside a result line; see [Output](./bw-mem.md#output).

Production also runs `compress.py` and `geekbench.sh` under `nice -n -20`. To
match production, prefix each command with `nice -n -20`.

See [Under the hood](https://docs.sparecores.com/under-the-hood/) for how the
Navigator runs the images.

## Environment Variables

| Variable | Meaning | Default |
| --- | --- | --- |
| `BENCHMARK_SECRETS_PASSPHRASE` | Passphrase that decrypts the Geekbench license shipped in the image. Optional: without it, Geekbench runs without a license. | Unset |
| `TRACKER_QUIET` | Quiet mode for Resource Tracker. | `true` |
