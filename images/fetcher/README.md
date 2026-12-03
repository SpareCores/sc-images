# fetcher

Node-level artifact fetcher of the Spare Cores Inspector. The controller runs it as a
long-lived Pod next to the benchmarks of a run, so the model files of later tasks download
while earlier tasks run, and the benchmark images need no download code. It runs under
`chrt --idle 0` and `ionice -c3`, so it takes only CPU and disk time the benchmarks leave.

## Protocol

Everything lives on the node's models directory (`/models`, or `MODELS_DIR`), in `.fetch/`:

- An artifact is `{"id": "<[a-z0-9_]+>", "url": "<https url>"}`, downloaded to
  `/models/<basename of the url>`, or `{"id": ..., "hf": "<org/repo>"}` with an optional
  `"revision"`, downloaded with `hf download` into the Hugging Face cache layout under `/models`.
- `FETCH_QUEUE` (environment variable) is the controller's ordered JSON list of
  `{"seq": N, "holder": "<subtask key>", "artifact": {...}}`. At start, the fetcher writes
  each entry as `queue/<seq:06d>-<id>--<holder>.json` unless it exists. Anyone with access to
  the directory may add such files later (sequence number `999999`). The fetcher lists the
  queue before every download, so it takes files in name order, including the late ones.
- A finished artifact gets `<id>.ready` (`{"id", "path", "bytes", "seconds", "mb_s"}`), a
  failed one `<id>.failed` (`{"id", "error"}`). An artifact with a marker is not downloaded
  again. URL downloads go to `<target>.part` and are renamed when complete.
- A holder that no longer needs an artifact creates `<id>--<holder>.release`. When every
  holder queued for the id has released it, the fetcher deletes the artifact's files, its
  markers, and its queue and release files.
- A download starts only when the free space of the models directory is at least
  1.1 times the artifact's size (HTTP `Content-Length`, or the sum of the repository's file sizes)
  plus 2 GiB, or 2 GiB when the size is unknown. Otherwise the fetcher checks again every 10
  seconds, as releases free space.

## Run

```shell
docker run --rm -v /var/lib/models:/models \
  -e 'FETCH_QUEUE=[{"seq":1,"holder":"vllm__smol_135m","artifact":{"id":"smol_135m","hf":"HuggingFaceTB/SmolLM2-135M-Instruct"}}]' \
  ghcr.io/sparecores/fetcher:main
```

Set `HF_TOKEN` for gated repositories. The image sets `HF_HUB_DISABLE_SHARED_BLOBS=1`, so
a model's files stay in its own `models--<org>--<repo>` folder and deleting it frees the disk.

## Tests

`python3 -m unittest discover -s images/fetcher/tests` runs the loop against a temporary
directory with the network mocked.
