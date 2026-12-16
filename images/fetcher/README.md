# fetcher

Node-level artifact fetcher of the Spare Cores Inspector. The controller runs it as a
long-lived Pod next to the benchmarks of a run, so the model files of later tasks download
while earlier tasks run, and the benchmark images need no download code. It runs under
`chrt --idle 0` and `ionice -c3`, so it takes only CPU and disk time the benchmarks leave.

## Protocol

Everything lives on the node's models directory (`/models`, or `MODELS_DIR`), in `.fetch/`:

- An artifact is `{"id": "<[a-z0-9_]+>", "url": "<https url>"}`, downloaded to
  `/models/<last path segment of the url>`, or `{"id": ..., "hf": "<org/repo>"}` with an optional
  `"revision"`, downloaded with `hf download` into the Hugging Face cache layout under `/models`.
  A url of the form `https://huggingface.co/<org>/<repo>/resolve/<revision>/<path/to/file>` is
  downloaded with `hf download <org>/<repo> <file> --revision <revision> --local-dir <target>.hf`
  (xet, several times faster than plain HTTP) and the file is then renamed to the same
  `/models/<last path segment>` as any other url; the `<target>.hf` scratch folder, which also holds
  the xet cache (`HF_XET_CACHE`) and the `.cache/huggingface` metadata, is removed. The file path and revision are URL-decoded for `hf`; the file name under `/models` stays as in the url. The image tunes xet (`hf_xet` pinned to 1.8.2) for speed at a bounded memory: `HF_XET_FIXED_DOWNLOAD_CONCURRENCY=32`, 256/128/512 MB reconstruction buffers (`HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_*`), `TOKIO_WORKER_THREADS=8` and `MALLOC_ARENA_MAX=2`. On AWS this downloads a 9 GB GGUF at 690-780 MB/s and a 42 GB GGUF at 550-710 MB/s with 0.5-0.7 GiB of anonymous memory (at most 1.54 GiB including page cache, no OOM at a 1.5 GiB limit); xet's small buffers (64/16/264 MB) made the 42 GB file 17x slower. An `hf download` is killed after 2 hours and retried like any failed download. Urls with a `refs/...` revision and all other urls use plain HTTPS. With `HF_TOKEN` set, the size request for such a url sends it too (gated repositories).
  A URL with a query string or fragment is refused (`.failed`). An HF artifact downloads only
  the files that vLLM deploys, by default `*.safetensors`, `*.json`, `*.model`, `*.txt` and
  `tokenizer*` (override with an `"include"` list of patterns); its size is the sum of those files.
- `FETCH_ATTEMPT` (environment variable) identifies the run attempt. When it differs from
  `.fetch/attempt`, the fetcher deletes the queue, release and `.failed` files of the earlier attempt
  and writes the new id. At every start it drops the `.ready` markers whose files are gone.
- `FETCH_QUEUE` (environment variable) is the controller's ordered JSON list of
  `{"seq": N, "holder": "<[a-z0-9_-]+>", "artifact": {...}}`. At start, the fetcher writes
  each entry as `queue/<seq:06d>-<id>--<holder>.json` unless it exists. Anyone with access to
  the directory may add such files later (sequence number `999999`). The fetcher lists the
  queue before every download, so it takes files in name order, including the late ones.
- A finished artifact gets `<id>.ready` (`{"id", "path", "bytes", "seconds", "mb_s"}`), a
  failed one `<id>.failed` (`{"id", "error"}`). An artifact with a marker is not downloaded
  again. Plain URL downloads go to `<target>.part` and are renamed when complete. A download has
  3 attempts, with 5 s and 30 s waits (releases are still processed during the waits), and a 60 s
  network timeout. `mb_s` is MB/s of 10^6 bytes.
- A holder that no longer needs an artifact creates `<id>--<holder>.release`. When every
  holder queued for the id has released it, the fetcher deletes the `.ready` marker, then the
  artifact's files. The queue and release files stay, so a restarted container does not
  download the artifact again.
- A download starts only when the free space of the models directory is at least
  1.1 times the artifact's size (HTTP `Content-Length`, or the Hugging Face API) plus 20 GiB,
  or 20 GiB when the size is unknown. Otherwise the fetcher checks again every 10 seconds, as
  releases free space. When the artifact would not fit even after every ready artifact is
  deleted, it writes `.failed` with the error `insufficient disk` and goes on.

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
