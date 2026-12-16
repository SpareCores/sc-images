# Quantization

How we produce the GGUF (GGML Universal File) files that no upstream publisher
provides in the quantization this benchmark uses.

## Why We Quantize Some Models Ourselves

Every model of the benchmark uses the plain `Q4_K_M` quantization, as
`llama-quantize` produces it. We do not use Unsloth Dynamic (UD) quantizations
or an imatrix (importance matrix). A UD quantization picks the precision per layer and tensor, and
usually gives more bits to the tensors that every token reads, such as attention
and shared experts. On mixture-of-experts models, that raises the bytes
read per generated token by more than the file size gap suggests, so a mix of UD
and plain files would bias the speed comparison across models. Comparing servers
on one model is unaffected. We do not measure output quality, so the quality
gain of a UD quantization does not help us.

For each model, we take a plain `Q4_K_M` file from its upstream publisher if one
exists, in this order of preference: the model's own organization or ggml-org,
then another quantizer such as Unsloth, as long as the file is not a UD variant.
If none exists, we quantize the model from its BF16 (Brain Floating Point 16) weights with the
`llama-quantize` of the pinned llama.cpp build, and publish the file on the
Spare Cores Content Delivery Network (CDN).

## Models We Quantize

Only Gemma 4 26B-A4B so far: Unsloth publishes only UD variants of it, and
ggml-org only `Q4_0`. This keeps it on the same recipe as the Gemma 4 31B file,
which is a plain `Q4_K_M` from Unsloth.

| Item | Value |
| --- | --- |
| Source | [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it), the official instruction-tuned model, BF16 safetensors, not gated |
| Source revision | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| llama.cpp | build `b13326`, commit `0da2b846c`, from the `ghcr.io/ggml-org/llama.cpp:full-b13326` image |
| Content | text model only, without the vision encoder (no `mmproj` file) |
| File | `gemma-4-26B-A4B-it-Q4_K_M.gguf`, 16,796,017,216 bytes (15.63 GiB) |
| SHA-256 | `e6ae9bafe5624ab83f4d98bc340ae7e8a6775a5413c3c1afc6e2ff41987ea4d7` |
| URL | <https://cdn.sparecores.net/models/gguf/gemma-4-26b-a4b-it/llama-b13326/e6ae9bafe562/gemma-4-26B-A4B-it-Q4_K_M.gguf> |

The file's directory also holds a `SHA256SUMS` and a `README.txt` with the
source, build, commands and date.

## Process

[`tools/quantize.sh`](../tools/quantize.sh) runs all steps. It needs `bash`,
`curl` and Docker, about 150 GB of free disk space (the BF16 intermediate file
alone is 50 GB) and 64 GB of RAM. We ran it on a spot `c7i.8xlarge` instance
(32 vCPUs) of AWS (Amazon Web Services): the conversion and the quantization
each take a few minutes there. Run it on a throwaway server, not on a
workstation:

```bash
WORK=/data/quantize ./tools/quantize.sh
```

The script does the following:

1. **Download** the model files from Hugging Face at the pinned revision.
2. **Convert** them to a BF16 GGUF file with llama.cpp's own converter. The
   image's pinned `transformers` 4.57.6 does not know the `gemma4`
   architecture, so the script installs `transformers` 5.27.1 inside the
   throwaway container first:

   ```bash
   convert_hf_to_gguf.py /work/src --outtype bf16 --outfile /work/bf16.gguf
   ```

3. **Quantize** the BF16 file with the default settings and no imatrix:

   ```bash
   llama-quantize /work/bf16.gguf /work/gemma-4-26B-A4B-it-Q4_K_M.gguf Q4_K_M
   ```

4. **Verify** that the header's `general.file_type` is `MOSTLY_Q4_K_M`, and run a
   short sanity benchmark on the CPU:

   ```bash
   llama-bench -m /work/gemma-4-26B-A4B-it-Q4_K_M.gguf -p 64 -n 16 -t <physical cores>
   ```

   On the 16 physical cores of the `c7i.8xlarge`, it measured 150.9 tokens/s for
   `pp64` and 28.0 tokens/s for `tg16`. The numbers are a smoke test of the file,
   not a benchmark result.
5. **Checksum** the file (SHA-256 and size), and write the `SHA256SUMS` and
   `README.txt` files.
6. **Upload** all three files with `Content-Type: application/octet-stream`
   (`text/plain` for the two small files) when the script runs with `UPLOAD=1`.
   It uses the AWS credentials of the environment or the profile in `~/.aws`
   (`AWS_PROFILE`, including SSO), checks them before the quantization starts, and
   stops if the object already exists. Use short-lived credentials that can only
   write under `models/` of the CDN bucket (`sc-cdn-cae3awai`). Without
   `UPLOAD=1`, the script ends with a message that nothing was uploaded.

   The `README.txt` records the digests of the llama.cpp and AWS CLI images.
   Only `transformers` is pinned: `pip` resolves its dependencies when the script runs.

The published URL is immutable: the directory name holds the build and the
first 12 hexadecimal digits of the SHA-256, so a new file never replaces an old
one:

```text
models/gguf/<model>/llama-<build>/<first 12 hex of sha256>/<file>.gguf
```

After the upload, check that the CDN serves the file with the right
`Content-Length` (`benchmark.py` reads it with a HEAD request) and that the
downloaded bytes match the checksum:

```bash
curl -I <url>
curl <url> | sha256sum
```

## Quantizing a New Model or Build

Copy `tools/quantize.sh` and change `REPO`, `REVISION`, `BUILD`, `NAME` and
`KEY_PREFIX`, which hold the source, the llama.cpp build and the output path.
Add the `transformers` pin only if the converter needs a newer version. Never
overwrite or delete a published file: a new model, source revision or llama.cpp
build gets a new directory, because results measured with a file must stay
reproducible. Then update the table above and link the new URL from the model
list in the [workloads](./workloads.md#models).
