#!/usr/bin/env bash
# Quantizes Gemma 4 26B-A4B-it to a plain Q4_K_M GGUF with llama.cpp b13326 and,
# when AWS credentials are in the environment, uploads it to the Spare Cores CDN.
# Needs bash, curl, docker and about 150 GB of free disk space under $WORK.
# See ../docs/quantization.md.
set -euo pipefail

REPO=google/gemma-4-26B-A4B-it
REVISION=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
BUILD=b13326
LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:full-$BUILD
# The image pins transformers 4.57.6, which does not know the gemma4 architecture.
TRANSFORMERS=5.27.1
NAME=gemma-4-26B-A4B-it-Q4_K_M.gguf
WORK=${WORK:-/data/quantize}
BUCKET=sc-cdn-cae3awai
KEY_PREFIX=models/gguf/gemma-4-26b-a4b-it/llama-$BUILD
THREADS=${THREADS:-$(nproc)}

llama() { docker run --rm -v "$WORK:/work" --entrypoint "$1" "$LLAMA_IMAGE" "${@:2}"; }

mkdir -p "$WORK/src"

echo "== download $REPO@$REVISION"
for f in config.json generation_config.json tokenizer.json tokenizer_config.json \
         chat_template.jinja processor_config.json model.safetensors.index.json \
         model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  echo "$f"
done | xargs -P 4 -I{} curl -fsSL --retry 5 -o "$WORK/src/{}" \
  "https://huggingface.co/$REPO/resolve/$REVISION/{}"

echo "== convert to BF16 GGUF (text model only, no mmproj)"
llama bash -c "pip install -q --break-system-packages transformers==$TRANSFORMERS &&
  python3 /app/convert_hf_to_gguf.py /work/src --outtype bf16 --outfile /work/bf16.gguf"

echo "== quantize to Q4_K_M (defaults, no imatrix)"
llama /app/llama-quantize /work/bf16.gguf "/work/$NAME" Q4_K_M $THREADS

echo "== verify general.file_type (15 = MOSTLY_Q4_K_M)"
llama python3 -c "
import sys; sys.path.insert(0, '/app/gguf-py')
from gguf import GGUFReader, GGMLQuantizationType, LlamaFileType
r = GGUFReader('/work/$NAME')
t = LlamaFileType(int(r.get_field('general.file_type').contents()))
print('general.file_type =', t.name)
sys.exit(t != LlamaFileType.MOSTLY_Q4_K_M)"

echo "== sanity bench on CPU"
llama /app/llama-bench -m "/work/$NAME" -p 64 -n 16 -t $((THREADS / 2))

echo "== checksum and metadata"
cd "$WORK"
sha=$(sha256sum "$NAME" | cut -d' ' -f1)
size=$(stat -c %s "$NAME")
key_dir="$KEY_PREFIX/${sha:0:12}"
echo "$sha  $NAME" > SHA256SUMS
cat > README.txt <<README
$NAME: plain Q4_K_M quantization of Gemma 4 26B-A4B-it (text model only)

Source:     https://huggingface.co/$REPO, revision $REVISION (BF16 safetensors)
llama.cpp:  build $BUILD (commit $(llama /app/llama-bench --version 2>&1 | sed -n 's/.*commit \([0-9a-f]*\).*/\1/p')), image $LLAMA_IMAGE
Date:       $(date -u +%F)
sha256:     $sha
Size:       $size bytes

Commands (see images/benchmark-llm/tools/quantize.sh in https://github.com/SpareCores/sc-images):
  pip install transformers==$TRANSFORMERS   (the image has 4.57.6, which lacks gemma4)
  convert_hf_to_gguf.py <snapshot> --outtype bf16 --outfile bf16.gguf
  llama-quantize bf16.gguf $NAME Q4_K_M
No imatrix and no other quantization options were used.
README
echo "s3://$BUCKET/$key_dir/$NAME"

if [ -n "${AWS_ACCESS_KEY_ID:-}" ]; then
  echo "== upload"
  aws() { docker run --rm -v "$WORK:/work" -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY \
            -e AWS_SESSION_TOKEN -e AWS_DEFAULT_REGION=eu-central-1 amazon/aws-cli "$@"; }
  aws s3 cp "/work/$NAME" "s3://$BUCKET/$key_dir/$NAME" --content-type application/octet-stream
  aws s3 cp /work/SHA256SUMS "s3://$BUCKET/$key_dir/SHA256SUMS" --content-type text/plain
  aws s3 cp /work/README.txt "s3://$BUCKET/$key_dir/README.txt" --content-type text/plain
fi
echo "== done: https://cdn.sparecores.net/$key_dir/$NAME"
