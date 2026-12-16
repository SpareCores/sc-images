#!/usr/bin/env bash
# Quantizes Gemma 4 26B-A4B-it to a plain Q4_K_M GGUF with llama.cpp b13326 and, with
# UPLOAD=1, uploads it to the Spare Cores CDN. The upload uses the AWS credentials of the
# environment (AWS_ACCESS_KEY_ID, ...) or the profile in ~/.aws (AWS_PROFILE, SSO), fails
# when there are none, and refuses to overwrite an existing object.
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
BENCH_THREADS=$(( THREADS > 1 ? THREADS / 2 : 1 ))
UPLOAD=${UPLOAD:-0}
AWS_CLI_IMAGE=amazon/aws-cli

llama() { docker run --rm -v "$WORK:/work" --entrypoint "$1" "$LLAMA_IMAGE" "${@:2}"; }
aws() {
  local mount=()
  [ -d "${AWS_CONFIG_DIR:-$HOME/.aws}" ] && mount=(-v "${AWS_CONFIG_DIR:-$HOME/.aws}:/root/.aws")
  docker run --rm -v "$WORK:/work" "${mount[@]}" \
    -e AWS_PROFILE -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_SESSION_TOKEN \
    -e AWS_DEFAULT_REGION=eu-central-1 "$AWS_CLI_IMAGE" "$@"
}
# true if the object exists, false if it does not; any other error (credentials, network) stops the script
object_exists() {
  local out
  if out=$(aws s3api head-object --bucket "$BUCKET" --key "$1" 2>&1); then return 0; fi
  case "$out" in *"Not Found"*|*404*) return 1 ;; esac
  echo "cannot check s3://$BUCKET/$1: $out" >&2
  exit 1
}

if [ "$UPLOAD" = 1 ]; then
  # fail before the long quantization if the credentials do not work
  docker pull -q "$AWS_CLI_IMAGE" >/dev/null
  aws sts get-caller-identity >/dev/null
fi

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
llama /app/llama-bench -m "/work/$NAME" -p 64 -n 16 -t "$BENCH_THREADS"

echo "== checksum and metadata"
cd "$WORK"
sha=$(sha256sum "$NAME" | cut -d' ' -f1)
size=$(stat -c %s "$NAME")
key_dir="$KEY_PREFIX/${sha:0:12}"
llama_digest=$(docker image inspect --format '{{index .RepoDigests 0}}' "$LLAMA_IMAGE")
if [ "$UPLOAD" = 1 ]; then
  aws_cli_digest=$(docker image inspect --format '{{index .RepoDigests 0}}' "$AWS_CLI_IMAGE")
  if object_exists "$key_dir/$NAME"; then
    echo "s3://$BUCKET/$key_dir/$NAME already exists, not overwriting" >&2
    exit 1
  fi
fi
echo "$sha  $NAME" > SHA256SUMS
cat > README.txt <<README
$NAME: plain Q4_K_M quantization of Gemma 4 26B-A4B-it (text model only)

Source:     https://huggingface.co/$REPO, revision $REVISION (BF16 safetensors)
llama.cpp:  build $BUILD (commit $(llama /app/llama-bench --version 2>&1 | sed -n 's/.*commit \([0-9a-f]*\).*/\1/p')), image $llama_digest
aws-cli:    image ${aws_cli_digest:-not used}
Date:       $(date -u +%F)
sha256:     $sha
Size:       $size bytes

Commands (see images/benchmark-llm/tools/quantize.sh in https://github.com/SpareCores/sc-images):
  pip install transformers==$TRANSFORMERS   (the image has 4.57.6, which lacks gemma4; pip resolved
                                             transformers' own dependencies at run time, unpinned)
  convert_hf_to_gguf.py <snapshot> --outtype bf16 --outfile bf16.gguf
  llama-quantize bf16.gguf $NAME Q4_K_M
No imatrix and no other quantization options were used.
README

if [ "$UPLOAD" = 1 ]; then
  echo "== upload"
  aws s3 cp "/work/$NAME" "s3://$BUCKET/$key_dir/$NAME" --content-type application/octet-stream
  aws s3 cp /work/SHA256SUMS "s3://$BUCKET/$key_dir/SHA256SUMS" --content-type text/plain
  aws s3 cp /work/README.txt "s3://$BUCKET/$key_dir/README.txt" --content-type text/plain
  echo "== done: uploaded https://cdn.sparecores.net/$key_dir/$NAME"
else
  echo "== done: NOT uploaded (set UPLOAD=1 to upload); the file is $WORK/$NAME, it would go to s3://$BUCKET/$key_dir/$NAME"
fi
