#!/usr/bin/env bash
# Guard against moving a frozen release tag.
#
# Usage: check-image-tags.sh <base-sha> <head-sha>   (run from repo root, full history)
#
# Fails when a TAG file is invalid, or when the changes since the merge base of the two
# commits set a TAG to a value that already exists in the registry for that image.
# TAG files that keep their value are not checked against the registry, so they keep
# pushing. Missing base commits (new branches, force pushes) skip the registry check.
set -euo pipefail

base="${1:?base sha required}"
head="${2:?head sha required}"
images_dir="${IMAGES_DIR:-images}"
registry="${REGISTRY:-ghcr.io}"
scripts="$(cd "$(dirname "$0")" && pwd)"
status=0

# Every TAG file must be valid, changed or not.
for file in "$images_dir"/*/TAG; do
  [ -f "$file" ] || continue
  folder="$(basename "$(dirname "$file")")"
  "$scripts/read-image-tag.sh" "$folder" > /dev/null || status=1
done

if ! merge_base="$(git merge-base "$base" "$head" 2> /dev/null)"; then
  echo "::warning::no merge base of $base and $head; skipping the registry check" >&2
  exit "$status"
fi

while IFS= read -r file; do
  [ -f "$file" ] || continue # TAG file removed
  folder="$(basename "$(dirname "$file")")"
  new="$("$scripts/read-image-tag.sh" "$folder" 2> /dev/null)" || continue # reported above
  old="$(git show "$merge_base:$file" 2> /dev/null | tr -d '\r' | sed 's/[[:space:]]*$//' || true)"
  [ "$new" != "$old" ] || continue

  ref="$registry/sparecores/$folder:$new"
  if out="$(docker buildx imagetools inspect "$ref" 2>&1)"; then
    echo "::error file=$file::tag '$new' of $folder already exists in the registry; choose a new value (fix a frozen tag on a tag/$folder/$new branch)" >&2
    status=1
  elif grep -qi 'not found' <<< "$out"; then
    echo "$ref is free"
  else
    echo "::error file=$file::cannot check whether $ref exists: $out" >&2
    status=1
  fi
done < <(git diff --name-only "$merge_base" "$head" -- "$images_dir/*/TAG")

exit "$status"
