#!/usr/bin/env bash
# Guard against moving a frozen release tag.
#
# Usage: check-image-tags.sh [<base-sha>]   (run from repo root, full history, HEAD checked out)
#
# Checks the TAG files of all folders, or with a base commit only those changed since its
# merge base with HEAD (pull requests: main moves on while the PR is open). A TAG whose
# image tag already exists in the registry passes only when that image was built from a
# commit that is an ancestor of HEAD, with no change of the TAG file since. Otherwise the
# tag was frozen, or built on a maintenance branch, and must not be pushed again.
set -euo pipefail

images_dir="${IMAGES_DIR:-images}"
registry="${REGISTRY:-ghcr.io}"
owner="${GITHUB_REPOSITORY_OWNER:-sparecores}"
owner="${owner,,}" # image refs must be lowercase
scripts="$(cd "$(dirname "$0")" && pwd)"
status=0

if [ -n "${1:-}" ]; then
  files="$(git diff --name-only "$(git merge-base "$1" HEAD)" HEAD -- "$images_dir/*/TAG")"
else
  files="$(git ls-files "$images_dir/*/TAG")"
fi

fail() {
  echo "::error file=$file::$1" >&2
  status=1
}

# Print the commit an image tag was built from; fails when the tag does not exist.
image_revision() {
  local arch out
  for arch in amd64 arm64; do
    out="$(docker buildx imagetools inspect "$1-$arch" --format '{{json .Image}}' 2>&1)" || continue
    jq -r '.config.Labels["org.opencontainers.image.revision"] // empty' <<< "$out"
    return
  done
  return 1
}

# A missing package makes the registry answer 403 instead of 404.
package_missing() {
  local out
  out="$(gh api "orgs/$owner/packages/container/$1" 2>&1)" || true
  grep -q 'HTTP 404' <<< "$out"
}

while IFS= read -r file; do
  [ -f "$file" ] || continue
  folder="$(basename "$(dirname "$file")")"
  tag="$("$scripts/read-image-tag.sh" "$folder")" || { status=1; continue; }
  ref="$registry/$owner/$folder:$tag"

  if out="$(docker buildx imagetools inspect "$ref" 2>&1)"; then
    rev="$(image_revision "$ref")"
    if [ -z "$rev" ]; then
      fail "cannot read the revision label of $ref"
    elif git merge-base --is-ancestor "$rev" HEAD 2> /dev/null && [ -z "$(git log "$rev..HEAD" -- "$file")" ]; then
      echo "$ref follows main (built from $rev)"
    else
      fail "tag '$tag' of $folder is frozen (built from $rev); choose a new value, or fix it on a tag/$folder/$tag branch"
    fi
  elif grep -qi 'not found' <<< "$out" || package_missing "$folder"; then
    echo "$ref is free"
  else
    echo "$out" >&2
    fail "cannot check whether $ref exists"
  fi
done <<< "$files"

exit "$status"
