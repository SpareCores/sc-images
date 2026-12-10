#!/usr/bin/env bash
# Print the validated release tag of one image folder, or nothing if it has no TAG file.
#
# Usage: read-image-tag.sh <folder>   (run from repo root)
#
# images/<folder>/TAG holds one Docker tag. It must not be `main`, `main-*` (the
# main tags and their per-arch tags), `buildcache*` (the build cache tags) or end
# in `-amd64`/`-arm64` (the per-arch tags of another tag).
set -euo pipefail

folder="${1:?folder required}"
file="${IMAGES_DIR:-images}/$folder/TAG"

[ -f "$file" ] || exit 0

# Drop CRs and trailing whitespace; the value must then be a single token.
tag="$(tr -d '\r' < "$file" | sed 's/[[:space:]]*$//')"

fail() {
  echo "::error file=$file::invalid TAG '$tag': $1" >&2
  exit 1
}

[[ "$tag" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]] \
  || fail "must be one valid Docker tag (letters, digits, '_', '.', '-'; max 128 characters) and nothing else"
case "$tag" in
  main | main-* | buildcache*) fail "reserved for the main and build cache tags" ;;
  *-amd64 | *-arm64) fail "must not end in an architecture suffix" ;;
esac

echo "$tag"
