#!/usr/bin/env bash
# Print the image references one build of a folder publishes, one per line.
#
# Usage: resolve-image-tags.sh <folder> [arch]   (run from repo root)
#
# Without arch the references are the merged multi-arch tags, with arch the per-arch
# tags (<tag>-<arch>). The tags depend on the git ref (GITHUB_REF_NAME):
#   main             :main, plus :<TAG> when images/<folder>/TAG exists
#   tag/<folder>/<T> maintenance branch: only :<T>; images/<folder>/TAG must equal <T>
#   anything else    the branch name (manual runs), as before release tags existed
set -euo pipefail

folder="${1:?folder required}"
arch="${2:-}"
ref="${GITHUB_REF_NAME:?GITHUB_REF_NAME required}"
image="${REGISTRY:-ghcr.io}/sparecores/$folder"
scripts="$(cd "$(dirname "$0")" && pwd)"

file_tag="$("$scripts/read-image-tag.sh" "$folder")"

if [[ "$ref" =~ ^tag/([^/]+)/([^/]+)$ ]]; then
  branch_folder="${BASH_REMATCH[1]}"
  tags=("${BASH_REMATCH[2]}")
  if [ "$branch_folder" != "$folder" ]; then
    echo "::error::branch '$ref' builds only images/$branch_folder, not '$folder'" >&2
    exit 1
  fi
  if [ "$file_tag" != "${tags[0]}" ]; then
    echo "::error::branch '$ref' needs images/$folder/TAG to contain '${tags[0]}', found '${file_tag}'" >&2
    exit 1
  fi
elif [ "$ref" = main ]; then
  tags=(main)
  [ -n "$file_tag" ] && tags+=("$file_tag")
else
  tags=("$(printf '%s' "$ref" | tr -c 'A-Za-z0-9_.-\n' '-')")
fi

for tag in "${tags[@]}"; do
  echo "$image:$tag${arch:+-$arch}"
done
