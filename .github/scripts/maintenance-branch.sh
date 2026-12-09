#!/usr/bin/env bash
# Print "<folder> <tag>" when GITHUB_REF_NAME is a maintenance branch tag/<folder>/<tag>,
# nothing otherwise. The only place that parses maintenance branch names.
set -euo pipefail

ref="${GITHUB_REF_NAME:?GITHUB_REF_NAME required}"

if [[ "$ref" =~ ^tag/([^/]+)/([^/]+)$ ]]; then
  echo "${BASH_REMATCH[1]} ${BASH_REMATCH[2]}"
elif [[ "$ref" == tag/* ]]; then
  echo "::error::branch '$ref' must be named tag/<folder>/<TAG>" >&2
  exit 1
fi
