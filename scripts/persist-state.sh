#!/usr/bin/env bash
set -euo pipefail

state_file="${1:-state.json}"
blob_sha="$(git hash-object -w --path "$state_file" "$state_file")"
tree_sha="$(printf '100644 blob %s\tstate.json\n' "$blob_sha" | git mktree)"
commit_sha="$(printf 'LottoMinute checkpoint %s\n' "$(date -u +%FT%TZ)" | git commit-tree "$tree_sha")"
git push --force origin "$commit_sha:refs/heads/runtime-state"

