#!/usr/bin/env bash
# The bgpu the engine is pinned to (native/shared/Cargo.toml, `rev = "..."`) is a commit of
# Bloom-Engine/bgpu's main: one revision for both of the manifest's bgpu entries, a full commit id,
# and an ancestor of main there, so a commit of a branch that may be deleted cannot be pinned.
#
# Exit 0 when it is, 1 when it is not, and 2 with "KIT PROVED NOTHING: <why>" when it could not
# be asked (no network).
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
manifest="$root/native/shared/Cargo.toml"
url="https://github.com/Bloom-Engine/bgpu"

entries="$(grep -E '^bgpu = \{' "$manifest")"
count="$(printf '%s\n' "$entries" | grep -c .)"
revs="$(printf '%s\n' "$entries" | sed -nE "s|.*git = \"$url\".*rev = \"([0-9a-f]+)\".*|\1|p" | sort -u)"
if [ "$count" -ne 2 ] || [ "$(printf '%s\n' "$revs" | grep -c .)" -ne 1 ]; then
  echo "native/shared/Cargo.toml: expected two bgpu entries on one rev of $url, found:"
  printf '%s\n' "$entries"
  exit 1
fi
rev="$revs"
if [ "${#rev}" -ne 40 ]; then
  echo "native/shared/Cargo.toml pins bgpu to \"$rev\": a full 40-character commit id is required"
  exit 1
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
git init -q --bare "$work/bgpu.git"
if ! git -C "$work/bgpu.git" fetch -q --filter=tree:0 "$url" main 2> "$work/fetch.err"; then
  sed 's/^/    /' "$work/fetch.err" | head -5
  echo "KIT PROVED NOTHING: $url could not be fetched"
  exit 2
fi
main="$(git -C "$work/bgpu.git" rev-parse FETCH_HEAD)"
if git -C "$work/bgpu.git" merge-base --is-ancestor "$rev" "$main" 2> /dev/null; then
  echo "bgpu rev $rev is on Bloom-Engine/bgpu main (main is $main)"
else
  echo "bgpu rev $rev is not a commit of Bloom-Engine/bgpu main (main is $main)"
  exit 1
fi
