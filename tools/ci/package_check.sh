#!/usr/bin/env bash
# The npm package as a game gets it: `npm pack`, unpack, and have Cargo read every platform
# crate's manifest from the unpacked tree (`cargo metadata --locked`), as a build of that crate
# would before compiling anything. A path the package does not ship (a `[patch]` path, a path
# dependency) fails here as it would for every game that installs the package.
#
# Exit 0 when every shipped platform crate's manifest resolves, 1 when one does not, and 2 with
# "KIT PROVED NOTHING: <why>" when nothing could be checked.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

( cd "$root" && npm pack --silent --pack-destination "$work" >/dev/null )
tarball="$(ls "$work"/*.tgz 2>/dev/null | head -1)"
if [ -z "$tarball" ]; then
  echo "KIT PROVED NOTHING: npm pack made no tarball"
  exit 2
fi
tar -xzf "$tarball" -C "$work"
pkg="$work/package"
echo "package: $(basename "$tarball"), $(find "$pkg" -type f | wc -l | tr -d ' ') files"
# bgpu is not in the package: every platform crate gets it from its repository, at the commit
# native/shared/Cargo.toml pins (Cargo fetches it; `cargo metadata --locked` below does too).
if [ -e "$pkg/native/bgpu" ]; then
  echo "FAILED: the package ships native/bgpu, which the platform crates no longer read"
  exit 1
fi

checked=0
failed=()
for crate in linux windows android web macos ios tvos visionos watchos; do
  manifest="$pkg/native/$crate/Cargo.toml"
  if [ ! -f "$manifest" ]; then
    echo "not shipped: native/$crate"
    continue
  fi
  checked=$((checked + 1))
  if (cd "$pkg/native/$crate" && cargo metadata --format-version 1 --locked >/dev/null 2>"$work/$crate.err"); then
    echo "ok: native/$crate"
  else
    echo "FAILED: native/$crate"
    sed 's/^/    /' "$work/$crate.err" | head -20
    failed+=("$crate")
  fi
done

if [ "$checked" -eq 0 ]; then
  echo "KIT PROVED NOTHING: the package ships no platform crate"
  exit 2
fi
if [ "${#failed[@]}" -gt 0 ]; then
  echo "${#failed[@]} of $checked platform crates do not resolve from the package: ${failed[*]}"
  exit 1
fi
echo "all $checked platform crates resolve from the package"
