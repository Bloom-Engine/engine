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

# The web build's step after wasm-pack (native/web/build.sh): from the package, on a stand-in for
# wasm-pack's script with Bloom's own WebGPU backend, it must find bgpu's bloom_gpu.js (issue #543).
if [ -f "$pkg/native/web/Cargo.toml" ]; then
  web="$work/web-pkg"
  mkdir -p "$web"
  printf 'import * as import1 from "bloom_gpu";\nconst imports = { "bloom_gpu": import1 };\n' > "$web/bloom_web.js"
  if python3 "$pkg/native/web/use_bloom_gpu.py" "$web" >"$work/web.out" 2>&1 && [ -f "$web/bloom_gpu.js" ]; then
    echo "ok: the web build's use_bloom_gpu.py"
  else
    echo "FAILED: the web build's use_bloom_gpu.py"
    sed 's/^/    /' "$work/web.out" | head -20
    failed+=("web build (use_bloom_gpu.py)")
  fi
fi

if [ "$checked" -eq 0 ]; then
  echo "KIT PROVED NOTHING: the package ships no platform crate"
  exit 2
fi
if [ "${#failed[@]}" -gt 0 ]; then
  echo "from the package, ${#failed[@]} failed (of $checked platform crates and the web build step): ${failed[*]}"
  exit 1
fi
echo "all $checked platform crates resolve from the package"
