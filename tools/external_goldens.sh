#!/usr/bin/env bash
# The golden suite against an external backend (docs/gpu-interface.md, "An external backend").
#
#   tools/external_goldens.sh [--base vulkan|d3d12] <folder> [cargo test args...]
#
# Builds bloom-shared with `external-backend` (and the base's feature, if one is named), the
# folder as BLOOM_EXTERNAL_BACKEND, and runs `cargo test --release --test golden_render` through
# it. The log goes to $EXTERNAL_GOLDENS_LOG (default target/external-goldens.log at the repository's
# root); the last line says how it went. Nothing from the folder is printed but its path.
#
# Exits 0 when every test passed, 1 when some failed, and 2 with "KIT PROVED NOTHING: <why>" when
# no test ran (a build that stops included: the log has why) or no frame came back.
set -uo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
features="external-backend"
if [ "${1:-}" = "--base" ]; then
  case "${2:-}" in
    vulkan | d3d12) features="external-backend,$2-backend" ;;
    *)
      echo "KIT PROVED NOTHING: --base takes vulkan or d3d12" >&2
      exit 2
      ;;
  esac
  shift 2
fi
if [ $# -lt 1 ]; then
  echo "usage: tools/external_goldens.sh [--base vulkan|d3d12] <folder> [cargo test args...]" >&2
  echo "KIT PROVED NOTHING: no folder named" >&2
  exit 2
fi
folder="$1"
shift
case "$folder" in
  /*) ;;
  *) folder="$PWD/$folder" ;;
esac
if [ ! -f "$folder/mod.rs" ]; then
  echo "KIT PROVED NOTHING: $folder has no mod.rs" >&2
  exit 2
fi
log="${EXTERNAL_GOLDENS_LOG:-$root/target/external-goldens.log}"
mkdir -p "$(dirname "$log")"

echo "external goldens: $folder, features $features"
(
  cd "$root/native/shared" &&
    BLOOM_EXTERNAL_BACKEND="$folder" cargo test --release --features "$features" \
      --test golden_render -- "$@"
) >"$log" 2>&1
status=$?

grep -E "^test result" "$log" || true
if ! grep -qE "^test result: [A-Za-z]+\. [0-9]+ passed" "$log"; then
  if grep -q "^external-backend: " "$log"; then
    grep -m1 "^external-backend: " "$log" >&2
  fi
  echo "KIT PROVED NOTHING: no golden test ran (cargo exited $status; the log: $log)" >&2
  exit 2
fi
passed="$(grep -oE "^test result: [A-Za-z]+\. [0-9]+ passed" "$log" | grep -oE "[0-9]+" | awk '{n += $1} END {print n + 0}')"
failed="$(grep -E "^test result" "$log" | grep -oE "[0-9]+ failed" | grep -oE "[0-9]+" | awk '{n += $1} END {print n + 0}')"
if [ "$passed" -eq 0 ] && [ "$failed" -eq 0 ]; then
  echo "KIT PROVED NOTHING: the golden suite ran no test (a filter that matched nothing?)" >&2
  exit 2
fi
if [ "$passed" -eq 0 ]; then
  echo "KIT PROVED NOTHING: no golden test passed, so no frame came back ($failed failed; the log: $log)" >&2
  exit 2
fi
if [ "$status" -ne 0 ] || [ "$failed" -ne 0 ]; then
  echo "external goldens: $passed passed, $failed failed (the log: $log)"
  exit 1
fi
echo "external goldens: all $passed passed"
exit 0
