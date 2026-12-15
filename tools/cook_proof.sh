#!/usr/bin/env bash
# The cook check (RFC 0004 step 4c; until then it compared against the old cooker, which 4c removed
# after the packs were the same bytes on Vulkan, Direct3D 12 and Metal): one folder of recorded
# shader requests is cooked twice by `bloom-cook shaders`. Every request must cook (bloom-cook fails
# on a refused module) and the two packs must be the same bytes (tools/pack_compare.py): the cooker
# is deterministic, so a pack made on one machine is the pack made on another. Run from the
# repository's root:
#
#   tools/cook_proof.sh vulkan|metal <requests-folder> <out-folder>
#
# The request folder: any run of the engine with BLOOM_COOK_RECORD=<folder>, on the backend cooked
# for. For example, on a Mac, in native/shared:
#   Metal:  BLOOM_COOK_RECORD=<folder> cargo test --release --test golden_render -- golden_shapes_2d
#   Vulkan: BLOOM_COOK_RECORD=<folder> cargo test --release --features vulkan-backend --test golden_render -- golden_shapes_2d
# Vulkan needs spirv-val on PATH; Metal Xcode's toolchain. Windows: tools/cook_proof.ps1.
# Exit: bloom-cook's, else pack_compare's (0 the same bytes).
set -euo pipefail
backend="${1:?vulkan or metal}"
requests="$(cd "${2:?a folder of .request files}" && pwd)"
out="${3:?a folder for the packs}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
case "$backend" in
  vulkan) cook_features="--features shader-cook" ;;
  metal) cook_features="" ;;
  *) echo "cook_proof: vulkan or metal (Direct3D 12: tools/cook_proof.ps1)" >&2; exit 2 ;;
esac
for run in first second; do
  echo "== bloom-cook shaders, the $run time"
  cargo run --release --manifest-path tools/bloom-cook/Cargo.toml $cook_features -- \
    shaders --target "$backend" --requests "$requests" --out "$out/$run.pack" --about "cook check"
done
python3 tools/pack_compare.py "$out/first.pack" "$out/second.pack"
