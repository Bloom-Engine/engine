#!/usr/bin/env bash
# RFC 0004 step 4a's proof: one folder of recorded shader requests, cooked by the old cooker (the
# ignored test `<backend>::cooked::tests::pack_requests` at 64e47b40, the last commit before
# gpu::cook; COOK_PROOF_BASE=<commit> names another) in a worktree, and by this checkout's
# `bloom-cook shaders`, gives the same pack (tools/pack_compare.py). Run from the repository's root:
#
#   tools/cook_proof.sh vulkan|metal <requests-folder> <out-folder>
#
# The request folder: any run of the engine with BLOOM_COOK_RECORD=<folder>, on the backend cooked
# for. For example, on a Mac, in native/shared:
#   Metal:  BLOOM_COOK_RECORD=<folder> cargo test --release --test golden_render -- golden_shapes_2d
#   Vulkan: BLOOM_COOK_RECORD=<folder> cargo test --release --features vulkan-backend --test golden_render -- golden_shapes_2d
# Vulkan needs spirv-val on PATH; Metal Xcode's toolchain. Windows: tools/cook_proof.ps1.
#
# Metal's cooker version is a hash of metal/cooked.rs, which step 4a changes (the offline step moved
# out of its tests), so Metal's packs differ in that version and so in every key; the script then
# says whether that is all. Exit: pack_compare's (0 the same bytes, 3 only the cooker's version and
# the keys differ, 1 anything else).
set -euo pipefail
backend="${1:?vulkan or metal}"
requests="$(cd "${2:?a folder of .request files}" && pwd)"
out="${3:?a folder for the packs}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
root="$(pwd)"
case "$backend" in
  vulkan) test_features="--features vulkan-backend"; test_path="vulkan::cooked::tests::pack_requests"; cook_features="--features shader-cook" ;;
  metal) test_features=""; test_path="metal::cooked::tests::pack_requests"; cook_features="" ;;
  *) echo "cook_proof: vulkan or metal (Direct3D 12: tools/cook_proof.ps1)" >&2; exit 2 ;;
esac
base="${COOK_PROOF_BASE:-64e47b40aa0bcb462248c165010ae95ccc269578}"
main="$out/base-worktree"
# A shallow CI checkout has only its own commit: fetch the base by its full hash (a shallow
# fetch takes no abbreviation).
git cat-file -e "$base^{commit}" 2>/dev/null || git fetch -q --depth 1 origin "$base"
[ -d "$main" ] && git worktree remove --force "$main"
git worktree add -q --detach "$main" "$base"
trap 'git -C "$root" worktree remove --force "$main"' EXIT
echo "== the old cooker's ignored test, at $base"
( cd "$main/native/bgpu" && BLOOM_COOK_REQUESTS="$requests" BLOOM_COOK_PACK="$out/base.pack" BLOOM_COOK_ABOUT="cook proof" \
    cargo test --release $test_features --lib "$test_path" -- --ignored --nocapture )
echo "== this checkout's bloom-cook shaders"
cargo run --release --manifest-path tools/bloom-cook/Cargo.toml $cook_features -- \
  shaders --target "$backend" --requests "$requests" --out "$out/bloom-cook.pack" --about "cook proof"
python3 tools/pack_compare.py "$out/base.pack" "$out/bloom-cook.pack"
