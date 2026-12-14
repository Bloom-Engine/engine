#!/usr/bin/env bash
# The GPU test kit for a Mac: the library suite and the golden suite on one backend, written to one
# folder. Anyone can run it on any Mac and send the folder back; it says by itself when it proved
# nothing. docs/gpu-interface.md, "Test kits".
#
#   tools/gpu_kit_apple.sh <metal|wgpu> <folder> [--target <triple>]
#
#   metal   Bloom's Metal (the feature metal-native, so it runs where Metal is not the default yet)
#   wgpu    the wgpu backend (wgpu-backend), the reference on the same GPU while wgpu exists
#   --target  a target whose tests run on the Mac itself: aarch64-apple-ios-macabi or
#             x86_64-apple-ios-macabi (Mac Catalyst). Without it, the Mac's own target.
#
# Needs: macOS 13 or later, Xcode's command line tools (xcode-select --install), CMake, Rust stable,
# the repository cloned with --recurse-submodules, and about 15 GB free. Writes into <folder>:
#   kit.log      the machine (system, GPUs, the one Metal picks), the build, both suites
#   frames/      every frame the golden suite captured (tools/compare_frames.py compares two kits)
#   differs/     the golden tests whose frames differ from the repository's, with their pictures
#   result.txt   one line: what the run proved, or "KIT PROVED NOTHING: <why>"
# Exit code: 0 when everything ran, 1 when tests failed (the run still counts), 2 when it proved nothing.
set -u
usage="usage: tools/gpu_kit_apple.sh <metal|wgpu> <folder> [--target <triple>]"
backend="${1:-}"
out="${2:-}"
triple=""
if [ "$#" -eq 4 ] && [ "$3" = "--target" ]; then
  triple="$4"
elif [ "$#" -ne 2 ]; then
  echo "$usage" >&2; exit 2
fi
case "$backend" in
  metal) features="metal-native"; cfg="bloom_metal" ;;
  wgpu) features="wgpu-backend"; cfg="" ;;
  *) echo "$usage" >&2; exit 2 ;;
esac
[ -n "$out" ] || { echo "$usage" >&2; exit 2; }
case "$triple" in
  ""|aarch64-apple-ios-macabi|x86_64-apple-ios-macabi) ;;
  *) echo "--target: only the Mac's own targets run here (aarch64-apple-ios-macabi, x86_64-apple-ios-macabi), not $triple" >&2; exit 2 ;;
esac
root="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
log="$out/kit.log"
: > "$log"
nothing() {
  echo "KIT PROVED NOTHING: $1" | tee -a "$log" > "$out/result.txt"
  exit 2
}

{
  echo "=== gpu kit, backend $backend, target ${triple:-native}, $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "--- system"; sw_vers; uname -m; sysctl -n machdep.cpu.brand_string
  echo "--- engine"; git -C "$root" log --oneline -1; git -C "$root" status --short | head -20
  echo "--- toolchain"; rustc -V; cargo -V; xcrun --show-sdk-version 2>/dev/null
} >> "$log" 2>&1

# Every Metal device, and the one a process gets by default: on a Mac with two GPUs it may be either.
swift_file="$(mktemp -t gpukit).swift"
cat > "$swift_file" <<'SWIFT'
import Metal
for d in MTLCopyAllDevices() {
    print("metal device: \(d.name), argument buffers tier \(d.argumentBuffersSupport.rawValue + 1), unified memory \(d.hasUnifiedMemory), low power \(d.isLowPower), removable \(d.isRemovable)")
}
if let d = MTLCreateSystemDefaultDevice() { print("metal default device: \(d.name)") } else { print("metal default device: none") }
SWIFT
{ echo "--- gpus"; xcrun swift "$swift_file" 2>&1; } >> "$log"
rm -f "$swift_file"
if ! grep -q '^metal default device: ' "$log" || grep -q '^metal default device: none$' "$log"; then
  nothing "no Metal device on this Mac (or Swift is missing: xcode-select --install)"
fi

if [ -n "$triple" ]; then
  # Catalyst's tests run on the Mac only on its own architecture (x86_64 also under Rosetta).
  case "$triple:$(uname -m)" in
    aarch64-*:arm64|x86_64-*:x86_64|x86_64-*:arm64) ;;
    *) nothing "$triple does not run on this Mac ($(uname -m))" ;;
  esac
  rustup target list --installed 2>/dev/null | grep -qx "$triple" \
    || nothing "the Rust target $triple is not installed (rustup target add $triple)"
fi

cd "$root/native/shared" || nothing "no native/shared in $root (clone the repository with --recurse-submodules)"
export CARGO_TARGET_DIR="$root/target/gpu-kit-$backend${triple:+-$triple}"
target_args=()
build_dir="$CARGO_TARGET_DIR/release/build"
if [ -n "$triple" ]; then
  target_args=(--target "$triple")
  build_dir="$CARGO_TARGET_DIR/$triple/release/build"
fi
case "$triple" in
  *-macabi)
    # Jolt has no Mac Catalyst build (bloom-shared's build.rs stops on it): the crate's other
    # default features, without it. The physics tests then have no Jolt.
    target_args+=(--no-default-features)
    features="$features,mp3,hot-reload,models3d,image-extras"
    echo "--- Mac Catalyst: built without the jolt feature (Jolt has no Catalyst build)" >> "$log" ;;
esac
rm -rf target/golden-artifacts "$out/frames" "$out/differs"
mkdir -p "$out/frames"
echo "--- build and suites (cargo test --release --no-fail-fast --features $features ${target_args[*]:-})" >> "$log"
BLOOM_FRAME_DUMP_DIR="$out/frames" cargo test --release --no-fail-fast --features "$features" ${target_args[@]+"${target_args[@]}"} -- --test-threads=2 >> "$log" 2>&1
status=$?

# The golden suite writes what differs into the crate's own target folder, whatever CARGO_TARGET_DIR is.
[ -d target/golden-artifacts ] && mv target/golden-artifacts "$out/differs"

# A build that failed ran no test: say that, not what the missing tests did not print.
if ! grep -q 'Running tests/golden_render.rs' "$log"; then
  first="$(grep -m1 -E '^error(\[|:)' "$log")"
  grep -q '^error: could not compile' "$log" && nothing "the build failed (${first:-see kit.log}); kit.log has the rest"
fi

# Where Jolt came from (bloom-shared's build script says): a prebuilt folder, or the source.
jolt="$(cat "$build_dir"/bloom-shared-*/output 2>/dev/null | grep -m1 '^bloom-shared: Jolt ')"
echo "--- jolt: ${jolt:+${jolt#bloom-shared: }}${jolt:-none (built without the jolt feature)}" >> "$log"

# What the build selected: bloom-shared's build script names Bloom's backend; wgpu has none.
selected="$(cat "$build_dir"/bloom-shared-*/output 2>/dev/null | grep -o 'rustc-cfg=bloom_[a-z]*' | grep -v bloom_native | sort -u | sed 's/rustc-cfg=//' | tr '\n' ' ')"
echo "--- selected backend cfg: ${selected:-none (wgpu)}" >> "$log"
if [ -n "$cfg" ]; then
  [ "${selected% }" = "$cfg" ] || nothing "built for '${selected:-wgpu}', not $cfg"
else
  [ -z "$selected" ] || nothing "built for '$selected', not wgpu"
fi
grep -q '^golden adapter: ' "$log" || nothing "the golden suite found no GPU adapter (no 'golden adapter:' line)"
skipped=$(grep -c '^skip: no GPU adapter' "$log")
[ "$skipped" -eq 0 ] || nothing "$skipped golden tests were skipped for want of a GPU adapter"
# The suite's own result line: the last one before the next suite starts (the first is its adapter probe's).
golden="$(awk '/Running tests\/golden_render.rs/ {on = 1; next} on && /^ +(Running|Doc-tests) / {exit} on && /^test result:/ {last = $0} END {print last}' "$log")"
[ -n "$golden" ] || nothing "the golden suite did not run (no result line: a build error? see kit.log)"
passed=$(echo "$golden" | sed -E 's/.* ([0-9]+) passed.*/\1/')
[ "${passed:-0}" -gt 0 ] || nothing "no golden test passed: $golden"
frames=$(find "$out/frames" -type f | wc -l | tr -d ' ')
[ "$frames" -gt 0 ] || nothing "no frames were captured"

adapter="$(grep -m1 '^golden adapter: ' "$log" | sed 's/^golden adapter: //')"
# Cargo's own list of the suites that failed: a suite that crashed prints no result line, and one with
# its own harness may print none when it passes, so counting result lines says neither.
started=$(grep -cE '^ +(Running|Doc-tests) ' "$log")
failed="$(awk '/^error: [0-9]+ targets? failed:/ {on = 1; next} on && /^ +`/ {gsub(/[ `]/, ""); printf "%s ", $0; next} on {exit}' "$log")"
if [ -n "$failed" ]; then
  suites="$(echo $failed | wc -w | tr -d ' ') of $started suites failed: ${failed% } (kit.log says why)"
else
  suites="none of $started suites failed"
fi
result="backend $backend (${selected:-wgpu})${triple:+ for $triple} on $adapter; golden: $golden; $frames frames; $suites"
echo "$result" | tee -a "$log" > "$out/result.txt"
[ "$status" -eq 0 ] && exit 0 || exit 1
