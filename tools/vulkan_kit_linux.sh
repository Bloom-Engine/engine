#!/usr/bin/env bash
# Bloom's Vulkan on a Linux PC with a real GPU: the gate of Linux's default backend (one run on any real Linux
# GPU), and the first answer from a real GPU on the lavapipe shading crash. By hand on any such PC; the
# workflow vulkan-kit-linux (optional) runs it on a self-hosted runner.
#
#     tools/vulkan_kit_linux.sh [folder]          (default target/vulkan-kit-linux)
#
# Needs: Rust, a Vulkan driver for the GPU, and Khronos' validation layer (Debian/Ubuntu:
# vulkan-validationlayers; Fedora: vulkan-validation-layers; Arch: vulkan-validation-layers). Headless:
# nothing opens a window.
#
# What it runs, each with the validation layer on, which must say it is on and stay silent:
#   a. the golden suite on Bloom's Vulkan, ray queries required (a ray test that would skip fails), frames
#      written; every failure is listed, there is no list of expected ones on a real GPU
#   b. tests/ray_query_trace.rs: one ray against a known triangle, one past it
#   c. the three visibility buffer binaries, without the lavapipe lists: each must reach its result and pass
#   d. the golden suite on wgpu, frames written, and the two backends' frames compared (does not gate)
#
# One log a step, frames-vulkan/ and frames-wgpu/, and result.txt with one line. Exit 0: all of a-c passed.
# 1: it ran, with failures (listed). 2: KIT PROVED NOTHING (not Linux, no GPU, no validation layer, a build
# failed, a step printed no result).
set -uo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
out="${1:-target/vulkan-kit-linux}"
case "$out" in /*) ;; *) out="$root/$out" ;; esac
rm -rf "$out" && mkdir -p "$out"
exec > >(tee "$out/kit.log") 2>&1

nothing() {
  echo "KIT PROVED NOTHING: $1" | tee "$out/result.txt"
  exit 2
}
failures=()
fail() { failures+=("$1"); echo "FAILED: $1"; }

[ "$(uname -s)" = Linux ] || nothing "this kit is for Linux; this is $(uname -s)"
command -v cargo >/dev/null || nothing "no cargo"
echo "== the machine"
uname -srm
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
if command -v vulkaninfo >/dev/null; then
  vulkaninfo --summary 2>/dev/null | grep -E "deviceName|deviceType|apiVersion|driverName|driverInfo" | head -12
  vulkaninfo --summary 2>/dev/null | grep -q VK_LAYER_KHRONOS_validation \
    || nothing "Khronos' validation layer is not installed (package vulkan-validationlayers or alike)"
else
  echo "(no vulkaninfo: the validation layer is checked by the first step's own line)"
fi

shared="$root/native/shared"
export WGPU_VALIDATION=1 BLOOM_VULKAN_INFO=1 BLOOM_REQUIRE_RAY_QUERY=1

# The output of one test binary, from cargo's "Running tests/<name>.rs" line to the next.
section() {
  awk -v want="tests/$2.rs" '/^ *Running / { on = index($0, want) > 0 } on' "$1"
}
# What every step's log must show: the layer on, a real GPU, no message from the layer.
checked() {
  local log=$1 what=$2
  grep -q "bloom vulkan: validation layer on" "$log" || nothing "$what ran without the validation layer"
  if grep -qE "golden adapter: .*\(Vulkan, Cpu\)" "$log"; then
    nothing "$what ran on a software Vulkan (Cpu): this kit is for a real GPU"
  fi
  # Bloom's own summary of the naga messages it hides (core.rs, wgpu issue 7696) is not the
  # layer speaking: that one line, and only it, is left out. Any other message still fails.
  local spoke
  spoke=$(grep "gpu validation:" "$log" | grep -vE "$naga_summary" || true)
  if [ -n "$spoke" ]; then
    fail "$what: the validation layer spoke ($(printf '%s\n' "$spoke" | wc -l | tr -d ' ') lines, first: $(printf '%s\n' "$spoke" | head -1 | cut -c1-200))"
  fi
}
# native/shared/src/gpu/vulkan/native/core.rs, `impl Drop for Loaded`.
naga_summary='gpu validation: [0-9]+ messages of VUID-StandaloneSpirv-None-10684 were not shown \(naga, wgpu issue 7696\)$'

echo "== a. the golden suite on Bloom's Vulkan, ray queries required"
( cd "$shared" && BLOOM_FRAME_DUMP_DIR="$out/frames-vulkan" cargo test --release --features vulkan-backend \
    --test golden_render --no-fail-fast -- --test-threads=2 ) > "$out/a-golden-vulkan.log" 2>&1
golden_status=$?
grep -q "^test result: " "$out/a-golden-vulkan.log" || { tail -40 "$out/a-golden-vulkan.log"; nothing "the golden suite on Bloom's Vulkan printed no result (build failure?)"; }
grep -m1 "golden adapter: " "$out/a-golden-vulkan.log"
checked "$out/a-golden-vulkan.log" "the golden suite on Bloom's Vulkan"
grep "^test result: " "$out/a-golden-vulkan.log"
while read -r name; do fail "golden on Bloom's Vulkan: $name"; done \
  < <(sed -nE 's/^test (.*) \.\.\. FAILED$/\1/p' "$out/a-golden-vulkan.log")
# A suite that died part way names no failed test: its exit code is the only sign.
if [ "$golden_status" -ne 0 ] && ! grep -q '\.\.\. FAILED$' "$out/a-golden-vulkan.log"; then
  fail "golden on Bloom's Vulkan: cargo exited $golden_status with no failed test named (a crash? $(grep -m1 -E 'signal:|panicked|^error' "$out/a-golden-vulkan.log" | cut -c1-160))"
fi
if grep -q "^skip: no GPU adapter" "$out/a-golden-vulkan.log"; then
  nothing "the golden suite found no GPU adapter on Bloom's Vulkan"
fi

echo "== b. a ray against a known triangle on Bloom's Vulkan"
( cd "$shared" && cargo test --release --features vulkan-backend --test ray_query_trace -- --nocapture ) \
  > "$out/b-ray-query-trace.log" 2>&1
grep -q "^test result: " "$out/b-ray-query-trace.log" || { tail -40 "$out/b-ray-query-trace.log"; nothing "ray_query_trace printed no result"; }
checked "$out/b-ray-query-trace.log" "ray_query_trace"
grep -m1 "ray query trace: " "$out/b-ray-query-trace.log" || true
grep -q "^test result: ok" "$out/b-ray-query-trace.log" || fail "ray_query_trace failed"

echo "== c. the visibility buffer binaries on Bloom's Vulkan, no lists"
( cd "$shared" && cargo test --release --features vulkan-backend --no-fail-fast \
    --test visibility_buffer_runtime --test visibility_buffer_parity --test visibility_buffer_shading_runtime \
    -- --nocapture ) > "$out/c-visibility.log" 2>&1
checked "$out/c-visibility.log" "the visibility tests"
for name in visibility_buffer_runtime visibility_buffer_parity visibility_buffer_shading_runtime; do
  part="$(section "$out/c-visibility.log" "$name")"
  if [ -z "$part" ]; then
    nothing "tests/$name.rs did not run (build failure?)"
  fi
  echo "$part" | grep -E "^test .* (ok|FAILED)$|FATAL|^skip:|visibility raster:" | head -8
  if echo "$part" | grep -q "^skip:"; then
    fail "tests/$name.rs skipped on a real GPU: $(echo "$part" | grep -m1 '^skip:')"
  elif echo "$part" | grep -q "FATAL"; then
    fail "tests/$name.rs crashed: $(echo "$part" | grep -m1 FATAL)"
  elif ! echo "$part" | grep -q "^test result: ok"; then
    fail "tests/$name.rs did not pass"
  fi
done

echo "== d. the golden suite on wgpu, and the frames of both (evidence, does not gate)"
( cd "$shared" && WGPU_BACKEND=vulkan BLOOM_FRAME_DUMP_DIR="$out/frames-wgpu" cargo test --release \
    --features wgpu-backend --test golden_render --no-fail-fast -- --test-threads=2 ) > "$out/d-golden-wgpu.log" 2>&1
grep "^test result: " "$out/d-golden-wgpu.log" || echo "(wgpu's golden run printed no result)"
frames="no comparison"
if python3 -c "import numpy, PIL" 2>/dev/null; then
  python3 "$root/tools/compare_frames.py" "$out/frames-wgpu" "$out/frames-vulkan" > "$out/d-frames.txt" 2>&1 || true
  frames="$(head -1 "$out/d-frames.txt")"
  echo "$frames"
else
  echo "(numpy and Pillow are not installed: no frame comparison)"
fi

# The suite's own result line is its last: tests that run the same binary as a child process print the
# child's line first ("1 passed; ... 105 filtered out").
summary="golden $(grep '^test result: ' "$out/a-golden-vulkan.log" | tail -1 | sed 's/^test result: //;s/; finished.*//'); frames against wgpu: $frames"
if [ "${#failures[@]}" -gt 0 ]; then
  printf '  %s\n' "${failures[@]}"
  echo "FAILED (${#failures[@]}): ${failures[0]}; $summary" | tee "$out/result.txt"
  exit 1
fi
echo "PASSED: $summary" | tee "$out/result.txt"
