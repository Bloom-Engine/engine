#!/usr/bin/env bash
# bgpu's conformance kit (docs/rfc/0004-bgpu.md, section 5): bgpu's own tests on one backend and
# device, built from this crate alone (its own lock, no engine crate), each test held to the lines
# it prints when it has really run.
#
#   native/bgpu/ci/kit.sh <target> [out]
#
# Targets:
#   lavapipe-linux    Bloom's Vulkan on Mesa's lavapipe, validation layer on (Linux)
#   lavapipe-windows  the same on Windows (VK_DRIVER_FILES naming lavapipe's ICD)
#   warp              Bloom's Direct3D 12 on WARP, Windows' software adapter
#   metal             Bloom's Metal on the Mac's default device
#
# BGPU_REQUIRE_RAY_QUERY=1 in the environment (lavapipe sets it itself): a test that skips for want
# of ray queries is nothing proved. For a real GPU; a CI runner's virtual Mac has none.
#
# Exit status: 0 every row passed; 1 a test failed; 2 "KIT PROVED NOTHING: <why>", when a row did
# not run what it must (no device, no validation layer, a test that skipped). On a macOS CI runner,
# which always has a Metal device, no device is a failure (1), not nothing proved.
# Logs go to out (default native/bgpu/target/kit/<target>); results.txt there sums them up.
set -u

target="${1:-}"
here="$(cd "$(dirname "$0")/.." && pwd)"
out="${2:-$here/target/kit/$target}"
case "$target" in
  lavapipe-linux | lavapipe-windows | warp | metal) ;;
  *)
    echo "usage: native/bgpu/ci/kit.sh lavapipe-linux|lavapipe-windows|warp|metal [out]" >&2
    exit 2
    ;;
esac
mkdir -p "$out"
cd "$here" || exit 2
: > "$out/results.txt"

say() { echo "$*" | tee -a "$out/results.txt"; }
nothing() {
  say "KIT PROVED NOTHING: $*"
  exit 2
}
failed() {
  say "FAILED: $*"
  exit 1
}
# need <log> <pattern> <what>: the log has a line matching the pattern, or the row proved nothing.
need() {
  grep -qE "$2" "$out/$1" || nothing "$3 (no line '$2' in $1)"
}
# quiet <log>: on Vulkan, the validation layer was on and said nothing.
quiet() {
  case "$target" in
    lavapipe-*)
      need "$1" "bloom vulkan: validation layer on" "$1 ran without the validation layer"
      if grep "gpu validation:" "$out/$1" | grep -v "were not shown"; then
        failed "the validation layer spoke in $1 (above)"
      fi
      ;;
  esac
}
# row <log> <title> <command...>: runs a cargo command into the log; on a failure, its telling lines.
row() {
  local log="$1" title="$2"
  shift 2
  echo "== $title"
  if ! "$@" > "$out/$log" 2>&1; then
    # "process didn't exit successfully": cargo's line for a test program that died (its exit code
    # or signal, as an access violation on Windows), which no test line reports.
    grep -E "panicked|FAILED|failed|error(\[|:)|^golden|KIT PROVED|skip:|fatal runtime|process didn't exit successfully" \
      "$out/$log" | cut -c1-400 | head -40
    # The last test line of the last test program cargo started: with one thread (Metal's library
    # row), the test that aborted the run. "test result:" is not one, and an earlier program's
    # tests are not this one's (cargo's "Running" line, coloured or not, starts a program).
    echo "last begun: $(awk '/(^|m) +Running/{last=""} /^test /&&!/^test result/{last=$0} END{print (last==""?"no test line in the last test program":last)}' \
      "$out/$log" | cut -c1-200)"
    failed "$title (log: $log)"
  fi
  grep -E "^test result" "$out/$log" | tail -3
}

# On Windows, Git's bash has /usr/bin/link (coreutils) before MSVC's link.exe, and rustc then
# links with the wrong program ("/usr/bin/link: extra operand"). Where a Visual Studio environment
# is set up (VCToolsInstallDir, as ilammy/msvc-dev-cmd sets it), MSVC's bin folder goes first, and
# the kit stops if `link` is still not MSVC's. Without that environment rustc finds MSVC by itself.
case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*)
    if [ -n "${VCToolsInstallDir:-}" ]; then
      msvc_bin="$(cygpath -u "${VCToolsInstallDir}bin/HostX64/x64")"
      export PATH="$msvc_bin:$PATH"
      case "$(command -v link)" in
        "$msvc_bin/link" | "$msvc_bin/link.exe") echo "link: $msvc_bin/link" ;;
        *) failed "MSVC link.exe is not first on PATH (found $(command -v link))" ;;
      esac
    fi
    ;;
esac

export BGPU_TESTS_REQUIRED=1 BGPU_INFO=1
# Spelled ${features[@]+...} where used: macOS's bash 3.2 calls an empty array unbound under set -u.
features=()
case "$target" in
  lavapipe-*)
    features=(--features vulkan-backend)
    export BGPU_BACKEND=vulkan BGPU_VALIDATION=1 BGPU_DEBUG=1 BGPU_REQUIRE_RAY_QUERY=1
    command -v vulkaninfo > /dev/null 2>&1 || nothing "vulkaninfo is not installed, so the device is unknown"
    vulkaninfo --summary > "$out/vulkaninfo.txt" 2>&1
    grep -E "deviceName|apiVersion|driverInfo" "$out/vulkaninfo.txt" | head -6
    grep -q "llvmpipe" "$out/vulkaninfo.txt" || nothing "lavapipe (llvmpipe) is not the Vulkan device"
    grep -q "VK_LAYER_KHRONOS_validation" "$out/vulkaninfo.txt" || nothing "the validation layer is not installed"
    ;;
  warp)
    case "$(uname -s)" in
      MINGW* | MSYS* | CYGWIN*) ;;
      *) nothing "WARP is Windows' own; this is $(uname -s)" ;;
    esac
    ;;
  metal)
    [ "$(uname -s)" = Darwin ] || nothing "Metal is Apple's; this is $(uname -s)"
    # What Metal itself gives, before any of bgpu's code runs.
    cat > "$out/device.swift" << 'SWIFT'
import Metal
if let device = MTLCreateSystemDefaultDevice() {
    print("MTLCreateSystemDefaultDevice: \(device.name)")
} else {
    print("MTLCreateSystemDefaultDevice: nil")
}
SWIFT
    if ! xcrun swift "$out/device.swift" > "$out/device.txt" 2>&1; then
      echo "MTLCreateSystemDefaultDevice: could not ask (swift failed: $(head -1 "$out/device.txt"))" > "$out/device.txt"
    fi
    say "$(cat "$out/device.txt")"
    if grep -q ": nil$" "$out/device.txt"; then
      [ -n "${CI:-}" ] && failed "no Metal device on a macOS CI runner"
      nothing "no Metal device"
    fi
    ;;
esac

# 1. The library's tests, all of them (the vocabulary's and the checks' with the GPU tests): every
# GPU test prints its "ok" lines at its end, and each of those lines is required here. Only a
# test its backend does not compile is not asked for: `destroy_tests` (not on Direct3D 12) and
# `depth_format_tests` (Vulkan's own). On Vulkan the backend's test rig runs in the same suite,
# with BGPU_VULKAN_RIG_REQUIRED=1, and its two named tests must pass.
lines=("^integer clears: ok$" "^mapping: map_async to write: ok$" "^mapping: mapped when made, gpu memory: ok$"
  "^error scopes: carried to a worker: ok$" "^error scopes: misuse: ok$" "^resolve: ok$" "^automatic layout: ok$"
  "^stencil: ok$" "^stencil d32s8: ok$" "^occlusion: ok$" "^blend constant: ok$" "^blend constant: set: ok$"
  "^read-only depth: ok$" "^read-only depth: unsaid stencil: ok$" "^read-only depth: writes refused: ok$"
  "^owned passes: ok$" "^owned passes: layer error: ok$" "^validation full: ok$" "^validation unbuilt: ok$"
  "^validation features: ok$" "^every format: ok$" "^texture limits: ok$" "^texture data: ok$" "^refused depth: ok$"
  "^uncaught: ok$" "^invalid copy: ok$" "^timestamps refused: ok$" "^aspect copies: ok$" "^device destroy: ok$")
case "$target" in
  warp) ;;
  *) lines+=("^destroy refused: ok$") ;;
esac
case "$target" in
  lavapipe-*)
    lines+=("^depth24: ok$" "^depth24: stencil copy: ok$")
    export BGPU_VULKAN_RIG_REQUIRED=1
    ;;
esac
# On Metal one test at a time: an Objective-C exception thrown inside a test aborts the whole
# process ("Rust cannot catch foreign exceptions") with no test named, and one thread makes the
# last "test <name> ..." line the test that threw. That line is shown on a failure.
threads=()
[ "$target" = metal ] && threads=(--test-threads=1)
row library.log "bgpu's library tests on $target" \
  cargo test --release --locked ${features[@]+"${features[@]}"} --lib -- --nocapture ${threads[@]+"${threads[@]}"}
for line in "${lines[@]}"; do
  need library.log "$line" "a library test did not reach its end"
done
case "$target" in
  lavapipe-*)
    for name in pass::tests::a_cached_pass_clears_its_targets \
      pipeline::tests::a_pipeline_draws_with_a_bind_group_into_a_cached_pass; do
      need library.log "^test gpu::vulkan::$name \.\.\. ok" "the rig test $name did not run and pass"
    done
    ;;
esac
# Ray queries required (BGPU_REQUIRE_RAY_QUERY=1: set here on lavapipe, and by the caller on a real
# GPU that has them, as a Mac that is not a CI runner's virtual one): a library test that said its
# device cannot trace rays proved nothing. The API tests fail by themselves with that variable.
rays_required=0
[ "${BGPU_REQUIRE_RAY_QUERY:-}" = 1 ] && rays_required=1
# Not anchored: with --nocapture a skip line can follow "test <name> ... " on the same line.
if [ "$rays_required" = 1 ] && grep -E "skip: .*(cannot trace rays|offers no ray queries)" "$out/library.log"; then
  nothing "a library test skipped for want of ray queries, and BGPU_REQUIRE_RAY_QUERY=1 (above)"
fi
# The layer on, but not silent: the validation and format tests misuse the API on purpose.
case "$target" in
  lavapipe-*) need library.log "bloom vulkan: validation layer on" "the library tests ran without the validation layer" ;;
esac

# Not judged, and to go when the cause is known: on WARP the refit ordering's test program dies of
# an access violation in most runs of row 2, before either of its two tests prints a line. Here it
# runs five more times, before that row: its two tests one at a time, each alone with the debug
# layer asked for (BGPU_VALIDATION=1), both at once with the layer, and both at once without it.
# Each run's exit status and telling lines go to the results; none of them fails the kit.
look() {
  local log="$1" title="$2" status=0
  shift 2
  "$@" > "$out/$log" 2>&1 || status=$?
  say "not judged: $title: exit status $status (log: $log)"
  grep -E "^refit ordering|^skip:|^bloom d3d12:|gpu validation:|panicked|process didn't exit successfully" "$out/$log" |
    sort | uniq -c | cut -c1-400 | head -20 | tee -a "$out/results.txt"
}
if [ "$target" = warp ]; then
  refit=(cargo test --release --locked ${features[@]+"${features[@]}"} --test refit_ordering -- --nocapture)
  look refit-one-thread.log "the refit ordering, one test at a time" "${refit[@]}" --test-threads=1
  look refit-residency-layer.log "the refit ordering with residency sets, alone, debug layer asked for" \
    env BGPU_VALIDATION=1 "${refit[@]}" --exact a_refit_is_ordered_after_the_previous_trace
  look refit-no-residency-layer.log "the refit ordering without residency sets, alone, debug layer asked for" \
    env BGPU_VALIDATION=1 "${refit[@]}" --exact a_refit_is_ordered_after_the_previous_trace_without_residency_sets
  # Both tests at once, as row 2 runs them: with the debug layer asked for, then without it (a
  # second sample of row 2's own case, for a rate).
  look refit-both-layer.log "the refit ordering, both tests at once, debug layer asked for" \
    env BGPU_VALIDATION=1 "${refit[@]}"
  look refit-both.log "the refit ordering, both tests at once" "${refit[@]}"
fi

# 2. The tests of bgpu's API (native/bgpu/tests): the golden pictures, device negotiation, ray
# queries and refits, a second device, indirect draws, the platform upscaler.
row api.log "bgpu's API tests on $target" \
  cargo test --release --locked ${features[@]+"${features[@]}"} --test golden --test device_negotiation --test refit_ordering \
  --test ray_query_trace --test second_device --test indirect_first_instance --test platform_upscaler -- --nocapture
pictures="$(sed -nE 's/^golden: ([0-9]+) pictures$/\1/p' "$out/api.log" | head -1)"
[ -n "$pictures" ] || nothing "the golden pictures did not run"
judged="$(grep -cE "^golden [a-z0-9_]+: (ok|expected failure)" "$out/api.log")"
[ "$judged" = "$pictures" ] || nothing "$judged of $pictures golden pictures were judged"
need api.log "^device negotiation: a limit too far: refused$" "device negotiation did not run"
if [ "$rays_required" = 1 ]; then
  need api.log "^device negotiation: ray queries" "ray queries were not negotiated"
  need api.log "^refit ordering, residency sets" "the refit ordering did not run"
  need api.log "^refit ordering, no residency sets" "the refit ordering without residency sets did not run"
  if grep -E "ray query trace: skipped|skip: .*(cannot trace rays|offers no ray queries)" "$out/api.log"; then
    nothing "an API test skipped for want of ray queries, and BGPU_REQUIRE_RAY_QUERY=1 (above)"
  fi
fi
quiet api.log

# 3. On Linux, a window: an Xlib window on Xvfb, frames drawn and presented through four sizes.
if [ "$target" = lavapipe-linux ]; then
  command -v xvfb-run > /dev/null 2>&1 || nothing "xvfb-run is not installed, so no window was drawn to"
  row window.log "Bloom's Vulkan presenting to an Xlib window on Xvfb" \
    env BGPU_WINDOW_TESTS=1 xvfb-run -a -s "-screen 0 640x480x24" \
    cargo test --release --locked ${features[@]+"${features[@]}"} --test vulkan_surface -- --nocapture
  need window.log "^vulkan_surface: ok$" "the window test did not reach its end"
  quiet window.log
fi

# 4. On a Mac, Bloom's Vulkan compiles (MoltenVK's path: a view's surface gets a CAMetalLayer). No job
# runs it, but a program may choose it, and nothing else compiles it on macOS.
if [ "$target" = metal ]; then
  row vulkan-check.log "Bloom's Vulkan compiles on macOS (cargo check --features vulkan-backend)" \
    cargo check --release --locked --features vulkan-backend --lib --tests
fi

{
  grep -hE "^adapter:|^golden: |^device negotiation: ray|^refit ordering|^ray query trace: [^\[]|^second_device adapter|^platform upscaler limits|^skip:" \
    "$out"/api.log | sort -u
  # -o: with --nocapture a library test's skip line can follow "test <name> ... " on its line.
  grep -ohE "skip: .*" "$out"/library.log | sort -u
} >> "$out/results.txt"
say "kit $target: ok"
