#!/usr/bin/env bash
# The Android golden kit (tools/android_goldens.py) on an x86_64 emulator: the golden tests on Bloom's Vulkan,
# each against its stored picture (the gate in native/shared/tests/golden_render.rs, the same for every backend;
# issue 402 took out the second run on wgpu). Writes android-results/ and one line to android-results/result.txt
# and, in CI, to the job summary.
#
# Exit 0: it ran (tests that fail by their pictures do not gate: the line says how many), or the emulator has no
# Vulkan 1.1 and the kit's log holds Bloom's "below the minimum" sentence.
# Exit 2: KIT PROVED NOTHING (no emulator; no adapter and no such sentence; nothing drawn).
set -uo pipefail
cd "$(dirname "$0")/../.."
mkdir -p android-results
summary() {
  echo "$1" | tee android-results/result.txt
  [ -n "${GITHUB_STEP_SUMMARY:-}" ] && printf '### Android x86_64 emulator, golden kit\n\n%s\n' "$1" >> "$GITHUB_STEP_SUMMARY"
  return 0
}

adb shell getprop ro.product.model || true
adb shell getprop ro.build.version.release || true
# What Vulkan the emulator offers, if any: the reason a run proves nothing is usually here.
adb shell cmd gpu vkjson 2>/dev/null | head -c 600 || true
echo

status=0
python3 tools/android_goldens.py x86_64 || status=$?
vulkan="$(cat android-results/x86_64-vulkan/result.txt 2>/dev/null || echo 'KIT PROVED NOTHING: no result.txt')"
if [ "$status" -ge 2 ]; then
  # No adapter: the emulator is below Vulkan 1.1 (or has no Vulkan). Then the device must say so in Bloom's
  # sentence (bloom_shared::minimum), which is what a player of such a phone sees: a pass of its own kind.
  log=android-results/x86_64-vulkan/kit.log
  said="$(grep -m1 -o "This device is below Bloom's minimum (Vulkan 1.1 with a swapchain[^\"]*" "$log" 2>/dev/null | head -c 400)"
  if [ -n "$said" ]; then
    grep -m3 "below 1.1: not used" "$log" || true
    summary "Bloom's Vulkan: below the minimum, and it says so: $said"
    exit 0
  fi
  summary "Bloom's Vulkan: $vulkan (and no \"below Bloom's minimum\" sentence in its log)"
  exit 2
fi
summary "Bloom's Vulkan: $vulkan"
