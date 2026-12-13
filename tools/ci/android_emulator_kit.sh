#!/usr/bin/env bash
# The Android golden kit (tools/android_goldens.py) on an x86_64 emulator, Bloom's Vulkan and wgpu's, and their
# frames against each other. Writes android-results/ and one line to android-results/result.txt and, in CI, to
# the job summary.
#
# Exit 0: both ran and the comparison is written (a finding on Bloom's backend does not gate: the line says it).
# Exit 2: KIT PROVED NOTHING (no emulator, no Vulkan on it, nothing drawn).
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
  summary "Bloom's Vulkan: $vulkan"
  exit 2
fi
python3 tools/android_goldens.py x86_64 --wgpu || true
reference="$(cat android-results/x86_64-wgpu/result.txt 2>/dev/null || echo 'KIT PROVED NOTHING: no result.txt')"
frames="no comparison"
if [ -d android-results/x86_64-wgpu/frames ] && [ -d android-results/x86_64-vulkan/frames ]; then
  python3 tools/compare_frames.py android-results/x86_64-wgpu/frames android-results/x86_64-vulkan/frames \
    > android-results/frames.txt 2>&1 || true
  frames="$(head -1 android-results/frames.txt)"
fi
summary "Bloom's Vulkan: $vulkan | wgpu: $reference | frames, wgpu against Bloom's: $frames"
