#!/usr/bin/env bash
# The golden tests in headless Chrome, on wgpu's WebGPU and on Bloom's own (--features webgpu-backend), compared
# frame for frame on the same browser and GPU. One command, one log, one folder of frames, one line in result.txt:
#
#     tools/web_goldens_kit.sh [folder]        (default target/web-goldens-kit)
#
# Exit 0: every test that passes on wgpu passes on Bloom's backend and every frame matches (bit for bit, or differs
# only where two wgpu runs also differ). Exit 1: it ran, with failures (listed). Exit 2: it proved nothing (no
# browser with WebGPU and JSPI, a build failed, no frames).
set -uo pipefail
cd "$(dirname "$0")/.."
out="${1:-target/web-goldens-kit}"
rm -rf "$out" && mkdir -p "$out"
log="$out/kit.log"
exec > >(tee "$log") 2>&1

nothing() {
  echo "KIT PROVED NOTHING: $1" | tee "$out/result.txt"
  exit 2
}

echo "== building the tests for wgpu and for Bloom's WebGPU backend"
# wgpu by name: the web's default is Bloom's WebGPU, so a build without the feature would compare that
# backend with itself. web_goldens.py says which backend it built; the reference must be wgpu.
python3 tools/web_goldens.py build wgpu --features wgpu-backend | tee "$out/build-wgpu.log"
[ "${PIPESTATUS[0]}" = 0 ] || nothing "the wgpu build failed"
grep -qE "MB, wgpu$" "$out/build-wgpu.log" || nothing "the reference build is not wgpu's WebGPU (see build-wgpu.log)"
python3 tools/web_goldens.py build native --features webgpu-backend | tee "$out/build-native.log"
[ "${PIPESTATUS[0]}" = 0 ] || nothing "the webgpu-backend build failed"
grep -q "MB, Bloom's own WebGPU backend$" "$out/build-native.log" || nothing "the native build is not Bloom's WebGPU (see build-native.log)"

for run in "wgpu wgpu" "wgpu wgpu-again" "native native"; do
  set -- $run
  echo "== running $2 ($1's build)"
  # web_goldens.py writes the frames to <folder>/<name>: a second wgpu run goes to its own folder.
  python3 tools/web_goldens.py run "$1" "$out/$2.tmp" | tee "$out/$2.log"
  mv "$out/$2.tmp/$1" "$out/$2" && rmdir "$out/$2.tmp"
  grep -q "^golden adapter: " "$out/$2.log" || nothing "the $2 run found no browser with WebGPU and JSPI"
  grep -q "^test result: " "$out/$2.log" || nothing "the $2 run printed no result line"
  [ -n "$(ls "$out/$2"/*.png 2>/dev/null)" ] || nothing "the $2 run wrote no frames"
done

echo "== the tests' results: wgpu's against Bloom's backend"
python3 - "$out" <<'EOF' | tee "$out/tests.txt"
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
tests = lambda name: json.loads((out / name / "result.json").read_text())["tests"]
ok = lambda name: {t for t, r in tests(name).items() if r["ok"]}
wgpu, again, native = ok("wgpu"), ok("wgpu-again"), ok("native")
# Tests only Bloom's backend has (its own error text): they must pass there.
for t in sorted(set(tests("native")) - set(tests("wgpu")) - native):
    print(f"  FAILS ON BLOOM'S BACKEND (a test of its own)  {t}")
for t in sorted(wgpu & again - native):
    print(f"  FAILS ON BLOOM'S BACKEND  {t}")
for t in sorted((wgpu ^ again) - native):
    print(f"  flaky on wgpu, fails on Bloom's backend  {t}")
for t in sorted(native - wgpu - again):
    print(f"  passes only on Bloom's backend  {t}")
print(f"tests: {len(wgpu)} pass on wgpu, {len(native)} on Bloom's backend, {len(wgpu & again - native)} pass twice on wgpu and fail on Bloom's")
EOF

echo "== the frames: wgpu's against Bloom's backend, a second wgpu run as noise"
python3 tools/compare_frames.py "$out/wgpu" "$out/native" --noise "$out/wgpu-again" | tee "$out/frames.txt"
frames=${PIPESTATUS[0]}

summary="$(tail -1 "$out/tests.txt"); frames: $(head -1 "$out/frames.txt")"
if grep -q "FAILS ON BLOOM'S BACKEND" "$out/tests.txt" || [ "$frames" -ne 0 ]; then
  echo "FAILED: $summary" | tee "$out/result.txt"
  exit 1
fi
echo "PASSED: $summary" | tee "$out/result.txt"
