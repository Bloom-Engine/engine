#!/usr/bin/env bash
# The golden tests in headless Chrome on Bloom's WebGPU backend (the web's default), each against its stored picture
# (native/shared/tests/golden/, through the gate in tests/golden_render.rs that every backend is held to), run twice.
# Until issue 402 (step 2) the kit compared with wgpu's WebGPU instead; there is no second backend now. One command,
# one log, the frames of both runs, one line in result.txt:
#
#     tools/web_goldens_kit.sh [folder]        (default target/web-goldens-kit)
#
# Exit 0: both runs failed exactly the tests native/shared/tests/golden_web_expected.txt lists, as it records them
# (tools/ci/golden_expected.py). Exit 1: it ran, and a run differs from the list (listed). Exit 2: it proved nothing
# (no browser with WebGPU and JSPI, the build failed or is not Bloom's backend, no frames, no result).
# The two runs' frames are compared with each other as evidence of repeatability; that does not gate.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
root="$PWD"
out="${1:-target/web-goldens-kit}"
case "$out" in /*) ;; *) out="$root/$out" ;; esac
rm -rf "$out" && mkdir -p "$out"
log="$out/kit.log"
exec > >(tee "$log") 2>&1

nothing() {
  echo "KIT PROVED NOTHING: $1" | tee "$out/result.txt"
  exit 2
}

echo "== building the tests for Bloom's WebGPU backend"
# By name, though it is the default: web_goldens.py says which backend it built, and it must be Bloom's.
python3 tools/web_goldens.py build native --features webgpu-backend | tee "$out/build-native.log"
[ "${PIPESTATUS[0]}" = 0 ] || nothing "the webgpu-backend build failed"
grep -q "MB, Bloom's own WebGPU backend$" "$out/build-native.log" || nothing "the build is not Bloom's WebGPU (see build-native.log)"

for run in native native-again; do
  echo "== running $run"
  # web_goldens.py writes the frames to <folder>/<name>: the second run goes to a folder of its own.
  python3 tools/web_goldens.py run native "$out/$run.tmp" | tee "$out/$run.log"
  mv "$out/$run.tmp/native" "$out/$run" && rmdir "$out/$run.tmp"
  grep -q "^golden adapter: " "$out/$run.log" || nothing "the $run run found no browser with WebGPU and JSPI"
  grep -q "^test result: " "$out/$run.log" || nothing "the $run run printed no result line"
  [ -n "$(ls "$out/$run"/*.png 2>/dev/null)" ] || nothing "the $run run wrote no frames"
  [ -s "$out/$run/result.json" ] || nothing "the $run run wrote no result.json"
  # The page's results in the shape of cargo's output, which golden_expected.py reads.
  python3 - "$out/$run/result.json" > "$out/$run-tests.log" <<'EOF'
import json, sys
tests = json.load(open(sys.argv[1], encoding="utf-8"))["tests"]
for name, result in sorted(tests.items()):
    print(f"test {name} ... {'ok' if result['ok'] else 'FAILED'}")
    if not result["ok"]:
        said = (result.get("lines") or [result.get("error") or ""])[0]
        where, _, message = said.partition("\n")
        print(f"thread '{name}' (0) {where.removeprefix('panic: ')}")
        print(message.split("\n")[0] or result.get("error") or "")
passed = sum(1 for r in tests.values() if r["ok"])
print(f"test result: {'ok' if passed == len(tests) else 'FAILED'}. {passed} passed; {len(tests) - passed} failed")
EOF
done

echo "== each run against native/shared/tests/golden_web_expected.txt"
verdict=0
for run in native native-again; do
  echo "-- $run"
  python3 tools/ci/golden_expected.py "$out/$run-tests.log" native/shared/tests/golden_web_expected.txt 2>&1 \
    | tee "$out/$run-expected.txt"
  code=${PIPESTATUS[0]}
  if [ "$code" -ge 2 ] || grep -q "^KIT PROVED NOTHING" "$out/$run-expected.txt"; then
    nothing "the $run run's results could not be read (see $run-expected.txt)"
  fi
  [ "$code" = 0 ] || verdict=1
done

echo "== the frames of the two runs against each other (repeatability, evidence only)"
python3 tools/compare_frames.py "$out/native-again" "$out/native" > "$out/frames.txt" 2>&1 || true
head -1 "$out/frames.txt"

summary="$(grep '^test result: ' "$out/native.log" | tail -1); list: $(head -1 "$out/native-expected.txt"); repeat: $(head -1 "$out/frames.txt")"
if [ "$verdict" -ne 0 ]; then
  echo "FAILED: $summary" | tee "$out/result.txt"
  exit 1
fi
echo "PASSED: $summary" | tee "$out/result.txt"
