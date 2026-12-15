#!/bin/bash
# Issue 430's check (tests/golden_render/frame_objects.rs, a_refit_is_ordered_after_the_previous_trace)
# run many times on one machine, in two arms interleaved: the backend's default and, on Bloom's
# Metal, every trace naming the meshes (BLOOM_METAL_RESIDENCY_SET=0). Each run compares frames in
# flight with the same frames waited for, and with the poses held (which must differ). Prints each
# run's verdict and hash, then a count per arm.
# Usage: tools/war_probe.sh [RUNS]   (default 5). Exit 0 if every run passed, 1 if any failed.
set -u
RUNS=${1:-5}
cd "$(dirname "$0")/../native/shared" || exit 2
cargo test --release --test golden_render --no-run -q 2>&1 | tail -3
OUT=$(mktemp -d)
for r in $(seq 1 "$RUNS"); do
  for arm in default named; do
    case $arm in
      default) env=() ;;
      named) env=(BLOOM_METAL_RESIDENCY_SET=0) ;;
    esac
    log=$(env ${env[@]+"${env[@]}"} cargo test --release --test golden_render -q -- --exact \
          frame_objects::a_refit_is_ordered_after_the_previous_trace --nocapture 2>&1)
    verdict=fail; echo "$log" | grep -q 'test result: ok' && verdict=pass
    echo "$log" | grep -q 'skip' && verdict=skip
    line=$(echo "$log" | grep -o 'war-check: .*' | head -1)
    echo "run $r $arm $verdict ${line:-no war-check line}" | tee -a "$OUT/runs"
  done
done
echo "per arm:"
for arm in default named; do
  echo "  $arm: $(awk -v a=$arm '$3==a{print $4}' "$OUT/runs" | sort | uniq -c | tr '\n' ' ')"
done
failed=$(grep -c ' fail ' "$OUT/runs")
rm -f "$OUT/runs"; rmdir "$OUT"
[ "$failed" = 0 ]
