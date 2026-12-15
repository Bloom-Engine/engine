#!/bin/bash
# Issue 430's probe (tests/golden_render/frame_objects.rs, probe_refit_after_trace_is_ordered) in its
# three arms on a Mac: Bloom's Metal with the residency set (the default), the same with each frame
# waiting for the device (WAR_PROBE_WAIT=1, no overlap between frames), and with every trace naming
# the meshes (BLOOM_METAL_RESIDENCY_SET=0). RUNS runs each, arms interleaved. Prints each run's
# hash, then the distinct hashes per arm. Write after read is shown when the default arm gives
# hashes the other two never give, and the other two each give one.
# Usage: tools/war_probe.sh [RUNS]   (default 5). Exit 0 always; read the table.
set -u
RUNS=${1:-5}
cd "$(dirname "$0")/../native/shared" || exit 2
cargo test --release --test golden_render --no-run -q 2>&1 | tail -3
OUT=$(mktemp -d)
for r in $(seq 1 "$RUNS"); do
  for arm in default wait named; do
    case $arm in
      default) env=() ;;
      wait) env=(WAR_PROBE_WAIT=1) ;;
      named) env=(BLOOM_METAL_RESIDENCY_SET=0) ;;
    esac
    h=$(env ${env[@]+"${env[@]}"} cargo test --release --test golden_render -q -- --ignored --exact \
          frame_objects::probe_refit_after_trace_is_ordered --nocapture 2>&1 |
        grep -o 'war-probe hash [0-9a-f]*' | awk '{print $3}')
    echo "run $r $arm ${h:-none}" | tee -a "$OUT/runs"
  done
done
echo "distinct hashes per arm:"
for arm in default wait named; do
  echo "  $arm: $(awk -v a=$arm '$3==a{print $4}' "$OUT/runs" | sort | uniq -c | tr '\n' ' ')"
done
rm -f "$OUT/runs"; rmdir "$OUT"
