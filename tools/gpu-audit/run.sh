#!/bin/zsh
# Records every create, write and pass call of the renderer with its caller, per frame, while the golden and
# runtime tests run (Metal, offscreen). Writes target/gpu-audit/audit.tsv; then
#   python3 tools/gpu-audit/report.py $PWD/target/gpu-audit/audit.tsv
# Arguments replace the tests, for example: run.sh --test golden_render measure_many -- --ignored
# It patches src/renderer/mod.rs and Cargo.toml for the run and takes both back at the end: needs a clean tree.
set -e
here=${0:A:h}; root=$here/../..; out=$root/target/gpu-audit; cd $root
[ -z "$(git status --porcelain native/shared)" ] || { echo "native/shared has changes"; exit 1; }
mkdir -p $out; rm -rf $out/wgpu $out/audit.tsv
cp -R ~/.cargo/registry/src/*/wgpu-29.0.1(N[1]) $out/wgpu; rm -f $out/wgpu/{Cargo.lock,.cargo-ok,.cargo_vcs_info.json}
patch -s -p1 -d $out/wgpu < $here/wgpu-29.0.1.patch
trap 'cd $root; git checkout -q native/shared/Cargo.toml native/shared/Cargo.lock native/shared/src/renderer/mod.rs' EXIT
git apply $here/renderer.patch
echo "wgpu = { path = \"$out/wgpu\" }" >> native/shared/Cargo.toml
cd native/shared
tests=(--test golden_render --test render_targets --test draw_controls --test visibility_buffer_runtime
  --test visibility_buffer_shading_runtime --test visibility_buffer_parity --test virtual_geometry_bistro_runtime
  --test virtual_geometry_stress_runtime)
(( $# )) && tests=("$@")
GPU_AUDIT=$out/audit.tsv cargo test --no-fail-fast $tests > $out/run.log 2>&1 || true
grep "^test result" $out/run.log; wc -l $out/audit.tsv
