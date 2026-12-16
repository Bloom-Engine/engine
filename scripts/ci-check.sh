#!/usr/bin/env bash
# Bloom's versioned local/CI qualification entry point.
#
# Usage:
#   ./scripts/ci-check.sh --quick
#   ./scripts/ci-check.sh --full
#   ./scripts/ci-check.sh --web
#   ./scripts/ci-check.sh --cross
#   ./scripts/ci-check.sh --hardware
#   ./scripts/ci-check.sh --software --component vulkan-lavapipe
#   ./scripts/ci-check.sh --software --component vulkan-lavapipe-windows
#   ./scripts/ci-check.sh --software --component cook-proof-d3d12
#   ./scripts/ci-check.sh --quick --component clippy
#   ./scripts/ci-check.sh --list
#
# With no lane argument, the historical full-local-suite behavior is retained.
# Every invocation writes a JSON summary under target/ci unless --summary is
# supplied. CI selects components so independent jobs can run in parallel; a
# lane without --component runs all of its components in order.

set -euo pipefail

LANE=""
COMPONENT=""
SUMMARY_PATH=""
LIST_ONLY=0

usage() {
  sed -n '2,14p' "$0"
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --quick|--full|--web|--cross|--hardware|--software)
      if [ -n "$LANE" ]; then
        echo "choose exactly one lane" >&2
        exit 2
      fi
      LANE="${1#--}"
      ;;
    --component=*) COMPONENT="${1#*=}" ;;
    --summary=*) SUMMARY_PATH="${1#*=}" ;;
    --component)
      if [ "$#" -lt 2 ]; then
        echo "--component requires a value" >&2
        exit 2
      fi
      COMPONENT="$2"
      shift
      ;;
    --summary)
      if [ "$#" -lt 2 ]; then
        echo "--summary requires a value" >&2
        exit 2
      fi
      SUMMARY_PATH="$2"
      shift
      ;;
    --list) LIST_ONLY=1 ;;
    --fast)
      echo "warning: --fast is deprecated; use --quick" >&2
      LANE="quick"
      ;;
    --wasm)
      echo "warning: --wasm is deprecated; use --full or --web" >&2
      LANE="full"
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown arg: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

lane_components() {
  case "$1" in
    quick) printf '%s\n' "contracts file-ratchet gpu-facade fmt clippy shared-tests wasm-check quality-contract example-inventory bgpu-alone" ;;
    full) printf '%s\n' "contracts file-ratchet gpu-facade fmt clippy shared-tests wasm-check quality-contract example-inventory host-build wasm-build shared-tests-backend package-check" ;;
    web) printf '%s\n' "wasm-check wasm-build browser-smoke" ;;
    cross) printf '%s\n' "target-check" ;;
    software) printf '%s\n' "vulkan-lavapipe vulkan-lavapipe-windows external-backend cook-proof-d3d12" ;;
    hardware) printf '%s\n' "example-compile quality-check quality-faults quality-run fractional-native-throughput virtual-geometry-stress headless-capture bgpu-metal-tests" ;;
    *)
      echo "unknown lane: $1" >&2
      return 2
      ;;
  esac
}

if [ "$LIST_ONLY" -eq 1 ]; then
  printf 'quick\t%s\n' "$(lane_components quick)"
  printf 'full\t%s\n' "$(lane_components full)"
  printf 'web\t%s\n' "$(lane_components web)"
  printf 'cross\t%s\n' "$(lane_components cross)"
  printf 'software\t%s\n' "$(lane_components software)"
  printf 'hardware\t%s\n' "$(lane_components hardware)"
  exit 0
fi

if [ -z "$LANE" ]; then
  LANE="full"
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

host_os="$(uname -s)"
case "$host_os" in
  Darwin) host_crate="macos" ;;
  Linux) host_crate="linux" ;;
  MINGW*|MSYS*|CYGWIN*) host_crate="windows" ;;
  *) host_crate="" ;;
esac

# On Windows, Git's bash has /usr/bin/link (coreutils) before MSVC's link.exe, and rustc then
# links with the wrong program. Where a Visual Studio environment is set up (VCToolsInstallDir,
# as ilammy/msvc-dev-cmd sets it), MSVC's bin folder goes first, and the run stops if `link` is
# still not MSVC's. Without that environment rustc finds MSVC by itself.
if [ "$host_crate" = "windows" ] && [ -n "${VCToolsInstallDir:-}" ]; then
  msvc_bin="$(cygpath -u "${VCToolsInstallDir}bin/HostX64/x64")"
  export PATH="$msvc_bin:$PATH"
  case "$(command -v link)" in
    "$msvc_bin/link" | "$msvc_bin/link.exe") echo "link: $msvc_bin/link" ;;
    *)
      echo "MSVC link.exe is not first on PATH (found $(command -v link))" >&2
      exit 2
      ;;
  esac
fi

ALLOWED_COMPONENTS="$(lane_components "$LANE")"
if [ -n "$COMPONENT" ]; then
  case " $ALLOWED_COMPONENTS " in
    *" $COMPONENT "*) COMPONENTS="$COMPONENT" ;;
    *)
      echo "component '$COMPONENT' does not belong to the '$LANE' lane" >&2
      exit 2
      ;;
  esac
else
  COMPONENTS="$ALLOWED_COMPONENTS"
fi

if [ -z "$SUMMARY_PATH" ]; then
  summary_component="${COMPONENT:-all}"
  SUMMARY_PATH="$ROOT/target/ci/${LANE}-${summary_component}.json"
elif [ "${SUMMARY_PATH#/}" = "$SUMMARY_PATH" ]; then
  SUMMARY_PATH="$ROOT/$SUMMARY_PATH"
fi

# A summary left by an earlier run must not stand for this one (tools/ci-ran.js reads it).
rm -f "$SUMMARY_PATH"

STARTED_AT="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
START_SECONDS="$(date '+%s')"
CURRENT_COMPONENT=""
COMPLETED_COMPONENTS=""

hr() {
  printf '\n==> %s\n' "$*"
}

# known_red <check> <command...>: runs the command; when tools/ci/known_red.txt lists the check, its
# output is held to the list (tools/ci-known-red.js) and "red as listed" counts as a pass. A check the
# list does not name keeps the command's own exit code.
known_red() {
  local check="$1" log rc
  shift
  log="$ROOT/target/ci/known-red-$check.log"
  mkdir -p "$ROOT/target/ci"
  set +e
  "$@" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  set -e
  node "$ROOT/tools/ci-known-red.js" "$check" "$log" "$rc"
}

append_completed() {
  if [ -n "$COMPLETED_COMPONENTS" ]; then
    COMPLETED_COMPONENTS="$COMPLETED_COMPONENTS,$1"
  else
    COMPLETED_COMPONENTS="$1"
  fi
}

write_summary() {
  status="$1"
  exit_code="$2"
  finished_at="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  duration_seconds="$(( $(date '+%s') - START_SECONDS ))"
  mkdir -p "$(dirname "$SUMMARY_PATH")"
  BLOOM_CI_LANE="$LANE" \
  BLOOM_CI_REQUESTED_COMPONENT="${COMPONENT:-all}" \
  BLOOM_CI_CURRENT_COMPONENT="$CURRENT_COMPONENT" \
  BLOOM_CI_COMPLETED_COMPONENTS="$COMPLETED_COMPONENTS" \
  BLOOM_CI_STATUS="$status" \
  BLOOM_CI_EXIT_CODE="$exit_code" \
  BLOOM_CI_HOST_OS="$host_os" \
  BLOOM_CI_STARTED_AT="$STARTED_AT" \
  BLOOM_CI_FINISHED_AT="$finished_at" \
  BLOOM_CI_DURATION_SECONDS="$duration_seconds" \
  BLOOM_CI_SUMMARY_PATH="$SUMMARY_PATH" \
  BLOOM_CI_RUN_ID="${GITHUB_RUN_ID:-}" \
  BLOOM_CI_RUN_ATTEMPT="${GITHUB_RUN_ATTEMPT:-}" \
  BLOOM_CI_JOB="${GITHUB_JOB:-}" \
  node -e '
    const fs = require("fs");
    const env = process.env;
    const split = (value) => value ? value.split(",") : [];
    const summary = {
      schema: "bloom-ci-summary-v1",
      lane: env.BLOOM_CI_LANE,
      requested_component: env.BLOOM_CI_REQUESTED_COMPONENT,
      current_component: env.BLOOM_CI_CURRENT_COMPONENT || null,
      completed_components: split(env.BLOOM_CI_COMPLETED_COMPONENTS),
      status: env.BLOOM_CI_STATUS,
      exit_code: Number(env.BLOOM_CI_EXIT_CODE),
      host_os: env.BLOOM_CI_HOST_OS,
      started_at: env.BLOOM_CI_STARTED_AT,
      finished_at: env.BLOOM_CI_FINISHED_AT,
      duration_seconds: Number(env.BLOOM_CI_DURATION_SECONDS),
      // Which GitHub run wrote it, for tools/ci-ran.js (null outside GitHub Actions).
      github_run_id: env.BLOOM_CI_RUN_ID || null,
      github_run_attempt: env.BLOOM_CI_RUN_ATTEMPT || null,
      github_job: env.BLOOM_CI_JOB || null
    };
    fs.writeFileSync(env.BLOOM_CI_SUMMARY_PATH, JSON.stringify(summary, null, 2) + "\n");
  '
}

on_exit() {
  exit_code=$?
  trap - EXIT
  if [ "$exit_code" -eq 0 ]; then
    write_summary "pass" "$exit_code"
  else
    write_summary "fail" "$exit_code" || true
  fi
  exit "$exit_code"
}
trap on_exit EXIT

run_component() {
  CURRENT_COMPONENT="$1"
  case "$CURRENT_COMPONENT" in
    contracts)
      hr "CI command inventory"
      node tools/check-ci-contract.js
      hr "FFI/schema parity"
      node tools/validate-ffi.js
      hr "documentation and package contracts"
      node tools/validate-docs.js
      hr "render backend layer: no direct wgpu use outside native/bgpu/src/gpu"
      python3 tools/gpu_facade.py --check
      ;;
    file-ratchet)
      # Its own component and job: red for files over the limit, it must not hide the
      # contracts above (it used to be their last check, in their job).
      hr "file-size ratchet"
      known_red file-ratchet node tools/check-file-lines.js
      ;;
    bgpu-alone)
      # bgpu without the engine, as an outside program gets it (docs/rfc/0004-bgpu.md): its own
      # lock, no engine crate in the build, its tests, examples and docs; and the browser's backend.
      hr "bgpu alone: cargo build --locked --all-targets (library, tests, examples), no engine crate"
      (
        cd native/bgpu
        cargo build --release --locked --all-targets
        if cargo tree --locked -e normal,build --prefix none | grep -qE '^bloom-'; then
          echo "bgpu's dependency tree has an engine crate in it" >&2
          exit 1
        fi
      )
      hr "bgpu alone for the browser: cargo check --locked --target wasm32-unknown-unknown --features web"
      ( cd native/bgpu && cargo check --release --locked --target wasm32-unknown-unknown --features web )
      ;;
    package-check)
      hr "the npm package as installed: every platform crate's manifest resolves from it"
      tools/ci/package_check.sh
      ;;
    gpu-facade)
      # Its own job too, so a red contracts job cannot hide it.
      # No Cargo here: the checks that read bgpu where Cargo has it run in shared-tests on Linux.
      hr "render backend layer: no direct wgpu use outside native/bgpu/src/gpu"
      python3 tools/gpu_facade.py --check
      # bgpu's own two checks, on native/bgpu (bgpu.yml runs them too; they leave with bgpu, RFC 0004 step 6d).
      hr "bgpu: no backend names wgpu (native/bgpu/ci/facade_check.py)"
      python3 native/bgpu/ci/facade_check.py
      hr "bgpu: api.rs against the backends and the external template (native/bgpu/ci/api_check.py)"
      python3 native/bgpu/ci/api_check.py --check
      python3 native/bgpu/ci/api_check.py --self-test
      ;;
    fmt)
      hr "bloom-shared: cargo fmt --check"
      ( cd native/shared && known_red fmt cargo fmt --check )
      hr "bgpu: cargo fmt --check"
      ( cd native/bgpu && cargo fmt --check )
      ;;
    clippy)
      # Apart from fmt, so that formatting cannot keep it from running.
      hr "bloom-shared: strict clippy correctness/performance policy"
      (
        cd native/shared
        cargo clippy --release --no-deps -- \
          -A warnings \
          -D clippy::correctness \
          -D clippy::suspicious \
          -D clippy::perf \
          -A clippy::empty-line-after-doc-comments \
          -A clippy::manual-memcpy \
          -A clippy::not-unsafe-ptr-arg-deref \
          -A clippy::cloned-ref-to-slice-refs
      )
      hr "bgpu: strict clippy correctness/performance policy"
      (
        cd native/bgpu
        cargo clippy --release --no-deps -- \
          -A warnings \
          -D clippy::correctness \
          -D clippy::suspicious \
          -D clippy::perf \
          -A clippy::empty-line-after-doc-comments \
          -A clippy::manual-memcpy \
          -A clippy::not-unsafe-ptr-arg-deref \
          -A clippy::cloned-ref-to-slice-refs
      )
      ;;
    shared-tests)
      hr "bloom-shared: cargo test --release"
      if [ "$host_crate" = windows ]; then
        # Bloom's Direct3D 12, Windows' default (issue 329, A5), on the runner's software adapter
        # (WARP): green, every suite.
        ( cd native/shared && cargo test --release )
        hr "bgpu: cargo test --release (its own tests: the backends, the vocabulary, the checks)"
        ( cd native/bgpu && cargo test --release )
        # The external-backend seam over the Direct3D 12 base: the stub re-exports the base's names,
        # so this proves the seam compiles here (the run is the Vulkan base's, on lavapipe). The
        # folder must be an absolute Windows path: cygpath gives one under Git Bash.
        hr "bloom-shared: cargo check --features external-backend,d3d12-backend (the stub over Direct3D 12)"
        (
          # Windows' runners name their Python `python` (no python3 there).
          bgpu="$(python tools/bgpu_source.py)" || exit 1
          cd native/shared
          stub="$(cygpath -m "$bgpu/tests/external_backend_stub_d3d12" 2>/dev/null || echo "$bgpu/tests/external_backend_stub_d3d12")"
          BLOOM_EXTERNAL_BACKEND="$stub" cargo check --release --features external-backend,d3d12-backend --lib --tests
        )
      else
        ( cd native/shared && cargo test --release )
        hr "bgpu: cargo test --release (its own tests: the backends, the vocabulary, the checks)"
        ( cd native/bgpu && cargo test --release )
        if [ "$host_crate" = linux ]; then
          # The checks that read bgpu where Cargo has it for the engine (tools/bgpu_source.py), so the engine
          # is held to the bgpu it builds with: here, where Cargo has the crates already.
          hr "render backend layer: every gpu:: name the engine uses is one bgpu exports"
          python3 tools/gpu_facade.py --check-names
          hr "what a backend provides: bgpu's api.rs against the backends, the engine's gpu_interface.rs against its calls"
          python3 tools/gpu_interface.py --check
          python3 tools/gpu_interface.py --self-test
        fi
      fi
      ;;
    shared-tests-backend)
      # A backend by name, where it is not the target's default (Windows today: Bloom's Vulkan). Without a GPU the golden tests and the Vulkan test rig skip and say so; the build
      # and the rest of the library suite still run on that backend.
      if [ -z "${BLOOM_BACKEND_FEATURE:-}" ]; then
        hr "bloom-shared: shared-tests-backend skipped (BLOOM_BACKEND_FEATURE names the backend's feature)"
      else
        hr "bloom-shared: cargo test --release --features $BLOOM_BACKEND_FEATURE"
        ( cd native/shared && cargo test --release --features "$BLOOM_BACKEND_FEATURE" )
        # bgpu's integration tests (native/bgpu/tests) on that backend too: they were bloom-shared's.
        hr "bgpu: cargo test --release --features $BLOOM_BACKEND_FEATURE --tests"
        ( cd native/bgpu && cargo test --release --features "$BLOOM_BACKEND_FEATURE" --tests )
      fi
      ;;
    wasm-check)
      hr "bloom-shared: cargo check (wasm32, web feature)"
      (
        cd native/shared
        cargo check \
          --target wasm32-unknown-unknown \
          --no-default-features \
          --features web
      )
      # The web's default is Bloom's own WebGPU (build.rs, default_backend). wgpu, the reference, is no
      # longer checked here (issue 402, step 2).
      ;;
    quality-contract)
      hr "quality orchestration syntax and governance tests"
      python3 -m py_compile \
        tools/quality/run.py \
        tools/quality/build_example.py \
        tools/quality/khronos_materials.py \
        tools/quality/shadow_detail.py \
        tools/quality/prepare_virtual_geometry_stress.py \
        tools/quality/virtual_geometry_stress.py \
        tools/quality/vsm_caster_coverage.py \
        tools/quality/vsm_debug_views.py \
        tools/quality/vsm_motion_corpus.py \
        tools/quality/prepare_bistro.py \
        tools/ci/web_smoke.py \
        tools/ci/test_web_smoke.py
      python3 -m unittest \
        tools/quality/test_run.py \
        tools/quality/test_khronos_materials.py \
        tools/quality/test_shadow_detail.py \
        tools/quality/test_prepare_virtual_geometry_stress.py \
        tools/quality/test_virtual_geometry_stress.py \
        tools/quality/test_vsm_caster_coverage.py \
        tools/quality/test_vsm_debug_views.py \
        tools/quality/test_vsm_motion_corpus.py \
        tools/ci/test_web_smoke.py \
        -v
      hr "visual metric and fault-engine tests"
      cargo test --release --manifest-path tools/bloom-diff/Cargo.toml
      hr "offline asset cooker format, corruption, and determinism tests"
      cargo fmt --manifest-path crates/bloom-geometry-format/Cargo.toml -- --check
      cargo clippy --release --manifest-path crates/bloom-geometry-format/Cargo.toml \
        --no-deps -- -D warnings
      cargo fmt --manifest-path tools/bloom-cook/Cargo.toml -- --check
      cargo clippy --release --manifest-path tools/bloom-cook/Cargo.toml \
        --no-deps -- -D warnings
      cargo test --release --manifest-path tools/bloom-cook/Cargo.toml
      ;;
    example-inventory)
      hr "canonical TypeScript example inventory"
      python3 tools/ci/compile_examples.py --check
      ;;
    host-build)
      if [ -z "$host_crate" ]; then
        echo "unsupported host for native build: $host_os" >&2
        return 2
      fi
      hr "bloom-$host_crate: cargo build --release"
      ( cd "native/$host_crate" && cargo build --release )
      # Bloom's own Vulkan by name where it is not the default (Windows), so it keeps compiling there.
      # Linux's default is Bloom's Vulkan, and wgpu, the reference, is no longer checked there (issue 402).
      case "$host_crate" in
        windows)
          hr "bloom-$host_crate: cargo check --release --features vulkan-backend"
          ( cd "native/$host_crate" && cargo check --release --features vulkan-backend )
          ;;
      esac
      ;;
    wasm-build)
      if ! command -v wasm-pack >/dev/null 2>&1; then
        echo "wasm-pack is required for the '$LANE' lane" >&2
        return 2
      fi
      if [ "${BLOOM_WEB_OWN_GPU:-}" = 1 ]; then
        # Bloom's own WebGPU backend by name (the browser-smoke-own job), into pkg-own, marked for
        # bloom_gpu.js; the default package is untouched.
        hr "bloom-web: wasm-pack build --release --target web, Bloom's WebGPU backend, into pkg-own"
        ( cd native/web && wasm-pack build --release --target web --out-dir pkg-own -- --features webgpu-backend )
        python3 native/web/use_bloom_gpu.py native/web/pkg-own
        grep -q "bloomOwnGpu" native/web/pkg-own/bloom_web.js \
          || { echo "pkg-own is not marked for Bloom's WebGPU (no bloomOwnGpu)" >&2; return 1; }
      else
        hr "bloom-web: wasm-pack build --release --target web"
        ( cd native/web && wasm-pack build --release --target web )
        # The default is Bloom's WebGPU, which takes its calls from bloom_gpu.js, made by the page: the
        # package is marked so.
        python3 native/web/use_bloom_gpu.py native/web/pkg
        grep -q "bloomOwnGpu" native/web/pkg/bloom_web.js \
          || { echo "the web package is not Bloom's WebGPU (no bloomOwnGpu mark)" >&2; return 1; }
      fi
      ;;
    browser-smoke)
      hr "Bloom WebGPU real-browser known-frame smoke"
      python3 tools/ci/web_smoke.py
      ;;
    external-backend)
      # The seam for a backend whose source is outside this repository (docs/gpu-interface.md, "An
      # external backend"): the stub in native/bgpu/tests/external_backend_stub, over the Vulkan
      # base, built through the seam, and the golden suite on lavapipe through it, held to the
      # list the Vulkan run is held to. The seam cannot rot without this going red.
      # The template of an external backend with no base (native/bgpu/tests/external_backend_template,
      # every body todo!()): the library and its tests must compile through it, so the shape the
      # first private backends have is built, and the template cannot fall behind the engine.
      # bgpu's folder from Cargo (tools/bgpu_source.py): native/bgpu now, a git checkout once bgpu is
      # its own repository. It must have every file the engine's tools read there.
      hr "bgpu's folder as Cargo gives it (tools/bgpu_source.py) has what the engine's tools read there"
      bgpu="$(python3 tools/bgpu_source.py)" || return 1
      echo "bgpu: $bgpu"
      for file in tests/external_backend_template/mod.rs tests/external_backend_stub/mod.rs \
        tests/external_backend_stub_d3d12/mod.rs src/gpu/webgpu/js/bloom_gpu.js; do
        [ -f "$bgpu/$file" ] || { echo "bgpu's folder has no $file" >&2; return 1; }
      done
      hr "the no-base template through the external-backend seam: cargo check, library and tests"
      ( cd native/shared &&
        BLOOM_EXTERNAL_BACKEND="$bgpu/tests/external_backend_template" \
          cargo check --release --features external-backend --lib --tests ) || return 1
      hr "the golden suite through the external-backend seam (the stub over Bloom's Vulkan) on lavapipe"
      mkdir -p vulkan-results
      ext=0
      BLOOM_GOLDEN_CPU=1 BGPU_BACKEND=vulkan EXTERNAL_GOLDENS_LOG="$ROOT/vulkan-results/golden-external.log" \
        tools/external_goldens.sh --base vulkan "$bgpu/tests/external_backend_stub" --test-threads=2 || ext=$?
      if [ "$ext" -eq 2 ]; then
        return 2
      fi
      python3 tools/ci/golden_expected.py vulkan-results/golden-external.log \
        native/shared/tests/golden_lavapipe_expected.txt
      ;;
    vulkan-lavapipe)
      # Bloom's Vulkan on a software Vulkan (Mesa's lavapipe) with the validation layer: the only
      # place in CI where that backend draws. BLOOM_GOLDEN_CPU makes the golden suite draw on a
      # software rasterizer and fail without an adapter, where it otherwise skips and passes.
      # Two golden tests against the stored pictures, then again with the validation layer and its
      # synchronization checks (vulkan-results/validation-native-validation.txt counts the messages).
      hr "Bloom's Vulkan on lavapipe: tools/vulkan_run.py --quick"
      BLOOM_GOLDEN_CPU=1 BGPU_BACKEND=vulkan python3 tools/vulkan_run.py --quick
      # The backend's own unit tests (gpu::vulkan::*, the test rig in testing.rs): with
      # BGPU_VULKAN_RIG_REQUIRED=1 a missing validation layer or device fails them instead of a
      # "skip:" line, and the two rig tests must be among those that passed.
      hr "Bloom's Vulkan unit tests on lavapipe, validation layer required"
      (
        cd native/bgpu
        BGPU_VULKAN_RIG_REQUIRED=1 cargo test --release --features vulkan-backend --lib gpu::vulkan:: \
          > ../../vulkan-results/vulkan-unit.log 2>&1 \
          || { tail -60 ../../vulkan-results/vulkan-unit.log; exit 1; }
      )
      grep -E "^test result" vulkan-results/vulkan-unit.log
      for name in pass::tests::a_cached_pass_clears_its_targets \
        pipeline::tests::a_pipeline_draws_with_a_bind_group_into_a_cached_pass; do
        if ! grep -q "^test gpu::vulkan::$name ... ok$" vulkan-results/vulkan-unit.log; then
          echo "KIT PROVED NOTHING: gpu::vulkan::$name did not run and pass on lavapipe" >&2
          return 2
        fi
      done
      # A window: an Xlib window on Xvfb, frames taken, drawn and presented through four sizes, a
      # minimised window without a swapchain (native/bgpu/tests/vulkan_surface.rs), validation layer on.
      hr "Bloom's Vulkan presenting to an Xlib window on Xvfb, validation layer on"
      if ! command -v xvfb-run >/dev/null 2>&1; then
        echo "KIT PROVED NOTHING: xvfb-run is not installed, so no window was drawn to" >&2
        return 2
      fi
      (
        cd native/bgpu
        BGPU_INFO=1 BGPU_VALIDATION=1 BGPU_WINDOW_TESTS=1 xvfb-run -a -s "-screen 0 640x480x24" \
          cargo test --release --features vulkan-backend --test vulkan_surface \
          > ../../vulkan-results/vulkan-surface.log 2>&1 \
          || { tail -60 ../../vulkan-results/vulkan-surface.log; exit 1; }
      ) || return 1
      grep -E "framebuffers made|vulkan_surface: ok|gpu validation:" vulkan-results/vulkan-surface.log | head -20 || true
      if ! grep -q "bloom vulkan: validation layer on" vulkan-results/vulkan-surface.log; then
        echo "KIT PROVED NOTHING: the window test ran without the validation layer" >&2
        return 2
      fi
      if ! grep -q "^vulkan_surface: ok$" vulkan-results/vulkan-surface.log; then
        echo "KIT PROVED NOTHING: the window test did not reach its end (no \"vulkan_surface: ok\")" >&2
        return 2
      fi
      if grep -q "gpu validation:" vulkan-results/vulkan-surface.log; then
        echo "the validation layer spoke during the window test (lines above)" >&2
        return 1
      fi
      # The library's other GPU tests (transient pool, virtual geometry, occlusion, ...): they return
      # early without a device. BGPU_TESTS_REQUIRED=1 (src/test_device.rs) makes that a failure.
      hr "the library's GPU tests on Bloom's Vulkan on lavapipe, a device required"
      (
        cd native/shared
        BGPU_TESTS_REQUIRED=1 BLOOM_GOLDEN_CPU=1 BGPU_BACKEND=vulkan cargo test --release \
          --features vulkan-backend --lib -- --skip gpu::vulkan:: \
          > ../../vulkan-results/library-gpu.log 2>&1 \
          || { grep -E "FAILED|panicked|BGPU_TESTS_REQUIRED" ../../vulkan-results/library-gpu.log | head -40; exit 1; }
      ) || return 1
      grep -E "^test result" vulkan-results/library-gpu.log
      # Integer targets cleared to their integers, read back bit for bit (src/gpu/clear_tests.rs):
      # a clear in the wrong member of Vulkan's union broke the visibility IDs on every GPU, and only
      # a test that dies on lavapipe compared them (issue 329, pull request 344).
      # Mapping when made, and write mapping by map_async, read back (src/gpu/mapping_tests.rs), and
      # error scopes carried to a worker (src/gpu/error_scope_tests.rs), and a multisampled target
      # resolved (src/gpu/resolve_tests.rs), and a render pipeline's automatic layout
      # (src/gpu/layout_tests.rs), a stencil mask and clear (src/gpu/stencil_tests.rs), occlusion queries
      # (src/gpu/occlusion_tests.rs), the blend constant (src/gpu/blend_tests.rs) and a read-only depth
      # target sampled in its pass (src/gpu/read_only_depth_tests.rs), in the same run.
      hr "integer clears and mapping on Bloom's Vulkan on lavapipe, validation layer on"
      (
        cd native/bgpu
        BGPU_TESTS_REQUIRED=1 BLOOM_GOLDEN_CPU=1 BGPU_VALIDATION=1 BGPU_INFO=1 BGPU_BACKEND=vulkan \
          cargo test --release --features vulkan-backend --lib -- --nocapture gpu::clear_tests gpu::mapping_tests gpu::error_scope_tests gpu::resolve_tests gpu::layout_tests gpu::stencil_tests gpu::occlusion_tests gpu::blend_tests gpu::read_only_depth_tests gpu::owned_pass_tests gpu::validation_tests gpu::destroy_tests gpu::format_tests \
          gpu::vulkan::native::adapter::depth_format_tests \
          > ../../vulkan-results/integer-clears.log 2>&1 \
          || { grep -E "integer clears|mapping|error scopes|resolve|automatic layout|stencil|occlusion|blend constant|read-only depth|depth24|owned passes|validation full|validation unbuilt|validation features|every format|formats:|texture limits|texture data|refused depth|uncaught|invalid copy|timestamps refused|destroy refused|panicked|expected" ../../vulkan-results/integer-clears.log | head -20; exit 1; }
      ) || return 1
      grep -E "^integer clears: " vulkan-results/integer-clears.log
      # Lavapipe's D32_SFLOAT_S8_UINT is a depth-stencil target, so the feature is advertised and used.
      grep -q "^stencil d32s8: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the stencil test did not run on Depth32FloatStencil8" >&2; return 2; }
      # The 24-bit "24plus" formats a device without D32_SFLOAT_S8_UINT gets, taken on lavapipe.
      grep -q "^depth24: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the 24-bit depth formats were not tested" >&2; return 2; }
      grep -q "bloom vulkan: validation layer on" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the integer clears ran without the validation layer" >&2; return 2; }
      grep -q "^integer clears: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the integer clears did not reach their end" >&2; return 2; }
      grep -q "^mapping: map_async to write: ok$" vulkan-results/integer-clears.log \
        && grep -q "^mapping: mapped when made, gpu memory: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the mapping tests did not reach their end" >&2; return 2; }
      grep -q "^error scopes: carried to a worker: ok$" vulkan-results/integer-clears.log \
        && grep -q "^error scopes: misuse: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the error-scope tests did not reach their end" >&2; return 2; }
      grep -q "^resolve: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the resolve test did not reach its end" >&2; return 2; }
      grep -q "^automatic layout: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the automatic-layout test did not reach its end" >&2; return 2; }
      grep -q "^stencil: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the stencil test did not reach its end" >&2; return 2; }
      grep -q "^occlusion: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the occlusion test did not reach its end" >&2; return 2; }
      grep -q "^blend constant: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the blend-constant test did not reach its end" >&2; return 2; }
      grep -q "^read-only depth: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the read-only depth test did not reach its end" >&2; return 2; }
      grep -q "^read-only depth: unsaid stencil: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the unsaid-stencil test did not reach its end" >&2; return 2; }
      grep -q "^read-only depth: writes refused: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the read-only writes test did not reach its end" >&2; return 2; }
      grep -q "^owned passes: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the owned-pass test did not reach its end" >&2; return 2; }
      grep -q "^validation full: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the full-validation test did not reach its end" >&2; return 2; }
      grep -q "^destroy refused: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the destroy test did not reach its end" >&2; return 2; }
      grep -q "^validation unbuilt: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the unbuilt-pipeline test did not reach its end" >&2; return 2; }
      grep -q "^validation features: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the feature-check test did not reach its end" >&2; return 2; }
      grep -q "^every format: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the every-format test did not reach its end" >&2; return 2; }
      grep -q "^texture limits: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the texture limits test did not reach its end" >&2; return 2; }
      grep -q "^texture data: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the texture data test did not reach its end" >&2; return 2; }
      grep -q "^refused depth: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the refused depth test did not reach its end" >&2; return 2; }
      grep -q "^uncaught: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the uncaught test did not reach its end" >&2; return 2; }
      grep -q "^invalid copy: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the invalid copy test did not reach its end" >&2; return 2; }
      grep -q "^timestamps refused: ok$" vulkan-results/integer-clears.log \
        || { echo "KIT PROVED NOTHING: the timestamps refused test did not reach its end" >&2; return 2; }
      if grep -q "gpu validation:" vulkan-results/integer-clears.log; then
        echo "the validation layer spoke during the integer clears" >&2
        return 1
      fi
      hr "the whole golden suite on Bloom's Vulkan against tests/golden_lavapipe_expected.txt"
      (
        cd native/shared
        BLOOM_GOLDEN_CPU=1 BGPU_BACKEND=vulkan cargo test --release --features vulkan-backend \
          --test golden_render -- --test-threads=2 > ../../vulkan-results/golden-native-all.log 2>&1 || true
      )
      python3 tools/ci/golden_expected.py vulkan-results/golden-native-all.log \
        native/shared/tests/golden_lavapipe_expected.txt
      # The imposter baker, a tool on the GPU interface: a small model baked on Bloom's Vulkan with
      # the validation layer, which must stay silent, and all three atlases written.
      hr "imposter-baker on Bloom's Vulkan"
      mkdir -p vulkan-results/imposter/vulkan
      BGPU_VALIDATION=1 BLOOM_VULKAN_INFO=1 BGPU_BACKEND=vulkan cargo run --release \
        --manifest-path tools/imposter-baker/Cargo.toml --features vulkan-backend -- \
        examples/test-gltf-watch/assets/Fox.glb --grid 4 --cell 64 \
        --output vulkan-results/imposter/vulkan/color.png \
        --normal vulkan-results/imposter/vulkan/normal.png \
        --depth vulkan-results/imposter/vulkan/depth.png \
        > vulkan-results/imposter-vulkan.log 2>&1 \
        || { tail -40 vulkan-results/imposter-vulkan.log; echo "imposter-baker failed on Bloom's Vulkan" >&2; return 1; }
      grep -m1 "^imposter-baker: " vulkan-results/imposter-vulkan.log
      grep -q "bloom vulkan: validation layer on" vulkan-results/imposter-vulkan.log \
        || { echo "KIT PROVED NOTHING: imposter-baker ran without the validation layer" >&2; return 2; }
      if grep -q "gpu validation:" vulkan-results/imposter-vulkan.log; then
        grep -m5 "gpu validation:" vulkan-results/imposter-vulkan.log
        echo "imposter-baker: the validation layer spoke on Bloom's Vulkan" >&2
        return 1
      fi
      for atlas in color normal depth; do
        [ -s "vulkan-results/imposter/vulkan/$atlas.png" ] \
          || { echo "imposter-baker wrote no $atlas atlas on Bloom's Vulkan" >&2; return 1; }
      done
      # The visibility buffer's own tests (the primitive index in a fragment shader, draws counted
      # by the GPU): they say "skip:" and pass where the device lacks what they need, so a skip
      # here is a failure of the job, not a pass.
      hr "the visibility buffer's tests on Bloom's Vulkan against tests/visibility_lavapipe_expected.txt"
      (
        cd native/shared
        # BLOOM_VULKAN_INFO: the backend says what the driver has for the optional paths.
        # BLOOM_REQUIRE_COUNTED_DRAWS: the raster test fails unless its draws were counted by the GPU.
        # --no-fail-fast: the listed test fails, and the two binaries after it must still run.
        BLOOM_REQUIRE_COUNTED_DRAWS=1 BLOOM_VULKAN_INFO=1 BLOOM_GOLDEN_CPU=1 BGPU_BACKEND=vulkan cargo test --release --features vulkan-backend \
          --no-fail-fast --test visibility_buffer_runtime --test visibility_buffer_parity \
          --test visibility_buffer_shading_runtime -- --nocapture \
          > ../../vulkan-results/visibility-native.log 2>&1 || true
      )
      vis=vulkan-results/visibility-native.log
      grep -E "^test result|^skip:" "$vis" || true
      grep -m1 "bloom vulkan: the driver has" "$vis" || true
      grep "visibility raster: counted draws" "$vis" || true
      # The shading child of the parity test, once with the validation layer and once with the
      # shaders' own bounds clamps (on lavapipe the device's robust access is on by default,
      # so the shaders are cooked without them): whether either names the cause of the listed
      # crash. Evidence only; neither gates.
      child="$(sed -nE 's/.* tests\/visibility_buffer_parity\.rs \(([^)]*)\).*/\1/p' "$vis" | head -1)"
      shade_child() {
        ( cd native/shared && mkdir -p "../../vulkan-results/shading-child-$1" &&
          env BLOOM_VISIBILITY_PARITY_CHILD_OUTPUT="$PWD/../../vulkan-results/shading-child-$1/frame.bin" \
            BLOOM_VISIBILITY_PARITY_CHILD_MRT_DIR="$PWD/../../vulkan-results/shading-child-$1" \
            BLOOM_VISIBILITY_BUFFER=shade BLOOM_VULKAN_INFO=1 BLOOM_GOLDEN_CPU=1 BGPU_BACKEND=vulkan "${@:2}" )
      }
      if [ -n "$child" ]; then
        hr "the shading child with the validation layer (evidence only)"
        shade_child validation BGPU_VALIDATION=1 BGPU_DEBUG=1 "$child" --exact visibility_shading_child_capture --nocapture \
          > vulkan-results/shading-child-validation.log 2>&1 || true
        grep -E "validation layer|gpu validation:|FATAL|^test .* (ok|FAILED)$" vulkan-results/shading-child-validation.log | head -40 || true
        if ! grep -q "bloom vulkan: validation layer on" vulkan-results/shading-child-validation.log; then
          echo "PROVED NOTHING (evidence): the validation run of the shading child had no validation layer"
        fi
        hr "the shading child with the shaders' own bounds clamps (evidence only)"
        shade_child checked BLOOM_COOK_CHECKS=checked "$child" --exact visibility_shading_child_capture --nocapture \
          > vulkan-results/shading-child-checked.log 2>&1 || true
        grep -E "FATAL|^test .* (ok|FAILED)$|bloom vulkan: zeroing" vulkan-results/shading-child-checked.log | head -10 || true
        if ! grep -q "checks InShader" vulkan-results/shading-child-checked.log; then
          echo "PROVED NOTHING (evidence): the clamped run of the shading child did not say its shaders check (checks InShader)"
        fi
        hr "the shading child with binding-array indices clamped too (evidence only)"
        shade_child arrays BLOOM_VULKAN_INFO=1 BLOOM_COOK_CHECKS=checked BLOOM_COOK_ARRAY_CHECKS=checked "$child" \
          --exact visibility_shading_child_capture --nocapture \
          > vulkan-results/shading-child-arrays.log 2>&1 || true
        grep -E "FATAL|^test .* (ok|FAILED)$|binding-array indices clamped|checks InShader" vulkan-results/shading-child-arrays.log | head -10 || true
        grep -m3 -E "module is not validated|array checks:" vulkan-results/shading-child-arrays.log || true
        if ! grep -q "bloom vulkan: binding-array indices clamped in shaders" vulkan-results/shading-child-arrays.log; then
          echo "PROVED NOTHING (evidence): the array-clamped run of the shading child did not say its indices were clamped"
        elif grep -qE "module is not validated|array checks:" vulkan-results/shading-child-arrays.log; then
          echo "PROVED NOTHING (evidence): a shader of the array-clamped run did not cook, so it never shaded"
        fi
      fi
      # Each of the three binaries ran and said how it went: a build failure or a crash of a whole
      # binary leaves fewer, and the list's check alone would not see a binary that never ran.
      # A binary on tests/visibility_lavapipe_crashes.txt must instead die with the words recorded
      # there and print no result: passing, or dying another way, fails the job.
      # (cargo colours "Running", so the name is matched alone.)
      section() {
        awk -v t="tests/$1.rs" 'index($0, "Running") && index($0, " tests/") { on = index($0, t) > 0 }
          on { print }' "$2"
      }
      for name in visibility_buffer_runtime visibility_buffer_parity visibility_buffer_shading_runtime; do
        words="$(grep -v '^#' native/shared/tests/visibility_lavapipe_crashes.txt | awk -F' [|] ' -v n="$name" '$1 == n { print $3 }')"
        if [ -n "$words" ]; then
          if section "$name" "$vis" | grep -q "^test result"; then
            echo "tests/$name.rs is on tests/visibility_lavapipe_crashes.txt and ran to its result: take its line out" >&2
            return 1
          fi
          if ! section "$name" "$vis" | grep -qF "$words"; then
            echo "tests/$name.rs did not die with the recorded words ($words) on Bloom's Vulkan" >&2
            section "$name" "$vis" | tail -20 || true
            return 1
          fi
          continue
        fi
        if ! section "$name" "$vis" | grep -q "^test result"; then
          echo "KIT PROVED NOTHING: tests/$name.rs did not run to its result line on Bloom's Vulkan" >&2
          return 2
        fi
      done
      if grep -q "^skip:" "$vis"; then
        echo "KIT PROVED NOTHING: a visibility buffer test skipped on Bloom's Vulkan" >&2
        return 2
      fi
      # The renderer's preferred device, not the fallback: a failed preferred request drops ray
      # queries and the primitive index without failing anything (attach.rs prints the report).
      if ! grep -q "bloom: renderer device negotiation = " "$vis"; then
        echo "KIT PROVED NOTHING: the visibility tests printed no device negotiation report" >&2
        return 2
      fi
      if grep "bloom: renderer device negotiation = " "$vis" | grep -q '"selected_request":"bloom_device_fallback"'; then
        grep -m1 "bloom: WARNING: the bloom_device_preferred" "$vis" || true
        echo "the renderer fell back to its lesser device on Bloom's Vulkan (report above in the log)" >&2
        return 1
      fi
      if ! python3 tools/ci/golden_expected.py "$vis" native/shared/tests/visibility_lavapipe_expected.txt; then
        tail -60 "$vis" || true
        # Evidence for whoever reads the failure: where the shading child stops (a crash in it
        # prints no stack of its own). It does not change the verdict.
        if [ -n "$child" ] && command -v gdb >/dev/null 2>&1; then
          shade_child gdb gdb -batch -ex run -ex "bt 48" -ex "info registers rip" \
            --args "$child" --exact visibility_shading_child_capture --nocapture \
            > vulkan-results/visibility-native-backtrace.log 2>&1 || true
          hr "where the shading child stopped (gdb)"
          grep -E "^#|SIGSEGV|signal|panicked" vulkan-results/visibility-native-backtrace.log | head -60 || true
        fi
        return 1
      fi
      # Ray queries on Bloom's Vulkan (on by default off Android; the golden suite above runs its
      # ray-query paths): one ray against a known triangle and one past it, validation layer on.
      # With it, bgpu's refit ordering (a refit after the trace before it, with frames in flight,
      # with and without residency sets) and its device negotiation (native/bgpu/tests).
      # BGPU_REQUIRE_RAY_QUERY=1 makes a device without them a failure (native/bgpu/tests).
      hr "a ray against a known triangle on Bloom's Vulkan, validation layer on"
      (
        cd native/bgpu
        BGPU_REQUIRE_RAY_QUERY=1 BGPU_INFO=1 BGPU_VALIDATION=1 BGPU_DEBUG=1 BGPU_BACKEND=vulkan \
          cargo test --release --features vulkan-backend --test ray_query_trace \
            --test refit_ordering --test device_negotiation -- --nocapture \
          > ../../vulkan-results/ray-query-native.log 2>&1 \
          || { tail -80 ../../vulkan-results/ray-query-native.log; exit 1; }
      )
      grep -E "^test result|^ray query trace:|^refit ordering|^device negotiation|bloom vulkan: the driver has" \
        vulkan-results/ray-query-native.log
      for line in "^refit ordering, residency sets" "^refit ordering, no residency sets" "^device negotiation: ray queries"; do
        grep -q "$line" vulkan-results/ray-query-native.log \
          || { echo "KIT PROVED NOTHING: '$line' is not in the ray query run's log" >&2; return 2; }
      done
      if ! grep -q "bloom vulkan: validation layer on" vulkan-results/ray-query-native.log; then
        echo "KIT PROVED NOTHING: the ray query test ran without the validation layer" >&2
        return 2
      fi
      if grep "gpu validation:" vulkan-results/ray-query-native.log | grep -v "were not shown"; then
        echo "the ray query test made the validation layer speak (above)" >&2
        return 1
      fi
      # bgpu's own golden pictures (RFC 0004 step 5, native/bgpu/tests/golden.rs) on Bloom's Vulkan,
      # validation layer on: judged by bgpu's tolerance rule, with tests/golden_lavapipe_expected.txt.
      hr "bgpu's golden pictures on Bloom's Vulkan, validation layer on"
      (
        cd native/bgpu
        BGPU_TESTS_REQUIRED=1 BGPU_INFO=1 BGPU_VALIDATION=1 BGPU_DEBUG=1 BGPU_BACKEND=vulkan \
          cargo test --release --features vulkan-backend --test golden -- --nocapture \
          > ../../vulkan-results/bgpu-golden.log 2>&1 \
          || { grep -E "^golden|panicked|adapter:" ../../vulkan-results/bgpu-golden.log | head -40; exit 1; }
      ) || return 1
      grep -E "^golden|^adapter:" vulkan-results/bgpu-golden.log
      if ! grep -q "bloom vulkan: validation layer on" vulkan-results/bgpu-golden.log; then
        echo "KIT PROVED NOTHING: the golden pictures ran without the validation layer" >&2
        return 2
      fi
      if grep "gpu validation:" vulkan-results/bgpu-golden.log | grep -v "were not shown"; then
        echo "the golden pictures made the validation layer speak (above)" >&2
        return 1
      fi
      # The cook check (RFC 0004 step 4c): the requests one golden test records on Bloom's Vulkan,
      # cooked twice by bloom-cook shaders: every one cooks, and the packs are the same bytes
      # (tools/cook_proof.sh, tools/pack_compare.py). Until 4c it compared against the old cooker,
      # whose packs were the same bytes (main, run 49586372582).
      hr "the cook check on Bloom's Vulkan: bloom-cook shaders cooks every request, the same pack twice"
      if ! command -v spirv-val >/dev/null 2>&1; then
        echo "KIT PROVED NOTHING: spirv-val is not installed (package spirv-tools), so nothing was cooked" >&2
        return 2
      fi
      rm -rf vulkan-results/cook-requests
      (
        cd native/shared
        BLOOM_COOK_RECORD="$PWD/../../vulkan-results/cook-requests" BLOOM_GOLDEN_CPU=1 BGPU_BACKEND=vulkan \
          cargo test --release --features vulkan-backend --test golden_render -- --exact golden_shapes_2d \
          > ../../vulkan-results/cook-record.log 2>&1 \
          || { tail -40 ../../vulkan-results/cook-record.log; exit 1; }
      ) || return 1
      if ! ls vulkan-results/cook-requests/*.request >/dev/null 2>&1; then
        echo "KIT PROVED NOTHING: golden_shapes_2d recorded no shader requests" >&2
        return 2
      fi
      echo "$(ls vulkan-results/cook-requests/*.request | wc -l | tr -d ' ') requests recorded"
      cook_status=0
      tools/cook_proof.sh vulkan vulkan-results/cook-requests vulkan-results/cook-proof \
        > vulkan-results/cook-proof.log 2>&1 || cook_status=$?
      grep -E "requests|^packs|differ|identical" vulkan-results/cook-proof.log | tail -8 || true
      if [ "$cook_status" -ne 0 ]; then
        tail -40 vulkan-results/cook-proof.log
        echo "the cook check failed: a request did not cook, or two cooks differ (above)" >&2
        return 1
      fi
      ;;
    cook-proof-d3d12)
      # The cook check on Direct3D 12 (RFC 0004 step 4c): the shader requests golden_shapes_2d
      # makes on Bloom's Direct3D 12 (WARP on a runner), cooked twice by `bloom-cook shaders
      # --target d3d12`: every one cooks with DXC, and the packs are the same bytes
      # (tools/cook_proof.ps1, tools/pack_compare.py). Until 4c it compared against the old
      # cooker, whose packs were the same bytes (main, run 49586372582). The golden picture is
      # not judged here: the requests are recorded as the pipelines are made. DXC: BLOOM_DXC_DIR
      # (the job fetches the official release, pinned).
      if [ "$host_crate" != "windows" ]; then
        echo "KIT PROVED NOTHING: cook-proof-d3d12 runs on Windows (this is $host_os)" >&2
        return 2
      fi
      if [ -z "${BLOOM_DXC_DIR:-}" ] || [ ! -f "$(cygpath -u "$BLOOM_DXC_DIR")/dxcompiler.dll" ]; then
        echo "KIT PROVED NOTHING: BLOOM_DXC_DIR does not name a folder with dxcompiler.dll" >&2
        return 2
      fi
      local proof="target/ci/cook-proof"
      rm -rf "$proof" && mkdir -p "$proof"
      hr "golden_shapes_2d on Bloom's Direct3D 12, recording its shader requests"
      (
        cd native/shared
        BLOOM_COOK_RECORD="$(cygpath -w "$ROOT/$proof/requests")" BLOOM_GOLDEN_CPU=1 \
          cargo test --release --test golden_render -- --exact golden_shapes_2d --nocapture \
          > "../../$proof/record.log" 2>&1
      ) || echo "(golden_shapes_2d did not pass; its requests are what counts here)"
      grep -E "golden adapter:|^test result|panicked" "$proof/record.log" | head -8 || true
      local count
      count="$(find "$proof/requests" -name '*.request' 2>/dev/null | wc -l | tr -d ' ')"
      if [ "$count" -eq 0 ]; then
        tail -60 "$proof/record.log" || true
        echo "KIT PROVED NOTHING: golden_shapes_2d recorded no shader requests on Bloom's Direct3D 12" >&2
        return 2
      fi
      echo "$count requests recorded"
      hr "bloom-cook shaders cooks every request, the same pack twice"
      powershell -NoProfile -ExecutionPolicy Bypass -File tools/cook_proof.ps1 \
        "$proof/requests" "$proof/packs" || {
        echo "the cook check failed: a request did not cook, or two cooks differ (above)" >&2
        return 1
      }
      ;;
    vulkan-lavapipe-windows)
      # Bloom's Vulkan on Windows on Mesa's lavapipe (mesa-dist-win, VK_DRIVER_FILES) with the
      # LunarG SDK's validation layer, both pinned in the job. A part of what vulkan-lavapipe runs
      # on Linux: the backend's unit tests with the test rig required, one ray against a known
      # triangle, and the visibility raster with its draws counted by the GPU. The shading binary
      # dies on lavapipe here as on Linux: it must die with the words in the fourth column of
      # tests/visibility_lavapipe_crashes.txt.
      if [ "$host_crate" != "windows" ]; then
        echo "KIT PROVED NOTHING: vulkan-lavapipe-windows runs on Windows (this is $host_os)" >&2
        return 2
      fi
      if [ -z "${VK_DRIVER_FILES:-}" ]; then
        echo "KIT PROVED NOTHING: VK_DRIVER_FILES does not name lavapipe's ICD" >&2
        return 2
      fi
      mkdir -p vulkan-results
      # Bloom's adapter line and the golden suite's say which device ran; the layer must be on.
      # BLOOM_VULKAN_INFO for the engine's tests (gpu_env.rs), BGPU_INFO for bgpu's own.
      export BLOOM_GOLDEN_CPU=1 BGPU_BACKEND=vulkan BLOOM_VULKAN_INFO=1 BGPU_INFO=1
      hr "Bloom's Vulkan unit tests on lavapipe (Windows), validation layer required"
      (
        cd native/bgpu
        BGPU_VULKAN_RIG_REQUIRED=1 cargo test --release --features vulkan-backend --lib gpu::vulkan:: \
          > ../../vulkan-results/vulkan-unit.log 2>&1 \
          || { tail -60 ../../vulkan-results/vulkan-unit.log; exit 1; }
      )
      grep -E "^test result" vulkan-results/vulkan-unit.log
      for name in pass::tests::a_cached_pass_clears_its_targets \
        pipeline::tests::a_pipeline_draws_with_a_bind_group_into_a_cached_pass; do
        if ! grep -q "^test gpu::vulkan::$name ... ok\s*$" vulkan-results/vulkan-unit.log; then
          echo "KIT PROVED NOTHING: gpu::vulkan::$name did not run and pass on lavapipe" >&2
          return 2
        fi
      done
      hr "a ray against a known triangle on Bloom's Vulkan (Windows lavapipe), validation layer on"
      (
        cd native/bgpu
        BGPU_REQUIRE_RAY_QUERY=1 BGPU_VALIDATION=1 BGPU_DEBUG=1 \
          cargo test --release --features vulkan-backend --test ray_query_trace \
            --test refit_ordering --test device_negotiation -- --nocapture \
          > ../../vulkan-results/ray-query-native.log 2>&1 \
          || { tail -80 ../../vulkan-results/ray-query-native.log; exit 1; }
      )
      grep -E "^test result|^ray query trace:|^refit ordering|^device negotiation|bloom vulkan: the driver has" \
        vulkan-results/ray-query-native.log
      for line in "^refit ordering, residency sets" "^refit ordering, no residency sets" "^device negotiation: ray queries"; do
        grep -q "$line" vulkan-results/ray-query-native.log \
          || { echo "KIT PROVED NOTHING: '$line' is not in the ray query run's log" >&2; return 2; }
      done
      if ! grep -q "bloom vulkan: validation layer on" vulkan-results/ray-query-native.log; then
        echo "KIT PROVED NOTHING: the ray query test ran without the validation layer" >&2
        return 2
      fi
      if grep "gpu validation:" vulkan-results/ray-query-native.log | grep -v "were not shown"; then
        echo "the ray query test made the validation layer speak (above)" >&2
        return 1
      fi
      hr "the visibility raster on Bloom's Vulkan (Windows lavapipe), draws counted by the GPU"
      (
        cd native/shared
        BLOOM_REQUIRE_COUNTED_DRAWS=1 BGPU_VALIDATION=1 \
          cargo test --release --features vulkan-backend --test visibility_buffer_runtime -- --nocapture \
          > ../../vulkan-results/visibility-runtime-native.log 2>&1 \
          || { tail -80 ../../vulkan-results/visibility-runtime-native.log; exit 1; }
      )
      vis=vulkan-results/visibility-runtime-native.log
      grep -E "^test result|^skip:|visibility raster: counted draws" "$vis" || true
      if grep -q "^skip:" "$vis" || ! grep -q "^test result: ok" "$vis"; then
        echo "KIT PROVED NOTHING: the visibility raster test skipped or gave no result" >&2
        return 2
      fi
      if ! grep -q "bloom vulkan: validation layer on" "$vis"; then
        echo "KIT PROVED NOTHING: the visibility raster test ran without the validation layer" >&2
        return 2
      fi
      if grep "gpu validation:" "$vis" | grep -v "were not shown"; then
        echo "the visibility raster test made the validation layer speak (above)" >&2
        return 1
      fi
      if grep "bloom: renderer device negotiation = " "$vis" | grep -q '"selected_request":"bloom_device_fallback"'; then
        echo "the renderer fell back to its lesser device on Bloom's Vulkan (report in the log)" >&2
        return 1
      fi
      name=visibility_buffer_shading_runtime
      words="$(grep -v '^#' native/shared/tests/visibility_lavapipe_crashes.txt | awk -F' [|] ' -v n="$name" '$1 == n { print $4 }')"
      if [ -z "$words" ]; then
        echo "tests/visibility_lavapipe_crashes.txt has no Windows words (fourth column) for $name" >&2
        return 1
      fi
      hr "tests/$name.rs on Bloom's Vulkan (Windows lavapipe): listed, it must die with: $words"
      # Bloom's Vulkan by name: Bloom's Direct3D 12 is the Windows default.
      ( cd native/shared && cargo test --release --features vulkan-backend --test "$name" -- --nocapture \
          > ../../vulkan-results/visibility-shading-native.log 2>&1 || true )
      log=vulkan-results/visibility-shading-native.log
      grep -E "^test .* (ok|FAILED)$|^test result|panicked|process didn't exit" "$log" || true
      if grep -q "^test result" "$log"; then
        echo "tests/$name.rs is on tests/visibility_lavapipe_crashes.txt and ran to its result: take its Windows words out" >&2
        return 1
      fi
      if ! grep -qF "$words" "$log"; then
        echo "tests/$name.rs did not die with the recorded Windows words ($words) on Bloom's Vulkan" >&2
        tail -20 "$log" || true
        return 1
      fi
      ;;
    target-check)
      cross_crate="${BLOOM_CROSS_CRATE:-}"
      cross_target="${BLOOM_CROSS_TARGET:-}"
      cross_features="${BLOOM_CROSS_FEATURES:-}"
      if [ -z "$cross_crate" ] || [ -z "$cross_target" ]; then
        echo "BLOOM_CROSS_CRATE and BLOOM_CROSS_TARGET are required for target-check" >&2
        return 2
      fi
      case "$cross_crate" in
        android|ios|tvos|visionos|watchos|windows|shared) ;;
        *)
          echo "unsupported cross-target crate: $cross_crate" >&2
          return 2
          ;;
      esac
      case "$cross_target" in
        *-linux-android*)
          android_ndk="${ANDROID_NDK_HOME:-${ANDROID_NDK_LATEST_HOME:-}}"
          if [ -z "$android_ndk" ]; then
            echo "ANDROID_NDK_HOME or ANDROID_NDK_LATEST_HOME is required for Android checks" >&2
            return 2
          fi
          case "$host_os" in
            Linux) android_host="linux-x86_64" ;;
            Darwin) android_host="darwin-x86_64" ;;
            *)
              echo "unsupported Android NDK host: $host_os" >&2
              return 2
              ;;
          esac
          android_api="${BLOOM_ANDROID_API:-24}"
          case "$cross_target" in
            aarch64-linux-android) android_clang="aarch64-linux-android${android_api}-clang" ;;
            x86_64-linux-android) android_clang="x86_64-linux-android${android_api}-clang" ;;
            *)
              echo "unsupported Android Rust target: $cross_target" >&2
              return 2
              ;;
          esac
          android_bin="$android_ndk/toolchains/llvm/prebuilt/$android_host/bin"
          android_cc="$android_bin/$android_clang"
          if [ ! -x "$android_cc" ]; then
            echo "Android compiler not found: $android_cc" >&2
            return 2
          fi
          target_env="$(printf '%s' "$cross_target" | tr '-' '_')"
          target_env_upper="$(printf '%s' "$target_env" | tr '[:lower:]' '[:upper:]')"
          export "CC_${target_env}=$android_cc"
          export "CXX_${target_env}=${android_cc}++"
          export "AR_${target_env}=$android_bin/llvm-ar"
          export "CARGO_TARGET_${target_env_upper}_LINKER=$android_cc"
          export ANDROID_PLATFORM="android-$android_api"
          ;;
      esac
      hr "bloom-$cross_crate: cargo check ($cross_target)"
      cargo_args=(check --locked --target "$cross_target" --no-default-features)
      if [ -n "$cross_features" ]; then
        cargo_args+=(--features "$cross_features")
      fi
      ( cd "native/$cross_crate" && cargo "${cargo_args[@]}" )
      ;;
    example-compile)
      hr "compile every canonical TypeScript example"
      python3 tools/ci/compile_examples.py
      ;;
    quality-check)
      hr "validate quality manifest, assets, and approved baselines"
      python3 tools/quality/run.py check
      ;;
    quality-faults)
      hr "prove seeded quality regressions are detected"
      python3 tools/quality/run.py faults \
        --out "${BLOOM_QUALITY_FAULTS_OUT:-tools/quality/out/ci-faults}" \
        --timeout "${BLOOM_QUALITY_TIMEOUT:-900}"
      ;;
    quality-run)
      if [ -z "${BLOOM_QUALITY_MACHINE_CLASS:-}" ]; then
        echo "BLOOM_QUALITY_MACHINE_CLASS is required for hardware quality runs" >&2
        return 2
      fi
      quality_suite="${BLOOM_QUALITY_SUITE:-full}"
      quality_out="${BLOOM_QUALITY_OUT:-tools/quality/out/ci-hardware}"
      hr "run '$quality_suite' quality suite on $BLOOM_QUALITY_MACHINE_CLASS"
      if [ -n "${BLOOM_QUALITY_CASE:-}" ]; then
        python3 tools/quality/run.py run "$quality_suite" \
          --case "$BLOOM_QUALITY_CASE" \
          --machine-class "$BLOOM_QUALITY_MACHINE_CLASS" \
          --out "$quality_out" \
          --host-idle-timeout "${BLOOM_QUALITY_HOST_IDLE_TIMEOUT:-120}" \
          --timeout "${BLOOM_QUALITY_TIMEOUT:-1800}"
      else
        python3 tools/quality/run.py run "$quality_suite" \
          --machine-class "$BLOOM_QUALITY_MACHINE_CLASS" \
          --out "$quality_out" \
          --host-idle-timeout "${BLOOM_QUALITY_HOST_IDLE_TIMEOUT:-120}" \
          --timeout "${BLOOM_QUALITY_TIMEOUT:-1800}"
      fi
      ;;
    fractional-native-throughput)
      throughput_out="${BLOOM_PROFILE_FRACTIONAL_TAA_OUT:-tools/quality/out/ci-fractional-native-throughput}"
      if [ "${throughput_out#/}" = "$throughput_out" ]; then
        throughput_out="$ROOT/$throughput_out"
      fi
      hr "qualify fractional 0.75 throughput against native 1.0"
      (
        cd native/shared
        BLOOM_PROFILE_FRACTIONAL_TAA_OUT="$throughput_out" \
        BLOOM_PROFILE_FRACTIONAL_TAA_FRAMES="${BLOOM_PROFILE_FRACTIONAL_TAA_FRAMES:-600}" \
        BLOOM_PROFILE_FRACTIONAL_TAA_PAIRS="${BLOOM_PROFILE_FRACTIONAL_TAA_PAIRS:-3}" \
        BLOOM_PROFILE_FRACTIONAL_TAA_MIN_ADVANTAGE="${BLOOM_PROFILE_FRACTIONAL_TAA_MIN_ADVANTAGE:-0.05}" \
        BLOOM_PROFILE_FRACTIONAL_TAA_CAMERA_STEP="${BLOOM_PROFILE_FRACTIONAL_TAA_CAMERA_STEP:-0.002}" \
        cargo test --release --test golden_render \
          quality_presets::profile_fractional_taa_native_advantage \
          -- --exact --ignored --nocapture
      )
      ;;
    virtual-geometry-stress)
      if [ -z "${BLOOM_VIRTUAL_STRESS_PLATFORM:-}" ] || [ -z "${BLOOM_VIRTUAL_STRESS_BACKEND:-}" ]; then
        echo "BLOOM_VIRTUAL_STRESS_PLATFORM and BLOOM_VIRTUAL_STRESS_BACKEND are required" >&2
        return 2
      fi
      vg_stress_out="${BLOOM_VIRTUAL_STRESS_OUT:-tools/quality/out/ci-virtual-geometry}"
      vg_stress_work="${BLOOM_VIRTUAL_STRESS_WORK:-${RUNNER_TEMP:-/tmp}/bloom-virtual-geometry-stress}"
      hr "run 10M virtual-geometry stress on $BLOOM_VIRTUAL_STRESS_BACKEND"
      python3 tools/quality/virtual_geometry_stress.py \
        --platform "$BLOOM_VIRTUAL_STRESS_PLATFORM" \
        --backend "$BLOOM_VIRTUAL_STRESS_BACKEND" \
        --work "$vg_stress_work" \
        --out "$vg_stress_out"
      ;;
    bgpu-metal-tests)
      # bgpu's GPU tests on Bloom's Metal: the lavapipe kit runs the same tests on Vulkan only, so a
      # Metal-only gap (the constant blend factors once panicked at pipeline creation) went unseen.
      hr "bgpu's GPU tests on Bloom's Metal"
      mkdir -p metal-results
      (
        cd native/bgpu
        BGPU_TESTS_REQUIRED=1 \
          cargo test --release --lib -- --nocapture gpu::clear_tests gpu::mapping_tests gpu::error_scope_tests gpu::resolve_tests gpu::layout_tests gpu::stencil_tests gpu::occlusion_tests gpu::blend_tests \
          > ../../metal-results/bgpu-tests.log 2>&1 \
          || { grep -E "integer clears|mapping|error scopes|resolve|automatic layout|stencil|occlusion|blend constant|panicked|expected" ../../metal-results/bgpu-tests.log | head -20; exit 1; }
      ) || return 1
      for line in "^integer clears: ok$" "^resolve: ok$" "^automatic layout: ok$" "^stencil: ok$" "^stencil d32s8: ok$" "^occlusion: ok$" "^blend constant: ok$"; do
        grep -q "$line" metal-results/bgpu-tests.log \
          || { echo "KIT PROVED NOTHING: '$line' is not in the Metal run's log" >&2; return 2; }
      done
      ;;
    headless-capture)
      hr "a BLOOM_HEADLESS=1 macOS run (no pixel-exact) writes its capture"
      python3 tools/quality/headless_capture.py \
        --out "${BLOOM_HEADLESS_CAPTURE_OUT:-tools/quality/out/ci-headless-capture}"
      ;;
    *)
      echo "unknown component: $CURRENT_COMPONENT" >&2
      return 2
      ;;
  esac
  append_completed "$CURRENT_COMPONENT"
}

for component in $COMPONENTS; do
  run_component "$component"
done

CURRENT_COMPONENT=""
hr "OK — '$LANE' lane passed"
