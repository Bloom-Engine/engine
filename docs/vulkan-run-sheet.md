# Vulkan backend: run sheet for a Windows and a Linux computer

What to run on a computer with a real Vulkan driver, and what to send back. Today this measures the reference
(wgpu's own Vulkan backend); the same commands will measure Bloom's Vulkan backend once it draws, with one more
feature named in the last section. About 20 minutes per computer.

## Before

- Rust stable (the Mac ran 1.97.1; send `rustc --version` with the results), git, a C++ compiler and
  cmake (Jolt is built from source).
- The Vulkan SDK, for the validation layer and `spirv-val`: <https://vulkan.lunarg.com>. `vulkaninfo --summary` must
  list the GPU and `VK_LAYER_KHRONOS_validation`.
- The branch `vulkan-backend`, with `git submodule update --init native/third_party/JoltPhysics`.
- Windows: `set INTERPROCEDURAL_OPTIMIZATION=OFF` before building (see `CLAUDE.md`).

Everything below runs in `native/shared`. `WGPU_BACKEND=vulkan` matters on Windows, where wgpu otherwise picks
DirectX 12. A test fails if no Vulkan adapter is found; it no longer skips.

## 0. Which GPU and driver (one minute)

```sh
WGPU_BACKEND=vulkan cargo test --release --test golden_render golden_lit_primitives_3d -- --nocapture
```

(PowerShell: `$env:WGPU_BACKEND="vulkan"` first, then the `cargo test` part.) It must print a line such as
`golden adapter: NVIDIA GeForce RTX 4070 (Vulkan, DiscreteGpu), driver NVIDIA 560.94` and `1 passed`. Stop here if the
adapter is not the GPU meant, if the backend is not Vulkan, or if the test fails with "no adapter of that backend
was found": the rest would measure the wrong thing. Send that line with the results.

**The PowerShell lines on this sheet were written on a Mac and have not been run.** If one fails, the Linux line
beside it says what it is meant to do.

## 1. Golden tests, three times

Linux:

```sh
for run in a b c; do
  mkdir -p frames/$run
  WGPU_BACKEND=vulkan BLOOM_FRAME_DUMP_DIR=$PWD/frames/$run \
    cargo test --release --test golden_render -- --test-threads=2 > frames/$run.log 2>&1
done
python3 ../../tools/compare_frames.py frames/a frames/b --noise frames/c > frames/compare.txt
```

Windows (PowerShell):

```powershell
foreach ($run in "a","b","c") {
  New-Item -ItemType Directory -Force frames\$run | Out-Null
  $env:WGPU_BACKEND="vulkan"; $env:BLOOM_FRAME_DUMP_DIR="$PWD\frames\$run"
  cargo test --release --test golden_render -- --test-threads=2 *> frames\$run.log
}
python ..\..\tools\compare_frames.py frames\a frames\b --noise frames\c > frames\compare.txt
```

On the Mac the reference needed one test per process (a crash in MoltenVK after a failed test). A real driver should
not need that. If a run dies with a crash instead of a test result, say so and send the log.

## 2. Golden tests once more, with the validation layer

```sh
WGPU_BACKEND=vulkan WGPU_VALIDATION=1 WGPU_DEBUG=1 \
  cargo test --release --test golden_render -- --test-threads=1 --nocapture > frames/validation.log 2>&1
grep -o "gpu validation: [A-Z]*: [A-Z]* \[[A-Za-z0-9_-]*" frames/validation.log | sort | uniq -c > frames/validation.txt
```

(PowerShell: set the three variables with `$env:`, and send `frames\validation.log` whole; the count is made here.)

Expected from the Mac, to compare: errors about objects not destroyed at the end of a test, warnings about a vertex
attribute the shader does not use, and in two tests a copy from a buffer that is already destroyed. Not expected on
a real driver: the "vertexAttributeAccessBeyondStride" errors, which are a rule for MoltenVK only.

## 3. Frame times

```sh
cargo build --release --manifest-path ../../tools/render-perf/Cargo.toml
for w in static-ultra visibility-layered-overdraw material-draws; do
  WGPU_BACKEND=vulkan ../../tools/render-perf/target/release/bloom-render-perf \
    --workload $w --width 1280 --height 720 --warmup 120 --frames 300 --out frames/perf-$w.json
done
```

Instructions per frame, the number the Mac's gates use, are counted on macOS only. On Windows and Linux the report
has milliseconds, which confirm and do not decide. A millisecond figure means something only against the other
backend on the same computer in the same sitting: once Bloom's backend draws, run the two builds in turn, three
rounds each (reference, native, reference, native...), with nothing else running, and compare the medians. Between
computers, or between days, the numbers are not comparable.

## Send back

`frames/*.log`, `frames/compare.txt`, `frames/validation.txt` (or the log), `frames/perf-*.json`, and the output of
`vulkaninfo --summary`. The frames themselves only if `compare.txt` names frames that differ: then the two runs'
copies of those frames.

## What the answers settle

- Which frames differ between runs on a real driver (on the Mac: 10 of 1,782).
- Whether the reference is silent under validation on a real driver, and whether the copy from a destroyed buffer
  shows there too.
- Whether `probe_temporal_pipeline` compiles with naga's zero-initialisation of workgroup memory, which MoltenVK could
  not translate. Off the Mac the reference always runs with it on.
- Whether the driver accepts the two shaders in which naga puts a stride on a workgroup array (`probe_temporal`,
  `card_light_hw`), which `spirv-val` rejects.

## Later, for Bloom's own backend

The same three steps with `--features vulkan-hybrid` (not there yet) and `BLOOM_NATIVE_PASSES` naming the passes
recorded by Bloom, compared frame by frame with the runs above.
