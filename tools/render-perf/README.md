# Bloom renderer performance qualification

`bloom-render-perf` runs a fixed Ultra static scene through the production
headless renderer. Its primary P50/P95/P99 `cpu_render_submit_ms` measurement
covers the complete fixed renderer frame: `begin_frame`, renderer draw/light
submission, and `end_frame`, before any FPS cap. This includes upload work done
by renderer API setters instead of starting the clock after that work.
`cpu_prepare_ms` and `cpu_end_frame_ms` are also emitted as diagnostics. The
tool disables Bloom's unrelated default audio/physics/model-loading features
so comparison worktrees do not depend on optional submodules and both
revisions compile the same renderer-only workload.

Device creation uses the engine's production bounded negotiation and fallback
path. Every report embeds the complete adapter, renderer-tier/path, granted
feature/limit, selected device request, and fallback-cause snapshot under
`adapter`; a performance number without that capability evidence is not a
qualified result.

Every report has `uploads`: the bytes each measured frame handed to the queue's
buffer and texture writes, counted by the backend (`gpu::uploaded_bytes`, one
relaxed atomic add per write, so the timings stay evidence). The data as
given, before any row padding a backend adds. Until issue 402 these came from
wgpu's API trace (`--trace-dir`), which went with wgpu; reports from then carry
`trace_submit_count` and `timing_includes_trace_io` instead of
`measured_frames`.

When the tool is cherry-picked onto an older comparison revision, set
`BLOOM_RENDER_PERF_ENGINE_REVISION` to that engine commit so the JSON preserves
the actual code-under-test identity rather than the instrumentation commit.

```sh
cargo run --release --manifest-path tools/render-perf/Cargo.toml -- \
  --width 1920 --height 1080 --warmup 180 --frames 300 \
  --out tools/quality/out/render-perf/1080p.json
```

The workload defaults to `--quality-preset 4`. Use
`--quality-preset 0..4` to measure a complete tier, or add
`--render-scale 0.15..1.0` after the preset to compare renderer revisions at
an identical shading resolution. Reports record both the requested preset and
the effective scale, plus the renderer-path/resource snapshot taken after the
measured window.

## Visibility-buffer A/B workloads

The default `static-ultra` workload uses immediate geometry and therefore does
not qualify the retained GPU-driven visibility path. Two explicit retained
workloads exercise that path with the same 32x18 opaque grid:

- `visibility-low-overdraw` submits one layer (576 draws);
- `visibility-layered-overdraw` submits eight depth-separated layers (4,608
  draws), with the front layer covering the same screen area.

Run matched uncapped, timestamped processes because
`BLOOM_VISIBILITY_BUFFER` is selected during renderer initialization:

```sh
BLOOM_VISIBILITY_BUFFER=off cargo run --release \
  --manifest-path tools/render-perf/Cargo.toml -- \
  --width 1920 --height 1080 --warmup 180 --frames 300 \
  --quality-preset 0 --render-scale 1.0 \
  --workload visibility-low-overdraw --profile-passes \
  --out tools/quality/out/visibility-perf/low-off.json

BLOOM_VISIBILITY_BUFFER=shade cargo run --release \
  --manifest-path tools/render-perf/Cargo.toml -- \
  --width 1920 --height 1080 --warmup 180 --frames 300 \
  --quality-preset 0 --render-scale 1.0 \
  --workload visibility-low-overdraw --profile-passes \
  --out tools/quality/out/visibility-perf/low-shade.json
```

Repeat for `visibility-layered-overdraw` and use an alternating order (ABBA)
when making a performance claim. The report's `workload`, capability snapshot,
GPU-driven draw counts, visibility runtime state, `gpu_frame_*`,
`depth_prepass`, and `main_hdr_pass` fields are the qualification contract.
Shade mode folds ID rasterization into `depth_prepass` and visibility PBR into
`main_hdr_pass`, so compare those complete pass totals; there is deliberately
no artificial pass split merely to make the two stages easier to time.

## Foliage and crowd workloads

Two workloads stand in for an open-world street. Both draw 160 walking skinned
figures, 100 domed houses of 16k vertices each, and height fog. They light the
scene with the sun's cascades and four shadowed lamps, and SSGI is on.

- `foliage-crowd` adds four instanced cut-out grass materials that read the
  impulse field (`reads_impulse`). The field is 512 texels over 128 m, and the
  walkers press it with 40 splats a frame.
- `crowd` has no grass, no splats and no impulse-field call. It measures what a
  game that does not use the field pays for it.

Neither sets a foliage interactor or a bent model. The fog is height fog with
a falloff of 0.05 a metre, from the camera. `--fog-start D0,RAMP` starts it D0
metres out, rising over RAMP metres (`setFogStart`). `--fog-falloff F` sets the
falloff, and 0 is uniform fog. Run them with
`--profile-passes` and alternate the revisions in a matched, rotated order.
On a busy machine, compare the per-pass GPU means pair by pair.

```sh
cargo run --release --manifest-path tools/render-perf/Cargo.toml -- \
  --workload crowd --warmup 120 --frames 300 --profile-passes \
  --out tools/quality/out/render-perf/crowd.json
```

`--character-tiles COUNT,RANGE` reserves COUNT character shadow tiles before the renderer exists
and uses them for the characters within RANGE metres (`setCharacterShadowCapacity`,
`setCharacterShadows`). The report prints how many tiles the last frame drew and their texels a
side. In `crowd` each walker has its own pose and is a character of its own; range 0 has none in
range. (Before the figure's animation was loaded they shared one pose and one tile: older numbers
of this workload do not compare.) `--figure-at D` draws one figure alone, D metres ahead of a
still camera, by the four lamps: tiles on and off at 0.8, 2.2 and 5 m measure what a tile costs
with its size. `--figures N` stands N side by side, `--figure-detail N` cuts each triangle into N x N,
`--sun X,Y,Z` sets the direction toward the sun, and `--figure-proxy` gives the figure a coarse
`_ray_proxy`, which the others' tiles and the lamps draw in its place. `--full-tiles` draws the tiles
as if no figure had a proxy, and one for a figure out of the picture too, for comparisons.
