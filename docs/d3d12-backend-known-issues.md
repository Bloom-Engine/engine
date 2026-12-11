# Direct3D 12 backend: known issues

Found while building Bloom's own Direct3D 12 backend (#278, branch `d3d12-backend`, feature
`d3d12-backend`, off by default) and written down instead of fixed, unless a line says
otherwise. Each says where it was seen and what was not checked. Seen on one computer: an AMD
Radeon 760M (integrated, driver 32.0.12033.1030), Windows 11 build 26300, DXC 1.8, without
administrator rights.

## Decisions

- **DXC, not FXC.** FXC writes shader model 5.1 at most (no wave operations, no ray queries,
  no 16-bit types), is frozen, and fails on loops it cannot unroll where DXC does not
  (`textureSample` in a loop, X3511). DXC writes DXIL for 6.0 and later and is what wgpu's
  Direct3D 12 backend uses on Windows today. A game ships neither: it ships DXIL in the pack.
  The reasoning in full is at the top of `native/shared/src/gpu/d3d12/cook.rs`.
- **Two shader models per pack: 6.0 and 6.8.** 6.8 where the device has it: there a vertex
  shader reads where a draw starts from the system (`SV_StartVertexLocation`,
  `SV_StartInstanceLocation`). Below it, 6.0. `BLOOM_D3D12_SHADER_MODEL=6.0` takes 6.0 on any
  device, to test that variant.
- **#269, `first_instance` of indirect draws:**
  - In 6.8 an indirect draw is the engine's arguments as they are, with a command signature
    of a draw alone; the GPU gives the shader the first instance.
  - Below 6.8, naga's first vertex and instance are root constants. A command signature per
    root signature sets them from each record: [3 constants, draw]. A small compute shader,
    recorded before the pass, writes those records from the engine's arguments into scratch
    memory of the encoder (`native/indirect.rs`).
  - Checked by `tests/indirect_first_instance.rs` (8 draws, many at once, one at a time and
    5 of 8 counted by the GPU, plain and indexed) on both models. With the first instance zeroed on purpose, it fails as
    #269 describes ([1, 0, 0, 0, 0, 0, 0, 0]).
  - `native/windows` keeps GPU-driven submission on with this backend; the override that
    turns it off on wgpu's DX12 is compiled out with the feature.
  - Indirect draws with a count buffer (`MULTI_DRAW_INDIRECT_COUNT`) are offered, with the
    first instance kept, on both shader models: the renderer takes the same counted path as
    on wgpu, where #269 drops it.
- **Ray queries (DXR): only on wgpu.** Bloom's Vulkan backend has none, so this backend has
  none either (`native/rays.rs`). The golden tests that need them skip.
- **Zeroing at first use.** A buffer or texture is zeroed by the first submission after it is
  made, unless all of it was written before. A partial `write_buffer` or `write_texture`
  zeroes first. Workgroup memory is zeroed in the shader, as wgpu does.
  - The proof: the feature `d3d12-garbage` fills new memory with a pattern when it is made.
    With it, the golden suite is as without it. With it and `BLOOM_D3D12_SKIP_ZEROING=1`,
    22 tests fail and 1,345 of 1,507 frames differ.
- **DXC two at a time** (`BLOOM_D3D12_DXC_AT_ONCE` sets another number), when shaders are
  compiled in the process. Each compile holds tens of MiB while it runs. On static-ultra:

  | Compiles at once | Peak private memory | Time to 60 frames |
  |---|---|---|
  | 1 | 1035–1055 MiB | 4.2–5.5 s |
  | 2 | 1066–1074 MiB | 2.8 s |
  | 4 | 1085–1096 MiB | 2.1 s |
  | as many as the prewarm threads | 1121–1134 MiB | 1.7 s |
  | wgpu's Direct3D 12 | 1081 MiB | 1.4 s |

  A game that ships a cooked pack compiles nothing.
- **A barrier for all memory only where a command needs one** (`native/recorder.rs`). Each
  barrier still waits for all that came before (`SYNC_ALL`); what changed is where one is
  written. The recorder keeps what the commands since the last one used and whether they
  wrote it: bind groups list their buffers and storage textures when made, a render pass adds
  its vertex, index and indirect buffers, copies name their ends. A command that writes what
  those used, or uses what they wrote, gets one. Sampled textures are left to their layout
  barriers. A command that does not say what it uses (zero fills, the fix-up of 6.0) gets one
  before and after; a recorder's first command always gets one. Before, every dispatch, copy
  and pass got one: 0.1 ms a frame on material-draws, its whole gap to wgpu.
- **A render pass is recorded on a tape** (`native/tape.rs`) and written into the open
  command list when it ends, after its barriers. Before, each pass had a list of its own so
  that its barriers could go at the end of the list before: a list per pass cost about 1.5 %
  of a frame and halved what end_frame costs on the CPU when it went.
- **Each shader stage is compiled once per process** (`cook::cook_entry`): DXIL kept by
  (HLSL, entry point, profile), as wgpu's DX12 backend keeps its shader cache; pipelines
  share stages, and a third of the compiles were repeats. Cooking reads the shader module as
  it was parsed when made, not the WGSL again.
- **Freed when no longer used.** A buffer or texture dropped while nothing can use it is
  freed before the next one is made. Before this, everything dropped before the first
  submission waited for it: the quality preset's new targets sat beside the old ones, and
  the peak was 260 MiB higher.

## The debug layer

- **Not run.** On this computer the Direct3D 12 debug layer does not load. Both the system's
  and the Agility SDK's (1.616.1 and 1.621.0, through `BLOOM_D3D12_AGILITY`) fail with
  0x887A002D, "the SDK component is missing or mismatched". Installing the Graphics Tools
  optional feature needs administrator rights, which this run did not have. So **the gate's
  "debug layer with GPU-based validation silent" was not checked.**
- What was run in its place: `BLOOM_D3D12_CHECK_BARRIERS=1` records each texture barrier on
  its own scratch list and reports any the runtime refuses. Over the golden suite it reports
  none. It found two real faults, both fixed:
  - a global barrier that named depth-stencil writes alongside other accesses;
  - shader-resource access in the depth-read layout.
- `BLOOM_D3D12_DEBUG=1` turns the layer on and `BLOOM_D3D12_GPU_VALIDATION=1` adds GPU-based
  validation, where the layer can be loaded. To be run on a computer with Graphics Tools.

## Tests

- **Two golden tests fail on this computer with either backend:**
  `golden_many_point_lights_clustered_scene` and
  `temporal_history::ssr_quality::ssgi_quality::ssgi_hiz_immediate_scene_produces_finite_indirect_radiance`.
  Not chased: they fail on wgpu's Direct3D 12 too.
- **The library's unit tests do not link on Windows** (Perry's `js_string_from_bytes`), with
  or without the feature. So `cooked::tests::pack_requests`, the cooker of packs, was not run
  here; packs were not part of the measurements.
- **`visibility_buffer_parity` fails on wgpu's Direct3D 12 here** (max difference 2) and
  passes on this backend, on both shader models.

- **147 golden frames of wgpu's have no counterpart here**: all from tests that need ray
  queries (path tracing, hardware GI) and skip without them.

## The gate, against wgpu's Direct3D 12 (DXC) on the same computer and commit

`bloom-render-perf` at 1920×1080, 180 frames of warm-up, 300 measured; the two backends in
ABBA order, 4 runs each, then 2 each with `--profile-passes` for GPU time. Medians, with the
range of the runs in brackets. Instructions cannot be counted without administrator rights,
so the CPU counter is the thread's cycles (`QueryThreadCycleTime`).

| | | wgpu | Direct3D 12 |
|---|---|---|---|
| static-ultra | cycles in `end_frame` | 8.25M [8.14–8.29] | 1.62M [1.49–1.75] |
| | CPU frame, p50 | 7.291 ms [7.255–7.335] | 7.126 ms [7.125–7.185] |
| | GPU frame (profiled) | 6.95 ms [6.94–6.97] | 6.82 ms [6.81–6.82] |
| | peak private memory | 1081 MiB [1078–1086] | 1067 MiB [1056–1075] |
| | working set | 419 MiB | 169 MiB |
| | GPU memory (DXGI, this process) | 828 MiB | 667 MiB |
| material-draws | cycles in `end_frame` | 7.34M [7.16–8.02] | 2.13M [1.96–2.21] |
| | CPU frame, p50 | 4.749 ms [4.718–4.987] | 4.694 ms [4.674–4.696] |
| | GPU frame (profiled) | 4.03 ms [4.01–4.04] | 3.97 ms [3.95–3.99] |
| | peak private memory | 1089 MiB [1085–1091] | **1092 MiB [1085–1094]** |
| | working set | 427 MiB | 169 MiB |
| | GPU memory | 829 MiB | 692 MiB |
| visibility-layered-overdraw | cycles in `end_frame` | 21.7M [21.6–22.2] | 16.6M [15.8–16.8] |
| | CPU frame, p50 | 5.451 ms [5.447–5.462] | **5.587 ms [5.574–5.598]** |
| | GPU frame (profiled) | 7.40 ms [7.29–7.50] | 6.04 ms [5.99–6.10] |
| | peak private memory | 2018 MiB [2015–2019] | 1127 MiB [1126–1128] |
| | working set | 1087 MiB | 231 MiB |
| | GPU memory | 1725 MiB | 695 MiB |

The CPU frame waits for the oldest of three frames in flight, so it is GPU-bound; the
profiled GPU frame inserts a wait per frame and is the GPU's time alone.

Golden frames: 1662 of 1667 bit-identical; the 5 others
(`motion_producer_audit-procedural_foliage_wind…` 000–004) differ between two runs of wgpu
too.

Where the gate is not met:

- **visibility-layered-overdraw is 2.5 % slower per frame**, with less GPU time when
  profiled. Both backends take `multi_draw_indexed_indirect_count` here. On wgpu's DX12 that
  path loses the first instance (#269): every draw reads `gpu_draws.records[0]`, which is
  wrong and stays in cache. Here each draw reads its own record. Reading the first instance
  costs 0.2 ms a frame on this driver: from the constants instead (dropping it, as wgpu
  does), the frame was 5.40 ms against wgpu's 5.35 in the same session. Reading it from an
  identity vertex buffer per instance instead of `SV_StartInstanceLocation` cost the same.
  The fix-up of shader model 6.0 is slower still. So the number compares a right frame with a
  wrong one; no way to read the first instance for less was found.
- **Peak private memory on material-draws** is 1092 MiB against 1089, the ranges overlapping
  (1085–1094 against 1085–1091). The peak comes while shaders compile, two at a time
  (below); three or four at a time start faster and peak at 1111–1129 MiB. After the
  compiles the process holds less than wgpu's: after 1,600 frames 805 MiB against 1010.
- **The debug layer was not run** (above).

Startup, whole runs of 60 frames without a pack: static-ultra 1.9 s against wgpu's 1.5,
material-draws 1.7 against 1.3, visibility-layered-overdraw 4.2 against 2.1. Before the
cache of compiled stages (above) it was 2.9, 2.7 and 5.7 s.

## The window (`native/windows`)

- **Checked:** a small game built by Perry with `native/windows` on `d3d12-backend` ran
  40 s on this backend. It went full screen and back (`toggleFullscreen`), took 12 resizes
  from outside, a maximise, and minimise and restore twice. It drew at 60 frames a second
  throughout, reported the sizes set, and exited with 0. A screenshot shows the scene; its
  background pixel is the same as the wgpu build's.
- **Not checked:** device lost (it cannot be forced here without administrator tools: a
  removed or reset device is reported as `Lost` by `present`, from reading the code), more
  than one monitor, HDR (not offered).
- **Choosing the backend from a game's `perry.toml` did not work here.**
  `[native-library."bloom"]` or `[native-library."@bloomengine/engine"]` with
  `features = ["d3d12-backend"]`: Perry 0.5.1663 built `native/windows` without the feature
  and printed no line for the override. The test used the feature as a default of
  `native/windows` instead, for that build only. Not chased.

## Not done

- Making this backend the default, removing wgpu, the Xbox: not in scope. Only the swap chain
  needs the desktop (`IDXGIFactory`, `CreateSwapChainForHwnd`, `native/surface.rs`).
- HDR output: the swap chain is SDR only (no colour space is set).
