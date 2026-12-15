# Direct3D 12 backend: known issues

Found while building Bloom's own Direct3D 12 backend (#278, feature `d3d12-backend`) and
written down instead of fixed, unless a line says otherwise. **The default backend of Windows**
since issue 329, A5: run on x86_64 with MSVC, compiled only on ARM64 and the GNU toolchain
(`docs/gpu-interface.md`, the Windows rows); wgpu, which a game could name instead, is gone (issue 402). Each says where it was seen and what was not checked. Seen on one computer: an AMD
Radeon 760M (integrated, driver 32.0.12033.1030), Windows 11 build 26300, DXC 1.8, without
administrator rights (Graphics Tools, for the debug layer, were installed by the owner).

## Decisions

- **DXC, not FXC.** FXC writes shader model 5.1 at most (no wave operations, no ray queries,
  no 16-bit types), is frozen, and fails on loops it cannot unroll where DXC does not
  (`textureSample` in a loop, X3511). DXC writes DXIL for 6.0 and later and is what wgpu's
  Direct3D 12 backend uses on Windows today. A game ships neither: it ships DXIL in the pack.
  The reasoning in full is at the top of `native/bgpu/src/gpu/d3d12/cook.rs`.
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
  - Checked by `native/bgpu/tests/indirect_first_instance.rs` (8 draws, many at once, one at a time and
    5 of 8 counted by the GPU, plain and indexed) on both models. With the first instance zeroed on purpose, it fails as
    #269 describes ([1, 0, 0, 0, 0, 0, 0, 0]).
  - `native/windows` keeps GPU-driven submission on with this backend; the override that
    turns it off on wgpu's DX12 is compiled out with the feature.
  - Indirect draws with a count buffer (`MULTI_DRAW_INDIRECT_COUNT`) are offered, with the
    first instance kept, on both shader models: the renderer takes the same counted path as
    on wgpu, where #269 drops it.
- **Ray queries (DXR 1.1, inline): on by default, off with `BLOOM_D3D12_RAYS=0`** (issue 329,
  A3), as on Bloom's Vulkan. The renderer's ray paths ran in a game on this backend on
  14 December 2026: `examples/pbr-spheres` (`--path-tracing 2`, and Lumen with hardware GI),
  headless on a Radeon 760M, gave frames bit-identical to the same game on wgpu's DX12 (0 of
  531,152 pixels differ in each). On Windows the platform crate still asks for a device with
  ray queries only when the game opts into hardware GI (`BLOOM_HW_GI=1`, `BLOOM_PT`, `--pt`),
  on either backend. Offered where the device has raytracing tier 1.1 and shaders are cooked for
  6.8 (not in the 6.0 variant: `RayQuery` needs 6.5). `native/rays.rs`: structures in buffers
  made in their lifelong state, builds of meshes then a barrier then the scene then a barrier,
  instances packed in their order as on Vulkan and Metal. On a Radeon 760M:
  `ray_query_trace` passes (hit at t = 3, custom data 7, barycentrics 0.25, a miss), the debug
  layer with GPU-based validation silent; the golden suite with rays offered captures 147
  ray-traced frames more (path tracing, hardware SSGI, transmission GI, layered path
  tracing), every one bit-identical to wgpu's DX12 with DXC on the same GPU.
  With rays offered, `limits()` reports Direct3D 12's maxima for acceleration structures:
  at 0 the renderer's preferred request failed and it fell back to a device without rays.
  `ray_query_negotiation` makes the request as the renderer does and needs
  `bloom_device_preferred`; it fails with those limits at 0. The golden suite's ray tests
  pass under the debug layer, and the smaller ones under GPU-based validation, with no
  error; the layer's only words are its list of live objects at exit, of the suite's
  ray-traced device, which lives in a `static`.
  Not done: compaction (`ALLOW_COMPACTION` is passed to the build, nothing compacts), and
  transforms of meshes (`transform_buffer`: nothing has one).
- **Zeroing at first use.** A buffer or texture is zeroed by the first submission after it is
  made, unless all of it was written before. A partial `write_buffer` or `write_texture`
  zeroes first. Workgroup memory is zeroed in the shader, as wgpu does.
  - The proof: the feature `d3d12-garbage` fills new memory with a pattern when it is made.
    With it, the golden suite is as without it. With it and `BGPU_MEASURE_SKIP_ZEROING=1` (and the
    `measure` feature), 22 tests fail and 1,345 of 1,507 frames differ.
- **DXC two at a time** (`BGPU_MEASURE_DXC_AT_ONCE`, with the `measure` feature, sets another
  number), when shaders are compiled in the process. Each compile holds tens of MiB while it runs. On static-ultra:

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

- **Run, with GPU-based validation, over the whole golden suite on both shader models:
  silent.** Graphics Tools were installed for it (they need administrator rights; the
  Agility SDK's layer, 1.616.1 and 1.621.0, still fails with 0x887A002D without them).
  `BLOOM_D3D12_DEBUG=1 BLOOM_D3D12_GPU_VALIDATION=1`, `--test-threads=2`. On 6.0 and on 6.8:
  - 99 passed, and the one that fails on wgpu too failed;
  - not one message from the layer: no corruption, error or warning, and none from GPU-based
    validation.

  The indirect and visibility-buffer tests are silent on both models too.
- **What the first run found, fixed:**
  - **Error 925, 222 times:** a pipeline whose colour targets are all `None` was made with
    `NumRenderTargets` 1 and an UNKNOWN format. The count now runs to the last target that
    is there (`native/objects.rs`). The frames are unchanged: 1664 of 1669 bit-identical to
    wgpu's, as before.
  - **Warnings 820 and 821** (18,386): a clear of a target made without a clear value. The
    interface gives no clear value when a texture is made, so every clear raised them. wgpu's
    DX12 drops the same two (`wgpu-hal`, `auxil/dxgi/exception.rs`), and this backend now
    drops them too.
- **The layer's message cost moves time-based tests.** `procedural_foliage_wind…` takes its
  wind from the clock (a 20 ms sleep per frame). Under GPU-based validation, in the first
  full run, it saw no motion (`moving_pixels=0`) and failed. Alone it passed, with 3,569 and
  5,225 moving pixels against about 7,290 without the layer, and it passed in the three full
  runs after. Not a fault of the backend.
- `BLOOM_D3D12_CHECK_BARRIERS=1`, the stand-in used before the layer could load, still
  reports nothing. It found two real faults earlier, both fixed:
  - a global barrier that named depth-stencil writes alongside other accesses;
  - shader-resource access in the depth-read layout.

## Tests

- **One golden test fails on this computer with either backend:**
  `temporal_history::ssr_quality::ssgi_quality::ssgi_hiz_immediate_scene_produces_finite_indirect_radiance`.
  Not chased: it fails on wgpu's Direct3D 12 too. (`golden_many_point_lights_clustered_scene`
  failed the same way until main's far-light fix; since the merge it passes on both.)
- **The library's unit tests do not link on Windows** (Perry's `js_string_from_bytes`,
  called by `ffi::guard`), with or without the feature. They were run here with
  `RUSTFLAGS="-C link-arg=/FORCE:UNRESOLVED"`, for the check only: the tests under `gpu::`
  pass, and `pack_requests` (the ignored test step 4c of RFC 0004 removed) made the pack below.
- **`motion_producer_audit::procedural_foliage_wind…` is not the same twice.** Its 5 frames
  differ between two runs of the same backend, wgpu's as well as this one (up to 141 levels
  on 17 % of the pixels). Every comparison below counts them as differing.
- **The visibility runtime and shading tests skipped on this backend until 101153e1.** It did
  not offer `PRIMITIVE_INDEX`, so they said "primitive-index-unavailable", and earlier lines
  here that called them passed counted the skip. Offered now. That showed a signature
  mismatch: naga sorts `SV_PrimitiveID` first among a fragment's inputs, for FXC, which gives
  it no register; DXC gives it one, which moves `SV_Position` (the cooker now puts it last,
  `cook::primitive_id_last`). The three visibility tests now pass on 6.0 and 6.8 with counted
  draws, the barrier check and GPU-based validation, the layer silent. wgpu's DX12 passes
  them because the tests make their own device and so compile with FXC.
- **Found in review and not yet fixed** (CodeRabbit on #284; each checked against the code):
  - descriptor limits advertised per stage that the one shared heap cannot hold for two
    such groups at once;
  - a mapped readback is reported `Ok` when the device is lost before the copy finished;
  - a buffer's mapped range is not guarded against a later submission writing it;
  - a compute pass tracks every bound group, also those the current pipeline does not use,
    which can put a texture back in `STORAGE` before a dispatch that samples it;
  - a buffer-texture copy that starts partway into a row can make a footprint wider than
    its pitch;
  - the sampler cache keeps every distinct sampler, so the 2,049th panics even after the
    others were dropped;
  - `Surface::configure` can run queue callbacks while it holds the surface lock;
  - colour attachments with a gap (`[None, Some]`) lose their slot (the engine has none).
- **`visibility_buffer_parity` fails on wgpu's Direct3D 12 here** (max difference 2) and
  passes on this backend, on both shader models.

- **147 golden frames of wgpu's have no counterpart here**: all from tests that need ray
  queries (path tracing, hardware GI) and skip without them.

## Cooked shaders

A game that ships a pack compiles no shader: DXC is not needed, and nothing is compiled
while the game starts.

- **Where a game puts it:** `shaders/d3d12.pack` beside its executable. `native/windows`
  uses it before the first pipeline is made, and says in one line if there is none
  (`use_shipped_cooked_shaders`). `BLOOM_COOKED_SHADERS=<file>` names another, for tests
  (the engine's `gpu_env` makes it the option `shaders.pack`; bgpu reads no variable).
  That lookup is built but was not run in a game: the checks below name the pack with
  `BLOOM_COOKED_SHADERS`.
- **How one is made** (`gpu/cooked.rs` has the steps every backend shares):
  1. Run the game, or the tests, with `BLOOM_COOK_RECORD=<folder>`, once with
     `BLOOM_D3D12_SHADER_MODEL=6.0` and once without. The two models ask for different
     shaders: below 6.8 the first-instance fix-up is a compute shader of its own, and a 6.8
     run never asks for it.
  2. `bloom-cook shaders --target d3d12 --requests <folder> --out <file> --about "<which run>"`
     (built with `--features d3d12-backend`; `--dxc-folder` names DXC's folder). It cooks
     each request in 6.0 and 6.8, and DXC validates and signs each module. (Then the ignored
     test `cooked::tests::pack_requests`, which RFC 0004 step 4c replaced by the tool.)
- **Checked:** the requests of the golden suite and of the indirect and visibility-buffer
  tests, recorded on both models: 329 requests, 330 modules, 5.7 MB, none refused. Then the
  same tests with that pack and `BLOOM_COOK_STRICT=1`, on each model: every shader came
  from the pack (7,340 on 6.0, 7,206 on 6.8), none were compiled in the process, and the
  results matched those without the pack (99 passed, the one above failed). The frames were
  bit-identical to the run without a pack on the same model, except the 5 that never repeat.
  The golden suite took 28 s with the pack and 32–34 s without.
- **The cooker is a tool** since RFC 0004 step 4: `bloom-cook shaders --target d3d12`
  (`tools/bloom-cook`, `--features d3d12-backend`), over `gpu::cook::pack`; DXC's folder is
  `--dxc-folder`. It made the same pack, byte for byte, as the test it replaced (main, run
  49586372582), and the test is gone (step 4c), so the link failure above no longer touches
  cooking.
- **Only Windows can cook a pack.** `d3d12-cook` builds only on Windows: it loads
  `dxcompiler.dll` and `dxil.dll` through the `windows` crate (`LoadLibraryW`,
  `DxcCreateInstance` over COM). The rest is not tied to Windows:
  - naga's HLSL;
  - the request keys;
  - the pack format;
  - the cooker's version, a hash of `cook.rs` and of the HLSL naga writes for a canary.

  DXC is also released for Linux, as `libdxcompiler.so`. Loading it there would need a
  small loader without the `windows` crate. Whether DXC on Linux writes the same, signed
  DXIL was not checked. Until it is, a pack cooked elsewhere is unproven, even though its
  keys would match.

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

Golden frames, shader model 6.8: 1662 of 1667 bit-identical. The 5 others are the foliage
frames that differ between two runs of wgpu too. After merging main (the far-light fix):
1664 of 1669, the same 5 apart.

Golden frames, shader model 6.0 (`BLOOM_D3D12_SHADER_MODEL=6.0`), measured after the merge:
1249 of 1669 bit-identical. Every test passes. Of the 420 that differ:

- 5 are the foliage frames;
- 414 are off by at most 1 level, on at most 0.6 % of their pixels (most 0.002 %);
- 1 is off by 2 levels (`retained_rigid_and_reactive_motion_sequences_bound_trails-018`,
  0.5 % of the pixels).

All are in tests with motion or temporal history. The cause was not chased. 6.0 is DXC's
other target: its DXIL rounds differently in some places, and the history carries a
difference on. So the "bit-identical" of the gate holds on 6.8, which this device has, and
not on 6.0.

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

### Gate 6: again after merging main 246c3743

The same runs, same computer, on the merged branch (both backends built from it):

| | | wgpu | Direct3D 12 |
|---|---|---|---|
| static-ultra | cycles in `end_frame` | 8.50M [8.34–8.83] | 2.02M [1.94–4.02] |
| | CPU frame, p50 | 7.469 ms [7.434–7.503] | 7.394 ms [7.364–7.413] |
| | GPU frame (profiled) | 7.01 ms [6.97–7.04] | 6.93 ms [6.85–7.00] |
| | peak private memory | 1084 MiB [1084–1085] | 1066 MiB [1056–1070] |
| | GPU memory (DXGI) | 828 MiB | 667 MiB |
| material-draws | cycles in `end_frame` | 8.22M [7.43–9.39] | 3.38M [2.69–3.80] |
| | CPU frame, p50 | 4.761 ms [4.745–4.910] | 4.728 ms [4.715–4.856] |
| | GPU frame (profiled) | 4.03 ms [4.02–4.03] | 3.96 ms [3.95–3.97] |
| | peak private memory | 1086 MiB [1085–1087] | **1090 MiB [1081–1100]** |
| | GPU memory (DXGI) | 829 MiB | 692 MiB |
| visibility-layered-overdraw | cycles in `end_frame` | 22.1M [22.0–22.4] | 16.1M [16.0–16.2] |
| | CPU frame, p50 | 5.385 ms [5.384–5.445] | **5.533 ms [5.522–5.535]** |
| | GPU frame (profiled) | 7.36 ms [7.34–7.37] | 6.39 ms [6.34–6.43] |
| | peak private memory | 2019 MiB [2018–2019] | 1127 MiB [1126–1128] |
| | GPU memory (DXGI) | 1725 MiB | 695 MiB |

- **Cycles rose on both backends after the merge.** wgpu rose by 0.25–0.9M, which points
  to more work in main's renderer per frame. On material-draws this backend went from
  2.13M to 3.38M, with a wide range. Two more runs gave 2.52M and 2.68M. Where the rest
  comes from was not split out. It stays well under wgpu's.
- **Peak private memory on material-draws:** 1090 MiB against 1086, the ranges
  overlapping. The two extra runs peaked at 1094 and 1096.
- **Memory held after the run on visibility-layered-overdraw:** 1078 MiB, against 861 in
  gate 5. wgpu holds 1989. The peak is unchanged; the cause was not chased.
- visibility-layered-overdraw is 2.7 % slower per frame, for the reason above.

Startup, whole runs of 60 frames without a pack: static-ultra 1.9 s against wgpu's 1.5,
material-draws 1.7 against 1.3, visibility-layered-overdraw 4.2 against 2.1. Before the
cache of compiled stages (above) it was 2.9, 2.7 and 5.7 s.

## The window (`native/windows`)

- **Checked:** a small game built by Perry with `native/windows` on `d3d12-backend` ran
  40 s on this backend. It went full screen and back (`toggleFullscreen`), took 12 resizes
  from outside, a maximise, and minimise and restore twice. It drew at 60 frames a second
  throughout, reported the sizes set, and exited with 0. A screenshot shows the scene; its
  background pixel is the same as the wgpu build's.
- **Not checked:** more than one monitor, HDR (not offered).
- **Device lost: written from the documentation, unproven.** It cannot be forced here: a
  driver reset (TDR) or `dxcap -forcetdr` needs administrator rights. What the code does:
  - A `Present` that returns `DXGI_ERROR_DEVICE_REMOVED` or `_RESET` prints
    `GetDeviceRemovedReason` and marks the swap chain lost. Every frame after that is
    `Lost`, and the renderer skips it (`draw2d.rs`, `acquire_frame`).
  - A fence of a removed device reads `UINT64_MAX`, as the documentation of
    `GetCompletedValue` says. The queue takes that as everything finished: nothing waits
    forever, and the command pools of a lost device are not used again.
  - The renderer configures the surface again after 1 and every 60 failed frames. On a
    removed device `ResizeBuffers` fails; that is printed, and the frames stay without a
    swap chain.
  - Nothing makes a new device. Direct3D 12 asks for a new device and every object made
    again; Bloom has no such path on any backend (wgpu's ends the same way). A call that
    must succeed (`core::must`), such as making a buffer, panics with the reason, and with
    `panic = "abort"` the game ends there.

  So a lost device leaves a frozen window, or ends the game with a line saying why. It does
  not hang a wait, and it does not recover.
- **Choosing the backend from a game's `perry.toml` did not work here.**
  `[native-library."bloom"]` or `[native-library."@bloomengine/engine"]` with
  `features = ["d3d12-backend"]`: Perry 0.5.1663 built `native/windows` without the feature
  and printed no line for the override. The test used the feature as a default of
  `native/windows` instead, for that build only. Not chased.

## Not done

- Making this backend the default, removing wgpu, the Xbox: not in scope. Only the swap chain
  needs the desktop (`IDXGIFactory`, `CreateSwapChainForHwnd`, `native/surface.rs`).
- HDR output: the swap chain is SDR only (no colour space is set).
