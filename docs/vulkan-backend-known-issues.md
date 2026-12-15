# Vulkan backend: known issues

Found while building the Vulkan backend (branch `vulkan-backend`) and written down instead of fixed, unless a line
says otherwise. Each says where it was seen and what was not checked.

## Tests

- **`golden_many_point_lights_clustered_scene` fails** on gpu-layer d9d976ba and since, on Metal and on wgpu's Vulkan
  backend alike: mean difference 6.9 (tolerance 8), 1.88 % outlier channels (tolerance 1 %).
- **`local_light_shadows::a_wall_shadows_a_scene_node_from_a_local_light` tests nothing in a full run.** It needs the
  high capability tier, which is decided once per process by the first renderer. Run alone it does its work and dumps
  4 frames; in a full run of the suite it prints a skip and passes.
- **A skipped golden test passes.** Fixed for the case that hid a whole run: with `BGPU_BACKEND` set and no adapter of
  that backend, the test now fails. Without `BGPU_BACKEND` a missing adapter is still a pass.
- **Frames that differ between two runs of the same build**, on Metal (11) and on wgpu's Vulkan backend over MoltenVK
  (10 of the same 11, from three runs): `gltf_transmission_uses_physical_retained_and_cached_paths` 001 to 003,
  `motion_producer_audit-procedural_foliage_wind_reconstructs_previous_deformation_velocity` 000 to 004,
  `physical_texcoord_1_matches_between_retained_cached_shadow_and_reactive_paths` 002,
  `physical_transmission_casts_a_bounded_colored_directional_shadow` 001, and on Metal only
  `physical_transmission_gi_specialization_runs_on_software_sdf` 000.
- **The golden run leaves `native/shared/pt_geo_debug.txt` behind**, untracked.
- **`tools/check-file-lines.js` reports 7 files over the limit** on gpu-layer d9d976ba.

## wgpu's Vulkan backend as the reference, on a Mac

Run with the feature `vulkan-reference` and `BGPU_BACKEND=vulkan`, over MoltenVK 1.4.2.

- **One test per process.** In one process, after a test has failed, the next device creation crashes inside MoltenVK
  or Apple's driver (seen twice, at the tonemap LUT's submit). Not chased.
- **Workgroup memory is not zeroed by naga in this build.** MoltenVK cannot translate naga's zero-initialisation of a
  workgroup array of `vec3` (`probe_temporal_pipeline`): its Metal source names `gl_WorkGroupSize` without declaring
  it. The feature turns the zero-initialisation off in compute pipelines. No engine shader depends on it: the Metal
  frames are the same with it off (1,767 of 1,778 bit-identical, the 11 unstable ones, no other). On a real driver
  the reference runs with it on.
- **Metal's frames are not Vulkan's.** 901 of 1,778 frames differ between wgpu on Metal and wgpu on Vulkan over
  MoltenVK, every one by at most 1 per channel. The native Vulkan backend is compared with wgpu on Vulkan only.
- **wgpu's own backend is not silent under the validation layer** (counts over the whole suite):
  - 856 errors, vertex attribute beyond stride. A rule of the portability subset: MoltenVK only, not to be chased on
    a real driver.
  - 120 performance warnings, vertex attribute not consumed by the shader.
  - 80 errors at device destruction, objects not destroyed. The tests' teardown.
  - In two tests, `layered_pbr_motion::base_normal_minification_preserves_response_without_motion_sparkle` and
    `transparency::weighted_transparency_is_order_independent_for_intersecting_imported_blend`: `vkCmdCopyBuffer` and
    `vkCmdCopyBufferToImage` from a `VkBuffer` the layer no longer knows, 20 each, with the matching barrier and
    destroy errors. A copy from a buffer already destroyed, on the path Android ships. Which side frees it early,
    the engine or wgpu, is not known yet.

  "Validation silent" for the native backend means: no message that wgpu's backend does not also produce on the
  same test.

## Shaders

- **naga 29 decorates workgroup arrays with a stride**, which spirv-val rejects (VUID-StandaloneSpirv-None-10684):
  `probe_temporal` and `card_light_hw`. wgpu hands the same to every Vulkan driver today. Kept as it is.
- **naga 29 writes an invalid constant for `textureLoad` with unsigned coordinates** when image accesses are clamped
  in the shader. Worked around in `vs_main_scene` (signed coordinates for the morph fetch); see
  `docs/android-known-issues.md`. spirv-val over every cooked module is part of the cooker's run, so a new case shows.

## The renderer, seen while declaring the graph's steps (from reading, not confirmed by a run)

- One uniform buffer is written once per mip inside a single encoder in the environment prefilter and the procedural
  IBL bake (`prefilter_uniform_buffer`), and likewise in the SDF bake. If so, every mip is drawn with the last value.
- The translucent pass may sample the HDR target while it is attached.

## The hybrid (`vulkan-hybrid`), 10 December

The hybrid, `vulkan-reference` and the check of native passes (further down) were removed on 15 December 2026 (issue 402). The last commit with
them is a1a31563. What follows is kept as the record.

- **14 golden tests do not run on Vulkan on a Mac whatever `BGPU_BACKEND` says.** They ask for an adapter of any
  backend (ray queries) and get Metal: `golden_pt_*`, `physical_transmission_gi_*`, three of `temporal_history`,
  `frame_objects::a_dynamic_slot_*`, `layered_pbr_parity::layered_forward_and_path_*`, `local_light_shadows`, and
  others that print `PT golden adapter`. Their frames in every "Vulkan" run here are Metal's. The hybrid records
  nothing natively there. On a real Vulkan driver with ray queries they would be Vulkan frames.
- **Few golden frames depend on bloom.** With the native bloom passes drawing nothing, 1 frame of 1,633 differed.
  `tests/golden_render/bloom.rs` is the frame that shows it.
- **wgpu hides one validation rule.** wgpu-hal drops `VUID-StandaloneSpirv-None-10684` (naga's layout decorations,
  wgpu issue 7696) in its message callback. With `BGPU_VALIDATION=1` and without `BGPU_DEBUG=1` there is no callback
  and the layer prints those errors itself, for wgpu's own modules. Always set both.
- **`/usr/bin/env` and `/bin/zsh` drop `DYLD_FALLBACK_LIBRARY_PATH`** (system binaries do). A wrapper script must
  set it itself, and `env VAR=… binary` loses it: the test then reports no Vulkan adapter.
- **Left at `vkDestroyDevice`: only wgpu's staging buffers**, with native passes too (checked by listing all of them
  in one test). In 5 tests the hybrid has the error and the reference does not: there the reference never destroys
  the device before the process ends.
- **What the hybrid costs is not what the backend costs.** A native pass has a command buffer and a submit of its
  own, reads wgpu's tracker for layouts, and looks up wgpu's views; none of that is in a backend that owns the frame.
  `BLOOM_PASS_STATS` gives the recording alone.

## The staging buffer pool of the patched wgpu-core outlives its device (found 10 December; not fixed)

`third_party/wgpu-core-patched/src/resource.rs`, `STAGING_POOL` (commit 6f13e0dd): one pool for the process, entries
keyed by the address of the wgpu-core device (`Arc::as_ptr`), filled when a submission completes, and never emptied
when a device is dropped.

- At `vkDestroyDevice` the pooled buffers are still alive: the `VUID-vkDestroyDevice-device-05137` errors, all of
  them `(wgpu internal) Staging`.
- A device created later at the same address takes buffers of the dead device from the pool (`staging_take` in
  `StagingBuffer::new`). On Vulkan that is an invalid `VkBuffer`: `VUID-vkCmdCopyBuffer-srcBuffer-parameter`,
  `VUID-VkBufferMemoryBarrier-buffer-parameter`, `VUID-vkCmdCopyBufferToImage-srcBuffer-parameter`,
  `UNASSIGNED-Threading-Info`, and in MoltenVK a crash in `MVKBuffer::applyBufferMemoryBarrier` below the new
  renderer's first submit (`TonemapLut::new`). Backtrace taken in
  `transparency::weighted_transparency_is_order_independent_for_intersecting_imported_blend`, which makes a second
  engine. This is also the crash "after a failed test in the same process" noted above.
- How often it happens depends on where the allocator puts the next device: the reference showed the errors in 2 of
  3 runs of that test and did not crash; the hybrid build crashed in 7 of 9, with and without native passes.
- On Metal nothing shows: every device is the system's one, and the buffers stay usable.
- A game has one device for its life and is not exposed, except for the buffers left at exit. A device made anew
  after a loss would be.
- Not confirmed by a fix. The likely one: when a device is dropped, take its entries out of the pool and destroy
  them.

## An Android build can exit 0 and not load (found 10 December; the phone test was not valid)

The game's `tools/build-android.sh` sets `PERRY_RUNTIME_DIR` to a build folder of the Perry 0.5.1665 worktree
(`…/perry-0.5.1665/target/aarch64-linux-android/release`). When that folder does not exist, Perry does not fail: it
unpacks its bundled runtime ("decompressing bundled libperry_runtime.a" in the build log), links, and exits 0. That
runtime leaves `js_ext_http_native_dispatch` and about 48 other symbols undefined, and the app dies in its first
second at `System.loadLibrary` with `UnsatisfiedLinkError: cannot locate symbol "js_ext_http_native_dispatch"`.
The released runtime (`release-0.5.1665/cross`) is the same. The folder was there at 11:45 on 10 December and gone
by the evening.

- Before installing an Android build: the folder exists, the log has no "decompressing bundled", and
  `llvm-nm -D libbethlehem.so | grep js_ext_http_native_dispatch` prints nothing.
- The test this stopped: does the signed morph coordinate (5fb17fc6) end the crash in the Adreno shader compiler on
  the Pixel 4a? Two builds of bethlehem-perf 2235e4c9, one with only that line, 8 launches each in turns: all 16
  died at library load, the engine never started. **The question is open.** Recipe and the 16 logcats:
  kept outside the repository by the session that ran them (`RECIPE.txt`, `crash/`).

## Seen on 10 December while testing the staging pool fix (written down, not chased)

- **A crash while the process exits, after the test has passed.** The engine's pipeline warm-up thread can still be
  compiling a shader when the test binary's `main` returns; the C++ statics of MoltenVK (or of the validation layer)
  are gone by then. Backtrace: `MVK_spirv_cross::CompilerMSL::compile` below `MVKShaderModule::getMTLFunction`, or
  the layer's "dispatch handle was not found … exit()". In
  `quality_presets::composite_sharpen_preserves_detail_without_inking_silhouettes` on wgpu-Vulkan: 21 of 40 launches
  without the pool fix, 16 of 40 with it; the exit status is non-zero in about a third of those. Not in the
  frames, which are written before. A game that exits while pipelines are warming is exposed to the same.
- **`render_targets::dropping_a_renderer_releases_its_textures` fails on Metal**: "wgpu counters are off". The test
  needs wgpu's `counters` feature, which this build does not turn on; it fails before it drops anything.
- **Ray-query tests and `BGPU_BACKEND`.** `create_rt_device_context` took any backend, so in a run with
  `BGPU_BACKEND=vulkan` on a Mac 14 tests ran on Metal and their frames were Metal's. It honours the variable now;
  where the named backend has no ray queries, the 14 fail and say so ("names a backend that has no ray queries
  here"). Without the variable nothing changes. `draw_controls` and `render_targets` honour it too.

## Expected on MoltenVK: 15 tests (so the gate line reads "N passed, 15 expected, 0 other")

`golden_many_point_lights_clustered_scene` fails on every backend here (known, in "Tests" above). The other 14
need ray queries, which MoltenVK does not have; with `BGPU_BACKEND=vulkan` they fail with "that backend has no
adapter with ray queries" (before 10 December they ran on Metal in silence):

- `frame_objects::a_dynamic_slot_traces_the_model_it_holds_now`
- `golden_many_point_lights_clustered_scene`
- `golden_pt_progressive`
- `golden_pt_realtime_motion`
- `layered_pbr_parity::layered_forward_and_path_responses_track_the_angular_reference`
- `local_light_shadows::a_wall_shadows_a_scene_node_from_a_local_light`
- `physical_transmission_gi_specializations_run_on_hardware_ray_query`
- `temporal_history::path_tracing_mode_transitions_reset_incompatible_history`
- `temporal_history::realtime_path_tracing_capture_exposes_svgf_history_without_normal_frame_resources`
- `temporal_history::realtime_path_tracing_lighting_changes_converge_without_reset_or_lag`
- `temporal_history::realtime_path_tracing_resets_are_byte_exact_fresh_seeds`
- `temporal_history::realtime_path_tracing_rigid_motion_bounds_trails_and_keeps_history`
- `temporal_history::ssr_quality::ssgi_quality::hardware_ssgi_skips_single_sided_hidden_faces_but_keeps_two_sided_materials`
- `temporal_history::ssr_quality::ssgi_quality::two_sided_mesh_cards_do_not_light_the_hidden_face_with_the_front_normal`
- `transparency::layered_path_tracing_scalar_lobes_are_isolated_and_energy_bounded`

## The prewarm threads end with their renderer (fixed 10 December)

The crash at exit noted above ("A crash while the process exits") is fixed for a renderer that is dropped:
`lazy_pipeline::Prewarming` owns the threads, and dropping it tells them to start nothing more and joins them (a
compile in flight cannot be interrupted; the wait is at most one pipeline per thread). That test: 40 of 40 launches
exit 0 with no crash, where 16 to 21 of 40 crashed. **Not covered:** a process that exits without dropping its
renderer, which is what a game does unless its shell drops the engine first.

### Still open: a process that exits without dropping its renderer

Seen only on MoltenVK, in a test. A game ends without dropping the engine unless its platform shell does so, and
then a prewarm thread can still be in the driver's compiler at exit. Options, to be done when the platform crates
are opened to select a native backend (decided 10 December):

- (a) **recommended**: each platform crate drops the engine in its quit path;
- (b) an FFI the game calls at shutdown;
- (c) an `atexit` hook in the shared crate that stops and joins.

**Done, 11 December, as a precaution** (decided by the manager; the fault was only ever seen on MoltenVK, in a
test, and no real driver has shown it or not). (a) has no place as written: a platform crate has no quit path.
Quitting is a flag, the game's loop ends, the game returns from `main`, and it may still call the engine after
its loop. So: with the feature `vulkan-backend`, `native/linux`, `native/windows` and `native/android` call
`Renderer::stop_prewarm_at_exit` once the engine is in its static, which registers an `atexit` hook. At the end
of the process the hook tells the prewarm threads to start nothing more and waits for what they are compiling,
at most three seconds. A thread still compiling then is let go: the process goes on ending and the thread is cut
off wherever it is, which is what happened to every prewarm thread before the hook; a line on stderr says how
many. Nothing else is done at exit: no GPU object is dropped. A build without the feature has none of this.
Run: the unit test of the wait and its limit (`stopping_within_a_limit_lets_a_stuck_thread_go`). Not run: the
hook itself at the end of a game, which needs a game built with the feature on Linux, Windows or Android.

## The check of native passes against the steps' declarations (10 December)

Removed with the hybrid on 15 December 2026 (issue 402); kept as the record.

`renderer/graph/check_native.rs`, on in every `vulkan-hybrid` frame (`BLOOM_BARRIER_CHECK=0` switches the recording
off for measurements; `BLOOM_GRAPH_CHECK_REPORT=<file>` writes the differences instead of panicking).

- A native pass must be in a step. A pass of a node that has no steps yet cannot go native without declaring them.
- "A step is one pass": the pass that begins takes the mark. Hi-Z in its one-pass form marks five steps inside one
  compute pass; of those the last would stay. To be settled when Hi-Z goes native.
- Layouts only. Buffers and shader stages are not compared.
- Passes that wgpu records inside a step are not this check's: `graph-check` asks that of wgpu's tracking, and the
  two features exclude each other, so no single run checks both kinds of pass.
- No pass outside the seven bloom steps runs natively yet: the composite and the depth prepass stop earlier, on
  textures wgpu never wrote (`exposure_a`, `morph_prev_displacement`). That is the next node's first problem.

## The native backend (`vulkan-backend`, `native/bgpu/src/gpu/vulkan/native`), first whole frame, 10 December

Vulkan with no wgpu device. Selected at compile time by the feature; the cfg `bloom_native` (build.rs) is what the
shared files switch on, for this backend and for `metal-native`.

### What it does not do yet

- **Arrays of textures and samplers need `VK_EXT_descriptor_indexing`**, with the same conditions wgpu-hal sets
  (non-uniform indexing and update-after-bind for sampled images, storage images and storage buffers, all or
  none). With them the engine picks its "high-end" tier, as with wgpu; without them (a Pixel 4a) "modern", with
  arrays of a fixed length. `BLOOM_VULKAN_NO_ARRAYS=1` makes a desktop report none, to run that path.
  **A comparison with wgpu must be on one tier** (`BLOOM_FORCE_RENDER_TIER=modern` on the wgpu side when the
  native side has no arrays): the overdraw workload is 9,450 draws a frame on "modern" and 237 on "high-end".
  A set with an array comes from a descriptor pool of its own (one set per pool).
- No surface (frames are drawn to textures and read back), no ray queries, no timestamps, no draw count from the
  GPU. The adapter reports none of these, and the entry points panic by name.
- **Shaders are cooked in the process, by naga, when a pipeline is made**, and each module is parsed once more
  when it is created (for the errors a scope catches). For bring-up only: the gate for Windows and Linux includes
  loading what `bloom-cook` made.
- `mapped_at_creation` is refused, as on native Metal. A custom border colour panics.
- A compressed texture is not zeroed when made (Vulkan cannot clear one); the engine writes all of each.
- Integer colour targets are cleared with the float value's bits.
- Counters of live objects (the leak tests): buffers, textures, views, bind groups, pipelines and the bytes of
  buffers and textures. Layouts, modules and samplers are not counted.
- `VUID-StandaloneSpirv-None-10684` (naga's stride on workgroup arrays) is not shown by the message callback, as
  wgpu-hal does not show it. They are counted, and the count is printed when the instance goes.

### Barriers: all from the tracker, none from declarations yet

`recorder.rs` follows image layouts per recorder, from what each pass attaches and binds, and writes the barrier
between two passes into the commands before the later one (a render pass has a command buffer of its own for
that). Every node of the graph uses it; no node's declared steps drive a barrier yet.

- It is conservative: every barrier names all stages and all accesses, and one barrier for all memory goes
  before every render pass, every dispatch and every copy. Correct, and MoltenVK does not care; a real driver may
  wait more than it must. **If GPU time is worse than wgpu's on a real driver, this is the first suspect.** Not to
  be tuned before a real driver has run (decided 11 December). The declared steps are what removes it.
- Its work is per bind group per pass (two loads and a compare for a texture used whole), not per draw of the
  same group. Before that was so, the overdraw workload cost 10 million instructions a frame more.
- A depth texture is given the attachment usage whether asked or not: shaders read it in the read-only depth
  layout, which Vulkan allows only then. wgpu does the same.

### What the tracker costs (measured 11 December, on MoltenVK)

Instructions per frame in `end_frame`, 5 rounds, three builds of render-perf: as it is; asking for no layout
(`BGPU_MEASURE_NO_TRACKER` at build time: the tracker's bookkeeping gone, the barrier commands still
recorded, each with only the all-memory barrier); recording no barrier at all (`BGPU_MEASURE_NO_BARRIERS`).
Both switches work only where the driver ignores layouts and do not build off a Mac.

| workload | as it is | no layout asked | no barrier recorded | spread |
|---|---|---|---|---|
| static-ultra | 2,137,963 | 2,065,759 (-3.4%) | 1,842,389 (-13.8%) | 1.4% |
| visibility-layered-overdraw | 33,071,230 | 32,789,149 (-0.9%) | 32,513,590 (-1.7%) | 0.4% |
| material-draws | 5,287,372 | 5,206,584 (-1.5%) | 4,946,249 (-6.5%) | 2.2% |

So the bookkeeping that declared barriers would replace is 72,000 to 282,000 instructions a frame: 0.9% to
3.4%, outside the spread on static-ultra and overdraw, inside it on material-draws. Recording the barrier
commands costs more than deciding them: 220,000 to 280,000 a frame, 10% of static-ultra's frame. That part
is one `vkCmdPipelineBarrier` before every render pass, dispatch and copy, pending layouts or not, because each
carries the all-memory barrier, and part of its cost is MoltenVK's own work for the command, which a real
driver does differently. Declarations could remove most of those commands (they say where one pass reads what
another wrote), but that is the tuning of the all-memory barrier that waits for a real driver's numbers.

### Shaders cooked before the run: a pack, 11 December

`native/bgpu/src/gpu/cooked.rs` (for every backend of Bloom's own; the format was agreed with the Metal backend's session)
and `native/bgpu/src/gpu/vulkan/cooked.rs` (Vulkan's part). How to make and use a pack:

1. Record: run anything on the native backend with `BLOOM_COOK_RECORD=<folder>`. Every shader a pipeline asks
   for is written there once, as a request: the WGSL, the stage, the entry point, the constants, the lengths of
   the layout's arrays, the backend's tag and a field of its own. Tests and games record the same way, and
   several processes may share the folder.
2. Cook: `BLOOM_COOK_REQUESTS=<folder> BLOOM_COOK_PACK=<file> BLOOM_COOK_ABOUT="<which run asked>" cargo test
   --release --features vulkan-backend --lib pack_requests -- --ignored --nocapture`. Each request is cooked in
   four variants (bounds checked in the shader or by the device, workgroup memory zeroed by the shader or not),
   so one pack serves every Vulkan device; `spirv-val` judges every module; a refused module fails the step.
   The text of `BLOOM_COOK_ABOUT` ships with the game: no names of people, computers or folders in it.
3. Use: `BLOOM_COOKED_SHADERS=<file>` for the engine's tests and runs (`native/shared/src/gpu_env.rs` makes it
   the option `shaders.pack`; bgpu reads no variable), `Instance::use_shader_pack`, or
   `gpu::use_cooked_shaders(path)` from an app before its first pipeline (it returns the number of modules, or `None` with no file there). A pack that cannot be read,
   or whose section was made by another cooker or lacks the device's variant, is said once and not used. A request that is not in the pack is named on stderr and cooked in the process;
   `BLOOM_COOK_STRICT=1` makes it an error instead. The instance says at its end how many modules came from the
   pack and how many were cooked in the process.

**Gate, on the Mac:** the golden suite asks for 143 distinct shaders; the pack has 572 modules, 11.5 MB;
run strictly from the pack, the suite is 88 passed, 15 expected, 0 other, with 6,641 modules from the pack and
0 cooked in the process, and its 1,635 frames compare as before (0 differ).

What this is not yet:

- **A pack holds what its runs asked for and nothing else.** The pack above is the tests'. A game's own
  materials and quality settings ask for shaders no test does: a game is recorded by playing it with
  `BLOOM_COOK_RECORD`, and what a later run still misses is named in its log. No game has been recorded.
- **naga is still in the binary**: a miss is cooked in the process, and the bind group layouts a pipeline
  without a layout takes from its shader are still read by naga. A build without naga needs those stored too.
- The key holds a version of the cooker that nobody has to remember to raise: a hash of the cooker's source
  with its options (`cook.rs` as compiled into the build) and of what the build's naga writes for a canary
  shader in every variant (`cooker()` in `vulkan/cooked.rs`). Shown on 11 December: a pack made before one
  option of the cooker was changed (`force_loop_bounding`) is refused by a binary built after it, and taken
  again when the option is restored. The naga version in Cargo.lock is not read, because the lock that counts
  is the app crate's; a change of naga that leaves the canary's modules as they were would not be seen, and a
  number raised by hand (`EXTRA`) remains for that.
- Four modules (one compute shader, four variants) are kept although `spirv-val` reports
  `VUID-StandaloneSpirv-None-10684` (naga's stride on arrays of workgroup memory, wgpu issue 7696): wgpu runs
  such modules too. The step counts them.
- `tools/vulkan_run.py` does not use a pack: the first run on a real driver cooks in the process, as decided.
- Only the variant "checked, not zeroed" (all tests) and "by the device, not zeroed" (two tests) have run; the
  two zeroing variants are cooked and judged by `spirv-val` and have run nowhere, since MoltenVK cannot
  translate them.

### Memory against wgpu on the overdraw workload (looked at 11 December, on MoltenVK)

Peak footprint of `visibility-layered-overdraw`, both on the high-end tier: wgpu 2,082 MB, native 1,014 MB. In a
steady state: 1,044 MB and 846 MB. **The gigabyte is a start-up transient of wgpu on MoltenVK, not something the
native backend leaves out.** Both make the same 154 images and about 19,300 views and the same copies into
buffers (8,759 and 8,729 `vkCmdCopyBuffer` in the first 15 frames). wgpu makes a buffer of its own for every
queue write (12,744 `vkCreateBuffer` against 4,722), and at the peak the process holds 6,898 graphics regions of
160 KB (1.05 GB) against 1,108; they are freed within two seconds. The native backend takes pieces of 4 MiB
staging blocks instead. On a real driver a staging buffer is a piece of a memory block, so expect the difference
in peak to be far smaller there: do not quote the halving as a property of the backend. The 198 MB of the steady
state were not taken apart; wgpu's allocator holds 4 large blocks where this one holds 13 smaller ones, which
would fit, and is a guess.

### The allocator (`memory.rs`), no dependency

- 64 MiB blocks per memory type, first fit, freed ranges merge with their neighbours; 16 MiB and more gets memory
  of its own. Host-visible blocks stay mapped.
- **No defragmentation.** A block goes back to the driver only when nothing is left in it, so one long-lived
  small object keeps 64 MiB. Not measured under a game's churn (level changes, resizes).
- Block and dedicated sizes are constants, not scaled to the device's heap: too large for a phone with little
  memory. To be set from the heap sizes before Android.
- First fit walks a block's free list: fine for the counts seen here (hundreds), not measured at thousands.
- Staging for the queue's writes: 4 MiB blocks, at most 4 kept free; a larger write gets a block of its size that
  is not kept.

## The surface (`native/surface.rs`): read against a real driver's rules, then run on a Mac, 11 December

`native/bgpu/tests/vulkan_surface.rs` opens a view without a window on a Mac and takes, draws and presents 40 frames at each
of four sizes over MoltenVK with the validation layer: it passes and the layer is silent. Run it with the
environment of "wgpu's Vulkan backend as the reference, on a Mac" above, `BGPU_VALIDATION=1` and
`BGPU_WINDOW_TESTS=1` (without it the test opens no window, says it skipped, and passes):
`cargo test --release --features vulkan-backend --test vulkan_surface` in `native/bgpu`. **No window of a real window system and
no real driver has seen this code**; it compiles for Linux, Windows and Android.

### Found by reading and fixed

1. **A minimised window on Windows** allows only an extent of 0 x 0, and a swapchain of that size is not allowed
   (`VUID-VkSwapchainCreateInfoKHR-imageExtent-01689`). Now no swapchain is made; `get_current_texture` answers
   `Outdated`, and the renderer skips the frame, sleeps 16 ms and configures again on the 1st and every 60th
   failure (`renderer/draw2d.rs`, `should_reconfigure_surface`). The test asks for a size of zero; a real
   minimised window has not been tried.
2. **Whether the queue can present** was never asked (`VUID-VkSwapchainCreateInfoKHR-surface-01270`). Asked now
   in `get_capabilities` (no formats if it cannot) and `Adapter::is_surface_supported`.
3. **A view of the image in another format** (the renderer's sRGB view of a surface that is not sRGB, EN-063):
   the swapchain is made with `VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR` and the list of formats; the device
   enables `VK_KHR_swapchain_mutable_format`, `VK_KHR_image_format_list` and `VK_KHR_maintenance2` when it has
   all three, and without them a view format stops the program with a message. Not run: no test asks for one.
4. **`device_wait_idle` without the queue's lock** is gone; the swapchain is destroyed under the queue's lock
   after `queue_wait_idle`.

### Found by the validation layer on the Mac and fixed

5. **One semaphore for all images** was wrong (`VUID-vkQueueSubmit-pSignalSemaphores-00067`): a semaphore a
   presentation waited for stays in use by the swapchain until that image is taken again. Each image has its
   own now, destroyed with the swapchain (`VUID-vkDestroySemaphore-semaphore-05149`).
6. **A view held past its swapchain** (the engine does this across a resize; `VUID-vkDestroySwapchainKHR-
   swapchain-01282`): the swapchain now lives as long as one of its images or a kept view is named, and the
   Vulkan surface as long as a swapchain. A new swapchain is made from the last one still alive, since a
   surface has only one that is not retired (`VK_ERROR_NATIVE_WINDOW_IN_USE_KHR` otherwise).
7. **The size.** MoltenVK reports a current extent of 0 x 0 for a layer that was never laid out, and taking it
   left the surface without a swapchain. The size is now the one asked for, held between the surface's smallest
   and largest, as wgpu-hal does; where the window system fixes the size those two are that size.

### One view of each image is kept

The engine asks for a view of the frame's image every frame. A new view each time would be a new framebuffer for
every pass that draws to it (the fork of wgpu-hal has the same repair, `tests/framebuffer_surface.rs`). A whole
view of a swapchain's image is made once for each format and handed out again; the test counts 3 framebuffers
for 3 images in 40 frames of two passes.

### Open

8. **A surface texture that is dropped and not presented** is never given back: the image stays taken. After as
   many such frames as the swapchain has images, taking one times out for good. The renderer presents every
   frame it takes today.
9. **The wait for the fence** has a limit of five seconds (the take itself: one). Past it the surface answers
   `Lost` and has no swapchain until it is configured again, which the renderer does on the 1st and every 60th
   such answer. The swapchain that hung is not freed, since its fence may still be in use. Not run: nothing on a
   Mac makes a compositor hang.

### Check in the first run on a real driver

10. **Layouts of the image.** A new image is tracked as `UNDEFINED`. The frame's passes move it through the
    tracker like any texture; `present` moves it to `PRESENT_SRC_KHR`; the next time the same image is taken the
    tracker still says `PRESENT_SRC_KHR`, which is true. Its contents are undefined after it is taken: a pass
    that loads rather than clears it reads rubbish, legally. MoltenVK does not check any of it.
11. **A presentation that fails** (`OUT_OF_DATE`, `SURFACE_LOST`) is not looked at; the next take reports it.
    The rules say the semaphore is still waited for in those cases. Check that nothing is reported after a
    resize by hand.
12. **Resize.** `SUBOPTIMAL` is passed on as a usable image and the renderer draws to it: no new swapchain
    until the platform crate's resize handler configures. `OUT_OF_DATE` gives `Outdated` and the renderer
    configures.
13. **Wayland.** No fixed extent: the configured size is used. A hidden surface gives no image: the take times
    out after a second, the renderer skips the frame. A present mode that is asked for and absent becomes FIFO.
14. **Android.** The transform asked for is the identity where the surface supports it, so the compositor turns
    the picture on a device held sideways (a cost in time, not a fault). Often only `INHERIT` alpha is
    offered: the first supported kind is taken. When the app is paused the surface is lost and the platform
    crate makes a new one.
15. **The number of images** is the latency asked for plus one, held to the surface's limits. Some drivers
    want one more than their minimum for a take never to block; watch frame times with FIFO.
16. **Usage.** The images get the attachment usage and, where the surface allows, copy source and destination.

## First runs on a phone (Pixel 4a, Adreno 618), 2026-12-11

Headless from `adb shell`: the golden test binary cross-compiled with the NDK (features
`mp3,hot-reload,models3d,image-extras`, no Jolt), pushed to a folder under `/data/local/tmp`, frames dumped with
`BLOOM_FRAME_DUMP_DIR` and compared byte for byte between the native backend and wgpu-Vulkan on the phone. The
tests cannot compare with the stored pictures there (their path is the build computer's).

**Result, whole suite (104 tests, each in a process of its own), two runs of each backend:**

| | wgpu-Vulkan | native |
|---|---|---|
| crashed | 0 and 0 | 0 and 0 |
| hung | 0 and 1 | 0 and 0 |
| frames | 1,458 | 1,530 |
| frames that differ between the backend's own two runs | 5 | 6 |

Native against wgpu-Vulkan, of the 1,458 frames both have: **1,452 identical, 6 unstable, 0 differ**, the same for
the first runs and for the second. Unstable means the frame differs between two runs of one backend on the phone:
5 frames of `procedural_foliage_wind_reconstructs_previous_deformation_velocity` (on both backends) and 1 of
`physical_transmission_casts_a_bounded_colored_directional_shadow` (on native's two runs), the same two tests that
are unstable on the Mac.

Tests that do not pass are the same on both backends but for three: 11 need ray queries, the others miss their own
thresholds on the phone's tier. The cloth test failed there too, on both, at an absolute threshold set on the Mac
(the cloth moved eight times more than in still air); with the threshold lowered it passes there on both.

**The tier.** The phone reports `modern` with `texture_binding_array` false: every run used the fixed-length path
of `android-known-issues`' device profile (`FoldedMobile`, four bind groups).

**A hang on wgpu-Vulkan, and a thread that cannot be killed.** In wgpu's second run
`ssgi_capture_exposes_probe_history_without_normal_frame_resources` never ended (it passes in wgpu's first run and
in both native runs). After `kill -9` the process stayed a zombie with its test thread running in kernel code
(system time only), which only a restart of the phone clears. Not looked into. Runs on a phone need a time limit
per test: `timeout -s KILL 180`.

**An engine fault the native backend lets through (fixed in the renderer the same day, 168fbcf0).** With no scene
snapshot, the folded tier's group 0 bound `hdr_rt` itself as the scene-colour input; it binds the stub now
(`MaterialSystem::update_scene_inputs`). The phone run below is from before the fix. Since issue 402's checks
(`gpu/usage_check.rs`, on in debug builds and with `BLOOM_GPU_CHECK=1`) every backend of Bloom's own refuses a pass
that binds a texture it draws to, as wgpu does. (With both that check and the feature `vulkan-check` on, the check panics first,
so `vulkan-check`'s count reads 0.) Three tests failed on wgpu-Vulkan with wgpu's validation error and
passed on native:

- `frame_objects::split_views_draw_every_material_draw_from_its_own_slot`
- `temporal_history::temporal_history_skinned::instanced_particle_reactive_opt_in_bounds_trails_without_taxing_opt_out`
- `transparency::weighted_transparency_is_order_independent_for_intersecting_imported_blend`

wgpu: "In a CommandEncoder, label = 'bloom_encoder' / In a pass parameter / Attempted to use Texture with 'hdr_rt'
label (mips 0..1 layers 0..1) with conflicting usages. Current usage RESOURCE and new usage COLOR_TARGET". So on
this tier a pass draws to `hdr_rt` with `hdr_rt` bound in its group 0. wgpu refuses the pass; the native backend
draws it, with the image in whichever layout was asked for last, and the driver may draw anything. Which pass it
is was not looked for (the renderer's, not the backend's). The feature `vulkan-check` (tests only) makes the native
backend say so: "gpu check: a texture is bound to a shader (…) and attached (…) in one render pass, group N". On
the phone it reports in exactly these three tests (82 lines), on the Mac in none.

**Frame times** (`tools/render-perf --folded-mobile`, 1280x720, quality 4, 60 frames of warm-up and 200 measured,
three rounds in the order wgpu, native, wgpu; CPU `end_frame` p50 in ms, the median of the rounds; the loop is
headless and uncapped, so on this GPU it is the time of a frame):

| workload | wgpu-Vulkan (first, second) | native |
|---|---|---|
| static-ultra | 30.32, 30.21 | 30.18 |
| visibility-layered-overdraw | 37.85, 37.62 | 32.29 |
| material-draws | 19.97, 19.98 | 19.91 |

Rounds agree within 0.9 ms on wgpu and 0.2 ms on native. No instruction counts (they read 0 on Android). Nothing here says the barrier for all memory or the command buffer
per render pass costs time on this tiler.

**Two driver faults stood in the way.**

1. The shader compiler crash of `android-known-issues.md` section 1, on both backends alike: fixed in the shader
   (a matrix parameter handed on to a second function), see there.
2. `vkCmdDispatch` reads through a null pointer (`vulkan.adreno.so` +0xc9df4, address 0xf0) when the command
   buffer has held a render pass before: every dispatch after the first render pass, whatever its pipeline and
   groups. Not the barriers (none, images only, memory only, one call each: no change), not the shader, not the
   bounds-check variant, not a pipeline bound before the barrier. wgpu never meets it, having a command buffer
   per pass. The backend now gives a compute pass a command buffer that has held no render pass on Qualcomm
   drivers (`Core::dispatch_apart`; `BGPU_MEASURE_DISPATCH_APART=1` or `=0` decides for any driver). With `=0`
   the phone crashes again; with `=1` on the Mac the suite is unchanged (88 passed, 15 expected, 0 other; 0 of
   1,635 frames differ; validation as before). Whether newer Adreno drivers have the fault is not known.

**GPU times** (the backend has timestamps at the ends of passes since 900a4023; `--profile-passes`, which makes the
engine wait for the GPU every frame, so these frames are not the ones above; GPU frame p50 in ms, median of three
rounds):

| workload | wgpu-Vulkan (first, second) | native |
|---|---|---|
| static-ultra | 38.13, 41.80 | 29.91 |
| visibility-layered-overdraw | 71.51, 71.40 | 68.99 |
| material-draws | 34.21, 34.60 | 27.94 |

wgpu's rounds spread widely here (32 to 42 ms on the first workload), native's little. Both time the same 13
passes. The time is split between passes differently (on overdraw `main_hdr_pass` 33 ms on wgpu and 49 on native,
the passes after it the other way round), which on a tiler says more about where a timestamp lands than about the
passes.

**CPU time with the profiler on, overdraw workload: the phone's scheduler, not the backend.** Unpinned, the render
thread took longer on native (`render_total` 47.9 ms against 37.5, the frame 155 ms against 121). Part of the
split is only where the work is done: wgpu makes its Vulkan calls inside `queue_submit` (24 ms), native while
recording. For the rest, `bloom-render-perf` now prints the thread's processor time in `end_frame` beside the wall
time, and the runs were repeated pinned to the two fast cores (`taskset c0`; the phone has six cores of 1.8 GHz and
two of 2.2):

| | thread time p50, ms | wall p50, ms |
|---|---|---|
| wgpu, unpinned (4 runs) | 46.1 to 46.3 | 120 to 121 |
| native, unpinned (2 runs) | 77.9, 79.1 | 160, 161 |
| wgpu, on the fast cores (4 runs) | 42.9 to 46.4 | 115 to 121 |
| native, on the fast cores (2 runs) | 21.0, 30.4 | 58, 104 |

Unpinned, native's thread was using processor time, not waiting, but on the slow cores: it sleeps on the GPU each
frame with the profiler on and the scheduler does not keep it on a fast one, as it does wgpu's busier thread. On
the fast cores native needs half of wgpu's processor time or less. What the profiler adds on native is two resets
and two writes per timed pass (13 passes) and one copy of the results per frame: read in the code, not measured
apart. Without the profiler the thread does not sleep on the GPU and the workload was faster on native unpinned
(32.3 ms against 37.7). A game on this phone should care which cores its render thread gets; that is the platform
crate's matter, not the backend's.

On the Mac the GPU times of the two backends lie inside each other's spread (the computer was busy with other
builds): nothing to conclude there but that the profiler works, with the same passes timed.

**To try the dispatch fault on another Adreno:** any golden test with `BGPU_MEASURE_DISPATCH_APART=0`
(a build with the `measure` feature). The
commands are: begin a command buffer, a render pass in it, end the pass, bind a compute pipeline and its sets,
`vkCmdDispatch`. `golden_shapes_2d` dies at its fourth dispatch, the first after a render pass.

**Not done on the phone:** the validation layer (left, by decision: a process from `adb shell` on a stock phone has
no folder the loader takes layers from); the game.
## First run on a desktop driver: Linux, Radeon 760M (RADV, Mesa 25.3.6), 2026-12-11

Fedora 43, AMD Phoenix (Radeon 760M, integrated), `radv Mesa 25.3.6`, validation layer 1.4.341, through
`tools/vulkan_run.py` in all three modes (issue #277). The adapter has ray queries, so wgpu runs the 14 ray-query
tests and the native backend does not: their 147 frames are "missing on one side".

**Frames:** of the 1,667 frames both backends drew, **0 differ**; 1,657 are identical and 10 also differ between
two runs of wgpu (the foliage wind and transmission tests, as on the Mac and the phone). Tests: wgpu 96 passed,
2 failed; native 82 passed, 16 failed: the 14 without ray queries, `golden_many_point_lights_clustered_scene`, and
`ssgi_hiz_immediate_scene_produces_finite_indirect_radiance`, which fails on wgpu too with the same numbers
("temporally rotated rays destabilized settled SSGI"): this driver's, not the backend's.

**Validation, with synchronization validation:** native nothing but `VUID-StandaloneSpirv-None-10684` (42); wgpu
129 `WARNING-Shader-OutputNotConsumed`. The layer's default checks were silent from the first run; synchronization
validation (`khronos_validation.validate_sync`, which the run script now turns on) was not:

### Found and fixed: two queue writes to one buffer raced (`WRITE_AFTER_WRITE`)

366 hazards, all one kind: `vkCmdCopyBuffer` writing a buffer an earlier `vkCmdCopyBuffer` of the same
submission wrote. `Queue::write_buffer` put its copies into the writes recorder with no barrier between them,
and copies are not ordered among themselves: two writes to the same bytes before a submission (wgpu orders them,
the later wins) could land in either order on a GPU that overlaps transfers, as AMD's does. The recorder now keeps
the ranges copied into each buffer since the last barrier (`Recorder::commands_for_copy_into`); a copy that
overlaps one gets a `TRANSFER_WRITE` to `TRANSFER_WRITE` barrier first, copies to ranges apart get none. After it:
0 hazards in the whole suite. MoltenVK could not have shown it; neither could the phone, which ran no layer.

### GPU time: two shader options wgpu takes from the device, the backend did not

`bloom-render-perf --profile-passes` (1280x720, 300 frames, three rounds; GPU frame p50, ms; wgpu with
`BLOOM_FORCE_SW_GI=1` and as it picks gave the same numbers, both run `hiz-screen` or `sdf-clipmap` here):

| workload | native before | zeroing by the driver | and checks by the device | wgpu |
|---|---|---|---|---|
| static-ultra | 3.551 | 3.539 | 3.493 | 3.486 to 3.504 |
| visibility-layered-overdraw | 4.800 | 4.647 | 4.615 | 4.575 |
| material-draws | 1.482 | 1.438 | 1.431 | 1.424 |

1. **Workgroup memory zeroed by the shader.** naga's polyfill (stores and a barrier at the top of every dispatch
   with workgroup memory) made `probe_temporal_pass` 0.273 ms against wgpu's 0.111. wgpu-hal has the driver zero
   it where the device allows. Now so here: `VK_KHR_zero_initialize_workgroup_memory` is enabled where the
   device has `shaderZeroInitializeWorkgroupMemory`, and the shaders are cooked with naga's `Native` mode
   (`cook::Zeroing::ByDevice`, pack variants `checked-zero-device` and `robust-zero-device`). MoltenVK keeps none.
   `BGPU_MEASURE_ZERO_IN_SHADER=1` keeps the shader's zeroing, to compare.
2. **Bounds clamped in the shader.** wgpu-hal leaves buffer and image accesses unclamped where the device has
   `robustBufferAccess2` and robust image access, and enables them; the backend clamped always and turned
   `robustBufferAccess` off. The clamps cost the shadow pass (1.487 against 1.457) and TAA (1.277 against
   1.253). Now the backend enables `VK_EXT_robustness2` (and `VK_EXT_image_robustness` where robustness2 has no
   image access) and cooks `Checks::ByDevice` when the device has them, as wgpu does. `BLOOM_COOK_CHECKS=checked`
   keeps the clamps.

Frames after both: identical to wgpu's as before (the full run above was made with them). A pack cooked in all
six variants from a recorded run passes `spirv-val` (0 refused) and loads under `BLOOM_COOK_STRICT`.

**What is left, 0.04 ms a frame on the overdraw workload (0.9 %), 0.007 on material-draws:** spread over every
small compute pass, 1 to 5 microseconds each, none in the large passes. That is the cost of the barrier for all
memory before each pass (`ALL_COMMANDS`, every access: on RADV a flush and invalidation of the caches each time).
The declared steps are what removes it (see "Barriers" above).

**CPU:** `end_frame` p50 on the native backend against wgpu as picked: 3.83 against 3.81 ms (static-ultra),
**2.65 against 2.94** (overdraw), 1.84 against 1.81 (material-draws).

**Not done here:** a window (the Linux crate builds with `vulkan-backend`; no game ran on it), and a GPU with a
discrete driver (NVIDIA's, or RADV on a discrete Radeon).

## After the desktop commit (4a01e625): what the Mac and the phone say, 2026-12-11

**One more missing barrier, found on the Mac.** With synchronization validation on, the layer over MoltenVK
reported `WRITE_AFTER_READ` at `vkQueueSubmit` four times in the golden suite (`cooked_bc7_texture_matches_raw` and
one more test): a copy of `Queue::write_buffer` writes a buffer that a draw of the submission before reads. The
recorder of queue writes is the first command buffer of a submission and had no barrier before its first copy;
every other recorder begins with one. Now the first copy into a buffer in a recorder that has had no barrier yet
gets the full one: one barrier per submission that writes buffers. After it: 0 hazards, frames unchanged. The run
on RADV did not report these; why not is not known (the layer checks at submit only against submissions the
driver has not finished).

**What was read in the commit and holds:** the set of copied ranges is cleared by every barrier, and the other
writers of the writes recorder (zeroing a buffer, texture writes) each write a full barrier, so no overlap is
missed. Bounds are left to the device only where it has `robustBufferAccess2` *and* robust image access; a device
with one of the two keeps the shaders' checks for both (wgpu decides the two apart, so it may be faster there).
A pack made before is refused: the cooker's key holds a hash of `cook.rs`. Tried in strict mode: 0 modules taken
from the old pack. A new pack of the suite in the six variants: 858 modules, 0 refused by spirv-val, and the suite
drawn from it in strict mode is frame for frame the suite cooked in the process.

**`BLOOM_VULKAN_INFO=1`** prints what a device picked: `bloom vulkan: zeroing Polyfill, checks InShader, arrays
false` on the Pixel 4a (as before the commit), `zeroing None, checks InShader` on a Mac.

**Pixel 4a, one run per backend on this tip:** native's 1,530 frames are this morning's (1,524 identical, the same
6 unstable, 0 differ), no crash, no hang. `end_frame` p50, native against wgpu: 30.1 against 30.4 and 30.2 ms,
32.2 against 38.0 and 37.7, 19.6 against 19.8 and 19.8: as this morning. wgpu-Vulkan had one new failure, once:
`static_decal_zero_velocity_opt_out_rejects_spawn_and_expiry` ended with its validation error "Buffer with
'screenshot_staging' label has been destroyed" in `buffer_unmap`, and its four frames are not its own of this
morning. Native passed that test with this morning's frames. Not chased.

**Not mine, seen:** clippy with CI's flags and the feature `vulkan-backend` on stops at
`src/renderer/occlusion.rs:264` (`drop` of a value without `Drop`); CI runs it without the feature.

## The Pixel 4a with the fix for the folded tier's scene-colour input (f65b7110), 2026-12-11

On main (6b340681) with that renderer commit on top, which was not merged at the time of the run. The three
tests that had `gpu check:` lines and that wgpu-Vulkan refused:

- **Native (`vulkan-check`):** 0 `gpu check:` lines where there were 82 (66, 8 and 8); the three pass, and their
  76 frames are bit-identical to those before the fix.
- **wgpu-Vulkan:** runs all three now. Two pass with frames bit-identical to native.

**wgpu only, once, not chased:** `transparency::weighted_transparency_is_order_independent_for_intersecting_imported_blend`
failed in wgpu-Vulkan's first run of it ("weighted composition changed with submission order", 43 % of the
pixels off, its frame 003 not native's). In the 12 runs after it on wgpu-Vulkan it passed, and in all 11 runs
on native; every passing run of either backend drew the same 8 frames. So it is not the backend's, and with
the decal test above it is the second time wgpu-Vulkan alone drew one wrong result on this phone.
