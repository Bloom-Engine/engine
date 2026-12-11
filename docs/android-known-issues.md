# Two open Android problems (parked 10 December 2026)

Seen on a Pixel 4a (Adreno 618, Android 13, driver build 85da404, compiler EV031.31.04.01) with the low-poly game
(one-night-in-bethlehem/regular). No other Android device was tried. Neither is fixed.

## 1. The Adreno shader compiler crashes on the scene depth-prepass pipelines

**On:** bethlehem-perf 2235e4c9 and gpu-layer. **Not on:** main 6fdcb0f9 with the uncommitted edits that were in
`~/projects/bloom/engine` on 10 December (main alone did not compile for this game).

**Repro:** build the game for Android against bethlehem-perf and start it. It dies about a second after start: 3 of 4
launches of the unmodified engine this way (the fourth died of problem 2) and 4 of 4 with two log lines added.

**What happens:** SIGSEGV, fault address 0x8, in `libllvm-glnext.so` +0xa7fe84, below `QGLCCompileToIRShader` and
`vkCreateGraphicsPipelines`, on a `bloom-pipeline-warm` thread. The crashing thread was compiling, one per launch:

1. `scene_depth_prepass_opaque_pipeline_static64`
2. `scene_depth_prepass_pipeline_static64`
3. `scene_node_depth_prepass_pipeline`
4. `scene_depth_prepass_opaque_pipeline`

Around nine pipelines were compiling at once each time, up to seven of them of this family. The opaque ones have an
empty fragment stage, so a fragment-only cause does not explain them all. All use the vertex entry `vs_main_scene`.

**Leads, all untested:**

- Shader content. Between main and 2235e4c9 the only change to `vs_main_scene` and `VertexOutputScene` is the varying
  `@location(13) @interpolate(flat) dissolve: f32` (abf20de8): declared out of order, with locations 7 to 12 unused.
  Variants to try: without it, at location 7, not flat, declared last, written as a constant. The same commit added
  the `dissolved` discard to the fragment stages.
- Parallel compilation: run the warm-up (`lazy_pipeline::prewarm`) with one worker.
- The `_static64` pipelines and the `BLOOM_DETAILED_SURFACE` override are new since main too; the first cannot be the
  whole cause, as pipelines without it crash.

- Invalid SPIR-V from naga for `vs_main_scene` (found 10 December while cooking shaders for the Vulkan backend; a
  lead, not the cause). naga 29 writes an invalid constant for `textureLoad` with unsigned coordinates when it clamps
  image accesses in the shader: the clamp subtracts a `vec2<u32>` built from two signed constants, and spirv-val
  rejects the module. wgpu asks for that clamping on Vulkan devices without robust image access. `vs_main_scene` had
  such a load, the morph target fetch (`morph_at`, from d0bcd614), and it was the only entry point of the engine with
  the fault. The coordinates are signed since the commit that added this paragraph, which makes the module valid.
  Against it being the whole cause: the same fetch is on main, which did not crash. Not checked: whether the Pixel 4a
  lacks robust image access (if it has it, wgpu never clamped there and this lead is dead), and whether the crash is
  gone with the change.

**To go on:** branch `android-fixes` (worktree `~/projects/bloom/engine-android-fixes`) has all these as switches in
one build, read from the system property `debug.bloom.exp` (comma separated: `one`, `nodissolve`, `loc7`, `noflat`,
`order`, `const`, `nodiscard`), and logs `LASTPIPE tid=… begin|done <pipeline>`. It compiles; it was never run. It is
an experiment, not a fix: do not merge it.

**Note:** Android does not draw the prepass by default (`depth_prepass_draws_default`), but the warm-up compiled these
pipelines anyway. Whether they need to be in its list there is worth asking; that would hide the crash, not explain it.

## 2. `nativeMain` starts twice in one process

**On:** seen twice, each time on the first launch after `adb install -r`, with gpu-layer and with unmodified
bethlehem-perf. Not on every such launch. The code involved is the game's Android project, so builds against main are
presumably exposed too (not seen there).

**What happens:** two `nativeMain: calling main()` lines from two threads of one process, 165 ms apart in the second
case, with WindowManager logging `finishDrawing of relaunch` for the window. Then either the first thread panics with
"Surface reports no supported formats (emulator Vulkan limitation)" (its surface was abandoned), or there is a run of
"Engine not initialized" panics and an abort.

**Cause, inferred from the code and the log, not proven:** `BloomActivity` starts the game thread when its field
`nativeThread` is null. The field belongs to the Activity, so a recreated Activity starts a second thread. What made
Android recreate it was not traced; the manifest's `configChanges` covers orientation and size, but for example not
`locale`, `fontScale` or `colorMode`.

**To go on:** reproduce it on demand first (fresh install, or a forced recreate) and show the two lines. The likely
fix is a process-wide guard (companion object) in place of the field. Mind the case where the old Activity finished
and its `main()` is still returning when a new one starts. Other games built on the same template may share the code.
