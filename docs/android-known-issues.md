# Two Android problems (the first fixed 11 December 2026, the second open)

Seen on a Pixel 4a (Adreno 618, Android 13, driver build 85da404, compiler EV031.31.04.01) with the low-poly game
(one-night-in-bethlehem/regular). No other Android device was tried. The game itself was not run again after the
fix of problem 1: that is shown by the golden tests on the phone only.

## 1. The Adreno shader compiler crashes on the scene depth-prepass pipelines

**On:** bethlehem-perf 2235e4c9 and gpu-layer. **Not on:** main 6fdcb0f9 with the uncommitted edits that were in
the engine checkout on 10 December (main alone did not compile for this game).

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

**Cause, found 11 December 2026 (the leads this section had are settled below).** The driver's shader compiler
dies on a matrix that is a function's parameter and is handed on to a second function. In
`common/foliage_wind.wgsl`, `foliage_wind_local(local_pos, model: mat4x4<f32>, …)` passed its `model` on to
`cloth_wind_world(…, model: mat4x4<f32>, …)`. Every vertex stage that includes the wind code has it, which is why
the whole depth-prepass family died and why parallel compiles only decided which one was reported.

**Fix:** `cloth_wind_world` takes the two columns it reads (`origin`, `up_w`) as vectors. Same arithmetic. With it
the golden suite on the phone has no crash on wgpu-Vulkan or on the native Vulkan backend (12 tests crashed before,
on both). On the Mac no stable frame moves: Metal 1,772 of 1,782 identical before and after and Vulkan 1,625 of
1,635, the rest being the frames that differ between two runs of one build;
`fractional_procedural_foliage_tracks_native_at_fixed_time` (96 frames) is among the identical ones. No golden test
draws cloth (`setModelClothWind`), so the cloth branch itself is covered by reading only.

**How it was found, and how to see it again.** No game build is needed: the golden tests run headless from
`adb shell`.

1. Cross-compile: `cargo test --release --target aarch64-linux-android --no-default-features --features
   mp3,hot-reload,models3d,image-extras --test golden_render --no-run`, with the NDK's
   `aarch64-linux-android24-clang` as linker (no Jolt: the test target does not link it for Android).
2. Push the binary to a folder under `/data/local/tmp` and run
   `WGPU_BACKEND=vulkan BLOOM_PIPELINE_LOG=1 BLOOM_PREWARM_WORKERS=1 ./golden_render --exact golden_shapes_2d
   --nocapture`. `BLOOM_PIPELINE_LOG` prints a line when a compile starts, so the pipeline that never finishes is
   named. The test then fails writing its picture (read-only path from the build computer): a frame was drawn.
3. To see the crash, put the matrix parameter back. It is then certain, not three in four: with one pipeline in
   the driver at a time and one warm-up thread, `scene_depth_prepass_pipeline` alone crashed 3 runs of 3.

What did not matter, each tried alone on the phone with the crash still there: one warm-up thread; no
`@invariant` on the position; `dissolve` at location 7; the morph `textureLoad` removed altogether (so the
signed coordinates are not the cause; they stay, the module is invalid SPIR-V without them); bounds checks left
to the device; `foliage_wind_field` removed; the foliage branch removed. Removing the cloth branch, or cutting
its matrix parameter, was the only change that compiled. An early return at the top of `cloth_wind_world` did
not help: it is the call, not the body.

The branch `android-fixes` with its switches was not used and is not needed for this.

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

## 3. On the folded tier an imported refractive material sees black behind it (open design choice)

**On:** Android and the web, the tiers built with `fold_scene_inputs` (`native/shared/build.rs`), where the seven scene
inputs live in the per-frame group 0.

**What happens:** there, an imported refractive material gets no snapshot of the scene behind it:
`frame_graph_runtime.rs` keeps `imported_refraction` out of `FRAME_FEATURE_SCENE_SNAPSHOTS` when the inputs are
folded. In a frame with no other scene-reading material its scene-colour input is the black 1×1 stub, so it refracts
black. Until 11 December 2026 that slot held `hdr_rt` itself, the texture the pass draws to: wgpu refused the pass,
and Bloom's Vulkan backend sampled the image in an undefined layout.

**The choice:** to show the scene through such a material on these tiers, take the snapshot there too: one copy of
`hdr_rt` (and of depth, if the material reads it) per frame that draws one. Not built; on the owner's list.

**How to see the folded tier off a phone:** `RUSTFLAGS="--cfg fold_scene_inputs" cargo test --release --test
golden_render` in `native/shared`, with a target folder of its own (`CARGO_TARGET_DIR`), runs the goldens with the
inputs folded, on any computer.

## 4. A game's `perry.toml` features line did not reach the Android build (toolchain of 11 December; open until checked with a newer one)

Seen on 12 December 2026 while building a game twice for a Pixel 4a, once on wgpu's Vulkan and once on Bloom's own
(`vulkan-backend`), with the Perry compiler built from PerryTS main at commit `2dbb8d0a4d`.

**What happened:** the game's `perry.toml` got

    [native-library."@bloomengine/engine"]
    features = ["vulkan-backend"]

and the build went through with exit code 0, but the engine in it was the default one: wgpu. Nothing in the
build's output says which features the engine crate was built with.

**How it was caught:** by a string that only the backend holds. `strings -a lib<game>.so | grep -c "bloom
vulkan: zeroing"` gave 0 for the build that should have had the backend (it is 1 when it is in). Without that
check the two builds would have been the same engine, and the comparison would have measured nothing.

**What was done instead:** `vulkan-backend` was added to the `default` features of `native/android/Cargo.toml` in
the engine checkout for the one build, and taken out again (never committed). The marker then read 1. After a
change of features, delete the game's `.perry-cache` and `node_modules/.cache/perry` and touch `src/main.ts`, or
the old engine is linked again.

**The likely cause:** that compiler is 45 commits older than PerryTS/perry#16514 ("read `[native-library]` from
the entry file's project", merged 11 December 2026). The game's build calls `perry compile --target android
src/main.ts` from the project folder, the case that change is about. Not confirmed: check with the next
toolchain, by the same marker, before trusting the line.

**Until then:** whoever builds a game with a non-default engine feature for Android checks the built library for
something only that feature brings.

Two more things met in the same build, both about building a game from a copy of its folder:

- `node_modules/@perryts/storekit` is a relative link out of the game's folder; in a copy it points nowhere and
  the compile stops with "Cannot find package '@perryts/storekit'". Point it at the package by its full path.
- The engine's `native/third_party/bloom_jolt/build/android-aarch64/lib` is taken as it is when the two archives
  exist. Empty archives left there by an earlier cross-check gave one undefined symbol at the game's link
  (`bj_global_init`), far from its cause. Delete the folder and the next build makes the real ones.

## 5. What a phone needs, and what it is told when it has less (13 December 2026)

Bloom's own Vulkan backend is the backend of an Android build for 64-bit ARM (`native/shared/build.rs`,
`default_backend`), and for x86_64, which is for the emulators only: CI's `android-emulator` job runs the golden
kit there. A game for the store is built for arm64-v8a. 32-bit ARM and x86 are not Bloom's targets (14 December
2026, issue 402): there is no OpenGL ES path on Android, and CI builds neither. It
needs Vulkan 1.1 with a swapchain and the renderer's limits. A phone with less stops at start with one line in
logcat, tag `BloomPanic`:

    This device is below Bloom's minimum (Vulkan 1.1 with a swapchain, within the renderer's limits): <what was found>

There is no second backend behind it. wgpu, with its Vulkan and its OpenGL ES, is in a build with the feature
`wgpu-backend` (for a game: `features = ["wgpu-backend"]` under `[native-library."@bloomengine/engine"]` in
`perry.toml`; see section 4 for how to check that the line arrived), and since 14 December 2026 it too uses Vulkan
only. The `debug.bloom.backend gl|vulkan` property that picked wgpu's OpenGL ES is gone; it is ignored if set.

**What OpenGL ES gave on the one phone tried** (before the switch was removed). On a Pixel 4a (Adreno 618,
Android 13) the wgpu build with `debug.bloom.backend=gl` found the adapter and stopped two seconds after start: "adapter is below Bloom's active
platform renderer contract: max_sampled_textures_per_shader_stage requires 19, adapter has 16". So on that phone
OpenGL ES was no way to a picture before this change either. One phone, one run (the number is the driver's, not a
race); other OpenGL ES drivers were not tried.

**For a game's manifest**, so that the store does not offer the game to a phone that cannot start it:

    <uses-feature android:name="android.hardware.vulkan.version" android:version="0x00401000" android:required="true" />
    <uses-feature android:name="android.hardware.vulkan.level" android:version="0" android:required="true" />

The first line is Vulkan 1.1. Neither line says anything about the renderer's limits: a phone can pass the store's
filter and still get the sentence above.

**The device check before the game starts** (`native/shared/src/device_verdict`, `native/android/src/device_check.rs`).
A game's own shell asks the engine before it starts the game:

    BloomGameBridge.nativeDeviceUnsupported(filesDir: String, build: String): String?

`filesDir` is the Activity's files directory, and `build` the app's version code. The answer is null when the game
may start. Otherwise it is what the device has, which completes "This device has: …" on the screen (for example
"Vulkan 1.0 only (Adreno 405)"). The same sentence as above goes to logcat with tag `BloomEngine`. On a refusal
the shell shows a screen and does not start the game, so the process does not crash. A shell that does not ask
stops with the panic above, as before. `docs/android/BloomDeviceCheck.kt` is a reference screen to copy into a
shell, with the two lines the shell needs. The screen says: "<App> can't run on this device", "It needs a phone or
tablet with Vulkan 1.1 graphics. This device has: <found>.", then a Close button.

An app that runs through Perry's own Activity (`perry run android`, Perry's template) gets the same check without a
shell of its own, once Perry has PerryTS/perry#16843. The engine exports `perry_device_unsupported_reason(files_dir,
build)`, and Perry's Activity shows "<App> can't run on this device" with the text "It needs a phone or tablet with
Vulkan 1.1 graphics. This device has: <found>." and a Close button. Without that Perry, the symbol is unused.

The check refuses, in this order:
1. no Vulkan loader;
2. a loader below 1.1 (`vkEnumerateInstanceVersion`; a loader without it is 1.0);
3. a driver that refuses a 1.1 instance;
4. no device with 1.1;
5. no 1.1 device with a swapchain;
6. every such device on the deny list (`device_verdict/deny.rs`). The list is empty, and an entry comes only from a
   real crash report, named in the entry. It matches on vendor, device, a part of the name and a range of driver
   versions. The device then has "a graphics driver known not to work with Bloom (<name>, driver <version>)".

It creates an instance with no extensions, lists the devices and drops the instance. It needs no surface, takes
a few tens of milliseconds, and runs once per process. It does not check the renderer's limits; those are still
checked when the device is opened.

**The cost of a driver that crashes in the check.** The probe runs inside the driver and can take the process down.
A marker file in `filesDir` (`bloom_device_probe`: a count and the build) is written before the probe and removed
after it, whatever the verdict. A start that finds the marker from two starts of the same build in a row refuses
without probing ("a graphics driver that stopped the app during its device check at the last 2 starts"). So such a
phone crashes twice, and from the third start on it shows the screen. The marker stays until the build changes:
an update probes again.

**ABIs.** Build store releases for arm64-v8a only. x86_64 is for emulators: the CI golden kit runs there, and
nothing else is claimed for it. There is no 32-bit build.

**Seen on the phone with this backend** (same Pixel 4a, the low-poly game, engine main of 13 December, three runs):
start, into a level, home and back, a change of the surface's size, screen off and unlock: one process throughout,
the picture right after each, 60 frames a second before and after (median 16.73 ms, none over 34 ms in windows of
12 to 20 s; the longest frame in the first 4 s after a return from home was 33.4 ms). The wgpu build gave the same
numbers. Not tried: turning the phone by hand (the game is fixed to landscape), a second phone, any Mali GPU.
