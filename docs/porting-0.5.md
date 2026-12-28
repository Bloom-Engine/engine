# Porting a game from 0.4.19 to 0.5

What a game written against Bloom 0.4.19 must do, and what it may want to do, to run on 0.5. The
API consistency sweep (colours 0–255, degrees, `Texture.handle`) was already in 0.4.19; it is in
[migration-0.5.md](migration-0.5.md).

No exported function and no native function was removed or renamed. No native function changed its
parameters. One TS function changed its type (`loadModelAsync`, below).

## 0.5.1

The default font is now Noto Sans (proportional, OFL) instead of Courier New, which could not be redistributed. Text measurements and wrapping change; games that rely on monospace should load their own font. Box drawing, block elements, arrows, common math symbols, geometric shapes, card suits and music notes are kept (box drawing keeps cell-width glyphs). Arabic and Hebrew are no longer in the default font: load a font for them until the per-script fallback chain lands.

`readFile` now reads a file that is not entirely valid UTF-8 with its bad bytes as U+FFFD
(once logged, naming the file) instead of returning `""`, and drops a leading byte-order mark,
the same on every platform as on the web. Web asset paths are percent-encoded per segment, so
files named in any script, or with `%`, `#` or `?`, load; glTF external URIs are percent-decoded.

[Runtime UI](ui.md) adds the optional `/ui` module, root and `/core` exports and scalar FFI functions. Existing signatures are unchanged. Clear the game’s `.perry-cache/` before compiling against the new manifest.

[Screen readers](ui.md#screen-readers): the runtime UI adds `bloom_ui_accessibility`, `bloom_ui_announce` and `bloom_get_accessibility_preference`, query fields 48–50 and command 5; nothing is renumbered. Slider steps and drags in one frame now apply in arrival order.

[Octahedral impostors](imposters.md) are opt-in.
The core module now exports the impostor API, including [`setImposterAtmosphere`](imposters.md#custom-atmosphere) for matching a custom material’s haze.

With SSAO on, glossy creases reflect less sky. To isolate the specular
change while keeping GTAO enabled in both images, run
`cargo test --release --lib specular_occlusion_tests::render_groove -- --ignored`
in `native/shared`. The 720p views and 4× crops are in `target/specocc/` at the
repository root. Each crop shows the old lighting on the left.

Existing custom materials need no shader changes. ABI 4 appends two rectangles to
`PerView` and keeps the group 4 names and bindings for scene readers. Decay now
follows elapsed time, so a trail lasts the same time at different frame rates.

Use `compileMaterialInstanced(source, true)` or `compileMaterial(source, true)` to
enable `impulse_at`, `impulse_push` and `impulse_prev_at`. These opaque or cutout
materials keep the five PBR maps and omit scene inputs and planar reflections.
Existing `splatImpulse` calls work with either layout.

The material ABI now exposes group 2 bindings 14–17 (terrain arrays and sampler) to both vertex and fragment shaders and adds them to [`readsImpulse`](impulse-field.md#choosing-the-bindings).

`setImpulseField(extentMetres, texels, followCamera)` defaults to `(128, 256, false)`.
Use a power of two from 128 to 1024. Changing extent or resolution clears the field.
`setImpulseDecaySeconds(s)` sets the time to reach 2% strength, initially 2 seconds.
See [Impulse field](impulse-field.md) for an example.

Depth of field with TAA off at native resolution now keeps bloom, SSR, SSGI, fog and light shafts.

[`setWhiteBalance(kelvin, strength)`](quality-presets.md#white-balance) neutralises a light's colour before exposure and defaults to off.

[Bokeh depth of field](depth-of-field.md) is opt-in with `setDepthOfFieldBokeh(true)`. Use `setDepthOfFieldLens` for a physical lens. Existing games keep the 16-tap gather.

With SSAO on, sloped open surfaces no longer darken in vertical bands: GTAO reads full-resolution depth for its horizon scan. Such surfaces render brighter than before; creases keep their shading.

Dissolves (`setDrawDissolve`, skin-level fades) now step with the frame count instead of game time, as custom materials already did, so a paused game's fade still resolves under TAA. With TAA off the pattern holds still.

## Must do

1. **Clear Perry's cache.** The native manifest gained 218 functions. Delete the game's
   `.perry-cache/` (and `node_modules/.cache/perry` for Android) and touch `main.ts`. Otherwise
   new calls silently do nothing.
2. **`loadModelAsync` returns a `Model` at once, not a `Promise<Model>`.** Loader threads prepare
   the file, and frames finish it within `setModelUploadBudget`. Until `isModelReady(model)` is
   true:
   - drawing it draws nothing;
   - its bounds are a box at the origin;
   - its counts are 0;
   - `findJoint` returns -1;
   - `attachVirtualGeometry` returns false.

   `await loadModelAsync(p)` still compiles but gives a model that is not ready. Wait on
   `isModelReady`, show progress with `modelLoadProgress`, or use `loadModel` where a blocking
   load is fine.
3. **Recook cooked scenes (`.bscene`).** The scene format went from 1 to 4:
   - 2 added texture transforms, normal scale and occlusion strength;
   - 3 kept the emissive strength apart from the emissive factor;
   - 4 keeps the joints of moving, unskinned meshes.

   An older file is refused with `cooked scene version N is incompatible; recook with format 4`.
   Recook with the cooker of the same engine revision:
   `cargo run --release --manifest-path tools/bloom-cook/Cargo.toml -- scene-store …`, then
   `asset-index`. See [cooked-asset-store.md](cooked-asset-store.md). Never edit version fields in
   place.
4. **Check the targets.** The renderer runs on Bloom's own GPU layer:
   - Metal on Apple platforms;
   - Direct3D 12 on Windows;
   - Vulkan on Linux and Android;
   - WebGPU on the web.

   Gone: 32-bit Android, Linux OpenGL, Android OpenGL ES, and the WebGL fallback. A browser
   without WebGPU now gets a page that says so. Android needs Vulkan 1.1. A game shell can call
   `BloomGameBridge.nativeDeviceUnsupported` to show a message instead of failing
   ([android-known-issues.md](android-known-issues.md)). The first engine build fetches the
   pinned GPU layer once ([gpu-interface.md](gpu-interface.md)).
5. **tvOS remote:** play/pause is now `GamepadButton.START` only, no longer also Escape. A game
   that paused on Escape from the remote must listen for START.

## Pictures that change without a code change

Look at these before shipping:

- **2D textures** are decoded from sRGB in the batched 2D shader. Sprites used to draw lighter than
  flat colours of the same value. This shows in every 2D game.
- **Emissive strength** (`KHR_materials_emissive_strength`) now multiplies the glow of glTF
  models and cooked scenes. Files with that extension glow brighter. To get the old look, call
  `setEmissiveStrengthHonoured(false)` before loading.
- **glTF import** now honours more of the format:
  - texture transforms, normal scale and occlusion strength;
  - occlusion on the second UV set;
  - strips and fans;
  - more than four bones per vertex;
  - CUBICSPLINE and STEP keys;
  - lamp strength.

  Meshes without normals are lit flat. `tools/gltf_import_changes.py <folder>` lists the models
  that change.
- **Foliage:**
  - cut-out leaves use diffuse transmission instead of a wrap term that was 2.7 times too bright;
  - the thin-leaf shading lost a stray factor of pi.

  Tune with `setLeafTransmission` and `setModelLeafTransmission`.
- **Lighting:**
  - bounced light is decoded from sRGB and counts vertex colours;
  - environment specular is weighted by multi-scatter energy;
  - far point lights are no longer dropped;
  - surfaces inside a room box no longer take open-sky light.
- **Ray queries** are on by default on Direct3D 12 and on Vulkan off Android. Turn them off with
  `setHardwareRays(false)` before `initWindow`.

## Calls that only work at the right time

These are new, so they matter only to games that adopt them.

| Call | When |
|---|---|
| `setSurfaceScale` (iOS, iPadOS, tvOS) | before `initWindow`, or a game that loads before its first frame holds full-size (4K on a TV) targets until then |
| `setShadowMapSize`, `setHardwareRays(false)`, `requestVirtualGeometry`, `setCharacterShadowCapacity`, `setSkinScatteringCapacity` | before `initWindow` |
| `setMaxTextureSize`, `setTextureStreaming`, `setModelCpuGeometry`, `setModelSkinnedCpuGeometry`, `setEmissiveStrengthHonoured`, `setSkinLodFirst` | before loading the models they should apply to |

## Memory on small devices (phones, TVs)

Each of these is off by default:

- `setSurfaceScale(0.5)` before `initWindow`.
- `setModelCpuGeometry(false)` drops the CPU copy of static meshes, about 60 bytes a vertex.
  Picking, the path tracer, box cuts and (without ray queries) bounced light then pass over those
  meshes.
- `setModelSkinnedCpuGeometry(false)` drops the CPU copies of skinned and morphed meshes: about 200
  bytes a vertex of a drawn figure, and its morph deltas. Register skin profiles
  (`setSkinMaterialProfile`) before loading the figures; one registered later doesn't reach them.
- `setMaxTextureSize(1024)` and `setTextureStreaming(budgetMb)`. `getTextureStreamingResidentMb()`
  says what the streamed textures hold now and `getTextureStreamingWholeMb()` what they would take
  whole; textures that do not stream are in neither.
- `setTextureBudget(megabytes)` keeps all textures within one budget, those that can't stream
  included; `setTextureBudget(TEXTURE_BUDGET_AUTO)` takes an estimate by the device's memory
  ([quality-presets.md](quality-presets.md#texture-budget-by-memory)). With a budget, the streamed
  textures give back a quarter of what they hold while the system is short of memory, half when it is
  critical. With `setTextureStreaming` alone they don't. iOS, tvOS and visionOS tell the engine. On Android the game's Activity has to, from any thread: declare
  `@JvmStatic external fun nativeOnTrimMemory(level: Int)` in `BloomGameBridge` and call it from
  `onTrimMemory(level)`, and with 15 (`TRIM_MEMORY_RUNNING_CRITICAL`) from `onLowMemory()`. Only
  levels 10 to 19 count. Android 14 and later no longer send those; there the Activity can look at
  `ActivityManager.getMemoryInfo()` every few seconds and pass 10 while its `lowMemory` is true.
- `setSkinLodFirst(1)` skips the finest level of skinned figures.
- `setSceneCovered` and the cover budgets behind a loading screen.
- `BLOOM_MEM_STATS=1` logs where the memory goes: a `bloom mem:` line on stderr about once a
  second, from the end of a frame (and while no frame ends, from a thread of its own). It has the
  process's footprint (Apple's systems), the GPU memory by kind as `getGpuMemoryMb` gives it (Metal),
  and the GPU memory of each feature on every backend: shadow cascades, character tiles, lamp
  shadows, virtual shadow pages, virtual geometry, impulse field and clouds, in MB. Its `static blas` part is
  the ray scene's static meshes: their memory, how much of it is compacted and what that took before.
- `setBlasCompactionBudget(mib)`: static meshes' ray-tracing structures are copied into ones that fit
  once they are built, which gives about half their memory back with the same picture. MiB of copies a
  frame: 32 by default with Bloom's Metal, 0 (off) by default elsewhere. Set it before the level loads.
- `setBlasLoadingLimit(mib)`: a static mesh's ray-tracing structure is made in the frame that builds it, no
  longer when the mesh is uploaded, and builds wait a few frames while this many MiB of built ones are not yet
  compacted. 512 by default, 0 never waits. The loading peak is about the final size plus this.

## New APIs, by area

- **App and device:**
  - app state: `getAppState`, `getAppStateChanges`, `getBackgroundSeconds`;
  - saved values: `kvSet`, `kvGet`, `kvRemove`, `kvSync`, cloud with `kvSetCloud`,
    `kvCloudAvailable`, `kvCloudChanges`;
  - device: `getDeviceGravity`, `getThermalState`, `getLowPowerMode`, `getDeviceModel`,
    `getDeviceMemoryGb`, `getDeviceCores`;
  - memory: `getMemoryFootprintMb`, `getMemoryAvailableMb`, `getMemoryPressure`,
    `getGpuMemoryMb`, `getCpuGeometryMb`;
  - frames: `setFramePacing`, `getGpuFrameMs`;
  - downloadable packs: `assetPack*`;
  - misc: `restartApp`, `setCrashReportPath`;
  - monitors: `getMonitorCount` and friends, `setMonitor`;
  - split screen: `setSplitViewCount`, `setSplitViewCamera`, `getSplitViewRect`.
- **Gamepads** ([gamepads.md](gamepads.md)): one contract on every platform. Buttons are named by
  position (`GamepadButton`, `GamepadAxis`).
  - per-pad reads: `getGamepadCount`, `getGamepadAxisAt`, `isGamepadButton{Down,Pressed,Released}At`;
  - pad events and kind: `isGamepadJust{Connected,Disconnected}`, `getGamepadKind`,
    `getGamepadButtonLabel`;
  - settings and rumble: `setGamepadDeadzone`, `gamepadRumbleAt(pad, low, high, seconds)`.
- **Text:** `lineBreaks` (Unicode line breaking; Thai by word), `drawTextWrapped`,
  `drawTextWrappedEx`, `measureTextWrapped`, `measureTextWrappedEx`.
- **Models:**
  - loading: `isModelReady`, `modelLoadProgress`, `setModelUploadBudget`, `setModelBuildBudget`, `setModelLoadPriority`, `setStreamingBudget`, `getStreamingResidentMb`, `prefetchModel`;
  - textures: `raiseModelTextures`, `modelTexturesReady`, `releaseModelTextures`,
    `getTextureStreamingResidentMb`, `getTextureStreamingWholeMb`, `loadTextureArray`;
    `setTextureBudget` and `getTextureMemory` for one budget over all textures;
    `hintTextureView` and `texturesSettled` before a camera cut;
  - virtual geometry: `requestVirtualGeometry`, `attachVirtualGeometry`, `drawModelVirtual`;
  - draw options: `setDrawShadowCasting`, `setDrawDissolve`.
- **Animation:**
  - blending and rate: `animSetBlend`, `animSetBlendSync`, `animSetClipRate`;
  - IK and feet: `animSetIK`, `animSetIKPole`, `animSetFoot*`;
  - seeking: `animSeek`, `animSeekPhase`;
  - morphs: `animSetMorphWeight(s)`;
  - ragdoll: `configureRagdoll`, `setRagdollJoint`;
  - clean-up: `freeAnimation`.
- **Scene and lights:** `addSpotLight`, `addPointLightWithShadow`, `setLocalLightShadows`,
  `setSceneNodeLocalShadow`, `setSceneNodeWarm`, `setSceneWarmBudget`.
- **Lighting and post:**
  - bounced light: `setIrradianceVolume`, `setBounceLight`, `setTracedGi`;
  - rooms: `setRoomBox`, `setRoomOccluder`;
  - shadows: `setShadowDistance`, `setShadowFilter4Tap`, `setFarShadow`;
  - colour and effects: `setColorGrade`, `setNightVision`, `setDepthOfFieldRange`;
  - atmosphere: `setVolumetricFog`, `setVolumetricClouds`, `setAerialPerspective`, `setWeather`;
  - upscaling: `setPlatformUpscaler` (MetalFX on Apple).
- **Characters and materials:** `setSkinMaterialProfile`, `setFiberMaterialProfile`,
  `setEyeMaterialProfile`, `setStrandLight`, `setStrandLightSteps`, `setCharacterShadows`,
  `setSkinScattering`, `registerFabric`.
- **Audio:** `unloadSound`, `unloadMusic`, `setMusicLowpass`.
- **New modules:**
  - `@bloomengine/engine/stream` for open worlds: `openWorld`, `addTile`, `updateWorld`, entities,
    world events and saves ([world-format.md](world-format.md));
  - `@bloomengine/engine/weather`: `weatherSet`, `weatherTo`, `weatherUpdate`, `weatherDraw`.

Physics has no new API.

## Toolchain

- **Perry:** tested on Perry 0.5.1663–0.5.1665. The known Perry issues in
  [CLAUDE.md](../CLAUDE.md) (the i64 arrays, packed strings) still apply.
- **package.json:** the native libraries changed:
  - macOS links IOKit, for HID pads;
  - iOS links CoreMotion;
  - Windows adds `hid` and `setupapi`, and Jolt is now inside the engine's library.
- **Windows:** Direct3D 12 compiles shaders with DXC unless the game ships a cooked shader pack
  ([d3d12-backend-known-issues.md](d3d12-backend-known-issues.md)).
