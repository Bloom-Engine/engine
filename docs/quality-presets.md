# Quality presets

Bloom keeps its raylib-style individual switches, but a preset is a complete
starting policy rather than a bag of effect toggles. Resolution, temporal
reconstruction, upscale filtering, sharpening, and optional effects move
together:

| Preset | Render scale | TAA | Upscale | Composite sharpen | Main effects |
|---|---:|---|---|---:|---|
| Off | 0.50 | Off | Bilinear | 0.00 | Base HDR/tonemap only |
| Low | 0.67 | Off | Catmull-Rom | 0.25 | Bloom |
| Medium | 0.75 | On | Catmull-Rom | 0.40 | Shadows, SSAO, bloom |
| High | 0.85 | On | Catmull-Rom | 0.45 | Medium + SSR, SSGI, subtle chromatic aberration |
| Ultra | 1.00 | On | Native | 0.85 | Full effect stack |

The presets also set how many samples a material's texture arrays (terrain layers) take along a
footprint that is longer than it is wide, so that ground stays sharp at a low angle: 1 for Off and
Low, 4 for Medium, 8 for High and 16 for Ultra. On a low-class mobile GPU and in a browser every
preset has 1. `setTextureArrayAnisotropy()` overrides it.

What it costs, in a case close to the worst: ground at a low angle on every one of 2048 x 2048 pixels,
three layers with albedo and normal, on an M1 Max. The six samples a pixel take 0.5 ms at 1, and 0.9 ms
more at 4, 1.4 ms more at 8 and 2.1 ms more at 16. Weaker GPUs have not been measured.
(`array_anisotropy_tests::what_it_costs` in `native/shared`.)

`setQualityPreset()` applies the row as one operation. Call individual setters
afterward to override it:

```typescript
import {
  QualityPreset,
  setQualityPreset,
  setMotionBlurEnabled,
  setRenderScale,
} from "@bloomengine/engine/core";

setQualityPreset(QualityPreset.Ultra);
setMotionBlurEnabled(false);

// Or retain High's effect policy while choosing a custom resolution.
setQualityPreset(QualityPreset.High);
setRenderScale(0.90);
```

The short-range contact occlusion is in no preset: switch it on with `setContactOcclusion()`
([contact-occlusion.md](contact-occlusion.md)).

## First-run default

A renderer that has not received a preset starts at render scale `0.75`, TAA
on, Catmull-Rom upscale, composite sharpen `0.50`, and no extra CAS pass. The
former `0.50` default shaded only one quarter of the output pixels and read as
broken image quality at ordinary window sizes. The new default shades 56.25%
of output pixels, while Off and Low preserve explicit performance tiers.

Render resolution and anti-aliasing are independent. `setTaaEnabled()` never
changes `render_scale` and does not rebuild resolution-dependent targets.
Use `setRenderScale()` for resolution, or enable dynamic resolution when a
fixed frame-rate target matters more than a fixed scale.

## White balance

Import `setWhiteBalance` from `@bloomengine/engine`. Set the temperature of
the light you want to neutralise. For example, `setWhiteBalance(2000, 1)`
makes a grey card under a 2000 K lamp look grey. Use strength `0.5` to keep
half the warmth. Strength is clamped to 0–1 and positive temperatures to
1000–25000 K. Zero strength or nonpositive kelvin turns it off (the default).
6504 K selects the engine's D65 daylight white.

The final composite applies Bradford adaptation to linear HDR before exposure
and tonemapping. It preserves the card's luminance. Auto-exposure metering and
bloom extraction run earlier, so changing white balance leaves both alone.

## Sharpening

The preset table uses Bloom's existing composite-pass unsharp mask, so Medium
through Ultra do not add a render pass. The separate contrast-adaptive sharpen
pass remains opt-in through `setCasStrength()` and defaults to zero in every
preset. This avoids paying for two sharpen stages or producing double halos.

At sub-native scale, texture mip bias, TAA sample weighting, and projection
jitter already follow the selected render extent. Catmull-Rom is used for Low,
and the TAA resolve performs temporal upscaling for Medium and High. Ultra
renders at native resolution and uses TAA only for anti-aliasing and
sub-pixel accumulation.

## Device classes (phones, tablets, TVs)

On Android, iOS, tvOS and visionOS the engine puts the device in a class when it starts
(`native/shared/src/device_class.rs`, issue 769): **low**, **mid** or **high**. The class is
decided from the GPU, the hardware model and the memory. Anything else is **desktop**, and
there the class changes nothing.

| Class | Output pixels at most | Starting preset | Shadows | Texture cap | Lens effects | Target |
|---|---:|---|---|---:|---|---:|
| low | 1.2 MP | Low | on: 1024 maps, 40 m, staggered | 1024 (under 4.5 GiB), else 2048 | off | 30 fps |
| mid | 2.1 MP | Medium | 2048 maps | 2048 | as the preset | 60 fps |
| high | 3.7 MP | High | 2048 maps | 2048 (under 4.5 GiB), else 4096 | as the preset | 60 fps |

How the table is used:

- **Output pixels.** The output scale is chosen so the surface holds at most that many pixels,
  and is never below 0.5. A Pixel 4a's 1080 x 2340 panel gets 0.68; a 4K TV of the low class
  gets 1080p.
- **Lens effects.** On the low class these are chromatic aberration, motion blur and film grain.
  They stay off in every preset the game picks later, too.
- **Skin LOD.** The low class also sets the skin LOD bias to 0.7.
- **Volumetric clouds.** Phones, the TV and the web march them at low quality
  (`setVolumetricCloudQuality`). The low class also keeps them out of the environment
  (`setVolumetricCloudReflections`): reflections, rough reflections and the sky's light show the
  clear sky. A game that calls `setVolumetricCloudReflections` keeps its choice.
- **Texture cap.** The largest edge a model's texture keeps, whatever its file: a PNG, JPEG or DDS
  is downscaled as it is decoded, a KTX2 texture loads from its first mip level that fits, and
  texture streaming raises it no further. A game that calls `setMaxTextureSize` keeps its choice
  (0: no cap).
- **Texture arrays.** A material's texture arrays get the texture cap too, and the low class drops
  one more top mip level (issue #836): a 4096 array keeps 1024 on a low device under 4.5 GiB,
  2048 on one above, 2048 on mid. A cooked array (`loadTextureArray`) keeps its cooked chain from
  the first level kept down, so nothing is cooked twice; a compressed array keeps a larger level
  rather than one that is not whole blocks. `createTextureArrayFromFiles` halves each layer as it
  is decoded. Arrays a game builds from its own texels are left alone. Unless the game set it, the
  cap is the one model textures have, so `setMaxTextureSize` moves both;
  `setTextureArrayDetail(dropLevels, maxSize)` sets the arrays' own and pins it.
- **Virtual geometry.** Each class has its own budget for virtual geometry: the error threshold
  is set with the rest, and the page pool and its other allocations when the game calls
  `enableVirtualGeometry()` without a size. See the table below.

### Texture budget by memory

`setTextureBudget(TEXTURE_BUDGET_AUTO)` takes a budget for all textures from this table
(`AUTO_TEXTURE_BUDGET_MOBILE` and `AUTO_TEXTURE_BUDGET_DESKTOP` in `device_class.rs`). No class sets a
budget by itself: a game that doesn't ask has none. The memory decides, not the class: a low-class
phone with 6 GB gets the row for 6 GB.

| Memory | Phones, tablets, TVs | Desktops |
|---|---:|---:|
| 3 GB and less | 370 MB | 1024 MB |
| 4 GB | 500 MB | 1024 MB |
| more than 4 GB | 512 MB | 1024 MB |
| 8 GB and more | 512 MB | 1536 MB |
| 16 GB and more | 512 MB | 3072 MB |

**All of these are estimates to start from; none is measured on a range of devices.** Where the
graphics card may have its own memory (Linux, Windows), which the engine doesn't read, a desktop
gets 2048 MB at most, and 2048 MB when its memory is unknown. A number the game gives counts instead.

### Interactive foliage per class

| Class | Foliage interactors | Default impulse field |
|---|---:|---|
| desktop, high | 64 | 256 texels over 128 m |
| mid | 32 | 256 texels over 128 m |
| low | 16 | 128 texels over 128 m |

A game can still choose any field with `setImpulseField`. See `docs/impulse-field.md`.

### Virtual geometry per class

| Class | Page pool | Error threshold | Cluster records | Selected clusters | Instances | Upload a frame | Page reads | Fixed memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| desktop, high | 128 MiB | 1 px | 1,048,576 | 1,048,576 | 65,535 | 16 MiB | 32 MiB | about 494 MiB |
| mid | 96 MiB | 1.5 px | 524,288 | 262,144 | 32,768 | 8 MiB | 16 MiB | about 267 MiB |
| low | 64 MiB | 2 px | 262,144 | 131,072 | 16,384 | 4 MiB | 8 MiB | about 150 MiB |

"Fixed memory" is what enabling virtual geometry takes before anything is drawn: the pool, the
cluster table on the GPU and its copy on the CPU (128 bytes a record each), the selection and
its indirect draws (48 bytes a cluster), the instances (224 bytes each), a frame of uploads and
the page reads' reservation. Desktop is what the engine used before classes had a budget, so
nothing changes there. Why these values: `docs/virtualized-geometry.md`, "Device classes".

The pins work as for every other setting: `enableVirtualGeometry(mb)` with a size uses that
size on every device, and `setVirtualGeometryErrorPixels` keeps the game's threshold from the
class and the governor.

A game changes nothing to get this. Anything a game sets itself wins, and only that one setting:

- A setter called before the window opens is kept: `setShadowMapSize`, `setMaxTextureSize` and
  `setTextureArrayDetail`.
- A setter called after it overrides the class.
- Either way the setting is pinned. Neither the class nor the run-time governor touches it again.

To try a class on another device, set `BLOOM_DEVICE_CLASS=low|mid|high|desktop` (Android:
`adb shell setprop debug.bloom.class low`). To print what was chosen and why, set
`BLOOM_QUALITY_LOG=1` or `BLOOM_MEM_STATS=1` (Android: `debug.bloom.qualitylog 1`). The output
is one line for the class and one line for what it set:

    bloom quality: class low (GPU family) gpu 'Adreno (TM) 618' model '' memory 5.5 GiB panel 1080x2340
    bloom quality: class low sets preset 1 output-scale 0.68 (1080x2340, at most 1.2 MP) shadows on ... target 30 fps; pinned by the game: []

## The quality governor (phones, tablets, TVs)

A mobile class also starts a governor (`native/shared/src/quality_governor.rs`). It adjusts five
settings, one step at a time, to hold the frame rate:

- render scale, in steps of about 10%;
- virtual geometry's error threshold, doubled at each step up to 4x the class's (2 px on the
  low class: 4, then 8). Only while virtual geometry is on;
- bloom;
- shadows;
- output scale, in steps of about 15%. Each output step recreates the swapchain, so after one the
  governor waits 10 s before the next.

It also chooses the pace: the display's rate (60) or half of it (30).

**What it measures.** The GPU's frame time, read from timestamps a frame or two late, so the
frame never waits for the GPU. Where the device has no timestamps, it uses the CPU's frame time.
It does not count the first 3 s, or any frame longer than 4x the target (a load or a pipeline
compile).

**Pace.**

- The game's `setTargetFPS` is a ceiling, and the governor starts at it.
- At 60 the governor never lowers the settings below what the class started with. After 2 s of
  missing 60 at those settings it halves the pace to 30.
- At 30 it spends the spare time on picture: render scale goes up towards 1.0.
- It returns to 60 after 10 s with the frame under 12 ms.
- A game that calls `setFramePacing` keeps its own pace.

**Steps down** happen above 0.92x the frame-time target, at most every 0.5 s. They go in this
order: render scale down to the class's floor, then coarser virtual geometry, then bloom off,
then shadows off, then output scale down. A render-scale step that does not make the frame at
least 3% faster is taken back, and render scale is left alone for 30 s. Such a frame is limited
by geometry, not pixels: on a Pixel 4a the Sponza scene's main pass stayed at 11.6 ms from
render scale 0.67 down to 0.40. Coarser virtual geometry, the next step, is the one that helps
such a frame. A geometry step that does not buy 3% is taken back and held out the same way.

**Steps up** happen only after 2 s under 0.7x the target, and at least 3 s after the last step.
They go in the reverse order. Output scale, shadows, bloom and the geometry threshold only come
back as far as the class started them; render scale goes up to 1.0.

**Heat.** The governor reads the device's thermal state once a second (Android's `AThermal`,
Apple's `thermalState`).

- A headroom of 0.85 or more, or a state of serious or worse, takes one step down at once and caps
  the steps up. Another step down follows every 10 s while the device stays hot.
- A critical state also halves a 60 fps pace.
- The cap is lifted after 30 s of cool readings.

**What the game keeps.** The governor never moves a setting the game set itself (see the pins
above). It stays off when:

- the game turns on `setAutoResolution`;
- `BLOOM_GOVERNOR=0` is set;
- the renderer is headless (golden tests, tools).

Every step is one line under `BLOOM_QUALITY_LOG=1`, for example:

    bloom quality: over its frame time (45.0 ms smoothed, target 33.3 ms): pace 30 fps render-scale 0.60 output-scale 0.72 bloom on shadows on geometry-error 2

On Android, `adb shell setprop debug.bloom.env BLOOM_GOVERNOR=0,BLOOM_PASS_STATS=1` sets engine
variables for a diagnostic run. Only names that begin with `BLOOM_` or `BGPU_` are accepted.
