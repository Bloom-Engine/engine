# Temporal history contract

This document is the authoritative convention for renderer motion and history
work. It starts the common contract required by issue #135; individual effects
may use different storage or filters, but they must not reinterpret motion or
history lifetime.

## Motion vectors

- The velocity target stores current minus previous position in UV-sized units:
  `(current_ndc.xy - previous_ndc.xy) * 0.5`.
- NDC Y points up while texture UV Y points down. A consumer therefore
  reconstructs the previous texture coordinate as
  `vec2(current_uv.x - velocity.x, current_uv.y + velocity.y)`.
- The previous projection used for velocity carries the current frame's jitter
  on top of the previous unjittered projection. Static geometry consequently
  writes exact zero velocity instead of a jitter-phase delta.
- Rigid, skinned, and procedurally displaced draws must evaluate their previous
  position with the matching previous transform/deformation state. A deliberate
  zero velocity means the consumer must use camera/depth reprojection or reject
  history; it must not be treated as proof that the surface was stationary.
- Sky reprojection uses a direction (`w = 0`), not a finite reconstructed
  position.

## History validity

A temporal history has a separate validity state. A global frame counter is not
a substitute: effects can be enabled, disabled, resized, or suspended at
different times.

Invalid history must be replaced by the current filtered sample before ordinary
temporal blending begins. A ping-pong index advances only after its producing
pass wrote a valid current history.

History becomes invalid when any input changes in a way its rejection model
cannot represent, including:

- target creation or resize/render-scale change;
- effect enable/disable;
- switching between raster ownership and path-traced frame ownership;
- a parameter change that changes the history's radiance domain;
- an explicit camera cut/teleport reset.

## GTAO and specular lighting

With SSAO enabled, opaque PBR and clearcoat use the lower of material AO
and filtered GTAO for the sky reflection. Forward shading reads the previous
frame's AO and Hi-Z level zero before either is overwritten. It restores the
previous jitter and rejects off-screen samples, depth mismatches and mixed
2×2 depth footprints (2% tolerance). Cuts, invalid TAA history and resized
targets also leave only material AO. With TAA off, GTAO keeps its own history.

SSR misses use the current filtered AO. Hits keep the reflected scene colour.
The standard path accounts for the AO and contact shadow the composite will
apply, using the shadow weight stored in the 8-bit albedo target. Detailed
contact lighting uses coloured multibounce AO and skips that compensation.

## SSR implementation

SSR now owns `ssr_history_valid` independently of TAA:

- invalid history uses temporal alpha `1.0`, replacing stale or zero storage;
- valid history uses alpha `0.1`;
- the established roughness fade keeps wide-lobe surfaces on prefiltered IBL
  while preserving SSR ownership for valid smooth reflections;
- march thickness is evaluated against the same explicit-LOD-0 depth sample
  used to declare the hit, avoiding a coarse-Hi-Z footprint mismatch;
- accepted hit radiance is unchanged through 8 linear luminance units and
  bounded there before it can poison temporal history;
- resize, SSR toggles, SSR-strength changes, and PT-mode transitions invalidate
  it;
- frames owned by PT neither write nor advance SSR history;
- the existing two HDR history images, shader, pass count, and steady-state
  blend are unchanged.

Telemetry exposes `temporal_history.ssr_valid` and `ssr_index`. Unit and
headless-GPU tests pin initialization and every transition above.

The hit bound adds no texture fetch, allocation, pass, draw, or bind group.
It is a luminance dot/select/scale only on accepted hits. A more aggressive
rough-dielectric cutoff was qualification-tested and rejected because it
changed an existing transparent-GI receiver's material response; the
established IBL/SSR ownership curve remains matched on both sides.

## SSGI implementation

SSGI now owns `probe_history_valid` independently of TAA:

- invalid history uses the existing force-refresh route (`alpha = 1.0`);
- force refresh assigns current radiance directly, avoiding the undefined
  `invalid_history * 0` side of a nominal `mix(..., alpha = 1)`;
- valid history keeps the existing variance-adaptive four-frame EMA;
- placement dither is bounded to one half-resolution pixel rather than half a
  probe tile, and each probe retains its prior world position/normal so a
  depth-layer or surface change refreshes history instead of smearing it;
- non-finite half-float history, trace input, and trace output are replaced
  component-wise with zero; ordinary finite radiance is unchanged;
- degenerate depth-derived normals use finite fallback directions during probe
  placement and resolve, preventing NaN normals from rejecting every probe;
- the Hi-Z tracer treats only a mip-zero-confirmed front-depth crossing as a
  hit and continues marching after a coarse-footprint false positive;
- the existing temporal workgroup cosine-convolves all 64 directional samples
  once per probe, and resolve reads that diffuse result from the probe header
  instead of treating one normal-indexed octel as irradiance;
- resize, SSGI toggles, intensity/radius changes, transparent-GI route changes,
  and PT ownership invalidate it;
- suppressed frames neither preserve validity nor advance the probe ping-pong;
- the existing two 3D history images, production pass count, and steady-state
  filter remain unchanged.

Telemetry exposes `temporal_history.ssgi_probe_valid` and `ssgi_probe_index`.
The cached diffuse result plus prior geometric placement make each probe
header 80 bytes. Relative to the previous 48-byte header, continuity adds 32
bytes per probe (65,280 bytes at a 1920x1080 render size). It adds no texture,
bind group, dispatch, draw, or graph pass; diffuse caching continues to avoid
the probe-history texture lookup from each resolve sample.

## TAA/TSR implementation

TAA/TSR now separates history validity from its Halton jitter counter:

- invalid history keeps the established current-frame weight `1.0`;
- valid history keeps the existing four-frame warmup and render-scale-aware
  steady blend;
- resize, render-scale changes, and TAA toggles invalidate and reset storage;
- transitions between raster and path-traced scene color invalidate history,
  including progressive PT changing ownership without a mode change;
- the ping-pong advances only after the TAA pass wrote its current target.

Telemetry exposes `temporal_history.taa_valid`, `taa_index`, and
`taa_pt_owned`.

### Render scales

The full TAA upscales in two ways, by the render scale it resolves
(`TAA_FULL_FILTER_MIN_SCALE` in `taa_reconstruction.wgsl`):

| Render scale | Reads of the scene | History clamp | Depth and velocity, camera moving |
|---|---|---|---|
| 0.65 to below 0.95 | nine, the exact filter | the filter's own reads | where the colour is read (jitter-corrected) |
| 0.5 to below 0.65 | five, plus four for the clamp | a cross of its own | at the output pixel |

The detail lock of a moving camera exists in the first only. Both read the scene nine
times. Just below 0.75 the second makes fine detail in motion beat with the sixteen frames
of the jitter. In a game at 0.68, over three camera motions, the count of single-pixel dots
rose and fell by 38 to 57 % of its mean with the second and by 6 to 27 % with the first. The
first was 1 to 7 % sharper and had 4 to 12 % more such dots.

Dynamic resolution that crosses 0.65 changes between the two; every change of the render
scale starts the history anew anyway. A platform upscaler and the mobile temporal upscale
have filters of their own and are not affected.

### A soft read where the newest frame stands alone

The first path's filter is sharp, and one phase of it alone has lobes that show as single-pixel dots
and hard rims. The history averages them away, but not where the newest frame carries the pixel: fast
motion, freshly uncovered places, reactive surfaces. `setTaaSoftCurrent(radius)` (0 = off, the default)
blends in the mean of four bilinear reads, `radius` input texels off the centre on each axis, as the
newest frame's share goes from 0.35 to 0.80. The filter's residual fades out with it.

Measured with a radius of 0.25, dots a picture and sharpness (the mean absolute Laplacian, part of which
is the dots), off and on, in this repository's test scenes in fast motion (`taa_soft_tests.rs`, macOS):

| Scene | Scale | Dots | Sharpness |
|---|---|---|---|
| a wall with a random grey texture | 0.67 | 215.9, 63.8 | 30.4, 19.5 |
| the same | 0.75 | 238.7, 96.4 | 29.7, 21.2 |
| thin poles and wires | 0.67 | 124.8, 33.6 | 6.6, 3.3 |
| the same | 0.75 | 161.0, 55.4 | 7.4, 3.8 |

They hold nothing but fine detail in fast motion, so they show the loss of sharpness at its worst. A game
at 0.68, measured with an earlier form that kept the residual (taken from the soft read) and the sharp
indirect weight, had 90.5, 140.5 and 66.7 dots instead of 455.2, 521.4 and 101.2 in three camera motions,
and 9 to 11 % less sharpness. Close ground that rushes past gets softer as well.

- At rest the share is low and a settled surface hardly changes. Where the jitter hits a thin pole in one
  frame and misses it in the next, a pixel may take the newest frame even then: 2 % of the pixels
  of the poles changed, the picture by 0.06 of 255 in the mean.
- After a reset the first frame with a history still counts fully, so a new picture starts softer
  and gains its sharpness over the next frames.
- A pixel whose history lies outside the picture is read softly only if its share is high: in fast motion,
  or with no velocity of its own (the sky, a still surface). In slow motion it keeps the sharp filter.
- Below 0.65, from 0.95 on, and with the mobile temporal upscale or a platform upscaler it does nothing.

### A surface that travels with the camera

The depth test expects a surface that stands still in the world: it compares the history's depth with
the depth this point had in the previous camera. A vehicle or a figure seen from behind keeps its
distance to a moving camera instead. It fails the test on every frame, loses its history, and its edges
are never smoothed. `setTaaNearMatch(distance)` (0 = off, the default) changes this for surfaces up to
`distance` from the camera, along the view and in world units, while the camera moves:

- History at the present distance passes the depth test as well.
- Where a pixel's nearest surface moves differently from the one beside it, TAA prefers the newest frame.
  On a near surface that hardly moves on the screen this is weakened, or the background rushing past would
  still keep the outline from being smoothed.
- The detail lock keeps history without the limits on its colour. It fades out where the history has left
  the depth of a standing surface; otherwise more of the old light stays when the light on the surface turns.

| Path | What it has |
|---|---|
| full TAA, 0.5 to 1.0, and its variant for reactive surfaces | all three (there is no detail lock from 0.95 on) |
| mobile temporal upscale | the depth test; it has neither of the other two |
| mobile TAA at native scale | nothing to change: it has no depth test |
| platform upscaler (`setPlatformUpscaler`) | not affected |
| orthographic cameras, the sky | not affected |

Measured in this repository's test scenes (`taa_near_tests.rs`, macOS, 320 x 180; the full TAA unless noted): a small
vehicle with thin parts, six metres before a camera that drives 0.4 metres a frame. The error is the mean
distance, of 255, from the settled picture of the same view at native scale; the flicker is the mean change
of a pixel of the vehicle from one frame to the next:

| Render scale | Error off, on | Flicker off, on |
|---|---|---|
| 1.0 | 8.13, 2.81 | 11.79, 2.12 |
| 0.67 | 13.62, 11.16 | 19.75, 5.38 |
| 0.5 | 16.57, 16.56 | 21.83, 7.07 |
| 0.67, mobile temporal upscale | 14.34, 13.08 | 15.27, 3.47 |

At half scale it flickers less but comes no nearer to the picture at native scale.

The soft read (`setTaaSoftCurrent`) follows by itself: it acts where the newest frame has a high share,
and on such a surface that share is now lower.

Limits:

- The distance has to stay nearly the same from one frame to the next: the test allows 0.02 units plus
  0.5 % of the distance before it starts to drop history, and twice that before all of it is gone.
- A surface with a history lags behind a light that turns, which one without a history does not. A panel
  whose light turned by two degrees a frame was too bright by 3.8 of 255 in the mean at native scale and 4.5 at 0.67
  (6.7 there without the change to the detail lock; 0.3 with the setting off).
- A surface that is uncovered right behind another one at the same distance can take that one's history,
  since the depth can't tell them apart. The limits on the history's colour protect it, and in the full TAA
  a higher share of the newest frame in fast motion (the mobile upscale narrows its colour limits instead).
  In the test the newly uncovered strip was too bright by 3.8 of 255 at 0.67, 0.2 with the setting off; this
  is the mean over the strip and four frames, single pixels can be further off.
- Standing things within the distance get the weaker second rule too. In three test scenes their error
  changed by less than 1.5 %.

### A horizon beyond 10 km

The depth key TAA stores is the distance along the view, and the sky's is 10,000 (metres, at one
unit a metre). A surface further away than that fails the depth test wherever it takes turns with
the sky, so a far sea's horizon keeps no history and stands as a staircase.
`setTaaFarMatch(true)` (off by default) compares every key beyond 10,000 as 10,000: the horizon then
keeps its history, and beyond 10 km only the colour test tells surfaces apart. The stored key stays
the true distance (up to 65,504, the most the texture holds), which the bokeh reads. Both resolves have it (the
full one and the mobile temporal upscale); a platform upscaler (`setPlatformUpscaler`) does its
own depth test and is not affected.

## Auto-exposure implementation

Auto-exposure now tracks whether its 1×1 history was written in the current
enable epoch:

- the first valid frame uses the reserved negative-rate seed signal, replacing
  history from the current histogram instead of a stale disabled-era value;
- later frames keep the authored adaptation rate exactly;
- either toggle invalidates and resets the ping-pong;
- the ping-pong advances only after the exposure pass writes, and a skipped
  producer falls back to the last valid slot (or manual exposure if none).

Telemetry exposes `temporal_history.exposure_valid` and `exposure_index`.

## Path-tracing implementation

PT history validity remains the path tracer's own sample count, which the
kernel already receives as `size.w`:

- every off/progressive/realtime mode transition resets the sample count,
  ping-pong index, deterministic sequence, and ownership;
- a zero sample count suppresses reprojection and now also suppresses
  disocclusion neighbor seeding, so retained buffer bytes cannot resurrect
  history after a toggle, camera cut, seed change, or diagnostic reset;
- buffers are retained when compatible and recreated only when trace-grid size
  changes, preserving the established steady-state memory and pass cost.

Telemetry exposes `temporal_history.pt_samples` and `pt_index`.

## Camera cuts and discontinuities

Games call `bloom_reset_temporal_history()` before the next 3D camera after a
camera cut, teleport, discontinuous FOV/projection change, or world load. The
same operation is available as `Renderer::reset_temporal_history()`.

The reset invalidates TAA/TSR, SSAO, SSR, SSGI, PT, auto-exposure, and the
volumetric clouds' and fog's histories without reallocating their storage. When the next camera begins, it is pinned as its
own previous camera; material, skin-palette, and retained-scene transform
history are also pinned for that frame. This prevents a cut from creating
full-screen velocity or motion-blur streaks while every temporal filter seeds
from current data.

A game that cannot always announce its cuts can let the engine detect them:
`setAutoCameraCut(metres, degrees)` (`Renderer::set_auto_camera_cut`) treats a
frame's first 3D camera that moved further than `metres`, or turned further than
`degrees`, since the last frame as a cut and resets as above. It is off by
default (a fast camera is not a cut) and ignored with split views.

Telemetry exposes `camera_cut_pending`, `camera_cut_active`, `ssao_frames`, and
`ssao_index` under `temporal_history`.

## A covered scene

While a game shows an opaque full-screen card it calls `setSceneCovered(true)`
(`bloom_set_scene_covered`, `renderer/scene_cover.rs`). A covered frame skips the
whole 3D frame and draws only the 2D layer. Uploads, BLAS builds and texture
streaming go on, with budgets the game can raise (`setCoverBudgets`). No temporal
history advances under the card: TAA, SSAO, SSR, SSGI, exposure and the path
tracer stop where they were.

After `setSceneCovered(false)` the game keeps drawing its card until
`isSceneReady()`. The first full frame compares the camera and the global
lighting (sun, directional light, ambient, environment intensity) with the last
full frame before the cover:

- unchanged: the histories carry on where they stopped. Only auto-exposure seeds
  again, which over the same scene lands where it was. Ready after 8 full frames;
- changed, or `resetTemporalHistory()` called while covered: the camera-cut reset
  above, plus the volumetric fog's history. Ready after 24 full frames.

Both lengths are set with `setCoverWarmupFrames`. In both cases the shadow
cascades are redrawn on the first full frame.

What the 24 frames buy after a change, and what they do not:

- SSGI: its 16-phase probe ring is whole after 16 frames, and its output average
  (weight 1/8) holds 4% of its seed after 24;
- TAA: weight 1 for 4 frames, then 20 frames of accumulation at its usual weight.
  The first shown frame has less sub-pixel smoothing than a long-settled one, but
  no ghost and no brightness change;
- SSR: weight 0.1 after its seed frame;
- WSRC: rebuilds within 3 frames when the sun turned by more than about 1° or the
  sun or sky luma changed by more than 5%;
- the HW-RT probe world cache takes 48 frames of coherent card lighting before it
  accepts writes again. The screen image does not wait on it;
- the path tracer accumulates for far longer: with it on, ready does not mean
  converged.

Point and spot lights are not part of the comparison. A change in them under the
card settles at the usual rates after the card comes down.

## Cached-model motion

Ordinary cached-model draws now pair each stable submission slot with its
previous model transform and compose `prev_mvp` from the common
jitter-cancelled previous camera. The model handle is part of the pairing, so
a different model entering a reused slot seeds from its current transform
instead of inheriting a departed object's velocity. Explicit camera cuts clear
the pairing before the next draw. Skinned cached models continue to use their
keyed current/previous joint palettes because those matrices already contain
world locomotion.

This reuses the existing per-draw uniform and motion target: GPU memory, render
passes, draws, bind groups, readbacks, and shader branches added are all zero.
CPU storage is two grow-on-demand entries of one `u64` handle plus one 4x4
matrix per live cached instance; its allocated capacity is reported as
`cached_model_motion_cpu_capacity_bytes`. The current entry count, zero GPU
bytes, and zero added passes are reported alongside it.

## Immediate-primitive motion

Raylib-style `drawCube`, `drawSphere`, `drawCylinder`, `drawPlane`, wire,
grid, and ray submissions rebuild world-space vertices each frame. Their
stable submission slot now owns the previous vertex positions, so moving,
scaling, or deforming an immediate primitive writes the same true
current-minus-previous velocity as retained geometry. Call order is the
identity contract, matching the cached-model submission-slot API. A new slot,
a different primitive kind in that slot, a changed vertex count, an empty
intervening frame, or an explicit temporal reset seeds previous=current; none
can inherit unrelated motion.

Previous positions use xyz of the immediate pipeline's otherwise-unused
tangent lane with a marker in w. `Vertex3D` stride and the existing upload are
unchanged, and there is no GPU allocation, bind group, draw, or pass. CPU
history is two grow-on-demand position streams plus compact slot ranges.
Telemetry reports `immediate_motion_entries`,
`immediate_motion_cpu_capacity_bytes`, zero GPU bytes, and zero added passes.

## Skinned and procedural motion

Both retained and Raylib-style immediate skinned draws consume current and
previous joint palettes at the same offsets in the existing 1024-matrix GPU
buffers (one pair per palette page since EN-066; a frame within 1024 joints
has the one pair). The legacy immediate vertex shader now reconstructs `prev_clip` from
the previous palette instead of silently using the current pose for both
frames. This adds only the previous-palette matrix operations to weighted
vertices; the buffer, bind group, two palette uploads, velocity attachment,
draw, and pass already existed.

Animation-handle submissions use the handle as their identity. A palette is
eligible as history only when it was submitted in the immediately preceding
renderer frame and has the same joint count. First sighting, a skipped frame,
a topology change, or an explicit temporal reset seeds previous=current.
This prevents a respawned character from inheriting an old pose or locomotion
vector.

The unkeyed editor/test API uses stable submission order as its identity,
matching immediate primitives and ordinary cached models. It keeps two
grow-on-demand CPU palette streams and reuses their inner allocations after
warm-up. A missing slot in the preceding frame, changed joint count, or reset
also seeds previous=current. Telemetry reports
`unkeyed_skin_motion_entries`,
`unkeyed_skin_motion_cpu_capacity_bytes`, zero added GPU bytes, and zero added
passes.

Procedural foliage writes velocity from its actual previous wind time and
previous model transform, rather than treating vertex-shader deformation as
static. Static decals deliberately write zero velocity; spawn and expiry are
qualified through TAA's color, depth, and neighborhood rejection. Procedural
cloud radiance is likewise an explicit zero-velocity producer: field changes
are rejected and converged as radiance changes rather than misrepresented as
screen-space geometry motion. The volumetric clouds (`renderer/volumetric_clouds.rs`)
are not: they keep their own history and reproject it with their own unjittered
previous view-projection, following the wind's drift, and their apply pass writes
that motion (where a cloud's point was a frame ago, unjittered) into the
velocity target, so TAA and the upscalers move cloud pixels with the clouds. A
camera cut resets their history (see above).

The native sequence corpus covers retained rigid transforms, cached and
legacy skinning, keyed and unkeyed palette identity, immediate primitives,
alpha-tested foliage, procedural wind, reactive and ordinary particles,
static decal spawn/expiry, cloud-field changes, emissive switches,
refraction, and camera/reset discontinuities. Each moving geometry route also
captures the velocity target directly; a visually changed negative control
prevents a vacuous pass.

## Custom translucency and particles

Custom translucent materials keep `fs_main -> TranslucentOut` as their
baseline contract. Fast-changing particles, force fields, and similar effects
can additionally author `fs_reactive -> ReactiveTranslucentOut`. That entry
must return the same HDR value plus explicit 0..1 coverage; the engine unions
the coverage into TAA's R8 reactive target. Coverage should follow the
effect's visible contribution, normally its final opacity.
A game can turn the authored coverage off and on per material with
`setMaterialReactive`, and scale imported glTF coverage by material name with
`setMaterialReactiveProfile` ([per-material opt-out](temporal-reactive-coverage.md#per-material-opt-out)).

The engine detects the named fragment entry after include expansion. A
submitted opt-in draw activates the reactive frame topology and is drawn with
an attachment-compatible sibling pipeline, which compiles in the background from
the moment the material is compiled and TAA is on
([when](temporal-reactive-coverage.md#lazy-path-guarantees)). Ordinary custom translucency uses
the established single-attachment path when no opt-in draw is visible, so it
adds no image, pass, draw, upload, or per-frame GPU allocation. When active,
coverage costs one R8 render pixel and a second attachment on the existing
translucent pass; it does not add a pass or draw.

Opting out is explicit. Static and slowly changing custom translucency relies
on the existing depth, color-neighborhood, and history-clamp rejection. The
sequence corpus qualifies that route independently. Rapid particles should
opt in rather than depend on alpha/color guesses, which are ambiguous for
additive and premultiplied materials.

## Per-pixel TAA/TSR diagnostics

`captureDebugIntermediates(directory)` now adds four surface-resolution PNGs
without changing the production TAA shader or its output:

- `taa-rejection-reason.png`: gray = invalid-history seed, red = reprojected
  UV outside the prior frame, cyan = reactive coverage, magenta =
  disocclusion, yellow = neighborhood clamp, blue = motion weighting, and
  green = accepted history;
- `taa-motion.png`: red/green encode signed velocity around 0.5 and blue
  encodes magnitude;
- `taa-reprojected-uv.png`: red/green encode the previous-frame UV and blue is
  one only when that coordinate is valid;
- `taa-temporal-confidence.png`: red = local luma variance, green = history
  clamp magnitude, and blue = the retained-history contribution.

The maps are produced by one separate four-target pass only for a native debug
capture, after the measured quality window. Normal frames execute no extra
GPU pass, bind group, shader branch, or texture allocation; the CPU only checks
the existing pending-capture flag. The four RGBA8 targets cost exactly
`surface_width * surface_height * 16` bytes during capture; readback cost is
four 256-byte-row-aligned RGBA8 buffers. Both are released after PNG encoding,
so persistent diagnostic memory is zero. These values and the one-pass count
are reported under `temporal_history.diagnostic_*`.

Native quality captures also include `ssr-raw.png` and `ssr.png` for the
quarter-resolution stochastic march and filtered history. Their accompanying
`*.metrics.json` files retain raw HDR evidence: finite/non-finite counts,
mean/max/p99/p99.9 luminance, alpha hit coverage, and isolated local outliers.
An isolated outlier is over 4 linear luminance and over four times every 3x3
neighbor. These diagnostics reuse the two production SSR targets and add no
render or diagnostic pass by themselves.

When SSR is active, the same request also emits
`ssr-rejection-reason.png` and `ssr-temporal-confidence.png` from a
capture-only pass that reuses the production temporal bind group. The reason
palette shares TAA's gray seed, red off-screen, magenta invalid-history, yellow
neighborhood-clamp, and green accepted-history meanings. Confidence RGB shares
the local-variation, clamp-magnitude, and retained-history convention. The two
half-resolution RGBA8 targets and one pass exist only for the capture and are
released after readback; normal frames and production SSR output are
unchanged. Telemetry includes their exact capture texture/readback byte counts,
one diagnostic pass, and zero persistent bytes for the complete SSR capture.

When SSGI is active, a capture also emits `ssgi-rejection-reason.png` and
`ssgi-temporal-confidence.png`. SSGI history lives in a 3D
probe-X/probe-Y/octahedral-texel domain, so the capture-only compute pass
flattens each probe's 8x8 octahedral slab into a 2D atlas. Gray marks invalid
or freshly seeded probes, cyan marks a changed world-space surface placement,
magenta marks invalid or adaptively refreshed radiance, and green marks
retained history. Confidence RGB contains local radiance variation,
current-radiance strength, and retained-history contribution. Screen-space
categories such as off-screen reprojection and motion weighting are
intentionally absent because they do not exist in this representation.

The two RGBA8 atlases and their readback buffers exist only for the native
capture and are released after encoding. Normal frames add no diagnostic pass,
texture, bind group, or persistent allocation. Telemetry reports
`ssgi_diagnostic_persistent_bytes = 0`, exact capture texture/readback bytes,
one capture-only pass, and whether the temporary resources are live.

Native captures now include the resolved half-resolution `ssgi.png` plus
`ssgi.metrics.json`. The raw HDR metrics gate finite output and nonzero
indirect radiance after the SDF/card backend has warmed up, independently of
the display tonemap. Marking the existing SSGI target as `COPY_SRC` adds no
normal-frame pass or allocation.

Realtime path tracing emits `pt-rejection-reason.png`, `pt-motion.png`,
`pt-reprojected-uv.png`, and `pt-temporal-confidence.png` at its trace-grid
resolution. One capture-only compute pass reads the current and previous SVGF
moment buffers, current irradiance/variance, depth, velocity, and the existing
PT matrices. It reproduces the denoiser's bilinear depth validation and
footprint-retention decision without writing production history.

The PT reason palette uses gray for seed/sky, red for off-screen reprojection,
magenta for invalid or depth-rejected history, cyan for a retained
subpixel-surface flip, blue for accepted motion-vector reprojection, and green
for accepted matrix/static history. Motion and reprojected UV follow the shared
encoding. Confidence RGB stores variance heat, normalized 32-frame history
length, and retained-history contribution. The four RGBA8 textures, bind
group, pipeline, and readbacks exist only for a requested native capture and
are released after encoding. `pt_diagnostic_*` telemetry reports zero
persistent bytes, exact temporary bytes, one capture pass, and resource
lifetime.

## Temporal sequence gates

The headless GPU corpus now evaluates a sequence rather than only a final
still. It isolates TAA/TSR from unrelated temporal effects and covers:

- a camera cut combined with a discontinuous FOV change;
- a 1.2-radian fast rotation followed by 24 stationary recovery frames;
- an eight-frame subpixel pan;
- retained opaque rigid motion;
- retained transparent motion through reactive TAA coverage;
- instanced particle teleport with authored reactive coverage, plus an
  ordinary custom-translucency negative control;
- cached skinned locomotion plus joint-palette deformation;
- cached alpha-tested card translation and rotation;
- emissive geometry plus a local light switching both on and off;
- retained opaque physical-transmission translation and rotation;
- a dark interior with an extreme bright opening and a smooth-reflection
  negative control;
- a `1.0 -> 0.5` render-scale step;
- a `320x192 -> 256x256` target resize.

The cut frame must be byte-identical to a fresh-history frame at the same
camera. Fast-rotation recovery is compared with the mean of a settled
16-frame Halton cycle: mean RGB error must contract within four frames,
`>32/255` coherent outliers must cover at most 2% then, and severe
`>64/255` trails must remain below 0.5% after at most four frames. The settled
cycle's mean variation is bounded to 2 RGB levels. Slow-pan pairwise variation
is bounded to 4 RGB levels with at most 3% coherent outliers.

The rigid, reactive, particle, skinned, alpha-tested, and emissive content
sequences use the same recovery gate and include a negative control requiring
visibly different stable states. A motion trail may cover at most 2% of pixels
after four frames, severe `>64/255` residue must settle below 0.5% within four
frames, and the settled jitter cycle must vary by no more than 2 RGB levels.
The particle sequence uses the production instanced additive route, requires
at least 100 pixels classified as reactive rejection, and then repeats with
the ordinary material contract to prove both its bounded recovery and inactive
reactive topology.
The skinned sequence uses the production cached-model draw, keyed previous
palette, world locomotion, and two-joint deformation paths. The foliage card
uses the production cached alpha-mask/coverage-mip route and additionally
requires at least 250 pixels of captured nonzero object velocity, preventing
depth rejection from hiding a broken motion-vector path. The emissive sequence
checks both dark-to-bright and bright-to-dark radiance convergence on
stationary geometry.

The physical-refraction sequence requires at least 250 pixels of both captured
nonzero velocity and reactive rejection coverage. Because fully reactive
transmission deliberately consumes the current refracted sample rather than
accumulating it, recovery is compared against the same Halton phase one
16-sample cycle later. Severe residue must remain below 0.5% within four frames,
coherent outliers may cover at most 2% after four frames, and the settled cycle
must still vary by no more than 2 RGB levels. This distinguishes real history
lag from the intended subpixel sample pattern.

The dark-interior SSR gate requires finite raw march/history values, no
isolated HDR fireflies under the documented local rule, a populated reflection
buffer, and a visible SSR-on/off delta from the smooth-reflection control.

The SSGI gates cover both production software tracing tiers. A retained
emissive receiver scene warms through the Hi-Z-to-SDF backend transition, then
requires a finite, nonzero resolved HDR target and real retained probe history.
An immediate-only room stays on `hiz-screen` and independently requires
nonzero current trace samples, retained history, finite resolved radiance, and
a nonblack diffuse result. Its optional 1280x720 profile window records all
four probe-pass timestamps for frozen-binary A/B qualification. The tests also
verify the probe-domain reason/confidence dimensions and the
zero-persistent-memory capture contract.

The realtime PT gate orbits the deterministic retained ray-query scene for 24
frames, then requires finite nonzero HDR output, accepted history, valid
reprojection, and accumulated SVGF confidence. It verifies all four diagnostic
dimensions and the zero-persistent-memory capture contract in one frame.

A second realtime PT sequence moves retained rigid geometry between two
visibly distinct poses after 24 settled frames. The transition must write at
least 100 motion texels, retain overlapping history, and classify at least 90%
of moving texels as retained, depth-rejected, or footprint-retained. Severe
trails must settle within four frames, coherent frame-four outliers must stay
below 2%, and stable stochastic flicker must remain below 2 RGB levels.

A bidirectional PT lighting sequence changes directional intensity from 0.15
to 2.4 and back without resetting history. Each transition must be visibly
different, contract its settled-reference mean error by at least 35% (plus a
0.25 RGB allowance) within eight frames, leave at most 2% coherent outliers by
frame twelve, and settle below 2 RGB levels of stochastic flicker. The sample
counter must advance continuously across both edits.

The PT reset gate drains shared asset warm-up, records a deterministic
one-frame seed, accumulates a different camera, and then exercises both the
explicit common reset and PT off/on ownership transition. Each reseed must be
byte-identical to the fresh oracle, restart at one accumulated sample, and
classify every trace texel as gray seed/sky rather than retaining any prior
reason.

Render-scale changes must produce a first frame byte-identical to a freshly
seeded history at the new scale. Resize changes must have no `>32/255`
outliers against a fresh target-size seed, with mean RGB error at most 0.5 and
maximum channel error at most 32.

Each run reports temporal SSIM, mean variation, coherent and severe outlier
fractions, ghost-trail duration, and the diagnostic rejection-reason ratio.
These are relative sequence gates, so they do not require a GPU-family-specific
still-image baseline. The capture-only diagnostic test also requires real
off-screen, reactive, and neighborhood-clamp classifications from the
production TAA inputs, preventing an unexercised diagnostic shader from
silently passing.

## Remaining #135 work

Run the complete temporal and PT corpus on every required hardware backend,
including the cross-backend goldens owned by #127 and full-corpus hardware
qualification owned by #128.

The consolidated production-history, reactive-mask, motion-CPU-history, and
capture-only diagnostic cost ledger is checked in at
`docs/evidence/issue-135-temporal-cost-ledger.md`, with machine-readable values
in the adjacent JSON file.
