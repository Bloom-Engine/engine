# Temporal reactive coverage

Bloom's TAA history is now coverage-aware for imported glTF `alphaMode: BLEND`
and contributing `KHR_materials_transmission`. Without that signal, a moving
or changing transparent layer can reproject valid opaque velocity while its
color still depends on a different current-frame layer or background sample.
The result is stale color trails around glass, foliage-like BLEND cards, and
refracted silhouettes.

## Coverage contract

When TAA and at least one visible imported contributor are active, the compiled
frame graph creates one render-resolution transient:

- `transparency-reactive`: `r8unorm`, color-attachment plus sampled usage.

Imported passes union their coverage into it:

```text
combined = source + destination * (1 - source)
```

This is exact front-to-back coverage union and remains bounded in `[0, 1]`.
Sorted BLEND writes its shaded base alpha. Weighted OIT writes resolved opacity
`1 - revealage`. Opaque physical transmission writes its transmission weight;
BLEND+transmission writes base alpha because the complete resolved material
response is mixed by that factor.

The TAA variant samples coverage at the same unjittered UV as current color and
uses it as a lower bound on current-frame weight:

```text
history_alpha = max(motion_alpha, disocclusion_alpha, reactive_coverage)
```

A 20% transparent contribution therefore rejects at least 20% stale history,
while fully refractive pixels consume the current result immediately.

The history also keeps last frame's coverage, so a layer that has just moved
away still rejects what it left in the history:

```text
reactive_coverage = max(current_coverage, previous_coverage)
```

The previous coverage is stored as a fraction, in fifteen levels rounded up,
in the sign and spare range of the existing provenance channel (no new
target, no extra read). A still 20% layer therefore rejects 20% of the history
each frame, not all of it, and the edges under a thin still overlay (an eye
shell, a tear film, light glass) keep most of their smoothing. Full coverage
rejects everything, as before. Until issue #889 the previous coverage was one
bit, so any layer above 0.01 rejected the whole history every frame. Linear
mask filtering preserves sub-pixel edge coverage at native and upscaled output
resolutions.

## Lazy-path guarantees

The mask and every pipeline that writes or reads it are lazy. The established
pipelines remain selected without modification when any of these is true:

- the frame has no visible imported BLEND or transmission draw;
- TAA is disabled;
- translucency consists only of user-authored custom material buckets;
- weighted OIT is active while TAA is disabled.

Consequently opaque frames retain the existing TAA bind-group ABI and shader,
perform no extra texture sample, allocate no mask, and compile no reactive
shader. TAA-active imported frames pay one byte per render pixel. A mixed
imported/custom sorted frame remains one globally ordered render pass. Bloom
lazily creates an attachment-compatible custom pipeline sibling whose second
target has an empty write mask, so custom material source/ABI and HDR output
stay unchanged while only imported draws write coverage.

Every custom translucent material in a reactive frame needs its sibling, with
or without coverage of its own. So that the first such frame does not wait for
them, they compile on the background threads, with the TAA variant above (that
one only while no platform upscaler takes its place). They start once TAA is on
and a reactive frame is to be expected: a material with an authored
`fs_reactive` is compiled and not turned off, or a frame was reactive. A game
with N custom translucent materials then compiles N more pipelines, plus the
TAA variant; one whose materials have no `fs_reactive`, and that draws no
imported transparency, compiles none, as does one with TAA off. A draw that
comes before its sibling is ready waits for that one.

`materialsReady()` tells a loading screen when there is nothing left to wait
for. That is not always the same as compiled:

- Before anything has started it is true as well. A game whose only coverage
  comes from imported transparency starts nothing until its first reactive
  frame, and `materialsReady()` is true until then.
- On the web pipelines compile on first use, and it is always true.
- If no background thread can be started, it is true once none is compiling.
  It is not tried again.

In each case the first draw compiles what it needs, and its frame waits.
`fabricsReady()` and `strandLightReady()` are the same on the web and without
a background thread. A pipeline that failed to compile is an error, which none
of the three reports: the engine panics with the pipeline's name, and where
the process survives that, drawing with the pipeline panics again, or for a
skinned mesh's pipeline may try the compile again.

Set `BLOOM_TEMPORAL_REACTIVE=0` before renderer creation for an exact A/B
diagnostic. This restores the previous graph topology and all established
transparency/TAA pipelines; it is not intended as a shipping quality setting.
Qualification telemetry reports `enabled`, `active`, format, and graph
allocation counts under `renderer_paths.temporal_reactive`.

## Qualification

The `quality-transparency` fixture supports all three GPU routes without
changing its default weighted corpus:

```sh
# Existing 96-layer weighted OIT corpus.
./main --quality-run ...

# Force the sorted imported-BLEND writer.
./main --sorted --quality-run ...

# Use the physical transmission fixture and refractive writer.
./main --refractive --quality-run ...
```

Required regression evidence is:

- ordinary opaque goldens remain unchanged;
- TAA-off and `BLOOM_TEMPORAL_REACTIVE=0` plans contain no
  `transparency-reactive` resource;
- active sorted, weighted, and refractive routes pass backend validation;
- a mixed custom/imported sorted route preserves global depth order with TAA
  both off and on, and the custom sibling does not modify the R8 mask;
- changes between reactive on/off are localized to imported transparent
  coverage and improve motion-history behavior;
- the extra allocation is exactly one render-resolution byte per pixel and
  active-frame CPU/GPU budgets remain satisfied.

## Per-material opt-out

Coverage is right for glass, water and particles: their colour, or what shows
through them, changes while the opaque velocity under them says nothing about
it. It is wrong for a thin shell that lies on a surface and moves with it, such
as an eye occlusion shell or a tear film over the eye: its colour is stable,
the opaque velocity under it is its own, and rejecting history there only
brings back the render-pixel stair of the edges under it. The game says which
materials those are.

```ts
import {
  setMaterialReactiveProfile, setMaterialReactive, MATERIAL_REACTIVE_OFF,
} from '@bloomengine/engine';

// Imported glTF materials, by case-sensitive name suffix (longest wins),
// for models loaded before and after: coverage = alpha x scale.
setMaterialReactiveProfile('_eye_occlusion', 0); // no coverage
setMaterialReactiveProfile('_tear', 0);
setMaterialReactiveProfile('_tear', 1);          // the default again

// Custom compiled materials with an authored `fs_reactive`, by handle.
setMaterialReactive(material, MATERIAL_REACTIVE_OFF); // 1 restores it
```

- The name rule keeps `1 - scale` in the padding lane of the material uniform
  (`uv_transforms[7].w`, beside the emissive texture transform). Only the
  reactive sorted-blend shader reads it, so with no rule every shader, pipeline
  and output is unchanged, and a scale of 1 is bit-identical to the default.
- It applies to ordinary sorted BLEND draws. Weighted OIT writes one resolved
  mask for all layers, and physical transmission, layered PBR and strand-lit
  hair keep their own coverage.
- A custom material turned off draws its reactive-compatible sibling with
  `fs_main` and an empty mask write, like a material without `fs_reactive`, and
  on its own it no longer makes TAA allocate the mask. Turning it on again makes
  the sibling once more, in the background; the authored source is kept for that.
- An opted-out imported draw still counts as visible imported translucency, so
  the mask target stays allocated (one byte per render pixel) and is written
  as zero there.

### Measured

`native/shared/tests/material_reactive.rs`: a still black overlay at alpha 0.2
over a hard edge that leans a tenth of a pixel per row, held for 60 frames
under TAA at 96 x 96. The figure is the row-to-row step energy across the edge
under the overlay, over the edge contrast squared, per row (0.111 is the full
render-pixel stair):

| | No TAA | No overlay | Overlay, default | Overlay, scale 0.5 | Overlay, off |
| --- | --- | --- | --- | --- | --- |
| Native (TAA) | 0.1111 | 0.0298 | 0.0540 | 0.0376 | 0.0294 |
| Render scale 0.5 (TSR) | | 0.0143 | 0.0096 | | 0.0152 |

With the one-bit previous coverage (before #889) the default and scale 0.5
columns were 0.1111 at native and 0.0712 with TSR: the whole stair.
`native/shared/tests/taa_reactive_fraction.rs` covers a 0.06 film (0.0325), a
0.3 glass pane in a slow pan (0.0311 against 0.0235 without; 0.0769 before)
and a moving graded particle, which leaves no trail.

With its coverage off the overlay's edge matches the edge without it (within
15%, the test's bound). A scale of 1 and a suffix that names nothing produce
byte-identical frames.

## Opaque and cut-out materials

The opposite case: thin alpha-cut detail such as leaf cards, which a platform
temporal upscaler (MetalFX) keeps old frames on, so it smears while the camera
moves, even with correct motion vectors. Such materials can write a value into
the platform upscaler's reactive mask:

```ts
import { setMaterialReactiveValue } from '@bloomengine/engine';

// Opaque and MASK glTF materials, by case-sensitive name suffix (longest
// wins), for models loaded before and after.
setMaterialReactiveValue('_leaf', 0.8); // 0..1; 0, the default, clears it
```

A custom opaque material writes its own value from an authored entry beside
`fs_main`, which may `discard` the cut parts as `fs_main` does:

```wgsl
@fragment
fn fs_reactive_mask(in: VsOut) -> @location(0) f32 { return 0.8; }
```

- The pass (`material_reactive_mask.rs`) runs only with the platform upscaler in
  use on a device that takes a mask, and only on frames with a marked draw.
  With no value set anywhere it is not recorded and nothing is allocated.
- It draws the marked draws again after the translucent pass, through the main
  vertex stage and the depth prepass's alpha cut, with a `LessEqual` test
  against the finished depth and no depth write. The value lands only on the
  visible texels that survive the cut.
- It writes into the translucent pass's mask when the frame has one (max
  blend), else into an R8 mask of its own at the render size.
- glTF values live in the padding lane `uv_transforms[9].w` (beside the
  occlusion texture transform), which no other shader reads.
- Engine TAA does not read it yet. Its footprint is now fractional (above), so
  a value would act in proportion there too; reading the mask needs one more
  binding in the reactive TAA variant and a lazy mask on frames without
  blended draws, and is left to its own change.

Measured (`native/shared/tests/material_reactive.rs`, MetalFX on an M1 Max,
128 x 128 output at render scale 0.75):

- A cut-out card with value 0.8 writes 0.800 where it survives the cut and 0
  in its cut-away half and on the unmarked board behind; an authored
  `fs_reactive_mask` returning 0.6 writes 0.600 likewise. With no value, a
  rule that names nothing, or a rule cleared again, the frame is
  byte-identical and the pass is not recorded.
- A comb of twelve thin cut-out strips (1.5 render pixels wide) sweeping two
  render pixels a frame, against a still, converged reference at its last
  place: mean luminance error on the comb 0.0300 without the mask, 0.0131 at
  0.5, 0.0114 at 0.8, 0.0109 at 1. The trail behind it is already clean (0).
- Cost, 1920 x 1080 at render scale 0.67, 400 combs (19 200 cut-out
  triangles), alternating blocks: the pass takes 0.166 ms GPU (median of 10;
  0.088 to 0.204). Unused, there is no pass and no allocation.

### Why a still overlay of any alpha lost all history (fixed, #889)

The TAA history kept the previous frame's reactive footprint as one bit (the
sign of the provenance payload, `pack_temporal_history`), set by any coverage
over 0.01, and unioned it with the current coverage as `max(current, history)`.
The bit was there so that a moving transparent layer also rejects the pixels it
has just left; on pixels it had not left, it turned every coverage into 1, so
the default and the half scale measured the same as no TAA at all. The payload
now keeps the coverage in fifteen levels, and the union is proportional.

### Default rule considered, not adopted

A default that treats still, low-alpha overlays that move with what is under
them as non-reactive would fix such shells without a game call. It is not
implemented, because the engine cannot tell those overlays apart safely:

- Translucent draws write no velocity, so TAA only sees the opaque motion under
  the overlay. A still window in front of a moving scene and a shell on a
  moving face look the same there, and the window needs its coverage.
- An alpha threshold does not decide it either: a 10% glass layer over a
  flickering light or a scrolling water surface still needs history rejection,
  and the shells in question reach alpha 0.4.
- Comparing the overlay's own motion with the opaque motion per pixel would need
  a velocity output on every blended pipeline and a read of the opaque velocity
  in the blend pass, which widens every translucent pipeline it was meant to
  leave alone.

The narrower engine-side improvement, a fractional previous footprint, is in
(#889): a still 20% overlay rejects 20% of the history rather than all of it.
A profile of 0 remains the way to give such a shell no coverage at all.
