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
while fully refractive pixels consume the current result immediately. Linear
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
stay unchanged while only imported draws write coverage. The sibling is not
compiled for opaque, custom-only, TAA-off, weighted, or unmixed sorted frames.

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
  the sibling once more; the authored source is kept for that.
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
| Native (TAA) | 0.1111 | 0.0298 | 0.1111 | 0.1111 | 0.0294 |
| Render scale 0.5 (TSR) | | 0.0143 | 0.0712 | | 0.0152 |

With its coverage off the overlay's edge matches the edge without it (within
15%, the test's bound). A scale of 1 and a suffix that names nothing produce
byte-identical frames.

### Why a still overlay of any alpha loses all history

The coverage contract above makes 20% coverage reject at least 20% of history.
For a still overlay it rejects all of it: the TAA history keeps the previous
frame's reactive footprint as one bit (the sign of the provenance payload,
`pack_temporal_history`), set by any coverage over 0.01, and unions it with the
current coverage as `max(current, history)`. The bit is there so that a moving
transparent layer also rejects the pixels it has just left; on pixels it has not
left, it turns every coverage into 1. That is why the default and the half
scale above measure the same as no TAA at all, and why a scale only matters for
moving overlays today.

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

The narrower engine-side improvement is the one-bit footprint above: keeping
the previous footprint only where the layer actually moved (or storing the
fractional coverage) would let a still 20% overlay reject 20% rather than all
of it, as documented. That changes the default TAA behaviour for every blended
draw and is left to its own change with its own qualification.
