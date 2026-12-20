# Impulse field

The field records short-lived footprints, flattened grass and ripples in world XZ.
All materials see the same splats. The default window covers −64 to +64 metres on
each axis with 256 × 256 texels (128 × 128 on the low device class).

```ts
import {
  compileMaterialInstanced, setMaterialCastsShadow,
  setImpulseField, setImpulseDecaySeconds, splatImpulse
} from "@bloomengine/engine";

setImpulseField(128, 512, true);
setImpulseDecaySeconds(3);
const grass = compileMaterialInstanced(grassSource, true);
setMaterialCastsShadow(grass, 1, 1, true);

// On each footfall
splatImpulse(x, z, 0.6, 1);
```

The two setters return false for unsupported or invalid requests. Use a positive
finite extent and decay time, and a power of two from 128 to 1024 for the resolution.
Changing the extent or resolution starts with empty history. With following enabled
the centre tracks the first camera, snapped to whole texels. Overlapping texels stay
at their world positions. Newly exposed ground starts empty.

Each splat adds `strength * (1 - distance / radius)²` inside its radius in metres.
The field caps the sum at 1. Submit up to 48 splats per frame. Bloom drops extras
and logs once. Before adding splats, Bloom decays existing values to 2% over
the configured time (default 2 seconds), counting at most 0.25 seconds per frame.

The field's pass runs only while something presses it. A game that never splats and
sets no interactor runs none. Once the last splat or body is gone, the pass keeps
running for three times the field's slowest fade: the splat decay, the spring's
settling, and the trample memory if a body trampled. By then everything left is
under a millionth, so Bloom clears the field to zero and stops the pass until the
next press.
A pass that does not run asks the profiler for no timestamps. On Metal, timestamps that
were given out and never written keep an earlier frame's values, and the profiler then
showed the first frame's pass as if it ran every frame.

## Live interactors

For bodies that move through plants every frame (people, animals, a cart), set up to
64 capsules instead of splatting footprints. They stay set until changed:

```ts
import {
  setFoliageInteractor, setFoliageInteractorCount, getFoliageInteractorLimit,
  setImpulseSpring, setImpulseMemorySeconds
} from "@bloomengine/engine";

// Each frame, one slot per body: a capsule from hip to head, radius 0.35 m,
// flattening grass at 0.4 a second where it covers it fully.
setFoliageInteractor(0, x, y + 0.3, z, x, y + 1.6, z, 0.35, 0.4);
setFoliageInteractor(1, dogX, dogY + 0.3, dogZ, dogX + 0.5, dogY + 0.3, dogZ, 0.25, 0.2);
setFoliageInteractorCount(2);
```

A capsule runs from (ax, ay, az) to (bx, by, bz). Give both ends the same point for a
sphere. `trample` is the memory added per second where the body covers the ground fully,
0 for none. Keep each body in the same slot. The engine keeps last frame's list for motion
vectors. The setters return false past `getFoliageInteractorLimit()`, for a radius not
above 0, a negative trample or a value that is not finite.

The number of interactors and the default field size depend on the device class:

| Class | Interactors | Default field |
|---|---:|---|
| desktop, high | 64 | 256 texels over 128 m |
| mid | 32 | 256 texels over 128 m |
| low | 16 | 128 texels over 128 m |

`setImpulseField` still chooses any size on any class.

The field's compute pass sees the interactors from above. It ignores their height and uses
the distance in x and z to the capsule's axis. Vertex shaders push in 3D.

## Two timescales

Each texel holds four lanes, all updated in the same compute pass:

- **r: the splat field.** As before: `splatImpulse` with `setImpulseDecaySeconds`. Interactors
  do not write it, so existing materials behave as before.
- **g: trample memory.** Each interactor adds `trample × seconds × (1 - distance / radius)²`
  each frame, up to 1. The memory fades to 2% over `setImpulseMemorySeconds` (default 30).
  Use it to keep grass flattened along paths.
- **b, a: the bush spring.** A displacement in world x and z. Its target is the push away
  from every interactor covering the texel, `(1 - distance / radius)` along the direction away
  from the axis, plus the push down the splat lane's slope (the splat field's strength, fading
  out below a slope of 0.1 a metre, as `impulse_push`). The target is at most 1 long. The texel follows the target as a damped spring. When a body
  walks off, the bush swings back past rest and settles.
  `setImpulseSpring(hz, damping)` sets the natural frequency (0.05 to 20 Hz, default 1.5) and the
  damping ratio (0 to 1, default 0.5). With the defaults the swing back overshoots by about 16%,
  then by under 3%, and it settles within 2 seconds. A damping ratio of 1 gives no overshoot.
  The step is exact for the frame time, so the motion is the same at 30 and 144 frames a second.
  Frame times are capped at 0.25 seconds, like the decay.

Splats move the spring too, so a footfall's press point swings away and back smoothly
instead of following the splat field's decay. The splat lane itself is unchanged, so materials
that read `impulse_at` and `impulse_push` see what they saw before. A material can read any
lane, so bushes can use the spring while grass uses memory and the live push.

## Bending a blade

Include `material_abi.wgsl` and sample at the blade root so all its vertices agree.
Use a tip weight of zero at the ground and one at the top.

```wgsl
let push = impulse_push(root.xz);
let down = impulse_at(root.xz);
let bent = world + tip_weight * vec3<f32>(0.3 * push.x, -0.5 * down, 0.3 * push.y);
out.clip_position = view.view_proj * vec4<f32>(bent, 1.0);
```

The sun pass uses the same vertex shader for instanced casters. Use
`view.view_proj` so it receives the cascade matrix. Every selected cascade
updates the field deformation even when the wind is still.

- `impulse_at(xz)` interpolates four texels and returns zero outside the window.
- `impulse_push(xz)` points downhill from a peak, scaled by the local strength.
  It fades smoothly to zero as the slope drops from 0.1 strength per metre
  to flat, regardless of field resolution.
- `impulse_prev_at(previousXZ)` samples the previous texture with its own window.
  Use it to reconstruct previous displacement for motion vectors.
- `impulse_memory_at(xz)` and `impulse_memory_prev_at(previousXZ)` return the trample memory
  (0 to 1).
- `impulse_spring_at(xz)` and `impulse_spring_prev_at(previousXZ)` return the spring's
  displacement in world x and z, a little over 1 long at most while it overshoots.
- `interactor_push(worldPos)` returns the displacement in metres that moves `worldPos` out of
  every current interactor: along the direction away from the capsule's axis, by how far the
  point is inside it. It is zero outside the radius and on the axis, and pushes from
  overlapping bodies add up. Use full world positions; the push is in 3D, so a point above a
  capsule's top end is pushed up.
- `interactor_prev_push(previousWorldPos)` does the same with last frame's list, for motion
  vectors.

A bush that springs and a blade that also gives way to the body at full resolution:

```wgsl
let tip = tip_weight;                       // 0 at the root, 1 at the top
let spring = impulse_spring_at(root.xz);
let live = interactor_push(world);
let flat = impulse_memory_at(root.xz);
let bent = world + tip * (vec3<f32>(0.4 * spring.x, -0.6 * flat, 0.4 * spring.y) + live);
// Last frame, for the velocity target:
let prev_spring = impulse_spring_prev_at(prev_root.xz);
let prev_live = interactor_prev_push(prev_world);
let prev_flat = impulse_memory_prev_at(prev_root.xz);
let prev_bent = prev_world + tip * (vec3<f32>(0.4 * prev_spring.x, -0.6 * prev_flat, 0.4 * prev_spring.y) + prev_live);
```

The interactors are bound at group 1 binding 17, for the vertex stage only. The field's
compute pass also records which bodies reach each 8 × 8 texel tile (binding 18), so a vertex
tests only the bodies near it. Outside the field's window a vertex tests every body.

## Loaded models

Loaded glTF and scanned plants, drawn with the engine's own model material, can bend in the
field too. There is no custom material to write:

```ts
import { loadModel, setModelImpulseBend } from "@bloomengine/engine";

const bush = loadModel("assets/bush.glb");
setModelImpulseBend(bush, 0.4, 1.2); // leans 0.4 m at full push, full bend from 1.2 m up
```

`setModelImpulseBend(model, amount, height)` applies the field in the built-in vertex stage:

- **Weight.** A vertex's share is `(height above the model's origin / height)²`, at most 1. The
  origin should be at the plant's root. No vertex colours or extra attributes are needed.
- **Lean.** At full push the top moves `amount` metres along the bush spring, which bodies
  and splats both drive.
- **Flatten.** The top sinks by `amount` times the stronger of the splat field and the trample
  memory, never more than 70% of its height.
- **Live push.** Vertices move out of the interactors (`interactor_push`), scaled by the weight.

The previous frame's bend comes from the previous field, window and interactor list, so motion
vectors (TAA, TSR and motion blur) carry only the bend's change. The previous position uses this
frame's model matrix, so a moving model that also bends gets a slightly approximate velocity.

Every shadow draws the same bend: the sun's cascades, the sun's virtual shadow pages
(`BLOOM_VSM`), the local lights' virtual pages (`addShadowedPointLight`) and their cubes
(`setLocalLightShadows`). A bent caster is redrawn every frame only while the field around it
may still be moving: a body or a splat reached it within the spring's settling time (to 1%),
the splat decay time or, for a body that tramples, the memory time. The engine keeps a coarse
2 m grid of that on the CPU. Otherwise the caster sits in the cached static shadows, bent as the
field is when they are drawn. Up to 128 moving bent casters are redrawn a frame (half the
dynamic set, apart from the wind's 24). Past that, a caster stays in the static shadows until
they are redrawn. For culling, a bent caster's box grows by its amount plus a metre.

The bend lives in the scene vertex stage, so the full, mobile (`BLOOM_MOBILE_SHADING`, Android
by default) and low-tier (`BLOOM_LOW_TIER`) shadings all bend, with the same motion vectors for
TAA, TSR and the platform upscalers. Only static draws bend (`drawModel`, `drawModelRotated`,
`drawModelTransform` and the cached mesh subsets). Skinned draws and scene-graph nodes do not.

The bend reads group 1 bindings 20–23 of the model pipelines (vertex stage only). Cost on an
M1 Max: 100 bushes of 4096 vertices, all bent, with 64 walkers among them, add about 0.9 ms to
the depth prepass and main pass together. That is about 2 ns a vertex. A flagged model pays
the cost even when nothing is near it.

A game that bends nothing pays nothing for the bend. Until the first `setModelImpulseBend`
with an amount above 0, the scene pipelines are built without it (`override BLOOM_BEND`), so
their vertex stages carry none of its code. The first bend switches every scene pipeline to a
twin with the bend compiled in. Each twin compiles on first use or on the next prewarm, so the
first bend costs a one-time compile. Without this, the bend's code in the shared vertex stage
cost a game with many static models about a tenth of its depth prepass and main pass, even
though nothing bent.

## Choosing the bindings

The last optional argument `readsImpulse` is available on `compileMaterial`,
`compileMaterialCutout`, `compileMaterialInstanced` and
`compileMaterialInstancedBucket(source, bucket, false, true)`. For file-based
materials put `// bloom: reads_impulse` on its own line. Both routes set
`MaterialCompileDesc.reads_impulse`.

In opaque and cutout materials, `impulse_tex`, `impulse_prev_tex` and the
`impulse_*` helpers exist only with `reads_impulse` enabled. Use
`compileMaterial(source, true)` or `compileMaterialInstanced(source, true)`.
Without it, naming any of them causes an unknown identifier error.

Both shader stages can read the impulse textures using `textureLoad`. A
`readsImpulse` material keeps the five PBR maps and terrain arrays. It cannot
sample planar reflections (group 2 bindings 12 and 13 are absent), though it
can still appear in a reflection.

All custom materials can read the terrain arrays and shared sampler (group 2
bindings 14–17) in either stage. In a vertex shader use `textureSampleLevel`
or `textureLoad`. Create height and cover arrays with `TEX_ARRAY_FORMAT_LINEAR`
to avoid sRGB decoding. Link the height array with
`setMaterialTextureArray(grass, TEXTURE_ARRAY_ALBEDO, heights)` and sample
layer 0 at each blade's root.

```wgsl
let height = textureSampleLevel(albedo_array, albedo_array_samp, root_uv, 0, 0.0).r;
```

Material compilation checks each stage's sampled textures, samplers, uniform
buffers and storage buffers against the device limits. A `readsImpulse` layout
uses 16 fragment textures with cascades, plus two for VSM and one for local
shadows when present. Exceeding any limit returns `MaterialCompileError::ResourceLimit`
with the layout variant and each stage's counts and limits. The game API logs the
error and returns handle 0. Set `BLOOM_QUALITY_LOG=1` to see counts once
per variant.

Translucent scene readers keep `impulse_tex` and `impulse_samp` at group 4
bindings 4 and 5, folded into group 0 on web and Android. If you change the
window, derive UVs from `(xz - view.impulse_rect.xy) * view.impulse_rect.zw`
and check the bounds before loading a texel.
