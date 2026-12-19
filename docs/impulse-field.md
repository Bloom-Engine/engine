# Impulse field

The field records short-lived footprints, flattened grass and ripples in world XZ.
All materials see the same splats. The default window covers −64 to +64 metres on
each axis with 256 × 256 texels.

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
