# Soft particles: reading the scene's depth

A billboard that cuts into the ground shows a hard straight seam. A soft particle fades by how far
the scene behind it is. The scene's depth is already there for a game material to read; no new API
is needed.

## What a material gets

Compile the material with `readsScene` (`compileMaterialInstancedBucket(src, bucket, true)`, or the
Rust `reads_scene: true`). Its shader can then sample the **SceneInputs** (`shaders/material_abi.wgsl`):

| binding | what |
|---|---|
| `scene_color_tex` / `scene_color_samp` | the HDR colour after the opaque pass |
| `scene_depth_tex` / `scene_depth_samp` | the depth after the opaque pass (`texture_depth_2d`) |
| `impulse_tex`, `motion_vectors` | world-space impulses, the motion vectors |

For vertex displacement in opaque or cutout materials, see [Impulse field](impulse-field.md).
For the indirect light the built-in material gets, see [Indirect light in custom materials](custom-material-light.md).
For a game's own textures in a material, see [Textures in custom materials](material-textures.md).

The depth is a copy of the opaque depth buffer, taken before the translucent passes whenever a
translucent material reads the scene. Read it with `textureLoad(scene_depth_tex, pixel, 0)` at
the fragment's own pixel (`vec2<i32>(in.clip_pos.xy)`).

## Which materials

- **Translucent buckets** (additive, transparent, refractive): yes. They are drawn after the
  snapshot, and the SceneInputs group is bound for them.
- **Opaque and cut-out buckets: no.** They are drawn in the opaque pass, which writes the depth
  they would read. The snapshot doesn't exist yet, and the group is not bound for them. A soft
  particle belongs in an additive or transparent bucket.

## On the web, and with MSAA

- **WebGPU in the browser** caps bind groups at 4, so there the SceneInputs fold into group 0
  (`fold_scene_inputs`). The engine rewrites a material's source for that; the same shader works
  on both.
- **MSAA:** the main pass draws single-sampled (anti-aliasing is temporal), so `scene_depth_tex` is
  a plain depth texture on every backend.

## The fade

`linearize_depth(depth)` (material_abi.wgsl) gives the eye-space z of a depth value. It's negative,
since the camera looks down −Z. The engine's projection goes to the depth buffer without a remap,
so this is `-b / (depth + a)` with `a = view.proj[2][2]` and `b = view.proj[3][2]`.

```wgsl
let scene = textureLoad(scene_depth_tex, vec2<i32>(in.clip_pos.xy), 0);
let gap = linearize_depth(in.clip_pos.z) - linearize_depth(scene);   // metres behind the particle
let soft = clamp(gap / fade_range_m, 0.0, 1.0);
```

With the far plane all but at infinity, the sky's depth makes `depth + a` zero. Test for it
(`depth + a > -1e-6`: nothing behind, no fade) before dividing.

(`linearize_depth` used to remap the depth to −1..1 first, as for OpenGL, and gave about half the
distance. `tests/depth_linearize.rs` holds it to the projection.)
