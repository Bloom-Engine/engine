# The mip bias

Below native render scale a render pixel covers more of a texture than an output
pixel does, so the GPU picks a coarser mip level than the output could show. The
engine corrects that with a mip bias of log2(render scale): -0.58 at 0.67, -1 at
0.5, 0 at native.

A temporal resolve (TAA, or the platform's upscaler) can use more than that. Its
jitter moves the samples a little every frame, and it gathers detail finer than a
pixel over several of them. `setTemporalMipBias(offset)` adds mip levels to the
engine's bias while one runs:

| offset | textures |
|---|---|
| `0` (default) | as the engine does by itself |
| `-1` | one level finer; Apple's advice for MetalFX is log2(render scale) - 1 |
| `-2` | the finest it takes; smaller numbers count as -2 |
| above `0`, to `1` | coarser, for a picture that shimmers |

- With TAA off it does nothing. The platform upscaler needs TAA on.
- It holds at native render scale too, where TAA runs without upscaling.
- A value that is no finite number returns false and changes nothing.
- The engine never changes it by itself.

Apple's advice is in
[Boost performance with MetalFX Upscaling](https://developer.apple.com/videos/play/wwdc2022/10103/)
(WWDC22), with a warning that belongs to it: textures with fine regular patterns can
flicker and show moiré at such a bias, and need a weaker one. Judge it in motion.

## What it reaches

In the engine's own materials: base colour, normal maps, the alpha of cut-outs,
fabric, and the layered material's maps. Metallic-roughness, occlusion and emissive
maps are read without a bias, as before.

Cut-outs (glTF `MASK`) use the same bias in the depth prepass and in the colour
pass, so the two agree on every pixel. Their coverage is then judged at a finer
level, which brings back thin twigs and can make distant leaves shimmer. Shadow maps
take no bias, so shadows stay as they are.

Streamed textures (`setTextureStreaming`) are asked for as many levels finer as the
offset says, inside the same budget. Only base colour and normal maps are: the others
are sampled without the bias.

## In a custom material

A custom material is not biased by itself. `material_abi.wgsl` has the engine's whole
bias for the view, the render scale's part included:

```wgsl
fn bloom_mip_bias() -> f32
```

Give it to the samples whose detail counts:

```wgsl
// a texture or a layer of an array
let c = textureSampleBias(albedo_array, albedo_array_samp, uv, layer, bloom_mip_bias());

// with gradients: scale both
let s = exp2(bloom_mip_bias());
let d = textureSampleGrad(albedo_array, albedo_array_samp, uv, layer, dpdx(uv) * s, dpdy(uv) * s);

// with a level you worked out yourself: add it
let e = textureSampleLevel(albedo_array, albedo_array_samp, uv, layer, max(lod + bloom_mip_bias(), 0.0));
```

A bias of the material's own can be added to it. If the material had one that made up
for the render scale, take that out, or it counts twice.

The function works the same on every platform and in the reduced shadings for phones,
and needs no new binding. It is 0 while a planar probe is drawn and in a material's
shadow pass (`setMaterialCastsShadow`): neither is resolved over frames.
