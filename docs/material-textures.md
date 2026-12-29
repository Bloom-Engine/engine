# Textures in custom materials

A custom material has five 2D texture slots. A game binds its own textures to them with
`setMaterialTexture`; a slot it leaves alone is white.

| Slot | In the shader |
| --- | --- |
| `MATERIAL_TEXTURE_BASE_COLOR` | `base_color_tex`, `base_color_samp` |
| `MATERIAL_TEXTURE_NORMAL` | `normal_tex`, `normal_samp` |
| `MATERIAL_TEXTURE_MR` | `mr_tex`, `mr_samp` |
| `MATERIAL_TEXTURE_EMISSIVE` | `em_tex`, `em_samp` |
| `MATERIAL_TEXTURE_OCCLUSION` | `occ_tex`, `occ_samp` |

The names are the usual use. The engine reads none of them by itself for a custom material, so a slot
can hold anything, such as four tiling noises in one texture:

```ts
// noise: 1024 x 1024 x 4 bytes, one noise in each channel
const texture = createTextureRgba8(noise, 1024, 1024, TEXTURE_KIND_DATA);
setMaterialTexture(ground, MATERIAL_TEXTURE_OCCLUSION, texture.handle);
```

```wgsl
#include "material_abi.wgsl"
// in the fragment shader:
let noise = textureSample(occ_tex, occ_samp, in.world.xz / 8.0); // repeats every 8 m
```

- The slots are visible to the fragment shader only. A vertex shader reads a texture array.
- The samplers repeat and filter linearly, between mip levels too. `setTextureFilter` does not
  change them.
- `TEXTURE_KIND_DATA` is for numbers: RGBA8, uncompressed, sampled as stored (byte / 255), each mip
  level the plain average of the one before. The texture size cap, the quality presets and texture
  streaming leave it as it is. 1024 x 1024 takes 5.3 MB with its mip levels. On Android it has one
  level (4 MB), as every texture made from RGBA8 there, so fade it out with distance in the shader.
- `createTextureRgba8` makes one call per pixel: use it while loading.
- `loadTexture` files can be bound too. Their mip levels are averaged as sRGB colours, and the shader
  gets the stored values, not decoded ones.
- The binding stays through `setMaterialParams`, a shading model, foliage settings, a reflection
  probe, texture arrays and a hot reload of the shader. `updateTextureRgba8` shows in it at once.
- `setMaterialTexture(material, slot, 0)` gives white back. So does `unloadTexture`, in every
  material that has the texture.
- It returns false, and changes nothing, for an unknown material, slot or texture.
