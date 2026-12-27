# Indirect light in custom materials

A custom material can have the same indirect diffuse light as the built-in material: the ambient
light, the irradiance volume (`setIrradianceVolume`) or box (`setIrradianceBox`) and the bounced
light (`setBounceLight`, `setBounceGrid`). Include one file and call one function:

```wgsl
#include "material_abi.wgsl"
#include "common/pbr.wgsl"
#include "common/shadows.wgsl"
#include "common/indirect_light.wgsl"

struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  // The view's matrix: draw.mvp is the main camera's, also where a planar reflection is drawn.
  out.clip = view.view_proj * draw.model * vec4<f32>(in.position, 1.0);
  out.world = (draw.model * vec4<f32>(in.position, 1.0)).xyz;
  out.normal = (draw.model * vec4<f32>(in.normal, 0.0)).xyz;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> OpaqueOut {
  let n = normalize(in.normal);
  let diffuse = vec3<f32>(0.4, 0.5, 0.2); // base colour * (1 - metallic)
  let occlusion = 1.0;
  let sun = sample_sun_shadow_n(in.world, n);

  // The ambient light, the irradiance volume and the bounced light.
  var lit = indirect_diffuse_irradiance(in.world, n) * diffuse * occlusion;
  // The environment map's diffuse light, a part of its own.
  if (!traced_light_carries_diffuse()) {
    lit += sample_env_diffuse(n) * diffuse * occlusion * indirect_shadow_factor(sun);
  }
  // ... and the sun and the lamps, multiplied by `sun` where it applies.

  var out: OpaqueOut;
  out.hdr = vec4<f32>(lit, 1.0);
  out.material = vec2<f32>(0.0, 1.0);
  out.albedo = vec4<f32>(diffuse, 1.0);
  return out;
}
```

There is no flag to pass when compiling: the engine sees the include. The file only works in a
material compiled by the engine, in the vertex and the fragment stage.

| function | what |
|---|---|
| `indirect_diffuse_irradiance(world_pos, normal) -> vec3<f32>` | The indirect diffuse light at a world position for a unit world normal. Multiply it by the diffuse colour and the occlusion; there is no 1 / π to apply. |
| `indirect_diffuse_irradiance_both_sides(world_pos, normal) -> IrradianceBothSides` | The same for a thin surface: `.front` is the light for `normal`, `.back` the light for `-normal`, from one lookup. See below. |
| `indirect_shadow_factor(sun_visibility) -> f32` | What is left of the **environment's** light, diffuse and specular, where this much of the sun (0 to 1) arrives. Do not multiply the ambient light, the volume or the bounce by it: the built-in material doesn't. |
| `traced_light_carries_diffuse() -> bool` | Traced room light (`setTracedGi`) brings the diffuse sky this frame. `indirect_diffuse_irradiance` is then zero; leave the environment's diffuse light out too. |

The rules are the built-in material's, from the same source (`shaders/common/indirect_diffuse.wgsl`):

- Without an irradiance volume or box the ambient light is flat. With one, the sky's share and the
  probes take its place.
- The bounced light is added to either.
- Traced room light replaces all of it.

Two differences remain. Without a volume, the built-in material leaves the occlusion and the
metalness off the flat ambient part. And room lights (`setRoomBox`) are not in the function.

## Leaves and grass

Light falls through a leaf, so its shading needs the indirect light of both sides. One call gives
both, equal to two calls of `indirect_diffuse_irradiance` with `n` and `-n` to within rounding:

```wgsl
let sides = indirect_diffuse_irradiance_both_sides(in.world, n);
lit += (sides.front * diffuse + sides.back * through) * occlusion; // through: what the leaf lets pass
```

It reads what one call reads, half of what two do:

| | one call | two calls |
|---|---|---|
| probes of the volume or the box | 4 | 8 |
| the same with `contact` | 8 | 16 |
| words of the bounce grid (`setBounceGrid`) | 8 | 16 |

The place in the grid and the weights are worked out once as well. The time saved has not been measured.
Where only one side counts, `indirect_diffuse_irradiance` does less work.

## The irradiance box

`setIrradianceBox(0, data, contact)` is the volume with a probe count of your choice, up to 256, and
a validity for each probe. The volume and the box take each other's place, and `setIrradianceVolume`
works as it always has. The box stays from frame to frame, so set it once.

The data is text, numbers separated by white space:

| numbers | what |
|---|---|
| 3 | the first probe's position, x y z |
| 3 | the spacing in metres, x y z |
| 3 | the probe counts, x y z: each at least 2, 256 in all at most |
| 17 a probe | x fastest, then y, then z: four rows (constant, x, y, z) for red, green, blue and sky visibility, then the validity |

- The box reaches from the first probe to the last. Outside, its light gives way to the open sky over
  one probe spacing.
- The validity, 0 to 1, is the probe's weight in the blend with its neighbours. The engine takes it as
  it is and judges nothing: with 1 everywhere the blend is the plain one, whatever the probes hold.
- Only a probe with exactly 0 is unusable, for instance inside a wall. Its numbers are replaced by the
  mean of the usable probes next to it, the nearer the more, and so on outward. It keeps a very small
  weight, so a place with no usable probe round it gets the nearest usable light.
- Weights are kept in steps of 1/255 and are at least 4/255; the other numbers are half floats, 65504
  at most.
- `contact` blends all eight probes round a place, not four, and turns the enhanced GTAO on for the
  whole picture.
- `setIrradianceBoxIntensity(0, value)` scales red, green and blue, not the sky visibility.
- Data that is not valid returns false and changes nothing. Box 1 is reserved and returns false.

A lookup in a box costs more than one in the volume, most of all with `contact`.

## Cost and limits

The material binds the lighting block the renderer already uploads (group 1, binding 19); nothing
is uploaded or copied for it. That is one uniform buffer more in each stage, 8 at most of the 12
that WebGPU and Vulkan guarantee. Compiling fails with a message that says `indirect light` where a
device has fewer. A material without the include has the bindings it had before.

It goes together with `readsScene`, `readsImpulse`, instancing, virtual shadows and local light
shadows, in the combinations that compile without it, and planar reflections and split views show
the same light. To be seen in a planar reflection at all, a material that is not instanced has to
place its vertices with `view.view_proj * draw.model`, as above, not with `draw.mvp`. For an
instanced one `draw.model` is the identity: its vertex stage makes the world position from the
instance's attributes (`instance_pos`, `instance_rot_y`, `instance_scale`; the pattern is in
`material_abi.wgsl`) and multiplies that by `view.view_proj`.

The include takes these names at module scope: `lighting`, `Lighting`, `SpotLight`,
`BLOOM_DETAILED_SURFACE`, `IrradianceBox`, `indirect_irradiance`, `irradiance_grid`, `irradiance_box`,
`irradiance_probe`, `irradiance_validity`, `irradiance_volume_on`, `irradiance_contact`,
`bounce_irradiance`, `bounce_cell`, `bounce_word`, `IrradianceBothSides`, `IrradianceParts`,
`irradiance_grid_parts`, `irradiance_box_parts`, `irradiance_field_light`, `irradiance_field_sides`,
`irradiance_grid_both_sides`, `irradiance_box_both_sides`, `indirect_irradiance_both_sides`,
`bounce_irradiance_both_sides`, and the four functions above. A shader that declares one of them itself
does not compile.
