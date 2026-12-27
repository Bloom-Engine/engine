# Indirect light in custom materials

A custom material can have the same indirect diffuse light as the built-in material: the ambient
light, the irradiance volume (`setIrradianceVolume`) and the bounced light (`setBounceLight`,
`setBounceGrid`). Include one file and call one function:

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
| `indirect_shadow_factor(sun_visibility) -> f32` | What is left of the **environment's** light, diffuse and specular, where this much of the sun (0 to 1) arrives. Do not multiply the ambient light, the volume or the bounce by it: the built-in material doesn't. |
| `traced_light_carries_diffuse() -> bool` | Traced room light (`setTracedGi`) brings the diffuse sky this frame. `indirect_diffuse_irradiance` is then zero; leave the environment's diffuse light out too. |

The rules are the built-in material's, from the same source (`shaders/common/indirect_diffuse.wgsl`):

- Without an irradiance volume the ambient light is flat. With one, the sky's share and the probes
  take its place.
- The bounced light is added to either.
- Traced room light replaces all of it.

Two differences remain. Without a volume, the built-in material leaves the occlusion and the
metalness off the flat ambient part. And room lights (`setRoomBox`) are not in the function.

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
`BLOOM_DETAILED_SURFACE`, `indirect_irradiance`, `bounce_irradiance`, `bounce_cell`, `bounce_word`,
and the three functions above. A shader that declares one of them itself does not compile.
