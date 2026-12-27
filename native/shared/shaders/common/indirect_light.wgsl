// The scene's indirect diffuse light for custom materials, the same as the built-in material gets.
//
//   let light = indirect_diffuse_irradiance(world_pos, n);
//   colour += light * diffuse_colour * occlusion;
//
// For a leaf or a blade of grass, which takes the light of its other side too, both from one lookup:
//
//   let sides = indirect_diffuse_irradiance_both_sides(world_pos, n);
//   colour += (sides.front * diffuse_colour + sides.back * through_colour) * occlusion;
//
// Multiply the result by the diffuse colour (base colour * (1 - metallic)) and by the material's
// occlusion. There is no 1 / pi to apply. (Without an irradiance volume the built-in material leaves
// the occlusion and the metalness off the flat ambient part.)
//
// Not in it:
// - The environment map's diffuse light, a call of its own: `sample_env_diffuse` in common/pbr.wgsl.
//   The built-in material multiplies the environment's light, diffuse and specular, by
//   `indirect_shadow_factor(sun_visibility)`, and leaves the diffuse part out while
//   `traced_light_carries_diffuse()`. Neither rule is for the result of this function.
// - Room lights (set_room_box).
//
// Including this file is all a material has to do: the engine sees the include and binds the
// lighting block it already has. Module-scope names taken: those of the three files below, `lighting`
// and BLOOM_DETAILED_SURFACE.
#include "material_abi.wgsl"
#include "common/lighting_block.wgsl"
#include "common/indirect_diffuse.wgsl"
#include "common/indirect_both_sides.wgsl"

@group(1) @binding(19) var<uniform> lighting: Lighting;

// The built-in material compiles the full probe filter out where the volume or box does not
// ask for it (irradiance_contact); here that is decided by the value alone.
const BLOOM_DETAILED_SURFACE: bool = true;
