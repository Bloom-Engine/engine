// The indirect diffuse light of a surface: the sky and the irradiance volume, and the light bounced
// off sunlit ground and walls. One source for the built-in material (renderer/shaders/core.rs, its
// mobile and low-tier shadings, the imposters) and for custom materials (common/indirect_light.wgsl).
// It reads the lighting block, `lighting`, and BLOOM_DETAILED_SURFACE of the shader round it.

// The rule for the environment's light in the sun's shadow: what is left of the environment's
// diffuse and specular light where `sun_visibility` (0 to 1) of the sun reaches the surface. It is
// for the environment only, not for `indirect_diffuse_irradiance`.
fn indirect_shadow_factor(sun_visibility: f32) -> f32 {
    return mix(0.35, 1.0, sun_visibility);
}

// Traced room light (set_traced_gi) brings the diffuse sky: the forward pass gives up its indirect
// diffuse light and the environment's diffuse light.
fn traced_light_carries_diffuse() -> bool {
    return (u32(lighting.bounce_terms.w + 0.5) & 1u) != 0u;
}

// Interpolate incoming diffuse radiance and directional sky visibility together.
fn indirect_irradiance(p: vec3<f32>, n: vec3<f32>, sky: vec3<f32>) -> vec3<f32> {
    let grid = (p - lighting.probe_origin.xyz) * lighting.probe_step.xyz;
    let hi = vec3<f32>(3.0, 2.0, 3.0);
    let cell = clamp(grid, vec3<f32>(0.0), hi);
    let ijk = vec3<u32>(min(floor(cell), hi - 1.0));
    let f = cell - vec3<f32>(ijk);
    let index = ijk.x + 4u*ijk.y + 12u*ijk.z;
    let basis = vec4<f32>(1.0, n);
    let open_sky = sky * (0.82 + 0.58*n.y + 0.18*dot(n, normalize(lighting.light_dir.xyz)));
    let edge = saturate(1.0 - length(grid - cell));
    if (edge <= 0.0) { return open_sky; }
    var field = vec4<f32>(0.0);
    if (!BLOOM_DETAILED_SURFACE || lighting.probe_step.w == 0.0) {
        // A tetrahedral cell interpolant needs four SH records. Sorting
        // fractional coordinates selects the shared face of adjacent cells.
        let largest = max(f.x,max(f.y,f.z));
        let smallest = min(f.x,min(f.y,f.z));
        let middle = f.x+f.y+f.z-largest-smallest;
        let first = select(select(12u,4u,f.y >= f.z),1u,f.x >= max(f.y,f.z));
        let last = select(select(12u,4u,f.y < f.z),1u,f.x < min(f.y,f.z));
        field = (basis * lighting.probe_sh[index]) * (1.0-largest)
              + (basis * lighting.probe_sh[index+first]) * (largest-middle)
              + (basis * lighting.probe_sh[index+17u-last]) * (middle-smallest)
              + (basis * lighting.probe_sh[index+17u]) * smallest;
    } else {
      for (var k = 0u; k < 8u; k++) {
        let corner = vec3<u32>(k & 1u, (k >> 1u) & 1u, k >> 2u);
        let w = select(1.0 - f, f, corner != vec3<u32>(0u));
        field += (basis * lighting.probe_sh[index + corner.x + 4u*corner.y + 12u*corner.z]) * w.x*w.y*w.z;
      }
    }
    return mix(open_sky, max(field.rgb, vec3<f32>(0.0)) * (lighting.probe_origin.w - 1.0) + sky * max(field.a, 0.06), edge);
}

// Opt-in light bounced off sunlit ground (from below) and sunlit walls (from the sides): what a street in shade receives
// that the sky alone does not give it. Zero unless the game sets it for the frame.
// With a bounce grid (set_bounce_grid) each surface takes the colour of the ground and the walls round it: what the cell's
// sunlit earth and stone give back, from below (the ground fills the lower half of a wall's view) and from the sides.
fn bounce_cell(i: i32, j: i32) -> i32 {
    let s = i32(lighting.bounce_origin.w);
    return clamp(j, 0, s - 1) * s + clamp(i, 0, s - 1);
}
fn bounce_word(w: i32) -> vec4<f32> {
    let v = lighting.bounce_cells[w / 4];
    let k = w % 4;
    var u = v.x;
    if (k == 1) { u = v.y; } else if (k == 2) { u = v.z; } else if (k == 3) { u = v.w; }
    return unpack4x8unorm(u);
}
fn bounce_irradiance(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (lighting.bounce.a <= 0.0) { return vec3<f32>(0.0); }
    let down = 0.5 - 0.5 * n.y;
    let side = 1.0 - abs(n.y);
    if (lighting.bounce_origin.w < 1.0) {
        return lighting.bounce.rgb * (lighting.bounce.a * (0.55 * down + 0.45 * side));
    }
    let g = (p.xz - lighting.bounce_origin.xy) * lighting.bounce_origin.z - vec2<f32>(0.5);
    let c = floor(g);
    let f = g - c;
    let i = i32(c.x);
    let j = i32(c.y);
    let a = bounce_cell(i, j);
    let b = bounce_cell(i + 1, j);
    let d = bounce_cell(i, j + 1);
    let e = bounce_cell(i + 1, j + 1);
    let gr = mix(mix(bounce_word(2 * a), bounce_word(2 * b), f.x), mix(bounce_word(2 * d), bounce_word(2 * e), f.x), f.y);
    let wl = mix(mix(bounce_word(2 * a + 1), bounce_word(2 * b + 1), f.x), mix(bounce_word(2 * d + 1), bounce_word(2 * e + 1), f.x), f.y);
    let from_ground = gr.rgb * (gr.a * lighting.bounce_terms.x * down);
    let from_walls = wl.rgb * (wl.a * lighting.bounce_terms.y * side);
    return lighting.bounce.rgb * lighting.bounce.a * (from_ground + from_walls);
}

// All of it, by the rules of the built-in material: the flat ambient light, or with an irradiance
// volume the sky and the probes in its place; the bounced light on top; nothing when traced room
// light carries the diffuse sky. `normal` is a unit vector in world space.
fn indirect_diffuse_irradiance(world_pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    if (traced_light_carries_diffuse()) { return vec3<f32>(0.0); }
    var light = lighting.ambient.rgb * lighting.ambient.a;
    if (lighting.probe_origin.w > 0.0) { light = indirect_irradiance(world_pos, normal, light); }
    return light + bounce_irradiance(world_pos, normal);
}
