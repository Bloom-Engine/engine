//! Core pipeline shaders: legacy 3D and the main scene shader (forward MRT).
//! Split from renderer/shaders.rs.
//! Pure WGSL data, private to the surrounding renderer module.

// The cloud deck (common/clouds.wgsl) is prepended verbatim: this shader is a
// raw source const and does not run through the material preprocessor. Same
// file the sky pass and the world materials use, so a cloud shadow crossing
// the terrain also crosses the trees standing in it — which is the whole
// reason to share it.
pub(in crate::renderer) const SCENE_SHADER: &str = concat!(
    include_str!("../../../shaders/common/clouds.wgsl"),
    include_str!("../../../shaders/common/foliage_wind.wgsl"),
    include_str!("../../../shaders/common/impulse_bend.wgsl"),
    include_str!("../../../shaders/common/cascade_edge.wgsl"),
    include_str!("specular_occlusion.wgsl"),
    include_str!("specular_history.wgsl"),
    r#"
struct Uniforms3D {
    mvp: mat4x4<f32>,
    model: mat4x4<f32>,
    prev_mvp: mat4x4<f32>,
    model_tint: vec4<f32>,
    // x = joint-buffer offset for this draw, y = 1.0 for skinned cached
    // draws (vs_main_scene then skins in the VS). Skinned draws: w = 1 +
    // the first morph-arena texel of a morphed draw (0 = not morphed).
    // Static draws: z = foliage amount.
    misc: vec4<f32>,
    fade: vec4<f32>, // xy: dissolve (skinned); zw: the impulse bend (static, common/impulse_bend.wgsl)
};

struct JointMatrices {
    matrices: array<mat4x4<f32>, 1024>,
};

struct DirLight {
    direction: vec4<f32>,
    color: vec4<f32>,
};

struct PointLight {
    position: vec4<f32>,
    color: vec4<f32>,
};

struct SpotLight {
    position: vec4<f32>,  // xyz + range
    color: vec4<f32>,     // rgb + intensity
    direction: vec4<f32>, // unit xyz + cos(outer half angle)
    cone: vec4<f32>,      // x = cos(inner half angle), y = near fade (m), z = sin(upper cut-off), w = 1 cut-off on
};

struct Lighting {
    ambient: vec4<f32>,
    light_dir: vec4<f32>,
    light_color: vec4<f32>,
    dir_light_count: vec4<f32>,
    dir_lights: array<DirLight, 8>,
    point_light_count: vec4<f32>,
    point_lights: array<PointLight, 256>,
    camera_pos: vec4<f32>,
    shadow_cascade_vps: array<mat4x4<f32>, 3>,
    shadow_cascade_splits: vec4<f32>,
    shadow_view_matrix: mat4x4<f32>,
    wind: vec4<f32>,   // xy=dir, z=amplitude, w=time (foliage sway)
    cloud: vec4<f32>,  // x=shadow strength, y=deck height, z=scale, w=drift m/s
    frame_misc: vec4<f32>, // x=delta_time (prev-frame wind, for motion vectors); y,z=cut-out edge fade; w=cut-out env specular removed
    weather: vec4<f32>, // x=cloud cover (<0 = unset), y=surface wetness
    spot_light_count: vec4<f32>, // x=count, y=diffuse coupling off, z=global micro-shadow strength, w=dissolve phase (frame % 64)
    spot_lights: array<SpotLight, 32>,
    probe_origin: vec4<f32>,
    probe_step: vec4<f32>,
    probe_sh: array<mat4x4<f32>, 48>,
    bounce: vec4<f32>, // rgb + strength (set_bounce_light; 0 = off)
    bounce_terms: vec4<f32>, // x = ground weight, y = wall weight (with a grid), z = 1: opaque vertex alpha occludes indirect light, w bits: 1 = traced room light carries the diffuse sky (set_traced_gi), 2 = no env specular (set_env_specular)
    bounce_origin: vec4<f32>, // x0, z0, 1/cell, cells a side (0 = no grid)
    bounce_cells: array<vec4<u32>, 128>, // two unorm8x4 words a cell: ground albedo rgb + sunlit share, walls rgb + view share
    room_count: vec4<f32>, // x = room lights in use this frame (set_room_box; 0 = off); yz = the size the scene is drawn at, in pixels
    room_lights: array<vec4<f32>, 60>, // five words a room: box centre + cos yaw, half extents + sin yaw, patch + r2, patch normal, flux + fill
    room_occ_count: array<vec4<f32>, 3>, // occluders a room (set_room_occluder): room i in word i / 4, lane i % 4
    room_occ: array<vec4<f32>, 384>, // 16 a room, two words each: capsule end + radius, other end
    specular_history: vec4<f32>,
};

override BLOOM_DETAILED_SURFACE: bool = true;
override BLOOM_LEAF: bool = false; // a cut-out material's pipeline (vertex_formats::LeafPipelines)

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

"#,
    include_str!("../../../shaders/common/room_light.wgsl"),
    include_str!("../../../shaders/common/lobe_energy.wgsl"),
    include_str!("../../../shaders/common/micro_shadow.wgsl"),
    r#"
struct MaterialFactors {
    metal_rough: vec4<f32>, // x=metallic, y=roughness
    emissive:    vec4<f32>, // rgb=emissive factor
    spec_gloss:  vec4<f32>, // rgb=specular factor, a=glossiness factor
    // Two affine rows per texture: base, normal, MR, emissive, occlusion.
    uv_transforms: array<vec4<f32>, 10>,
    micro_shadow: vec4<f32>, // x = strength, y = 1: a rule set it, else the global default (micro_shadow.wgsl)
};

fn material_uv(uv: vec2<f32>, row_0: vec4<f32>, row_1: vec4<f32>) -> vec2<f32> {
    return vec2<f32>(
        dot(row_0.xyz, vec3<f32>(uv, 1.0)),
        dot(row_1.xyz, vec3<f32>(uv, 1.0)),
    );
}

fn material_uv_delta(delta: vec2<f32>, row_0: vec4<f32>, row_1: vec4<f32>) -> vec2<f32> {
    return vec2<f32>(dot(row_0.xy, delta), dot(row_1.xy, delta));
}

struct VertexInputScene {
    // Morphed draws read their previous-position texel by vertex.
    @builtin(vertex_index) vertex_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) joints: vec4<f32>,
    @location(5) weights: vec4<f32>,
    @location(6) tangent: vec4<f32>,
};

struct VertexOutputScene {
    // EN-044 — @invariant is load-bearing. The depth prepass and the main pass run
    // the SAME vertex entry point, but through different pipelines: the prepass's
    // fragment stage consumes almost none of the varyings, so the compiler is free
    // to optimise the position maths differently (fma contraction, reassociation)
    // and the two depths stop being bit-identical. The main pass then tests Equal
    // against a depth that is one ulp off, every fragment fails, and the entire
    // forest and the player VANISH — which is exactly what happened, and it looked
    // like a 60 fps win. @invariant forbids that: the position must be computed
    // identically in every pipeline that uses this shader.
    @invariant @builtin(position) clip_position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) world_pos: vec3<f32>,
    @location(4) tangent: vec4<f32>,
    @location(5) curr_clip: vec4<f32>,
    // Both levels must lose the same pixels to the draw dissolve.
    @location(13) @interpolate(flat) dissolve: vec2<f32>,
    // A thin woven sheet's transmission (set_model_sheet_transmission; static draws' misc.w): 0 for everything else.
    // (before prev_clip: gpu_driven.rs and skin_profile.rs patch the struct's text at its end)
    @location(14) @interpolate(flat) sheet: f32,
    @location(6) prev_clip: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms3D;
@group(1) @binding(0) var<uniform> lighting: Lighting;
@group(1) @binding(1) var env_tex: texture_2d<f32>;
@group(1) @binding(2) var env_samp: sampler;
@group(1) @binding(3) var brdf_lut_tex: texture_2d<f32>;
@group(1) @binding(4) var brdf_lut_samp: sampler;
// The shadow cascades, one layer each.
@group(1) @binding(5) var shadow_tex: texture_depth_2d_array;
@group(1) @binding(8) var shadow_samp: sampler_comparison;
@group(1) @binding(9) var env_diffuse_tex: texture_2d<f32>;
@group(2) @binding(0) var base_color_tex: texture_2d<f32>;
@group(2) @binding(1) var base_color_samp: sampler;
@group(2) @binding(2) var normal_tex: texture_2d<f32>;
@group(2) @binding(3) var normal_samp: sampler;
@group(2) @binding(4) var mr_tex: texture_2d<f32>;
@group(2) @binding(5) var mr_samp: sampler;
@group(2) @binding(6) var em_tex: texture_2d<f32>;
@group(2) @binding(7) var em_samp: sampler;
@group(2) @binding(8) var<uniform> material: MaterialFactors;
@group(2) @binding(9) var occ_tex: texture_2d<f32>;
@group(2) @binding(10) var occ_samp: sampler;
@group(3) @binding(0) var<uniform> joints: JointMatrices;
// PT-7 — previous frame's palette, same slot offsets: skinned verts
// reconstruct last frame's world position from it, giving skeletal
// motion a REAL velocity (it was exactly zero before).
@group(3) @binding(1) var<uniform> joints_prev: JointMatrices;
// Morph targets: per vertex, last frame's morphed position minus this
// frame's, for morphed skinned draws (renderer/morph_pass.rs).
@group(3) @binding(2) var morph_prev_disp: texture_2d<f32>;

const PI: f32 = 3.14159265;

fn dir_to_equirect_uv(dir: vec3<f32>) -> vec2<f32> {
    let d = normalize(dir);
    let theta = acos(clamp(d.y, -1.0, 1.0));
    let phi = atan2(d.z, d.x);
    let raw_u = phi / (2.0 * PI);
    let u_coord = raw_u - floor(raw_u);
    let v_coord = theta / PI;
    return vec2<f32>(u_coord, v_coord);
}

// Clamp equirectangular UV so the bilinear filter never reaches
// across the ±180° seam (u = 0 / 1 boundary). Half a texel on
// each side keeps every tap on the correct hemisphere.
fn seamless_equirect_uv(uv: vec2<f32>) -> vec2<f32> {
    let tex_w = f32(textureDimensions(env_tex, 0).x);
    let half_texel = 0.5 / tex_w;
    return vec2<f32>(clamp(uv.x, half_texel, 1.0 - half_texel), uv.y);
}

// Sample the env map at a specific mip level, multiplied by the
// global env_intensity (lighting.camera_pos.w). Keeps IBL diffuse,
// IBL specular and the sky pass scaling in sync so loading the same
// HDR with intensity=2 brightens everything proportionally.
fn env_sample_lod(dir: vec3<f32>, lod: f32) -> vec3<f32> {
    return textureSampleLevel(env_tex, env_samp, seamless_equirect_uv(dir_to_equirect_uv(dir)), lod).rgb
         * lighting.camera_pos.w;
}

fn env_sample(dir: vec3<f32>) -> vec3<f32> {
    return textureSample(env_tex, env_samp, seamless_equirect_uv(dir_to_equirect_uv(dir))).rgb
         * lighting.camera_pos.w;
}

fn safe_scene_tangent(tangent: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(tangent, tangent);
    return select(
        vec3<f32>(0.0),
        tangent * inverseSqrt(max(length_squared, 1e-20)),
        length_squared > 1e-8,
    );
}

@vertex
fn vs_main_scene(in: VertexInputScene) -> VertexOutputScene {
    if (u.misc.y > 0.5) {
        // Skinned draw: u.mvp/u.prev_mvp are the bare view-projection;
        // joint matrices bake world placement for weighted verts, and
        // u.model places the rare rigid (weightless) verts. No wind
        // sway here — characters aren't foliage.
        let total_weight = in.weights.x + in.weights.y + in.weights.z + in.weights.w;
        var world4: vec4<f32>;
        var prev_world4: vec4<f32>;
        var nrm4: vec4<f32>;
        var tan4: vec4<f32>;
        let pos4l = vec4<f32>(in.position, 1.0);
        // A morphed vertex was elsewhere last frame: the morph pass wrote
        // the displacement, so its velocity includes the morph's motion.
        var prev_pos4l = pos4l;
        if (u.misc.w > 0.5) {
            let morph_texel = u32(u.misc.w) - 1u + in.vertex_index;
            let morph_width = textureDimensions(morph_prev_disp).x;
            // Signed on purpose: with unsigned coordinates naga 29 writes an invalid constant into
            // the clamp it adds on Vulkan devices without robust image access (spirv-val rejects it).
            let morph_at = vec2<i32>(i32(morph_texel % morph_width), i32(morph_texel / morph_width));
            prev_pos4l = vec4<f32>(in.position + textureLoad(morph_prev_disp, morph_at, 0).xyz, 1.0);
        }
        let nrm4l = vec4<f32>(in.normal, 0.0);
        let tan4l = vec4<f32>(in.tangent.xyz, 0.0);
        if (total_weight > 0.01) {
            // The cached VB keeps RAW joint indices; misc.x is this
            // draw's base slot in the shared 1024-entry joint buffer.
            let j0 = u32(in.joints.x + u.misc.x); let j1 = u32(in.joints.y + u.misc.x);
            let j2 = u32(in.joints.z + u.misc.x); let j3 = u32(in.joints.w + u.misc.x);
            world4 = joints.matrices[j0] * pos4l * in.weights.x
                   + joints.matrices[j1] * pos4l * in.weights.y
                   + joints.matrices[j2] * pos4l * in.weights.z
                   + joints.matrices[j3] * pos4l * in.weights.w;
            // PT-7 — where this vertex WAS: previous palette, same
            // slots. Feeds the velocity MRT so TAA/TSR and the path
            // tracer can reproject skeletal motion.
            prev_world4 = joints_prev.matrices[j0] * prev_pos4l * in.weights.x
                        + joints_prev.matrices[j1] * prev_pos4l * in.weights.y
                        + joints_prev.matrices[j2] * prev_pos4l * in.weights.z
                        + joints_prev.matrices[j3] * prev_pos4l * in.weights.w;
            nrm4 = joints.matrices[j0] * nrm4l * in.weights.x
                 + joints.matrices[j1] * nrm4l * in.weights.y
                 + joints.matrices[j2] * nrm4l * in.weights.z
                 + joints.matrices[j3] * nrm4l * in.weights.w;
            tan4 = joints.matrices[j0] * tan4l * in.weights.x
                 + joints.matrices[j1] * tan4l * in.weights.y
                 + joints.matrices[j2] * tan4l * in.weights.z
                 + joints.matrices[j3] * tan4l * in.weights.w;
        } else {
            world4 = u.model * pos4l;
            prev_world4 = u.model * prev_pos4l;
            nrm4 = u.model * nrm4l;
            tan4 = u.model * tan4l;
        }
        var o: VertexOutputScene;
        let c = u.mvp * world4;
        o.clip_position = c;
        o.curr_clip = c;
        o.prev_clip = u.prev_mvp * prev_world4;
        o.world_pos = world4.xyz;
        o.normal = normalize(nrm4.xyz);
        o.color = in.color * u.model_tint;
        o.dissolve = u.fade.xy;
        o.uv = in.uv;
        o.tangent = vec4<f32>(safe_scene_tangent(tan4.xyz), in.tangent.w);
        return o;
    }
    var out: VertexOutputScene;
    var local = in.position;
    // Hierarchical foliage wind (common/foliage_wind.wgsl). u.misc.z is the
    // per-draw foliage amount — 0 for everything that is not a plant, so the
    // world does not sway. This replaces a sway that only ever moved ALPHA-CUT
    // materials, which meant leaf cards fluttered and every trunk was rigid.
    var prev_local = local;
    if (u.misc.z > 0.0 && lighting.wind.z > 0.0) {
        // is_leaf from the alpha cutoff: cards get the fast flutter layer, wood
        // does not. Same helper the shadow pass calls, so the tree and its shadow
        // bend together.
        let is_leaf = select(0.0, 1.0, material.metal_rough.w > 0.0);
        local = foliage_wind_local(in.position, u.model, lighting.wind, u.misc.z, is_leaf);
        // Last frame's offset too, so TAA gets a real velocity for a moving leaf
        // instead of 0 and stops smearing the canopy into the sky behind it.
        var w_prev = lighting.wind;
        w_prev.w = lighting.wind.w - lighting.frame_misc.x;
        prev_local = foliage_wind_local(in.position, u.model, w_prev, u.misc.z, is_leaf);
    }
    // The impulse field's bend, this frame and last (setModelImpulseBend: u.fade.zw).
    if (BLOOM_BEND && u.fade.z > 0.0) {
        let bent = impulse_bend_local(local, prev_local, u.model, u.fade.zw);
        local = bent[0]; prev_local = bent[1];
    }
    let pos4 = vec4<f32>(local, 1.0);
    let curr = u.mvp * pos4;
    out.clip_position = curr;
    out.curr_clip = curr;
    out.prev_clip = u.prev_mvp * vec4<f32>(prev_local, 1.0);
    let world4 = u.model * pos4;
    out.world_pos = world4.xyz;
    out.normal = normalize((u.model * vec4<f32>(in.normal, 0.0)).xyz);
    out.color = in.color * u.model_tint;
    // (a static draw's misc.x is free: the joint offset of a skinned one)
    out.dissolve = vec2<f32>(u.misc.x, 0.0);
    // (and its misc.w: the morph texel of a skinned one)
    out.sheet = u.misc.w;
    out.uv = in.uv;
    out.tangent = vec4<f32>(
        safe_scene_tangent((u.model * vec4<f32>(in.tangent.xyz, 0.0)).xyz),
        in.tangent.w,
    );
    return out;
}

// Screen-space-derivative TBN. Reconstructs a tangent frame purely
// from the fragment's world-space position and UV — no vertex tangent
// attribute required. Based on Mikkelsen 2010 ('Followup: Normal
// Mapping Without Precomputed Tangents'). Gives close-to-identical
// results to pre-baked tangents for continuous UV mappings, which is
// the common case for PBR assets. We use this as a fallback when the
// mesh has no TANGENT accessor (very common — e.g., DamagedHelmet).
// The four screen-space derivatives are taken by the CALLER in uniform
// control flow and passed in: this function is reached from the per-fragment
// "mesh has no tangents" branch, and WGSL's uniformity analysis (enforced by
// Tint on WebGPU) rejects dpdx/dpdy inside non-uniform flow.
fn compute_tbn(dp1: vec3<f32>, dp2: vec3<f32>, duv1: vec2<f32>, duv2: vec2<f32>, n: vec3<f32>) -> mat3x3<f32> {
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let denom = max(dot(t, t), dot(b, b));
    let invmax = inverseSqrt(max(denom, 1e-20));
    // The bitangent is negated. This construction returns the direction of
    // increasing v, but glTF's v runs down the image while its normal maps
    // keep +Y up, so the glTF bitangent (cross(normal, tangent) * w, what the
    // vertex-tangent branch builds) points along decreasing v. Unnegated, the
    // fallback inverted the normal map's green channel: on a low-poly mesh
    // whose normal map carries its smoothing, every triangle became a facet.
    return mat3x3<f32>(t * invmax, -b * invmax, n);
}

// The 4x4 Bayer threshold (0.5..15.5)/16 at (x, y), from the bits of x ^ y and
// y. A table indexed by the pixel would be a local array: SPIR-V can't index a
// constant array with a runtime value, so it becomes function memory, which
// mobile GPUs (Adreno) keep in scratch memory.
fn bayer4(x: u32, y: u32) -> f32 {
    let v = x ^ y;
    let i = ((v & 1u) << 3u) | ((y & 1u) << 2u) | (v & 2u) | ((y & 2u) >> 1u);
    return (f32(i) + 0.5) / 16.0;
}

// What the environment contributes under the weather's cloud cover. The
// environment map is the clear sky (or whatever panorama the game loaded); a
// closed deck replaces it with its own light, which is neutral and dimmer:
// the blue fill of an open sky and the blue in a wet street's reflection both
// go grey as the cover closes.
fn weather_sky_light(env: vec3<f32>) -> vec3<f32> {
    let closed = smoothstep(0.45, 0.95, lighting.weather.x);
    if (closed <= 0.0) { return env; }
    let luminance = dot(env, vec3<f32>(0.2126, 0.7152, 0.0722));
    let overcast = vec3<f32>(0.96, 0.98, 1.04) * luminance * 0.8;
    return mix(env, overcast, closed);
}

// Stable 4x4 Bayer threshold anchored to the source texture. Bloom's scene
// targets are single-sample, so hardware alpha-to-coverage is unavailable;
// this is its deterministic spatial equivalent for subpixel MASK coverage.
//
// This must follow the material, not the render target. The former
// screen-pixel phase stayed fixed while a leaf moved underneath it, so TAA
// reprojected a different binary silhouette on every camera step. The shadow
// pass had the same defect in light-map pixels, re-rolling foliage shadows
// whenever a cascade refit. Authored-coordinate anchoring gives scene color,
// depth, velocity and shadows one persistent material-space decision; its
// frequency follows the sampled coverage mip so minification stays band-limited.
fn mask_coverage_threshold(
    uv: vec2<f32>,
    dimensions: vec2<u32>,
    lod: f32,
) -> f32 {
    let wrapped_uv = uv - floor(uv);
    // Lower alpha mips already describe the complete source footprint as one
    // coverage probability. Repeating the threshold at level-zero texel
    // frequency reintroduced all of the invisible source detail as a binary
    // pattern: one screen pixel crossed many decisions while the camera moved,
    // producing foliage sparkle. Anchor the pattern to the nearest owning mip
    // instead. Quantising the phase LOD keeps it fixed between mip boundaries;
    // TAA only has to absorb the occasional boundary transition, not a new
    // decision on every subpixel camera step.
    let phase_lod = max(floor(lod), 1.0);
    let mip_scale = exp2(-phase_lod);
    let mip_dimensions = max(
        floor(vec2<f32>(dimensions) * mip_scale),
        vec2<f32>(1.0),
    );
    let texel = vec2<u32>(floor(wrapped_uv * mip_dimensions));
    let x = texel.x & 3u;
    let y = texel.y & 3u;
    return bayer4(x, y);
}

// A continuous material-space hash varies the cutoff within a fraction of
// the reconstructed edge width. TAA jitter samples the same contour each frame.
fn footprint_survives(uv: vec2<f32>, extent: vec2<u32>, alpha: f32, cutoff: f32, level: f32, mips: bool) -> bool {
    let grid = uv * vec2<f32>(extent) * exp2(-floor(level));
    let cell = floor(grid);
    let h = fract(sin(vec4<f32>(dot(cell, vec2<f32>(12.9898, 78.233))) +
                      vec4<f32>(0.0,12.9898,78.233,91.2228)) * 43758.5453);
    let f = smoothstep(vec2<f32>(0.0), vec2<f32>(1.0), fract(grid));
    let noise = mix(mix(h.x,h.y,f.x), mix(h.z,h.w,f.x), f.y);
    let boundary = mix(cutoff, 0.39, select(0.0, smoothstep(0.0,1.0,level), mips));
    let distance = (alpha-boundary) / max(fwidth(alpha),0.015);
    return distance >= (noise-0.5)*0.45;
}

// The tear film reflects a finite lamp. The iris lies beneath the curved
// surface and shifts under it when viewed obliquely.
var<private> eye_strength: f32;
var<private> cornea_normal: vec3<f32>;
var<private> iris_mask: f32;
fn eye_uv(uv: vec2<f32>, in: VertexOutputScene, strength: f32) -> vec2<f32> {
    eye_strength = select(0.0, strength, BLOOM_DETAILED_SURFACE);
    if (eye_strength <= 0.0) { return uv; }
    let n = normalize(in.normal);
    cornea_normal = n;
    iris_mask = 0.0;
    if (strength < 0.75) { return uv; } // separate lid waterline
    let basis = compute_tbn(dpdx(in.world_pos), dpdy(in.world_pos), dpdx(uv), dpdy(uv), n);
    let rel = (uv - vec2<f32>(0.5)) / 0.125;
    let dome = 1.0 - smoothstep(0.7, 1.35, length(rel));
    iris_mask = dome;
    cornea_normal = normalize(n + (basis[0]*rel.x-basis[1]*rel.y)*0.25*dome);
    let view = normalize(lighting.camera_pos.xyz-in.world_pos);
    return uv - vec2<f32>(dot(view,basis[0]),-dot(view,basis[1]))*0.018*dome;
}

fn eye_tissue(uv: vec2<f32>, strength: f32) -> f32 {
    if (strength < 0.75) { return 1.0; }
    // Light is occluded most strongly along the upper lid. The periorbital
    // shell contributes the remaining contact gradient around the canthi.
    let upper_lid = 1.0-smoothstep(-0.13,0.055,uv.y-0.5);
    let radius = length(uv-vec2<f32>(0.5))/0.125;
    let limbus = smoothstep(0.75,0.95,radius)*(1.0-smoothstep(0.95,1.04,radius));
    return (1.0 - 0.28*upper_lid) * (1.0 - 0.16*limbus);
}

var<private> strand_flow: vec3<f32>;
var<private> strand_strength: f32;
// A leaf's diffuse transmission, as a share of its base colour per channel: the light that comes
// through a thin leaf from its far side leaves the near side spread out (Lambertian), tinted by the
// leaf (yellower than the light it reflects: chlorophyll takes the blue). Zero for everything that
// is not a leaf (`set_leaf`). Added by shade_pbr_f0 for every light behind the leaf.
var<private> leaf_through: vec3<f32>;
// The default for a cut-out non-metal no game or file has said anything about: a thick sclerophyll
// leaf, olive-like. PROSPECT-D (Feret et al. 2017) with N 2.5, Cab 50, Car 12, Cw 0.020 cm, Cm 0.020
// g/cm2, its transmittance over its reflectance per linear sRGB channel, both weighted by the
// channel's colour-matching sensitivity (negative lobes cut) under a 6500 K light. Little blue
// passes a thick leaf (0.0003 of it), hence the yellow-green of a backlit crown.
const LEAF_THROUGH_DEFAULT: vec3<f32> = vec3<f32>(0.20, 0.265, 0.007);
// Which surfaces are leaves: cut-out (MASK), not a fibre, a fabric or a sheet, not a metal. `authored`
// is the material's own share (uv_transforms[4..6].w); negative where it gave none. The share is
// held so that reflection and transmission together stay at most 1 a channel.
fn set_leaf(alpha_cutoff: f32, metallic: f32, sheet: f32, authored: vec3<f32>, base: vec3<f32>) {
    leaf_through = vec3<f32>(0.0);
    if (BLOOM_LEAF && alpha_cutoff > 0.0 && strand_strength == 0.0 && sheet <= 0.0 && metallic < 0.5) {
        let share = select(max(authored, vec3<f32>(0.0)), LEAF_THROUGH_DEFAULT, authored.x < 0.0);
        leaf_through = min(share, max(vec3<f32>(1.0) - base, vec3<f32>(0.0)) / max(base, vec3<f32>(1e-4)));
    }
}
// (the weave's thickness for a thin sheet's transmission: the metal-rough map's red channel, read where the map is sampled)
var<private> mr_sheet_thickness: f32;
fn set_strand_flow(pos: vec3<f32>, uv: vec2<f32>, normal: vec3<f32>, tangent: vec4<f32>, strength: f32) {
    strand_strength = select(0.0, strength, BLOOM_DETAILED_SURFACE);
    // Woven surfaces set a grazing response after sampling the garment mask.
    if (strand_strength <= -2.0) { strand_strength = 0.0; }
    if (strand_strength <= 0.0) { return; }
    // Card V follows the strands, including when a skinned head turns.
    let orientation = sign(dpdx(uv.x)*dpdy(uv.y) - dpdx(uv.y)*dpdy(uv.x));
    let dv = orientation * (dpdy(pos)*dpdx(uv.x) - dpdx(pos)*dpdy(uv.x));
    // Only its direction counts: near the eye a pixel's step is far below what counts as a tangent.
    let way = dv - normal*dot(normal,dv);
    strand_flow = safe_scene_tangent(way / max(max(abs(way.x), max(abs(way.y), abs(way.z))), 1e-12));
    // Where the mesh has tangents their bitangent is that way, and does not jump between triangles.
    if (dot(tangent.xyz, tangent.xyz) > 0.0001) {
        strand_flow = safe_scene_tangent(tangent.w * cross(normal, tangent.xyz));
    }
}

// A plain weave alternates which yarn crosses above its neighbour. Integrate
// each direction over the pixel footprint before applying its tangent slope.
fn costume_weave(uv: vec2<f32>, tangent: vec4<f32>, n: vec3<f32>, mask: f32, profile: f32) -> vec4<f32> {
    if (!BLOOM_DETAILED_SURFACE || (profile != -2.0 && profile != -3.0)) { return vec4<f32>(n, 0.0); }
    let coverage = smoothstep(0.03, 0.40, mask);
    let wool = smoothstep(0.55, 0.92, mask);
    strand_strength = -coverage * mix(0.23, 0.71, wool);
    // (-3: the cloth's grazing sheen and wool's roughness without the yarn relief, for cloth whose
    // yarns are in its own maps)
    if (profile == -3.0) { return vec4<f32>(n, coverage * 0.04 * wool); }
    let thread = uv * mix(vec2<f32>(900.0, 770.0), vec2<f32>(490.0, 560.0), wool);
    let visible = vec2<f32>(1.0) - smoothstep(vec2<f32>(0.12), vec2<f32>(0.53), fwidth(thread));
    let phase = thread * 6.2831853;
    let crossing = cos(phase * 0.5);
    let slopes = sin(phase) * (0.65 + 0.35 * crossing.yx) * visible;
    let t = safe_scene_tangent(tangent.xyz - n * dot(n, tangent.xyz));
    let b = cross(n, t) * tangent.w;
    let relief = coverage * mix(0.14, 0.24, wool);
    let roughness_delta = coverage * (0.04*wool + 0.045*dot(cos(phase), visible));
    return vec4<f32>(normalize(n + relief*(t*slopes.x + b*slopes.y)), roughness_delta);
}

// The ribbon encloses the physical shaft and a narrow transparent margin.
fn ribbon_coverage(uv: vec2<f32>, pixel: f32) -> f32 {
    let taper = pow(1.0-clamp(uv.y, 0.0, 1.0), 0.70);
    let radius = 0.5 * (taper+0.035) / (2.35*taper+0.50);
    let half_pixel = max(0.055, 0.5*pixel);
    let x = uv.x-0.5;
    let overlap = max(0.0, min(x+half_pixel, radius) - max(x-half_pixel, -radius));
    // The first fraction emerges through the opaque sculpt. Feather a root
    // exposed by a facial morph so it cannot end in a square on the lip or chin.
    return smoothstep(0.0, 0.26, uv.y) * overlap / (2.0*half_pixel);
}

fn mask_texture_lod(
    uv: vec2<f32>,
    dimensions: vec2<u32>,
    lod_bias: f32,
) -> f32 {
    let extent = vec2<f32>(dimensions);
    let dx = dpdx(uv) * extent;
    let dy = dpdy(uv) * extent;
    let footprint2 = max(dot(dx, dx), dot(dy, dy));
    return max(0.5 * log2(max(footprint2, 1.0)) + lod_bias, 0.0);
}

fn mask_coverage_survives(
    authored_alpha: f32,
    lower_mip_coverage: f32,
    cutoff: f32,
    lod: f32,
    uv: vec2<f32>,
    dimensions: vec2<u32>,
) -> bool {
    let hard_coverage = select(0.0, 1.0, authored_alpha >= cutoff);
    // Transition before LOD 1 avoids a pop while trilinear sampling moves
    // from authored level-zero alpha to lower levels whose alpha is coverage.
    let blend = smoothstep(0.5, 1.0, lod);
    let probability = mix(hard_coverage, lower_mip_coverage, blend);
    return probability >= mask_coverage_threshold(uv, dimensions, max(lod, 1.0));
}

// Exact piecewise sRGB → linear, matching bloom-reference's
// `srgb_u8_to_linear`. The 2.2-gamma approximation we used before
// drifts by ~0.005 in mid-tones, which adds up across base color +
// emissive samples and skews IBL diffuse colors slightly bluer than
// the reference.
fn srgb_to_linear_v(c: vec3<f32>) -> vec3<f32> {
    let cutoff = vec3<f32>(0.04045);
    let lo = c / 12.92;
    let hi = pow(max((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(0.0)), vec3<f32>(2.4));
    return select(hi, lo, c <= cutoff);
}

// Khronos reference conversion for the legacy
// KHR_materials_pbrSpecularGlossiness workflow. Keeping this per pixel is
// essential: reducing a textured specular/glossiness map to scalar factors
// erases the spatial material response authored by Bistro.
// xyz = converted linear base color, w = metallic.
fn specgloss_to_metalrough_pixel(
    diffuse: vec3<f32>,
    specular: vec3<f32>,
) -> vec4<f32> {
    let dielectric_specular = 0.04;
    let epsilon = 1e-6;
    let one_minus_dielectric = 1.0 - dielectric_specular;
    let diffuse_max = max(diffuse.r, max(diffuse.g, diffuse.b));
    let specular_max = max(specular.r, max(specular.g, specular.b));
    let a = dielectric_specular;
    let b = diffuse_max * one_minus_dielectric /
        max(dielectric_specular, epsilon) + specular_max -
        2.0 * dielectric_specular;
    let c = dielectric_specular - specular_max;
    let discriminant = max(b * b - 4.0 * a * c, 0.0);
    var metallic = 0.0;
    if (specular_max >= dielectric_specular) {
        metallic = clamp((-b + sqrt(discriminant)) / (2.0 * a), 0.0, 1.0);
    }
    let diffuse_scale = one_minus_dielectric /
        max(1.0 - metallic * dielectric_specular, epsilon);
    let base_color = mix(
        diffuse * diffuse_scale,
        specular,
        metallic * metallic,
    );
    return vec4<f32>(clamp(base_color, vec3<f32>(0.0), vec3<f32>(1.0)), metallic);
}

fn aces_tone(c: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let cc = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((c * (c * a + b)) / (c * (c * cc + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// --- Cook-Torrance GGX building blocks ---
fn d_ggx(n_dot_h: f32, alpha2: f32) -> f32 {
    let x = n_dot_h * n_dot_h * (alpha2 - 1.0) + 1.0;
    return alpha2 / (PI * x * x);
}

fn v_smith_ggx_correlated(n_dot_l: f32, n_dot_v: f32, alpha2: f32) -> f32 {
    // Height-correlated Smith visibility (Heitz 2014). Combines with
    // the Cook-Torrance /4*NdotL*NdotV denominator — so specular is
    // D * V * F directly (no further divide).
    let ggxv = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - alpha2) + alpha2);
    let ggxl = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - alpha2) + alpha2);
    return 0.5 / max(ggxv + ggxl, 1e-5);
}

fn f_schlick(v_dot_h: f32, f0: vec3<f32>) -> vec3<f32> {
    let fc = pow(clamp(1.0 - v_dot_h, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * fc;
}

// 16-tap Poisson PCF in one cascade (`layer`); each tap is a hardware 2x2
// comparison.
// The offsets are literal operands rather than a local array indexed by a loop
// counter: SPIR-V can't index a constant array with a runtime value, so such an
// array becomes function memory, which mobile GPUs (Adreno) keep in scratch
// memory (measured ~12 ms of a 73 ms main pass on a Pixel 4a).
fn pcf_poisson16(layer: i32, uv: vec2<f32>, tap_step: vec2<f32>, depth_ref: f32) -> f32 {
    var sum = 0.0;
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(-0.94201624, -0.39906216) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(0.94558609, -0.76890725) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(-0.09418410, -0.92938870) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(0.34495938, 0.29387760) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(-0.91588581, 0.45771432) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(-0.81544232, -0.87912464) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(-0.38277543, 0.27676845) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(0.97484398, 0.75648379) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(0.44323325, -0.97511554) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(0.53742981, -0.47373420) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(-0.26496911, -0.41893023) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(0.79197514, 0.19090188) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(-0.24188840, 0.99706507) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(-0.81409955, 0.91437590) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(0.19984126, 0.78641367) * tap_step, layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(0.14383161, -0.14100790) * tap_step, layer, depth_ref);
    return sum;
}

// 4 hardware 2x2 comparisons half a texel off the centre: together a 3x3-texel
// tent. The mobile filter (Unity URP's Low soft shadows), a quarter of the
// Poisson disc's taps.
fn pcf_tent4(layer: i32, uv: vec2<f32>, texel: vec2<f32>, depth_ref: f32) -> f32 {
    let h = 0.5 * texel;
    var sum = textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(-h.x, -h.y), layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(h.x, -h.y), layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(-h.x, h.y), layer, depth_ref);
    sum += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2<f32>(h.x, h.y), layer, depth_ref);
    return sum;
}

// The filter for a light with a size (lighting.light_color.w: the tangent of
// its angular diameter; the sun and the moon 0.00925). Eight depth reads find
// the mean depth of what stands between the receiver and the light; the
// shadow's penumbra is that distance times the tangent, and the 16 Poisson
// taps are spread over it (at least a texel, at most 16). The disc is turned
// by a hash of the receiver's place in the map, so neighbouring pixels do not
// share its 16 directions and no banding shows; the pattern is fixed to the
// world, so it does not boil.
//
// A cascade can be held on an earlier light direction (staggered cascades):
// the true direction then has a small slope across the map, `turn` (zero when
// the map is current). What a caster's shadow has moved since the map was
// drawn is its distance to the receiver times that slope, so the taps are
// taken there: the shadow moves with its light every frame, though the map is
// redrawn only now and then.
fn sample_cascade_penumbra(cascade: i32, shadow_uv: vec2<f32>, depth_ref: f32) -> f32 {
    let dims = vec2<f32>(textureDimensions(shadow_tex));
    let texel = 1.0 / dims;
    let vp = lighting.shadow_cascade_vps[cascade];
    let ndc_per_m = length(vec3<f32>(vp[0][2], vp[1][2], vp[2][2]));
    let uv_per_m = 0.5 * length(vec3<f32>(vp[0][0], vp[1][0], vp[2][0]));
    let l_true = normalize(lighting.light_dir.xyz);
    let turn_clip = vp * vec4<f32>(l_true, 0.0);
    let turn = vec2<f32>(turn_clip.x * 0.5, -turn_clip.y * 0.5);
    let k = lighting.light_color.w;
    let h = fract(sin(dot(floor(shadow_uv * dims), vec2<f32>(12.9898, 78.233))) * 43758.5453);
    let ang = h * 6.2831853;
    let rot = vec2<f32>(cos(ang), sin(ang));
    // the search reaches as far as the widest penumbra this map can hold
    let search = clamp(0.5 * k * (depth_ref / ndc_per_m) * uv_per_m * dims.x, 2.0, 12.0);
    let px_max = vec2<i32>(dims) - vec2<i32>(1);
    var sum = 0.0;
    var count = 0.0;
    for (var i = 0; i < 8; i = i + 1) {
        let fi = f32(i);
        // a spiral of eight (golden angle), turned by the hash
        let r = sqrt((fi + 0.5) / 8.0) * search;
        let a = fi * 2.3999632;
        let o = vec2<f32>(cos(a), sin(a)) * r;
        let ro = vec2<f32>(o.x * rot.x - o.y * rot.y, o.x * rot.y + o.y * rot.x);
        let px = clamp(vec2<i32>(shadow_uv * dims + ro), vec2<i32>(0), px_max);
        let d = textureLoad(shadow_tex, px, cascade, 0);
        if (d < depth_ref) {
            sum += d;
            count += 1.0;
        }
    }
    // (nothing over this receiver within the search: the plain one-texel filter)
    var uv = shadow_uv;
    var radius = 1.0;
    var ref_wide = depth_ref;
    if (count > 0.5) {
        let gap_m = max(depth_ref - sum / count, 0.0) / ndc_per_m;
        uv = shadow_uv + turn * gap_m;
        radius = clamp(0.5 * k * gap_m * uv_per_m * dims.x, 1.0, 16.0);
        // a wider disc reaches receiver texels further up a slope: a little more bias with it
        ref_wide = depth_ref - (radius - 1.0) * 0.6 * ndc_per_m / (uv_per_m * dims.x);
    }
    // Only a receiver in a penumbra needs the disc. Where the search found
    // nothing over it, or found a caster at every one of its eight places and
    // the disc lies inside the search, it is in plain light or in the umbra:
    // four taps of one texel give the same answer as sixteen (most of every
    // frame, by day and by night).
    if (count < 0.5 || (count > 7.5 && radius <= search * 0.9)) {
        return pcf_tent4(cascade, uv, texel, ref_wide) * 0.25;
    }
    let step_uv = texel * radius;
    let rx = vec2<f32>(rot.x, rot.y) * step_uv.x;
    let ry = vec2<f32>(-rot.y, rot.x) * step_uv.y;
    var lit = 0.0;
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * -0.94201624 + ry * -0.39906216, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * 0.94558609 + ry * -0.76890725, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * -0.09418410 + ry * -0.92938870, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * 0.34495938 + ry * 0.29387760, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * -0.91588581 + ry * 0.45771432, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * -0.81544232 + ry * -0.87912464, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * -0.38277543 + ry * 0.27676845, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * 0.97484398 + ry * 0.75648379, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * 0.44323325 + ry * -0.97511554, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * 0.53742981 + ry * -0.47373420, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * -0.26496911 + ry * -0.41893023, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * 0.79197514 + ry * 0.19090188, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * -0.24188840 + ry * 0.99706507, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * -0.81409955 + ry * 0.91437590, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * 0.19984126 + ry * 0.78641367, cascade, ref_wide);
    lit += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + rx * 0.14383161 + ry * -0.14100790, cascade, ref_wide);
    return lit / 16.0;
}

// Sample one cascade (the shadow texture's layer) with 16-tap Poisson PCF, or
// the 4-tap tent when dir_light_count.w selects it (set_shadow_filter_4tap).
fn sample_cascade_filtered(cascade: i32, shadow_uv: vec2<f32>, depth_ref: f32) -> f32 {
    let texel = 1.0 / vec2<f32>(textureDimensions(shadow_tex));
    if (BLOOM_DETAILED_SURFACE && cascade == 0 && lighting.weather.w > 0.0) {
        return pcf_poisson16(cascade, shadow_uv, texel * 4.0, depth_ref) / 16.0;
    }
    if (lighting.dir_light_count.w > 0.5) {
        return pcf_tent4(cascade, shadow_uv, texel, depth_ref) * 0.25;
    }
    // The light has a size (`set_sun_angular_diameter`): the penumbra filter.
    if (lighting.light_color.w > 0.0) {
        return sample_cascade_penumbra(cascade, shadow_uv, depth_ref);
    }
    // Tighter PCF radius (1.0 vs. prior 2.0). Softer was safer against
    // shadow acne / swim but produced a ~4-texel penumbra on every
    // shadow — for outdoor sun at this map resolution that translates
    // to 2-3m of fuzz, which reads as 'painted' rather than 'cast'.
    // The sun's real angular size gives a ~1m penumbra at typical
    // scene distances; r=1.0 roughly matches that.
    let radius = 1.0;
    return pcf_poisson16(cascade, shadow_uv, texel * radius, depth_ref) / 16.0;
}

// Cascaded shadow map sampling. Determines which cascade the fragment
// belongs to based on its view-space depth, projects through that
// cascade's VP, and performs PCF. In the band before a cascade's far split,
// each pixel takes the next cascade with a probability rising toward the
// split (a 4x4 ordered dither at `frag_xy`, which TAA averages): a smooth
// transition with one lookup per pixel. Sampling both cascades and blending
// put a second copy of the filter in the scene shader, whose register cost
// was 12 ms of a 43 ms main pass on a mobile GPU (Pixel 4a).
fn sample_shadow(world_pos: vec3<f32>, geo_n: vec3<f32>, frag_xy: vec2<f32>) -> f32 {
    // shadows disabled → fully lit. dir_light_count.y carries the enabled
    // flag (splits.w is the TSR mip-LOD bias — do NOT gate on it); without
    // this gate the projection below runs through identity/stale cascade
    // VPs and the garbage NDC reads as 'occluded', so turning shadows OFF
    // used to DARKEN ambient instead of removing shadows.
    if (lighting.dir_light_count.y < 0.5) {
        return 1.0;
    }
    // Match the positive view depth used to fit the camera-frustum slices.
    // Spherical distance can select an undersized cascade for side receivers.
    let view_pos = lighting.shadow_view_matrix * vec4<f32>(world_pos, 1.0);
    let view_depth = max(-view_pos.z, 0.0);

    var cascade = 2;
    if (view_depth <= lighting.shadow_cascade_splits.x) {
        cascade = 0;
    } else if (view_depth <= lighting.shadow_cascade_splits.y) {
        cascade = 1;
    }

    // Push the receiver off its surface by ~1.5 shadow texels. The fixed
    // depth bias is smaller than the per-texel depth slope of steep
    // receivers, so sun-facing walls otherwise self-shadow uniformly
    // (measured 68 vs 127 luma on the shooter's stone house). This offset
    // sidesteps that slope;
    // the offset is texel-proportional (≈2 cm near, ≈23 cm at cascade 2),
    // far below visible peter-panning at each cascade's viewing distance.
    // The cascade fit radius ≈ its split distance (compute_cascade_vps
    // fits a camera-centred sphere), so texel ≈ 2·split / map_dim.
    let map_dim = f32(textureDimensions(shadow_tex).x);
    var fit_r = lighting.shadow_cascade_splits.z;
    if (cascade == 0) {
        fit_r = lighting.shadow_cascade_splits.x;
    } else if (cascade == 1) {
        fit_r = lighting.shadow_cascade_splits.y;
    }

    // A cascade transition must compare both maps at ONE receiver position.
    // The former path offset the current sample by this cascade's texel size
    // and the next sample by the next cascade's much coarser texel size. That
    // produced two displaced shadow edges; their 10% blend band was a broad
    // dark/light stroke that followed the camera across otherwise static
    // streets and walls. Smooth the receiver offset across the blend region,
    // then reuse that position for both depth comparisons. At either end it
    // exactly matches the owning cascade, so crossing a split is continuous.
    var offset_split_near = 0.0;
    var offset_split_far = lighting.shadow_cascade_splits.x;
    if (cascade == 1) {
        offset_split_near = lighting.shadow_cascade_splits.x;
        offset_split_far = lighting.shadow_cascade_splits.y;
    } else if (cascade == 2) {
        offset_split_near = lighting.shadow_cascade_splits.y;
        offset_split_far = lighting.shadow_cascade_splits.z;
    }
    let offset_blend_zone = (offset_split_far - offset_split_near) * 0.1;
    let offset_dist_to_edge = offset_split_far - view_depth;
    if (cascade < 2 && offset_dist_to_edge < offset_blend_zone) {
        var next_fit_r = lighting.shadow_cascade_splits.z;
        if (cascade == 0) {
            next_fit_r = lighting.shadow_cascade_splits.y;
        }
        let toward_next = clamp(1.0 - offset_dist_to_edge / offset_blend_zone, 0.0, 1.0);
        fit_r = mix(fit_r, next_fit_r, toward_next);
    }
    var recv_pos = world_pos + geo_n * (2.0 * fit_r / map_dim) * 1.5;

    // The transition band: `recv_pos` was sized for it above, so both
    // cascades see the same receiver. Keep this cascade where the next one
    // doesn't cover the receiver.
    if (cascade < 2 && offset_dist_to_edge < offset_blend_zone) {
        let keep = offset_dist_to_edge / offset_blend_zone;
        if (bayer4(u32(frag_xy.x), u32(frag_xy.y)) > keep) {
            let next_clip = lighting.shadow_cascade_vps[cascade + 1] * vec4<f32>(recv_pos, 1.0);
            let next_ndc = next_clip.xyz / next_clip.w;
            if (all(abs(next_ndc.xy) <= vec2<f32>(1.0)) && next_ndc.z >= 0.0 && next_ndc.z <= 1.0) {
                cascade = cascade + 1;
            }
        }
    }

    // Project through the selected cascade's VP. A retained translation-slack
    // fit can put a receiver (especially after its normal offset) just outside
    // the selected cascade even though the next, wider cascade covers it. The
    // old path returned fully lit here, cutting view-dependent holes into an
    // otherwise continuous shadow as the camera moved or turned. Fall through
    // to the next valid cascade; the normal in-fit path still performs exactly
    // one depth sample.
    var light_clip = lighting.shadow_cascade_vps[cascade] * vec4<f32>(recv_pos, 1.0);
    var light_ndc = light_clip.xyz / light_clip.w;
    for (var handoff = 0; handoff < 2; handoff = handoff + 1) {
        let outside = light_ndc.x < -1.0 || light_ndc.x > 1.0 ||
            light_ndc.y < -1.0 || light_ndc.y > 1.0 ||
            light_ndc.z < 0.0 || light_ndc.z > 1.0;
        if (!outside) {
            break;
        }
        if (cascade >= 2) {
            return 1.0;
        }
        cascade = cascade + 1;
        fit_r = lighting.shadow_cascade_splits.z;
        if (cascade == 1) {
            fit_r = lighting.shadow_cascade_splits.y;
        }
        recv_pos = world_pos + geo_n * (2.0 * fit_r / map_dim) * 1.5;
        light_clip = lighting.shadow_cascade_vps[cascade] * vec4<f32>(recv_pos, 1.0);
        light_ndc = light_clip.xyz / light_clip.w;
    }
    if (light_ndc.x < -1.0 || light_ndc.x > 1.0 ||
        light_ndc.y < -1.0 || light_ndc.y > 1.0 ||
        light_ndc.z < 0.0 || light_ndc.z > 1.0) {
        return 1.0;
    }
    let shadow_uv = vec2<f32>(light_ndc.x * 0.5 + 0.5, 1.0 - (light_ndc.y * 0.5 + 0.5));
    // Receiver bias: one shadow texel of world distance along the light axis, turned into
    // NDC depth through the cascade's own projection (the z row of an ortho VP is
    // 1 / its depth range). It used to be a constant 0.001 in NDC, which is a distance
    // that grows with the pancake volume: a 600 m ground plane in the scene bounds
    // stretched it to half a metre, so a caster within that of a receiver stopped
    // counting. Decks and thin hulls then let the shadows of whatever stood on them
    // through to their far side, and every contact shadow floated off its base.
    let vp_c = lighting.shadow_cascade_vps[cascade];
    let ndc_per_m = length(vec3<f32>(vp_c[0][2], vp_c[1][2], vp_c[2][2]));
    let bias = (2.0 * fit_r / map_dim) * ndc_per_m;
    let depth_ref = light_ndc.z - bias;
    return sample_cascade(cascade, shadow_uv, depth_ref);
}

// Evaluate a single directional light's PBR contribution. Returns
// linear-space radiance. `l_dir` points *from surface to light*,
// `intensity` scales the light color.
fn shade_pbr(
    n: vec3<f32>,
    v: vec3<f32>,
    l_dir: vec3<f32>,
    light_color: vec3<f32>,
    intensity: f32,
    base_color: vec3<f32>,
    metallic: f32,
    roughness: f32,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l_dir), 0.0);
    if (n_dot_l <= 0.0 || intensity <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-4);
    // `normalize(0)` is NaN. At grazing-back angles (view roughly
    // anti-parallel to the light direction on a near-flat surface)
    // l + v can reach a vector indistinguishable from zero in f32,
    // and a single NaN here survives the rest of the BRDF +
    // tonemap chain as a pink speck. Skip the specular lobe when
    // the half-vector is degenerate — diffuse still contributes.
    let h_raw = l_dir + v;
    let h_len2 = dot(h_raw, h_raw);
    if (h_len2 <= 1e-12) {
        let kd0 = (vec3<f32>(1.0) - mix(vec3<f32>(0.04), base_color, metallic)) * (1.0 - metallic);
        return kd0 * base_color / PI * light_color * intensity * n_dot_l;
    }
    let h = h_raw * inverseSqrt(h_len2);
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);
    let v_dot_h = clamp(dot(v, h), 0.0, 1.0);

    let alpha = max(roughness * roughness, 0.001);
    let alpha2 = alpha * alpha;

    let f0 = mix(vec3<f32>(0.04), base_color, metallic);
    let f = f_schlick(v_dot_h, f0);
    let d = d_ggx(n_dot_h, alpha2);
    let vis = v_smith_ggx_correlated(n_dot_l, n_dot_v, alpha2);

    let specular_raw = d * vis * f;

    // Preserve the authored direct Fresnel response. Keep only a high soft
    // safety knee for pathological sub-pixel peaks: the previous 0.3 knee
    // compressed ordinary highlights as well as outliers, flattening smooth
    // paint and metal into broad, cartoon-like bands before the display
    // tonemapper ever saw them. Normal-variance filtering supplies the real
    // spatial integration; this bound is deliberately far above normal scene
    // radiance and is not an artistic response curve.
    let direct_luma = dot(specular_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
    let direct_cap = 1.0 / (1.0 + direct_luma / 4.0);
    let specular = specular_raw * direct_cap;

    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diffuse = kd * base_color / PI;

    return (diffuse + specular) * light_color * intensity * n_dot_l;
}

// Evaluate the legacy KHR_materials_pbrSpecularGlossiness workflow without
// squeezing its independent diffuse and specular colours through the
// metallic-roughness parameterization.  That conversion is necessarily
// lossy: a painted dielectric with an authored F0 above 0.04 is interpreted
// as partly metallic, tinting its reflection with the diffuse colour and
// suppressing the diffuse lobe.  Bistro's blue scooter is the canonical
// failure case.  Keeping the authored F0 here preserves both lobes while
// sharing the established GGX distribution, visibility, energy bound, and
// roughness policy with the ordinary material path.
// Direct GGX for a surface given as a diffuse colour and an F0: both the
// specular/glossiness workflow (authored) and metallic/roughness (diffuse =
// base * (1 - metallic), F0 = mix(0.04, base, metallic), exactly shade_pbr)
// light through this one function, so the scene shader inlines one BRDF per
// light instead of one per workflow (the second copy was 8 ms of a 38 ms
// main pass on a mobile GPU, Pixel 4a). shade_pbr stays the metallic form
// the layered-material variant is derived from.
// Unshadowed spot lights (renderer add_spot_light), summed after the point
// lights by every scene-shading variant: the point lights' (1 - d/r)^2 fall-off
// times a smooth edge from the inner cone to the outer one.
fn shade_spot_lights(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    diffuse_color: vec3<f32>,
    authored_f0: vec3<f32>,
    roughness: f32,
) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    let count = min(u32(lighting.spot_light_count.x), 32u);
    for (var i = 0u; i < count; i++) {
        let sl = lighting.spot_lights[i];
        let to_light = sl.position.xyz - world_pos;
        let dist = length(to_light);
        let range = sl.position.w;
        if (dist < range && dist > 0.0) {
            let l = to_light / dist;
            var cone = smoothstep(sl.direction.w, sl.cone.x, dot(-l, sl.direction.xyz));
            if (sl.cone.y > 0.0) {
                cone *= smoothstep(0.0, sl.cone.y, dist);
            }
            if (sl.cone.w > 0.5) {
                // the axis's own "up": world up with the axis taken out (a level axis: world up)
                let axis = sl.direction.xyz;
                let up_raw = vec3<f32>(0.0, 1.0, 0.0) - axis * axis.y;
                let up_len = length(up_raw);
                if (up_len > 1e-3) {
                    let above = dot(-l, up_raw / up_len);
                    cone *= 1.0 - smoothstep(sl.cone.z - 0.012, sl.cone.z + 0.012, above);
                }
            }
            if (cone > 0.0) {
                let atten = 1.0 - (dist / range);
                // (arguments on their own line: the layered variant rewrites the direct-light calls by their text)
                sum += shade_pbr_f0(
                    n, v, l, sl.color.rgb, sl.color.w * atten * atten * cone,
                                    diffuse_color, authored_f0, roughness);
            }
        }
    }
    return sum;
}

fn shade_pbr_f0(
    n: vec3<f32>,
    v: vec3<f32>,
    l_dir: vec3<f32>,
    light_color: vec3<f32>,
    intensity: f32,
    diffuse_color: vec3<f32>,
    authored_f0: vec3<f32>,
    roughness: f32,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l_dir), 0.0);
    var transmission = vec3<f32>(0.0);
    if (BLOOM_DETAILED_SURFACE && strand_strength == 2.0) {
        let backlight = max(dot(-l_dir, v), 0.0);
        let grazing = 1.0 - clamp(abs(dot(n, v)), 0.0, 1.0);
        transmission = (0.012 + 0.16 * sqrt(diffuse_color)) * backlight * backlight * grazing;
    }
    if (n_dot_l <= 0.0 || intensity <= 0.0) {
        // (a leaf: the light from its far side, through it)
        transmission += leaf_through * diffuse_color / PI * max(-dot(n, l_dir), 0.0);
        return transmission * light_color * max(intensity, 0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-4);
    let h_raw = l_dir + v;
    let h_len2 = dot(h_raw, h_raw);
    if (h_len2 <= 1e-12) {
        let kd0 = vec3<f32>(1.0) - authored_f0;
        return (kd0 * diffuse_color / PI * (n_dot_l * micro_shadow(n_dot_l)) + transmission) * light_color * intensity;
    }
    let h = h_raw * inverseSqrt(h_len2);
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);
    let v_dot_h = clamp(dot(v, h), 0.0, 1.0);
    let alpha = max(roughness * roughness, 0.001);
    let alpha2 = alpha * alpha;
    let f = f_schlick(v_dot_h, authored_f0);
    let d = d_ggx(n_dot_h, alpha2);
    let vis = v_smith_ggx_correlated(n_dot_l, n_dot_v, alpha2);
    let specular_raw = d * vis * f;
    let direct_luma = dot(specular_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
    let direct_cap = 1.0 / (1.0 + direct_luma / 4.0);
    var specular = specular_raw * direct_cap;
    if (eye_strength > 0.0) {
        let nh = max(dot(cornea_normal,h),0.0);
        // A narrow tear-film core inside a softer finite-source reflection.
        let wet_film = select(0.17+0.83*iris_mask, 0.7, eye_strength < 0.75);
        let glint = wet_film*(1.9*pow(nh,780.0) + 0.075*pow(nh,100.0));
        specular = mix(specular, vec3<f32>(glint), 0.68*eye_strength);
    }
    if (BLOOM_DETAILED_SURFACE && strand_strength == 2.0) {
        // Individual ribbons already resolve the shape of the highlight. A weak
        // achromatic surface lobe and wider pigmented lobe follow their UV flow.
        let along = dot(strand_flow, h);
        let primary = clamp(along + 0.10 * n_dot_h, -1.0, 1.0);
        let secondary = clamp(along - 0.22 * n_dot_h, -1.0, 1.0);
        specular = vec3<f32>(0.006) * pow(1.0-primary*primary, 28.0)
                 + 0.033 * sqrt(diffuse_color) * pow(1.0-secondary*secondary, 9.0);
    } else if (strand_strength > 0.0) {
        let th = clamp(dot(strand_flow, h) + 0.12*n_dot_h, -1.0, 1.0);
        let longitude = pow(max(1.0-th*th, 0.0), 18.0);
        specular = mix(specular, (vec3<f32>(0.046) + 0.11*sqrt(diffuse_color))*longitude, strand_strength);
    } else if (strand_strength < 0.0) {
        specular += -strand_strength * sqrt(diffuse_color) * pow(1.0-n_dot_v, 2.0) * 0.32;
    }
    let diffuse = diffuse_keep(f, authored_f0, n_dot_l, roughness) * diffuse_color / PI;
    return ((diffuse + specular) * (n_dot_l * micro_shadow(n_dot_l)) + transmission) * light_color * intensity;
}

struct SceneOut {
    @location(0) color: vec4<f32>,
    @location(1) material: vec2<f32>,
    @location(2) velocity: vec2<f32>,
    /// Diffuse albedo (gamma-encoded base color). Used by post-passes
    /// (SSGI, SSR) to modulate bounce light correctly — indirect
    /// diffuse arriving at a surface is albedo × irradiance, not raw
    /// radiance. Rgba8Unorm is enough precision here.
    @location(3) albedo: vec4<f32>,
};

// A cut-out card seen nearly edge on squeezes its whole picture into a few pixel rows: a crown
// built of leaf cards then shows streaks wherever a card happens to stand along the view. Such a
// card contributes nothing but the streak, so it is thinned out (a dithered discard that the
// temporal filter resolves) as it turns edge on, between the two facings in frame_misc.y / .z
// (|cos| of the angle between the card's true plane normal and the view; 0 / 0 = off, the
// default). The plane normal comes from screen derivatives: authored foliage normals are bent
// on purpose and say nothing about the card's plane. Used identically by the depth prepass and
// the main pass, which must agree on every pixel.
fn cutout_edge_on(world_pos: vec3<f32>, frag: vec2<f32>) -> bool {
    let hi = lighting.frame_misc.z;
    if (hi <= 0.0) { return false; }
    let g = cross(dpdx(world_pos), dpdy(world_pos));
    let gl = length(g);
    if (gl <= 0.0) { return false; }
    let v = normalize(lighting.camera_pos.xyz - world_pos);
    let facing = abs(dot(g / gl, v));
    let n = fract(52.9829189 * fract(dot(floor(frag), vec2<f32>(0.06711056, 0.00583715))));
    return facing < mix(lighting.frame_misc.y, hi, n);
}

// A cross-fade between two levels of detail of the same thing: the level coming in
// draws the pixels whose noise is at or above its `d` (d falls from 1 to 0), the level
// going out those below `1 + d` (d falls from 0 to -1): with d_out = d_in - 1 the two
// draw complementary pixels, so the pair is never a hole and never doubled. The noise
// (interleaved gradient noise) moves every frame, which the temporal filter resolves
// into a blend. Used identically by the depth prepass and the main pass.
fn dissolved(d: vec2<f32>, frag: vec2<f32>) -> bool {
    if (all(d == vec2<f32>(0.0))) { return false; }
    // Frames, not wind time: a paused game's dissolve keeps turning over for TAA.
    let frame = lighting.spot_light_count.w;
    let p = floor(frag) + 5.588238 * frame;
    let n = fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
    let incoming = vec2<f32>(n) < d;
    let outgoing = vec2<f32>(n) >= vec2<f32>(1.0) + d;
    return any(select(incoming, outgoing, d < vec2<f32>(0.0)));
}

// The prepass for a mesh with no alpha cutout. It has no work to do, and it
// must be a SEPARATE entry point from the one below: a fragment stage that can
// `discard` switches off hidden-surface removal on tile-based GPUs and early
// depth writes on the rest, for every draw using it, cutout or not. Solid
// geometry drawn with this one costs rasterisation only. (It sits above
// fs_depth_prepass because the visibility-buffer variant splices that
// function by the text that follows it.)
@fragment
fn fs_depth_prepass_opaque(in: VertexOutputScene) {
}

// EN-044 — depth prepass. Same vertex stage as the main pass (so the foliage wind
// displaces identically and the depths match), and a fragment stage that does
// nothing but honour the alpha cutout.
//
// WHY THIS EARNS ITS PASS. The scene fragment shader can `discard` (alpha-cutout
// foliage), and a shader that may discard cannot early-Z *write* — the GPU has to
// run the whole thing before it knows if the pixel survives. So every leaf card in
// an 88-tree forest shaded the full 5-target MRT, several layers deep, and threw
// most of it away. Priming depth first lets the main pass early-Z *reject* those
// fragments before the shader ever runs.
@fragment
fn fs_depth_prepass(in: VertexOutputScene) {
    if (dissolved(in.dissolve, in.clip_position.xy)) { discard; }
    let base_uv = material_uv(
        in.uv, material.uv_transforms[0], material.uv_transforms[1],
    );
    let alpha_cutoff = material.metal_rough.w;
    if (alpha_cutoff > 0.0) {
        let lod_bias = lighting.shadow_cascade_splits.w;
        var survives = true;
        if (BLOOM_DETAILED_SURFACE && lighting.weather.z > 0.5) {
            let mask_lod = mask_texture_lod(base_uv, textureDimensions(base_color_tex), lod_bias);
            let coverage = textureSampleLevel(base_color_tex, base_color_samp, base_uv, mask_lod).a * in.color.a;
            survives = footprint_survives(base_uv, textureDimensions(base_color_tex), coverage, alpha_cutoff, mask_lod, material.emissive.w > 0.5);
        } else if (material.emissive.w > 0.5) {
            let mask_lod = mask_texture_lod(
                base_uv,
                textureDimensions(base_color_tex),
                lod_bias,
            );
            if (mask_lod <= 0.5) {
                let authored_alpha =
                    textureSampleLevel(base_color_tex, base_color_samp, base_uv, 0.0).a *
                    in.color.a;
                survives = authored_alpha >= alpha_cutoff;
            } else if (mask_lod >= 1.0) {
                let coverage =
                    textureSampleLevel(base_color_tex, base_color_samp, base_uv, mask_lod).a;
                survives = coverage >= mask_coverage_threshold(
                    base_uv,
                    textureDimensions(base_color_tex),
                    mask_lod,
                );
            } else {
                let authored_alpha =
                    textureSampleLevel(base_color_tex, base_color_samp, base_uv, 0.0).a *
                    in.color.a;
                let coverage =
                    textureSampleLevel(base_color_tex, base_color_samp, base_uv, 1.0).a;
                survives = mask_coverage_survives(
                    authored_alpha,
                    coverage,
                    alpha_cutoff,
                    mask_lod,
                    base_uv,
                    textureDimensions(base_color_tex),
                );
            }
        } else {
            let raw_alpha =
                textureSampleBias(base_color_tex, base_color_samp, base_uv, lod_bias).a *
                in.color.a;
            survives = raw_alpha >= alpha_cutoff;
        }
        if (cutout_edge_on(in.world_pos, in.clip_position.xy)) { survives = false; }
        if (!survives) { discard; }
    }
}

fn shade_main_scene(in: VertexOutputScene, front_facing: bool) -> SceneOut {
    var n = normalize(in.normal);
    set_strand_flow(in.world_pos, in.uv, n, in.tangent, material.uv_transforms[0].w);
    let optical_uv = eye_uv(in.uv, in, material.uv_transforms[1].w);
    let base_uv = material_uv(
        optical_uv, material.uv_transforms[0], material.uv_transforms[1],
    );
    let normal_uv = material_uv(
        in.uv, material.uv_transforms[2], material.uv_transforms[3],
    );
    let mr_uv = material_uv(
        in.uv, material.uv_transforms[4], material.uv_transforms[5],
    );
    let emissive_uv = material_uv(
        in.uv, material.uv_transforms[6], material.uv_transforms[7],
    );
    let occlusion_uv = material_uv(
        in.uv, material.uv_transforms[8], material.uv_transforms[9],
    );
    // Keep the interpolated geometric normal separate from the normal-mapped
    // shading normal.  The texture path already contributes both Toksvig
    // shortening and LEADR-style baked mip variance below; differentiating
    // the mapped normal as well counted that same texture variation a second
    // time.  On compact glossy props (Bistro's painted scooter is the
    // clearest case) the duplicate variance widened a 0.05 paint lobe toward
    // matte and removed the environment response that gives the surface its
    // shape.  Screen-space specular AA still integrates actual geometric
    // curvature through this retained normal.
    let geometric_n = n;

    // --- Normal mapping (tangent-space) ---
    // LEADR-lite normal map sample. The texture uploader bakes
    // per-mip normal-direction variance into the alpha channel
    // (see register_texture_kind). RGB holds the vector-averaged
    // unit normal at each mip, so sampling any LOD gives a proper
    // direction for shading; the alpha contains the accumulated
    // (1 - |avg|²) disagreement across the footprint. The shader
    // uses that alpha as an additional σ² term added to GGX α²,
    // widening the lobe by exactly enough to integrate over sub-
    // pixel normal variance before it hits the BRDF as sparkle.
    //
    // Sample one quarter level toward the next coarser mip. The baked LEADR variance
    // already integrates the normal disagreement at the hardware-selected
    // footprint, so a full +1 mip erased stable authored microdetail at native
    // resolution (most visibly on Bistro's painted bottles and scooter). The
    // quarter-mip guard retains extra grazing-angle stability without collapsing
    // an entire level of normal response.
    // shadow_cascade_splits.w carries the global LOD bias (-1 when
    // TSR is on, 0 otherwise) — added so half-res rendering still
    // reads texture detail one mip finer than hardware would pick.
    let lod_bias = lighting.shadow_cascade_splits.w;
    let nm_sample4 = textureSampleBias(normal_tex, normal_samp, normal_uv, 0.25 + lod_bias);
    let nm_raw = (nm_sample4.xyz * 2.0 - 1.0) * vec3<f32>(
        material.uv_transforms[2].w,
        material.uv_transforms[3].w,
        1.0,
    );
    let baked_variance = nm_sample4.w;
    let toksvig_len2 = clamp(dot(nm_raw, nm_raw), 0.01, 1.0);
    let nm_sample = nm_raw * inverseSqrt(toksvig_len2);
    // Derivatives for the no-tangent TBN fallback, taken here in uniform
    // control flow (inside the branch below they would fail WGSL uniformity
    // analysis on WebGPU).
    let tbn_dp1 = dpdx(in.world_pos);
    let tbn_dp2 = dpdy(in.world_pos);
    let tbn_duv1 = dpdx(normal_uv);
    let tbn_duv2 = dpdy(normal_uv);
    let tlen2 = dot(in.tangent.xyz, in.tangent.xyz);
    if (tlen2 > 0.0001) {
        let t = normalize(in.tangent.xyz);
        let t_ortho = normalize(t - n * dot(n, t));
        let b = cross(n, t_ortho) * in.tangent.w;
        n = normalize(t_ortho * nm_sample.x + b * nm_sample.y + n * nm_sample.z);
    } else {
        let tbn = compute_tbn(tbn_dp1, tbn_dp2, tbn_duv1, tbn_duv2, n);
        n = normalize(tbn * nm_sample);
    }

    // --- Material sampling ---
    // Base color & emissive textures in glTF are encoded as sRGB, but
    // the bloom texture registrar creates them as Rgba8Unorm (no
    // hardware decode). We decode manually via the 2.2 approximation —
    // matches bloom-reference's convention so the PBR lighting math
    // operates in linear space throughout.
    let base_tex = textureSampleBias(base_color_tex, base_color_samp, base_uv, lod_bias);
    // Vertex color carries the glTF baseColorFactor (linear per spec)
    // when no per-vertex COLOR_0 stream exists, or the linear color
    // attribute when it does. Do NOT srgb-decode it — that gave
    // correct output only in the boundary case where baseColorFactor
    // was (1,1,1,1), and silently darkened every legitimate tint
    // (Bistro's spec-gloss diffuse factors land in the 0.5–0.9 range
    // where the double-conversion is visibly off).
    var base_color = srgb_to_linear_v(base_tex.rgb) * in.color.rgb * eye_tissue(optical_uv,eye_strength);
    let authored_alpha = base_tex.a * in.color.a;
    let base_alpha = authored_alpha + max(0.0,-eye_strength)*authored_alpha*(1.0-authored_alpha);

    // glTF alpha mode tag: MASK carries its positive authored cutoff,
    // OPAQUE is zero, and BLEND is negative. Only MASK discards here;
    // BLEND is routed through the sorted forward translucent pipeline.
    let alpha_cutoff = material.metal_rough.w;
    //PREPASS_STRIP_BEGIN — SH-055: removed in the prepassed-pipeline variant.
    // The prepassed main pass Equal-tests against prepass-exact depth, so a
    // would-be-discarded pixel fails the depth test anyway; keeping `discard`
    // in the shader disables Adreno LRZ/early-Z for the whole draw and made
    // the canopy overdraw shade the full lighting shader per layer (~250 ms
    // per frame on an Adreno 618). See mod.rs scene_shader_prepassed.
    if (alpha_cutoff > 0.0) {
        var survives = base_alpha >= alpha_cutoff;
        if (BLOOM_DETAILED_SURFACE && lighting.weather.z > 0.5) {
            let mask_lod = mask_texture_lod(base_uv, textureDimensions(base_color_tex), lod_bias);
            let coverage = textureSampleLevel(base_color_tex, base_color_samp, base_uv, mask_lod).a * in.color.a;
            survives = footprint_survives(base_uv, textureDimensions(base_color_tex), coverage, alpha_cutoff, mask_lod, material.emissive.w > 0.5);
        } else if (material.emissive.w > 0.5) {
            let mask_lod = mask_texture_lod(
                base_uv,
                textureDimensions(base_color_tex),
                lod_bias,
            );
            if (mask_lod <= 0.5) {
                let authored_alpha =
                    textureSampleLevel(base_color_tex, base_color_samp, base_uv, 0.0).a *
                    in.color.a;
                survives = authored_alpha >= alpha_cutoff;
            } else if (mask_lod >= 1.0) {
                let coverage =
                    textureSampleLevel(base_color_tex, base_color_samp, base_uv, mask_lod).a;
                survives = coverage >= mask_coverage_threshold(
                    base_uv,
                    textureDimensions(base_color_tex),
                    mask_lod,
                );
            } else {
                let authored_alpha =
                    textureSampleLevel(base_color_tex, base_color_samp, base_uv, 0.0).a *
                    in.color.a;
                let coverage =
                    textureSampleLevel(base_color_tex, base_color_samp, base_uv, 1.0).a;
                survives = mask_coverage_survives(
                    authored_alpha,
                    coverage,
                    alpha_cutoff,
                    mask_lod,
                    base_uv,
                    textureDimensions(base_color_tex),
                );
            }
        }
        if (cutout_edge_on(in.world_pos, in.clip_position.xy)) { survives = false; }
        if (!survives) { discard; }
    }
    if (dissolved(in.dissolve, in.clip_position.xy)) { discard; }
    //PREPASS_STRIP_END

    // Two-sided foliage normal. Alpha-cutout cards (leaves, grass blades)
    // are seen from both sides, but the geometric normal only faces one
    // way — the back side otherwise shades with N pointing away from the
    // sun AND from the sky irradiance, which is why grass tufts rendered
    // as solid black cards from one side. Flip the shading normal toward
    // the viewer for cutout materials only; opaque geometry is untouched.
    if (alpha_cutoff > 0.0 && dot(n, lighting.camera_pos.xyz - in.world_pos) < 0.0) {
        n = -n;
    }
    if (alpha_cutoff < 0.0 && !front_facing) {
        n = -n;
    }

    // glTF metallicRoughnessTexture: G=roughness, B=metallic (linear).
    // KHR specularGlossinessTexture: RGB=specular (sRGB), A=glossiness
    // (linear). `metal_rough.z` selects the workflow so both imported
    // material models share this existing texture binding and sample.
    // When the material has no material-response texture (workflow 0), the
    // binding falls back to an arbitrary scene texture (whatever lives
    // at index 0) — multiplying its random R/G/B into our factors
    // produces incorrect material values. Use the factors directly in
    // that case.
    let mr_tex_sample = textureSample(mr_tex, mr_samp, mr_uv);
    mr_sheet_thickness = mr_tex_sample.r;
    let yarn = costume_weave(in.uv, in.tangent, n, mr_tex_sample.r, material.uv_transforms[0].w);
    n = yarn.xyz;
    let has_mr = material.metal_rough.z > 0.5 && material.metal_rough.z < 1.5;
    let has_spec_gloss = material.metal_rough.z > 1.5;
    var roughness_raw = select(
        clamp(material.metal_rough.y, 0.045, 1.0),
        clamp(mr_tex_sample.g * material.metal_rough.y, 0.045, 1.0),
        has_mr,
    );
    // Dielectric roughness floor. Real-world stone, wood, plaster etc.
    // rarely get below ~0.15; when FBX2glTF or similar exporters drop
    // them to 0.05, we get a mirror-like highlight strip on marble
    // columns that Cycles doesn't produce (Sponza column was the tell).
    // Metals keep the original low floor so chrome / gold stay sharp.
    var metallic_raw = select(
        clamp(material.metal_rough.x, 0.0, 1.0),
        clamp(mr_tex_sample.b * material.metal_rough.x, 0.0, 1.0),
        has_mr,
    );
    var authored_specular = vec3<f32>(0.04);
    var ssr_base_color = base_color;
    if (has_spec_gloss) {
        authored_specular = srgb_to_linear_v(mr_tex_sample.rgb) *
            material.spec_gloss.rgb;
        // Retain the old conversion only for the compact metallic/roughness
        // and albedo buffers consumed by screen-space effects. Main-scene
        // direct and environment lighting below use the authored diffuse and
        // F0 independently, avoiding the false-metal appearance.
        let converted = specgloss_to_metalrough_pixel(base_color, authored_specular);
        ssr_base_color = converted.rgb;
        metallic_raw = converted.a;
        roughness_raw = clamp(
            1.0 - mr_tex_sample.a * material.spec_gloss.a,
            0.045,
            1.0,
        );
    }
    let metallic = metallic_raw;
    // Preserve genuinely smooth authored spec-gloss surfaces. The standard
    // MR path retains Bloom's conservative dielectric floor; specular AA
    // below still controls highlight shimmer for this exact workflow.
    let dielectric_floor = select(0.15, 0.045, has_spec_gloss);
    var roughness = max(roughness_raw + yarn.w,
                        dielectric_floor * (1.0 - metallic));
    // Weather wetness (set_weather). Water in the pores of a rough surface
    // darkens it; a film on top makes it shine. Surfaces facing the sky take
    // the most, walls somewhat less, undersides little. Metals do not soak.
    let wetness = clamp(lighting.weather.y, 0.0, 1.0);
    if (wetness > 0.0) {
        let exposure = mix(0.35, 1.0, clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
        let wet = wetness * exposure;
        let porosity = clamp((roughness - 0.25) / 0.5, 0.0, 1.0) * (1.0 - metallic);
        let darkening = mix(1.0, 0.58, wet * porosity);
        base_color = base_color * darkening;
        // The albedo the screen-space passes read is the wet colour too.
        ssr_base_color = ssr_base_color * darkening;
        roughness = mix(roughness, min(roughness, 0.10), wet * 0.85);
    }
    // What the lights see of either workflow: a diffuse colour and an F0
    // (see shade_pbr_f0).
    let light_diffuse = select(base_color * (1.0 - metallic), base_color, has_spec_gloss);
    let light_f0 = select(
        mix(vec3<f32>(0.04), base_color, metallic),
        authored_specular,
        has_spec_gloss,
    );

    // Specular antialiasing. Two sources of variance are folded into
    // GGX α² as additive corrections:
    //
    //   1. Toksvig (Kaplanyan 2016) — texture-level normal variance.
    //      The bilinearly-filtered+mipmapped normal map sample has
    //      length < 1 wherever adjacent normals disagree. σ² =
    //      (1 − r²)/r² is the Lambert-averaged normal variance,
    //      added directly to α² to widen the GGX lobe by exactly
    //      enough to integrate over the detail we can't resolve.
    //
    //   2. Screen-space kernel (Karis 2013) — geometry-level variance
    //      from per-pixel normal derivatives. Smaller cap than the
    //      pre-Toksvig version because Toksvig already handles the
    //      texture case; this term now only covers sharp geometric
    //      edges and tessellation that Toksvig can't see.
    // Toksvig formula from the hardware-bilinear/aniso vector-length
    // shortening, PLUS the per-mip variance baked into alpha during
    // normal-map upload. The baked term is the clean directional-
    // variance estimate; Toksvig adds whatever extra shortening the
    // sampler's bilinear blend produces on top.
    let sigma2_toksvig = (1.0 - toksvig_len2) / toksvig_len2;
    let sigma2_baked = baked_variance / max(1.0 - baked_variance, 0.001);
    let sigma2 = sigma2_toksvig + sigma2_baked;
    var alpha2 = roughness * roughness + sigma2;
    let nm_dx = dpdx(geometric_n);
    let nm_dy = dpdy(geometric_n);
    let curvature_sq = dot(nm_dx, nm_dx) + dot(nm_dy, nm_dy);
    // Kaplanyan 2016 screen-space kernel. The aggressive coefficient/cap
    // integrates unresolved geometric curvature. Texture-space variation is
    // already represented by the two terms above and must not enter here a
    // second time.
    let kernel_alpha = min(2.0 * curvature_sq, 0.9);
    alpha2 = min(alpha2 + kernel_alpha, 1.0);
    roughness = sqrt(alpha2);

    let em_tex_sample = textureSample(em_tex, em_samp, emissive_uv);
    let emissive = srgb_to_linear_v(em_tex_sample.rgb) * material.emissive.rgb;

    // glTF occlusion (R; 1 without a map): indirect light, and direct light by micro-shadowing (micro_shadow.wgsl).
    let sampled_occlusion = textureSample(occ_tex, occ_samp, occlusion_uv).r;
    // (set_vertex_occlusion: an opaque draw's vertex alpha is an occlusion of its indirect light, a room's dark baked per vertex)
    let vertex_occlusion = select(1.0, clamp(in.color.a, 0.0, 1.0), lighting.bounce_terms.z > 0.5 && material.metal_rough.w == 0.0);
    let occlusion = mix(1.0, sampled_occlusion, material.uv_transforms[8].w) * vertex_occlusion;
    set_micro_shadow(material.micro_shadow, lighting.spot_light_count.z, mix(1.0, sampled_occlusion, material.uv_transforms[8].w));

    // --- PBR direct lighting ---
    let v = normalize(lighting.camera_pos.xyz - in.world_pos);
    // Seed with ambient light contribution, modulated by base color
    // so white walls pick up a white ambient and darker materials
    // don't get over-brightened. This is the base illumination for
    // surfaces that receive no direct light and are outside the IBL
    // environment's strongest region (e.g. shadowed interiors).
    set_leaf(alpha_cutoff, metallic, in.sheet,
             vec3<f32>(material.uv_transforms[4].w, material.uv_transforms[5].w, material.uv_transforms[6].w),
             base_color);
    var lit = lighting.ambient.rgb * lighting.ambient.a * base_color;
    // (a leaf takes the even ambient light from both sides)
    lit += lighting.ambient.rgb * lighting.ambient.a * base_color * leaf_through;
    // Traced room light (set_traced_gi): the traced term carries the diffuse sky, so the forward
    // pass gives its own up here: the ambient seed, the irradiance volume, the bounce grid, the
    // room lights and (below) the diffuse IBL. Direct light and specular are untouched.
    // (bounce_terms.w bits: 1 = traced diffuse, 2 = no env specular; set_env_specular)
    let bounce_flags = u32(lighting.bounce_terms.w + 0.5);
    let traced_diffuse = (bounce_flags & 1u) != 0u;
    if (traced_diffuse) { lit = vec3<f32>(0.0); }
    // (a room's surface, its indirect light baked per vertex: sky and street reach it through the openings, not from the sky its
    // normal faces, so the outdoor light's direction is averaged out and two walls meeting at a corner share light and colour)
    let room_surface = vertex_occlusion < 0.999;
    if (lighting.probe_origin.w > 0.0 && !traced_diffuse) {
        var ind = indirect_irradiance(in.world_pos, n, lighting.ambient.rgb * lighting.ambient.a);
        if (room_surface) { ind = 0.5 * (ind + indirect_irradiance(in.world_pos, -n, lighting.ambient.rgb * lighting.ambient.a)); }
        if (any(leaf_through > vec3<f32>(0.0))) {
            ind += leaf_through * indirect_irradiance(in.world_pos, -n, lighting.ambient.rgb * lighting.ambient.a);
        }
        lit = ind * light_diffuse * occlusion;
    }
    var bnc = bounce_irradiance(in.world_pos, n);
    if (room_surface) { bnc = 0.5 * (bnc + bounce_irradiance(in.world_pos, -n)); }
    if (!traced_diffuse) { lit += bnc * light_diffuse * occlusion; }
    if (lighting.room_count.x > 0.5 && !traced_diffuse) {
        lit += room_light_irradiance(in.world_pos, n, in.clip_position.xy) * light_diffuse / PI;
    }
    set_diffuse_keep_view(light_f0, max(dot(n, v), 0.0), roughness, lighting.spot_light_count.y > 0.5);
    // Legacy primary directional (kept for back-compat). Shadow-
    // mapped: only this primary light casts because we currently
    // render a single shadow map. Multi-cascade or multi-light
    // shadowing is a future addition.
    // Geometric (pre-normal-map, pre-foliage-flip) normal for the receiver
    // offset — the mapped normal can point anywhere per-texel and would
    // dither the offset; the flipped foliage normal would push the sample
    // through the card.
    let shadow_factor = sample_shadow(in.world_pos, normalize(in.normal), in.clip_position.xy);
    // Never fully zero direct light — a 10% floor simulates
    // ambient bounce from surrounding surfaces and keeps shadows
    // from going pitch-black regardless of IBL intensity.
    // (a room's surface: no such floor. Its bounce is baked into its vertices and the room lights; 3 % of the sun on every
    // wall that faces it was the warm cream of one wall against the grey of the next, a hard change at the corner)
    // (and with traced room light none either: the rays bring the bounce, and 3 % of the sun in a
    // shut room is a leak)
    let direct_shadow_raw = mix(select(lighting.point_light_count.y, 0.0, room_surface || traced_diffuse), 1.0, shadow_factor);
    let legacy_dir = normalize(lighting.light_dir.xyz);
    // Cloud deck (common/clouds.wgsl). Folded into the SUN shadow only: a cloud
    // blocks the sun, it does not stop the sky from being blue. Multiplying it
    // into ambient as well is what makes cloud shadows read as flat grey paint
    // instead of shade. Costs nothing when strength is 0 (the default).
    let direct_shadow = direct_shadow_raw * cloud_shadow_at_weather(
        in.world_pos, legacy_dir, lighting.wind.xy, lighting.wind.w, lighting.cloud,
        lighting.weather.x);
    if (alpha_cutoff > 0.0 && strand_strength == 0.0) {
        // A cut-out (a leaf, mostly): Lambert on the side the sun is on, and through a leaf its
        // diffuse transmission from the other side (leaf_through, zero for what is not a leaf). No
        // specular: foliage cards are rough and the viewer-flipped normal would sparkle falsely. (It
        // was a wrap-lambert, 0.45, which lit the far side without taking the light from anywhere,
        // and a lobe pow(v.-l, 3) * 0.85 without 1/pi: looking into the sun, 2.7 times the leaf's
        // full diffuse light.)
        let ndl = dot(n, legacy_dir);
        lit += light_diffuse / PI * (max(ndl, 0.0) * micro_shadow(ndl) + leaf_through * max(-ndl, 0.0))
             * lighting.light_color.rgb * lighting.light_dir.w * direct_shadow;
    } else {
        lit += shade_pbr_f0(n, v, legacy_dir, lighting.light_color.rgb,
                            lighting.light_dir.w, light_diffuse, light_f0, roughness)
             * direct_shadow;
    }

    // A thin woven sheet (opt-in per model, set_model_sheet_transmission: an awning of goat hair or wool, a cloth on a
    // line) with the sun on its far side: the light that comes through the weave leaves the near side spread out in all
    // directions (diffuse transmission), tinted by the yarn, so the sheet glows where its lit side would be dark. How much
    // comes through goes by the weave's thickness, the metal-rough map's red channel (unused by glTF): a gap between the
    // threads lets most through, a thread less, a crossing or a seam little, so the weave and the seams show dark against
    // the glow. The sun's shadow is taken at the sheet from the sun's side (its own receiver offset would put it behind
    // itself): the poles, the beams and the lashings over it lay their shadows on the glow. Through the gaps, looking into
    // the sun, a little of it comes straight through (the leaf's forward lobe, by how thin the weave is there).
    if (in.sheet > 0.0) {
        let thick = clamp(mr_sheet_thickness, 0.0, 1.0);
        let through = in.sheet * mix(1.0, 0.22, thick);
        let geo_n = normalize(in.normal);
        let far_side = abs(dot(geo_n, legacy_dir)) * select(0.0, 1.0, dot(n, legacy_dir) < 0.0);
        if (far_side > 0.0) {
            // (the shadow test 0.25 m toward the sun: at the sheet itself its own sag shadowed it, a dark smear along the belly)
            let sun_at = sample_shadow(in.world_pos + legacy_dir * 0.25, legacy_dir, in.clip_position.xy) * cloud_shadow_at_weather(
                in.world_pos, legacy_dir, lighting.wind.xy, lighting.wind.w, lighting.cloud, lighting.weather.x);
            let e_sun = lighting.light_color.rgb * lighting.light_dir.w * far_side * sun_at;
            // (the yarn's own colour: the light comes out of it as it is reflected, scattered among the fibres)
            // (the light that comes through has been scattered among the fibres many times, so it leaves deeper in
            // the yarn's colour than the light the surface reflects: the yarn's chroma raised, its luminance kept: warm brown
            // goat hair glows amber, undyed wool cream; and a little more of it through the weave where it is thin)
            let yarn_l = max(dot(base_color, vec3<f32>(0.2126, 0.7152, 0.0722)), 1.0e-3);
            let tcol = base_color * mix(vec3<f32>(1.0), base_color / yarn_l, 0.6);
            lit += e_sun * tcol * (through / PI);
            lit += base_color * e_sun * (pow(max(dot(v, -legacy_dir), 0.0), 6.0) * 0.9 * in.sheet * (1.0 - thick));
        }
    }

    let dir_count = u32(lighting.dir_light_count.x);
    for (var i = 0u; i < dir_count; i++) {
        let dl = lighting.dir_lights[i];
        let l = normalize(dl.direction.xyz);
        lit += shade_pbr_f0(n, v, l, dl.color.rgb, dl.direction.w,
                            light_diffuse, light_f0, roughness);
    }

    // BEGIN-POINT-LIGHT-LOOP (replaced by the froxel-clustered variant
    // at pipeline build on storage-buffer-capable backends — see
    // renderer/froxel.rs; this plain loop is the WebGL fallback and the
    // semantic reference the clustered path must match exactly)
    let pt_count = u32(lighting.point_light_count.x);
    for (var i = 0u; i < pt_count; i++) {
        let pl = lighting.point_lights[i];
        let to_light = pl.position.xyz - in.world_pos;
        let dist = length(to_light);
        let range = pl.position.w;
        if (dist < range && dist > 0.0) {
            let l = to_light / dist;
            let atten = 1.0 - (dist / range);
            let atten2 = atten * atten;
            lit += shade_pbr_f0(n, v, l, pl.color.rgb, pl.color.w * atten2,
                                light_diffuse, light_f0, roughness);
        }
    }
    // END-POINT-LIGHT-LOOP
    // (one argument a line: the layered-material variant rewrites the direct-light calls by their text)
    lit += shade_spot_lights(in.world_pos, n, v,
                             light_diffuse,
                             light_f0,
                             roughness);

    // --- Split-sum IBL (Karis 2013) ---
    //   IBL_diffuse  = base_color * (1 - kS_avg) * (1 - metallic)
    //                  * env_irradiance(N)
    //   IBL_specular = prefiltered_env(R, roughness)
    //                  * (F0 * brdf.scale + brdf.bias)
    //
    // env_irradiance is approximated by sampling the env map at its
    // smallest mip (heaviest blur — close enough to a cosine-
    // convolved irradiance map for low-frequency diffuse lighting).
    // prefiltered_env samples mip = roughness * (mips-1), where the
    // mip chain was box-filter downsampled. Box filter ≠ true GGX
    // convolution — that's the next refinement — but together with
    // the BRDF LUT it captures the bulk of correct PBR appearance.

    let prev_ndc = in.prev_clip.xy / in.prev_clip.w;
    //IBL_STRIP_BEGIN — SH-055 probe: replaced by a flat-ambient fallback when
    // BLOOM_SKIP contains "ibl" (see mod.rs), to measure the split-sum IBL
    // chain's per-fragment cost on mobile GPUs. Only ibl_diffuse/ibl_spec
    // escape this block.
    let n_dot_v_ibl = max(dot(n, v), 0.0);
    let mr_f0 = mix(vec3<f32>(0.04), base_color, metallic);
    let f0 = select(mr_f0, authored_specular, has_spec_gloss);

    // Diffuse irradiance: dedicated cosine-convolved texture populated
    // at env load. Sampling it directly (mip 0) at the fragment normal
    // gives proper Lambertian diffuse — no mip-steal hack on the
    // specular chain, so specular can use every mip for GGX prefilter.
    let mips = f32(textureNumLevels(env_tex));
    let irr_uv = seamless_equirect_uv(dir_to_equirect_uv(n));
    var irr_raw = textureSampleLevel(env_diffuse_tex, env_samp, irr_uv, 0.0).rgb;
    if (room_surface) {
        irr_raw = 0.5 * (irr_raw + textureSampleLevel(env_diffuse_tex, env_samp, seamless_equirect_uv(dir_to_equirect_uv(-n)), 0.0).rgb);
    }
    let irradiance = weather_sky_light(irr_raw * select(lighting.point_light_count.z, lighting.camera_pos.w, lighting.point_light_count.z < 0.0));

    // For diffuse IBL, the Schlick-with-roughness approximation
    // (Lazarov 2013) handles the average kS factor at grazing angles.
    let fc_n = pow(1.0 - n_dot_v_ibl, 5.0);
    let f_ibl = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * fc_n;
    let diffuse_weight = select(1.0 - metallic, 1.0, has_spec_gloss);
    let kd = (vec3<f32>(1.0) - f_ibl) * diffuse_weight;
    var ibl_diffuse = select(irradiance * base_color * kd * occlusion, vec3<f32>(0.0), traced_diffuse);
    if (any(leaf_through > vec3<f32>(0.0)) && !traced_diffuse) {
        // the sky behind a leaf, through it
        let behind = textureSampleLevel(env_diffuse_tex, env_samp, seamless_equirect_uv(dir_to_equirect_uv(-n)), 0.0).rgb;
        ibl_diffuse += weather_sky_light(behind * select(lighting.point_light_count.z, lighting.camera_pos.w, lighting.point_light_count.z < 0.0)) * light_diffuse * leaf_through * occlusion;
    }

    // Pre-filtered specular sample at mip = roughness * (mips - 1).
    // All env_tex mips are GGX-prefiltered now that diffuse lives in
    // its own dedicated texture — roughness = 1 samples the smallest,
    // most-blurred mip, and roughness = 0 samples mip 0 (mirror).
    let r = reflect(-v, n);
    let max_spec_mip = max(mips - 1.0, 0.0);
    let prefiltered_env = weather_sky_light(env_sample_lod(r, roughness * max_spec_mip));

    // BRDF LUT lookup — (NdotV, roughness) → (scale, bias) such that
    // single-scatter specular = env * (F0 * scale + bias).
    // Pre-integrated against GGX so the directional integral is correct.
    let brdf = textureSample(brdf_lut_tex, brdf_lut_samp, vec2<f32>(n_dot_v_ibl, roughness)).rg;
    let single_spec = prefiltered_env * (f0 * brdf.x + vec3<f32>(brdf.y));

    // Multi-scatter compensation (Fdez-Aguera 2019). Single-scatter GGX loses
    // the light that bounces more than once between microfacets, most at high
    // roughness; it is added back, weighted by Fresnel at every bounce:
    //   E_ss     = brdf.x + brdf.y        single-scatter energy of a white mirror
    //   E_ms     = 1 - E_ss               missing (multi-scatter) energy
    //   FssEss   = F0*brdf.x + brdf.y     single scatter with this material's Fresnel
    //   F_avg    = F0 + (1-F0)/21         average fresnel (Karis)
    //   F_ms     = FssEss * F_avg / (1 - F_avg * E_ms)   multi-scatter fresnel
    //   ms       = F_ms * E_ms            extra radiance to add back
    // (E_ss in place of FssEss made every rough non-metal reflect up to twice
    // what a path tracer gives: it is only right for a white metal.)
    // The previous simpler form `1 + f_avg*(1/E_ss - 1)` exploded
    // as E_ss → 0 (rough dielectrics at grazing), blowing the
    // ground out to white.
    let ess = brdf.x + brdf.y;
    let ems = 1.0 - ess;
    let f_avg = f0 + (vec3<f32>(1.0) - f0) * (1.0 / 21.0);
    let fss_ess = f0 * brdf.x + vec3<f32>(brdf.y);
    let f_ms = fss_ess * f_avg / (vec3<f32>(1.0) - f_avg * ems);
    let ms_contribution = f_ms * ems;

    let gtao = reproject_gtao(prev_ndc, in.prev_clip.w);
    let detailed_ao = BLOOM_DETAILED_SURFACE && lighting.probe_step.w >= 0.5;
    let spec_occ = specular_visibility(n_dot_v_ibl, roughness, occlusion, gtao, 1.0 - shadow_factor, detailed_ao);
    let ibl_spec_raw = prefiltered_env
        * (f0 * brdf.x + vec3<f32>(brdf.y) + ms_contribution);

    // Preserve the Fresnel response at every authored roughness. A high soft
    // knee keeps pathological HDR environment samples finite and continuous,
    // but leaves ordinary reflections to the display tonemapper. The former
    // 0.3 knee changed almost every reflection in Bistro and was effectively
    // a second, material-local tonemapper, erasing the contrast that makes
    // paint, glass, and metal look photographic.
    let cap2_luma = dot(ibl_spec_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
    let cap2 = 1.0 / (1.0 + cap2_luma / 4.0);
    // EN-021 exclusive ownership: where SSR is active it owns specular —
    // hit (traced colour) or miss (env fallback inside the SSR shader).
    // Scale IBL specular by the complement of SSR's own roughness fade
    // × its strength (dir_light_count.z, written per frame; 0 when SSR
    // is disabled so the full IBL term returns). Kills the metal
    // double-count on hits (round-2 audit F10) without darkening
    // off-screen reflections.
    let ssr_own = clamp(
        // Match the SSR pass exactly: a quarter-resolution single-ray trace
        // is reserved for lobes narrow enough to converge without shimmer.
        lighting.dir_light_count.z * (1.0 - smoothstep(0.45, 0.70, roughness)),
        0.0, 1.0);
    // Cut-out foliage: a leaf card inside a crown mirrors mostly other leaves, not the open
    // sky, and its shading normal is a made-up crown normal (or one flipped toward the viewer),
    // so the full sky reflection laid an even pale-blue sheen over every canopy that was as
    // strong as the leaf's own diffuse colour: trees rendered mint and flat. A game says how
    // much of it to keep (set_cutout_env_specular; frame_misc.w holds what is taken AWAY, so
    // the default 0 leaves every existing scene as it was).
    // (Direct specular is already skipped for these materials above, for the same reason.)
    let foliage_spec_occ = select(1.0, 1.0 - lighting.frame_misc.w, alpha_cutoff > 0.0);
    let ibl_spec = select(
        ibl_spec_raw * spec_occ * cap2 * (1.0 - ssr_own) * foliage_spec_occ,
        vec3<f32>(0.0),
        (bounce_flags & 2u) != 0u,
    );
    //IBL_STRIP_END

    // Indirect-shadow attenuation. 0.15 — deep enough that windows
    // Shadow darkening floor. Prior 0.15 matched Cycles path-
    // tracer output — physically correct, but visually heavy on
    // screens calibrated against UE5 / Unity renders, which
    // preserve more sky-bounce in shaded regions. 0.35 keeps
    // shadowed areas legible (Sponza atrium under-awning stays
    // 35 % of its indirect-light budget instead of 15 %) without
    // washing out the shadow line. Matches the general look of
    // UE5's Lumen + sky-occlusion and Unity HDRP's ambient
    // probes in Sponza/Bistro test scenes.
    let indirect_shadow = mix(0.35, 1.0, shadow_factor);

    // Multi-scatter also adds a diffuse-like term back from the
    // 'lost' energy, but it gets absorbed wherever there is no metal
    // since dielectrics already account for it via the (1 - kS)
    // diffuse term. The compensation above handles the metal case;
    // dielectric path is unchanged.
    let hdr_raw = lit + (ibl_diffuse + ibl_spec) * indirect_shadow + emissive;
    // Traced room light: the diffuse the composite adds is ssgi x this, so it carries the same
    // factors the forward diffuse IBL had: the diffuse colour, the Fresnel left after the
    // specular (as the IBL's f_ibl) and the material's occlusion map; not the room's baked vertex
    // occlusion, which the traced light replaces, and not indirect_shadow, the forward guess at
    // the sky's visibility in the sun's shadow, which the rays see.
    let traced_fc = pow(1.0 - max(dot(n, v), 0.0), 5.0);
    let traced_f = light_f0 + (max(vec3<f32>(1.0 - roughness), light_f0) - light_f0) * traced_fc;
    let traced_albedo = clamp(
        light_diffuse * (vec3<f32>(1.0) - traced_f) * mix(1.0, sampled_occlusion, material.uv_transforms[8].w),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );

    // Final HDR scrub. Two things the rest of the chain can't
    // recover from:
    //
    // 1. NaN/Inf anywhere upstream (unguarded GGX at α→0 +
    //    n_dot_h→1, multi-scatter `1 / (1 - F_avg·E_ms)` at
    //    grazing smooth metals, env-sample weirdness at UV seams)
    //    — a single poisoned pixel survives TAA's neighborhood
    //    clamp on Metal (clamp(NaN,a,b) is impl-defined) and
    //    tonemaps to pink. Self-compare kills it at source.
    //
    // 2. Specular fireflies from sub-pixel normal-map variance.
    //    The LEADR baked σ² already widens the GGX lobe by the
    //    accumulated mip footprint, but there are still isolated
    //    texels where D_GGX + IBL prefilter spike an order of
    //    magnitude above neighbours. Bloom then amplifies each
    //    spike into a coloured halo. The real root cause of the
    //    stone-floor speckle was the irradiance convolution
    //    shader sampling raw HDR (sun disc unclamped) — with
    //    that fixed this cap only has to catch legitimate
    //    specular outliers. 50 leaves all normal bright content
    //    alone and trims only the rare aliased peak.
    let hdr_clean = select(vec3<f32>(0.0), hdr_raw, hdr_raw == hdr_raw);
    let luma = dot(hdr_clean, vec3<f32>(0.2126, 0.7152, 0.0722));
    let firefly_cap = 50.0;
    let luma_scale = select(1.0, firefly_cap / luma, luma > firefly_cap);
    let hdr = hdr_clean * luma_scale;

    // Per-pixel velocity: difference between current and previous NDC,
    // scaled by 0.5 so the result is in UV-space units. Used by the
    // motion blur pass and TAA per-object reprojection.
    let curr_ndc = in.curr_clip.xy / in.curr_clip.w;
    let vel = (curr_ndc - prev_ndc) * 0.5;

    // glTF OPAQUE materials (alpha_cutoff == 0) ignore texture alpha by
    // spec — armor/gloss masks stored in .a must not make the mesh
    // translucent. A surviving MASK texel (positive cutoff) is fully opaque;
    // retaining its sampled alpha would accidentally blend it with surfaces
    // behind it and make output depend on submission order. BLEND uses a
    // negative sentinel and keeps fractional alpha for forward compositing.
    let non_opaque_alpha = select(base_alpha, 1.0, alpha_cutoff > 0.0);
    var out_alpha = select(select(in.color.a, 1.0, lighting.bounce_terms.z > 0.5), non_opaque_alpha, alpha_cutoff != 0.0);
    if (BLOOM_DETAILED_SURFACE && strand_strength == 2.0 && alpha_cutoff < 0.0) {
        out_alpha *= ribbon_coverage(in.uv, fwidth(in.uv.x));
    }

    return SceneOut(
        vec4<f32>(hdr, out_alpha),
        vec2<f32>(metallic, roughness),
        vel,
        // albedo.rgb: base color (SSGI bounce modulation).
        // albedo.a:   1 - shadow_factor — how much of this pixel's
        //             illumination is INDIRECT (IBL + bounce) vs
        //             DIRECT (sun). The compose pass uses this to
        //             apply SSAO only to indirect-dominated pixels
        //             (shadowed corners, overhangs) and leave
        //             sun-lit surfaces alone, which is the physically
        //             correct behaviour for AO (occludes indirect
        //             only). 1.0 where fully shadowed, 0.0 where
        //             sunlit. Sky shader overrides with 0.0.
        // With traced room light the composite's ssgi x albedo is the whole diffuse sky, so a
        // dielectric's albedo carries what the forward diffuse IBL multiplied by (traced_albedo).
        // SSR reads this albedo as a metal's F0 (mix(0.04, albedo, metallic)), so a metal keeps
        // its base colour: blended by metallic, exact at 0, as before at 1.
        vec4<f32>(
            select(ssr_base_color, mix(traced_albedo, ssr_base_color, metallic), traced_diffuse),
            1.0 - shadow_factor,
        ),
    );
}

@fragment
fn fs_main_scene(
    in: VertexOutputScene,
    @builtin(front_facing) front_facing: bool,
) -> SceneOut {
    opaque_receiver = true;
    return shade_main_scene(in, front_facing);
}

@fragment
fn fs_transparent_scene(
    in: VertexOutputScene,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    return shade_main_scene(in, front_facing).color;
}
"#
);
