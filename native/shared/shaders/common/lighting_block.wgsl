// The scene's lighting block, as the renderer uploads it (LightingUniforms in renderer/types.rs).
// One declaration for the built-in material (renderer/shaders/core.rs) and for custom materials
// (common/indirect_light.wgsl). DirLight and PointLight come from whoever includes this: core.rs
// or material_abi.wgsl.
struct SpotLight {
    position: vec4<f32>,  // xyz + range
    color: vec4<f32>,     // rgb + intensity
    direction: vec4<f32>, // unit xyz + cos(outer half angle)
    cone: vec4<f32>,      // x = cos(inner half angle), y = near fade (m), z = sin(upper cut-off), w = 1 cut-off on
};

// One of the two irradiance boxes (set_irradiance_box): the hull of a grid of probes, first to last.
struct IrradianceBox {
    origin: vec4<f32>,  // xyz = first probe, w = intensity
    step: vec4<f32>,    // xyz = 1 / spacing, w = 1 on, 0 off
    count: vec4<u32>,   // xyz = probes a side, w = index of the first one (0 or 256)
    fade_lo: vec4<f32>, // xyz = spacing / metres of fade at the low sides (1e6 = none), w = 1: blend all eight probes (contact)
    fade_hi: vec4<f32>, // xyz = the same at the high sides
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
    irradiance_state: vec4<f32>, // x = 1: an irradiance box is on, y = 1: one of them asks for contact
    irradiance_boxes: array<IrradianceBox, 2>, // 0 = the outer one, 1 = the inner one (not in use yet)
    irradiance_validity: array<vec4<u32>, 32>, // a byte a probe, never 0
    irradiance_probes: array<vec4<u32>, 1024>, // two words a probe: red, green | blue, sky; four half floats (constant, x, y, z) each
};
