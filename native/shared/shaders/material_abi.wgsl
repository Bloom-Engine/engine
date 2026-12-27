// Bloom shader ABI header — see docs/rfc/0001-material-render-graph.md.
//
// ABI-VERSION: 4
//
// Included by every 3D shader (built-in PBR, sky, custom user materials).
// Defines the five bind groups and the vertex attribute layout that any
// Bloom-compatible 3D pipeline targets. Groups 0, 1, 3 are required;
// group 2 is required for PBR materials and optional otherwise; group 4
// is opt-in via the material descriptor's `reads_scene = true`.
//
// Bumping the version means every consumer has to be updated in the same
// PR. Version-check happens in engine/renderer/shaders.rs at pipeline
// creation time: mismatched headers are a hard error, not a warning.

// =====================================================================
// Group 0 — PerFrame (written once per frame, read by every 3D draw)
// =====================================================================

struct PerFrame {
  // Clock / counters
  time:              f32,   // seconds since process start, wraps every ~2²³ s
  delta_time:        f32,   // seconds since previous frame
  frame_index:       u32,   // monotonic, wraps at u32::MAX
  _pad0:             u32,

  // Resolutions
  screen_resolution: vec2<f32>, // physical pixels (matches swapchain)
  render_resolution: vec2<f32>, // may be smaller than screen when TSR < 1

  // TAA / TSR jitter applied to the projection this frame
  taa_jitter:        vec2<f32>,
  // Weather (set_weather). x = cloud cover, 0 a clear day to 1 a closed
  // overcast, negative when no weather was set; y = how wet surfaces are,
  // 0 to 1. Pass x to `cloud_shadow_at_weather` in place of `cloud_shadow_at`
  // to have a closing sky take the sun away.
  weather:           vec2<f32>,

  // Global wind field. xy = direction in the XZ plane (need not be
  // normalised; magnitude scales effective amplitude); z = amplitude
  // (~0.1 m typical for grass); w = frequency in Hz (~1.0 typical).
  // Foliage / cloth materials sample this in their vertex stage.
  wind:              vec4<f32>,

  // Cloud deck. x = shadow strength (0 = the world ignores the clouds),
  // y = deck height in metres, z = feature scale, w = drift speed in m/s.
  // Feed it to `cloud_shadow_at` from common/clouds.wgsl and multiply the
  // result into DIRECT sunlight only — this is the same deck the sky pass
  // draws, so a shadow here has a cloud above it.
  cloud:             vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: PerFrame;

// =====================================================================
// Group 1 — PerView (camera + lighting + env maps + shadows)
// =====================================================================

struct DirLight {
  direction: vec4<f32>,  // xyz + intensity
  color:     vec4<f32>,  // rgb + _pad
};

struct PointLight {
  position:  vec4<f32>,  // xyz + range
  color:     vec4<f32>,  // rgb + intensity
};

struct PerView {
  // View matrices
  view:           mat4x4<f32>,
  proj:           mat4x4<f32>,
  view_proj:      mat4x4<f32>,
  prev_view_proj: mat4x4<f32>,  // for motion vectors / TAA reprojection
  inv_proj:       mat4x4<f32>,

  // Camera state
  camera_pos:     vec4<f32>,    // xyz=world pos, w=env_intensity
  camera_dir:     vec4<f32>,    // xyz=forward, w=fovy_rad

  // Basic scene lighting
  ambient:        vec4<f32>,    // rgb + intensity
  fog:            vec4<f32>,    // rgb + density

  // Legacy single-sun shortcut (also in dir_lights[0])
  sun_dir:        vec4<f32>,    // xyz + intensity
  sun_color:      vec4<f32>,    // rgb + 0

  // Arrayed lights
  dir_light_count:   vec4<f32>, // x = count, y = shadows-enabled flag, zw = 0
  dir_lights:        array<DirLight,  8>,
  point_light_count: vec4<f32>,
  point_lights:     array<PointLight, 256>,

  // Shadow data — three cascades, split by shadow_splits.xyz (w: see bloom_mip_bias)
  shadow_splits:   vec4<f32>,
  shadow_view:     mat4x4<f32>,                   // orientation for cascade compute
  shadow_cascades: array<mat4x4<f32>, 3>,         // light-space view-proj per cascade

  // Minimum world XZ and reciprocal size, one transform per texture.
  impulse_rect:      vec4<f32>,
  impulse_prev_rect: vec4<f32>,
};

@group(1) @binding(0) var<uniform> view: PerView;

// Environment maps — pre-filtered at load time.
@group(1) @binding(1) var env_tex:          texture_2d<f32>;
@group(1) @binding(2) var env_samp:         sampler;
@group(1) @binding(3) var env_diffuse_tex:  texture_2d<f32>;

// BRDF LUT for IBL specular (split-sum approximation).
@group(1) @binding(4) var brdf_lut_tex:     texture_2d<f32>;
@group(1) @binding(5) var brdf_lut_samp:    sampler;

// Shadow depth textures, one per cascade.
@group(1) @binding(6) var shadow_tex_0:     texture_depth_2d;
@group(1) @binding(7) var shadow_tex_1:     texture_depth_2d;
@group(1) @binding(8) var shadow_tex_2:     texture_depth_2d;
@group(1) @binding(9) var shadow_samp:      sampler_comparison;

// =====================================================================
// Group 2 — PerMaterial (PBR textures + factors + user params)
// =====================================================================
//
// All texture bindings have a 1×1 white default bound when a material
// doesn't provide its own — shaders can unconditionally sample.

struct MaterialFactors {
  metal_rough:    vec4<f32>,  // x=metallic, y=roughness, z=has_mr_tex, w=alpha_cutoff
  emissive:       vec4<f32>,  // rgb + 0
  base_color:     vec4<f32>,  // rgba tint multiplier
  // EN-012 — shading-model selector + foliage transmission RGB.
  // x = shading_model (0 = default lit, 1 = foliage,
  //                    2 = subsurface — V2 stub),
  // yzw = transmission_color (rgb tint for back-lit foliage; ignored
  //       for default lit). Default (1, 1, 1) when not set.
  shading_model:  vec4<f32>,
  // EN-012 — foliage shading parameters. Read by `shade_foliage`
  // (in common/pbr.wgsl) when shading_model.x == 1.0.
  // x = transmission_amount (0..1, how much sun-behind-leaf bleeds
  //                          through into the camera),
  // y = wrap_factor (0..1, how much wrap-lambert wraps the diffuse
  //                  term — 0 is standard lambert, 1 is light fully
  //                  wrapping around to the back face),
  // z = layered-PBR material-record version, w = lobe feature mask.
  // Both are exact u32 bit patterns stored in f32 lanes so this UBO
  // remains 80 bytes. Use the accessors below; do not numeric-cast.
  foliage_params: vec4<f32>,
};

@group(2) @binding(0)  var base_color_tex:   texture_2d<f32>;
@group(2) @binding(1)  var base_color_samp:  sampler;
@group(2) @binding(2)  var normal_tex:       texture_2d<f32>;
@group(2) @binding(3)  var normal_samp:      sampler;
@group(2) @binding(4)  var mr_tex:           texture_2d<f32>;
@group(2) @binding(5)  var mr_samp:          sampler;
@group(2) @binding(6)  var em_tex:           texture_2d<f32>;
@group(2) @binding(7)  var em_samp:          sampler;
@group(2) @binding(8)  var occ_tex:          texture_2d<f32>;
@group(2) @binding(9)  var occ_samp:         sampler;
@group(2) @binding(10) var<uniform> material: MaterialFactors;

const BLOOM_BOUND_MATERIAL_RECORD_VERSION: u32 = 1u;

fn bloom_bound_material_record_version() -> u32 {
  return bitcast<u32>(material.foliage_params.z);
}

fn bloom_bound_material_lobe_mask() -> u32 {
  return bitcast<u32>(material.foliage_params.w);
}

// Binding 11 is reserved for per-material user params. Shaders that
// declare user params do so via:
//
//   struct UserParams { … up to 256 bytes … };
//   @group(2) @binding(11) var<uniform> user: UserParams;
//
// Materials that don't use it leave binding 11 unclaimed; the engine's
// pipeline layout allocates a 16-byte stub UBO there so the bind group
// always matches the layout.

// EN-011 — Planar reflection RT. Bound by the engine for materials
// linked to a reflection probe via `setMaterialReflectionProbe`.
// Materials without a probe get a 1×1 black default texture so
// unconditional sampling is safe.
//
// The RT is `Rgba16Float` HDR (matches the engine's pipeline) and
// holds this frame's mirror-camera render of the world minus excluded
// materials (the probes are drawn before every material pass). A
// material that should appear IN a reflection must place its vertices
// with `view.view_proj * draw.model`: `draw.mvp` is the main camera's,
// whatever view the material is drawn for. Sample with screen-space UV — the
// reflection texture is camera-aligned. Typical water shader pattern:
//
//   let screen_uv = clip_position.xy / vec2<f32>(frame.screen_resolution);
//   let perturb = wave_normal.xz * 0.05;       // wobble strength
//   let refl = textureSample(planar_reflection_tex,
//                            planar_reflection_samp,
//                            screen_uv + perturb).rgb;
//
// Reads are NaN-safe: the default 1×1 black texture means a material
// can sample even when the game forgot to bind a probe.
@group(2) @binding(12) var planar_reflection_tex:  texture_2d<f32>;
@group(2) @binding(13) var planar_reflection_samp: sampler;

// =====================================================================
// EN-014 — Texture-array slots for splat-mapped terrain.
// =====================================================================
//
// Three optional `texture_2d_array<f32>` slots. Materials that don't
// bind a texture array see a 1×1×1 stub array (single transparent
// black layer) so unconditional sampling is safe.
//
// An array has at most 16 layers; more are dropped with an error. Games address
// individual layers via a fragment-shader argument:
//   let albedo = textureSample(albedo_array, albedo_array_samp,
//                              uv_world_xz, layer_idx);
//
// Pair these with a splat-weight texture (RGBA8 with 4 weight channels)
// in user_params for terrain blending. Single sampler is reused across
// all 3 arrays — terrain layers share UV / filtering, so a per-array
// sampler would just waste binding slots.
@group(2) @binding(14) var albedo_array:      texture_2d_array<f32>;
@group(2) @binding(15) var normal_array:      texture_2d_array<f32>;
@group(2) @binding(16) var mr_array:          texture_2d_array<f32>;
@group(2) @binding(17) var albedo_array_samp: sampler;

// =====================================================================
// Group 3 — PerDraw (transform + skinning)
// =====================================================================

struct PerDraw {
  mvp:        mat4x4<f32>,
  model:      mat4x4<f32>,
  prev_mvp:   mat4x4<f32>,  // for motion vectors
  model_tint: vec4<f32>,
  skin_info:  vec4<u32>,    // x=joint_offset into global buffer, y=joint_count, z=bits of the draw's dissolve (draw_dissolved), w=0
  fade:       vec4<f32>,
};

struct JointMatrices {
  matrices: array<mat4x4<f32>, 1024>,  // global joint buffer; draws read slices by offset
};

// A cross-fade between two levels of detail of the same thing, for a draw the
// engine submitted with a dissolve (the world streamer's `drawWorldClassFaded`:
// a tile's ground while its two levels change over). `skin_info.z` carries the
// bits of d: 0 solid; d in (0, 1] the level coming in, which draws the pixels
// whose noise is at or above d; d in [-1, 0) the level going out, which draws
// those below 1 + d. With d_out = d_in - 1 the pair covers every pixel exactly
// once. The noise moves every frame and the temporal filter resolves it into a
// blend. The same function as the scene shader's `dissolved`.
//
// A fragment stage that can `discard` loses hidden-surface removal on
// tile-based GPUs, so call this only from a material compiled for the fading
// draws, and draw everything else with one that has no `discard`.
fn draw_dissolved(frag: vec2<f32>) -> bool {
  let d = bitcast<f32>(draw.skin_info.z);
  if (d == 0.0) { return false; }
  let p = floor(frag) + 5.588238 * f32(frame.frame_index % 64u);
  let n = fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
  if (d > 0.0) { return n < d; }
  return n >= 1.0 + d;
}

@group(3) @binding(0) var<uniform> draw:   PerDraw;
@group(3) @binding(1) var<uniform> joints: JointMatrices;

// EN-022 — standard motion vector from current/previous clip positions.
// Matches the core path's convention exactly (NDC delta × 0.5). Vertex
// shaders pass their clip position plus a previous-frame clip position:
// static geometry uses `draw.prev_mvp * local` (or
// `view.prev_view_proj * world` — for static models the two agree);
// procedurally displaced geometry (wind sway) re-evaluates the
// displacement at `frame.time - frame.delta_time` and projects with
// `view.prev_view_proj`. Write the result to OpaqueOut.velocity — a
// zero write disables TAA's motion-adaptive clamp for that surface
// (the round-2 audit's primary TSR-shimmer mechanism, F8).
fn abi_motion_vector(curr_clip: vec4<f32>, prev_clip: vec4<f32>) -> vec2<f32> {
  let c = curr_clip.xy / curr_clip.w;
  let p = prev_clip.xy / prev_clip.w;
  return (c - p) * 0.5;
}

// The mip bias the engine's own materials sample their colour and normal maps
// with this frame, in mip levels, negative = finer: log2(render scale) below
// native, plus `setTemporalMipBias` while TAA or an upscaler runs. The engine
// does not apply it to a custom material by itself; hand it to the samples:
//
//   textureSampleBias(tex, samp, uv, bloom_mip_bias())
//   let s = exp2(bloom_mip_bias());
//   textureSampleGrad(tex, samp, uv, dpdx(uv) * s, dpdy(uv) * s)
//
// It is one value for the whole view. 0 in a planar probe and in a material's
// own shadow pass, which nothing resolves. See docs/mip-bias.md.
fn bloom_mip_bias() -> f32 {
  return view.shadow_splits.w;
}

// =====================================================================
// Group 4 — SceneInputs (optional; `reads_scene = true` materials only)
// =====================================================================
//
// The render graph synthesises a SceneColor snapshot pass before the
// first consumer runs. Materials that don't declare reads_scene never
// receive this group and pay no cost for the copy.

@group(4) @binding(0) var scene_color_tex:  texture_2d<f32>;
@group(4) @binding(1) var scene_color_samp: sampler;
@group(4) @binding(2) var scene_depth_tex:  texture_depth_2d;
@group(4) @binding(3) var scene_depth_samp: sampler;
@group(4) @binding(4) var impulse_scene_tex: texture_2d<f32>;  // world-space decals / splashes
@group(4) @binding(5) var impulse_samp:     sampler;
@group(4) @binding(6) var motion_vectors:   texture_2d<f32>;

// =====================================================================
// Vertex attribute layout (matches renderer::types::Vertex3D)
// =====================================================================

struct VertexInput {
  @location(0) position: vec3<f32>,
  @location(1) normal:   vec3<f32>,
  @location(2) color:    vec4<f32>,   // per-vertex tint multiplier
  @location(3) uv:       vec2<f32>,
  @location(4) joints:   vec4<f32>,   // bone indices as floats (engine convention)
  @location(5) weights:  vec4<f32>,   // sum to 1.0 for skinned, 0 for unskinned
  @location(6) tangent:  vec4<f32>,   // xyz=tangent, w=bitangent sign (+1 / -1)
};

// =====================================================================
// Fragment output profiles
// =====================================================================

// Opaque profile — writes the full forward G-buffer. Materials that use
// this must live in `Bucket::Opaque` and render in the main_hdr pass.
struct OpaqueOut {
  @location(0) hdr:      vec4<f32>,  // HDR colour, pre-bloom
  @location(1) material: vec2<f32>,  // metallic, roughness for SSR / SSGI
  @location(2) velocity: vec2<f32>,  // NDC-space motion, for TAA reprojection
  @location(3) albedo:   vec4<f32>,  // for SSGI bounce colour
};

// Translucent profile — writes HDR only, alpha blended. Materials in
// `Bucket::Transparent`, `Refractive`, or `Additive` use this. The main
// HDR pass' G-buffer targets are load-op'd in the translucent sub-pass;
// material/velocity/albedo remain whatever the opaque pass left them.
struct TranslucentOut {
  @location(0) hdr: vec4<f32>,
};

// Optional responsive-translucency profile. A custom translucent material may
// expose a second `@fragment fn fs_reactive(...) -> ReactiveTranslucentOut`
// entry alongside its ordinary `fs_main`. The engine selects that entry only
// while TAA has allocated the lazy R8 reactive attachment. `reactive` is
// current-frame coverage in [0,1]: use opacity for smoke/glass and 1 for
// rapidly changing additive sparks that must consume current color.
struct ReactiveTranslucentOut {
  @location(0) hdr:      vec4<f32>,
  @location(1) reactive: f32,
};

// =====================================================================
// Standard helpers
// =====================================================================

// Skinning — blends a world-space position through the joint matrices,
// using the per-draw joint_offset so multiple skinned models share the
// global joint buffer.
fn world_position_from_skinned(
  local_pos: vec3<f32>, vertex: VertexInput, include_non_skinned: bool,
) -> vec4<f32> {
  let total_weight = vertex.weights.x + vertex.weights.y
                   + vertex.weights.z + vertex.weights.w;
  var pos = vec4<f32>(local_pos, 1.0);
  if (total_weight > 0.01) {
    let off = draw.skin_info.x;
    let j0 = off + u32(vertex.joints.x);
    let j1 = off + u32(vertex.joints.y);
    let j2 = off + u32(vertex.joints.z);
    let j3 = off + u32(vertex.joints.w);
    pos = joints.matrices[j0] * pos * vertex.weights.x
        + joints.matrices[j1] * pos * vertex.weights.y
        + joints.matrices[j2] * pos * vertex.weights.z
        + joints.matrices[j3] * pos * vertex.weights.w;
  } else if (include_non_skinned) {
    pos = draw.model * pos;
  }
  return pos;
}

// Standard NDC-space motion vector computation. Pass the current and
// previous clip positions, get back a vec2 suitable for the
// velocity G-buffer target.
fn compute_motion_vector(curr_clip: vec4<f32>, prev_clip: vec4<f32>) -> vec2<f32> {
  let curr_ndc = curr_clip.xy / curr_clip.w;
  let prev_ndc = prev_clip.xy / prev_clip.w;
  return (curr_ndc - prev_ndc) * 0.5;
}

// The eye-space z (negative: the camera looks down -Z) of a depth-buffer value, for materials that
// read `scene_depth_tex` (group 4 binding 2) or their own `@builtin(position).z`. The engine's
// perspective projection (renderer/util.rs `mat4_perspective`) goes to the depth buffer as it is,
// no remap: the stored value is the projection's own z / w, so z_eye = -b / (depth + a). (This
// helper used to remap depth to -1..1 first, as for OpenGL, and gave about half the distance.)
// With the far plane at infinity the sky's depth makes `depth + a` zero: test it before dividing.
// A soft particle's fade: `clamp((linearize_depth(own) - linearize_depth(scene)) / range, 0, 1)`,
// the metres from the particle back to the scene behind it (docs/soft-particles.md).
fn linearize_depth(z_ndc: f32) -> f32 {
  let a = view.proj[2][2];
  let b = view.proj[3][2];
  return -b / (z_ndc + a);
}

// =====================================================================
// EN-001 — Instance attribute layout (wants_instancing pipelines)
// =====================================================================
//
// Materials compiled via `compile_material_instanced` get a second
// vertex buffer at slot 1, step_mode = Instance. Game shaders that opt
// into instancing extend their VertexInput with these locations IN
// ADDITION to the standard 0..6 above:
//
//   struct InstancedVertexInput {
//     @location(0)  position:        vec3<f32>,
//     @location(1)  normal:          vec3<f32>,
//     @location(2)  color:           vec4<f32>,
//     @location(3)  uv:              vec2<f32>,
//     @location(4)  joints:          vec4<f32>,
//     @location(5)  weights:         vec4<f32>,
//     @location(6)  tangent:         vec4<f32>,
//     @location(7)  instance_pos:    vec3<f32>,
//     @location(8)  instance_rot_y:  f32,
//     @location(9)  instance_scale:  f32,
//     @location(10) instance_tint:   vec4<f32>,
//   };
//
// Typical vertex-shader pattern:
//
//   let cy = cos(in.instance_rot_y);
//   let sy = sin(in.instance_rot_y);
//   let local = in.position * in.instance_scale;
//   let world = vec3<f32>(
//     cy * local.x + sy * local.z,
//     local.y,
//     -sy * local.x + cy * local.z,
//   ) + in.instance_pos;
//   let world_pos = vec4<f32>(world, 1.0);
//   out.clip_position = view.view_proj * world_pos;
//
// The Rust-side `InstanceData3D` struct mirrors this layout and is
// the canonical CPU representation. Per-draw `model_tint` is
// multiplied against `instance_tint` in the fragment shader so games
// can dim/colour an entire instanced batch without re-uploading.

// BEGIN reads_impulse
// Opaque/cutout materials need reads_impulse (compileMaterial(source, true) / compileMaterialInstanced(source, true)) for impulse_tex, impulse_prev_tex and the impulse_* helpers. Otherwise naming them gives an unknown identifier error.
@group(1) @binding(10) var impulse_tex: texture_2d<f32>;
@group(1) @binding(11) var impulse_prev_tex: texture_2d<f32>;

// Live bodies (setFoliageInteractor): capsules from a.xyz to b.xyz of radius a.w; b.w is
// their trample rate. `previous` is last frame's list, for motion vectors.
struct ImpulseInteractor {
  a: vec4<f32>,
  b: vec4<f32>,
};
struct ImpulseInteractors {
  count:    vec4<u32>,  // x = current, y = previous
  rect:      vec4<f32>,  // = view.impulse_rect
  prev_rect: vec4<f32>,  // = view.impulse_prev_rect
  current:  array<ImpulseInteractor, 64>,
  previous: array<ImpulseInteractor, 64>,
};
@group(1) @binding(17) var<uniform> impulse_interactors: ImpulseInteractors;
// Per 8 x 8 field texels: bits of the current (xy) and previous (zw) bodies that reach it.
@group(1) @binding(18) var impulse_interactor_tiles: texture_2d<u32>;

// Lanes: r = splat field, g = trample memory, ba = bush spring displacement (x, z).
// Check the window before clamping the half-texel footprint at its edge.
fn impulse_sample4(tex: texture_2d<f32>, rect: vec4<f32>, xz: vec2<f32>) -> vec4<f32> {
  let uv = (xz - rect.xy) * rect.zw;
  if (any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { return vec4<f32>(0.0); }
  let dims = vec2<i32>(textureDimensions(tex, 0));
  let p = uv * vec2<f32>(dims) - 0.5;
  let i = vec2<i32>(floor(p));
  let a = max(i, vec2<i32>(0));
  let b = min(i + vec2<i32>(1), dims - vec2<i32>(1));
  let f = fract(p);
  let lo = mix(textureLoad(tex, a, 0), textureLoad(tex, vec2<i32>(b.x, a.y), 0), f.x);
  let hi = mix(textureLoad(tex, vec2<i32>(a.x, b.y), 0), textureLoad(tex, b, 0), f.x);
  return mix(lo, hi, f.y);
}

fn impulse_sample(tex: texture_2d<f32>, rect: vec4<f32>, xz: vec2<f32>) -> f32 {
  return impulse_sample4(tex, rect, xz).r;
}

fn impulse_at(xz: vec2<f32>) -> f32 {
  return impulse_sample(impulse_tex, view.impulse_rect, xz);
}

fn impulse_prev_at(xz: vec2<f32>) -> f32 {
  return impulse_sample(impulse_prev_tex, view.impulse_prev_rect, xz);
}

// Trampled memory, 0..1, recovering over setImpulseMemorySeconds.
fn impulse_memory_at(xz: vec2<f32>) -> f32 {
  return impulse_sample4(impulse_tex, view.impulse_rect, xz).g;
}

fn impulse_memory_prev_at(xz: vec2<f32>) -> f32 {
  return impulse_sample4(impulse_prev_tex, view.impulse_prev_rect, xz).g;
}

// The bush spring's displacement in world x and z, at most about 1.16 long (1 plus overshoot).
fn impulse_spring_at(xz: vec2<f32>) -> vec2<f32> {
  return impulse_sample4(impulse_tex, view.impulse_rect, xz).ba;
}

fn impulse_spring_prev_at(xz: vec2<f32>) -> vec2<f32> {
  return impulse_sample4(impulse_prev_tex, view.impulse_prev_rect, xz).ba;
}

// Out of one capsule: along the direction away from its axis, by how far `p` is inside it.
// Zero outside the radius and on the axis itself.
fn interactor_push_one(p: vec3<f32>, body: ImpulseInteractor) -> vec3<f32> {
  let ab = body.b.xyz - body.a.xyz;
  let len2 = dot(ab, ab);
  var t = 0.0;
  if (len2 > 0.0) { t = clamp(dot(p - body.a.xyz, ab) / len2, 0.0, 1.0); }
  let away = p - (body.a.xyz + t * ab);
  let d = length(away);
  let r = body.a.w;
  if (d >= r || d < 1e-5) { return vec3<f32>(0.0); }
  return away * ((r - d) / d);
}

// The bodies that may reach `xz`: the field's tile there, or all of them outside the window.
fn interactor_tile_bits(xz: vec2<f32>) -> vec4<u32> {
  let uv = (xz - view.impulse_rect.xy) * view.impulse_rect.zw;
  if (any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { return vec4<u32>(0xffffffffu); }
  let dims = vec2<i32>(textureDimensions(impulse_interactor_tiles, 0));
  return textureLoad(impulse_interactor_tiles, min(vec2<i32>(uv * vec2<f32>(dims)), dims - vec2<i32>(1)), 0);
}

// The sum of the pushes out of this frame's bodies, in metres.
fn interactor_push(world_pos: vec3<f32>) -> vec3<f32> {
  let bits = interactor_tile_bits(world_pos.xz);
  let count = min(impulse_interactors.count.x, 64u);
  var push = vec3<f32>(0.0);
  for (var word = 0u; word < 2u; word++) {
    var b = bits[word];
    while (b != 0u) {
      let i = word * 32u + firstTrailingBit(b);
      b &= b - 1u;
      if (i < count) { push += interactor_push_one(world_pos, impulse_interactors.current[i]); }
    }
  }
  return push;
}

// The same for last frame's bodies, at last frame's position: for motion vectors.
fn interactor_prev_push(prev_world_pos: vec3<f32>) -> vec3<f32> {
  let bits = interactor_tile_bits(prev_world_pos.xz);
  let count = min(impulse_interactors.count.y, 64u);
  var push = vec3<f32>(0.0);
  for (var word = 0u; word < 2u; word++) {
    var b = bits[word + 2u];
    while (b != 0u) {
      let i = word * 32u + firstTrailingBit(b);
      b &= b - 1u;
      if (i < count) { push += interactor_push_one(prev_world_pos, impulse_interactors.previous[i]); }
    }
  }
  return push;
}

fn impulse_push(xz: vec2<f32>) -> vec2<f32> {
  let uv = (xz - view.impulse_rect.xy) * view.impulse_rect.zw;
  if (any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { return vec2<f32>(0.0); }

  // Start at the nearest texel so the bilinear footprint also supplies half the gradient.
  let dims = vec2<i32>(textureDimensions(impulse_tex, 0));
  let p = uv * vec2<f32>(dims);
  let c = min(vec2<i32>(p), dims - vec2<i32>(1));
  let offset = p - vec2<f32>(c) - 0.5;
  let f = abs(offset);
  let dir = select(vec2<i32>(-1), vec2<i32>(1), offset >= vec2<f32>(0.0));
  let a = clamp(c + dir, vec2<i32>(0), dims - vec2<i32>(1));
  let b = clamp(c - dir, vec2<i32>(0), dims - vec2<i32>(1));
  let v = textureLoad(impulse_tex, c, 0).r;
  let x = textureLoad(impulse_tex, vec2<i32>(a.x, c.y), 0).r;
  let z = textureLoad(impulse_tex, vec2<i32>(c.x, a.y), 0).r;
  let diagonal = textureLoad(impulse_tex, a, 0).r;
  let strength = mix(mix(v, x, f.x), mix(z, diagonal, f.x), f.y);
  if (strength <= 0.0) { return vec2<f32>(0.0); }

  // Blend the central slope at the texel centre into the bilinear slope at the midpoint.
  let behind = vec2<f32>(
    mix(textureLoad(impulse_tex, vec2<i32>(b.x, c.y), 0).r,
        textureLoad(impulse_tex, vec2<i32>(b.x, a.y), 0).r, f.y),
    mix(textureLoad(impulse_tex, vec2<i32>(c.x, b.y), 0).r,
        textureLoad(impulse_tex, vec2<i32>(a.x, b.y), 0).r, f.x));
  let middle = vec2<f32>(mix(v, z, f.y), mix(v, x, f.x));
  let ahead = vec2<f32>(mix(x, diagonal, f.y), mix(z, diagonal, f.x));
  let away = vec2<f32>(dir) * mix(0.5 * (behind - ahead), middle - ahead, 2.0 * f);
  // away measures change per texel. Fade slopes below 0.1 strength per metre
  // (a unit change over 10 m), independent of the square field's resolution.
  let step_m = 1.0 / (view.impulse_rect.z * f32(dims.x));
  let slope = length(away);
  if (slope == 0.0) { return vec2<f32>(0.0); }
  return away * (strength * smoothstep(0.0, 0.1 * step_m, slope) / slope);
}
