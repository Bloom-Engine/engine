// Shadows from local (point) lights for material shaders: the sampling
// version. Substituted for common/local_shadows.wgsl where the renderer draws
// local-light shadow maps (renderer/local_light_shadows.rs holds the other
// half of every number here).
//
// A shadowed light owns six layers of `local_shadow_maps`, one per cube face,
// each a perspective depth map seen from the light. `local_shadows.light_slot`
// says, for every index of `view.point_lights`, which slot (if any) holds that
// light's maps this frame.

struct LocalLightShadowSlot {
  face_vps: array<mat4x4<f32>, 6>,
  // x = world size of one map texel per metre of distance from the light,
  // y = strength (0 = unshadowed, 1 = full; a new slot fades in),
  // z = first layer of this slot, w = 1 / map resolution.
  params: vec4<f32>,
  // x = radius of the light's source in metres (0 = a point), y = the far
  // plane of the faces, z = their near plane.
  source: vec4<f32>,
  // xyz = where the cube was drawn from: the light's place, or for a moving
  // light with a size the place it had when its cube was last drawn.
  origin: vec4<f32>,
};

struct LocalLightShadowParams {
  // x = number of lights with a shadow this frame (0 = nothing to sample).
  words: vec4<u32>,
  // x = slot + 1 for a shadowed light, 0 for an ordinary one.
  light_slot: array<vec4<u32>, 256>,
  slots: array<LocalLightShadowSlot, 8>,
};

@group(1) @binding(13) var local_shadow_maps: texture_depth_2d_array;
@group(1) @binding(14) var<uniform> local_shadows: LocalLightShadowParams;

// Same face order as the maps are drawn in: +X, -X, +Y, -Y, +Z, -Z.
fn local_light_shadow_face(direction: vec3<f32>) -> u32 {
  let a = abs(direction);
  if (a.x >= a.y && a.x >= a.z) {
    return select(1u, 0u, direction.x >= 0.0);
  }
  if (a.y >= a.z) {
    return select(3u, 2u, direction.y >= 0.0);
  }
  return select(5u, 4u, direction.z >= 0.0);
}

// The last answer of this fragment (see local_light_shadow).
var<private> local_shadow_memo_entry: u32 = 0u;
var<private> local_shadow_memo_pos: vec3<f32>;
var<private> local_shadow_memo_lit: f32 = 1.0;

// 1 = lit, 0 = in shadow. `geo_n` is the surface normal (it need not be unit
// length); the receiver is moved along it and toward the light by about a map
// texel before the lookup, which is what keeps a wall from shadowing itself
// without detaching a caster's shadow from its feet.
fn local_light_shadow(light_index: u32, world_pos: vec3<f32>, geo_n: vec3<f32>) -> f32 {
  if (local_shadows.words.x == 0u) {
    return 1.0;
  }
  let entry = local_shadows.light_slot[light_index].x;
  if (entry == 0u) {
    return 1.0;
  }
  // Lights at one place share a cube (a fire drawn as several lights of
  // nested reach): the answer for one is the answer for all, so a fragment
  // looks it up once.
  if (entry == local_shadow_memo_entry && all(world_pos == local_shadow_memo_pos)) {
    return local_shadow_memo_lit;
  }
  let lit = local_light_shadow_slot(entry - 1u, world_pos, geo_n);
  local_shadow_memo_entry = entry;
  local_shadow_memo_pos = world_pos;
  local_shadow_memo_lit = lit;
  return lit;
}

fn local_light_shadow_slot(slot: u32, world_pos: vec3<f32>, geo_n: vec3<f32>) -> f32 {
  let params = local_shadows.slots[slot].params;
  let light_pos = local_shadows.slots[slot].origin.xyz;
  let from_light = world_pos - light_pos;
  let dist = length(from_light);
  let to_light = -from_light / max(dist, 0.0001);
  let n = normalize(geo_n);
  let ndl = clamp(dot(n, to_light), 0.0, 1.0);
  let texel_ws = dist * params.x;
  let receiver = world_pos
               + n * texel_ws * (1.0 + 2.0 * (1.0 - ndl))
               + to_light * texel_ws * 1.5;

  let face = local_light_shadow_face(receiver - light_pos);
  let clip = local_shadows.slots[slot].face_vps[face] * vec4<f32>(receiver, 1.0);
  let ndc = clip.xyz / clip.w;
  // Past the light's range (the far plane) the light adds nothing anyway.
  if (clip.w <= 0.0 || ndc.z < 0.0 || ndc.z > 1.0) {
    return 1.0;
  }
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
  let layer = i32(params.z) + i32(face);
  let texel = params.w;
  var offs = array<vec2<f32>, 4>(
    vec2<f32>(-0.75, -0.25), vec2<f32>( 0.25, -0.75),
    vec2<f32>(-0.25,  0.75), vec2<f32>( 0.75,  0.25),
  );
  // A source with a size (a flame, a lamp: `source.x` metres, or the four
  // centimetres of the portrait look): find what stands between the receiver
  // and the light, and spread the filter over the penumbra a source that
  // wide leaves at the receiver, 2 r (d_receiver - d_caster) / d_caster.
  // Touching surfaces stay sharp; a shadow thrown across a room is soft.
  var src = local_shadows.slots[slot].source.x;
  if (local_shadows.words.y != 0u) { src = max(src, 0.04); }
  if (src > 0.0) {
    let dim = vec2<i32>(textureDimensions(local_shadow_maps));
    let fdim = vec2<f32>(dim);
    let far = local_shadows.slots[slot].source.y;
    let near = local_shadows.slots[slot].source.z;
    let d_recv = clip.w;
    let h = fract(sin(dot(floor(uv * fdim), vec2<f32>(12.9898, 78.233)) + f32(face)) * 43758.5453);
    let ang = h * 6.2831853;
    let rot = vec2<f32>(cos(ang), sin(ang));
    // (the widest penumbra is the source's own width, from a caster halfway)
    let search = clamp(src / max(texel_ws, 0.0001), 2.0, 10.0);
    var sum = 0.0;
    var blockers = 0.0;
    for (var i = 0; i < 8; i++) {
      let fi = f32(i);
      let r = sqrt((fi + 0.5) / 8.0) * search;
      let a = fi * 2.3999632;
      let o = vec2<f32>(cos(a), sin(a)) * r;
      let ro = vec2<f32>(o.x * rot.x - o.y * rot.y, o.x * rot.y + o.y * rot.x);
      let px = clamp(vec2<i32>(uv * fdim + ro), vec2<i32>(0), dim - 1);
      let z = textureLoad(local_shadow_maps, px, layer, 0);
      if (z < ndc.z - 0.00002) {
        // back to metres along the face's axis
        sum += near * far / (far - z * (far - near));
        blockers += 1.0;
      }
    }
    if (blockers < 0.5) {
      return 1.0;
    }
    let d_block = sum / blockers;
    let radius = clamp(src * max(d_recv - d_block, 0.0) / max(d_block, 0.02) / max(texel_ws, 0.0001), 1.0, 12.0);
    // a wider disc reaches further up a sloping receiver: more bias with it
    let ref_z = ndc.z - (radius - 1.0) * 0.5 * texel_ws * near * far / (d_recv * d_recv * (far - near));
    var filtered = 0.0;
    for (var i = 0; i < 12; i++) {
      let fi = f32(i);
      let r = sqrt((fi + 0.5) / 12.0) * radius * texel;
      let a = fi * 2.3999632 + 1.0;
      let o = vec2<f32>(cos(a), sin(a)) * r;
      let ro = vec2<f32>(o.x * rot.x - o.y * rot.y, o.x * rot.y + o.y * rot.x);
      filtered += textureSampleCompareLevel(local_shadow_maps, shadow_samp, uv + ro, layer, ref_z);
    }
    return mix(1.0, filtered / 12.0, params.y);
  }
  var lit = 0.0;
  for (var i = 0; i < 4; i = i + 1) {
    lit += textureSampleCompareLevel(
      local_shadow_maps, shadow_samp, uv + offs[i] * texel, layer, ndc.z,
    );
  }
  return mix(1.0, lit * 0.25, params.y);
}
