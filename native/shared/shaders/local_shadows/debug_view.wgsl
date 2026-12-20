// The local-light shadow debug view (renderer/local_light_shadows/debug_view.rs,
// issue #874): drawn over the finished picture, it shows the shadow term of the
// lamps alone, without their light, the sun, ambient occlusion or the contact
// term. The renderer puts material_helper.wgsl in front of this source, so the
// lookup is the one the lit passes make.
//
// Every pixel is put back into the world from the depth buffer; its normal is
// the depth's own slope (there is no normal buffer), which is what the helper's
// bias needs.

struct DebugViewParams {
  // The current (jittered) view-projection's inverse, as the depth was drawn.
  inv_vp: mat4x4<f32>,
  camera: vec4<f32>,
  // x = view (1 = shadow factor, 2 = cube faces), y = number of slots,
  // z = 1 when the target encodes sRGB, w = the legend's swatch size in pixels.
  words: vec4<u32>,
  // The slots to read (local_shadows.slots), up to eight.
  slots: array<vec4<u32>, 2>,
  // xy = the viewport's size in pixels.
  viewport: vec4<f32>,
};

@group(0) @binding(0) var debug_depth: texture_depth_2d;
@group(0) @binding(1) var<uniform> debug: DebugViewParams;
@group(0) @binding(2) var shadow_samp: sampler_comparison;

struct DebugVsOut {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> DebugVsOut {
  let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
  var out: DebugVsOut;
  out.position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  out.uv = uv;
  return out;
}

// No surface: a dark blue no shadow value and no face colour can take.
const DEBUG_SKY = vec3<f32>(0.08, 0.1, 0.32);

// One colour per cube face, in the maps' order +X, -X, +Y, -Y, +Z, -Z: the
// positive axes red, green and blue, the negative ones their complements.
fn debug_face_colour(face: u32) -> vec3<f32> {
  switch face {
    case 0u: { return vec3<f32>(1.0, 0.1, 0.1); }
    case 1u: { return vec3<f32>(0.0, 0.9, 0.9); }
    case 2u: { return vec3<f32>(0.1, 1.0, 0.1); }
    case 3u: { return vec3<f32>(0.9, 0.0, 0.9); }
    case 4u: { return vec3<f32>(0.1, 0.3, 1.0); }
    default: { return vec3<f32>(1.0, 0.9, 0.0); }
  }
}

fn debug_slot(i: u32) -> u32 {
  return debug.slots[i / 4u][i % 4u];
}

fn debug_world(px: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
  let p = clamp(px, vec2<i32>(0), dims - 1);
  let depth = textureLoad(debug_depth, p, 0);
  let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(dims);
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
  let world = debug.inv_vp * ndc;
  return vec4<f32>(world.xyz / world.w, depth);
}

// What a target that encodes sRGB stores as `c`: the bytes then read c * 255.
fn debug_out(c: vec3<f32>) -> vec4<f32> {
  if (debug.words.z == 0u) {
    return vec4<f32>(c, 1.0);
  }
  let lo = c / 12.92;
  let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
  return vec4<f32>(select(hi, lo, c <= vec3<f32>(0.04045)), 1.0);
}

@fragment
fn fs_main(in: DebugVsOut) -> @location(0) vec4<f32> {
  // The face view's legend: six swatches in face order, top left.
  if (debug.words.x == 2u) {
    let size = f32(debug.words.w);
    let at = in.uv * debug.viewport.xy - vec2<f32>(size * 0.5);
    if (at.x >= 0.0 && at.y >= 0.0 && at.y < size && at.x < size * 6.0) {
      let cell = u32(at.x / size);
      if (at.x - f32(cell) * size > size - 2.0) {
        return debug_out(vec3<f32>(0.0));
      }
      return debug_out(debug_face_colour(cell));
    }
  }

  let dims = vec2<i32>(textureDimensions(debug_depth));
  let px = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1);
  let centre = debug_world(px, dims);
  if (centre.w >= 1.0) {
    return debug_out(DEBUG_SKY);
  }
  let world = centre.xyz;
  // The normal from the depth's slope, on whichever side is nearer (a silhouette
  // must not lend its slope to the surface behind it).
  let xp = debug_world(px + vec2<i32>(1, 0), dims).xyz;
  let xm = debug_world(px - vec2<i32>(1, 0), dims).xyz;
  let yp = debug_world(px + vec2<i32>(0, 1), dims).xyz;
  let ym = debug_world(px - vec2<i32>(0, 1), dims).xyz;
  let dx = select(world - xm, xp - world, length(xp - world) < length(world - xm));
  let dy = select(world - ym, yp - world, length(yp - world) < length(world - ym));
  var n = cross(dx, dy);
  if (dot(n, n) < 1e-20) {
    n = debug.camera.xyz - world;
  }
  if (dot(n, debug.camera.xyz - world) < 0.0) {
    n = -n;
  }

  let count = debug.words.y;
  if (debug.words.x == 2u) {
    if (count == 0u) {
      return debug_out(vec3<f32>(0.0));
    }
    let slot = debug_slot(0u);
    let from_light = world - local_shadows.slots[slot].origin.xyz;
    if (length(from_light) > local_shadows.slots[slot].source.y) {
      return debug_out(vec3<f32>(0.0));
    }
    return debug_out(debug_face_colour(local_light_shadow_face(from_light)));
  }

  // The lamps' shadows together: the product of every lamp's term, so a
  // pixel is dark where any lamp is held back.
  var lit = 1.0;
  for (var i = 0u; i < count; i++) {
    lit *= local_light_shadow_slot(debug_slot(i), world, n);
  }
  return debug_out(vec3<f32>(lit));
}
