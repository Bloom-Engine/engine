// Cascaded shadow maps — 3-cascade PCF sampling for the material path.
//
// Depends on material_abi.wgsl for PerView.shadow_cascades, shadow_splits,
// camera_pos, and the three shadow_tex_N depth samplers.
//
// Cascade selection uses the same positive view-space depth as the camera
// frustum slices fitted by ShadowMap::compute_cascade_vps. A spherical-distance
// selector can choose a tight cascade whose fitted XY footprint does not cover
// a receiver near the side of the camera, truncating otherwise valid shadows
// when the camera turns. Cross-cascade blending hides the remaining resolution
// transition at split boundaries. This mirrors the deferred core path
// (renderer/shaders/core.rs::sample_shadow), so the material-shaded surfaces
// (terrain, grass, trees, water) match the rest of the scene.

// Sample a single cascade with a 4-tap rotated-grid PCF kernel. The kernel
// softens the edge a touch and hides per-texel crawl without the cost of a
// full Poisson disk.
fn sample_shadow_cascade(
  cascade_idx: u32, world_pos: vec3<f32>, outside_value: f32,
) -> f32 {
  let light_clip = view.shadow_cascades[cascade_idx]
                 * vec4<f32>(world_pos, 1.0);
  let light_ndc = light_clip.xyz / light_clip.w;

  // A selected cascade miss is lit. During cross-cascade blending the
  // caller instead supplies the valid current-cascade value: the next
  // fitted slice is not required to cover the inner part of the blend
  // zone, especially while a translation-slack fit is retained.
  if (abs(light_ndc.x) > 1.0 || abs(light_ndc.y) > 1.0
      || light_ndc.z < 0.0  || light_ndc.z > 1.0) {
    return outside_value;
  }

  let uv = vec2<f32>(
    light_ndc.x * 0.5 + 0.5,
    1.0 - (light_ndc.y * 0.5 + 0.5),
  );
  // The last cascade's shadows fade out over its outer tenth instead of
  // ending at its edge (the far layer's box, or the shadow distance).
  let edge_fade = select(0.0,
    smoothstep(0.9, 1.0, max(abs(light_ndc.x), abs(light_ndc.y))), cascade_idx == 2u);
  var dims: vec2<u32>;
  switch (cascade_idx) {
    case 0u: { dims = textureDimensions(shadow_tex_0); }
    case 1u: { dims = textureDimensions(shadow_tex_1); }
    default: { dims = textureDimensions(shadow_tex_2); }
  }
  let texel = vec2<f32>(1.0 / f32(dims.x), 1.0 / f32(dims.y));

  // Receiver bias against acne: two shadow texels of world distance along the
  // light axis, turned into NDC depth through the cascade's own projection (the
  // z row of an ortho VP is 1 / its depth range). The cascade's world radius is
  // about its split distance, as in core.rs::sample_shadow. A constant NDC bias
  // (0.001 until now) is a distance that grows with the pancake volume: with a
  // 600 m ground plane in the scene bounds it reached half a metre, so casters
  // that close to a receiver stopped counting and shadows leaked through decks
  // and thin walls. Two texels rather than the deferred path's one, because this
  // path has no receiver normal offset.
  var fit_r = view.shadow_splits.z;
  if (cascade_idx == 0u) { fit_r = view.shadow_splits.x; }
  else if (cascade_idx == 1u) { fit_r = view.shadow_splits.y; }
  let vp_c = view.shadow_cascades[cascade_idx];
  let ndc_per_m = length(vec3<f32>(vp_c[0][2], vp_c[1][2], vp_c[2][2]));
  let ref_depth = light_ndc.z - (2.0 * fit_r / f32(dims.x)) * 2.0 * ndc_per_m;

  if (view.sun_color.w > 0.0) {
    return mix(sample_shadow_cascade_penumbra(cascade_idx, uv, ref_depth, vec2<f32>(dims)),
               1.0, edge_fade);
  }
  var offs = array<vec2<f32>, 4>(
    vec2<f32>(-0.5, -0.5), vec2<f32>( 0.5, -0.5),
    vec2<f32>(-0.5,  0.5), vec2<f32>( 0.5,  0.5),
  );
  var result: f32 = 0.0;
  for (var i: i32 = 0; i < 4; i = i + 1) {
    let suv = uv + offs[i] * texel;
    // wgpu doesn't let us index depth-texture arrays yet — branch.
    switch (cascade_idx) {
      case 0u: { result += textureSampleCompareLevel(shadow_tex_0, shadow_samp, suv, ref_depth); }
      case 1u: { result += textureSampleCompareLevel(shadow_tex_1, shadow_samp, suv, ref_depth); }
      default: { result += textureSampleCompareLevel(shadow_tex_2, shadow_samp, suv, ref_depth); }
    }
  }
  return mix(result * 0.25, 1.0, edge_fade);
}

// ---- A light with a size (view.sun_color.w: the tangent of its angular
// diameter, set by set_sun_angular_diameter; 0 = off). The same filter as the
// deferred path's sample_cascade_penumbra (renderer/shaders/core.rs holds the
// explanation): find the caster over the receiver, widen the filter with the
// distance to it, and move the lookup by that distance times the light's turn
// since a held map was drawn.
fn shadow_depth_at(cascade_idx: u32, px: vec2<i32>) -> f32 {
  switch (cascade_idx) {
    case 0u: { return textureLoad(shadow_tex_0, px, 0); }
    case 1u: { return textureLoad(shadow_tex_1, px, 0); }
    default: { return textureLoad(shadow_tex_2, px, 0); }
  }
}
fn shadow_compare_at(cascade_idx: u32, uv: vec2<f32>, ref_depth: f32) -> f32 {
  switch (cascade_idx) {
    case 0u: { return textureSampleCompareLevel(shadow_tex_0, shadow_samp, uv, ref_depth); }
    case 1u: { return textureSampleCompareLevel(shadow_tex_1, shadow_samp, uv, ref_depth); }
    default: { return textureSampleCompareLevel(shadow_tex_2, shadow_samp, uv, ref_depth); }
  }
}
fn sample_shadow_cascade_penumbra(
  cascade_idx: u32, shadow_uv: vec2<f32>, depth_ref: f32, dims: vec2<f32>,
) -> f32 {
  let vp = view.shadow_cascades[cascade_idx];
  let ndc_per_m = length(vec3<f32>(vp[0][2], vp[1][2], vp[2][2]));
  let uv_per_m = 0.5 * length(vec3<f32>(vp[0][0], vp[1][0], vp[2][0]));
  let turn_clip = vp * vec4<f32>(normalize(view.sun_dir.xyz), 0.0);
  let turn = vec2<f32>(turn_clip.x * 0.5, -turn_clip.y * 0.5);
  let k = view.sun_color.w;
  let h = fract(sin(dot(floor(shadow_uv * dims), vec2<f32>(12.9898, 78.233))) * 43758.5453);
  let ang = h * 6.2831853;
  let rot = vec2<f32>(cos(ang), sin(ang));
  let search = clamp(0.5 * k * (depth_ref / ndc_per_m) * uv_per_m * dims.x, 2.0, 12.0);
  let px_max = vec2<i32>(dims) - vec2<i32>(1);
  var sum = 0.0;
  var count = 0.0;
  for (var i = 0; i < 8; i = i + 1) {
    let fi = f32(i);
    let r = sqrt((fi + 0.5) / 8.0) * search;
    let a = fi * 2.3999632;
    let o = vec2<f32>(cos(a), sin(a)) * r;
    let ro = vec2<f32>(o.x * rot.x - o.y * rot.y, o.x * rot.y + o.y * rot.x);
    let px = clamp(vec2<i32>(shadow_uv * dims + ro), vec2<i32>(0), px_max);
    let d = shadow_depth_at(cascade_idx, px);
    if (d < depth_ref) {
      sum += d;
      count += 1.0;
    }
  }
  let texel = 1.0 / dims;
  var uv = shadow_uv;
  var radius = 1.0;
  var ref_wide = depth_ref;
  if (count > 0.5) {
    let gap_m = max(depth_ref - sum / count, 0.0) / ndc_per_m;
    uv = shadow_uv + turn * gap_m;
    radius = clamp(0.5 * k * gap_m * uv_per_m * dims.x, 1.0, 16.0);
    ref_wide = depth_ref - (radius - 1.0) * 0.6 * ndc_per_m / (uv_per_m * dims.x);
  }
  // (plain light or umbra: four taps of one texel, as in the deferred path)
  if (count < 0.5 || (count > 7.5 && radius <= search * 0.9)) {
    let hx = 0.5 * texel.x;
    let hy = 0.5 * texel.y;
    return 0.25 * (shadow_compare_at(cascade_idx, uv + vec2<f32>(-hx, -hy), ref_wide)
                 + shadow_compare_at(cascade_idx, uv + vec2<f32>(hx, -hy), ref_wide)
                 + shadow_compare_at(cascade_idx, uv + vec2<f32>(-hx, hy), ref_wide)
                 + shadow_compare_at(cascade_idx, uv + vec2<f32>(hx, hy), ref_wide));
  }
  let rx = vec2<f32>(rot.x, rot.y) * texel.x * radius;
  let ry = vec2<f32>(-rot.y, rot.x) * texel.y * radius;
  var lit = 0.0;
  // twelve taps on a golden-angle spiral (a material shader's budget)
  for (var i = 0; i < 12; i = i + 1) {
    let fi = f32(i);
    let r = sqrt((fi + 0.5) / 12.0);
    let a = fi * 2.3999632 + 1.0;
    lit += shadow_compare_at(cascade_idx, uv + rx * (cos(a) * r) + ry * (sin(a) * r), ref_wide);
  }
  return lit / 12.0;
}

fn shadow_view_depth(world_pos: vec3<f32>) -> f32 {
  let view_pos = view.shadow_view * vec4<f32>(world_pos, 1.0);
  return max(-view_pos.z, 0.0);
}

// Game-shader entry point. Picks the fitted view-depth cascade, blends across
// the boundary, and returns a shadow factor in [0, 1]
// (1 = fully lit, 0 = fully shadowed). Use this from custom materials (grass,
// tree, terrain, water) that want to receive the directional sun shadow with
// one line. Requires `view` (PerView) to be in scope — any shader that
// includes material_abi.wgsl already has it.
fn sample_sun_shadow(world_pos: vec3<f32>) -> f32 {
  // dir_light_count.y carries the shadows-enabled flag (mirrors the core
  // path's sample_shadow gate; shadow_splits.w is the TSR mip-LOD bias, so
  // it can't double as a flag): disabled shadows must read fully lit, not
  // project through stale cascade VPs whose garbage NDC reads as occluded.
  if (view.dir_light_count.y < 0.5) {
    return 1.0;
  }
  let view_depth = shadow_view_depth(world_pos);

  var cascade = 2u;
  if (view_depth <= view.shadow_splits.x) {
    cascade = 0u;
  } else if (view_depth <= view.shadow_splits.y) {
    cascade = 1u;
  }

  // A retained fit can leave the selected cascade just short of an offset
  // receiver while the next, wider cascade still covers it. Use a negative
  // sentinel for an out-of-fit sample and hand off only in that rare case;
  // valid receivers keep the same single PCF sample as before.
  var shadow_val = sample_shadow_cascade(cascade, world_pos, -1.0);
  for (var handoff = 0; handoff < 2 && shadow_val < 0.0; handoff = handoff + 1) {
    if (cascade >= 2u) {
      return 1.0;
    }
    cascade = cascade + 1u;
    shadow_val = sample_shadow_cascade(cascade, world_pos, -1.0);
  }
  if (shadow_val < 0.0) {
    return 1.0;
  }

  // Blend into the next cascade over the last 10% of this cascade's range so
  // the transition is a soft gradient rather than a hard line that the camera
  // drags across the scene.
  var split_near = 0.0;
  var split_far = view.shadow_splits.x;
  if (cascade == 1u) {
    split_near = view.shadow_splits.x;
    split_far  = view.shadow_splits.y;
  } else if (cascade == 2u) {
    split_near = view.shadow_splits.y;
    split_far  = view.shadow_splits.z;
  }
  let blend_zone = (split_far - split_near) * 0.1;
  let dist_to_edge = split_far - view_depth;
  if (cascade < 2u && dist_to_edge < blend_zone) {
    let next_val = sample_shadow_cascade(cascade + 1u, world_pos, shadow_val);
    let t = clamp(dist_to_edge / blend_zone, 0.0, 1.0);
    return mix(next_val, shadow_val, t);
  }
  return shadow_val;
}

// Normal-offset variant — use this when the surface normal is available
// (it always is in a lit material shader). Offsets the receiver position
// along the geometric normal by ~1.5 cascade texels before projecting,
// which kills the full-face acne a constant depth bias can't cover on
// steep slopes and vertical walls (a wall at 40° sun incidence spans
// several texels of depth across one shadow texel — the deferred core
// path learned this the hard way; see core.rs::sample_shadow). Now that
// material-path geometry (building, terrain, trees) casts into the
// cascades, every material surface is a potential self-receiver and
// needs the same treatment.
fn sample_sun_shadow_n(world_pos: vec3<f32>, geo_n: vec3<f32>) -> f32 {
  if (view.dir_light_count.y < 0.5) {
    return 1.0;
  }
  let view_depth = shadow_view_depth(world_pos);
  var cascade = 2u;
  if (view_depth <= view.shadow_splits.x) {
    cascade = 0u;
  } else if (view_depth <= view.shadow_splits.y) {
    cascade = 1u;
  }
  // World-space size of one shadow texel in this cascade: the ortho span
  // is ~2×split distance, mapped across the cascade map's width.
  // textureDimensions keeps this honest if CASCADE_MAP_SIZE changes.
  //
  // Near a split boundary sample_sun_shadow blends in the NEXT cascade.
  // Both maps must compare the same receiver position: abruptly switching to
  // the next cascade's larger normal offset creates two displaced edges and a
  // camera-following dark/light stroke. Interpolate the world-space offset
  // continuously across the same blend interval instead.
  var split_far = view.shadow_splits.z;
  if (cascade == 0u) { split_far = view.shadow_splits.x; }
  else if (cascade == 1u) { split_far = view.shadow_splits.y; }
  var split_near = 0.0;
  if (cascade == 1u) { split_near = view.shadow_splits.x; }
  else if (cascade == 2u) { split_near = view.shadow_splits.y; }
  let blend_zone = (split_far - split_near) * 0.1;
  let dist_to_edge = split_far - view_depth;
  var receiver_fit = split_far;
  if (cascade < 2u && dist_to_edge < blend_zone) {
    var next_fit = view.shadow_splits.z;
    if (cascade == 0u) { next_fit = view.shadow_splits.y; }
    let toward_next = clamp(1.0 - dist_to_edge / blend_zone, 0.0, 1.0);
    receiver_fit = mix(receiver_fit, next_fit, toward_next);
  }
  let map_dim = f32(textureDimensions(shadow_tex_0).x);
  let texel_ws = (2.0 * receiver_fit) / map_dim;
  // Slope-adaptive: at grazing sun incidence one shadow texel spans many
  // times its footprint in receiver depth, so the fixed 1.5-texel offset
  // still stripes walls that run nearly parallel to the light and distant
  // hillsides in the coarse cascade. Grow the offset as n·l falls off
  // (up to ~4.5 texels when fully grazing).
  let ndl = clamp(dot(normalize(geo_n), normalize(view.sun_dir.xyz)), 0.0, 1.0);
  let slope_boost = 1.0 + 2.0 * (1.0 - ndl);
  let offset_pos = world_pos + normalize(geo_n) * texel_ws * 1.5 * slope_boost;
  return sample_sun_shadow(offset_pos);
}

// ---- Back-compat shims -----------------------------------------------------
// Older callers selected a cascade from view-space depth then sampled it.
// Cascade selection now lives inside sample_sun_shadow (using the same depth),
// so these just forward — kept so any shader still including the old names
// keeps compiling.
fn select_cascade(view_space_depth: f32) -> u32 {
  let d = abs(view_space_depth);
  if (d < view.shadow_splits.x) { return 0u; }
  if (d < view.shadow_splits.y) { return 1u; }
  return 2u;
}

fn shadow(world_pos: vec3<f32>, view_space_depth: f32) -> f32 {
  return sample_sun_shadow(world_pos);
}
