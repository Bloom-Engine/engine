// The light that grass leaves on the ground under it.
//
// Blades by the hundred thousand can't be drawn into the shadow maps, and need not be: what the
// eye sees of their shadow is mostly that the ground between them is darker. This is that
// darkening, for the GROUND's material:
//
//   #include "common/shadows.wgsl"
//   #include "common/grass_ground.wgsl"
//
//   let area = ...;  // one-sided blade area over a square metre of ground, in square metres
//   let sun  = sample_sun_shadow_n(world, n) * grass_ground_sun(area, world, 1.0);
//   let sky  = ambient * grass_ground_sky(area);
//
// `area` is blades per square metre x blade width x blade height (x 0.5 for a blade that tapers
// to a point): 400 blades of 5 mm x 12 cm, tapering, are 0.12; a dense meadow has 2 to 4. Where
// only the share `c` of ground that is covered as seen from above is known, `-k * log(1 - c)`
// with a k fitted by eye is the right shape.
//
// The arithmetic. An upright blade of one-sided area a, turned any way, throws a shadow on level
// ground of (2 / pi) * a * tan(z) on average, z being the sun's angle from overhead. Blades that
// stand at random leave the share exp(-total) of the ground lit. The sky is the same over all
// directions, by their cosine; `grass_ground_sky` is a fit to that integral, good to 0.013 for
// areas up to 6. Both are for level ground and the sun in `view.sun_dir`.

// The share of the sun that reaches the ground, anywhere.
fn grass_sun_through(area: f32) -> f32 {
  let up = clamp(normalize(view.sun_dir.xyz).y, 0.1, 1.0);
  let tan_z = sqrt(1.0 - up * up) / up;
  return exp(-0.6366 * max(area, 0.0) * tan_z);
}

// The same, to multiply `sample_sun_shadow`'s result by. `blades_cast` is 1 where the grass casts
// into the first cascade (setMaterialCastsShadow(grass, 1, ...)) and 0 where it casts nothing.
//
// The real shadow ends at the first cascade's end: sample_sun_shadow blends into the second, which
// holds no grass, over the last tenth. With w the first cascade's part in that blend, the ground is
// lit by w * T + (1 - w) on average from the real shadow; this returns what is missing to T. So the
// average is T on both sides and in between, and there is no edge.
fn grass_ground_sun(area: f32, world_pos: vec3<f32>, blades_cast: f32) -> f32 {
  let through = grass_sun_through(area);
  var w = 0.0;
  if (view.dir_light_count.y >= 0.5) {
    let split = view.shadow_splits.x;
    w = clamp((split - shadow_view_depth(world_pos)) / max(split * 0.1, 0.0001), 0.0, 1.0);
  }
  return through / mix(1.0, through, w * blades_cast);
}

// The share of the sky's light that reaches the ground.
fn grass_ground_sky(area: f32) -> f32 {
  let a = max(area, 0.0);
  return exp(-0.82 * a / (1.0 + 0.19 * a));
}
