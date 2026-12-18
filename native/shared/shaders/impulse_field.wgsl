// Phase 7 — impulse field update compute shader.
//
// Input:  `src` — last frame's R32Float field (world-space top-down).
//         `info` — world bounds, decay factor, queued splats.
// Output: `dst` — this frame's field.
//
// Per texel: value = min(previous * decay + sum(splat strength × (1-d/r)²), 1).
// The clamp keeps repeated splats at the same spot (a player wading
// through water submits one every few frames) from accumulating far
// past 1.0 — an unclamped field takes seconds of decay to drop back
// under 1.0, which reads as a stuck full-strength splat.

struct Splat {
  pos:      vec2<f32>,  // world xz
  radius:   f32,
  strength: f32,
};

struct Info {
  world_min:   vec2<f32>,
  world_size:  vec2<f32>,
  decay:       f32,
  splat_count: u32,
  shift:       vec2<i32>,
  splats:      array<Splat, 48>,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> info: Info;

// A bit per splat keeps the addition order independent of which lane finishes first.
var<workgroup> tile_splats: array<atomic<u32>, 2>;

fn world_at(pixel: vec2<u32>, dims: vec2<u32>) -> vec2<f32> {
  let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(dims);
  return info.world_min + uv * info.world_size;
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>,
           @builtin(workgroup_id) tile: vec3<u32>,
           @builtin(local_invocation_index) lane: u32) {
  let dims = textureDimensions(src);
  if (info.splat_count > 0u) {
    if (lane < 2u) { atomicStore(&tile_splats[lane], 0u); }
    workgroupBarrier();
    if (lane < info.splat_count) {
      let s = info.splats[lane];
      let first = tile.xy * 8u;
      let lo = world_at(first, dims);
      let hi = world_at(first + vec2<u32>(7u), dims);
      let nearest = clamp(s.pos, lo, hi);
      if (distance(nearest, s.pos) <= s.radius) {
        atomicOr(&tile_splats[lane / 32u], 1u << (lane % 32u));
      }
    }
    workgroupBarrier();
  }
  if (any(gid.xy >= dims)) { return; }

  // Only the overlap survives a camera move.
  let old = vec2<i32>(gid.xy) + info.shift;
  var value = 0.0;
  if (all(old >= vec2<i32>(0)) && all(old < vec2<i32>(dims))) {
    value = textureLoad(src, old, 0).r * info.decay;
  }

  if (info.splat_count > 0u) {
    let world = world_at(gid.xy, dims);
    for (var word = 0u; word < 2u; word++) {
      var bits = atomicLoad(&tile_splats[word]);
      while (bits != 0u) {
        let s = info.splats[word * 32u + firstTrailingBit(bits)];
        bits &= bits - 1u;
        let d = distance(world, s.pos);
        if (d < s.radius) {
          let falloff = 1.0 - d / s.radius;
          value = value + s.strength * falloff * falloff;
        }
      }
    }
  }

  textureStore(dst, vec2<i32>(gid.xy), vec4<f32>(min(value, 1.0), 0.0, 0.0, 0.0));
}
