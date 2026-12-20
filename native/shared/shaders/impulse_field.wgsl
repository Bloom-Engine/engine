// Phase 7 — impulse field update compute shader.
//
// Input:  `src` — last frame's field (world-space top-down).
//         `vel_src` — last frame's spring velocity.
//         `info` — world bounds, decay factors, the spring's step, queued splats.
//         `bodies` — the live interactors.
// Output: `dst` — this frame's field, `vel_dst` — this frame's spring velocity.
//
// Lanes of the field:
//   r  value = min(previous * decay + sum(splat strength × (1-d/r)²), 1).
//      The clamp keeps repeated splats at the same spot (a player wading
//      through water submits one every few frames) from accumulating far
//      past 1.0 — an unclamped field takes seconds of decay to drop back
//      under 1.0, which reads as a stuck full-strength splat.
//   g  trample memory = min(previous * memory decay + sum(trample × dt × (1-d/r)²), 1).
//   ba the bush spring's displacement in x and z. Its target is the push away from every
//      body covering the texel, (1 - d/r) along the direction away from the body's axis,
//      plus the push down the splat lane's slope, at most 1 long. The spring follows the
//      target with the exact damped step.
//
// Interactors are capsules seen from above: their height is ignored here (materials push
// in 3D with `interactor_push`).
//
// `tiles` gets one texel per 8 x 8 workgroup: which current (xy) and previous (zw) bodies
// reach the tile from above, so a vertex tests only those.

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
  spring:      vec4<f32>,  // (x, v) about the target times [[x, y], [z, w]]
  memory:      vec4<f32>,  // x = memory decay, y = seconds this frame
  splats:      array<Splat, 48>,
};

struct Body {
  a: vec4<f32>,  // xyz end + radius
  b: vec4<f32>,  // xyz end + trample a second
};

struct Bodies {
  count:    vec4<u32>,
  rect:      vec4<f32>,
  prev_rect: vec4<f32>,
  current:  array<Body, 64>,
  previous: array<Body, 64>,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> info: Info;
@group(0) @binding(3) var vel_src: texture_2d<f32>;
@group(0) @binding(4) var vel_dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(5) var<uniform> bodies: Bodies;
@group(0) @binding(6) var tiles: texture_storage_2d<rgba32uint, write>;

// A bit per splat (words 0, 1), per body (words 2, 3) and per previous body (4, 5) keeps
// the addition order independent of which lane finishes first.
var<workgroup> tile_bits: array<atomic<u32>, 6>;

// Whether a capsule's box seen from above meets the box from lo to hi.
fn body_meets(body: Body, lo: vec2<f32>, hi: vec2<f32>) -> bool {
  let r = body.a.w;
  let bmin = min(body.a.xz, body.b.xz) - vec2<f32>(r);
  let bmax = max(body.a.xz, body.b.xz) + vec2<f32>(r);
  return all(bmin <= hi) && all(bmax >= lo);
}

fn world_at(pixel: vec2<u32>, dims: vec2<u32>) -> vec2<f32> {
  let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(dims);
  return info.world_min + uv * info.world_size;
}

// From `p` to the nearest point of the body's axis seen from above.
fn body_offset(p: vec2<f32>, body: Body) -> vec2<f32> {
  let ab = body.b.xz - body.a.xz;
  let len2 = dot(ab, ab);
  var t = 0.0;
  if (len2 > 0.0) { t = clamp(dot(p - body.a.xz, ab) / len2, 0.0, 1.0); }
  return p - (body.a.xz + t * ab);
}

// Last frame's splat lane at `p`, held at the window's edge.
fn splat_at(p: vec2<i32>, dims: vec2<i32>) -> f32 {
  return textureLoad(src, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
}

fn splat_push(old: vec2<i32>, dims: vec2<i32>, strength: f32) -> vec2<f32> {
  // Change per metre by central differences: a texel is world_size / dims metres.
  let per_m = 0.5 * vec2<f32>(dims) / info.world_size;
  let slope = -per_m * vec2<f32>(
    splat_at(old + vec2<i32>(1, 0), dims) - splat_at(old - vec2<i32>(1, 0), dims),
    splat_at(old + vec2<i32>(0, 1), dims) - splat_at(old - vec2<i32>(0, 1), dims));
  let len = length(slope);
  if (len < 1e-6) { return vec2<f32>(0.0); }
  return slope / len * strength * smoothstep(0.0, 0.1, len);
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>,
           @builtin(workgroup_id) tile: vec3<u32>,
           @builtin(local_invocation_index) lane: u32) {
  let dims = textureDimensions(src);
  let body_count = bodies.count.x;
  let any_work = info.splat_count > 0u || body_count > 0u || bodies.count.y > 0u;
  if (any_work) {
    if (lane < 6u) { atomicStore(&tile_bits[lane], 0u); }
    workgroupBarrier();
    let first = tile.xy * 8u;
    let lo = world_at(first, dims);
    let hi = world_at(first + vec2<u32>(7u), dims);
    // The whole tile, edges included, and a millimetre more for rounding.
    let texel = info.world_size / vec2<f32>(dims);
    let tile_lo = lo - 0.5 * texel - vec2<f32>(1e-3);
    let tile_hi = hi + 0.5 * texel + vec2<f32>(1e-3);
    if (lane < info.splat_count) {
      let s = info.splats[lane];
      let nearest = clamp(s.pos, lo, hi);
      if (distance(nearest, s.pos) <= s.radius) {
        atomicOr(&tile_bits[lane / 32u], 1u << (lane % 32u));
      }
    }
    if (lane < body_count && body_meets(bodies.current[lane], tile_lo, tile_hi)) {
      atomicOr(&tile_bits[2u + lane / 32u], 1u << (lane % 32u));
    }
    if (lane < bodies.count.y && body_meets(bodies.previous[lane], tile_lo, tile_hi)) {
      atomicOr(&tile_bits[4u + lane / 32u], 1u << (lane % 32u));
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    var mask = vec4<u32>(0u);
    if (any_work) {
      mask = vec4<u32>(atomicLoad(&tile_bits[2]), atomicLoad(&tile_bits[3]),
                       atomicLoad(&tile_bits[4]), atomicLoad(&tile_bits[5]));
    }
    textureStore(tiles, vec2<i32>(tile.xy), mask);
  }
  if (any(gid.xy >= dims)) { return; }

  // Only the overlap survives a camera move.
  let old = vec2<i32>(gid.xy) + info.shift;
  var field = vec4<f32>(0.0);
  var vel = vec2<f32>(0.0);
  if (all(old >= vec2<i32>(0)) && all(old < vec2<i32>(dims))) {
    field = textureLoad(src, old, 0);
    vel = textureLoad(vel_src, old, 0).xy;
  }
  var value = field.r * info.decay;
  var memory = field.g * info.memory.x;
  // The splats drive the spring too: downhill on last frame's splat lane, by its strength,
  // fading out below a slope of 0.1 a metre (as impulse_push). Pressed points then swing
  // smoothly; the splat lane itself is unchanged.
  var target_push = vec2<f32>(0.0);
  if (value > 0.0) {
    target_push = splat_push(old, vec2<i32>(dims), value);
  }

  if (any_work) {
    let world = world_at(gid.xy, dims);
    for (var word = 0u; word < 2u; word++) {
      var bits = atomicLoad(&tile_bits[word]);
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
    for (var word = 2u; word < 4u; word++) {
      var bits = atomicLoad(&tile_bits[word]);
      while (bits != 0u) {
        let body = bodies.current[(word - 2u) * 32u + firstTrailingBit(bits)];
        bits &= bits - 1u;
        let away = body_offset(world, body);
        let d = length(away);
        let r = body.a.w;
        if (d < r) {
          let cover = 1.0 - d / r;
          memory = memory + body.b.w * info.memory.y * cover * cover;
          if (d > 1e-5) { target_push = target_push + away / d * cover; }
        }
      }
    }
  }
  let reach = length(target_push);
  if (reach > 1.0) { target_push = target_push / reach; }

  // The exact damped step about the target, the same at any frame rate.
  let m = info.spring;
  let x = field.ba - target_push;
  let next_x = target_push + m.x * x + m.y * vel;
  let next_v = m.z * x + m.w * vel;

  textureStore(dst, vec2<i32>(gid.xy),
               vec4<f32>(min(value, 1.0), min(memory, 1.0), next_x));
  textureStore(vel_dst, vec2<i32>(gid.xy), vec4<f32>(next_v, 0.0, 0.0));
}
