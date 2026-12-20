// The impulse field's bend of a built-in model (setModelImpulseBend, docs/impulse-field.md):
// the scene pass's vertex stage and the sun shadow pass call the same function, so a bent
// bush and its shadow agree.
//
// Bindings 20 to 23 of group 1, for the vertex stage (the cutout shadow shader moves them to
// group 2):
//   bend_field, bend_field_prev  the field this frame and last (r splats, g memory, ba spring)
//   bend_bodies                  the live interactors and both windows
//   bend_tiles                   which bodies reach each 8 x 8 texel tile
struct BendBody {
    a: vec4<f32>,  // xyz end + radius
    b: vec4<f32>,  // xyz end + trample
};
struct BendBodies {
    count:     vec4<u32>,
    rect:      vec4<f32>,
    prev_rect: vec4<f32>,
    current:   array<BendBody, 64>,
    previous:  array<BendBody, 64>,
};
@group(1) @binding(20) var bend_field: texture_2d<f32>;
@group(1) @binding(21) var bend_field_prev: texture_2d<f32>;
@group(1) @binding(22) var<uniform> bend_bodies: BendBodies;
@group(1) @binding(23) var bend_tiles: texture_2d<u32>;

// (No local is called `out`: the GPU-driven scene shader rewrites `return out;`.)
// The field at `xz`, bilinear, and the splat lane's push: downhill, scaled by its strength,
// fading out below a slope of 0.1 a metre. Both from the same four texels.
struct BendSample {
    field: vec4<f32>,
    push: vec2<f32>,
};

fn bend_sample(tex: texture_2d<f32>, rect: vec4<f32>, xz: vec2<f32>) -> BendSample {
    var sampled = BendSample(vec4<f32>(0.0), vec2<f32>(0.0));
    let uv = (xz - rect.xy) * rect.zw;
    if (any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { return sampled; }
    let dims = vec2<i32>(textureDimensions(tex, 0));
    let p = uv * vec2<f32>(dims) - 0.5;
    let i = vec2<i32>(floor(p));
    let a = max(i, vec2<i32>(0));
    let b = min(i + vec2<i32>(1), dims - vec2<i32>(1));
    let f = fract(p);
    let t00 = textureLoad(tex, a, 0);
    let t10 = textureLoad(tex, vec2<i32>(b.x, a.y), 0);
    let t01 = textureLoad(tex, vec2<i32>(a.x, b.y), 0);
    let t11 = textureLoad(tex, b, 0);
    sampled.field = mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y);
    // Change per metre: a texel is 1 / (rect.z * dims) metres.
    let per_m = rect.z * f32(dims.x);
    let slope = -per_m * vec2<f32>(mix(t10.r - t00.r, t11.r - t01.r, f.y),
                                   mix(t01.r - t00.r, t11.r - t10.r, f.x));
    let len = length(slope);
    if (len > 1e-6) {
        sampled.push = slope / len * sampled.field.r * smoothstep(0.0, 0.1, len);
    }
    return sampled;
}

fn bend_push_one(p: vec3<f32>, body: BendBody) -> vec3<f32> {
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

// Out of every body (last frame's list when `previous`), testing only those reaching the tile.
fn bend_bodies_push(p: vec3<f32>, previous: bool) -> vec3<f32> {
    var bits = vec4<u32>(0xffffffffu);
    let uv = (p.xz - bend_bodies.rect.xy) * bend_bodies.rect.zw;
    if (all(uv >= vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0))) {
        let dims = vec2<i32>(textureDimensions(bend_tiles, 0));
        bits = textureLoad(bend_tiles, min(vec2<i32>(uv * vec2<f32>(dims)), dims - vec2<i32>(1)), 0);
    }
    let count = min(select(bend_bodies.count.x, bend_bodies.count.y, previous), 64u);
    var push = vec3<f32>(0.0);
    for (var word = 0u; word < 2u; word++) {
        var b = select(bits[word], bits[word + 2u], previous);
        while (b != 0u) {
            let i = word * 32u + firstTrailingBit(b);
            b &= b - 1u;
            if (i < count) {
                if (previous) {
                    push += bend_push_one(p, bend_bodies.previous[i]);
                } else {
                    push += bend_push_one(p, bend_bodies.current[i]);
                }
            }
        }
    }
    return push;
}

// The world offset of a vertex at `world`, `root_y` the model's root height:
//   weight  (height above the root / bend.y)², at most 1, so the root stays put;
//   lean    bend.x metres at full push, from the bush spring and the splats' slope;
//   flatten down by bend.x times the stronger of the splat field and the trample memory,
//           never more than 70% of the vertex's height;
//   bodies  out of the live interactors, in metres.
fn impulse_bend_world(world: vec3<f32>, root_y: f32, bend: vec2<f32>, previous: bool) -> vec3<f32> {
    let h = max(world.y - root_y, 0.0);
    let w = clamp(h / max(bend.y, 1e-3), 0.0, 1.0);
    let weight = w * w;
    if (weight <= 0.0) { return vec3<f32>(0.0); }
    var at: BendSample;
    if (previous) {
        at = bend_sample(bend_field_prev, bend_bodies.prev_rect, world.xz);
    } else {
        at = bend_sample(bend_field, bend_bodies.rect, world.xz);
    }
    let lean = bend.x * (at.field.ba + at.push);
    let down = min(bend.x * max(at.field.r, at.field.g), 0.7 * h);
    return weight * (vec3<f32>(lean.x, -down, lean.y) + bend_bodies_push(world, previous));
}

// The same offset in the model's local space (uniform scale and rotation, as the wind),
// for this frame's position and last frame's.
fn impulse_bend_local(local: vec3<f32>, prev_local: vec3<f32>, model: mat4x4<f32>,
                      bend: vec2<f32>) -> array<vec3<f32>, 2> {
    let s2 = max(dot(model[0].xyz, model[0].xyz), 1e-8);
    let to_local = mat3x3<f32>(model[0].xyz, model[1].xyz, model[2].xyz);
    let now = impulse_bend_world((model * vec4<f32>(local, 1.0)).xyz, model[3].y, bend, false);
    let before = impulse_bend_world((model * vec4<f32>(prev_local, 1.0)).xyz, model[3].y, bend, true);
    return array<vec3<f32>, 2>(local + (now * to_local) / s2, prev_local + (before * to_local) / s2);
}
