// Which faces of a hair ribbon the picture shows, step by step (renderer/strand_faces.rs).
//
// `cs_pose` poses the triangles of each step as the hair's vertex stage does and notes the faces
// they can show. `cs_collect` keeps a step for a face where a step within a row of the map shows
// it, and writes the triangles kept as one index list for each face.

struct Draw {
    mvp: mat4x4<f32>,
    model: mat4x4<f32>,
    prev_mvp: mat4x4<f32>,
    model_tint: vec4<f32>,
    misc: vec4<f32>,
};
struct Joints {
    matrices: array<mat4x4<f32>, 1024>,
};
struct Params {
    // Half the picture, in pixels.
    half_size: vec2<f32>,
    // How far from a triangle the pixels that read its samples can be, as `Step`'s lengths.
    reach: f32,
    // Pixels the rounding of a world position can move a corner by, a metre from the camera and
    // for each metre from the origin.
    rounding: f32,
    steps: u32,
    // Where this draw's part of each buffer begins.
    shown_at: u32,
    indices_at: u32,
    arguments_at: u32,
};
struct Step {
    corners: array<u32, 6>,
    ribbon: u32,
    from_length: f32,
    to_length: f32,
};

@group(0) @binding(0) var<uniform> u: Draw;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<uniform> joints: Joints;
// `Vertex3D`, 24 floats each.
@group(0) @binding(3) var<storage, read> vertices: array<f32>;
@group(0) @binding(4) var<storage, read> steps: array<Step>;
@group(0) @binding(5) var<storage, read_write> shown: array<u32>;
@group(0) @binding(6) var<storage, read_write> indices: array<u32>;
@group(0) @binding(7) var<storage, read_write> arguments: array<atomic<u32>>;

const FRONT: u32 = 1u;
const BACK: u32 = 2u;
const BOTH: u32 = 3u;
// Steps looked at to either side; where more lie within reach, both faces are kept.
const MOST_NEAR: u32 = 16u;

struct Corner {
    clip: vec4<f32>,
    // The largest of its world coordinates.
    far_out: f32,
};

fn vec4_at(at: u32) -> vec4<f32> {
    return vec4<f32>(vertices[at], vertices[at + 1u], vertices[at + 2u], vertices[at + 3u]);
}

// As `vs_main_scene` poses a skinned draw.
fn posed(vertex: u32) -> Corner {
    let at = vertex * 24u;
    let local = vec4<f32>(vertices[at], vertices[at + 1u], vertices[at + 2u], 1.0);
    let joint = vec4_at(at + 12u);
    let weights = vec4_at(at + 16u);
    var world: vec4<f32>;
    if (weights.x + weights.y + weights.z + weights.w > 0.01) {
        let j = vec4<u32>(joint + vec4<f32>(u.misc.x));
        world = round_centre(vertex, local.xyz, j, weights);
        if (world.w == 0.0) {
            world = joints.matrices[j.x] * local * weights.x
                  + joints.matrices[j.y] * local * weights.y
                  + joints.matrices[j.z] * local * weights.z
                  + joints.matrices[j.w] * local * weights.w;
        }
    } else {
        world = u.model * local;
    }
    return Corner(u.mvp * world, max(max(abs(world.x), abs(world.y)), abs(world.z)));
}

// The faces a triangle can show: none past an edge of the picture, both where it is so near
// edge-on, or reaches so close to the camera, that rounding decides.
fn faces(a: Corner, b: Corner, c: Corner) -> u32 {
    let w = vec3<f32>(a.clip.w, b.clip.w, c.clip.w);
    let nearest = min(w.x, min(w.y, w.z));
    if (!(nearest > 1e-3)) { return BOTH; }
    let x = vec3<f32>(a.clip.x, b.clip.x, c.clip.x);
    let y = vec3<f32>(a.clip.y, b.clip.y, c.clip.y);
    let edge = 1.01 * w;
    if (all(x > edge) || all(x < -edge) || all(y > edge) || all(y < -edge)) { return 0u; }
    let p = a.clip.xy / w.x * params.half_size;
    let q = b.clip.xy / w.y * params.half_size - p;
    let r = c.clip.xy / w.z * params.half_size - p;
    // Corners are rounded to 1/256 of a pixel, and the vertex stage rounds in its own way.
    let off = 1.0 / 64.0 + params.rounding * max(a.far_out, max(b.far_out, c.far_out)) / nearest;
    let doubt = off * (abs(q.x) + abs(q.y) + abs(r.x) + abs(r.y) + off);
    let area = q.x * r.y - q.y * r.x;
    if (area > doubt) { return FRONT; }
    if (area < -doubt) { return BACK; }
    return BOTH;
}

@compute @workgroup_size(64)
fn cs_pose(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.x;
    if (at >= params.steps) { return; }
    let corners = steps[at].corners;
    var placed: array<Corner, 6>;
    var result = 0u;
    for (var k = 0u; k < 6u; k++) {
        // The second triangle has two corners of the first.
        var same = k;
        for (var other = 0u; other < k; other++) {
            if (corners[other] == corners[k]) { same = other; break; }
        }
        if (same == k) { placed[k] = posed(corners[k]); } else { placed[k] = placed[same]; }
    }
    result = faces(placed[0], placed[1], placed[2]);
    // (a step of one triangle has the same corner three times)
    if (corners[3] != corners[4]) { result |= faces(placed[3], placed[4], placed[5]); }
    shown[params.shown_at + at] = result;
}

// The faces a pixel can read from the samples on a step.
fn read_from(at: u32) -> u32 {
    let ribbon = steps[at].ribbon;
    var result = shown[params.shown_at + at];
    let from_length = steps[at].from_length - params.reach;
    for (var n = 1u; n <= at && result != BOTH; n++) {
        let other = at - n;
        if (steps[other].ribbon != ribbon || steps[other].to_length < from_length) { break; }
        if (n > MOST_NEAR) { return BOTH; }
        result |= shown[params.shown_at + other];
    }
    let to_length = steps[at].to_length + params.reach;
    for (var n = 1u; at + n < params.steps && result != BOTH; n++) {
        let other = at + n;
        if (steps[other].ribbon != ribbon || steps[other].from_length > to_length) { break; }
        if (n > MOST_NEAR) { return BOTH; }
        result |= shown[params.shown_at + other];
    }
    return result;
}

// Per face, a bit for each step of the workgroup that is kept: two words.
var<workgroup> kept: array<atomic<u32>, 4>;
var<workgroup> first: array<u32, 2>;

@compute @workgroup_size(64)
fn cs_collect(
    @builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) local: u32,
) {
    let at = id.x;
    var result = 0u;
    if (at < params.steps) { result = read_from(at); }
    let word = local / 32u;
    let bit = 1u << (local % 32u);
    for (var face = 0u; face < 2u; face++) {
        if ((result & (1u << face)) != 0u) { atomicOr(&kept[face * 2u + word], bit); }
    }
    workgroupBarrier();
    if (local == 0u) {
        for (var face = 0u; face < 2u; face++) {
            let count = countOneBits(atomicLoad(&kept[face * 2u]))
                + countOneBits(atomicLoad(&kept[face * 2u + 1u]));
            first[face] = atomicAdd(&arguments[params.arguments_at + face * 5u], count * 6u);
        }
    }
    workgroupBarrier();
    // In the steps' order within the group, so neighbours still share their vertices.
    for (var face = 0u; face < 2u; face++) {
        if ((result & (1u << face)) == 0u) { continue; }
        var before = countOneBits(atomicLoad(&kept[face * 2u + word]) & (bit - 1u));
        if (word == 1u) { before += countOneBits(atomicLoad(&kept[face * 2u])); }
        let to = params.indices_at + face * params.steps * 6u + first[face] + before * 6u;
        for (var k = 0u; k < 6u; k++) { indices[to + k] = steps[at].corners[k]; }
    }
}
