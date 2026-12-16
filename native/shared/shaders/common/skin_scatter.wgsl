// Skin scattering, two one-dimensional passes (renderer/skin_scattering.rs).
// across: the light entering the skin, spread along the screen's x.
// down:   that, spread along y, and albedo * (spread - unspread) added to the HDR target.

struct Params {
    // xy: 1 / proj[0][0], 1 / proj[1][1]; z: 1 under an orthographic camera; w: the kernel's reach, metres.
    view: vec4<f32>,
    // xy: the target's size in pixels; z, w: view depth from the depth buffer, w / (depth - z).
    size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> p: Params;
// rgb: light entering the skin; a: view depth, 0 where no skin is. (down: the across pass's result)
@group(0) @binding(1) var source_tex: texture_2d<f32>;
// The main pass's own target (down: the unspread light at the centre).
@group(0) @binding(2) var skin_tex: texture_2d<f32>;
@group(0) @binding(3) var depth_tex: texture_depth_2d;
@group(0) @binding(4) var albedo_tex: texture_2d<f32>;
// The three channels' share of the kernel farther than x from the centre, at u = sqrt(x / reach).
@group(0) @binding(5) var lut_tex: texture_2d<f32>;
@group(0) @binding(6) var lut_samp: sampler;

const TAPS: i32 = 12;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    var out: VsOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

// View-space position of a pixel's surface (signs dropped: only distances are taken).
fn view_pos(px: vec2<i32>, depth: f32) -> vec3<f32> {
    let ndc = (vec2<f32>(px) + 0.5) / p.size.xy * 2.0 - 1.0;
    return vec3<f32>(ndc * p.view.xy * mix(depth, 1.0, p.view.z), depth);
}

fn survival(x: f32) -> vec3<f32> {
    let width = f32(textureDimensions(lut_tex).x);
    let u = sqrt(clamp(x / p.view.w, 0.0, 1.0));
    return textureSampleLevel(lut_tex, lut_samp, vec2<f32>((u * (width - 1.0) + 0.5) / width, 0.5), 0.0).rgb;
}

// The source spread along one screen axis about a skin pixel. A tap's distance from the centre
// is the path over the surface through the taps before it; a tap stands for the kernel between
// the midpoints to its neighbours. A side ends at the first pixel that is not skin, and what
// the kernel holds beyond is shared out among the taps taken (the division at the end).
fn spread(center_px: vec2<i32>, center: vec4<f32>, axis: vec2<i32>) -> vec3<f32> {
    let size = vec2<i32>(p.size.xy);
    let center_pos = view_pos(center_px, center.a);
    let metres_per_pixel = 2.0 * dot(p.view.xy, vec2<f32>(axis)) * mix(center.a, 1.0, p.view.z)
        / dot(p.size.xy, vec2<f32>(axis));
    let reach_px = p.view.w / metres_per_pixel;
    var centre_weight = vec3<f32>(0.0);
    var sum = vec3<f32>(0.0);
    var weights = vec3<f32>(0.0);
    for (var side = 0; side < 2; side++) {
        let step = axis * (1 - 2 * side);
        var at = 0.0;
        var before = 0.0;
        var pos = center_pos;
        var colour = vec3<f32>(0.0);
        var inner = vec3<f32>(1.0);
        var first = true;
        var last = 0;
        for (var i = 1; i <= TAPS; i++) {
            let t = f32(i) / f32(TAPS);
            let offset = i32(round(t * t * reach_px));
            if (offset <= last) { continue; }
            last = offset;
            let q = center_px + step * offset;
            if (any(q < vec2<i32>(0)) || any(q >= size)) { break; }
            let tap = textureLoad(source_tex, q, 0);
            if (tap.a <= 0.0) { break; }
            let tap_pos = view_pos(q, tap.a);
            let here = at + distance(tap_pos, pos);
            let outer = survival(0.5 * (at + here));
            let w = (inner - outer) * 0.5;
            if (first) {
                centre_weight += w;
            } else {
                sum += (colour - center.rgb) * w;
                weights += w;
            }
            inner = outer;
            colour = tap.rgb;
            before = at;
            at = here;
            pos = tap_pos;
            first = false;
        }
        if (first) {
            centre_weight += inner * 0.5;
        } else {
            let w = (inner - survival(at + 0.5 * (at - before))) * 0.5;
            sum += (colour - center.rgb) * w;
            weights += w;
        }
    }
    // (as the centre plus what the taps differ from it by: where they do not differ, the centre
    // comes back bit for bit and the two passes add exactly nothing)
    return center.rgb + sum / max(centre_weight + weights, vec3<f32>(1.0e-6));
}

@fragment
fn fs_across(in: VsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.clip_pos.xy);
    let center = textureLoad(source_tex, px, 0);
    if (center.a <= 0.0) { discard; }
    // Without a depth prepass a nearer surface may have been drawn over the skin after it: the
    // skin's light is still in its target there, and is not this pixel's. The depth kept with
    // the light is a half float, good to 0.05 %: 0.5 % tells a cloth 4 mm over the skin at
    // 0.8 m (2 % let one 16 mm over it take the skin's red fringe). Not under an orthographic
    // camera, where this test is not made: there a surface drawn over skin after it, with no
    // depth prepass, keeps the skin's spread light.
    if (p.view.z < 0.5) {
        let depth = textureLoad(depth_tex, px, 0);
        let seen = p.size.w / (depth - p.size.z);
        if (abs(seen - center.a) > 0.005 * center.a) { discard; }
    }
    return vec4<f32>(spread(px, center, vec2<i32>(1, 0)), center.a);
}

@fragment
fn fs_down(in: VsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.clip_pos.xy);
    let center = textureLoad(source_tex, px, 0);
    if (center.a <= 0.0) { discard; }
    let unspread = textureLoad(skin_tex, px, 0).rgb;
    // (the albedo target is 8 bits: rounded down, so that what stays unspread is never negative)
    let albedo = max(textureLoad(albedo_tex, px, 0).rgb - 0.5 / 255.0, vec3<f32>(0.0));
    return vec4<f32>(albedo * (spread(px, center, vec2<i32>(0, 1)) - unspread), 0.0);
}
