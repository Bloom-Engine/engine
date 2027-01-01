//! The short-range contact occlusion's shaders (`contact_occlusion_pass.rs`): the rays, the blur,
//! and the read of their result that the scene compose and the debug view share.

/// Linear depth in two 8-bit channels, as GTAO's history keeps it (`ao.rs`): a step is 0.014 % of
/// the depth.
macro_rules! contact_depth_wgsl {
    () => {
        "
const CONTACT_SKY_Z: f32 = 10000.0;
fn contact_depth_encode(z: f32) -> vec2<f32> {
    let e = clamp(log2(1.0 + max(z, 0.0)) / log2(1.0 + CONTACT_SKY_Z), 0.0, 1.0) * 255.0;
    let hi = floor(e);
    return vec2<f32>(hi / 255.0, min(e - hi, 0.999));
}
fn contact_depth_decode(ba: vec2<f32>) -> f32 {
    let e = (round(ba.x * 255.0) + ba.y) / 255.0;
    return exp2(e * log2(1.0 + CONTACT_SKY_Z)) - 1.0;
}
"
    };
}

/// `contact_near(pixel, size, z0)`: the near visibility at a render pixel of linear depth `z0`.
/// At half size texel `i` stands for the pixel `2 i`; the pixels between take the texels beside
/// them that lie at their depth. The shader that includes it declares `contact_tex`.
macro_rules! contact_near_wgsl {
    () => {
        concat!(
            $crate::renderer::shaders::contact_occlusion::contact_depth_wgsl!(),
            "
fn contact_near(pixel: vec2<i32>, size: vec2<i32>, z0: f32) -> f32 {
    let dims = vec2<i32>(textureDimensions(contact_tex));
    if (all(dims >= size)) { return textureLoad(contact_tex, pixel, 0).r; }
    let base = pixel / 2;
    let t = vec2<f32>(pixel - base * 2) * 0.5;
    var sum = 0.0;
    var total = 0.0;
    var nearest = 1.0;
    var nearest_dz = 1e30;
    for (var k = 0; k < 4; k = k + 1) {
        let corner = vec2<i32>(k & 1, k >> 1u);
        let side = mix(1.0 - t, t, vec2<f32>(corner));
        let bilinear = side.x * side.y;
        if (bilinear <= 0.0) { continue; }
        let texel = textureLoad(contact_tex, min(base + corner, dims - 1), 0);
        let dz = abs(contact_depth_decode(texel.ba) - z0) / z0;
        let w = bilinear * exp(-dz / 0.01);
        sum = sum + texel.r * w;
        total = total + w;
        if (dz < nearest_dz) {
            nearest_dz = dz;
            nearest = texel.r;
        }
    }
    return select(nearest, sum / max(total, 1e-6), total > 1e-4);
}
"
        )
    };
}
pub(in crate::renderer) use {contact_depth_wgsl, contact_near_wgsl};

/// Four short rays a pixel, marched through the scene's depth. R: how much of the nearby
/// hemisphere is open; B and A: the pixel's linear depth.
pub(in crate::renderer) const CONTACT_TRACE_SHADER_WGSL: &str = concat!(
    "
struct Params {
    /// xy = this pass's size, z = render pixels per texel of it (1 or 2)
    size: vec4<u32>,
    /// proj[0][0], proj[1][1], proj[2][0], proj[2][1]: the jitter is in the last two
    proj_row01: vec4<f32>,
    /// x = proj[2][2], y = proj[3][2], zw = this frame's turn of the noise
    proj_z: vec4<f32>,
    /// x = the rays' reach in metres
    reach: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba8unorm, write>;
",
    contact_depth_wgsl!(),
    "
const RAYS: u32 = 4u;
const STEPS: u32 = 4u;
const TAU: f32 = 6.2831853;
/// An occluder's thickness is not in the depth: this, and half the distance marched.
const THICKNESS: f32 = 0.05;
const FADE_START: f32 = 10.0;
const FADE_END: f32 = 14.0;
/// The reach on screen: at most, and where it is too short to show.
const MAX_PIXELS: f32 = 64.0;
const MIN_PIXELS: f32 = 2.0;
// Sky is the cleared depth, exactly 1.0 with one ulp of slack (as in ao.rs).
const SKY_DEPTH: f32 = 0.99999994;

fn linear_at(p: vec2<i32>, size: vec2<i32>) -> f32 {
    let d = textureLoad(depth_tex, clamp(p, vec2<i32>(0), size - 1), 0);
    if (d >= SKY_DEPTH) { return CONTACT_SKY_Z; }
    return max(u.proj_z.y / (d + u.proj_z.x), 0.0001);
}

fn view_pos(p: vec2<i32>, size: vec2<f32>, z: f32) -> vec3<f32> {
    let uv = (vec2<f32>(p) + 0.5) / size;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return vec3<f32>((ndc + u.proj_row01.zw) * z / u.proj_row01.xy, -z);
}

fn view_to_pixel(p: vec3<f32>, size: vec2<f32>) -> vec2<f32> {
    let ndc = p.xy * u.proj_row01.xy / -p.z - u.proj_row01.zw;
    return vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * size;
}

fn gradient_noise(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.size.x || gid.y >= u.size.y) { return; }
    let texel = vec2<i32>(gid.xy);
    let isize = vec2<i32>(textureDimensions(depth_tex));
    let size = vec2<f32>(isize);
    let px = min(texel * i32(u.size.z), isize - 1);
    let z = linear_at(px, isize);
    let pixels_a_metre = size.y * u.proj_row01.y * 0.5 / z;
    let reach_px = min(u.reach.x * pixels_a_metre, MAX_PIXELS);
    if (z >= FADE_END || reach_px <= MIN_PIXELS) {
        textureStore(out_tex, texel, vec4<f32>(1.0, 0.0, contact_depth_encode(z)));
        return;
    }
    let reach = reach_px / pixels_a_metre;
    let p = view_pos(px, size, z);

    // The surface's normal, on each axis from the neighbour nearer in depth.
    let zl = linear_at(px + vec2<i32>(-1, 0), isize);
    let zr = linear_at(px + vec2<i32>(1, 0), isize);
    let zu = linear_at(px + vec2<i32>(0, -1), isize);
    let zd = linear_at(px + vec2<i32>(0, 1), isize);
    var across = p - view_pos(px + vec2<i32>(-1, 0), size, zl);
    if (abs(zr - z) < abs(zl - z)) { across = view_pos(px + vec2<i32>(1, 0), size, zr) - p; }
    var up = p - view_pos(px + vec2<i32>(0, 1), size, zd);
    if (abs(zu - z) < abs(zd - z)) { up = view_pos(px + vec2<i32>(0, -1), size, zu) - p; }
    let n = normalize(cross(across, up));
    let helper = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.x) < 0.5);
    let t = normalize(cross(n, helper));
    let b = cross(n, t);

    let noise_a = fract(gradient_noise(vec2<f32>(texel)) + u.proj_z.z);
    let noise_b = fract(gradient_noise(vec2<f32>(texel) + vec2<f32>(37.0, 17.0)) + u.proj_z.w);
    // What stands less than this above the surface is the surface: 2 mm and a share of a pixel.
    let bias = 0.002 + 0.15 / pixels_a_metre;
    let start = p + n * bias;
    var occluded = 0.0;
    for (var ray = 0u; ray < RAYS; ray = ray + 1u) {
        let r = f32(ray);
        let share = fract(noise_b + r * 0.618034);
        let angle = TAU * (noise_a + r / f32(RAYS));
        let flat_part = sqrt(share);
        let dir = (t * cos(angle) + b * sin(angle)) * flat_part + n * sqrt(1.0 - share);
        let offset = fract(noise_a * 7.0 + r * 0.37);
        var hit = 0.0;
        for (var k = 0u; k < STEPS; k = k + 1u) {
            let along = pow((f32(k) + 0.35 + 0.65 * offset) / f32(STEPS), 1.6);
            let at = start + dir * (along * reach);
            if (at.z >= -0.0001) { break; }
            let tap = vec2<i32>(floor(view_to_pixel(at, size)));
            if (any(tap < vec2<i32>(0)) || any(tap >= isize)) { break; }
            let tap_z = linear_at(tap, isize);
            let behind = -at.z - tap_z;
            // Behind what the picture shows there, not by more than it may be thick, and what it
            // shows stands above this surface: open ground never hides itself.
            if (behind > 0.3 * bias && behind < THICKNESS + 0.5 * along * reach) {
                if (dot(view_pos(tap, size, tap_z) - p, n) > bias) {
                    hit = 1.0 - along;
                    break;
                }
            }
        }
        occluded = occluded + hit / f32(RAYS);
    }
    let fade = (1.0 - smoothstep(FADE_START, FADE_END, z)) * saturate(reach_px - MIN_PIXELS);
    let open = 1.0 - occluded * fade;
    textureStore(out_tex, texel, vec4<f32>(open, 0.0, contact_depth_encode(z)));
}
"
);

/// 3x3, a texel weighted by its distance in metres from the surface carried on along its slope:
/// sloping ground is blurred, a silhouette is not crossed.
pub(in crate::renderer) const CONTACT_BLUR_SHADER_WGSL: &str = concat!(
    "
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba8unorm, write>;
",
    contact_depth_wgsl!(),
    "
@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(in_tex));
    let px = vec2<i32>(gid.xy);
    if (any(px >= size)) { return; }
    var open: array<f32, 9>;
    var depth: array<f32, 9>;
    for (var k = 0; k < 9; k = k + 1) {
        let at = clamp(px + vec2<i32>(k % 3 - 1, k / 3 - 1), vec2<i32>(0), size - 1);
        let texel = textureLoad(in_tex, at, 0);
        open[k] = texel.r;
        depth[k] = contact_depth_decode(texel.ba);
    }
    let z = depth[4];
    var slope = vec2<f32>(z - depth[3], z - depth[1]);
    if (abs(depth[5] - z) < abs(slope.x)) { slope.x = depth[5] - z; }
    if (abs(depth[7] - z) < abs(slope.y)) { slope.y = depth[7] - z; }
    var sum = 0.0;
    var total = 0.0;
    for (var k = 0; k < 9; k = k + 1) {
        let d = vec2<f32>(f32(k % 3 - 1), f32(k / 3 - 1));
        let off = abs(depth[k] - z - dot(slope, d));
        let w = (2.0 - abs(d.x)) * (2.0 - abs(d.y)) * exp(-off / (0.01 + 0.002 * z));
        sum = sum + open[k] * w;
        total = total + w;
    }
    textureStore(out_tex, px, vec4<f32>(sum / total, 0.0, contact_depth_encode(z)));
}
"
);

/// `BLOOM_DEBUG_VIEW=contact_occlusion`: the near visibility in grey over the finished picture.
pub(in crate::renderer) const CONTACT_DEBUG_SHADER_WGSL: &str = concat!(
    "
struct Params {
    /// The view's rectangle on the output, in pixels
    rect: vec4<f32>,
    /// x = proj[2][2], y = proj[3][2], z = 1: the target encodes sRGB, w = 1: the pass ran
    proj_z: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var contact_tex: texture_2d<f32>;
",
    contact_near_wgsl!(),
    "
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((vid & 1u) * 4u) - 1.0, f32((vid >> 1u) * 4u) - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(depth_tex));
    let uv = (pos.xy - u.rect.xy) / u.rect.zw;
    let pixel = clamp(vec2<i32>(uv * vec2<f32>(size)), vec2<i32>(0), size - 1);
    let d = textureLoad(depth_tex, pixel, 0);
    var grey = 1.0;
    if (u.proj_z.w > 0.5 && d < 0.99999994) {
        grey = contact_near(pixel, size, max(u.proj_z.y / (d + u.proj_z.x), 0.0001));
    }
    // The stored byte is the visibility times 255 on either kind of target.
    if (u.proj_z.z > 0.5) {
        grey = select(pow((grey + 0.055) / 1.055, 2.4), grey / 12.92, grey <= 0.04045);
    }
    return vec4<f32>(vec3<f32>(grey), 1.0);
}
"
);
