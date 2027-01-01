//! Post-processing: bloom, DoF, motion blur, SSS, compose, exposure, composite, upscale, RCAS.
//! Split from renderer/shaders.rs.

/// Bloom mip-chain shader. Three fragment entry points share a
/// single vertex stage and uniform layout:
///
/// - `fs_downsample`: 4-tap box-filter downsample for mips ≥ 1.
/// - `fs_threshold_downsample`: same downsample but applies a
///   Karis-style soft threshold first to extract HDR brights and
///   suppress fireflies. Used only when sampling the source HDR
///   into bloom mip 0.
/// - `fs_upsample`: 9-tap tent-filter upsample, additive blend
///   (set via wgpu's blend state on the upsample pipeline).
///
/// Uniform: `params.xy` = source texel size (1/src_w, 1/src_h);
/// `params.z` = filter radius (only used by upsample); `params.w` =
/// HDR threshold (only used by the threshold downsample).
pub(in crate::renderer) const BLOOM_SHADER_WGSL: &str = "
struct BloomParams {
    /// xy = source texel size (1/src_w, 1/src_h),
    /// z = filter radius (upsample tent),
    /// w = HDR threshold (downsample-threshold variant only).
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BloomParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    var out: VsOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

fn karis_average(c: vec4<f32>) -> vec4<f32> {
    // 1 / (luma + 1) weighting to suppress fireflies — heavy bright
    // pixels get downweighted so a single hot texel can't dominate
    // a bloom kernel and create visible specks.
    let luma = dot(c.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let weight = 1.0 / (1.0 + luma);
    return c * weight;
}

// Soft HDR threshold (UE-style). Pixels with luminance below
// `threshold - knee` get zero contribution; above `threshold + knee`
// pass through fully; in-between blends smoothly. Without this,
// bloom would brighten EVERY pixel in the scene rather than just
// the visibly-overbright ones (sun glare, emissive accents, etc.).
//
// The min() clamps the input to a large finite value — prevents
// Inf/NaN from PBR edge cases (grazing-angle divides in the scene
// shader, specular hotspots hitting Rgba16Float's max) from
// propagating through bloom and poisoning every downstream pass.
fn extract_brights(c_in: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    // NaN-safe clamp: max(.,0) first (flushes NaN→0 on most
    // platforms), then cap at a large finite to avoid Inf.
    let c = min(max(c_in, vec3<f32>(0.0)), vec3<f32>(64000.0));
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let lower = max(threshold - knee, 0.0);
    let upper = threshold + knee;
    let factor = smoothstep(lower, upper, luma);
    return c * factor;
}

// 13-tap downsample (Sledgehammer / Karis 2013). Takes 5 dual-2x2
// box samples + 4 cross samples around each fragment for a smoother
// reduction than a naive 4-tap.
// Sanitize a sample: force NaN→0 via max-with-0, cap Inf via min.
// Needed because the HDR source can contain Inf from PBR edge cases
// (grazing-angle specular, division-by-zero-ish terms). Without
// this, one bad texel poisons the whole downsample kernel.
fn sanitize(c: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(min(max(c.rgb, vec3<f32>(0.0)), vec3<f32>(64000.0)), c.a);
}

fn downsample_13(uv: vec2<f32>, src_size: vec2<f32>, do_threshold: bool) -> vec3<f32> {
    let dx = src_size.x;
    let dy = src_size.y;

    let a = sanitize(textureSample(src_tex, src_samp, uv + vec2<f32>(-2.0 * dx, -2.0 * dy)));
    let b = sanitize(textureSample(src_tex, src_samp, uv + vec2<f32>( 0.0,       -2.0 * dy)));
    let c = sanitize(textureSample(src_tex, src_samp, uv + vec2<f32>( 2.0 * dx, -2.0 * dy)));
    let d = sanitize(textureSample(src_tex, src_samp, uv + vec2<f32>(-2.0 * dx,  0.0)));
    let e = sanitize(textureSample(src_tex, src_samp, uv));
    let f = sanitize(textureSample(src_tex, src_samp, uv + vec2<f32>( 2.0 * dx,  0.0)));
    let g = sanitize(textureSample(src_tex, src_samp, uv + vec2<f32>(-2.0 * dx,  2.0 * dy)));
    let h = sanitize(textureSample(src_tex, src_samp, uv + vec2<f32>( 0.0,        2.0 * dy)));
    let i = sanitize(textureSample(src_tex, src_samp, uv + vec2<f32>( 2.0 * dx,  2.0 * dy)));
    let j = sanitize(textureSample(src_tex, src_samp, uv + vec2<f32>(-1.0 * dx, -1.0 * dy)));
    let k = sanitize(textureSample(src_tex, src_samp, uv + vec2<f32>( 1.0 * dx, -1.0 * dy)));
    let l = sanitize(textureSample(src_tex, src_samp, uv + vec2<f32>(-1.0 * dx,  1.0 * dy)));
    let m = sanitize(textureSample(src_tex, src_samp, uv + vec2<f32>( 1.0 * dx,  1.0 * dy)));

    // Five 2x2 boxes weighted to eliminate aliasing.
    var groups: array<vec4<f32>, 5>;
    groups[0] = (a + b + d + e) * 0.25;
    groups[1] = (b + c + e + f) * 0.25;
    groups[2] = (d + e + g + h) * 0.25;
    groups[3] = (e + f + h + i) * 0.25;
    groups[4] = (j + k + l + m) * 0.25;

    if (do_threshold) {
        // First extract HDR brights via soft threshold, then Karis
        // weight to keep fireflies from poking through.
        //
        // Threshold arrives in params.w (pre-exposure HDR units),
        // computed CPU-side as 2.5 / manual_exposure so bloom keeps
        // triggering at the same DISPLAY brightness whatever the
        // game's exposure (2.5 was tuned at Sponza's exposure 1.0;
        // auto-exposure keeps the plain 2.5). Knee stays at the
        // reference 2.5:0.5 ratio. History: the 'glitter on the
        // floor' bug that briefly pushed the constant to 8.0 turned
        // out to be the irradiance-convolution firefly leak (see
        // fix_ibl commit), not bloom. At the reference exposure,
        // diffuse sunlit stone (luma 2-3) sits right at the knee —
        // barely blooming — while sky / emissive / specular peaks
        // still get a proper halo.
        let thr = max(u.params.w, 0.05);
        let knee = thr * 0.2;
        for (var n = 0u; n < 5u; n = n + 1u) {
            let bright = extract_brights(groups[n].rgb, thr, knee);
            let weighted = karis_average(vec4<f32>(bright, 1.0));
            groups[n] = weighted;
        }
    }

    let weights = array<f32, 5>(0.125, 0.125, 0.125, 0.125, 0.5);
    var sum = vec4<f32>(0.0);
    for (var n = 0u; n < 5u; n = n + 1u) {
        sum = sum + groups[n] * weights[n];
    }
    return sum.rgb;
}

@fragment
fn fs_downsample(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(downsample_13(in.uv, u.params.xy, false), 1.0);
}

@fragment
fn fs_threshold_downsample(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(downsample_13(in.uv, u.params.xy, true), 1.0);
}

// 9-tap tent filter upsample (Sledgehammer). Texel-radius scaled by
// the small radius factor in u.params.z (defaults to ~1.0 — wider
// = more blurry overlap). Output is BLENDED additively into the
// destination via the upsample pipeline's blend state.
@fragment
fn fs_upsample(in: VsOut) -> @location(0) vec4<f32> {
    let dx = u.params.x * u.params.z;
    let dy = u.params.y * u.params.z;
    let uv = in.uv;

    var sum = vec3<f32>(0.0);
    sum = sum + textureSample(src_tex, src_samp, uv + vec2<f32>(-dx,  dy)).rgb * 1.0;
    sum = sum + textureSample(src_tex, src_samp, uv + vec2<f32>( 0.0,  dy)).rgb * 2.0;
    sum = sum + textureSample(src_tex, src_samp, uv + vec2<f32>( dx,  dy)).rgb * 1.0;

    sum = sum + textureSample(src_tex, src_samp, uv + vec2<f32>(-dx,  0.0)).rgb * 2.0;
    sum = sum + textureSample(src_tex, src_samp, uv).rgb                          * 4.0;
    sum = sum + textureSample(src_tex, src_samp, uv + vec2<f32>( dx,  0.0)).rgb * 2.0;

    sum = sum + textureSample(src_tex, src_samp, uv + vec2<f32>(-dx, -dy)).rgb * 1.0;
    sum = sum + textureSample(src_tex, src_samp, uv + vec2<f32>( 0.0, -dy)).rgb * 2.0;
    sum = sum + textureSample(src_tex, src_samp, uv + vec2<f32>( dx, -dy)).rgb * 1.0;

    return vec4<f32>(sum * (1.0 / 16.0), 1.0);
}
";

pub(in crate::renderer) const MOTION_BLUR_SHADER_WGSL: &str = "
struct MotionBlurParams {
    /// x = strength (velocity multiplier), y = max_blur (UV clamp), zw = unused.
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: MotionBlurParams;
@group(0) @binding(1) var color_tex: texture_2d<f32>;
@group(0) @binding(2) var color_samp: sampler;
@group(0) @binding(3) var velocity_tex: texture_2d<f32>;
@group(0) @binding(4) var velocity_samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    var out: VsOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let strength = u.params.x;
    let max_blur = u.params.y;

    let vel_raw = textureSampleLevel(velocity_tex, velocity_samp, in.uv, 0.0).rg;
    // Scale velocity by strength and clamp to max_blur radius.
    var vel = vel_raw * strength;
    let vel_len = length(vel);
    if (vel_len > max_blur) {
        vel = vel * (max_blur / vel_len);
    }

    // If velocity is negligible, return source pixel unchanged.
    if (vel_len < 0.0001) {
        return textureSampleLevel(color_tex, color_samp, in.uv, 0.0);
    }

    // 8-tap directional blur with tent (linear) weighting.
    // Samples are placed symmetrically around the center pixel
    // along the velocity vector. The tent filter peaks at the
    // center and falls off linearly toward the endpoints.
    let n_samples: i32 = 8;
    var color_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    for (var i: i32 = 0; i < n_samples; i = i + 1) {
        let t = (f32(i) + 0.5) / f32(n_samples) - 0.5; // range [-0.5, 0.5)
        let sample_uv = in.uv + vel * t;
        let w = 1.0 - abs(t * 2.0); // tent weight: 1.0 at center, 0 at edges
        color_sum += textureSampleLevel(color_tex, color_samp, sample_uv, 0.0).rgb * w;
        weight_sum += w;
    }

    return vec4<f32>(color_sum / weight_sum, 1.0);
}
";

pub(in crate::renderer) const SSS_SHADER_WGSL: &str = "
// Sky is the cleared depth, exactly 1.0 with one ulp of slack (as TAA and the Hi-Z linearize pass
// test it). 0.9999 also took far geometry for sky: everything past about 170 m with the
// default near 0.01 and far 1000.
const SKY_DEPTH: f32 = 0.99999994;
struct SssParams {
    /// x = strength (0 = off, 1 = full blend), y = width (screen-space
    /// blur radius in UV units, e.g. 0.01), z = falloff (bilateral
    /// depth edge-stop steepness), w = unused.
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SssParams;
@group(0) @binding(1) var color_tex: texture_2d<f32>;
@group(0) @binding(2) var color_samp: sampler;
@group(0) @binding(3) var depth_tex: texture_depth_2d;
@group(0) @binding(4) var depth_samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    var out: VsOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

// 9-tap disc pattern (unit disc, slightly stratified).
// Kept intentionally modest — SSS scatter radius is small.
const DISC_9: array<vec2<f32>, 9> = array<vec2<f32>, 9>(
    vec2<f32>( 0.0,      0.0),
    vec2<f32>( 1.0,      0.0),
    vec2<f32>(-1.0,      0.0),
    vec2<f32>( 0.0,      1.0),
    vec2<f32>( 0.0,     -1.0),
    vec2<f32>( 0.7071,  0.7071),
    vec2<f32>(-0.7071,  0.7071),
    vec2<f32>( 0.7071, -0.7071),
    vec2<f32>(-0.7071, -0.7071),
);

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let strength = u.params.x;
    let width    = u.params.y;
    let falloff  = u.params.z;

    let center_color = textureSampleLevel(color_tex, color_samp, in.uv, 0.0);

    // Sky pixels (raw depth ~1.0) skip SSS entirely — they have no
    // geometry to scatter through. This also avoids depth-edge halos
    // at the horizon.
    let center_depth = textureSampleLevel(depth_tex, depth_samp, in.uv, 0u);
    if (center_depth >= SKY_DEPTH) {
        return center_color;
    }

    // Chromatic diffusion profile: red scatters furthest (skin
    // absorbs blue/green more than red). Width multipliers:
    //   red   = 1.0 × width
    //   green = 0.5 × width
    //   blue  = 0.25 × width
    var sum_r = 0.0;
    var sum_g = 0.0;
    var sum_b = 0.0;
    var weight_r = 0.0;
    var weight_g = 0.0;
    var weight_b = 0.0;

    for (var i = 0u; i < 9u; i = i + 1u) {
        let tap_r = in.uv + DISC_9[i] * width;
        let tap_g = in.uv + DISC_9[i] * (width * 0.5);
        let tap_b = in.uv + DISC_9[i] * (width * 0.25);

        // Bilateral depth weight — each channel uses its own tap UV,
        // so we sample depth at each channel's location independently.
        let d_r = textureSampleLevel(depth_tex, depth_samp, tap_r, 0u);
        let d_g = textureSampleLevel(depth_tex, depth_samp, tap_g, 0u);
        let d_b = textureSampleLevel(depth_tex, depth_samp, tap_b, 0u);

        let w_r = exp(-abs(d_r - center_depth) * falloff);
        let w_g = exp(-abs(d_g - center_depth) * falloff);
        let w_b = exp(-abs(d_b - center_depth) * falloff);

        // Spatial Gaussian (unit disc → standard Gaussian weight from
        // the squared distance within the disc).
        let dist2 = dot(DISC_9[i], DISC_9[i]);
        let gauss = exp(-dist2 * 2.0); // sigma ≈ 0.7 in disc-space

        let c_r = textureSampleLevel(color_tex, color_samp, tap_r, 0.0).r;
        let c_g = textureSampleLevel(color_tex, color_samp, tap_g, 0.0).g;
        let c_b = textureSampleLevel(color_tex, color_samp, tap_b, 0.0).b;

        sum_r += c_r * w_r * gauss;
        sum_g += c_g * w_g * gauss;
        sum_b += c_b * w_b * gauss;
        weight_r += w_r * gauss;
        weight_g += w_g * gauss;
        weight_b += w_b * gauss;
    }

    let blurred = vec3<f32>(
        sum_r / max(weight_r, 1e-5),
        sum_g / max(weight_g, 1e-5),
        sum_b / max(weight_b, 1e-5),
    );

    // Blend blurred result with original by strength.
    let result = mix(center_color.rgb, blurred, strength);
    return vec4<f32>(result, center_color.a);
}
";

/// Scene-compose shader. Merges direct scene HDR with every
/// screen-space post effect (SSR, albedo-modulated SSGI, bloom) and
/// then applies volumetric fog + sun shafts. The output is a single
/// "composed HDR" texture that downstream passes consume:
///
///   - TAA-on: the TAA pass reads composed_rt as its current frame
///     and only performs temporal reprojection + neighborhood clamp.
///   - TAA-off: the composite pass reads composed_rt directly.
///
/// This keeps fog / shafts consistent across both TAA states and
/// removes the need for TAA / composite to re-compose the same
/// ingredients separately.
pub(in crate::renderer) const SCENE_COMPOSE_SHADER_WGSL: &str = concat!(
    "
override BLOOM_DETAILED_SURFACE: bool = true;
// Sky is the cleared depth, exactly 1.0 with one ulp of slack (as in SSS_SHADER_WGSL).
const SKY_DEPTH: f32 = 0.99999994;
struct SceneComposeParams {
    /// x = bloom intensity; y/z/w padding.
    misc: vec4<f32>,
    /// Inverse of the current-frame view-projection (world-pos reconstruction).
    inv_vp: mat4x4<f32>,
    /// Fog tint (rgb) + density (w).
    fog_color_density: vec4<f32>,
    /// Fog: x = height_ref, y = falloff rate; z = the edge filter
    /// (setSceneEdgeFilter), 1 = on; w padding.
    fog_params: vec4<f32>,
    /// Sun shafts: xy = projected sun UV, z = strength, w = decay.
    sun_shaft_uv_strength: vec4<f32>,
    /// Sun shaft tint (rgb), w = reach in metres (0 = the same light over every pixel).
    sun_shaft_color: vec4<f32>,
    /// Fog start: x = distance d0 before which the fog has no density, y = the
    /// ramp in metres over which it rises to full density; zw padding.
    fog_start: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SceneComposeParams;

// Fog start (renderer/fog_start.rs mirrors this): the density along a view ray is
// k(p) * w(t), w = 0 before d0, smoothstep((t - d0) / ramp) over the ramp, 1 after.
// This is the integral of w from the camera to t, in closed form:
//   0 before d0; ramp * (s^3 - s^4 / 2), s = (t - d0) / ramp, in the ramp;
//   t - d0 - ramp / 2 after it. With d0 = 0 and ramp = 0 it is t.
fn fog_start_integral(t: f32, d0: f32, ramp: f32) -> f32 {
    let x = t - d0;
    if (x <= 0.0) {
        return 0.0;
    }
    if (x >= ramp) {
        return x - 0.5 * ramp;
    }
    let s = x / ramp;
    return ramp * s * s * s * (1.0 - 0.5 * s);
}

// The height fade's integral along a view ray from a to b metres:
//   ∫ exp(-f * max(h0 + dy * t, 0)) dt,
// h0 the camera's height above the fog's reference, dy the ray's vertical
// component. Below the reference the fade is 1. Above it the fade is
// exponential in t, so its integral is (fade(lo) - fade(hi)) / (f * dy). Where
// the fade hardly changes over the span (|f dy L| < 1e-3), that difference
// cancels, so the middle's fade times the length is taken instead.
fn fog_height_span(a: f32, b: f32, h0: f32, dy: f32, f: f32) -> f32 {
    if (b <= a) {
        return 0.0;
    }
    var lo = a;
    var hi = b;
    var below = 0.0;
    if (abs(dy) > 1e-6) {
        // Where the ray crosses the reference height, held to the span.
        let m = clamp(-h0 / dy, a, b);
        if (dy > 0.0) {
            below = m - a;
            lo = m;
        } else {
            below = b - m;
            hi = m;
        }
    } else if (h0 <= 0.0) {
        return b - a;
    }
    if (hi <= lo) {
        return below;
    }
    let len = hi - lo;
    let x = f * dy * len;
    if (abs(x) < 1e-3) {
        return below + len * exp(-f * max(h0 + dy * (lo + 0.5 * len), 0.0));
    }
    let top = exp(-f * max(h0 + dy * lo, 0.0));
    let bottom = exp(-f * max(h0 + dy * hi, 0.0));
    return below + (top - bottom) / x * len;
}

// The fog's optical depth along a view ray of length dist past a start d0 with
// a ramp, per unit of density: ∫ w(t) * fade(t) dt over [d0, dist]. With no
// height falloff the fade is 1 and this is W(dist), exactly. Otherwise the
// rest of the ray past the ramp, where w = 1, is the fade's closed-form
// integral, and the ramp's own span takes steps of the exact W over the step
// times the fade at the step's centroid of weight: one step where the fade
// hardly changes over the ramp, up to 8 where it changes fast (a quarter of
// an e-fold a step).
fn fog_start_depth(dist: f32, d0: f32, ramp: f32, h0: f32, dy: f32, f: f32) -> f32 {
    if (f <= 0.0) {
        return fog_start_integral(dist, d0, ramp);
    }
    let ramp_end = min(dist, d0 + ramp);
    var depth = 0.0;
    if (ramp_end > d0) {
        let span = ramp_end - d0;
        let n = u32(clamp(ceil(abs(f * dy) * span * 4.0), 1.0, 8.0));
        let h = span / f32(n);
        for (var i = 0u; i < n; i = i + 1u) {
            // In the ramp's own s = (t - d0) / ramp: the step's weight
            // Q(s) = s^3 - s^4 / 2 (W / ramp) and its first moment
            // P(s) = 3 s^4 / 4 - 2 s^5 / 5, so the fade is taken at the step's
            // centroid of weight, where an exponential's error is second order.
            let sa = f32(i) * h / ramp;
            let sb = min(f32(i + 1u) * h / ramp, 1.0);
            let qa = sa * sa * sa * (1.0 - 0.5 * sa);
            let qb = sb * sb * sb * (1.0 - 0.5 * sb);
            let pa = sa * sa * sa * sa * (0.75 - 0.4 * sa);
            let pb = sb * sb * sb * sb * (0.75 - 0.4 * sb);
            let w = qb - qa;
            let centre = d0 + ramp * select(0.5 * (sa + sb), (pb - pa) / w, w > 0.0);
            depth += ramp * w * exp(-f * max(h0 + dy * centre, 0.0));
        }
    }
    return depth + fog_height_span(d0 + ramp, dist, h0, dy, f);
}

@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var hdr_samp: sampler;
@group(0) @binding(3) var ssr_tex: texture_2d<f32>;
@group(0) @binding(4) var ssr_samp: sampler;
@group(0) @binding(5) var ssgi_tex: texture_2d<f32>;
@group(0) @binding(6) var ssgi_samp: sampler;
@group(0) @binding(7) var bloom_tex: texture_2d<f32>;
@group(0) @binding(8) var bloom_samp: sampler;
@group(0) @binding(9) var albedo_tex: texture_2d<f32>;
@group(0) @binding(10) var albedo_samp: sampler;
@group(0) @binding(11) var depth_tex: texture_depth_2d;
@group(0) @binding(12) var depth_samp: sampler;
@group(0) @binding(13) var aerial_tex: texture_3d<f32>;
@group(0) @binding(14) var aerial_samp: sampler;
// The near visibility (contact_occlusion_pass.rs), 1x1 while the effect is off.
@group(0) @binding(15) var contact_tex: texture_2d<f32>;
",
    crate::renderer::shaders::contact_occlusion::contact_near_wgsl!(),
    "
struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    var out: VsOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Pre-tonemap HDR composition. SSR is already Fresnel/edge faded
    // at its pass; SSGI is raw indirect radiance, multiplied here by
    // the receiver albedo so dark materials absorb correctly. Bloom
    // is scaled by the user-tuned intensity.
    var hdr = textureSampleLevel(hdr_tex, hdr_samp, in.uv, 0.0).rgb;
    if (BLOOM_DETAILED_SURFACE && u.fog_params.z > 0.5) {
        // Reconstruct a subpixel transition at a depth silhouette before TAA.
        // Coplanar texture detail retains the original sample.
        // Never across the sky's edge: the haze and the fog below go by the pixel's own depth
        // and leave the sky out. A surface's light mixed into a sky pixel stayed without its
        // haze there, a rim round every outline.
        let texel = 1.0 / vec2<f32>(textureDimensions(depth_tex));
        let z = textureSampleLevel(depth_tex, depth_samp, in.uv, 0u);
        var filtered = hdr;
        var weights = 1.0;
        for (var i = 0u; i < 4u; i++) {
            let axis = select(vec2<f32>(texel.x, 0.0), vec2<f32>(0.0, texel.y), i >= 2u);
            let near_uv = in.uv + axis * select(-1.0, 1.0, (i & 1u) != 0u);
            let adjacent = textureSampleLevel(depth_tex, depth_samp, near_uv, 0u);
            let separation = abs(z-adjacent) / max(0.00001, 1.0-min(z,adjacent));
            let sky_edge = (z >= SKY_DEPTH) != (adjacent >= SKY_DEPTH);
            let w = select(0.62*smoothstep(0.015,0.12,separation), 0.0, sky_edge);
            if (w > 0.0) {
                filtered += textureSampleLevel(hdr_tex, hdr_samp, near_uv, 0.0).rgb * w;
                weights += w;
            }
        }
        hdr = filtered / weights;
    }
    let ssr = textureSampleLevel(ssr_tex, ssr_samp, in.uv, 0.0).rgb;
    let ssgi = textureSampleLevel(ssgi_tex, ssgi_samp, in.uv, 0.0).rgb * u.misc.w;
    let albedo_sample = textureSampleLevel(albedo_tex, albedo_samp, in.uv, 0.0);
    let albedo = albedo_sample.rgb;
    // albedo.a carries `1 - shadow_factor` from the scene pass — how
    // much of this pixel's illumination is indirect (IBL + bounce) vs.
    // direct (sun). Forwarded through the composed RT's alpha channel
    // so the composite/tonemap pass can apply SSAO only to the
    // indirect-dominated portion. Sky pixels carry 0 here so fog / AO
    // don't touch them.
    let indirect_weight = albedo_sample.a;
    let bloom = textureSampleLevel(bloom_tex, bloom_samp, in.uv, 0.0).rgb;
    var color = hdr + ssr + ssgi * albedo + bloom * u.misc.x;

    // World-space position from depth for fog ray march.
    let depth = textureSampleLevel(depth_tex, depth_samp, in.uv, 0u);
    let ndc = vec4<f32>(in.uv.x * 2.0 - 1.0, (1.0 - in.uv.y) * 2.0 - 1.0, depth, 1.0);
    let world_h = u.inv_vp * ndc;
    let world = world_h.xyz / world_h.w;

    // The short-range contact occlusion (contact_occlusion_pass.rs): on the surface's light where
    // that is indirect, before the haze and the fog, which lie in front of it. The reflections and
    // the glare are not darkened. Strength 0: the sum above, untouched.
    if (u.fog_start.z > 0.0 && depth < SKY_DEPTH) {
        let size = vec2<i32>(textureDimensions(depth_tex));
        let pixel = clamp(vec2<i32>(in.uv * vec2<f32>(size)), vec2<i32>(0), size - 1);
        // (w of an unprojected point is one over its linear depth)
        let near = contact_near(pixel, size, 1.0 / world_h.w);
        let share = max(indirect_weight, u.fog_start.w);
        // Never below a quarter: folds and the gaps between fingers are dark from GTAO already,
        // and both together must not make them black.
        let kept = max(pow(max(near, 0.001), u.fog_start.z), 0.25);
        let keep = mix(1.0, kept, share);
        color = (hdr + ssgi * albedo) * keep + ssr + bloom * u.misc.x;
    }

    // EN-005 V2 — when procedural sky is on (misc.y > 0), sample the
    // pre-baked aerial-perspective 3D LUT instead of running the
    // Beer-Lambert march. The LUT is indexed by (NDC.xy, depth-slice)
    // where depth-slice = world_distance / max_dist_km.
    if (u.misc.y > 0.5) {
        let cam_pos = vec3<f32>(
            u.inv_vp[3][0] / u.inv_vp[3][3],
            u.inv_vp[3][1] / u.inv_vp[3][3],
            u.inv_vp[3][2] / u.inv_vp[3][3],
        );
        // Engine units are metres; LUT covers misc.z km. Skip far-
        // plane / sky pixels: depth == 1.0 means no scene geometry,
        // and the procedural sky pass already drew the right colour
        // for that pixel — fogging it again would double-tint.
        if (depth < 1.0) {
            let dist_m = length(world - cam_pos);
            let dist_km = dist_m * 0.001;
            // A negative range (setAerialFar): the slices are spread quadratically.
            let far = u.misc.z < 0.0;
            let max_km = abs(u.misc.z);
            let reach = clamp(dist_km / max_km, 0.0, 1.0);
            let depth_slice = select(reach, sqrt(reach), far);
            let aerial = textureSampleLevel(
                aerial_tex,
                aerial_samp,
                vec3<f32>(in.uv.x, in.uv.y, depth_slice),
                0.0,
            );
            // The first slice holds the scatter out to ITS centre, and sampling
            // clamps to it: without this ramp everything nearer than that centre
            // (half a kilometre with 32 slices over 32 km) wore the whole first
            // slice's haze, a veil over the foreground.
            let half_slice = 0.5 / f32(textureDimensions(aerial_tex).z);
            let first_km = select(half_slice, half_slice * half_slice, far) * max_km;
            let near = clamp(dist_km / first_km, 0.0, 1.0);
            let in_scatter = aerial.rgb * near;
            let mean_t = mix(1.0, aerial.a, near);
            color = color * mean_t + in_scatter;
        }
    }
    // Manual height fog. Runs additively *after* the procedural-sky aerial
    // perspective (not just as its `else`), because that LUT is km-scaled and
    // contributes ~nothing over a small (tens-of-metres) arena. This march is
    // world-scale, so a low density gives controllable near-ground haze that
    // adds aerial depth and softens the distant terrain edge. Skips sky pixels
    // (depth == 1.0) so the procedural sky isn't double-tinted/washed.
    {
    let fog_density = u.fog_color_density.w;
    if (fog_density > 0.0 && depth < 1.0) {
        let height_ref = u.fog_params.x;
        let height_falloff = u.fog_params.y;
        let cam_pos = vec3<f32>(
            u.inv_vp[3][0] / u.inv_vp[3][3],
            u.inv_vp[3][1] / u.inv_vp[3][3],
            u.inv_vp[3][2] / u.inv_vp[3][3],
        );
        let ray = world - cam_pos;
        let dist = length(ray);
        let ray_dir = ray / max(dist, 0.001);

        let fog_d0 = max(u.fog_start.x, 0.0);
        let fog_ramp = max(u.fog_start.y, 0.0);
        if (fog_d0 == 0.0 && fog_ramp == 0.0) {
        // Fog from the camera (no setFogStart): the march as it always was, with
        // its fixed steps, which the compiler unrolls.
        let n_steps = 16u;
        let step_size = dist / f32(n_steps);
        var transmittance = 1.0;
        var in_scatter = vec3<f32>(0.0);
        for (var i = 0u; i < n_steps; i = i + 1u) {
            let t = (f32(i) + 0.5) * step_size;
            let p = cam_pos + ray_dir * t;
            let height_fade = exp(-height_falloff * max(p.y - height_ref, 0.0));
            let local_density = fog_density * height_fade;
            let step_extinction = exp(-local_density * step_size);
            in_scatter += u.fog_color_density.rgb * local_density * step_size * transmittance;
            transmittance *= step_extinction;
        }
        color = color * transmittance + in_scatter;
        } else if (dist > fog_d0) {
        // With a start: no march. Nearer than d0 there is no fog at all (the
        // test above). Past it the optical depth is the integral of the density
        // times the ramp's weight (fog_start_depth), and with the fog's colour
        // the same everywhere, the light it scatters in along the ray is that
        // colour times 1 - T, exactly.
        let depth = fog_density * fog_start_depth(
            dist, fog_d0, fog_ramp, cam_pos.y - height_ref, ray_dir.y, height_falloff);
        let transmittance = exp(-depth);
        color = color * transmittance + u.fog_color_density.rgb * (1.0 - transmittance);
        }
    }
    }

    // Sun shafts: 32-tap march from the pixel toward the projected
    // sun UV, accumulating sky-visibility with per-sample decay.
    // Strength 0 disables.
    let shaft_strength = u.sun_shaft_uv_strength.z;
    if (shaft_strength > 0.0) {
        let sun_uv = u.sun_shaft_uv_strength.xy;
        let decay = u.sun_shaft_uv_strength.w;
        let n_samples: i32 = 32;
        let delta = (sun_uv - in.uv) / f32(n_samples);
        var pos = in.uv;
        var weight = 1.0;
        var accum = 0.0;
        for (var i: i32 = 0; i < n_samples; i = i + 1) {
            pos = pos + delta;
            if (pos.x < 0.0 || pos.x > 1.0 || pos.y < 0.0 || pos.y > 1.0) {
                continue;
            }
            let d = textureSampleLevel(depth_tex, depth_samp, pos, 0u);
            let sky = smoothstep(0.998, 1.0, d);
            accum = accum + sky * weight;
            weight = weight * decay;
        }
        var norm = accum / f32(n_samples);
        // The rays are lit air, and a near surface has little air in front of it.
        // Without a reach a figure at arm's length wore the sky's whole glow.
        if (u.sun_shaft_color.w > 0.0 && depth < 1.0) {
            let shaft_eye = u.inv_vp[3].xyz / u.inv_vp[3].w;
            norm = norm * (1.0 - exp(-length(world - shaft_eye) / u.sun_shaft_color.w));
        }
        color = color + u.sun_shaft_color.rgb * norm * shaft_strength;
    }

    // Compose-wide NaN scrub + defensive luma cap. The actual
    // stone-floor speckle was fixed upstream at the irradiance
    // convolution shader (sun disc was leaking into the 'diffuse'
    // map); this cap stays as a safety net against future
    // over-bright contributors (rare ssr/ssgi anomaly + bloom).
    // 50 is high enough to never clip normal scene brightness.
    let color_clean = select(vec3<f32>(0.0), color, color == color);
    let color_luma = dot(color_clean, vec3<f32>(0.2126, 0.7152, 0.0722));
    let compose_cap = 50.0;
    let color_scale = select(1.0, compose_cap / color_luma, color_luma > compose_cap);
    return vec4<f32>(color_clean * color_scale, indirect_weight);
}
"
);

/// Auto-exposure update shader. Runs at 1×1 viewport → single
/// fragment. Samples hdr_rt at a 4×4 grid (16 taps), averages
/// luminance, derives a target exposure via `key / avg_luma`,
/// smooths toward it from last frame's exposure. One fragment's
/// worth of work — way cheaper than having every composite
/// fragment redundantly do the same average.
pub(in crate::renderer) const EXPOSURE_SHADER_WGSL: &str = "
struct ExposureParams {
    /// x = target key value (0.18 = photography 18%-gray).
    /// y = smoothing rate (0 = no adapt, 1 = instant, negative = seed).
    /// z = min exposure clamp (prevents pitch-black scenes from
    ///     exploding to max brightness).
    /// w = max exposure clamp (prevents sun scenes from crushing
    ///     to zero).
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ExposureParams;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var hdr_samp: sampler;
@group(0) @binding(3) var prev_exposure_tex: texture_2d<f32>;
@group(0) @binding(4) var prev_exposure_samp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    // Histogram-based auto-exposure. 1024-tap (32×32) log-luma
    // sampling into 64 bins, then target the 50th-percentile
    // (median) luma. Much more robust than log-average on scenes
    // with small bright outliers (windows, sun, skylights) — the
    // median ignores outliers while the average gets dragged
    // toward them.
    var bins: array<u32, 64>;
    for (var i = 0u; i < 64u; i = i + 1u) { bins[i] = 0u; }

    // Histogram log-luma range: 2^-8 (≈0.004) to 2^6 (64). Covers
    // the common HDR exposure range for natural scenes; values
    // outside get clamped into the edge bins so they still count.
    let log_min = -8.0;
    let log_max =  6.0;
    let log_range = log_max - log_min;

    var total: u32 = 0u;
    let n = 32u;
    for (var y = 0u; y < n; y = y + 1u) {
        for (var x = 0u; x < n; x = x + 1u) {
            let sx = (f32(x) + 0.5) / f32(n);
            let sy = (f32(y) + 0.5) / f32(n);
            let s = textureSample(hdr_tex, hdr_samp, vec2<f32>(sx, sy)).rgb;
            let luma = max(dot(s, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
            let lg = log2(luma);
            let t = clamp((lg - log_min) / log_range, 0.0, 0.9999);
            let bin = u32(t * 64.0);
            bins[bin] = bins[bin] + 1u;
            total = total + 1u;
        }
    }

    // Find the bin whose cumulative-below-count passes 50% of total.
    let target_count = total / 2u;
    var accum: u32 = 0u;
    var median_bin: u32 = 32u;
    for (var i = 0u; i < 64u; i = i + 1u) {
        accum = accum + bins[i];
        if (accum >= target_count) {
            median_bin = i;
            break;
        }
    }
    // Interpolate the percentile position WITHIN the bin (flicker fix).
    // Bin centres quantized the target in whole-bin (~0.22 log2 ≈ 16%)
    // steps, so histogram noise flipping the median across a bin
    // boundary stepped the exposure hard enough for TAA to reject its
    // history — a visible sharp/soft convergence cycle on detailed
    // surfaces. The cumulative counts turn the bin index into a
    // continuous position instead.
    let below = accum - bins[median_bin];
    var frac = 0.5;
    if (bins[median_bin] > 0u) {
        frac = clamp(
            (f32(target_count) - f32(below)) / f32(bins[median_bin]),
            0.0, 1.0);
    }
    let median_log = log_min + (f32(median_bin) + frac) / 64.0 * log_range;
    let median_luma = exp2(median_log);

    let key = u.params.x;
    let force_refresh = u.params.y < 0.0;
    let rate = abs(u.params.y);
    let min_e = u.params.z;
    let max_e = u.params.w;

    let raw_target = clamp(key / max(median_luma, 0.01), min_e, max_e);
    let prev = textureSample(prev_exposure_tex, prev_exposure_samp, vec2<f32>(0.5, 0.5));
    // Anchored deadband (flicker fix): once converged, the exposure must
    // not chase sub-2% measurement noise (TAA jitter, foliage sway).
    // .g holds the anchored target; it only re-anchors when the raw
    // measurement strays more than 2% from it, so a static scene gets a
    // byte-stable exposure while real lighting changes re-anchor at
    // once and adapt at the normal rate.
    var anchor = prev.g;
    if (force_refresh) {
        anchor = raw_target;
    } else if (anchor < min_e * 0.5 || abs(raw_target - anchor) > anchor * 0.02) {
        anchor = raw_target;
    }
    // Proportional adaptation speed (flicker fix): the measurement is
    // downstream of TAA, so its residual wiggle produces small target
    // corrections; ramping them at full rate reads as a visible
    // brightness sweep that the tonemap + sharpen chain amplifies on
    // fine texture. Small gaps close glacially (imperceptible per
    // frame); a real scene change (>25% luminance) adapts at the full
    // authored rate.
    let gap = abs(anchor - prev.r) / max(prev.r, 1e-3);
    let rate_scale = smoothstep(0.0, 0.25, gap);
    // First frame: prev is 0; snap to target instead of crawling up.
    var smoothed = mix(prev.r, anchor, rate * rate_scale);
    if (force_refresh || prev.r < min_e * 0.5) {
        smoothed = anchor;
    }
    return vec4<f32>(smoothed, anchor, 0.0, 1.0);
}
";

/// Composite + tonemap fragment shader. Single fullscreen triangle
/// reads hdr_rt and writes ACES-tonemapped linear-RGB. Hardware
/// performs the linear→sRGB encode on write because the surface
/// format is sRGB.
pub(in crate::renderer) const COMPOSITE_SHADER_WGSL: &str = concat!(
    include_str!("tonemap_lut.wgsl"),
    include_str!("tonemap.wgsl"),
    "
struct CompositeParams {
    /// x = tonemap mode (0 = ACES, 1 = AgX)
    /// y = auto-exposure enabled (0 = off, uses manual x)
    /// z = manual exposure multiplier (used when auto is off)
    /// w = auto-exposure target key value (0.18 = 18% gray photo standard)
    params: vec4<f32>,
    /// Filmic-look knobs — all default to 0 (effect off).
    /// x = chromatic aberration strength (0..~0.01 radial UV offset)
    /// y = vignette strength (0..1, darkens corners)
    /// z = vignette softness (0..1, smaller = harder edge)
    /// w = film grain strength (0..~0.1 amplitude added to luma)
    filmic: vec4<f32>,
    /// x = grain seed (frame index, randomizes the noise per frame);
    /// y = sharpen strength (0 = off, ~0.25 subtle, ~0.5 punchy);
    /// z = authored camera-motion flag; w = path-tracing session.
    misc: vec4<f32>,
    /// x = output saturation (1 = neutral); y = colour-grade strength
    /// (0 = off); z = the grade table's edge in texels; w reserved.
    color: vec4<f32>,
    /// Night vision (`Renderer::set_night_vision`): x = cd/m2 per unit of
    /// scene radiance (0 = off), y = the blue shift's strength (0..1).
    night: vec4<f32>,
    white_balance: array<vec4<f32>, 3>,
    /// x = proj[2][2], y = proj[3][2]: linear depth for the AO upsample;
    /// z = 1: the indirect weight is in scene_tex's alpha, not in hdr_tex's.
    depth: vec4<f32>,
};

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var hdr_samp: sampler;
@group(0) @binding(2) var<uniform> u: CompositeParams;
@group(0) @binding(3) var exposure_tex: texture_2d<f32>;
@group(0) @binding(4) var exposure_samp: sampler;
@group(0) @binding(5) var ssao_tex: texture_2d<f32>;
@group(0) @binding(6) var ssao_samp: sampler;
@group(0) @binding(7) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(8) var tonemap_lut: texture_3d<f32>;
@group(0) @binding(9) var grade_lut: texture_3d<f32>;
@group(0) @binding(10) var receiver_albedo: texture_2d<f32>;
// The composed scene at render size, for its alpha after a platform upscaler.
@group(0) @binding(11) var scene_tex: texture_2d<f32>;

fn balance(c: vec3<f32>) -> vec3<f32> {
    if (u.white_balance[0].w == 0.0) { return c; }
    // Out-of-gamut negatives can turn bright in the compact ACES curve.
    return max(vec3<f32>(0.0), vec3<f32>(
        dot(u.white_balance[0].xyz, c),
        dot(u.white_balance[1].xyz, c),
        dot(u.white_balance[2].xyz, c),
    ));
}

// The half-resolution AO and contact pair at a full-resolution pixel. With the volume's contact
// term on (u.color.w), the four half-resolution texels around it are weighed by how near their
// depth is to the pixel's own, so the contact term of a lip or a nose does not spread a texel
// onto the skin beside it, nor the skin's onto them (issue 859). Otherwise the bilinear read, as
// before.
fn linear_scene_depth(d: f32) -> f32 {
    return abs(u.depth.y / (d + u.depth.x));
}
fn ao_upsampled(uv: vec2<f32>) -> vec2<f32> {
    if (!BLOOM_DETAILED_SURFACE || u.color.w < 0.5 || u.depth.y == 0.0) {
        return textureSampleLevel(ssao_tex, ssao_samp, uv, 0.0).rg;
    }
    let depth_dims = vec2<i32>(textureDimensions(scene_depth_tex));
    let d0 = textureLoad(scene_depth_tex, clamp(vec2<i32>(uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - 1), 0);
    // The sky has no occlusion and no contact; a bilinear read would take them from the wall
    // beside it.
    if (d0 >= 0.99999994) { return vec2<f32>(1.0); }
    let z0 = linear_scene_depth(d0);
    let dims = vec2<f32>(textureDimensions(ssao_tex));
    let f = uv * dims - 0.5;
    let base = floor(f);
    let t = f - base;
    var sum = vec2<f32>(0.0);
    var total = 0.0;
    var nearest = vec2<f32>(1.0);
    var nearest_dz = 1e30;
    for (var k = 0; k < 4; k = k + 1) {
        let corner = vec2<f32>(f32(k & 1), f32(k >> 1u));
        let texel = clamp(base + corner, vec2<f32>(0.0), dims - 1.0);
        let pair = textureLoad(ssao_tex, vec2<i32>(texel), 0).rg;
        let at = clamp(vec2<i32>((texel + 0.5) / dims * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - 1);
        let dz = abs(linear_scene_depth(textureLoad(scene_depth_tex, at, 0)) - z0) / z0;
        let bilinear = mix(1.0 - t.x, t.x, corner.x) * mix(1.0 - t.y, t.y, corner.y);
        let w = bilinear * exp(-dz / 0.01);
        sum = sum + pair * w;
        total = total + w;
        if (dz < nearest_dz) {
            nearest_dz = dz;
            nearest = pair;
        }
    }
    return select(nearest, sum / total, total > 1e-4);
}

override BLOOM_DETAILED_SURFACE: bool = true;
fn diffuse_visibility(pair: vec2<f32>, weight: f32, uv: vec2<f32>) -> vec3<f32> {
    if (!BLOOM_DETAILED_SURFACE || u.color.w < 0.5) { return vec3<f32>(mix(1.0, pair.r * pair.g, weight)); }
    let rho = saturate(textureSampleLevel(receiver_albedo, hdr_samp, uv, 0.0).rgb);
    // Jimenez et al., GTAO multi-bounce fit to diffuse interreflection.
    let a = 2.0404 * rho - 0.3324;
    let b = -4.7951 * rho + 0.6417;
    let c = 2.7552 * rho + 0.6903;
    let v = pair.r;
    let bounced = max(vec3<f32>(v), ((v*a+b)*v+c)*v);
    return mix(vec3<f32>(1.0), bounced, 0.35 + 0.65*weight) * mix(pair.g, 1.0, 0.45*weight);
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    var out: VsOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

// Tonemap — branches on u.params.x (0 = compact ACES, 1 = AgX,
// 2 = full ACES RRT+ODT fit; tonemap.wgsl). Extracted so the sharpen pass can
// tonemap neighbour HDR samples through the same path as the center pixel.
// AgX is read from its baked table (renderer/tonemap_lut.rs): the curve costs
// dozens of ALU ops and fifteen transcendentals, and this runs up to four times
// per pixel (centre, sharpen average, chromatic aberration R and B). On mobile
// GPUs that dominated the pass: the live state of two AgX evaluations cost a
// Pixel 4a 21 ms of a 25 ms composite at 1080x2340.
// Night vision: what a dark-adapted eye makes of a dim scene, by each
// pixel's own luminance. `c` is exposed scene radiance, `exposure` what it
// was multiplied by; u.night.x turns the unexposed value into cd/m2.
//   - Below about 5 cd/m2 the rods take over from the cones (the mesopic
//     range, down to 0.005 cd/m2 where the rods are alone). Brightness is
//     blended from the photopic luminance Y to the scotopic V' with the
//     CIE 191:2010 (MES2) weight m = 0.767 + 0.3334 log10(L), clamped.
//     V' from the tristimulus values is Larson's fit,
//     V' = Y (1.33 (1 + (Y + Z) / X) - 1.68), scaled so that white keeps
//     its brightness: blues and greens gain, reds lose (Purkinje's shift).
//   - Rods see no colour: chroma goes with the cones' share, from all of it
//     at 0.3 cd/m2 to none at 0.003 (the threshold of colour), or to
//     u.night.z of it where a game keeps some (a picture is looked at by
//     cones: with none it reads as black and white, not as night).
//   - What the rods give is seen as a slightly blue grey (Jensen et al.,
//     Night rendering, 2000: toward x = y = 0.25), by u.night.y.
// A flame's pool, a lit window and the moon's disc are bright enough to
// stay with the cones, so they keep their colour against the grey land.
fn night_vision(c: vec3<f32>, exposure: f32) -> vec3<f32> {
    if (u.night.x <= 0.0) { return c; }
    let y = max(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
    if (y <= 0.0) { return c; }
    let nits = y * u.night.x / max(exposure, 1e-9);
    let ll = log2(max(nits, 1e-7)) * 0.30103;
    let m = clamp(0.767 + 0.3334 * ll, 0.0, 1.0);
    if (m >= 1.0) { return c; }
    let x = max(dot(c, vec3<f32>(0.4124, 0.3576, 0.1805)), 1e-9);
    let z = max(dot(c, vec3<f32>(0.0193, 0.1192, 0.9505)), 0.0);
    let scot = clamp(y * (1.33 * (1.0 + (y + z) / x) - 1.68) / 2.573, 0.0, 4.0 * y);
    let bright = mix(scot, y, m);
    let cones = smoothstep(-2.5, -0.5, ll);
    let chroma = max(cones, u.night.z);
    // (the rods' blue lies over what they see, the kept colour included: a
    // pale warm stone by moonlight is a cooler pale stone, not a grey one)
    var rod_tint = mix(vec3<f32>(1.0), vec3<f32>(0.706, 0.990, 1.966), u.night.y);
    rod_tint = rod_tint / dot(rod_tint, vec3<f32>(0.2126, 0.7152, 0.0722));
    return mix(vec3<f32>(bright), c * (bright / y), chroma) * mix(rod_tint, vec3<f32>(1.0), cones);
}

fn tonemap_select(hdr: vec3<f32>) -> vec3<f32> {
    if (u.params.x < 0.5) {
        return aces_tone(hdr);
    }
    if (u.params.x > 1.5) {
        return aces_full_tone(hdr);
    }
    return textureSampleLevel(tonemap_lut, hdr_samp, tonemap_lut_uvw(hdr), 0.0).rgb;
}

// Hash-based pseudo-random in [0, 1). Cheap noise function for grain;
// not great for cryptography or stratified sampling, but visually
// indistinguishable from white noise at film-grain strengths.
fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Composite samples the TAA-blended HDR. The TAA pass has
    // already combined HDR + SSAO + bloom + SSR + fog into one
    // linear-HDR value, so all that's left is exposure, tonemap,
    // and the optional filmic-look layer (CA / vignette / grain).
    var sample_uv = in.uv;

    // Sample the composed HDR at the centre pixel. Chromatic
    // aberration used to sample here at 3 offsets and take R/G/B
    // from different UVs, but doing that on pre-tonemap HDR
    // (values 1-20) turns any sub-pixel specular highlight into
    // a magenta/green speckle: the R tap lands on a bright pixel,
    // the B tap on a dark one, and the colour ratio survives
    // tonemap as visible noise all over the frame. CA was moved
    // after tonemap below, where the values are bounded to [0,1]
    // and the offset reads a colour difference of a few percent
    // instead of a 10× ratio.
    let centre_sample = textureSample(hdr_tex, hdr_samp, sample_uv);
    var indirect_weight = centre_sample.a;
    if (u.depth.z > 0.5) {
        // The platform upscaler keeps no alpha: the weight as a bilinear
        // upscale would have left it at this pixel (platform_upscale.rs).
        indirect_weight = textureSampleLevel(scene_tex, hdr_samp, sample_uv, 0.0).a;
    }

    // Last-chance NaN/Inf scrub before tonemap. The main HDR pass
    // already self-compares its output, but compose mixes SSR + SSGI
    // + bloom + fog, any of which can introduce a non-finite value
    // (degenerate view rays, env UV pole, multi-scatter fresnel
    // divide). With TAA off, no neighborhood clamp exists upstream
    // to catch it — and tonemap(NaN) on Metal produces pink.
    let hdr_raw = select(vec3<f32>(0.0), centre_sample.rgb, centre_sample.rgb == centre_sample.rgb);

    // SSAO RT packs AO in R and contact shadow in G — multiplying
    // both gives combined darkening. The AO channel is bilaterally
    // blurred; G is the raw pixel-accurate contact result.
    //
    // Apply AO only in proportion to how INDIRECT this pixel's light
    // is. indirect_weight = 1 means fully shadowed (indirect lighting
    // only — full AO applies), weight = 0 means fully sunlit (direct
    // lighting dominates — AO shouldn't darken it). That's physically
    // correct: AO models the fact that nearby geometry occludes
    // ambient/bounce light, but it has nothing to say about a direct
    // ray from the sun, which the shadow map already handles. Sky
    // pixels get indirect_weight = 0 via the scene_compose pass (sky
    // albedo = 0) so AO also leaves them alone.
    let ao_pair = ao_upsampled(sample_uv);
    let ao_weighted = diffuse_visibility(ao_pair, indirect_weight, sample_uv);
    let hdr_ao = balance(hdr_raw * ao_weighted);

    // Exposure. Two modes:
    //   auto off → manual exposure multiplier (u.params.z).
    //   auto on  → read the smoothed exposure value from a 1×1
    //              texture populated by the exposure update pass.
    var exposure: f32;
    if (u.params.y < 0.5) {
        exposure = u.params.z;
    } else {
        exposure = textureSample(exposure_tex, exposure_samp, vec2<f32>(0.5, 0.5)).r;
    }
    let hdr = night_vision(hdr_ao * exposure, exposure);

    // Branch between ACES and AgX via the uniform. Costs one
    // compare per fragment; the dead branch gets DCE'd per-draw
    // since the uniform is constant across the frame.
    var ldr = tonemap_select(hdr);

    // --- Chromatic aberration (UE5 formula, post-tonemap) ---
    // Port of the CA block in UE5's PostProcessTonemap.usf lines
    // 320-342. Three pieces we take directly from Epic's shader:
    //
    //   1. LensUV-space (-1..+1) per-axis formula with a StartOffset
    //      dead-zone around the centre: shift = sign(lens) *
    //      saturate(|lens| - start) * scale. Inside the dead-zone
    //      the centre of the frame stays perfectly sharp; only the
    //      edges pick up the fringe, matching the way a real
    //      photographic lens disperses light at the periphery.
    //
    //   2. Separate R and B scales for wavelength dispersion.
    //      Red refracts less than blue in a real lens, so the B
    //      shift is ~1.5× the R shift (matches the typical default
    //      that ships in UE5's post-process volume).
    //
    //   3. Green is sampled at the centre UV (no shift). Only R and
    //      B fringe outward.
    //
    // We diverge from UE5 in one spot: UE5 samples HDR pre-tonemap
    // and relies on TAA's neighborhood clamp to bound the HDR
    // ratios. With TAA optional here, we run the offset samples
    // through the same AO + exposure + tonemap path and compose R
    // and B from the LDR results — so a bright specular firefly
    // can't ride the HDR ratio and survive tonemap as a magenta /
    // green speck across the whole frame.
    let ca_strength = u.filmic.x;
    if (ca_strength > 0.0) {
        let ca_r_scale = ca_strength;
        let ca_b_scale = ca_strength * 1.5;
        let start_offset = 0.25;

        let lens_uv = sample_uv * 2.0 - 1.0;
        let beyond = max(abs(lens_uv) - vec2<f32>(start_offset), vec2<f32>(0.0));
        let sign_lens = sign(lens_uv);
        let uv_r_lens = lens_uv - sign_lens * beyond * ca_r_scale;
        let uv_b_lens = lens_uv - sign_lens * beyond * ca_b_scale;
        let uv_r = uv_r_lens * 0.5 + 0.5;
        let uv_b = uv_b_lens * 0.5 + 0.5;

        let s_r = textureSample(hdr_tex, hdr_samp, uv_r);
        let s_b = textureSample(hdr_tex, hdr_samp, uv_b);
        let clean_r = select(vec3<f32>(0.0), s_r.rgb, s_r.rgb == s_r.rgb);
        let clean_b = select(vec3<f32>(0.0), s_b.rgb, s_b.rgb == s_b.rgb);
        let ao_r_pair = textureSample(ssao_tex, ssao_samp, uv_r).rg;
        let ao_b_pair = textureSample(ssao_tex, ssao_samp, uv_b).rg;
        let ao_r = diffuse_visibility(ao_r_pair, s_r.a, uv_r);
        let ao_b = diffuse_visibility(ao_b_pair, s_b.a, uv_b);
        let ldr_r_full = tonemap_select(night_vision(balance(clean_r * ao_r) * exposure, exposure));
        let ldr_b_full = tonemap_select(night_vision(balance(clean_b * ao_b) * exposure, exposure));
        ldr = vec3<f32>(ldr_r_full.r, ldr.g, ldr_b_full.b);
    }

    // --- Sharpen (post-tonemap unsharp mask) ---
    // Subtle lens-like crispening. Samples 4 neighbour HDR values,
    // averages them in HDR, then runs ONE tonemap on the average and
    // adds the (centre - avg) difference back scaled by
    // `sharpen_strength`. Operating in LDR post-tonemap avoids the
    // classic problem of HDR sharpen blowing out highlights (the
    // unsharp of a bright pixel against a dark one gets amplified
    // into an ugly rim). tonemap(avg) instead of avg(tonemap) is a
    // deliberate approximation: for a 1-px cross kernel the two agree
    // to well under a percent except on hard HDR edges — where the
    // clamp bounds the difference anyway — and it turns 4 extra
    // tonemap evaluations per pixel into 1. At 4K output the exact
    // version measurably dominated the whole composite pass.
    let sharpen_strength = u.misc.y;
    if (sharpen_strength > 0.0) {
        let dims = vec2<f32>(textureDimensions(hdr_tex));
        let t = vec2<f32>(1.0 / dims.x, 1.0 / dims.y);
        let ox = vec2<f32>(t.x, 0.0);
        let oy = vec2<f32>(0.0, t.y);
        var h_r = textureSample(hdr_tex, hdr_samp, sample_uv + ox).rgb;
        var h_l = textureSample(hdr_tex, hdr_samp, sample_uv - ox).rgb;
        var h_d = textureSample(hdr_tex, hdr_samp, sample_uv + oy).rgb;
        var h_u = textureSample(hdr_tex, hdr_samp, sample_uv - oy).rgb;
        var sharpen_hdr_scale = ao_weighted * exposure;
        // Coloured AO must precede adaptation, just as at the centre.
        if (u.white_balance[0].w != 0.0) {
            h_r = balance(h_r * ao_weighted);
            h_l = balance(h_l * ao_weighted);
            h_d = balance(h_d * ao_weighted);
            h_u = balance(h_u * ao_weighted);
            sharpen_hdr_scale = vec3<f32>(exposure);
        }
        let h_avg = (h_r + h_l + h_d + h_u) * 0.25 * sharpen_hdr_scale;
        let avg = tonemap_select(night_vision(h_avg, exposure));
        // Recover contrast lost by the temporal resolve without drawing the
        // dark/bright overshoot pair that makes ordinary unsharp masks look
        // inked. The candidate may move a transition toward either endpoint,
        // but its luma may never exceed the extrema already present in the
        // five-pixel source neighborhood.
        let raw_detail = clamp(ldr - avg, vec3<f32>(-0.12), vec3<f32>(0.12));
        let luma_axis = vec3<f32>(0.2126, 0.7152, 0.0722);
        let h_center_luma = max(dot(hdr, luma_axis), 0.0);
        let h_r_luma = max(dot(night_vision(h_r * sharpen_hdr_scale, exposure), luma_axis), 0.0);
        let h_l_luma = max(dot(night_vision(h_l * sharpen_hdr_scale, exposure), luma_axis), 0.0);
        let h_d_luma = max(dot(night_vision(h_d * sharpen_hdr_scale, exposure), luma_axis), 0.0);
        let h_u_luma = max(dot(night_vision(h_u * sharpen_hdr_scale, exposure), luma_axis), 0.0);
        let h_min_luma = min(h_center_luma,
            min(min(h_r_luma, h_l_luma), min(h_d_luma, h_u_luma)));
        let h_max_luma = max(h_center_luma,
            max(max(h_r_luma, h_l_luma), max(h_d_luma, h_u_luma)));
        if (u.misc.w > 0.5) {
            // Path tracing keeps the established filter byte-for-byte for the
            // whole session. Raster depth is not authoritative after PT takes
            // ownership, and progressive mode must not visibly switch output
            // filters at the ownership handoff.
            let edge_contrast = abs(dot(ldr, luma_axis) - dot(avg, luma_axis));
            let relative_hdr_span =
                (h_max_luma - h_min_luma) / max(h_max_luma, 0.05);
            let ldr_detail_weight = 1.0 - smoothstep(0.08, 0.24, edge_contrast);
            let silhouette_weight = 1.0 - smoothstep(0.30, 0.65, relative_hdr_span);
            let detail_weight = min(ldr_detail_weight, silhouette_weight);
            let detail = raw_detail * detail_weight;
            ldr = clamp(
                ldr + detail * sharpen_strength,
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
        } else {
            var detail_weight = 1.0;
            var effective_sharpen_strength = sharpen_strength;
            if (u.misc.z > 0.5) {
                // Preserve the qualified moving-camera classifier and strength
                // ceiling so settled detail cannot turn into crawling edges.
                let edge_contrast = abs(dot(ldr, luma_axis) - dot(avg, luma_axis));
                let relative_hdr_span =
                    (h_max_luma - h_min_luma) / max(h_max_luma, 0.05);
                let ldr_detail_weight = 1.0 - smoothstep(0.08, 0.24, edge_contrast);
                let silhouette_weight = 1.0 - smoothstep(0.30, 0.65, relative_hdr_span);
                detail_weight = min(ldr_detail_weight, silhouette_weight);
                effective_sharpen_strength = min(sharpen_strength, 0.50);
            } else {
                // A one-sample depth derivative distinguishes a same-surface
                // texture edge from an object silhouette. Convert standard
                // depth to a logarithmic distance proxy so the classifier has
                // comparable sensitivity in the Bistro interior and far
                // street. This costs one depth read, no pass/history image,
                // and keeps sloped continuous surfaces in the detail path.
                let depth_dims = vec2<i32>(textureDimensions(scene_depth_tex));
                let depth_coord = clamp(
                    vec2<i32>(floor(sample_uv * vec2<f32>(depth_dims))),
                    vec2<i32>(0),
                    depth_dims - vec2<i32>(1),
                );
                let scene_depth = textureLoad(scene_depth_tex, depth_coord, 0);
                let log_distance = -log2(max(1.0 - scene_depth, 0.00001));
                let depth_gradient = max(abs(dpdx(log_distance)), abs(dpdy(log_distance)));
                detail_weight = 1.0 - smoothstep(0.025, 0.12, depth_gradient);
            }
            let candidate = clamp(
                ldr + raw_detail * (effective_sharpen_strength * 0.90 * detail_weight),
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
            // Reuse the centre pixel's tone response to map the local HDR luma
            // hull into display space. Exact neighbour tonemaps would require
            // four more expensive tone-curve evaluations per output pixel;
            // this local slope is conservative at highlights and costs no
            // additional texture reads or graph passes.
            let ldr_luma = dot(ldr, luma_axis);
            let local_tone_slope = ldr_luma / max(h_center_luma, 0.0001);
            let ldr_min_luma = clamp(h_min_luma * local_tone_slope, 0.0, 1.0);
            let ldr_max_luma = clamp(h_max_luma * local_tone_slope, 0.0, 1.0);
            let candidate_luma = dot(candidate, luma_axis);
            let bounded_luma = clamp(candidate_luma, ldr_min_luma, ldr_max_luma);
            // Equal-channel luma correction preserves the candidate's chroma
            // and is exact because the Rec.709 coefficients sum to one.
            ldr = clamp(
                candidate + vec3<f32>(bounded_luma - candidate_luma),
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
        }
    }

    // Output color adjustment. Keep this after sharpening so saturation does
    // not change the luma-domain edge classifier or amplify temporal detail.
    // Grade in display/sRGB space, matching artist tools and Godot's BCS
    // stage, then return to linear because the swapchain performs the final
    // sRGB encoding. A value of 1.0 skips the conversion and is exactly
    // neutral for existing scenes.
    let saturation = u.color.x;
    if (abs(saturation - 1.0) > 0.0001) {
        let display = select(
            12.92 * ldr,
            1.055 * pow(max(ldr, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055,
            ldr > vec3<f32>(0.0031308),
        );
        let gray = dot(display, vec3<f32>(1.0 / 3.0));
        let graded = clamp(
            vec3<f32>(gray) + saturation * (display - vec3<f32>(gray)),
            vec3<f32>(0.0), vec3<f32>(1.0),
        );
        ldr = select(
            graded / 12.92,
            pow((graded + 0.055) / 1.055, vec3<f32>(2.4)),
            graded > vec3<f32>(0.04045),
        );
    }

    // --- Colour grade (renderer/color_grade.rs) ---
    // A display-referred table: encode, look up, blend, decode. Texel centres
    // are the table's samples, hence the half-texel inset.
    let grade_strength = u.color.y;
    if (grade_strength > 0.0) {
        let c = clamp(ldr, vec3<f32>(0.0), vec3<f32>(1.0));
        let display = select(
            12.92 * c,
            1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055,
            c > vec3<f32>(0.0031308),
        );
        let n = max(u.color.z, 2.0);
        let graded_display = mix(
            display,
            textureSampleLevel(grade_lut, hdr_samp, (display * (n - 1.0) + 0.5) / n, 0.0).rgb,
            grade_strength,
        );
        ldr = select(
            graded_display / 12.92,
            pow((graded_display + 0.055) / 1.055, vec3<f32>(2.4)),
            graded_display > vec3<f32>(0.04045),
        );
    }

    // --- Vignette (post-tonemap) ---
    // Smooth radial darkening. Applied after tonemap so it stays
    // perceptually uniform across exposures (otherwise bright
    // scenes wash out the vignette).
    let vig_strength = u.filmic.y;
    if (vig_strength > 0.0) {
        let vig_softness = max(u.filmic.z, 0.001);
        let dist = length(in.uv - vec2<f32>(0.5, 0.5));
        // smoothstep gives a natural falloff; remap so strength=1
        // fully blackens the corner and softness controls width.
        let edge = smoothstep(0.5 - vig_softness, 0.75, dist);
        ldr = ldr * (1.0 - edge * vig_strength);
    }

    // --- Film grain (post-tonemap) ---
    // Per-pixel noise added to luma. Animated by frame seed in
    // misc.x so grain crawls naturally; if seed stays fixed (e.g.
    // headless screenshots) the grain freezes.
    let grain_strength = u.filmic.w;
    if (grain_strength > 0.0) {
        let seed = u.misc.x;
        let n = hash21(in.uv * 1024.0 + vec2<f32>(seed, seed * 1.7)) - 0.5;
        ldr = ldr + vec3<f32>(n * grain_strength);
    }

    return vec4<f32>(ldr, 1.0);
}
",
);

/// Bakes agx_curve() into the AgX table (renderer/tonemap_lut.rs): one texel
/// per HDR colour on the table's grid.
pub(in crate::renderer) const TONEMAP_LUT_BAKE_WGSL: &str = concat!(
    include_str!("tonemap_lut.wgsl"),
    include_str!("tonemap.wgsl"),
    "
@group(0) @binding(0) var lut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn bake(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= vec3<u32>(u32(TONEMAP_LUT_SIZE)))) {
        return;
    }
    textureStore(lut, id, vec4<f32>(agx_curve(tonemap_lut_hdr(id)), 1.0));
}
",
);
