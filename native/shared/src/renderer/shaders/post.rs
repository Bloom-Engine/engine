//! Post-processing: bloom, DoF, motion blur, SSS, compose, TAA, exposure, composite, upscale, RCAS.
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
    if (center_depth >= 0.9999) {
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
pub(in crate::renderer) const SCENE_COMPOSE_SHADER_WGSL: &str = "
override BLOOM_DETAILED_SURFACE: bool = true;
struct SceneComposeParams {
    /// x = bloom intensity; y/z/w padding.
    misc: vec4<f32>,
    /// Inverse of the current-frame view-projection (world-pos reconstruction).
    inv_vp: mat4x4<f32>,
    /// Fog tint (rgb) + density (w).
    fog_color_density: vec4<f32>,
    /// Fog: x = height_ref, y = falloff rate, zw padding.
    fog_params: vec4<f32>,
    /// Sun shafts: xy = projected sun UV, z = strength, w = decay.
    sun_shaft_uv_strength: vec4<f32>,
    /// Sun shaft tint (rgb, w padding).
    sun_shaft_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SceneComposeParams;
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
        let texel = 1.0 / vec2<f32>(textureDimensions(depth_tex));
        let z = textureSampleLevel(depth_tex, depth_samp, in.uv, 0u);
        var filtered = hdr;
        var weights = 1.0;
        for (var i = 0u; i < 4u; i++) {
            let axis = select(vec2<f32>(texel.x, 0.0), vec2<f32>(0.0, texel.y), i >= 2u);
            let near_uv = in.uv + axis * select(-1.0, 1.0, (i & 1u) != 0u);
            let adjacent = textureSampleLevel(depth_tex, depth_samp, near_uv, 0u);
            let separation = abs(z-adjacent) / max(0.00001, 1.0-min(z,adjacent));
            let w = 0.62*smoothstep(0.015,0.12,separation);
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
            let max_km = u.misc.z;
            let depth_slice = clamp(dist_km / max_km, 0.0, 1.0);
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
            let first_km = 0.5 * max_km / f32(textureDimensions(aerial_tex).z);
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
        let norm = accum / f32(n_samples);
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
";

/// TAA shader. Reads `composed_rt` (scene HDR + post-effects + fog +
/// shafts already merged upstream) and performs only temporal
/// reprojection with neighborhood clamp, blending against the
/// history RT. For static scenes the blend converges in ~10 frames
/// to a fully sub-pixel-resolved image.
pub(in crate::renderer) const TAA_SHADER_WGSL: &str = concat!(
    include_str!("taa_reconstruction.wgsl"),
    "
struct TaaParams {
    /// abs(x) = blend factor (current-frame weight); sign(x) = whether the
    /// unjittered camera transform moved; yz = the CURRENT frame's
    /// jitter as a composed-texture UV offset (see the unjitter note at the
    /// current-frame sample); abs(w) = render scale, with positive sign for
    /// perspective depth and negative sign for orthographic depth.
    params: vec4<f32>,
    /// Inverse of the current-frame view-projection matrix —
    /// reconstructs world-space position for history reprojection.
    inv_vp: mat4x4<f32>,
    /// Previous-frame view-projection — projects world pos into
    /// history UV.
    prev_vp: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: TaaParams;
@group(0) @binding(1) var composed_tex: texture_2d<f32>;
@group(0) @binding(2) var composed_samp: sampler;
@group(0) @binding(3) var history_tex: texture_2d<f32>;
@group(0) @binding(4) var history_samp: sampler;
@group(0) @binding(5) var depth_tex: texture_depth_2d;
@group(0) @binding(6) var depth_samp: sampler;
@group(0) @binding(7) var velocity_tex: texture_2d<f32>;
@group(0) @binding(8) var velocity_samp: sampler;
@group(0) @binding(9) var history_depth_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct TaaOut {
    @location(0) color: vec4<f32>,
    /// R = geometric depth; G packs persistent history confidence and the
    /// independent detail lock, with a negative encoded range retaining prior
    /// reactive coverage.
    @location(1) provenance_history: vec2<f32>,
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

// Sky is the cleared depth, exactly 1.0 (one-ulp slack for driver rounding),
// as in the AO linearize pass. The former 0.9999 threshold assumed reversed or
// near-linear depth: with Bloom's forward-Z projection 1 - depth = near / z, so
// 0.9999 already fired at 1000 x near (100 m at near 0.01). Every surface past
// that distance took the sky's direction-only reprojection through the
// JITTERED inverse and previous matrices, so a static camera sampled its
// history at the frame-to-frame jitter difference (up to one render pixel)
// and bilinearly re-filtered it every frame: distant detail smeared, and the
// misregistered history laid sky colour along every silhouette.
const TAA_SKY_DEPTH: f32 = 0.99999994;
// Below this depth the former classification already treated a surface as
// geometry; everything there stays byte-for-byte as it was.
const TAA_LEGACY_SKY_DEPTH: f32 = 0.9999;

// The i-th neighbour of the four-pixel cross: left, right, up, down. Computed
// rather than read from a local array: SPIR-V can't index a constant array with
// a runtime value, so such an array becomes function memory, which mobile GPUs
// (Adreno) keep in scratch memory.
fn cross_offset(i: i32) -> vec2<i32> {
    return select(vec2<i32>(0, 2 * i - 5), vec2<i32>(2 * i - 1, 0), i < 2);
}

// RGB <-> YCoCg conversions. Reversible, linear, cheap (no matrix
// multiply). Used by the TAA neighborhood clamp so we can bound
// history's luma (Y) against the source neighborhood's statistical
// range while leaving chroma (Co, Cg) alone — the per-channel RGB
// clamp was causing chromatic sparkle on grazing-angle stone.
fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    let Co = c.r - c.b;
    let tmp = c.b + Co * 0.5;
    let Cg = c.g - tmp;
    let Y  = tmp + Cg * 0.5;
    return vec3<f32>(Y, Co, Cg);
}
fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let tmp = c.x - c.z * 0.5;
    let g   = c.z + tmp;
    let b   = tmp - c.y * 0.5;
    let r   = c.y + b;
    return vec3<f32>(r, g, b);
}

// Five-tap Catmull-Rom history lookup for native-scale frames under camera
// motion: no upsample to disturb, and it keeps the detail that per-frame
// resampling drains. Other motion keeps the corpus-qualified lookup below.
fn sample_history_catmull_rom(uv: vec2<f32>) -> vec4<f32> {
    let tex_size = vec2<f32>(textureDimensions(history_tex));
    let inv_size = 1.0 / tex_size;
    let sample_pos = uv * tex_size;
    let tex_pos1 = floor(sample_pos - 0.5) + 0.5;
    let f = sample_pos - tex_pos1;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let offset12 = w2 / w12;
    let tp0 = (tex_pos1 - 1.0) * inv_size;
    let tp3 = (tex_pos1 + 2.0) * inv_size;
    let tp12 = (tex_pos1 + offset12) * inv_size;
    var result = vec4<f32>(0.0);
    result += textureSampleLevel(history_tex, history_samp, vec2<f32>(tp12.x, tp0.y), 0.0) * w12.x * w0.y;
    result += textureSampleLevel(history_tex, history_samp, vec2<f32>(tp0.x, tp12.y), 0.0) * w0.x * w12.y;
    result += textureSampleLevel(history_tex, history_samp, vec2<f32>(tp12.x, tp12.y), 0.0) * w12.x * w12.y;
    result += textureSampleLevel(history_tex, history_samp, vec2<f32>(tp3.x, tp12.y), 0.0) * w3.x * w12.y;
    result += textureSampleLevel(history_tex, history_samp, vec2<f32>(tp12.x, tp3.y), 0.0) * w12.x * w3.y;
    let weight = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(result / weight, vec4<f32>(0.0));
}


// History lives at output resolution. A bilinear lookup is exact while a
// reprojected coordinate remains on an output texel centre, but under camera
// or object motion it averages four already-filtered history pixels. Repeating
// that every frame progressively removes texture and silhouette detail. Keep
// one history fetch, but compress its bilinear phase continuously toward the
// nearest completed output sample. This retains more detail without the hard
// half-texel transitions of point history sampling. Renderer-known camera
// motion selects this path; object-only reprojection retains its established
// behavior until it has an independently qualified phase policy. The
// stationary path is
// byte-for-byte the original lookup so settled temporal supersampling is not
// disturbed. Later variance, depth, and reactive guards still decide whether
// a moving sample belongs to the current surface.
fn sample_history_reprojected(uv: vec2<f32>, camera_moving: bool, object_moving: bool) -> vec4<f32> {
    if (!camera_moving && !object_moving) {
        return textureSampleLevel(history_tex, history_samp, uv, 0.0);
    }
    let dims = vec2<f32>(textureDimensions(history_tex));
    let history_pixel = uv * dims - vec2<f32>(0.5);
    let base = floor(history_pixel);
    let phase = fract(history_pixel);
    let compressed_phase = phase * phase * (vec2<f32>(3.0) - 2.0 * phase);
    let compressed_uv = (base + compressed_phase + vec2<f32>(0.5)) / dims;
    return textureSampleLevel(history_tex, history_samp, compressed_uv, 0.0);
}

@fragment
fn fs_main(in: VsOut) -> TaaOut {
    // composed_tex already carries HDR + SSR + SSGI*albedo + bloom +
    // fog + shafts — TAA only needs to reproject history and blend.
    // Alpha carries `indirect_weight` (see scene_compose) which the
    // composite pass reads to apply AO only to indirect-dominated
    // pixels; pass it through blended with the colour so history
    // stays consistent.
    // Both current reconstruction and neighborhood statistics operate in the
    // same input texture domain. Compute its size/reciprocal once per output
    // pixel and share it; the previous shader repeated the dimension queries
    // and reciprocal divisions in both stages.
    let input_size = vec2<f32>(textureDimensions(composed_tex));
    let input_texel = 1.0 / input_size;
    var current_weight = abs(u.params.x);
    let camera_moving = u.params.x < 0.0;
    let reconstruction_scale = clamp(abs(u.params.w), 0.5, 1.0);
    // The material-aware variant replaces this compile-time constant. The
    // ordinary lazy topology consumes prior reactive provenance immediately.
    let preserve_reactive_history = false;

    // Fractional reconstruction reads the current color at the jitter-corrected
    // source phase. Select depth and velocity from that same input position;
    // using the unshifted output UV could cross a low-resolution texel boundary
    // and make reprojection/provenance belong to a different surface sample.
    // Native and half-scale TAA deliberately keep their established geometry
    // lookups byte-for-byte. The default 0.75 tier owns this correction during
    // real camera motion, where the moving native-reference corpus qualifies
    // it independently from settled and legacy-half reconstruction.
    let reconstruction_geometry_phase =
        reconstruction_scale >= 0.75 && reconstruction_scale < 0.95 && camera_moving;
    var geometry_uv = in.uv;
    if (reconstruction_geometry_phase) {
        geometry_uv = geometry_uv + u.params.yz;
    }

    // Closest-depth velocity dilation. Sampling the low-resolution velocity
    // buffer linearly mixed foreground motion with zero/background motion at
    // silhouettes. The resulting half-vector reprojected into neither
    // surface, producing translucent gray trails while turning the camera.
    // Select the closest sample in a bounded 3x3 input footprint so thin
    // foreground geometry owns the history lookup around its edge.
    let depth_dims = vec2<i32>(textureDimensions(depth_tex));
    let depth_max_coord = depth_dims - vec2<i32>(1);
    let center_coord = clamp(
        vec2<i32>(floor(geometry_uv * vec2<f32>(depth_dims))),
        vec2<i32>(0),
        depth_max_coord,
    );
    var closest_coord = center_coord;
    var depth = textureLoad(depth_tex, center_coord, 0);
    for (var i = 0; i < 4; i = i + 1) {
        let coord = clamp(center_coord + cross_offset(i), vec2<i32>(0), depth_max_coord);
        let candidate_depth = textureLoad(depth_tex, coord, 0);
        if (candidate_depth < depth) {
            depth = candidate_depth;
            closest_coord = coord;
        }
    }
    var selected_depth_uv = in.uv;
    if (reconstruction_geometry_phase) {
        selected_depth_uv =
            (vec2<f32>(closest_coord) + vec2<f32>(0.5)) * input_texel;
    }
    let ndc = vec4<f32>(
        selected_depth_uv.x * 2.0 - 1.0,
        (1.0 - selected_depth_uv.y) * 2.0 - 1.0,
        depth,
        1.0,
    );
    let world_h = u.inv_vp * ndc;
    let world = world_h.xyz / world_h.w;

    // Persist a geometric depth key beside color history. Perspective clip-W
    // is positive linear view distance; orthographic clip-W is constant, so
    // that projection stores NDC depth instead. Sky gets an explicit far key.
    let perspective = u.params.w > 0.0;
    let current_depth_key = select(
        depth,
        select(1.0 / max(abs(world_h.w), 0.000001), 10000.0, depth >= TAA_SKY_DEPTH),
        perspective,
    );
    // Surfaces in the far band [TAA_LEGACY_SKY_DEPTH, TAA_SKY_DEPTH) now keep
    // geometric provenance. Their float depth resolves view distance only in
    // steps of about z * z * 2^-23 / near (half a metre at 300 m from a 0.01
    // near plane), so widen the depth test by two such steps there. dW/dNDCz
    // is column 2's w of the inverse view-projection.
    let far_band = perspective && depth >= TAA_LEGACY_SKY_DEPTH && depth < TAA_SKY_DEPTH;
    var depth_key_quantum = 0.0;
    if (far_band) {
        let w_next = world_h.w + 1.2e-7 * u.inv_vp[2].w;
        depth_key_quantum = abs(1.0 / max(abs(w_next), 0.000001) - current_depth_key);
    }
    let prev_world_clip = u.prev_vp * vec4<f32>(world, 1.0);
    var expected_prev_depth = select(
        prev_world_clip.z / max(abs(prev_world_clip.w), 0.000001),
        prev_world_clip.w,
        perspective,
    );

    let vel = textureLoad(velocity_tex, closest_coord, 0).rg;
    var velocity_divergence = 0.0;
    if (any(closest_coord != center_coord)) {
        let center_vel = textureLoad(velocity_tex, center_coord, 0).rg;
        velocity_divergence = length(vel - center_vel);
    }
    let vel_len = length(vel);
    let motion_alpha = smoothstep(0.0005, 0.008, vel_len);
    // Pixels this surface moved since the last frame, with the camera still.
    let object_motion_px = select(
        vel_len * f32(textureDimensions(history_tex).x),
        0.0,
        camera_moving,
    );
    let object_moving = object_motion_px > 0.05;
    let native_camera_motion_px = select(
        0.0,
        vel_len * f32(textureDimensions(history_tex).x),
        camera_moving && reconstruction_scale >= 0.95,
    );

    var prev_uv: vec2<f32>;
    if (depth >= TAA_SKY_DEPTH) {
        // Sky / far plane: the positional reconstruction divides by a
        // near-zero w and reprojects sky pixels onto arbitrary scene
        // points — the luma-only history clamp then locks that wrong
        // chroma in forever (uniform green/red sky tint). The sky is at
        // infinity, so reproject the view DIRECTION instead: exact under
        // camera rotation, translation-invariant by definition.
        let dir = world_h.xyz; // w ~ 0 at the far plane: xyz IS the direction
        let prev_clip = u.prev_vp * vec4<f32>(dir, 0.0);
        if (prev_clip.w > 0.00001) {
            let prev_ndc = prev_clip.xyz / prev_clip.w;
            prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 1.0 - (prev_ndc.y * 0.5 + 0.5));
        } else {
            prev_uv = in.uv;
        }
        expected_prev_depth = 10000.0;
    } else {
        // Geometry always owns a velocity texel, and a zero vector is a
        // meaningful result for a static surface. Falling back to prev_vp
        // when velocity was zero reintroduced the previous projection jitter
        // into an already unjittered full-resolution history surface. Each
        // static frame then sampled history at a different subpixel offset and
        // progressively averaged fine texture detail into a broad blur.
        prev_uv = vec2<f32>(in.uv.x - vel.x, in.uv.y + vel.y);
    }

    // Keep a static native-resolution sample on its OUTPUT pixel. The velocity
    // reference projection already reapplies the current jitter (EN-022), so
    // static history maps to that same pixel; fully undoing jitter here
    // low-pass filtered native labels and texture grain before accumulation.
    // Fractional-resolution reconstruction keeps the established alignment,
    // since one input pixel covers more than one output pixel. Blend only over
    // the final five percent of render scale so custom near-native scales do
    // not cross a hard sampling discontinuity. During actual motion restore
    // full current-frame alignment immediately; it bounds slow-pan phase crawl
    // while reprojection supplies the temporal sample location. Sky has no
    // geometry velocity, so include its actual directional reprojection
    // distance in the same motion classification.
    let reprojection_motion = max(vel_len, length(prev_uv - in.uv));
    var jitter_alignment = 1.0;
    // Uniform branch: fractional tiers keep the former shader path (and its
    // cost) exactly. Only near-native tiers pay for the motion classifier.
    if (reconstruction_scale > 0.95) {
        let static_jitter_alignment =
            1.0 - smoothstep(0.95, 1.0, reconstruction_scale);
        // The static path is deliberately narrow: even a very slow camera pan
        // must use the established aligned sample rather than intermittently
        // mixing between sharp and aligned phases across the image.
        let alignment_motion = smoothstep(0.0000001, 0.000001, reprojection_motion);
        jitter_alignment = mix(static_jitter_alignment, 1.0, alignment_motion);
    }
    let src_uv = in.uv + u.params.yz * jitter_alignment;
    var current_sample: vec4<f32>;
    var center_rgb: vec3<f32>;
    var fractional_coverage = 1.0;
    var fractional_mean = vec3<f32>(0.0);
    var fractional_stddev = vec3<f32>(0.0);
    var current_feature_lock = 0.0;
    var use_fractional_statistics = false;
    // This is uniform across the draw. Keep native reconstruction and its
    // already-qualified material response byte-for-byte unchanged.
    if (
        reconstruction_scale >= 0.5 &&
        reconstruction_scale < 0.95 &&
        current_weight < 0.999
    ) {
        let reconstructed = sample_fractional_lanczos2(
            src_uv,
            input_size,
            input_texel,
            reconstruction_scale,
        );
        current_sample = reconstructed.value;
        center_rgb = reconstructed.center.rgb;
        fractional_mean = reconstructed.mean;
        fractional_stddev = reconstructed.stddev;
        // Seed a persistent detail lock from statistics already required by
        // rectification. Restrict it to real camera motion: settled output is
        // byte-for-byte unchanged, while moving high-frequency detail can
        // retain history through a transient source-phase excursion.
        current_feature_lock = select(
            0.0,
            1.0,
            camera_moving &&
                reconstructed.stddev.x > max(abs(reconstructed.mean.x) * 0.05, 0.002),
        );
        // At half scale, the Lanczos taps move substantially with source
        // phase. Reusing their moments as a history-clamp neighborhood makes
        // the clamp breathe as the Halton phase advances. Keep history
        // validation on the stable output-footprint cross below 0.75 while
        // retaining the sharper sample itself.
        use_fractional_statistics = reconstruction_scale >= 0.75;
        // Preserve the separable kernel's phase coverage through accumulation.
        // At 0.75 its average raw weight is approximately 0.74 over a jitter
        // cycle; normalizing around that mean keeps Bloom's authored temporal
        // window while low-coverage phases contribute proportionally less.
        // The 0.5 path freezes coverage at the measured mean over all sixteen
        // Halton phases and both output-pixel parities. Per-phase coverage
        // changes are useful at 0.75, but at half scale they modulate alpha
        // enough to make a slow pan alternate between sharp and soft frames.
        fractional_coverage = select(
            0.784,
            clamp(reconstructed.weight / 0.74, 0.25, 2.0),
            reconstruction_scale >= 0.75,
        );
        current_weight = 1.0 - pow(1.0 - current_weight, fractional_coverage);
    } else {
        // History resets and the four-frame bootstrap retain the qualified
        // cubic. A single Lanczos phase is intentionally sharp; it is only
        // representative once temporal accumulation can combine phases.
        current_sample = sample_catmull_rom(src_uv, input_size, input_texel);
        center_rgb = textureSampleLevel(composed_tex, composed_samp, src_uv, 0.0).rgb;
    }
    let current = current_sample.rgb;
    let current_w = current_sample.a;

    var history = current;
    var history_w = current_w;
    var history_depth = current_depth_key;
    var history_confidence = 0.0;
    var history_reactive = 0.0;
    var history_feature_lock = 0.0;
    let history_in_bounds =
        prev_uv.x >= 0.0 && prev_uv.x <= 1.0 &&
        prev_uv.y >= 0.0 && prev_uv.y <= 1.0;
    // A current weight of 1 means there is no history to use (a reset, a camera
    // cut, the first frames). Do not read it at all: its stale confidence used
    // to feed the reconstruction-detail term below, so the frame after a cut
    // still carried the previous camera's image at one 8-bit level.
    if (history_in_bounds && current_weight < 0.999) {
        var h_sample = sample_history_reprojected(prev_uv, camera_moving, object_moving);
        if (native_camera_motion_px > 0.05) {
            h_sample = sample_history_catmull_rom(prev_uv);
        }
        history = h_sample.rgb;
        history_w = h_sample.a;
        let history_depth_dims = vec2<i32>(textureDimensions(history_depth_tex));
        let history_depth_coord = clamp(
            vec2<i32>(floor(prev_uv * vec2<f32>(history_depth_dims))),
            vec2<i32>(0),
            history_depth_dims - vec2<i32>(1),
        );
        let history_provenance = textureLoad(history_depth_tex, history_depth_coord, 0).rg;
        history_depth = history_provenance.r;
        let temporal_history = unpack_temporal_history(history_provenance.g);
        // Negative provenance came from a reactive frame. The ordinary path
        // resets its confidence and detail lock, consuming current color if the
        // last reactive contributor disappeared with its lazy topology.
        let history_payload_usable = select(
            1.0 - temporal_history.reactive,
            1.0,
            preserve_reactive_history,
        );
        history_confidence = temporal_history.confidence * history_payload_usable;
        history_feature_lock = temporal_history.feature_lock * history_payload_usable;
        history_reactive = temporal_history.reactive *
            select(0.0, 1.0, preserve_reactive_history);
    }

    // Reject history whose geometric provenance no longer matches the world
    // point reprojected into the previous camera. This is the missing guard
    // that color variance cannot provide: a pale counter and pale wall can be
    // statistically similar while belonging to different surfaces, creating
    // the translucent gray haze seen during camera motion.
    // Variance clamp in YCoCg (Karis 2014). Per-channel RGB min/max
    // clamping was producing chromatic sparkle on the stone floor
    // at grazing angles: high-frequency normal-map specular makes
    // each jittered frame's Cg/Co vary significantly, and clamping
    // each channel independently lets history's chroma get pinned
    // to whatever the current frame's specific Cg/Co range was.
    // Clamping only the *luma* axis (Y) preserves chroma stability
    // across frames; the 1σ variance range is a statistical clamp
    // that absorbs single-pixel outliers without collapsing to a
    // hard min/max bound.
    // Define the clipping neighborhood from the OUTPUT-pixel footprint mapped
    // into input texels. At 0.75 scale the old one-input-texel offsets mixed a
    // 33% wider spatial neighborhood into every history decision and softened
    // detail after confidence converged. Using the exact output footprint at
    // 0.75 and above remains stable in the slow-pan corpus. Lower tiers keep
    // the proven 0.8-input-pixel floor, where adjacent output positions are
    // too strongly correlated for a tighter statistical window. Packing scale
    // into the existing projection flag adds no uniform bytes, bindings,
    // samples, or passes.
    let statistics_footprint = select(
        0.80,
        reconstruction_scale,
        reconstruction_scale >= 0.75,
    );
    let statistics_texel = input_texel * statistics_footprint;
    // Keep the center statistical sample bilinear. The reconstructed current
    // contains the cubic filter's negative-lobe response; feeding that into
    // the variance estimate makes the clamp breathe with the reconstruction
    // phase even at native scale. This lookup existed in the baseline path,
    // so retaining it does not add a performance cost versus shipped TAA.
    var mean: vec3<f32>;
    var stddev: vec3<f32>;
    if (use_fractional_statistics) {
        mean = fractional_mean;
        stddev = fractional_stddev;
    } else {
        var m1 = rgb_to_ycocg(center_rgb);
        var m2 = m1 * m1;
        for (var i = 0; i < 4; i = i + 1) {
            let s_uv = src_uv + vec2<f32>(cross_offset(i)) * statistics_texel;
            let s_rgb = textureSampleLevel(composed_tex, composed_samp, s_uv, 0.0).rgb;
            let s = rgb_to_ycocg(s_rgb);
            m1 = m1 + s;
            m2 = m2 + s * s;
        }
        let n_samples = 5.0;
        mean = m1 / n_samples;
        // A five-sample cross measures 3/5 of the first-order variance measured by
        // the former 3x3 grid over the same radius (2/5 versus 2/3 per axis).
        // Correct that known sampling bias so the history clip preserves the same
        // linear-ramp bandwidth while spending the four saved reads on the exact
        // cubic's diagonal lobes.
        let variance =
            max(m2 / n_samples - mean * mean, vec3<f32>(0.0)) * (5.0 / 3.0);
        stddev = sqrt(variance);
    }

    // Motion-aware γ + alpha. At rest γ=1.25 lets sub-pixel jitter
    // history through for smooth accumulation. Under any camera
    // motion γ collapses fast to 0.25 — forces reprojected
    // history within a quarter-sigma of the neighborhood mean,
    // which is tight enough to reject the 'dark column in
    // history, bright wall in current' case that the wider band
    // let slip. alpha ramps to 0.85 at the same time so remaining
    // history contributes only 15 %.
    let gamma = mix(1.25, 0.25, motion_alpha);
    let y_min = mean.x - gamma * stddev.x;
    let y_max = mean.x + gamma * stddev.x;

    let history_ycocg = rgb_to_ycocg(history);
    let history_y_clamped = clamp(history_ycocg.x, y_min, y_max);
    // Chroma is clamped too, but at 3x the luma band (flicker fix).
    // Fully unclamped chroma let stale history colour bleed through on
    // high-contrast edges — green terrain fringing crawling along cloud
    // and canopy silhouettes during camera motion. The loose band keeps
    // the anti-sparkle intent of the luma-only design (a hard
    // per-channel clamp caused chromatic sparkle on grazing stone)
    // while bounding gross cross-object colour bleed.
    let c_gamma = gamma * 3.0;
    let co_clamped = clamp(history_ycocg.y,
        mean.y - c_gamma * stddev.y, mean.y + c_gamma * stddev.y);
    let cg_clamped = clamp(history_ycocg.z,
        mean.z - c_gamma * stddev.z, mean.z + c_gamma * stddev.z);
    let clamped_history = ycocg_to_rgb(vec3<f32>(history_y_clamped, co_clamped, cg_clamped));

    // Color-change rejection has two deliberately different operating
    // ranges. During motion, a tight clamped-luma test helps flush a sample
    // that reprojected onto the wrong side of a textured silhouette. At rest,
    // however, jitter phases are SUPPOSED to differ inside the source
    // footprint: treating a perfectly ordinary 0.6-sigma texture excursion as
    // a disocclusion forced the low-resolution current sample into most Bistro
    // pixels every frame and prevented temporal super-resolution from ever
    // accumulating its sub-pixel samples.
    let history_dist = abs(history_y_clamped - mean.x);

    // A stationary scene can still change illumination/emissive state or
    // inherit poisoned chroma, so it is not safe to disable color rejection
    // outright. Collapse luma and half-weighted chroma into one max-norm
    // distance. This deliberately avoids a chroma vector length (sqrt) and
    // multiple smoothstep evaluations in the full-output-resolution pass.
    // Coherent lighting/material changes on a flat surface cross the broad
    // band immediately; valid jittered texture samples stay inside it and are
    // variance-clipped before blending.
    let raw_color_delta = abs(history_ycocg - mean);
    let gross_color_dist = max(
        raw_color_delta.x,
        max(raw_color_delta.y, raw_color_delta.z) * 0.5,
    );
    let gross_color_sigma = max(
        stddev.x,
        max(stddev.y, stddev.z) * 0.5,
    );
    let color_dist = mix(gross_color_dist, history_dist, motion_alpha);
    let reject_lo = mix(
        max(gross_color_sigma * 3.0, 0.02),
        stddev.x * 0.25,
        motion_alpha,
    );
    let reject_hi = mix(
        max(gross_color_sigma * 6.0, 0.06),
        max(stddev.x, 0.0001),
        motion_alpha,
    );
    let disocclusion = smoothstep(reject_lo, reject_hi, color_dist);

    // Depth provenance needs a screen gradient to tolerate a real geometric
    // edge. Static color-change classification needs the same quad footprint
    // below. Take both derivatives as one vector pair so the successful narrow
    // phase-strip detector does not add another derivative pair to full-screen
    // TAA.
    let temporal_gradients =
        abs(dpdx(vec2<f32>(expected_prev_depth, disocclusion))) +
        abs(dpdy(vec2<f32>(expected_prev_depth, disocclusion)));
    let depth_base_tolerance = 0.02 + abs(expected_prev_depth) * 0.005;
    let depth_tolerance = max(
        depth_base_tolerance,
        min(temporal_gradients.x * 2.0, depth_base_tolerance * 4.0),
    ) + depth_key_quantum * 2.0;
    let depth_error = abs(history_depth - expected_prev_depth);
    let raw_depth_disocclusion = select(
        0.0,
        smoothstep(depth_tolerance, depth_tolerance * 2.0, depth_error),
        history_in_bounds,
    );

    // A stationary projection still jitters the low-resolution depth raster.
    // Thin geometry and grazing, finely tessellated surfaces can therefore
    // alternate which depth owns an output pixel even though their temporal
    // color footprint remains compatible. Treating that coverage change as a
    // geometric disocclusion repeatedly discarded settled history and made
    // native and fractional Bistro detail flicker with a zero motion buffer.
    //
    // Suppress depth-only rejection only for the exact static case. Camera
    // motion keeps the renderer-owned camera flag; object motion keeps its
    // velocity or the closest-depth divergence signal; topology/material
    // changes still use reactive and broad color rejection. This adds no
    // samples or resources and does not weaken moving silhouettes.
    let static_zero_velocity = !camera_moving
        && vel_len < 0.0000001
        && velocity_divergence < 0.0000001;
    let jitter_coverage_compatible = gross_color_dist <= reject_hi;
    let depth_disocclusion = select(
        raw_depth_disocclusion,
        0.0,
        static_zero_velocity && jitter_coverage_compatible,
    );

    // Divergent neighbor motion marks a silhouette/disocclusion footprint.
    // Prefer the current frame there even when both individual vectors are
    // small, rather than allowing a long-lived cross-surface history average.
    let divergence_alpha = smoothstep(0.00025, 0.003, velocity_divergence);
    // Moving high-frequency reconstruction must not accumulate a long-lived
    // phase lag. Its existing detail classifier is already paid for by the
    // fractional rectification footprint; give those pixels a modest current
    // floor while leaving smooth surfaces and every stationary path unchanged.
    let feature_motion_floor = current_feature_lock *
        select(0.0, 0.15, vel_len >= 0.0005);
    let motion_ramped = max(
        max(mix(current_weight, 0.85, motion_alpha), divergence_alpha),
        feature_motion_floor,
    );
    // Reactive coverage is injected by the material-aware TAA variant. Keep a
    // concrete zero in the base shader so confidence policy is identical for
    // both variants and diagnostics can report the real persistent lock.
    let current_reactive = 0.0;
    let reactive = 0.0;
    // Confidence represents geometric/material continuity. Do not erase that
    // persistent fact for a luma-only neighborhood excursion: sub-pixel normal
    // and texture detail can cross the color-disocclusion threshold at rest,
    // and repeatedly unlocking those valid pixels turns detail into shimmer.
    // Color disocclusion still raises alpha below; it simply does not destroy
    // the longer-lived geometric lock.
    let temporal_rejection = max(depth_disocclusion, max(divergence_alpha, reactive));

    // A confidence value of 1 represents sixteen compatible samples. At rest,
    // enforce the unbiased running-average weight 1/(N+1) until lock; after
    // lock, the authored steady-state alpha takes over. Under even sub-pixel
    // motion the established motion policy already bounds stale history, so
    // disable bootstrap before 0.04 output pixels/frame rather than turning a
    // safe resolve into visibly noisier current samples during a slow pan.
    let history_usable = history_in_bounds && current_weight < 0.999;
    let history_sample_count = history_confidence * 16.0;
    let bootstrap_running_alpha = select(
        1.0,
        fractional_coverage / (history_sample_count + fractional_coverage),
        history_usable,
    );
    let bootstrap_static = 1.0 - smoothstep(0.00001, 0.0001, vel_len);
    let bootstrap_alpha = mix(current_weight, bootstrap_running_alpha, bootstrap_static);
    // A locked native pixel sees the same finite jitter phases repeat. The
    // authored 10% current weight makes them shimmer even when a slow pan has
    // valid, coherent reprojection. Keep every geometric/reactive guard and
    // the static 24-frame window. Compatible color excursions retain that
    // window; changes outside the band still unlock, while gradual lighting
    // converges normally. Coherent slow motion uses the qualified 8.5% cap.
    let settled_coherent_lock = select(
        0.0,
        1.0,
        history_confidence >= 0.999 &&
        (!camera_moving || reconstruction_scale > 0.95) &&
        reprojection_motion < 0.00025 &&
        jitter_coverage_compatible &&
        current_weight >= 0.095 &&
        temporal_rejection <= 0.01,
    );
    // A zero-velocity finite-depth surface is not disoccluding merely because
    // the next finite jitter phase shades a different point inside the same
    // output pixel. Restrict this protection to a narrow color-disocclusion
    // footprint: ordinary static pixels keep the authored 24-frame window,
    // broad lighting/material changes keep normal color rejection, and the
    // procedural sky remains free to animate without geometry velocity.
    let settled_static_phase_candidate = select(
        0.0,
        1.0,
        history_confidence >= 0.999 &&
        static_zero_velocity &&
        depth < TAA_SKY_DEPTH &&
        current_weight >= 0.095 &&
        temporal_rejection <= 0.01,
    );
    let rejected_color_phase = select(0.0, 1.0, disocclusion >= 0.10);
    let narrow_color_phase =
        rejected_color_phase * smoothstep(0.05, 0.50, temporal_gradients.y);
    let settled_static_phase_lock = settled_static_phase_candidate * narrow_color_phase;
    let settled_lock = max(settled_coherent_lock, settled_static_phase_lock);
    let static_current_cap = mix(0.041666667, 0.015625, settled_static_phase_lock);
    let settled_current_cap = select(static_current_cap, 0.085, camera_moving);
    let color_motion_ramped = max(motion_ramped, disocclusion);
    let settled_motion_ramped = mix(
        color_motion_ramped,
        min(color_motion_ramped, settled_current_cap),
        settled_lock,
    );
    let settled_bootstrap_alpha = mix(
        bootstrap_alpha,
        min(bootstrap_alpha, settled_current_cap),
        settled_lock,
    );
    let ramped_alpha = max(
        max(settled_motion_ramped, max(depth_disocclusion, reactive)),
        settled_bootstrap_alpha,
    );
    // Slow motion (a pixel or two a frame) sits below the ramp above while
    // every frame resamples the history: shorten the window once it moves.
    let alpha = max(
        ramped_alpha,
        0.25 * smoothstep(0.1, 1.0, max(object_motion_px, native_camera_motion_px)),
    );
    let accepted_history = select(0.0, 1.0 - temporal_rejection, history_usable);
    let next_history_confidence =
        min(history_confidence + 1.0 / 16.0, 1.0) * accepted_history;
    // Keep structural lifetime independent from ordinary color confidence.
    // Existing geometric/reactive acceptance, the broad color band, and a
    // stationary camera kill a stale lock; compatible moving detail seeds or
    // renews it. The lock only protects rectification, leaving the qualified
    // accumulation alpha intact.
    let feature_shading_stable = gross_color_dist <= reject_hi * 4.0;
    let protected_feature_lock = select(
        0.0,
        history_feature_lock,
        camera_moving && accepted_history >= 0.99 && feature_shading_stable,
    );
    let next_feature_lock = max(
        select(current_feature_lock, 0.0, current_reactive > 0.01),
        protected_feature_lock,
    );
    let rectification_lock = max(settled_static_phase_lock, protected_feature_lock);
    let stable_history = mix(clamped_history, history, rectification_lock);
    var blended = mix(stable_history, current, alpha);
    // The temporal average suppresses some of the reconstruction's
    // source-phase residual. On a settled stationary surface, feed a bounded
    // part of that already-computed current-vs-linear residual through the
    // temporal update: tying it to alpha lets history accumulate the detail
    // instead of exposing one source phase at full strength. During camera
    // motion, provenance now follows the same jitter-corrected input texel as
    // color; retain only two percent of the bounded current residual to avoid
    // replacing that stability with history lag. Object-only motion keeps its
    // established response. Render-scale changes rebuild the targets and
    // reset history, so policies cannot splice across one accumulation epoch.
    // This adds no samples and vanishes at native scale.
    let settled_static = history_confidence
        * (1.0 - motion_alpha)
        * select(1.0, 0.0, camera_moving);
    let fractional_reconstruction = 1.0 - smoothstep(0.95, 1.0, reconstruction_scale);
    let reconstruction_detail = clamp(
        current - center_rgb,
        vec3<f32>(-0.08),
        vec3<f32>(0.08),
    );
    let reconstruction_detail_weight = select(
        0.20,
        3.0 * alpha,
        reconstruction_scale >= 0.75,
    );
    // Retain the qualified two-percent moving residual on every fractional
    // surface. Pixels already admitted by the production high-frequency
    // detail classifier receive a bounded additional four percent. This
    // targets alpha-cutout foliage and authored microtexture without changing
    // smooth surfaces, adding samples, or widening the classifier.
    let moving_reconstruction_detail_weight = select(
        0.0,
        0.02 + 0.04 * current_feature_lock,
        reconstruction_geometry_phase,
    );
    blended = max(
        blended + reconstruction_detail *
            ((reconstruction_detail_weight * settled_static +
              moving_reconstruction_detail_weight) * fractional_reconstruction),
        vec3<f32>(0.0),
    );
    let blended_w = mix(history_w, current_w, alpha);
    return TaaOut(
        vec4<f32>(blended, blended_w),
        vec2<f32>(
            current_depth_key,
            pack_temporal_history(next_history_confidence, 0.0, next_feature_lock),
        ),
    );
}

// The fast TAA (set_taa_fast; the mobile default), for TAA resolving at its
// input's resolution: the current pixel as rendered, history clamped to the
// variance of the pixel and its 4-neighbour cross in YCoCg, one bilinear
// history fetch reprojected by the closest-depth velocity (the sky by its
// direction), and the same blend weight. The low-quality tier of desktop
// temporal AA (Unreal's lowest r.TemporalAA.Quality): without the
// reconstruction filters, provenance and lock heuristics above, a fraction of
// their registers and fetches. Writes the same targets; the provenance keeps
// the depth key and no confidence.
@fragment
fn fs_main_fast(in: VsOut) -> TaaOut {
    let dims = vec2<i32>(textureDimensions(composed_tex));
    let max_coord = dims - vec2<i32>(1);
    let coord = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), max_coord);
    let current_sample = textureLoad(composed_tex, coord, 0);

    var closest_coord = coord;
    var depth = textureLoad(depth_tex, coord, 0);
    var m1 = rgb_to_ycocg(current_sample.rgb);
    var m2 = m1 * m1;
    for (var i = 0; i < 4; i = i + 1) {
        let c = clamp(coord + cross_offset(i), vec2<i32>(0), max_coord);
        let d = textureLoad(depth_tex, c, 0);
        if (d < depth) {
            depth = d;
            closest_coord = c;
        }
        let s = rgb_to_ycocg(textureLoad(composed_tex, c, 0).rgb);
        m1 = m1 + s;
        m2 = m2 + s * s;
    }
    let mean = m1 / 5.0;
    let stddev = sqrt(max(m2 / 5.0 - mean * mean, vec3<f32>(0.0)) * (5.0 / 3.0));

    let ndc = vec4<f32>(in.uv.x * 2.0 - 1.0, (1.0 - in.uv.y) * 2.0 - 1.0, depth, 1.0);
    let world_h = u.inv_vp * ndc;
    let perspective = u.params.w > 0.0;
    let current_depth_key = select(
        depth,
        select(1.0 / max(abs(world_h.w), 0.000001), 10000.0, depth >= TAA_SKY_DEPTH),
        perspective,
    );
    let vel = textureLoad(velocity_tex, closest_coord, 0).rg;
    var prev_uv = vec2<f32>(in.uv.x - vel.x, in.uv.y + vel.y);
    if (depth >= TAA_SKY_DEPTH) {
        let prev_clip = u.prev_vp * vec4<f32>(world_h.xyz, 0.0);
        prev_uv = in.uv;
        if (prev_clip.w > 0.00001) {
            let prev_ndc = prev_clip.xyz / prev_clip.w;
            prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 1.0 - (prev_ndc.y * 0.5 + 0.5));
        }
    }

    var alpha = abs(u.params.x);
    var history_sample = current_sample;
    if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0))) {
        alpha = 1.0;
    } else {
        history_sample = textureSampleLevel(history_tex, history_samp, prev_uv, 0.0);
    }
    let gamma = mix(1.25, 0.25, smoothstep(0.0005, 0.008, length(vel)));
    let h = rgb_to_ycocg(history_sample.rgb);
    let lo = mean - stddev * vec3<f32>(gamma, gamma * 3.0, gamma * 3.0);
    let hi = mean + stddev * vec3<f32>(gamma, gamma * 3.0, gamma * 3.0);
    let clamped_history = ycocg_to_rgb(clamp(h, lo, hi));
    let blended = max(mix(clamped_history, current_sample.rgb, alpha), vec3<f32>(0.0));
    return TaaOut(
        vec4<f32>(blended, mix(history_sample.a, current_sample.a, alpha)),
        vec2<f32>(current_depth_key, pack_temporal_history(0.0, 0.0, 0.0)),
    );
}
",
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
    let indirect_weight = centre_sample.a;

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
    let ao_pair = textureSample(ssao_tex, ssao_samp, sample_uv).rg;
    let ao_weighted = diffuse_visibility(ao_pair, indirect_weight, sample_uv);
    let hdr_ao = hdr_raw * ao_weighted;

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
        let ldr_r_full = tonemap_select(night_vision(clean_r * ao_r * exposure, exposure));
        let ldr_b_full = tonemap_select(night_vision(clean_b * ao_b * exposure, exposure));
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
        let h_r = textureSample(hdr_tex, hdr_samp, sample_uv + ox).rgb;
        let h_l = textureSample(hdr_tex, hdr_samp, sample_uv - ox).rgb;
        let h_d = textureSample(hdr_tex, hdr_samp, sample_uv + oy).rgb;
        let h_u = textureSample(hdr_tex, hdr_samp, sample_uv - oy).rgb;
        let sharpen_hdr_scale = ao_weighted * exposure;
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
