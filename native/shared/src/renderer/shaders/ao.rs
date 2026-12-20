//! Hi-Z linear-depth pyramid + GTAO and its bilateral blur.
//! Split from renderer/shaders.rs.

/// Linearize the hardware depth buffer into mip 0 of the Hi-Z
/// pyramid. Stores *positive* view-space distance (|view_z|); sky
/// pixels use `HIZ_SKY_Z` so a minimum always favours real geometry.
pub(in crate::renderer) const HIZ_LINEARIZE_SHADER_WGSL: &str = "
struct Params {
    /// xy = inv_size (1/mip0_w, 1/mip0_h)
    /// z  = proj[2][2]
    /// w  = proj[3][2]
    params: vec4<f32>,
    /// xy = mip-0 size (u32). zw unused.
    size: vec4<u32>,
};

const HIZ_SKY_Z: f32 = 10000.0;

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var depth_samp: sampler;
@group(0) @binding(3) var hiz_out: texture_storage_2d<r32float, write>;

// Sky = the cleared depth (exactly 1.0; one-ulp slack for driver rounding). The previous 0.9999
// threshold was calibrated for a reversed-Z mindset: with this forward-Z projection, depth crams
// toward 1.0 so fast that 0.9999 already fires at ~35 m — every mid/far surface was written as
// 'sky' (10000).
// Otherwise view_z = p32 / (d + p22), stored as |view_z|. For this projection (p22 =
// far/(near-far), p32 = near*far/(near-far), both negative) the numerator and denominator are
// BOTH negative for geometry, so the quotient is the positive view depth. (A leading minus once
// flipped every geometry pixel negative, and the max() then clamped the whole pyramid to 0.0001.)
fn linear_depth(d: f32) -> f32 {
    if (d >= 0.99999994) { return HIZ_SKY_Z; }
    return max(u.params.w / (d + u.params.z), 0.0001);
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.xy;
    if (px.x >= u.size.x || px.y >= u.size.y) { return; }
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * u.params.xy;
    // The nearest of the four depths around the texel's centre (as the coarser levels take the
    // nearest of theirs). A gather there takes the same 2x2 in every row and column; a nearest
    // read at that exact corner took either row by rounding, differently from row to row, so
    // some rows held depth a pixel's slope off (issue 859: the contact march drew that as lines
    // along screen rows on a face up close).
    let quad = textureGather(depth_tex, depth_samp, uv);
    let linear_z = min(
        min(linear_depth(quad.x), linear_depth(quad.y)),
        min(linear_depth(quad.z), linear_depth(quad.w)),
    );
    textureStore(hiz_out, vec2<i32>(px), vec4<f32>(linear_z, 0.0, 0.0, 0.0));
}
";

/// Downsample one Hi-Z mip into the next. Uses `min` so the coarser
/// mip reports the nearest occluder in its footprint for SSGI.
pub(in crate::renderer) const HIZ_DOWNSAMPLE_SHADER_WGSL: &str = "
struct Params {
    /// xy = dst-mip size (u32). zw unused.
    size: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var dst_tex: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst = gid.xy;
    if (dst.x >= u.size.x || dst.y >= u.size.y) { return; }
    let src = vec2<i32>(dst * 2u);
    let a = textureLoad(src_tex, src + vec2<i32>(0, 0), 0).r;
    let b = textureLoad(src_tex, src + vec2<i32>(1, 0), 0).r;
    let c = textureLoad(src_tex, src + vec2<i32>(0, 1), 0).r;
    let d = textureLoad(src_tex, src + vec2<i32>(1, 1), 0).r;
    let m = min(min(a, b), min(c, d));
    textureStore(dst_tex, vec2<i32>(dst), vec4<f32>(m, 0.0, 0.0, 0.0));
}
";

/// GTAO scans level zero of the linear depth pyramid. A coarse minimum
/// loses the position of its sample, which biases horizons on slopes.
/// Reconstruct each tap at its texel centre, including the first step.
/// R is ambient visibility and G is contact shadow.
pub(in crate::renderer) const SSAO_SHADER_WGSL: &str = "
struct SsaoParams {
    /// xy = inv_size (1/half_w, 1/half_h), z = radius_ws, w = strength
    params: vec4<f32>,
    /// x = proj[0][0], y = proj[1][1], z = proj[2][0], w = proj[2][1]
    proj_row01: vec4<f32>,
    /// x = proj[2][2], y = proj[3][2] (unused here — Hi-Z already
    /// linearized; kept so host-side SsaoParams stays symmetric),
    /// z = 1/proj[0][0], w = 1/proj[1][1] (unused: the contact march
    /// projects with proj_row01, jitter included, issue 859).
    proj_z: vec4<f32>,
    light_dir_vs: vec4<f32>,
    /// x = half_w, y = half_h, z = frame_phase (0..3), w = first_frames
    /// flag (non-zero → force alpha=1 so history seeds from the current
    /// frame instead of a stale clear).
    size: vec4<u32>,
    /// x = temporal blend alpha (steady state, 4-frame EMA ≈ 0.25);
    /// y = per-frame Halton-5 rotation offset for direction basis
    /// (uncorrelated with TAA's Halton-2/3 pixel jitter so the two
    /// patterns don't resonate). z enables contact shadows.
    temporal: vec4<f32>,
};

const HIZ_SKY_Z: f32 = 10000.0;

// The history's B and A hold the linear depth of the pixel its AO belongs to, log-encoded across
// the two 8-bit channels (a step of about 0.014 % of the depth), so a history that reprojects onto
// another surface (a background just uncovered) is known and not blended in.
fn depth_encode(z: f32) -> vec2<f32> {
    let e = clamp(log2(1.0 + max(z, 0.0)) / log2(1.0 + HIZ_SKY_Z), 0.0, 1.0) * 255.0;
    let hi = floor(e);
    return vec2<f32>(hi / 255.0, min(e - hi, 0.999));
}

fn depth_decode(ba: vec2<f32>) -> f32 {
    let e = (round(ba.x * 255.0) + ba.y) / 255.0;
    return exp2(e * log2(1.0 + HIZ_SKY_Z)) - 1.0;
}

@group(0) @binding(0) var<uniform> u: SsaoParams;
@group(0) @binding(1) var ao_out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var hiz_samp: sampler;
@group(0) @binding(3) var hiz0: texture_2d<f32>;
@group(0) @binding(8) var velocity_tex: texture_2d<f32>;
@group(0) @binding(9) var history_in: texture_2d<f32>;
@group(0) @binding(10) var filt_samp: sampler;
@group(0) @binding(11) var history_out: texture_storage_2d<rgba8unorm, write>;

// Temporal accumulation fan-out: every frame scans 2 of 8 directions;
// 4 frames rotate through all 8. The 4-frame EMA folded in history
// reconstructs the full 8-dir × 8-step signal at steady state for a
// nominal 4× perf win on the GTAO pass itself.
const N_DIRS_TOTAL: u32 = 8u;
const N_DIRS_PER_FRAME: u32 = 2u;
const N_PHASES: u32 = 4u;
const PI: f32 = 3.14159265;

fn hiz_sample(uv: vec2<f32>) -> f32 {
    return textureSampleLevel(hiz0, hiz_samp, uv, 0.0).r;
}

fn view_pos_from_linear(uv: vec2<f32>, linear_z: f32) -> vec3<f32> {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let p00 = u.proj_row01.x;
    let p11 = u.proj_row01.y;
    let p20 = u.proj_row01.z;
    let p21 = u.proj_row01.w;
    let view_z = -linear_z;
    let view_x = -(ndc_x + p20) * view_z / p00;
    let view_y = -(ndc_y + p21) * view_z / p11;
    return vec3<f32>(view_x, view_y, view_z);
}

// Hi-Z stays half resolution even when the AO resolution changes.
fn horizon_uv(uv: vec2<f32>) -> vec2<f32> {
    let size = vec2<f32>(textureDimensions(hiz0));
    return (clamp(floor(uv * size), vec2<f32>(0.0), size - 1.0) + 0.5) / size;
}

// The contact march's reach (view space) and its longest span on screen, as a share of the
// picture's height.
const CS_MAX_DIST: f32 = 0.38;
const CS_MAX_SPAN: f32 = 0.09;
// Up close (view depth in metres): the span and thickness for lids and lashes.
const CS_CLOSE_SPAN: f32 = 0.022;
const CS_CLOSE_NEAR: f32 = 1.0;
const CS_CLOSE_FAR: f32 = 2.5;

// A view-space point's UV: the inverse of view_pos_from_linear, jitter included.
fn view_to_uv(p: vec3<f32>) -> vec2<f32> {
    let w = max(-p.z, 1e-4);
    let ndc_x = p.x * u.proj_row01.x / w - u.proj_row01.z;
    let ndc_y = p.y * u.proj_row01.y / w - u.proj_row01.w;
    return vec2<f32>(ndc_x * 0.5 + 0.5, 0.5 - ndc_y * 0.5);
}

fn horizon(uv: vec2<f32>, z: f32, P: vec3<f32>, N: vec3<f32>, inv_radius: f32) -> f32 {
    let diff = view_pos_from_linear(uv, z) - P;
    let dist = length(diff);
    let h = dot(diff, N) / max(dist, 0.001);
    let atten = saturate(1.0 - dist * inv_radius);
    return select(-1.0, mix(-1.0, h, atten), dist > 0.001);
}

fn scan_step(uv: vec2<f32>, offset: vec2<f32>, P: vec3<f32>, N: vec3<f32>,
             inv_radius: f32, farther: vec2<f32>) -> vec2<f32> {
    let pos = horizon_uv(uv + offset);
    let neg = horizon_uv(uv - offset);
    let z = vec2<f32>(hiz_sample(pos), hiz_sample(neg));
    let h = vec2<f32>(horizon(pos, z.x, P, N, inv_radius), horizon(neg, z.y, P, N, inv_radius));
    return select(max(farther, h), vec2<f32>(-1.0), z >= vec2<f32>(HIZ_SKY_Z * 0.5));
}

// March one horizon direction (both signs) and return its visibility
// contribution in [0, 1]. Factored out of cs_main so the adaptive full-scan
// fallback below can reuse it for the directions outside this frame's phase.
fn scan_direction(angle: f32, P: vec3<f32>, N: vec3<f32>, uv: vec2<f32>,
                  step_size: f32, inv_radius: f32) -> f32 {
    let stride = vec2<f32>(cos(angle), sin(angle)) * step_size;
    var best = vec2<f32>(-1.0);
    // Scan inward so sky discards everything beyond it on each side.
    // Unroll the eight steps so Metal can issue the depth reads together.
    best = scan_step(uv, stride * 8.0, P, N, inv_radius, best);
    best = scan_step(uv, stride * 7.0, P, N, inv_radius, best);
    best = scan_step(uv, stride * 6.0, P, N, inv_radius, best);
    best = scan_step(uv, stride * 5.0, P, N, inv_radius, best);
    best = scan_step(uv, stride * 4.0, P, N, inv_radius, best);
    best = scan_step(uv, stride * 3.0, P, N, inv_radius, best);
    best = scan_step(uv, stride * 2.0, P, N, inv_radius, best);
    best = scan_step(uv, stride, P, N, inv_radius, best);
    return 1.0 - dot(saturate(best), vec2<f32>(0.5));
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.xy;
    let in_bounds = px.x < u.size.x && px.y < u.size.y;

    let inv_sz = u.params.xy;
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) * inv_sz;

    if (!in_bounds) { return; }

    let center_uv = horizon_uv(uv);
    let center_z = hiz_sample(center_uv);
    // Sky early-out: write full visibility (no AO, no shadow) both
    // to the bilateral-blur input and to history. Seeding history
    // with 1.0 keeps next-frame's 4-tap cross clamp well-behaved
    // where sky neighbours geometry.
    if (center_z >= HIZ_SKY_Z * 0.5) {
        textureStore(ao_out, vec2<i32>(px), vec4<f32>(1.0, 1.0, 0.0, 1.0));
        textureStore(history_out, vec2<i32>(px), vec4<f32>(1.0, 1.0, depth_encode(HIZ_SKY_Z)));
        return;
    }

    let P = view_pos_from_linear(center_uv, center_z);
    let hiz_texel = 1.0 / vec2<f32>(textureDimensions(hiz0));
    let uv_r = center_uv + vec2<f32>(hiz_texel.x, 0.0);
    let uv_u = center_uv + vec2<f32>(0.0, -hiz_texel.y);
    let z_r = hiz_sample(uv_r);
    let z_u = hiz_sample(uv_u);
    let P_r = view_pos_from_linear(uv_r, z_r);
    let P_u = view_pos_from_linear(uv_u, z_u);
    let N = normalize(cross(P_r - P, P_u - P));

    let coord = vec2<f32>(px);
    let ign = fract(52.9829189 * fract(0.06711056 * coord.x + 0.00583715 * coord.y));
    // Per-pixel IGN rotation plus a per-frame Halton-5 rotation of
    // the direction basis. Halton base 5 is uncorrelated with TAA's
    // Halton 2/3 pixel jitter so the two noise patterns don't
    // resonate into a visible crawling artefact.
    let jitter_angle = ign * PI + u.temporal.y * PI;

    let radius_ws = u.params.z;
    let strength = u.params.w;

    let proj_scale_x = abs(u.proj_row01.x);
    let proj_scale_y = abs(u.proj_row01.y);
    let screen_radius = radius_ws * 0.5 * (proj_scale_x + proj_scale_y) / abs(P.z);
    // Cap the screen-space radius. The old 0.25 ceiling let a near-field
    // pixel gather horizon occlusion across a QUARTER of the screen — over
    // dense instanced grass that pulls thousands of blades into every AO
    // sample, painting a broad, blotchy dark layer that also shimmers with
    // the grass wind. 0.05 keeps AO a local contact/crevice term (what it's
    // for) instead of a scene-wide dimming wash.
    let clamped_radius = clamp(screen_radius, 2.0 * max(inv_sz.x, inv_sz.y), 0.05);

    var ao_sum = 0.0;
    let step_size = clamped_radius / 8.0;
    let inv_radius = 1.0 / radius_ws;

    // Split the 8-direction scan across 4 frames. Frame `phase = k`
    // samples directions { phase, phase + 4 } — complementary angles
    // in the 0..π range so every frame covers roughly the full
    // horizon and history doesn't bias toward one hemisphere between
    // refreshes. Over 4 frames the full 8-direction set is sampled.
    // Flicker fix: dither the phase spatially in a 2×2 pixel quad so
    // every quad covers all 4 phases EVERY frame. With a globally
    // shared phase, the per-frame direction bias was identical across
    // whole surfaces — when a phase pair landed badly on
    // high-frequency geometry, the entire surface's AO pulsed in
    // lockstep once per 4-frame cycle (periodic wall-wide flicker).
    // Dithered, the same bias becomes 2×2 spatial noise that the
    // bilateral blur and the EMA absorb.
    let quad_offset = (px.x & 1u) + ((px.y & 1u) << 1u);
    let phase = (u.size.z + quad_offset) % N_PHASES;
    var scanned = 0u;
    var vis_min = 1.0;
    var vis_max = 0.0;
    // Each scan covers both signs. Start in the same quadrant so nearby
    // pixels fetch nearby depths, then scan the perpendicular axis.
    let first = fract(f32(phase) / f32(N_PHASES) + 2.0 * (ign + u.temporal.y));
    for (var k = 0u; k < N_DIRS_PER_FRAME; k = k + 1u) {
        let angle = (first + f32(k)) * (0.5 * PI);
        let vis = scan_direction(angle, P, N, center_uv, step_size, inv_radius);
        ao_sum = ao_sum + vis;
        scanned = scanned + 1u;
        vis_min = min(vis_min, vis);
        vis_max = max(vis_max, vis);
    }

    // Adaptive full scan — the checkerboard fix. The quad dither above
    // assumes its 2×2 phase noise is ABSORBED: spatially by the bilateral
    // blur, temporally by the EMA. At alpha-cutout silhouettes (leaf cards
    // up close) both absorbers fail at once — the blur edge-stops on the
    // huge leaf-to-background depth delta, and wind sway keeps the history
    // reprojecting onto what was sky or another card last frame — so the
    // per-phase disagreement showed through as a stationary pale
    // checkerboard at every leaf edge (scattered into 'white snow-dots' by
    // TSR at renderScale < 1). Reconstruction can't be saved there, so
    // remove the thing being reconstructed: when this pixel's own two
    // directions disagree strongly (the anisotropy signature of a thin
    // cutout edge — one axis runs along the card, the other falls off to
    // sky/background), or the surface is in the near field (where the
    // screen-radius clamp makes per-direction variance extreme), scan the
    // remaining six directions too. The pixel then carries the FULL
    // 8-direction estimate this frame: nothing left to disagree with its
    // quad neighbours, checkerboard gone by construction. Flat walls,
    // ground and grass-over-ground keep the cheap 2-direction path (their
    // directions agree), so the 4× fan-out cost stays foliage-local.
    //
    // Both absorbers only fail at a depth silhouette, so that is part of the
    // trigger. Direction disagreement alone is also what any crease or
    // cluttered interior produces (a third of the pixels in a ship's hold),
    // where the blur and the EMA do their job and the 4x scan bought nothing.
    let anisotropic = (vis_max - vis_min) > 0.3;
    var silhouette = false;
    if (anisotropic) {
        let z_l = hiz_sample(center_uv - vec2<f32>(hiz_texel.x, 0.0));
        let z_d = hiz_sample(center_uv + vec2<f32>(0.0, hiz_texel.y));
        let z_near = min(min(z_r, z_u), min(z_l, z_d));
        let z_far = max(max(z_r, z_u), max(z_l, z_d));
        silhouette = z_far > center_z * 1.08 || z_near < center_z * 0.92;
    }
    let near_field = (-P.z) < 1.5;
    if ((anisotropic && silhouette) || near_field) {
        for (var d = 0u; d < N_DIRS_TOTAL; d = d + 1u) {
            if ((d % N_PHASES) == phase) { continue; }
            let angle = (f32(d) / f32(N_DIRS_TOTAL)) * PI + jitter_angle;
            ao_sum = ao_sum + scan_direction(angle, P, N, center_uv, step_size, inv_radius);
            scanned = scanned + 1u;
        }
    }

    // Partial-scan AO: normalise by the directions actually scanned.
    // For 2-direction pixels the temporal blend below reconstructs the
    // full 8-direction signal via the 4-frame EMA; full-scan pixels
    // already carry it.
    let ao_raw = ao_sum / f32(scanned);

    // --- Screen-space contact shadows ---
    // Gate on surface/light orientation — a back-facing pixel has no
    // contact shadow to find, skip the 12-step march entirely.
    //
    // Issue 859: up close, a fixed 0.38 m march in 12 even steps is tens of
    // depth texels a step, so whether a pixel's march lands on a thin
    // occluder (a lash, a lid's edge, a lip) depended on its row: rows of
    // dashes under the eyes, and rows left out of the shadow thrown over a
    // wall beside an arm 18 cm off it. Now:
    // - the march reaches 0.38 m, but no further on screen than
    //   CS_MAX_SPAN of the picture's height; bias and thickness shrink with
    //   it (thickness to 8 cm at least: an arm a span off a wall no longer
    //   shades the wall, a ledge still does), so medium and far distances
    //   march as before;
    // - its steps start at a per-pixel offset that turns each frame (the
    //   temporal blend below and TAA/TSR resolve it), not at fixed rows;
    // - a hit is weighed continuously by its distance along the march and
    //   by how far in front the surface is (no 12 hard levels);
    // - depth is read at texel centres and the bias allows the surface's own
    //   change of depth across one texel;
    // - the march is projected with the same jitter (p20, p21) the pixel's
    //   position was reconstructed with.
    let light_vs = normalize(u.light_dir_vs.xyz);
    var contact = 1.0;
    let n_dot_l = dot(N, light_vs);
    let texel_slope = abs(z_r-center_z) + abs(z_u-center_z);
    if (u.temporal.z > 0.0 && n_dot_l > 0.18 && texel_slope < 0.18) {
        let cs_steps = 12u;
        var reach = CS_MAX_DIST;
        // A light toward the camera: the march stays in front of the camera.
        if (light_vs.z > 0.0) {
            reach = min(reach, 0.5 * (-P.z) / light_vs.z);
        }
        let hiz_dims = vec2<f32>(textureDimensions(hiz0));
        let end_uv = view_to_uv(P + light_vs * reach);
        let span = length((end_uv - center_uv) * hiz_dims) / hiz_dims.y;
        // Up close only lids, lashes and creases count: a nose a few centimetres off a cheek
        // throws a shadow the shadow map and the character tiles already draw (issue 859). The
        // longest span on screen narrows from CS_MAX_SPAN past CS_CLOSE_FAR to CS_CLOSE_SPAN
        // inside CS_CLOSE_NEAR (about 1.6 cm at 0.78 m under a 50 degree field), and the
        // thickness with it; from CS_CLOSE_FAR on, all as before.
        let far_share = smoothstep(CS_CLOSE_NEAR, CS_CLOSE_FAR, -P.z);
        let max_span = mix(CS_CLOSE_SPAN, CS_MAX_SPAN, far_share);
        reach = reach * min(1.0, max_span / max(span, 1e-6));
        let scale = reach / CS_MAX_DIST;
        // (far, at least 8 cm: a ledge or a brow over the surface still counts; up close 2.5 cm)
        let thickness = max(0.18 * scale, mix(0.025, 0.08, far_share));
        let bias = 0.015 * scale + texel_slope;
        let jitter = fract(ign + u.temporal.y);
        // Self-hits (issue 859): on skin curving away from the camera the march read the same
        // surface a step on, a texel's slope nearer than it is (the nearest of 2x2, a texel
        // off), and counted it. The march leaves from a texel's width off the surface along its
        // normal, and a hit must stand in front by the bias plus what the receiver's own
        // surface, continued as its tangent plane, changes in depth across one texel where the
        // step reads.
        let texel_uv = 1.0 / hiz_dims;
        let footprint = -P.z * 2.0 / (abs(u.proj_row01.y) * hiz_dims.y);
        let start = P + N * footprint;
        let plane_d = dot(P, N);
        var occlusion = 0.0;
        for (var i = 0u; i < cs_steps; i = i + 1u) {
            let t = (f32(i) + jitter) / f32(cs_steps);
            let march_pos = start + light_vs * (reach * t);
            let march_uv = view_to_uv(march_pos);
            if (march_uv.x < 0.0 || march_uv.x > 1.0 || march_uv.y < 0.0 || march_uv.y > 1.0) {
                continue;
            }
            let read_uv = horizon_uv(march_uv);
            let march_z = hiz_sample(read_uv);
            if (march_z >= HIZ_SKY_Z * 0.5) { continue; }
            // How far the surface there is in front of the march point.
            let front = -march_pos.z - march_z;
            // The tangent plane's depth along the read texel's ray and its neighbours' (view
            // rays at depth 1 have z = -1, so a ray's depth on the plane is plane_d / dot(ray, N)).
            let ray = view_pos_from_linear(read_uv, 1.0);
            let ray_x = view_pos_from_linear(read_uv + vec2<f32>(texel_uv.x, 0.0), 1.0);
            let ray_y = view_pos_from_linear(read_uv + vec2<f32>(0.0, texel_uv.y), 1.0);
            let facing = vec3<f32>(dot(ray, N), dot(ray_x, N), dot(ray_y, N));
            var plane_slope = thickness;
            if (all(facing < vec3<f32>(-1e-3))) {
                let depths = plane_d / facing;
                plane_slope = min(abs(depths.y - depths.x) + abs(depths.z - depths.x), thickness);
            }
            let step_bias = bias + plane_slope;
            let hit = smoothstep(step_bias, 2.0 * step_bias, front)
                * (1.0 - smoothstep(0.5 * thickness, thickness, front));
            occlusion = max(occlusion, hit * (1.0 - t));
        }
        contact = 1.0 - occlusion;
    }

    // --- Temporal accumulation ---
    // Reproject previous-frame history via the velocity buffer. Use
    // `textureLoad` (nearest, no sampler — velocity's bind-group entry is
    // filterable:false). GTAO is always half surface resolution, while the
    // velocity target follows `render_extent()`: the two only happen to be
    // 1:1 at render scale 0.5. Reading velocity at `px` therefore sampled the
    // upper-left quarter of a native-scale target, reprojecting most AO from
    // unrelated geometry while the camera moved. Map the GTAO pixel centre
    // through normalized UV so every render scale addresses the same screen
    // position. This remains exactly `px` when both targets are equal-sized.
    let velocity_size = vec2<i32>(textureDimensions(velocity_tex));
    let velocity_coord = clamp(
        vec2<i32>(uv * vec2<f32>(velocity_size)),
        vec2<i32>(0),
        velocity_size - vec2<i32>(1),
    );
    let vel = textureLoad(velocity_tex, velocity_coord, 0).rg;
    let prev_uv = vec2<f32>(uv.x - vel.x, uv.y + vel.y);
    let reproj_oob = prev_uv.x < 0.0 || prev_uv.x > 1.0
                  || prev_uv.y < 0.0 || prev_uv.y > 1.0;

    var history_ao = ao_raw;
    // The history's own surface: its depth (nearest: a filtered read would mix the encoded
    // bytes of neighbouring texels). Another surface, more than 5 cm and 8 % away, is not this
    // pixel's: it is replaced as an off-screen history is. (Without it a background just
    // uncovered took the AO of the occluder that had stood in front of it for several frames:
    // a static pixel keeps three quarters of its history a frame, and a frame can move it by
    // 0.15 at most.)
    var other_surface = false;
    if (!reproj_oob) {
        history_ao = textureSampleLevel(history_in, filt_samp, prev_uv, 0.0).r;
        let hist_size = vec2<i32>(textureDimensions(history_in));
        let hist_px = clamp(vec2<i32>(prev_uv * vec2<f32>(hist_size)), vec2<i32>(0), hist_size - vec2<i32>(1));
        let hist_z = depth_decode(textureLoad(history_in, hist_px, 0).ba);
        other_surface = abs(hist_z - center_z) > 0.05 + 0.08 * center_z;
    }

    // Temporal stability (flicker fix). The old `ao_delta > 0.35 →
    // alpha 1` HARD refresh fired on a perfectly static camera: each
    // frame samples only 2 of 8 directions, and when that pair lands
    // badly on high-frequency geometry the delta spikes across the
    // whole surface at once (the direction phase is shared by every
    // pixel) — converged history got replaced with the noisiest
    // possible single-frame estimate, a region-wide AO pulse that read
    // as periodic flicker on detailed walls. On a static scene the
    // HISTORY is the trustworthy estimate, so instead: clamp how far a
    // single frame's raw sample can pull (±0.15 around history) and
    // keep the plain EMA. A sustained true occlusion change still
    // tracks at ~0.04 AO/frame (0.35 in ~10 frames — imperceptible
    // lag), while correlated sampling spikes are capped at an
    // invisible single-frame step. Hard refresh only on real
    // reprojection breaks (off-screen history / first frames).
    let force_refresh = reproj_oob || other_surface || u.size.w != 0u;
    let ao_in = clamp(ao_raw, history_ao - 0.15, history_ao + 0.15);
    // A static 0.25 alpha is correct for reconstructing the four GTAO
    // direction phases while the receiver stays put, but it retains a
    // visibly dark wake on newly revealed surfaces during camera motion.
    // Qualify the blend from the velocity already fetched above: static
    // pixels keep the full four-frame reconstruction, while meaningful
    // motion converges in roughly one frame. The bounded `ao_in` still caps
    // any single-frame stochastic excursion, so faster convergence does not
    // turn the two-direction estimate into sparkle.
    let motion_refresh = smoothstep(0.0005, 0.008, length(vel));
    let temporal_alpha = mix(u.temporal.x, 0.85, motion_refresh);
    let alpha = select(temporal_alpha, 1.0, force_refresh);
    let ao = mix(history_ao, select(ao_in, ao_raw, force_refresh), alpha);

    // Contrast + floor (exact curve preserved).
    let ao_contrasted = pow(ao, 2.0);
    let ao_floored = max(ao_contrasted, 0.15);
    let final_ao = mix(1.0, ao_floored, strength);
    var contact_scaled = mix(0.42, 1.0, contact);
    if (u.temporal.z > 0.0 && !force_refresh) {
        let old = textureSampleLevel(history_in, filt_samp, prev_uv, 0.0).g;
        // The march's start turns every frame (issue 859): the history may stand
        // further from one frame's answer, so a thin occluder hit one frame in a few
        // settles to its share instead of blinking. A moving pixel still follows at
        // once (temporal_alpha), and a new surface takes the current value.
        contact_scaled = mix(clamp(old, contact_scaled-0.45, contact_scaled+0.45), contact_scaled, temporal_alpha);
    }

    // Write the blended *pre-contrast* AO to history so next frame's
    // blend stays in linear AO space (otherwise `pow(pow(x,2),2)` on
    // every frame collapses toward black). The bilateral-blur input
    // (ao_out) gets the contrasted + strength-modulated value so the
    // composite pass stays visually identical to pre-temporal SSAO.
    textureStore(
        ao_out,
        vec2<i32>(px),
        vec4<f32>(saturate(final_ao), saturate(contact_scaled), 0.0, 1.0),
    );
    textureStore(
        history_out,
        vec2<i32>(px),
        vec4<f32>(saturate(ao), saturate(contact_scaled), depth_encode(center_z)),
    );
}
";

/// Bilateral blur applied to the raw GTAO output.
///
/// A 5×5 cross-bilateral filter: for each tap we weight by a spatial
/// Gaussian AND by depth similarity so the blur stops at depth edges,
/// preserving contact-shadow / crease detail while suppressing the
/// per-pixel noise introduced by the horizon-sampling in GTAO.
///
/// Bindings:
///   0 – uniform  (SsaoBlurParams)
///   1 – ssao_rt  (Rgba8Unorm: R = noisy GTAO, G = contact shadow)
///   2 – ao sampler (filtering)
///   3 – depth_tex (Depth32Float for edge-stopping)
///   4 – depth sampler (non-filtering)
pub(in crate::renderer) const SSAO_BLUR_SHADER_WGSL: &str = "
// Sky is the cleared depth, exactly 1.0 with one ulp of slack (as TAA and the Hi-Z linearize pass
// test it). 0.9999 also took far geometry for sky: everything past about 170 m with the
// default near 0.01 and far 1000.
const SKY_DEPTH: f32 = 0.99999994;
struct SsaoBlurParams {
    // xy = texel_size (1/w, 1/h of the SSAO RT, i.e. half-res)
    // z  = depth_sigma (edge-stop threshold, ~0.01–0.1 in NDC depth)
    // w  = unused
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SsaoBlurParams;
@group(0) @binding(1) var ao_tex:    texture_2d<f32>;
@group(0) @binding(2) var ao_samp:   sampler;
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

// Pre-computed Gaussian weights for a 5-tap 1-D kernel (sigma ≈ 1.4).
// Offsets: -2, -1, 0, +1, +2
const GAUSS5: array<f32, 5> = array<f32, 5>(
    0.0625, 0.25, 0.375, 0.25, 0.0625
);

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let texel  = u.params.xy;
    let d_sigma = u.params.z;

    let center_depth = textureSampleLevel(depth_tex, depth_samp, in.uv, 0u);

    // Sky pixels: no occlusion, no contact shadow.
    if (center_depth >= SKY_DEPTH) {
        return vec4<f32>(1.0, 1.0, 0.0, 1.0);
    }

    var ao_sum     = 0.0;
    var weight_sum = 0.0;

    // 5×5 separable-style bilateral gather on the AO (R) channel
    // only. Contact shadows (G) pass through from the center tap
    // untouched — they're a sharp binary ray-march result and any
    // smoothing here erases the fine-detail shadows the pass is
    // there to capture.
    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let offset = vec2<f32>(f32(dx), f32(dy)) * texel;
            let s_uv   = in.uv + offset;

            let s_ao    = textureSampleLevel(ao_tex, ao_samp, s_uv, 0.0).r;
            let s_depth = textureSampleLevel(depth_tex, depth_samp, s_uv, 0u);

            let gx = GAUSS5[dx + 2];
            let gy = GAUSS5[dy + 2];
            let spatial = gx * gy;

            let depth_diff = abs(center_depth - s_depth);
            let range_w = exp(-depth_diff / d_sigma);

            let w = spatial * range_w;
            ao_sum     += s_ao * w;
            weight_sum += w;
        }
    }

    let center = textureSampleLevel(ao_tex, ao_samp, in.uv, 0.0);
    let ao_blurred = select(center.r, ao_sum / weight_sum, weight_sum > 0.0001);
    return vec4<f32>(ao_blurred, center.g, 0.0, 1.0);
}
";

#[cfg(test)]
mod tests {
    use super::SSAO_SHADER_WGSL;
    use crate::gpu;

    #[test]
    fn gtao_reprojection_maps_normalized_uv_into_velocity_extent() {
        gpu::naga::front::wgsl::parse_str(SSAO_SHADER_WGSL)
            .unwrap_or_else(|error| panic!("GTAO WGSL failed: {error:?}"));
        assert!(SSAO_SHADER_WGSL
            .contains("let velocity_size = vec2<i32>(textureDimensions(velocity_tex));"));
        assert!(SSAO_SHADER_WGSL.contains("vec2<i32>(uv * vec2<f32>(velocity_size))"));
        assert!(SSAO_SHADER_WGSL.contains("textureLoad(velocity_tex, velocity_coord, 0).rg"));
        assert!(!SSAO_SHADER_WGSL.contains("textureLoad(velocity_tex, vec2<i32>(px), 0).rg"));
    }

    #[test]
    fn gtao_history_refreshes_during_motion_without_another_velocity_sample() {
        let module = gpu::naga::front::wgsl::parse_str(SSAO_SHADER_WGSL)
            .expect("GTAO shader must remain valid WGSL");
        assert!(!module.entry_points.is_empty());
        assert!(SSAO_SHADER_WGSL
            .contains("let motion_refresh = smoothstep(0.0005, 0.008, length(vel));"));
        assert!(SSAO_SHADER_WGSL
            .contains("let temporal_alpha = mix(u.temporal.x, 0.85, motion_refresh);"));
        assert_eq!(
            SSAO_SHADER_WGSL.matches("textureLoad(velocity_tex").count(),
            1
        );
    }
}
