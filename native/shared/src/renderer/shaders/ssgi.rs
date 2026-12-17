//! Screen-space GI probes and SSR (placement, trace SW/HW/SDF,
//! temporal, resolve). Split from renderer/shaders.rs.

// ============================================================================
// Ticket 007a — Lumen-style screen-probe SSGI (software Hi-Z trace)
//
// One probe per 8×8 half-res-pixel tile. Each probe traces 8
// cosine-hemisphere rays into an 8×8 scratch atlas, integrates them in probe
// space, then reprojects only that final diffuse estimate. Passes: place →
// trace → temporal → spatial reconstruction → resolve. Resolve writes the
// legacy `ssgi_rt` so downstream compositing is untouched.
// ============================================================================

/// Shared helpers prepended to every probe compute/fragment shader.
/// Contains octahedral encode/decode, view-space reconstruction, and
/// the Hi-Z sample helper. Kept as a Rust &str so it can be prepended
/// in the shader-module setup without a WGSL include mechanism.
pub(in crate::renderer) const PROBE_HELPERS_WGSL: &str = "
const PROBE_TILE_SIZE: u32 = 8u;
const PROBE_OCT_SIZE: u32 = 8u;
const PROBE_OCT_TEXELS: u32 = 64u;
// Distribute the established total ray budget over four times as many spatial
// probes. Eight cosine-hemisphere rays per 8x8 tile equal the query density of
// 32 rays per former 16x16 tile while resolving four times more receiver sites.
const PROBE_TRACE_RAYS: u32 = 8u;
const HIZ_SKY_Z: f32 = 10000.0;
const PI: f32 = 3.14159265;

struct ProbeHeader {
    // xyz = world-space probe position; w = valid (1.0 = on surface, 0.0 = sky/invalid)
    world_pos: vec4<f32>,
    // xyz = world-space normal at the probe surface; w = linear |view-z|
    normal: vec4<f32>,
    // xyz = cosine-convolved diffuse radiance, w = estimator uncertainty.
    diffuse: vec4<f32>,
    // Unfiltered current-frame estimate. Spatial reconstruction uses this to
    // bound temporal history without feeding neighboring writes back into the
    // same dispatch.
    current_diffuse: vec4<f32>,
    // Prior placement at this screen-probe slot. Temporal history is only
    // retained when both placements describe the same surface.
    previous_world_pos: vec4<f32>,
    previous_normal: vec4<f32>,
    // RGB = geometry-clamped, unfiltered temporal history. W = current spatial
    // reconstruction / history luminance ratio for fallback resolve. Keeping
    // history RGB unfiltered preserves settled reprojection stability while the
    // ratio removes energy seams between strict and fallback reconstruction.
    previous_diffuse: vec4<f32>,
};

fn probe_history_geometry_valid(
    current: ProbeHeader,
    previous_slot: ProbeHeader,
    maximum_world_shift: f32,
    maximum_plane_shift: f32,
) -> bool {
    if (current.world_pos.w < 0.5 || previous_slot.previous_world_pos.w < 0.5) {
        return false;
    }
    let normal_similarity = dot(current.normal.xyz, previous_slot.previous_normal.xyz);
    let world_delta =
        current.world_pos.xyz - previous_slot.previous_world_pos.xyz;
    let plane_shift = max(
        abs(dot(world_delta, current.normal.xyz)),
        abs(dot(world_delta, previous_slot.previous_normal.xyz)),
    );
    return normal_similarity >= 0.85
        && length(world_delta) <= maximum_world_shift
        && plane_shift <= maximum_plane_shift;
}

fn probe_history_geometry_values_valid(
    current_world_pos: vec4<f32>,
    current_normal: vec4<f32>,
    previous_world_pos: vec4<f32>,
    previous_normal: vec4<f32>,
    maximum_world_shift: f32,
    maximum_plane_shift: f32,
) -> bool {
    if (current_world_pos.w < 0.5 || previous_world_pos.w < 0.5) {
        return false;
    }
    let normal_similarity = dot(current_normal.xyz, previous_normal.xyz);
    let world_delta = current_world_pos.xyz - previous_world_pos.xyz;
    let plane_shift = max(
        abs(dot(world_delta, current_normal.xyz)),
        abs(dot(world_delta, previous_normal.xyz)),
    );
    return normal_similarity >= 0.85
        && length(world_delta) <= maximum_world_shift
        && plane_shift <= maximum_plane_shift;
}

fn oct_wrap(v: vec2<f32>) -> vec2<f32> {
    let s = vec2<f32>(
        select(-1.0, 1.0, v.x >= 0.0),
        select(-1.0, 1.0, v.y >= 0.0),
    );
    return (1.0 - abs(vec2<f32>(v.y, v.x))) * s;
}

fn oct_encode(n_in: vec3<f32>) -> vec2<f32> {
    let n = n_in / (abs(n_in.x) + abs(n_in.y) + abs(n_in.z));
    let xy = select(oct_wrap(n.xy), n.xy, n.z >= 0.0);
    return xy * 0.5 + 0.5;
}

fn oct_decode(uv: vec2<f32>) -> vec3<f32> {
    let f = uv * 2.0 - 1.0;
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn octel_direction(octel: vec2<u32>) -> vec3<f32> {
    let uv = (vec2<f32>(octel) + vec2<f32>(0.5)) / f32(PROBE_OCT_SIZE);
    return oct_decode(uv);
}

fn probe_spatial_azimuth(world_pos: vec3<f32>) -> f32 {
    // Decorrelate neighboring probes with a continuous world-space rotation.
    // The former 12.5 cm integer-cell hash replaced every ray direction when
    // a TAA-jittered probe crossed a cell boundary. A static wall could then
    // alternate between unrelated estimates of a nearby bright awning and
    // expose the replacement as a camera-following red strip. Azimuth is a
    // periodic coordinate, so this irrational linear phase has no seam: small
    // changes in the sampled world point produce only small ray rotations.
    return dot(
        world_pos,
        vec3<f32>(0.754877666, 0.569840296, 0.438289017),
    );
}

// Sixteen zero-mean Hammersley samples cover one complete screen-probe tile.
// The finite sequence repeats with the angular phase ring, so settled output
// is deterministic while temporal reprojection integrates sub-tile coverage.
// Keep this independent of ray-direction sampling: placement changes where a
// receiver is measured, never what an existing directional history slot means.
fn probe_lattice_jitter(phase_in: u32) -> vec2<f32> {
    let phase = phase_in & 15u;
    let reversed =
        ((phase & 1u) << 3u) |
        ((phase & 2u) << 1u) |
        ((phase & 4u) >> 1u) |
        ((phase & 8u) >> 3u);
    return (vec2<f32>(f32(phase), f32(reversed)) + vec2<f32>(0.5)) /
        16.0 - vec2<f32>(0.5);
}

fn probe_trace_direction(
    octel: vec2<u32>,
    world_pos: vec3<f32>,
    normal_ws: vec3<f32>,
    frame_index: f32,
) -> vec3<f32> {
    // The history texture remains an 8x8 addressable scratch array, but its
    // trace directions use a cosine-weighted hemisphere around the receiver
    // normal. The previous uniform-sphere sequence discarded roughly half the
    // budget below the surface, leaving a few coherent bright Mesh Card hits to
    // represent much too much solid angle. Cosine sampling makes all traced rays
    // useful and makes each returned radiance sample an equal-weight estimate
    // of the Lambertian diffuse convolution.
    //
    // Keep the radial strata fixed and rotate only their azimuth continuously
    // in world space. A full two-dimensional Cranley-Patterson shift is not
    // continuous after the inverse cosine-hemisphere CDF wraps from one back
    // to zero; one probe step could replace a near-normal sample with a grazing
    // one. The azimuthal wrap is physically identical. Advance it with an
    // finite 16-phase sequence so the integrated diffuse history converges to
    // 512 effective directions and then becomes stationary. An irrational
    // phase that advanced forever left a small amount of Monte-Carlo shimmer
    // even after the temporal estimate appeared settled. The temporal pass
    // stores complete phase integrals in dedicated history layers; directional
    // samples are still never reinterpreted as a different ray.
    let ray_index = octel.y * PROBE_OCT_SIZE + octel.x;
    let sequence_index = ray_index & (PROBE_TRACE_RAYS - 1u);
    let sample_u = (f32(sequence_index) + 0.5) / f32(PROBE_TRACE_RAYS);
    let temporal_phase = f32(u32(frame_index) & 15u);
    let sample_v = fract(
        f32(sequence_index) * 0.6180339887498948
            + 0.37
            + probe_spatial_azimuth(world_pos)
            + temporal_phase / 16.0,
    );
    let radius = sqrt(sample_u);
    let z = sqrt(max(1.0 - sample_u, 0.0));
    let phi = sample_v * 6.28318531;
    let n = safe_probe_direction(normal_ws, vec3<f32>(0.0, 1.0, 0.0));
    let helper = select(
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(n.y) > 0.95,
    );
    let tangent = safe_probe_direction(
        cross(helper, n),
        vec3<f32>(1.0, 0.0, 0.0),
    );
    let bitangent = cross(n, tangent);
    return safe_probe_direction(
        n * z + radius * (tangent * cos(phi) + bitangent * sin(phi)),
        n,
    );
}

// The surface direction from the steps to the next pixel right and up. Their
// cross product has the length of the pixel's area on the surface: near the
// camera that is tiny for a perfectly good surface, so it is taken from unit
// steps and only parallel ones give the fallback (issue 662).
fn probe_surface_normal_vs(right: vec3<f32>, up: vec3<f32>) -> vec3<f32> {
    let lengths = max(length(right) * length(up), 1.0e-20);
    return safe_probe_direction(
        cross(right, up) / lengths,
        vec3<f32>(0.0, 0.0, 1.0),
    );
}

// Map a 10x10 WSRC slab texel to its wrapped 8x8 octahedral texel. The
// double fold at each padded corner crosses both silhouette edges:
// (0,0)->(7,7), (0,9)->(7,0), (9,0)->(0,7), (9,9)->(0,0).
fn wsrc_real_octel(padded: vec2<i32>) -> vec2<u32> {
    let oct_size = i32(PROBE_OCT_SIZE);
    let padded_max = oct_size + 1;
    let is_edge_x = padded.x == 0 || padded.x == padded_max;
    let is_edge_y = padded.y == 0 || padded.y == padded_max;
    var real = padded - vec2<i32>(1);
    if (is_edge_x && is_edge_y) {
        real = vec2<i32>(
            select(oct_size - 1, 0, padded.x == padded_max),
            select(oct_size - 1, 0, padded.y == padded_max),
        );
    } else if (is_edge_y) {
        real = vec2<i32>(
            oct_size - padded.x,
            clamp(padded.y - 1, 0, oct_size - 1),
        );
    } else if (is_edge_x) {
        real = vec2<i32>(
            clamp(padded.x - 1, 0, oct_size - 1),
            oct_size - padded.y,
        );
    }
    return vec2<u32>(real);
}

// Which of a mesh's six cards shows the surface that a ray hit: of the box
// sides that face the ray, the one nearest to the hit, as a share of the box.
// The ray's main direction is no guide: a flat ray onto a sunlit floor would
// read the floor's unlit edge (issue 662). Sides are 0 to 5 for +X, -X, +Y,
// -Y, +Z, -Z. All in object space.
fn card_axis_at_hit(
    hit_os: vec3<f32>,
    dir_os: vec3<f32>,
    box_min: vec3<f32>,
    box_max: vec3<f32>,
) -> u32 {
    let size = box_max - box_min;
    // A flat mesh has no thickness to take a share of.
    let least = max(max(size.x, max(size.y, size.z)) * 0.01, 1e-4);
    let side = select(box_min, box_max, dir_os < vec3<f32>(0.0));
    let away = select(
        abs(hit_os - side) / max(size, vec3<f32>(least)),
        vec3<f32>(1e9),
        abs(dir_os) < vec3<f32>(1e-5),
    );
    if (away.y <= away.x && away.y <= away.z) {
        return select(2u, 3u, dir_os.y > 0.0);
    }
    if (away.z <= away.x) {
        return select(4u, 5u, dir_os.z > 0.0);
    }
    return select(0u, 1u, dir_os.x > 0.0);
}

fn view_pos_from_linear(uv: vec2<f32>, linear_z: f32,
                        p00: f32, p11: f32, p20: f32, p21: f32) -> vec3<f32> {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let view_z = -linear_z;
    let view_x = -(ndc_x + p20) * view_z / p00;
    let view_y = -(ndc_y + p21) * view_z / p11;
    return vec3<f32>(view_x, view_y, view_z);
}

fn bounded_probe_history(value: vec3<f32>) -> vec3<f32> {
    // Rgba16Float can retain undefined Inf/NaN bytes across allocation reuse.
    // Componentwise comparison rejects both without changing finite radiance.
    return select(
        vec3<f32>(0.0),
        value,
        abs(value) <= vec3<f32>(65504.0),
    );
}

fn safe_probe_direction(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let clean = bounded_probe_history(value);
    let len2 = dot(clean, clean);
    if (len2 <= 0.000001) {
        return fallback;
    }
    return clean * inverseSqrt(len2);
}

";

/// Probe placement. One workgroup invocation per probe tile writes a
/// ProbeHeader (world position + world normal + linear view-z). Sky
/// probes are flagged invalid (world_pos.w = 0). A finite low-discrepancy
/// sequence moves the sample inside each tile; world-space reprojection then
/// integrates that coverage without a permanently screen-locked lattice.
pub(in crate::renderer) const SSGI_PROBE_PLACE_WGSL: &str = "
struct PlaceParams {
    // Full inverse view matrix — used to lift view-space positions/normals
    // back into world space so the trace can march across the scene.
    inv_view: mat4x4<f32>,
    // x = proj[0][0], y = proj[1][1], z = proj[2][0], w = proj[2][1]
    proj_row01: vec4<f32>,
    // x = half_w, y = half_h, z = grid_w, w = grid_h
    size: vec4<u32>,
    // x = finite placement phase, y = tile_size_f (8.0),
    // z = camera moving, w unused
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: PlaceParams;
@group(0) @binding(1) var hiz0: texture_2d<f32>;
@group(0) @binding(2) var hiz_samp: sampler;
@group(0) @binding(3) var<storage, read_write> probes: array<ProbeHeader>;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let grid_w = u.size.z;
    let grid_h = u.size.w;
    if (gid.x >= grid_w || gid.y >= grid_h) { return; }

    let probe_idx = gid.y * grid_w + gid.x;
    // Preserve the prior placement before publishing this frame's surface.
    // Temporal accumulation compares both records after placement.
    probes[probe_idx].previous_world_pos = probes[probe_idx].world_pos;
    probes[probe_idx].previous_normal = probes[probe_idx].normal;
    let half_w = f32(u.size.x);
    let half_h = f32(u.size.y);
    let tile = u.params.y;
    let placement_jitter = probe_lattice_jitter(u32(round(u.params.x))) *
        select(0.0, 1.0, u.params.z > 0.5);
    let px_x = f32(gid.x) * tile + tile * (0.5 + placement_jitter.x);
    let px_y = f32(gid.y) * tile + tile * (0.5 + placement_jitter.y);
    let uv = vec2<f32>(px_x / half_w, px_y / half_h);

    let linear_z = textureSampleLevel(hiz0, hiz_samp, uv, 0.0).r;

    // Sky probe — mark invalid and bail.
    if (linear_z >= HIZ_SKY_Z * 0.5) {
        probes[probe_idx].world_pos = vec4<f32>(0.0);
        probes[probe_idx].normal = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        return;
    }

    let p00 = u.proj_row01.x;
    let p11 = u.proj_row01.y;
    let p20 = u.proj_row01.z;
    let p21 = u.proj_row01.w;
    let P = view_pos_from_linear(uv, linear_z, p00, p11, p20, p21);

    // Finite-difference normal from 3-tap view-pos cross product. One
    // texel to the right and one up. Uses the same Hi-Z mip 0 the
    // center tap read from.
    let texel = vec2<f32>(1.0 / half_w, 1.0 / half_h);
    let uv_r = uv + vec2<f32>(texel.x, 0.0);
    let uv_u = uv + vec2<f32>(0.0, -texel.y);
    let zr = textureSampleLevel(hiz0, hiz_samp, uv_r, 0.0).r;
    let zu = textureSampleLevel(hiz0, hiz_samp, uv_u, 0.0).r;
    let P_r = view_pos_from_linear(uv_r, zr, p00, p11, p20, p21);
    let P_u = view_pos_from_linear(uv_u, zu, p00, p11, p20, p21);
    let N_vs = probe_surface_normal_vs(P_r - P, P_u - P);

    let sampled_world_pos = (u.inv_view * vec4<f32>(P, 1.0)).xyz;
    let N_world = safe_probe_direction(
        (u.inv_view * vec4<f32>(N_vs, 0.0)).xyz,
        vec3<f32>(0.0, 1.0, 0.0),
    );
    probes[probe_idx].world_pos = vec4<f32>(sampled_world_pos, 1.0);
    probes[probe_idx].normal = vec4<f32>(N_world, linear_z);
}
";

/// Probe trace, software (Hi-Z) path.
///
/// One workgroup per probe; the first 32 lanes trace a cosine-weighted
/// hemisphere around the receiver normal and the remaining scratch layers
/// stay zero. Rays march the Hi-Z depth pyramid in view space and sample the
/// HDR buffer at hit. Misses contribute zero — sky/off-screen handling is the
/// compose pass's job downstream.
pub(in crate::renderer) const SSGI_PROBE_TRACE_SW_WGSL: &str = "
struct TraceParams {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
    proj_row01: vec4<f32>,
    // x = half_w, y = half_h, z = grid_w, w = grid_h
    size: vec4<u32>,
    // x = frame_index, y = intensity, z = max_march_t_world, w = firefly_cap
    params: vec4<f32>,
    // Ticket 014 V3/V6/V13 — rest of the shared `ProbeTraceParams`
    // layout. Ignored by Hi-Z; present only so the shader struct
    // size matches the host uniform buffer. V13 replaced the single
    // `wsrc` vec4 with a 3-element cascade array (xyz = origin,
    // w = extent).
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    sky_color: vec4<f32>,
    clipmap: vec4<f32>,
    wsrc_cascades: array<vec4<f32>, 3>,
    shadow_vps: array<mat4x4<f32>, 3>,
    shadow_splits: vec4<f32>,
    // x = comparison bias, y = shadows enabled, z = coherent card lighting,
    // w unused.
    shadow_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: TraceParams;
@group(0) @binding(1) var<storage, read> probes: array<ProbeHeader>;
@group(0) @binding(2) var hiz0: texture_2d<f32>;
@group(0) @binding(3) var hiz1: texture_2d<f32>;
@group(0) @binding(4) var hiz2: texture_2d<f32>;
@group(0) @binding(5) var hiz3: texture_2d<f32>;
@group(0) @binding(6) var hiz4: texture_2d<f32>;
@group(0) @binding(7) var hiz_samp: sampler;
@group(0) @binding(8) var hdr_tex: texture_2d<f32>;
@group(0) @binding(9) var hdr_samp: sampler;
@group(0) @binding(10) var radiance_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(11) var prev_history: texture_3d<f32>;

fn hiz_sample(uv: vec2<f32>, mip: i32) -> f32 {
    switch (clamp(mip, 0, 4)) {
        case 0: { return textureSampleLevel(hiz0, hiz_samp, uv, 0.0).r; }
        case 1: { return textureSampleLevel(hiz1, hiz_samp, uv, 0.0).r; }
        case 2: { return textureSampleLevel(hiz2, hiz_samp, uv, 0.0).r; }
        case 3: { return textureSampleLevel(hiz3, hiz_samp, uv, 0.0).r; }
        default: { return textureSampleLevel(hiz4, hiz_samp, uv, 0.0).r; }
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let grid_w = u.size.z;
    let grid_h = u.size.w;
    // One workgroup traces eight neighbouring probes (x) by eight rays (y).
    let probe = vec2<u32>(wg.x * 8u + lid.x, wg.y);
    let ray = vec2<u32>(lid.y, 0u);
    if (probe.x >= grid_w || probe.y >= grid_h) { return; }
    if (ray.x >= PROBE_TRACE_RAYS) { return; }

    let probe_idx = probe.y * grid_w + probe.x;
    let header = probes[probe_idx];

    let dst_coord = vec3<i32>(i32(probe.x), i32(probe.y), i32(ray.x));

    // Invalid probe (sky tile) → contribute zero.
    if (header.world_pos.w < 0.5) {
        textureStore(radiance_out, dst_coord, vec4<f32>(0.0));
        return;
    }
    let n_ws = header.normal.xyz;
    // Cosine-hemisphere sampling keeps every ray above the receiver and folds
    // the Lambertian cosine/pdf term into the distribution itself.
    let dir_ws = probe_trace_direction(
        ray,
        header.world_pos.xyz,
        n_ws,
        u.params.x,
    );

    // Trace in view space so the Hi-Z march lines up directly with the
    // rasterized depth pyramid. Start origin at probe_pos + small normal
    // offset to avoid self-intersection at shading point.
    let origin_ws = header.world_pos.xyz + n_ws * 0.02;
    let origin_vs = (u.view * vec4<f32>(origin_ws, 1.0)).xyz;
    let dir_vs = normalize((u.view * vec4<f32>(dir_ws, 0.0)).xyz);

    let p00 = u.proj_row01.x;
    let p11 = u.proj_row01.y;
    let p20 = u.proj_row01.z;
    let p21 = u.proj_row01.w;

    let max_t = u.params.z;
    var t = 0.05;
    let n_steps: i32 = 14;
    let growth = pow(max_t / t, 1.0 / f32(n_steps));

    var hit_color = vec3<f32>(0.0);
    var hit_distance = 0.0;
    var prev_t = 0.0;

    for (var s = 0; s < n_steps; s = s + 1) {
        let pt_vs = origin_vs + dir_vs * t;
        let clip = u.proj * vec4<f32>(pt_vs, 1.0);
        let ndc = clip.xyz / clip.w;

        // Off-screen — no hit possible, stop.
        if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
            break;
        }

        let ray_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));

        // Pick the mip such that step footprint ≈ one mip texel. Longer
        // steps sample coarser mips so the early-out fires at coarse
        // resolution; only the last few steps hit mip 0.
        let step_size = t - prev_t;
        let mip = clamp(i32(floor(log2(max(step_size / 0.05, 1.0)))), 0, 4);

        let scene_z = hiz_sample(ray_uv, mip);
        // Hi-Z stores positive |view-z|. ray view-z is negative.
        let ray_abs_z = -pt_vs.z;

        // Have we marched behind a surface? The step tolerance scales
        // with step size: the final tolerance (step_size * 2 + 0.1)
        // lets coarse steps accept wider thickness, which matches the
        // existing SSGI behaviour closely enough for V1.
        if (ray_abs_z >= scene_z && scene_z < HIZ_SKY_Z * 0.5) {
            // Refine against mip 0 to reject coarse-footprint false
            // positives. Exponential stepping can cross a real surface by
            // much more than the old thickness window, so a confirmed
            // front-depth crossing is the hit instead of being dropped.
            let refined_z = hiz_sample(ray_uv, 0);
            if (ray_abs_z >= refined_z && refined_z < HIZ_SKY_Z * 0.5) {
                let tn = t / max_t;
                let falloff = 1.0 - tn * tn;
                var raw = bounded_probe_history(
                    textureSampleLevel(hdr_tex, hdr_samp, ray_uv, 0.0).rgb,
                ) * max(falloff, 0.0);
                // Firefly clamp (cap per-sample luma).
                let luma = dot(raw, vec3<f32>(0.2126, 0.7152, 0.0722));
                let cap = u.params.w;
                if (luma > cap) { raw = raw * (cap / luma); }
                hit_color = raw;
                hit_distance = t;
                break;
            }
        }

        prev_t = t;
        t = t * growth;
    }

    let intensity = u.params.y;
    let output = bounded_probe_history(hit_color * intensity);
    textureStore(radiance_out, dst_coord, vec4<f32>(output, hit_distance));
}
";

/// Probe trace, hardware (ray-query) path (ticket 007b).
///
/// Same workgroup shape as the SW shader — one workgroup per probe, 64
/// lanes per probe, each handling one octahedral texel. The per-ray
/// inner loop replaces Hi-Z screen-space marching with `rayQuery`
/// against the TLAS, which pulls off-screen geometry into the bounce
/// (the whole point of HW-RT here).
///
/// Hit shading is "hit-lighting-lite":
///   - flat per-instance albedo + world-space normal from
///     `instance_data[hit.instance_custom_data]`;
///   - sun direct: NdotL × sun_color × cascaded-shadow visibility;
///     uncovered Mesh-Card hits must not invent camera-moving sunlight;
///   - sky: max(dot(N, up), 0) × sky_color for the upward hemisphere;
///   - emissive: per-instance flat colour;
///   - distance falloff and firefly clamp match the SW path so the
///     two trace variants are visually interchangeable where they
///     both see on-screen geometry.
pub(in crate::renderer) const SSGI_PROBE_TRACE_HW_WGSL: &str = "
struct TraceParams {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
    proj_row01: vec4<f32>,
    size: vec4<u32>,
    params: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    sky_color: vec4<f32>,
    // Ticket 014 V3/V6/V13 — clipmap + WSRC cascade array. HW path
    // consumes `wsrc_cascades` on its miss branch; the clipmap field
    // is padding here (HW ray-query has its own world-space trace).
    clipmap: vec4<f32>,
    wsrc_cascades: array<vec4<f32>, 3>,
    shadow_vps: array<mat4x4<f32>, 3>,
    shadow_splits: vec4<f32>,
    // x = comparison bias, y = shadows enabled, z = coherent card lighting,
    // w = live instance records.
    shadow_params: vec4<f32>,
    // Traced room light: x = 1 when a miss returns the environment, y = its intensity,
    // z = the weather's cloud cover. Only this variant declares it (appended).
    traced: vec4<f32>,
};

struct InstanceGiData {
    albedo: vec3<f32>,
    emissive_r: f32,
    normal_ws: vec3<f32>,
    double_sided: f32,
    // Ticket 013 V2: x = first_slot_index (first of 6 consecutive
    // signed-axis slots), yz unused, w = has_card flag.
    card_slot: vec4<f32>,
    // Object-space AABB min (xyz) / max (xyz).
    card_aabb_min: vec4<f32>,
    card_aabb_max: vec4<f32>,
    // EN-023 — world-space AABB (SDF path only; layout mirror).
    world_aabb_min: vec4<f32>,
    world_aabb_max: vec4<f32>,
    // PT-2 — layout mirror only (path-tracer geometry window +
    // material params); the GI traces ignore both fields.
    geo: vec4<u32>,
    mat_params: vec4<f32>,
};

const CARD_SLOTS_PER_ROW: f32 = 64.0;
const HW_WSRC_GRID_RES: i32 = 16;
const BLOOM_TRANSPARENT_GI: bool = false;

@group(0) @binding(0) var<uniform> u: TraceParams;
@group(0) @binding(1) var<storage, read> probes: array<ProbeHeader>;
@group(0) @binding(2) var accel: acceleration_structure;
@group(0) @binding(3) var<storage, read> instance_data: array<InstanceGiData>;
@group(0) @binding(4) var radiance_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var card_atlas: texture_2d<f32>;
@group(0) @binding(6) var card_samp: sampler;
@group(0) @binding(7) var wsrc_atlas: texture_3d<f32>;
@group(0) @binding(8) var wsrc_samp: sampler;
@group(0) @binding(9) var prev_history: texture_3d<f32>;
@group(0) @binding(10) var shadow_atlas_0: texture_depth_2d;
@group(0) @binding(11) var shadow_atlas_1: texture_depth_2d;
@group(0) @binding(12) var shadow_atlas_2: texture_depth_2d;
@group(0) @binding(13) var shadow_samp: sampler_comparison;
@group(0) @binding(14) var card_emissive_atlas: texture_2d<f32>;
@group(0) @binding(15) var card_radiance_atlas: texture_2d<f32>;
@group(0) @binding(16) var traced_env_tex: texture_2d<f32>;
@group(0) @binding(17) var traced_env_samp: sampler;

const TRACED_PI: f32 = 3.14159265358979;

// The environment the forward pass lights with, in direction `dir`, as core.rs reads it:
// `dir_to_equirect_uv` and `seamless_equirect_uv`, times the env intensity, through
// `weather_sky_light`. One sky for the forward pass and the rays (ROOMLIGHT 7.2): a change to
// either reading must be made to both, and the open-court golden test compares them.
fn traced_sky(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let theta = acos(clamp(d.y, -1.0, 1.0));
    let phi = atan2(d.z, d.x);
    let raw_u = phi / (2.0 * TRACED_PI);
    let half_texel = 0.5 / f32(textureDimensions(traced_env_tex, 0).x);
    let uv = vec2<f32>(clamp(raw_u - floor(raw_u), half_texel, 1.0 - half_texel), theta / TRACED_PI);
    let env = textureSampleLevel(traced_env_tex, traced_env_samp, uv, 0.0).rgb * u.traced.y;
    let closed = smoothstep(0.45, 0.95, u.traced.z);
    if (closed <= 0.0) { return env; }
    let luminance = dot(env, vec3<f32>(0.2126, 0.7152, 0.0722));
    let overcast = vec3<f32>(0.96, 0.98, 1.04) * luminance * 0.8;
    return mix(env, overcast, closed);
}

// Ticket 014 V7/V8 — WSRC lookup shared with the SDF path. V8
// trilinear across the 8 neighbouring probes, nearest octel for
// direction. extent=0 is the cache-not-ready sentinel that the
// host writes before the first bake completes, so the HW miss
// falls back to the pre-V7 return-black behaviour.
// Ticket 014 V10/V13 — HW mirror of the SDF sampler-based WSRC
// lookup. Same 48-slice cascade packing + smallest-containing-
// cascade selection.
fn hw_wsrc_sample_probe(cascade: i32, gx: i32, gy: i32, gz_f: f32, ru: vec2<f32>) -> vec3<f32> {
    let gxc = clamp(gx, 0, 15);
    let gyc = clamp(gy, 0, 15);
    let ax = (f32(gxc) + 0.1 + ru.x * 0.8) / 16.0;
    let ay = (f32(gyc) + 0.1 + ru.y * 0.8) / 16.0;
    let az = (f32(cascade) * 16.0 + gz_f) / 48.0;
    return textureSampleLevel(wsrc_atlas, wsrc_samp,
        vec3<f32>(ax, ay, az), 0.0).rgb;
}

fn hw_wsrc_pick_cascade(pos_ws: vec3<f32>) -> i32 {
    for (var c: i32 = 0; c < 3; c = c + 1) {
        let origin = u.wsrc_cascades[c].xyz;
        let extent = u.wsrc_cascades[c].w;
        if (extent <= 0.0) { continue; }
        let rel = pos_ws - origin;
        let half = extent * 0.5;
        if (abs(rel.x) < half && abs(rel.y) < half && abs(rel.z) < half) {
            return c;
        }
    }
    return -1;
}

fn hw_wsrc_sample(pos_ws: vec3<f32>, dir_ws: vec3<f32>) -> vec3<f32> {
    let cascade = hw_wsrc_pick_cascade(pos_ws);
    if (cascade < 0) {
        return vec3<f32>(0.0);
    }
    let origin = u.wsrc_cascades[cascade].xyz;
    let extent = u.wsrc_cascades[cascade].w;
    let cell = extent / 16.0;
    let rel = pos_ws - origin + vec3<f32>(extent * 0.5);
    let pf = rel / cell - vec3<f32>(0.5);
    let pfx = floor(pf.x);
    let pfy = floor(pf.y);
    let gix = i32(pfx);
    let giy = i32(pfy);
    let fx = pf.x - pfx;
    let fy = pf.y - pfy;
    let gz_f = clamp(pf.z + 0.5, 0.5, 15.5);

    let ru = oct_encode(dir_ws);

    let c00 = hw_wsrc_sample_probe(cascade, gix,     giy,     gz_f, ru);
    let c10 = hw_wsrc_sample_probe(cascade, gix + 1, giy,     gz_f, ru);
    let c01 = hw_wsrc_sample_probe(cascade, gix,     giy + 1, gz_f, ru);
    let c11 = hw_wsrc_sample_probe(cascade, gix + 1, giy + 1, gz_f, ru);

    let ix = 1.0 - fx;
    let iy = 1.0 - fy;
    return c00 * (ix * iy) + c10 * (fx * iy)
         + c01 * (ix * fy) + c11 * (fx * fy);
}

fn hw_gi_cap(raw_in: vec3<f32>) -> vec3<f32> {
    var raw = raw_in;
    let luma = dot(raw, vec3<f32>(0.2126, 0.7152, 0.0722));
    let cap = u.params.w;
    if (luma > cap) { raw = raw * (cap / luma); }
    return raw;
}

fn hw_gi_miss(_origin_ws: vec3<f32>, dir_ws: vec3<f32>, _max_t: f32) -> vec3<f32> {
    // Traced room light: the forward pass has given its diffuse sky up, so a ray that leaves
    // the scene brings the sky itself. Not capped: the cap is for bright hits, and capping the
    // sky would make the traced sky dimmer than the forward sky it replaces.
    if (u.traced.x > 0.5) {
        return traced_sky(dir_ws);
    }
    // SSGI owns local bounced radiance, not the receiver's direct environment.
    // The forward material pass already adds ambient + diffuse IBL. Returning
    // sky here counted that same open direction a second time and made small
    // changes in coarse ray coverage appear as a camera-following light patch.
    // A real geometry hit remains lit by sun/sky above, so first-bounce sky
    // transport from nearby surfaces is retained. Match the Hi-Z miss contract.
    return vec3<f32>(0.0);
}

fn hw_gi_card_normal_ws(
    normal_oct: vec2<f32>,
    world_to_object: mat4x3<f32>,
    incoming_dir_ws: vec3<f32>,
) -> vec3<f32> {
    let normal_os = oct_decode(normal_oct);

    // Normals transform by inverse-transpose. The ray query supplies the
    // inverse (`world_to_object`), and row-vector multiplication applies its
    // transpose in WGSL. This remains correct under non-uniform scale.
    let inverse_linear = mat3x3<f32>(
        world_to_object[0],
        world_to_object[1],
        world_to_object[2],
    );
    var normal_ws = safe_probe_direction(normal_os * inverse_linear, -incoming_dir_ws);
    // The raster scene is two-sided. Orient an authored back-face normal
    // toward the incident hemisphere so its diffuse bounce matches that
    // convention instead of disappearing or lighting through the surface.
    if (dot(normal_ws, incoming_dir_ws) > 0.0) {
        normal_ws = -normal_ws;
    }
    return normal_ws;
}

fn hw_gi_card_uv(
    inst: InstanceGiData,
    hit_os: vec3<f32>,
    signed_axis: u32,
    texels_per_slot: f32,
) -> vec2<f32> {

    let slot = u32(inst.card_slot.x) + signed_axis;
    let slot_x = slot % 64u;
    let slot_y = slot / 64u;
    let bmin = inst.card_aabb_min.xyz;
    let bmax = inst.card_aabb_max.xyz;
    var u_os: f32;
    var v_os: f32;
    var u_lo: f32;
    var u_hi: f32;
    var v_lo: f32;
    var v_hi: f32;
    var u_flip: f32 = 1.0;
    if (signed_axis == 0u || signed_axis == 1u) {
        u_os = hit_os.y; v_os = hit_os.z;
        u_lo = bmin.y; u_hi = bmax.y; v_lo = bmin.z; v_hi = bmax.z;
        if (signed_axis == 1u) { u_flip = -1.0; }
    } else if (signed_axis == 2u || signed_axis == 3u) {
        u_os = hit_os.x; v_os = hit_os.z;
        u_lo = bmin.x; u_hi = bmax.x; v_lo = bmin.z; v_hi = bmax.z;
        if (signed_axis == 3u) { u_flip = -1.0; }
    } else {
        u_os = hit_os.x; v_os = hit_os.y;
        u_lo = bmin.x; u_hi = bmax.x; v_lo = bmin.y; v_hi = bmax.y;
        if (signed_axis == 5u) { u_flip = -1.0; }
    }
    var u_norm = clamp((u_os - u_lo) / max(u_hi - u_lo, 1e-4), 0.0, 1.0);
    // Raster targets use a top-left texture origin: clip-space +Y lands at
    // texture V=0.  The card capture projection maps increasing object-space
    // `v_os` to clip-space +Y, so hit lookup must invert V.  Sampling the
    // unflipped coordinate mirrored every card vertically and let facade hits
    // read bright awning/trim texels from the opposite height.
    let v_norm = 1.0 - clamp((v_os - v_lo) / max(v_hi - v_lo, 1e-4), 0.0, 1.0);
    if (u_flip < 0.0) { u_norm = 1.0 - u_norm; }

    let slot_size_uv = 1.0 / CARD_SLOTS_PER_ROW;
    let texel_in_slot = slot_size_uv / texels_per_slot;
    let slot_u0 = f32(slot_x) * slot_size_uv + texel_in_slot;
    let slot_v0 = f32(slot_y) * slot_size_uv + texel_in_slot;
    let slot_span = slot_size_uv - 2.0 * texel_in_slot;
    return vec2<f32>(
        slot_u0 + u_norm * slot_span,
        slot_v0 + v_norm * slot_span,
    );
}

fn hw_gi_shade_hit(
    inst: InstanceGiData,
    hit_world: vec3<f32>,
    hit_os: vec3<f32>,
    dir_ws: vec3<f32>,
    dir_os: vec3<f32>,
    world_to_object: mat4x3<f32>,
    hit_t: f32,
    max_t: f32,
) -> vec3<f32> {
    let tn = hit_t / max_t;
    let falloff = max(1.0 - tn * tn, 0.0);
    if (inst.card_slot.w > 0.5) {
        let signed_axis = card_axis_at_hit(
            hit_os,
            dir_os,
            inst.card_aabb_min.xyz,
            inst.card_aabb_max.xyz,
        );
        // Once the coherent scene finishes streaming, the card-light pass has
        // baked exact world-space sun visibility into this atlas. It is stable
        // under camera motion and turns the steady-state hit path into one
        // fetch. `shadow_params.z` is a 0→1 host-side fade, not a flag: the
        // sun-lit bounce term appears over ~0.8 s after the final BLAS lands
        // instead of popping in 20 s into a session.
        let coherent_fade = clamp(u.shadow_params.z, 0.0, 1.0);
        if (coherent_fade >= 1.0) {
            let radiance_uv = hw_gi_card_uv(inst, hit_os, signed_axis, 16.0);
            let pre_lit = textureSampleLevel(
                card_radiance_atlas,
                card_samp,
                radiance_uv,
                0.0,
            ).rgb;
            return hw_gi_cap(pre_lit * falloff);
        }
        let material_uv = hw_gi_card_uv(inst, hit_os, signed_axis, 64.0);
        let albedo_sample = textureSampleLevel(card_atlas, card_samp, material_uv, 0.0);
        let emissive_sample = textureSampleLevel(
            card_emissive_atlas,
            card_samp,
            material_uv,
            0.0,
        );
        let albedo = albedo_sample.rgb;
        let emissive = emissive_sample.rgb * inst.card_slot.w;
        // Card capture stores the rasterized triangle normal beside the two
        // already-fetched material samples. This avoids the former card-face
        // proxy, which could turn wall detail into an up-facing sun receiver.
        let hit_n = hw_gi_card_normal_ws(
            vec2<f32>(albedo_sample.a, emissive_sample.a),
            world_to_object,
            dir_ws,
        );
        // While BLAS/card admission is still in flight, use only signals that
        // cannot change with camera-fitted shadow cascades. The exact direct
        // term becomes available atomically with the baked radiance atlas.
        let ndotup = max(dot(hit_n, vec3<f32>(0.0, 1.0, 0.0)), 0.0);
        let sky = u.sky_color.xyz * ndotup;
        let interim = (albedo * sky + emissive) * falloff;
        if (coherent_fade <= 0.0) {
            return hw_gi_cap(interim);
        }
        let radiance_uv = hw_gi_card_uv(inst, hit_os, signed_axis, 16.0);
        let pre_lit = textureSampleLevel(
            card_radiance_atlas,
            card_samp,
            radiance_uv,
            0.0,
        ).rgb * falloff;
        return hw_gi_cap(mix(interim, pre_lit, coherent_fade));
    }

    let hit_n = inst.normal_ws;
    // The bounded Mesh-Card atlas cannot represent every placement in very
    // large scenes. A single visibility sample for an entire cardless mesh
    // creates facade-sized light fragments when that sample changes. Keep the
    // fallback conservative and invariant: sky + emissive only. Card-backed
    // hits retain the coherent world-space direct-light bake above.
    let ndotup = max(dot(hit_n, vec3<f32>(0.0, 1.0, 0.0)), 0.0);
    let sky = u.sky_color.xyz * ndotup;
    return hw_gi_cap(
        inst.albedo * sky * falloff
        + vec3<f32>(inst.emissive_r, inst.card_slot.y, inst.card_slot.z)
    );
}

fn hw_gi_transmittance(inst: InstanceGiData) -> vec3<f32> {
    let absorption = vec3<f32>(
        inst.card_aabb_min.w,
        inst.card_aabb_max.w,
        inst.world_aabb_min.w,
    );
    let physical = clamp(
        inst.albedo * absorption * inst.mat_params.z * inst.mat_params.w,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    return mix(vec3<f32>(1.0), physical, clamp(inst.world_aabb_max.w, 0.0, 1.0));
}

// Shared by the 32-ray probes and the capture-diagnostic confidence path.
// Keeping ray query and hit lighting in one function makes provenance describe
// the exact production sample rather than a separate diagnostic approximation.
struct HwGiSample {
    radiance: vec3<f32>,
    hit_distance: f32,
    // One-based TLAS instance identity for capture-only provenance. Zero is
    // reserved for a miss. The trace target is rgba16float, which represents
    // every Bistro instance id exactly, and production filtering ignores the
    // alpha channel.
    source_id: f32,
};

fn hw_gi_query(
    origin_ws: vec3<f32>,
    dir_ws: vec3<f32>,
    min_t: f32,
    max_t: f32,
    cull_mask: u32,
) -> RayIntersection {
    var rq: ray_query;
    rayQueryInitialize(&rq, accel, RayDesc(
        RAY_FLAG_NONE,
        cull_mask,
        min_t,
        max_t,
        origin_ws,
        dir_ws,
    ));
    if (BLOOM_RAY_QUERY_NEEDS_PROCEED) {
        loop {
            if (!rayQueryProceed(&rq)) { break; }
        }
    }
    return rayQueryGetCommittedIntersection(&rq);
}

fn hw_gi_visible_hit(
    origin_ws: vec3<f32>,
    dir_ws: vec3<f32>,
    max_t: f32,
    cull_mask: u32,
) -> RayIntersection {
    // WGPU exposes culling per query, while Bloom's TLAS mixes ordinary
    // single-sided surfaces with deliberately two-sided foliage. Query the
    // closest surface once, then advance only when that hit is a hidden face
    // that the forward material would have culled. Front-facing rays retain
    // exactly one traversal; retry work is confined to geometry that was never
    // a valid visible contributor. Four transparent sheets are already beyond
    // the one-bounce SSGI contract, so cap retries rather than creating an
    // unbounded shader loop.
    var min_t = 0.001;
    var hit = hw_gi_query(origin_ws, dir_ws, min_t, max_t, cull_mask);
    for (var rejected = 0u; rejected < 4u; rejected = rejected + 1u) {
        if (hit.kind == RAY_QUERY_INTERSECTION_NONE) { return hit; }
        let inst = instance_data[hit.instance_custom_data];
        if (hit.front_face || inst.double_sided > 0.5) { return hit; }
        min_t = hit.t + max(0.001, abs(hit.t) * 0.00001);
        if (min_t >= max_t) { return hit; }
        hit = hw_gi_query(origin_ws, dir_ws, min_t, max_t, cull_mask);
    }
    return hit;
}

fn hw_gi_trace_sample(
    origin_ws: vec3<f32>,
    dir_ws: vec3<f32>,
    max_t: f32,
) -> HwGiSample {
    let hit = hw_gi_visible_hit(origin_ws, dir_ws, max_t, 0xFFu);

    var radiance = vec3<f32>(0.0);
    var hit_distance = 0.0;
    var source_id = 0.0;
    if (hit.kind != RAY_QUERY_INTERSECTION_NONE &&
        (hit.front_face || instance_data[hit.instance_custom_data].double_sided > 0.5)) {
        hit_distance = hit.t;
        source_id = f32(hit.instance_custom_data + 1u);
        let inst = instance_data[hit.instance_custom_data];
        let hit_world = origin_ws + dir_ws * hit.t;
        let hit_os = (hit.world_to_object * vec4<f32>(hit_world, 1.0)).xyz;
        let dir_os = safe_probe_direction(
            (hit.world_to_object * vec4<f32>(dir_ws, 0.0)).xyz,
            dir_ws,
        );
        let front = hw_gi_shade_hit(
            inst,
            hit_world,
            hit_os,
            dir_ws,
            dir_os,
            hit.world_to_object,
            hit.t,
            max_t,
        );
        radiance = front;

        if (BLOOM_TRANSPARENT_GI && inst.mat_params.z > 0.0) {
            let opaque_hit = hw_gi_visible_hit(origin_ws, dir_ws, max_t, 0x01u);
            var behind = hw_gi_miss(origin_ws, dir_ws, max_t);
            if (opaque_hit.kind != RAY_QUERY_INTERSECTION_NONE &&
                (opaque_hit.front_face ||
                    instance_data[opaque_hit.instance_custom_data].double_sided > 0.5)) {
                let opaque_inst = instance_data[opaque_hit.instance_custom_data];
                let opaque_world = origin_ws + dir_ws * opaque_hit.t;
                let opaque_os = (
                    opaque_hit.world_to_object * vec4<f32>(opaque_world, 1.0)
                ).xyz;
                let opaque_dir_os = safe_probe_direction(
                    (opaque_hit.world_to_object * vec4<f32>(dir_ws, 0.0)).xyz,
                    dir_ws,
                );
                behind = hw_gi_shade_hit(
                    opaque_inst,
                    opaque_world,
                    opaque_os,
                    dir_ws,
                    opaque_dir_os,
                    opaque_hit.world_to_object,
                    opaque_hit.t,
                    max_t,
                );
            }
            let surface_weight = clamp(inst.world_aabb_max.w, 0.0, 1.0)
                * (1.0 - clamp(inst.mat_params.z, 0.0, 1.0));
            radiance = front * surface_weight + behind * hw_gi_transmittance(inst);
        }
    } else {
        radiance = hw_gi_miss(origin_ws, dir_ws, max_t);
    }
    return HwGiSample(radiance, hit_distance, source_id);
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let grid_w = u.size.z;
    let grid_h = u.size.w;
    // One workgroup traces eight neighbouring probes (x) by eight rays (y).
    let probe = vec2<u32>(wg.x * 8u + lid.x, wg.y);
    let ray = vec2<u32>(lid.y, 0u);
    if (probe.x >= grid_w || probe.y >= grid_h) { return; }
    if (ray.x >= PROBE_TRACE_RAYS) { return; }

    let probe_idx = probe.y * grid_w + probe.x;
    let header = probes[probe_idx];

    let lane = ray.x;
    let dst_coord = vec3<i32>(i32(probe.x), i32(probe.y), i32(lane));

    if (header.world_pos.w < 0.5) {
        textureStore(radiance_out, dst_coord, vec4<f32>(0.0));
        return;
    }
    // Temporally stratified 8-ray diffuse estimate. Only its integral is
    // accumulated; individual directional lanes are current-frame scratch.
    let n_ws = header.normal.xyz;
    let origin_ws = header.world_pos.xyz + n_ws * 0.02;
    // 2 cm normal offset — matches the SW start_t and keeps primary
    // hits from self-intersecting the surface the probe sits on.
    let max_t = u.params.z;
    var output = vec3<f32>(0.0);
    var source_id = 0.0;
    if (lane < PROBE_TRACE_RAYS) {
        let dir_ws = probe_trace_direction(
            ray,
            header.world_pos.xyz,
            n_ws,
            u.params.x,
        );
        let sample = hw_gi_trace_sample(origin_ws, dir_ws, max_t);
        output = bounded_probe_history(sample.radiance * u.params.y);
        source_id = sample.source_id;
    }

    // Alpha is capture-only. Preserve the one-based TLAS instance identity so
    // a bad contribution can be traced back to the exact Mesh Card. Production
    // RGB never consumes alpha.
    textureStore(radiance_out, dst_coord, vec4<f32>(output, source_id));
}
";

/// Ticket 014 V3 — probe trace, software SDF sphere-march path.
///
/// Third trace variant alongside the 007a Hi-Z screen-space and 007b
/// HW ray-query paths. Same workgroup shape (8×8 = one workgroup per
/// probe, each lane handles one octahedral texel). Only the per-ray
/// inner loop differs: instead of marching screen-space depth or
/// firing a `rayQuery`, each lane sphere-marches the scene-wide SDF
/// clipmap baked by ticket 014 V2.
///
/// Hit shading is intentionally minimal for V3 — no mesh-card lookup
/// (the clipmap is a merged SDF with no per-instance identity). At
/// hit we estimate the surface normal by finite-differencing the SDF
/// clipmap around the hit point, then apply analytic sun × NdotL +
/// sky × NdotUp against a constant gray albedo. That gives SW-only
/// adapters a working one-bounce indirect — lower quality than the
/// 013 Mesh-Cards HW path but self-contained.
///
/// The clipmap is a single R32Float 3D texture covering a fixed world-
/// space AABB defined at capture (see `SCENE_SDF_CLIPMAP_EXTENT` /
/// `SCENE_SDF_CLIPMAP_ORIGIN` on the Rust side). Rays whose marched
/// position leaves the AABB treat the miss as "open sky".
pub(in crate::renderer) const SSGI_PROBE_TRACE_SDF_WGSL: &str = "
struct TraceParams {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
    proj_row01: vec4<f32>,
    size: vec4<u32>,
    // x = frame_index, y = intensity, z = max_march_t, w = firefly_cap
    params: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    sky_color: vec4<f32>,
    // xyz = clipmap origin, w = extent (full width, not half)
    clipmap: vec4<f32>,
    // Ticket 014 V6/V13 — WSRC cascade cubes. Each element is
    // (origin xyz, extent w). Cascades are ordered near→far; the
    // miss path picks the smallest cascade whose cube contains the
    // ray-terminal position. extent <= 0 marks an unbaked cascade
    // (per-cascade); the shader falls back to black if none match.
    wsrc_cascades: array<vec4<f32>, 3>,
    shadow_vps: array<mat4x4<f32>, 3>,
    shadow_splits: vec4<f32>,
    shadow_params: vec4<f32>,
};

struct SdfInstanceGiData {
    albedo: vec3<f32>,
    emissive_r: f32,
    normal_ws: vec3<f32>,
    double_sided: f32,
    card_slot: vec4<f32>,
    card_aabb_min: vec4<f32>,
    card_aabb_max: vec4<f32>,
    // EN-023 — world-space AABB. This trace marches a WORLD-space
    // clipmap and has no world_to_object; comparing world hits against
    // the object-space box above only ever worked for identity-
    // transform assets (Sponza).
    world_aabb_min: vec4<f32>,
    world_aabb_max: vec4<f32>,
    // Layout mirror with the CPU/HW/PT record. The SDF path ignores
    // geometry windows but consumes mat_params.zw in the lazy
    // physical-transmission specialization.
    geo: vec4<u32>,
    mat_params: vec4<f32>,
};

const SDF_CARD_SLOTS_PER_ROW: f32 = 64.0;
const SDF_CARD_SLOT_PX: u32 = 16u;
const WSRC_GRID_RES: i32 = 16;
const BLOOM_TRANSPARENT_GI: bool = false;

@group(0) @binding(0) var<uniform> u: TraceParams;
@group(0) @binding(1) var<storage, read> probes: array<ProbeHeader>;
@group(0) @binding(2) var clipmap_tex: texture_3d<f32>;
@group(0) @binding(3) var clipmap_samp: sampler;
@group(0) @binding(4) var radiance_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var<storage, read> instance_data: array<SdfInstanceGiData>;
@group(0) @binding(6) var card_atlas: texture_2d<f32>;
@group(0) @binding(7) var card_samp: sampler;
@group(0) @binding(8) var wsrc_atlas: texture_3d<f32>;
@group(0) @binding(9) var wsrc_samp: sampler;
@group(0) @binding(10) var prev_history: texture_3d<f32>;

fn clipmap_uv(pos_ws: vec3<f32>) -> vec3<f32> {
    let half_extent = u.clipmap.w * 0.5;
    let origin = u.clipmap.xyz;
    return (pos_ws - origin + vec3<f32>(half_extent)) / u.clipmap.w;
}

fn clipmap_sample(pos_ws: vec3<f32>) -> f32 {
    let uv = clipmap_uv(pos_ws);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || uv.z < 0.0 || uv.z > 1.0) {
        // Outside the clipmap — assume wide open (no hit possible).
        return 1e4;
    }
    return textureSampleLevel(clipmap_tex, clipmap_samp, uv, 0.0).r;
}

fn sdf_ray_aabb(
    origin: vec3<f32>,
    dir: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
) -> vec2<f32> {
    let tiny_dir = select(
        vec3<f32>(-0.000001),
        vec3<f32>(0.000001),
        dir >= vec3<f32>(0.0),
    );
    let safe_dir = select(
        tiny_dir,
        dir,
        abs(dir) > vec3<f32>(0.000001),
    );
    let t0 = (bmin - origin) / safe_dir;
    let t1 = (bmax - origin) / safe_dir;
    let near3 = min(t0, t1);
    let far3 = max(t0, t1);
    return vec2<f32>(
        max(near3.x, max(near3.y, near3.z)),
        min(far3.x, min(far3.y, far3.z)),
    );
}

fn sdf_gi_transmittance(inst: SdfInstanceGiData) -> vec3<f32> {
    let absorption = vec3<f32>(
        inst.card_aabb_min.w,
        inst.card_aabb_max.w,
        inst.world_aabb_min.w,
    );
    let physical = clamp(
        inst.albedo * absorption * inst.mat_params.z * inst.mat_params.w,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    return mix(vec3<f32>(1.0), physical, clamp(inst.world_aabb_max.w, 0.0, 1.0));
}

// Ticket 014 V10/V13 — WSRC lookup via the hardware linear-filtering
// sampler, now multi-cascade. Each cascade occupies 16 z-slices of
// the atlas at depth offset `cascade_idx * 16`. The miss path picks
// the smallest cascade whose cube contains `pos_ws` and does the
// V10 4-sample trilinear inside that cascade.
//
// Atlas packing (per cascade, same within each 16-slice block):
//   probe (gx, gy, gz) at padded octel (ox_p, oy_p in [0, 9]) lives
//   at texel `(gx*10 + ox_p, gy*10 + oy_p, cascade * 16 + gz)`.
//   Real octel sits at padded (ox+1, oy+1). Borders are
//   octahedrally-wrapped at bake (V11).
//
// Sampler uv formula (atlas x-axis): `atlas_uv_x = (gx + 0.1 +
// ru_x * 0.8) / 16`. Z picks the cascade: `atlas_uv_z = (c * 16 +
// gz + 0.5 + fz) / 48` for 3 cascades.
fn wsrc_sample_probe(cascade: i32, gx: i32, gy: i32, gz_f: f32, ru: vec2<f32>) -> vec3<f32> {
    let gxc = clamp(gx, 0, 15);
    let gyc = clamp(gy, 0, 15);
    let ax = (f32(gxc) + 0.1 + ru.x * 0.8) / 16.0;
    let ay = (f32(gyc) + 0.1 + ru.y * 0.8) / 16.0;
    // 48-slice atlas = 3 cascades × 16 probes in Z. Sample at the
    // cascade's slice block; the `gz_f` carries the per-cascade
    // sub-slice fraction (already centred for the sampler).
    let az = (f32(cascade) * 16.0 + gz_f) / 48.0;
    return textureSampleLevel(wsrc_atlas, wsrc_samp,
        vec3<f32>(ax, ay, az), 0.0).rgb;
}

// V13 — pick the first cascade whose cube contains `pos_ws` and is
// built (extent > 0). Returns -1 if none match.
fn wsrc_pick_cascade(pos_ws: vec3<f32>) -> i32 {
    for (var c: i32 = 0; c < 3; c = c + 1) {
        let origin = u.wsrc_cascades[c].xyz;
        let extent = u.wsrc_cascades[c].w;
        if (extent <= 0.0) { continue; }
        let rel = pos_ws - origin;
        let half = extent * 0.5;
        if (abs(rel.x) < half && abs(rel.y) < half && abs(rel.z) < half) {
            return c;
        }
    }
    return -1;
}

fn wsrc_sample(pos_ws: vec3<f32>, dir_ws: vec3<f32>) -> vec3<f32> {
    let cascade = wsrc_pick_cascade(pos_ws);
    if (cascade < 0) {
        return vec3<f32>(0.0);
    }
    let origin = u.wsrc_cascades[cascade].xyz;
    let extent = u.wsrc_cascades[cascade].w;
    let cell = extent / 16.0;
    let rel = pos_ws - origin + vec3<f32>(extent * 0.5);
    let pf = rel / cell - vec3<f32>(0.5);
    let pfx = floor(pf.x);
    let pfy = floor(pf.y);
    let gix = i32(pfx);
    let giy = i32(pfy);
    let fx = pf.x - pfx;
    let fy = pf.y - pfy;
    let gz_f = clamp(pf.z + 0.5, 0.5, 15.5);

    let ru = oct_encode(dir_ws);

    let c00 = wsrc_sample_probe(cascade, gix,     giy,     gz_f, ru);
    let c10 = wsrc_sample_probe(cascade, gix + 1, giy,     gz_f, ru);
    let c01 = wsrc_sample_probe(cascade, gix,     giy + 1, gz_f, ru);
    let c11 = wsrc_sample_probe(cascade, gix + 1, giy + 1, gz_f, ru);

    let ix = 1.0 - fx;
    let iy = 1.0 - fy;
    return c00 * (ix * iy) + c10 * (fx * iy)
         + c01 * (ix * fy) + c11 * (fx * fy);
}

// One workgroup traces eight neighbouring probes (x) by eight rays (y).
@compute @workgroup_size(8, 8, 1)
fn cs_main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let grid_w = u.size.z;
    let grid_h = u.size.w;
    let probe = vec2<u32>(wg.x * 8u + lid.x, wg.y);
    let ray = vec2<u32>(lid.y, 0u);
    if (probe.x >= grid_w || probe.y >= grid_h) { return; }
    if (ray.x >= PROBE_TRACE_RAYS) { return; }

    let probe_idx = probe.y * grid_w + probe.x;
    let header = probes[probe_idx];
    let dst_coord = vec3<i32>(i32(probe.x), i32(probe.y), i32(ray.x));

    if (header.world_pos.w < 0.5) {
        textureStore(radiance_out, dst_coord, vec4<f32>(0.0));
        return;
    }
    // Temporally stratified 8-ray diffuse estimate. See the HW path.
    let n_ws = header.normal.xyz;
    let dir_ws = probe_trace_direction(
        ray,
        header.world_pos.xyz,
        n_ws,
        u.params.x,
    );

    // 2 cm normal offset matches the SW Hi-Z + HW ray-query paths —
    // keeps primary hits from self-intersecting the probe surface.
    let origin_ws = header.world_pos.xyz + n_ws * 0.02;
    let max_t = u.params.z;

    // The transparent specialization bakes these instances out of the scene
    // SDF. Find one nearest conservative world-AABB crossing up front, then
    // combine it with the unchanged opaque SDF result below. The loop is
    // compile-time absent from the ordinary shader variant.
    var transparent_idx: i32 = -1;
    var transparent_t: f32 = max_t + 1.0;
    if (BLOOM_TRANSPARENT_GI) {
        let instance_count = min(arrayLength(&instance_data), u32(u.shadow_params.w));
        for (var i: u32 = 0u; i < instance_count; i = i + 1u) {
            let candidate = instance_data[i];
            if (candidate.mat_params.z <= 0.0) { continue; }
            let interval = sdf_ray_aabb(
                origin_ws,
                dir_ws,
                candidate.world_aabb_min.xyz,
                candidate.world_aabb_max.xyz,
            );
            let entry = max(interval.x, 0.001);
            if (interval.y >= entry && entry < transparent_t && entry < max_t) {
                transparent_idx = i32(i);
                transparent_t = entry;
            }
        }
    }

    // Sphere-trace. Step is the UDF value; convergence when within a
    // voxel's worth of the surface or when we exhaust the budget.
    let voxel_size = u.clipmap.w / 64.0;  // 64³ clipmap resolution
    let hit_threshold = voxel_size * 1.5;
    var t: f32 = 0.0;
    var hit: bool = false;
    for (var s: i32 = 0; s < 48; s = s + 1) {
        let pos = origin_ws + dir_ws * t;
        let d = clipmap_sample(pos);
        if (d < hit_threshold) {
            hit = true;
            break;
        }
        t = t + max(d, voxel_size * 0.5);
        if (t >= max_t) { break; }
    }

    var radiance = vec3<f32>(0.0);
    if (hit) {
        let hit_pos = origin_ws + dir_ws * t;

        // UDF gradient → outward surface normal (flip since gradient
        // points AWAY from the surface in an unsigned field).
        let h = voxel_size;
        let dx = clipmap_sample(hit_pos + vec3<f32>(h, 0.0, 0.0))
               - clipmap_sample(hit_pos - vec3<f32>(h, 0.0, 0.0));
        let dy = clipmap_sample(hit_pos + vec3<f32>(0.0, h, 0.0))
               - clipmap_sample(hit_pos - vec3<f32>(0.0, h, 0.0));
        let dz = clipmap_sample(hit_pos + vec3<f32>(0.0, 0.0, h))
               - clipmap_sample(hit_pos - vec3<f32>(0.0, 0.0, h));
        var grad = vec3<f32>(dx, dy, dz);
        let glen = length(grad);
        if (glen > 1e-4) { grad = grad / glen; }
        let hit_n = -grad;

        // Ticket 014 V4 — broad-phase lookup: walk `instance_data`,
        // find the first AABB (slightly dilated) containing hit_pos.
        // Pick the axis most aligned with the outward normal; project
        // hit onto its card; sample the pre-lit radiance atlas. Falls
        // back to analytic sun/sky × gray when no instance matches
        // (clipmap sentinel voxels, hits inside unaccounted-for
        // geometry, etc.).
        // Walk the live records only (the buffer is a zero-padded power of
        // two), and read just the fields the test needs: this loop runs for
        // every ray that hits, and copying the whole 176-byte record per
        // instance cost more than the march itself on mobile GPUs.
        let count = min(arrayLength(&instance_data), u32(u.shadow_params.w));
        var picked: i32 = -1;
        var picked_vol: f32 = 1e30;
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            if (instance_data[i].card_slot.w < 0.5) { continue; }
            if (BLOOM_TRANSPARENT_GI && instance_data[i].mat_params.z > 0.0) { continue; }
            // EN-023 — compare the WORLD hit against the WORLD AABB.
            // The old object-space comparison only matched assets whose
            // vertices were already in world space; every transformed
            // instance fell through to the gray analytic fallback.
            // Pick the SMALLEST containing box, not the first: a scene-
            // spanning instance (the shooter's ±140 m terrain proxy)
            // otherwise swallows every hit — walls and trees included —
            // and its mostly-empty side cards darken the bounce.
            let bmin = instance_data[i].world_aabb_min.xyz - vec3<f32>(0.05);
            let bmax = instance_data[i].world_aabb_max.xyz + vec3<f32>(0.05);
            if (hit_pos.x >= bmin.x && hit_pos.x <= bmax.x &&
                hit_pos.y >= bmin.y && hit_pos.y <= bmax.y &&
                hit_pos.z >= bmin.z && hit_pos.z <= bmax.z) {
                let ext = bmax - bmin;
                let vol = ext.x * ext.y * ext.z;
                if (vol < picked_vol) {
                    picked = i32(i);
                    picked_vol = vol;
                }
            }
        }

        if (picked >= 0) {
            let ad = instance_data[u32(picked)];
            // Pick signed axis from outward normal. Dominant component
            // picks the axis; sign picks + or - face.
            let abs_n = abs(hit_n);
            var axis_idx: u32 = 0u;
            if (abs_n.y >= abs_n.x && abs_n.y >= abs_n.z) {
                axis_idx = 2u;
            } else if (abs_n.z >= abs_n.x) {
                axis_idx = 4u;
            }
            var signed_axis: u32 = axis_idx;
            if (axis_idx == 0u && hit_n.x < 0.0) { signed_axis = 1u; }
            else if (axis_idx == 2u && hit_n.y < 0.0) { signed_axis = 3u; }
            else if (axis_idx == 4u && hit_n.z < 0.0) { signed_axis = 5u; }

            let first_slot = u32(ad.card_slot.x);
            let slot = first_slot + signed_axis;
            let slot_x = slot % 64u;
            let slot_y = slot / 64u;

            // EN-023 — project against the WORLD AABB, consistent with
            // the world-space hit. Exact for the translate+scale (yaw-0)
            // instances the GI proxies use; a yaw-rotated instance would
            // sample its card with rotated UVs — hue still right, which
            // is what the probe integral actually consumes at 64² cards.
            let bmin = ad.world_aabb_min.xyz;
            let bmax = ad.world_aabb_max.xyz;
            var u_os: f32;
            var v_os: f32;
            var u_lo: f32; var u_hi: f32;
            var v_lo: f32; var v_hi: f32;
            var u_flip: f32 = 1.0;
            if (signed_axis == 0u || signed_axis == 1u) {
                u_os = hit_pos.y; v_os = hit_pos.z;
                u_lo = bmin.y; u_hi = bmax.y; v_lo = bmin.z; v_hi = bmax.z;
                if (signed_axis == 1u) { u_flip = -1.0; }
            } else if (signed_axis == 2u || signed_axis == 3u) {
                u_os = hit_pos.x; v_os = hit_pos.z;
                u_lo = bmin.x; u_hi = bmax.x; v_lo = bmin.z; v_hi = bmax.z;
                if (signed_axis == 3u) { u_flip = -1.0; }
            } else {
                u_os = hit_pos.x; v_os = hit_pos.y;
                u_lo = bmin.x; u_hi = bmax.x; v_lo = bmin.y; v_hi = bmax.y;
                if (signed_axis == 5u) { u_flip = -1.0; }
            }
            var u_norm = clamp((u_os - u_lo) / max(u_hi - u_lo, 1e-4), 0.0, 1.0);
            // Match the capture raster's top-left texture origin.
            let v_norm = 1.0 - clamp((v_os - v_lo) / max(v_hi - v_lo, 1e-4), 0.0, 1.0);
            if (u_flip < 0.0) { u_norm = 1.0 - u_norm; }
            let slot_size_uv = 1.0 / SDF_CARD_SLOTS_PER_ROW;
            let texel_in_slot = slot_size_uv / f32(SDF_CARD_SLOT_PX);
            let slot_u0 = f32(slot_x) * slot_size_uv + texel_in_slot;
            let slot_v0 = f32(slot_y) * slot_size_uv + texel_in_slot;
            let slot_span = slot_size_uv - 2.0 * texel_in_slot;
            let atlas_uv = vec2<f32>(
                slot_u0 + u_norm * slot_span,
                slot_v0 + v_norm * slot_span,
            );
            let pre_lit = textureSampleLevel(card_atlas, card_samp, atlas_uv, 0.0).rgb;

            let tn = t / max_t;
            let falloff = max(1.0 - tn * tn, 0.0);
            var raw = pre_lit * falloff;
            let luma = dot(raw, vec3<f32>(0.2126, 0.7152, 0.0722));
            let cap = u.params.w;
            if (luma > cap) { raw = raw * (cap / luma); }
            radiance = raw;
        } else {
            // Fallback — analytic sun/sky × gray albedo when no
            // instance matches. Same shading as V3.
            let ndotl = max(dot(hit_n, u.sun_dir.xyz), 0.0);
            let direct = u.sun_color.xyz * ndotl;
            let ndotup = max(dot(hit_n, vec3<f32>(0.0, 1.0, 0.0)), 0.0);
            let sky = u.sky_color.xyz * ndotup;
            let albedo = vec3<f32>(0.55, 0.55, 0.55);
            let tn = t / max_t;
            let falloff = max(1.0 - tn * tn, 0.0);
            var raw = albedo * (direct + sky) * falloff;
            let luma = dot(raw, vec3<f32>(0.2126, 0.7152, 0.0722));
            let cap = u.params.w;
            if (luma > cap) { raw = raw * (cap / luma); }
            radiance = raw;
        }
    } else {
        // Ticket 014 V6 — miss path samples the WSRC envelope instead
        // of returning black. Ray terminal position (origin + dir * t)
        // is where we project into the cache; direction picks the
        // probe's octel. Firefly-clamp to match the hit path.
        let terminal = origin_ws + dir_ws * t;
        var raw = wsrc_sample(terminal, dir_ws);
        let luma = dot(raw, vec3<f32>(0.2126, 0.7152, 0.0722));
        let cap = u.params.w;
        if (luma > cap) { raw = raw * (cap / luma); }
        radiance = raw;
    }

    if (BLOOM_TRANSPARENT_GI && transparent_idx >= 0) {
        let opaque_t = select(max_t, t, hit);
        if (transparent_t < opaque_t) {
            let glass = instance_data[u32(transparent_idx)];
            // The SW representation knows the conservative AABB crossing but
            // not an exact triangle normal. Reuse the instance's established
            // flat hit-lighting fallback for the non-transmitted fraction.
            let hit_n = glass.normal_ws;
            let ndotl = max(dot(hit_n, u.sun_dir.xyz), 0.0);
            let direct = u.sun_color.xyz * ndotl;
            let ndotup = max(dot(hit_n, vec3<f32>(0.0, 1.0, 0.0)), 0.0);
            let sky = u.sky_color.xyz * ndotup;
            let tn = transparent_t / max_t;
            let falloff = max(1.0 - tn * tn, 0.0);
            var front = glass.albedo * (direct + sky) * falloff
                      + vec3<f32>(glass.emissive_r, glass.card_slot.y, glass.card_slot.z);
            let front_luma = dot(front, vec3<f32>(0.2126, 0.7152, 0.0722));
            let cap = u.params.w;
            if (front_luma > cap) { front = front * (cap / front_luma); }
            let surface_weight = clamp(glass.world_aabb_max.w, 0.0, 1.0)
                * (1.0 - clamp(glass.mat_params.z, 0.0, 1.0));
            radiance = front * surface_weight
                     + radiance * sdf_gi_transmittance(glass);
        }
    }

    let intensity = u.params.y;
    let output = bounded_probe_history(radiance * intensity);
    textureStore(radiance_out, dst_coord, vec4<f32>(output, select(0.0, t, hit)));
}
";
