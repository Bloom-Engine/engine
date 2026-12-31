//! The TAA shader. Split from post.rs (the 2000-line limit).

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
    /// x = 1: outlines keep their history (setTaaOutlineHistory; off by default).
    /// y = every surface's depth key ends here where two are compared: 10000, the sky's own key, with
    /// setTaaFarMatch (a sea that reaches further failed the depth test against the sky along the
    /// horizon); 1e30 = off. z = the key stored ends here: the texture's largest number; 1e30 = off.
    /// w = radius, in input texels, of the soft read of the newest frame (setTaaSoftCurrent); 0 = off.
    options: vec4<f32>,
    /// x = up to this view distance a surface may travel with the camera (setTaaNearMatch); 0 = off.
    /// yzw are free.
    travel: vec4<f32>,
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
// The depth key of the sky, in metres along the view.
const TAA_SKY_KEY: f32 = 10000.0;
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
    // lookups byte-for-byte. The tiers between (TAA_FULL_FILTER_MIN_SCALE and
    // up, the default 0.75 among them) own this correction during real camera
    // motion, where the moving native-reference corpus qualifies it at 0.75
    // independently from settled and legacy-half reconstruction.
    let reconstruction_geometry_phase =
        reconstruction_scale >= TAA_FULL_FILTER_MIN_SCALE && reconstruction_scale < 0.95 && camera_moving;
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
    // The bokeh reads the stored key as a distance, so the far match's limit
    // (options.y) applies where keys are compared, not to what is stored.
    let perspective = u.params.w > 0.0;
    let stored_depth_key = select(
        depth,
        select(min(1.0 / max(abs(world_h.w), 0.000001), u.options.z), TAA_SKY_KEY, depth >= TAA_SKY_DEPTH),
        perspective,
    );
    let current_depth_key = min(stored_depth_key, u.options.y);
    // Surfaces in the far band [TAA_LEGACY_SKY_DEPTH, TAA_SKY_DEPTH) now keep
    // geometric provenance. Their float depth resolves view distance only in
    // steps of about z * z * 2^-23 / near (half a metre at 300 m from a 0.01
    // near plane), so widen the depth test by two such steps there. dW/dNDCz
    // is column 2's w of the inverse view-projection.
    let far_band = perspective && depth >= TAA_LEGACY_SKY_DEPTH && depth < TAA_SKY_DEPTH;
    var depth_key_quantum = 0.0;
    if (far_band) {
        let w_next = world_h.w + 1.2e-7 * u.inv_vp[2].w;
        depth_key_quantum = abs(min(1.0 / max(abs(w_next), 0.000001), u.options.y) - current_depth_key);
    }
    let prev_world_clip = u.prev_vp * vec4<f32>(world, 1.0);
    var expected_prev_depth = select(
        prev_world_clip.z / max(abs(prev_world_clip.w), 0.000001),
        min(prev_world_clip.w, u.options.y),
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
        expected_prev_depth = TAA_SKY_KEY;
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
        // retain history through a transient source-phase excursion. Only a
        // surface takes the lock: it leans on geometric provenance (the depth
        // test) to drop history that no longer belongs, and the sky has none.
        // Locked sky pixels kept unrectified cloud history for as long as the
        // camera turned, smearing the clouds into streaks and blocks.
        current_feature_lock = select(
            0.0,
            1.0,
            camera_moving && depth < TAA_SKY_DEPTH &&
                reconstructed.stddev.x > max(abs(reconstructed.mean.x) * 0.05, 0.002),
        );
        // At half scale, the Lanczos taps move substantially with source
        // phase. Reusing their moments as a history-clamp neighborhood makes
        // the clamp breathe as the Halton phase advances. Keep history
        // validation on the stable output-footprint cross below
        // TAA_FULL_FILTER_MIN_SCALE while retaining the sharper sample itself.
        use_fractional_statistics = reconstruction_scale >= TAA_FULL_FILTER_MIN_SCALE;
        // Preserve the separable kernel's phase coverage through accumulation.
        // Up to 0.75 the kernel is the same in input texels, so its average raw
        // weight over a jitter cycle is 0.58 at every such scale; over the
        // authored 0.74 that is a mean coverage of 0.784, and low-coverage
        // phases contribute proportionally less. The half-scale path freezes
        // coverage at that mean over all sixteen Halton phases and both
        // output-pixel parities: there, per-phase changes modulated alpha
        // enough to make a slow pan alternate between sharp and soft frames.
        fractional_coverage = select(
            0.784,
            clamp(reconstructed.weight / 0.74, 0.25, 2.0),
            reconstruction_scale >= TAA_FULL_FILTER_MIN_SCALE,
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
        history_depth = min(history_provenance.r, u.options.y);
        let temporal_history = unpack_temporal_history(history_provenance.g);
        // Negative provenance came from a reactive frame. The ordinary path
        // resets its confidence and detail lock, consuming current color if the
        // last reactive contributor disappeared with its lazy topology.
        let history_payload_usable = select(
            select(1.0, 0.0, temporal_history.reactive > 0.0),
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
    // 0.75 and above remains stable in the slow-pan corpus. The half-scale
    // tiers (below TAA_FULL_FILTER_MIN_SCALE) keep the proven 0.8-input-pixel
    // floor, where adjacent output positions are too strongly correlated for a
    // tighter statistical window. From there to 0.95 only the frames without
    // history take this cross; all others use the kernel's own. Packing scale
    // into the existing projection flag adds no uniform bytes, bindings,
    // samples, or passes.
    let statistics_footprint = select(
        0.80,
        reconstruction_scale,
        reconstruction_scale >= TAA_FULL_FILTER_MIN_SCALE,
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
    // The expected depth supposes a surface that stands still in the world. One that travels with the
    // camera (a vehicle seen from behind) keeps its distance instead and failed this test on every
    // frame. With setTaaNearMatch, history at the present distance belongs to a near surface too.
    // Only with the camera on the move: otherwise nothing travels with it.
    let near_match = u.travel.x > 0.0 && camera_moving && perspective
        && depth < TAA_SKY_DEPTH && current_depth_key < u.travel.x;
    let standing_error = abs(history_depth - expected_prev_depth);
    let present_error = abs(history_depth - current_depth_key);
    let depth_error = select(standing_error, min(standing_error, present_error), near_match);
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
    // Leaves that tremble by hundredths of a pixel are the same case: the
    // jitter, not their motion, decides which of two neighbouring clumps owns
    // the pixel. Asked for a velocity of exactly zero, every edge inside a crown
    // lost its history on every frame a breath of wind moved it. At most 0.15
    // of an output pixel a frame, so nothing that visibly moves can trail.
    let output_px = f32(textureDimensions(history_tex).x);
    let keep_outlines = u.options.x > 0.5;
    let trembling = keep_outlines && !camera_moving
        && vel_len * output_px < 0.15
        && velocity_divergence * output_px < 0.15;
    // An outline against something of another colour (a trunk or a roof before a bright sky): the
    // jitter puts the pixel on one side of it in one frame and on the other in the next. Neither
    // the depth nor the colour of the last frame fits then, and the pixel threw its history away
    // and blinked. Here the history is held against everything within one input texel instead: as
    // long as its depth lies between the nearest and the farthest surface there and its colour
    // among theirs, both sides of the outline are still where they were and may be averaged.
    // What really changed (a figure that left, a lamp that went out) is in neither range.
    var outline_phase = false;
    var outline_lo = vec3<f32>(0.0);
    var outline_hi = vec3<f32>(0.0);
    // The same with the camera on the move. A blade of grass lends its depth to the cross of pixels
    // round it (closest_coord), the ground's history there fails the depth test, and each such cross
    // showed one raw frame: thin grass and leaf edges broke up into plus-shaped blocks at every step.
    // Only below forty pixels a frame: past that nobody sees it.
    let panning = keep_outlines && camera_moving && reprojection_motion * output_px < 40.0
        && depth < TAA_SKY_DEPTH;
    if (keep_outlines && (static_zero_velocity || trembling || panning) && history_in_bounds && current_weight < 0.999
        && reconstruction_scale < 0.95 && perspective) {
        let at = clamp(vec2<i32>(floor(src_uv * vec2<f32>(depth_dims))), vec2<i32>(0), depth_max_coord);
        var near_depth = 1.0;
        var far_depth = 0.0;
        outline_lo = vec3<f32>(1.0e9);
        outline_hi = vec3<f32>(-1.0e9);
        for (var y = -1; y <= 1; y = y + 1) {
            for (var x = -1; x <= 1; x = x + 1) {
                let c = clamp(at + vec2<i32>(x, y), vec2<i32>(0), depth_max_coord);
                let d = textureLoad(depth_tex, c, 0);
                near_depth = min(near_depth, d);
                far_depth = max(far_depth, d);
                let s = rgb_to_ycocg(textureLoad(composed_tex, c, 0).rgb);
                outline_lo = min(outline_lo, s);
                outline_hi = max(outline_hi, s);
            }
        }
        // Distance along the view, by the w of the inverse projection (linear in depth).
        let w0 = world_h.w - depth * u.inv_vp[2].w;
        let near_key = min(1.0 / max(abs(w0 + near_depth * u.inv_vp[2].w), 0.000001), u.options.y);
        let far_key = select(min(1.0 / max(abs(w0 + far_depth * u.inv_vp[2].w), 0.000001), u.options.y), TAA_SKY_KEY,
            far_depth >= TAA_SKY_DEPTH);
        // (what a running player nears or leaves in a frame, in metres)
        let outline_walk = select(0.0, 0.25, panning);
        let slack = (outline_hi - outline_lo) * 0.15 + vec3<f32>(0.01);
        outline_phase = far_key > near_key * 1.03
            && history_depth > near_key * 0.97 - outline_walk && history_depth < far_key * 1.03 + outline_walk
            && all(history_ycocg >= outline_lo - slack) && all(history_ycocg <= outline_hi + slack);
    }
    let depth_disocclusion = select(
        raw_depth_disocclusion,
        0.0,
        outline_phase || ((static_zero_velocity || trembling) && jitter_coverage_compatible),
    );

    // Divergent neighbor motion marks a silhouette/disocclusion footprint.
    // Prefer the current frame there even when both individual vectors are
    // small, rather than allowing a long-lived cross-surface history average.
    // Less so where the near surface that owns the footprint hardly moves on the screen
    // (setTaaNearMatch): the difference is the background rushing past, and the outline of a surface
    // that travels with the camera would never be smoothed.
    let divergence_alpha = smoothstep(0.00025, 0.003, velocity_divergence)
        * select(1.0, motion_alpha, near_match);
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
    let moving_alpha = max(
        ramped_alpha,
        0.25 * smoothstep(0.1, 1.0, max(object_motion_px, native_camera_motion_px)),
    );
    let alpha = select(
        moving_alpha,
        min(moving_alpha, max(max(bootstrap_running_alpha, select(0.041666667, 0.14, panning)), reactive)),
        outline_phase,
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
    // The lock keeps history without the colour limits. History that only the near match accepted is
    // of a surface that travels, on which the light turns, or of another one at the same distance:
    // the lock fades out as the history leaves the depth a standing surface would have had.
    let travels = select(
        0.0,
        smoothstep(depth_tolerance * 0.25, depth_tolerance, standing_error),
        near_match && present_error < standing_error,
    );
    let protected_feature_lock = select(
        0.0,
        history_feature_lock,
        camera_moving && depth < TAA_SKY_DEPTH &&
            accepted_history >= 0.99 && feature_shading_stable,
    ) * (1.0 - travels);
    let next_feature_lock = max(
        select(current_feature_lock, 0.0, current_reactive > 0.01),
        protected_feature_lock,
    );
    let rectification_lock = max(settled_static_phase_lock, protected_feature_lock);
    let stable_history = mix(clamped_history, history, rectification_lock);
    let outline_history = ycocg_to_rgb(clamp(history_ycocg, outline_lo, outline_hi));
    // Where the newest frame carries the pixel (fast motion, freshly uncovered places, reactive
    // surfaces), one phase of the sharp fractional filter stands alone, and its lobes show as
    // single-pixel dots and hard rims. With setTaaSoftCurrent, read it there with a soft filter:
    // the mean of four bilinear reads. It is a mean, so a bright pixel can't make it brighter
    // than its surroundings, and all texels it reads were read by the sharp filter already. Its
    // alpha, the indirect weight, is softened with the colour it belongs to.
    var newest = current_sample;
    var newest_detail = current - center_rgb;
    if (u.options.w > 0.0 && use_fractional_statistics) {
        let alone = smoothstep(0.35, 0.80, alpha);
        if (alone > 0.0) {
            let r = input_texel * u.options.w;
            let soft = 0.25 * (
                textureSampleLevel(composed_tex, composed_samp, src_uv + vec2<f32>(-r.x, -r.y), 0.0) +
                textureSampleLevel(composed_tex, composed_samp, src_uv + vec2<f32>(r.x, -r.y), 0.0) +
                textureSampleLevel(composed_tex, composed_samp, src_uv + vec2<f32>(-r.x, r.y), 0.0) +
                textureSampleLevel(composed_tex, composed_samp, src_uv + r, 0.0)
            );
            newest = mix(current_sample, soft, alone);
            // The residual below is the sharp filter's, fed back for the history to gather. Here
            // nothing gathers it. (Taken from the soft read instead, it would be negative on a
            // bright pixel and, at three times alpha, darken it below its neighbours.)
            newest_detail = newest_detail * (1.0 - alone);
        }
    }
    var blended = mix(select(stable_history, outline_history, outline_phase), newest.rgb, alpha);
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
        newest_detail,
        vec3<f32>(-0.08),
        vec3<f32>(0.08),
    );
    let reconstruction_detail_weight = select(
        0.20,
        3.0 * alpha,
        reconstruction_scale >= TAA_FULL_FILTER_MIN_SCALE,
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
    let blended_w = mix(history_w, newest.a, alpha);
    return TaaOut(
        vec4<f32>(blended, blended_w),
        vec2<f32>(
            stored_depth_key,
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
//
// Upscaling (render scale below native: the mobile temporal super resolution), it reconstructs
// instead of upscaling afterwards: the current frame read at this output pixel's unjittered
// input position from its 2x2 input texels, weighted sharper than bilinear; the frame's weight
// in the blend scaled by how near its nearest input texel lies (an input sample on the pixel
// counts fully, one between pixels less, so the jittered frames build the output resolution up
// over time); and history from another surface (its depth key against the depth this point had
// in the previous camera) not blended in. At native it is the fast TAA as before, byte for byte.
@fragment
fn fs_main_fast(in: VsOut) -> TaaOut {
    let dims = vec2<i32>(textureDimensions(composed_tex));
    let max_coord = dims - vec2<i32>(1);
    // (uniform: the pass's input and output resolutions differ)
    let upscaling = abs(u.params.w) < 0.999;
    let src_uv = select(in.uv, in.uv + u.params.yz, upscaling);
    let coord = clamp(vec2<i32>(src_uv * vec2<f32>(dims)), vec2<i32>(0), max_coord);
    var current_sample = textureLoad(composed_tex, coord, 0);
    var sample_weight = 1.0;
    if (upscaling) {
        let p = src_uv * vec2<f32>(dims) - 0.5;
        let base = vec2<i32>(floor(p));
        let f = p - floor(p);
        var acc = vec4<f32>(0.0);
        var wsum = 0.0;
        var wmax = 0.0;
        for (var i = 0; i < 4; i = i + 1) {
            let o = vec2<i32>(i & 1, i >> 1);
            let d = vec2<f32>(o) - f;
            let w = exp(-2.0 * dot(d, d));
            acc = acc + textureLoad(composed_tex, clamp(base + o, vec2<i32>(0), max_coord), 0) * w;
            wsum = wsum + w;
            wmax = max(wmax, w);
        }
        current_sample = acc / wsum;
        // 1 with an input texel on the pixel, exp(-1) with the pixel midway between four
        sample_weight = wmax;
    }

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
    let stored_depth_key = select(
        depth,
        select(min(1.0 / max(abs(world_h.w), 0.000001), u.options.z), TAA_SKY_KEY, depth >= TAA_SKY_DEPTH),
        perspective,
    );
    let current_depth_key = min(stored_depth_key, u.options.y);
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
        if (upscaling && alpha < 0.999) {
            // (the sample weight averages about 0.6 over the jitter phases: the mean blend weight
            // stays the one asked for)
            alpha = min(alpha * sample_weight / 0.6, 1.0);
            // (not with a still camera and no motion here: the jitter alone alternates which depth
            // owns the pixel on thin geometry, and rejecting that discards good history every
            // few frames, the full TSR's static exemption)
            let still = u.params.x > 0.0 && length(vel) < 0.000001;
            if (depth < TAA_SKY_DEPTH && !still) {
                let world = world_h.xyz / world_h.w;
                let prev_clip = u.prev_vp * vec4<f32>(world, 1.0);
                let expected = select(
                    prev_clip.z / max(abs(prev_clip.w), 0.000001),
                    min(prev_clip.w, u.options.y),
                    perspective,
                );
                let hd = vec2<i32>(textureDimensions(history_depth_tex));
                let hc = clamp(vec2<i32>(floor(prev_uv * vec2<f32>(hd))), vec2<i32>(0), hd - vec2<i32>(1));
                let history_key = min(textureLoad(history_depth_tex, hc, 0).r, u.options.y);
                let tolerance = 0.02 + abs(expected) * 0.005;
                // (a near surface may have kept its distance: setTaaNearMatch, as in the full TAA)
                let kept_distance = u.travel.x > 0.0 && u.params.x < 0.0 && perspective
                    && current_depth_key < u.travel.x
                    && abs(history_key - current_depth_key) <= 2.0 * tolerance;
                if (abs(history_key - expected) > 2.0 * tolerance && !kept_distance) {
                    alpha = 1.0;
                }
            }
        }
    }
    let gamma = mix(1.25, 0.25, smoothstep(0.0005, 0.008, length(vel)));
    let h = rgb_to_ycocg(history_sample.rgb);
    let lo = mean - stddev * vec3<f32>(gamma, gamma * 3.0, gamma * 3.0);
    let hi = mean + stddev * vec3<f32>(gamma, gamma * 3.0, gamma * 3.0);
    let clamped_history = ycocg_to_rgb(clamp(h, lo, hi));
    let blended = max(mix(clamped_history, current_sample.rgb, alpha), vec3<f32>(0.0));
    return TaaOut(
        vec4<f32>(blended, mix(history_sample.a, current_sample.a, alpha)),
        vec2<f32>(stored_depth_key, pack_temporal_history(0.0, 0.0, 0.0)),
    );
}
",
);
