//! The path tracer's SVGF à-trous filter (PT-3b), split from pt.rs.

/// PT-3b — SVGF wavelet filter (Schied et al. 2017) for the realtime
/// mode. Four `cs_mid` à-trous iterations (steps 1/2/4/8) run on the
/// trace grid over the temporally-accumulated irradiance; `cs_final`
/// joint-bilaterally upsamples to full resolution and re-modulates the
/// G-buffer albedo. Buffers: src/dst = (irradiance rgb, luminance
/// variance w); `geo` = the kernel's moments buffer (mu1, mu2, history
/// length, raw depth) — static across iterations, it carries the depth
/// for edge-stopping and the sky marker (depth = far plane).
///
/// The luminance edge-stop is VARIANCE-DRIVEN: sigma_l scales with the
/// per-texel noise estimate, so grainy regions blur hard while
/// converged shading detail survives. Variance travels with the signal,
/// filtered by the squared weights, shrinking each iteration exactly as
/// the residual noise does. This replaces the old fixed sigma schedule,
/// the despeckle clamp and the history spike clamp — with a correct
/// variance estimate none of those are needed.
pub(in crate::renderer) const PT_ATROUS_WGSL: &str = r#"
struct AtrousParams {
    // x = step (texels), y = 1.0 on the FIRST iteration (enables the
    // short-history spatial variance fallback), z/w = trace dims
    p: vec4<f32>,
    // x/y = full G-buffer dims (cs_final upsamples trace -> full when
    // they differ), z/w unused.
    p2: vec4<f32>,
};
@group(0) @binding(0) var<uniform> ap: AtrousParams;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var out_hdr_a: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var depth_full: texture_depth_2d;
// Full-res G-buffer albedo: cs_final re-modulates the filtered
// irradiance with it (SVGF demodulation keeps textures crisp).
@group(0) @binding(5) var albedo_full: texture_2d<f32>;
// Kernel moments buffer: (mu1, mu2, history length, raw depth).
@group(0) @binding(6) var<storage, read> geo: array<vec4<f32>>;

// As pt.rs `lin_depth`: z_view ~= n / (1 - d) for the 0..1 projection at near 0.01.
fn lin_depth_a(d: f32) -> f32 {
    return 0.01 / max(1.0 - d, 1e-6);
}

fn luma_of(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// B3-spline kernel weight for |offset| 0/1/2.
fn kern(d: i32) -> f32 {
    let a = abs(d);
    if (a == 0) { return 0.375; }
    if (a == 1) { return 0.25; }
    return 0.0625;
}

// SVGF luminance sigma (paper value).
const SIGMA_L: f32 = 4.0;

fn filter_at(px: vec2<i32>, w: i32, h: i32, step: i32, first: bool) -> vec4<f32> {
    let cidx = u32(px.y) * u32(w) + u32(px.x);
    let g_c = geo[cidx];
    let center = src[cidx];
    if (g_c.w >= 0.9999999) {
        return center;
    }
    let zc = lin_depth_a(g_c.w);
    let lc = luma_of(center.rgb);

    // Center variance. Temporal variance from a young history (< 4
    // frames, e.g. right after a disocclusion) is meaningless — the
    // paper substitutes a spatial luminance-variance estimate there.
    var var_c = max(center.w, 0.0);
    if (first && g_c.z < 4.0) {
        var s1 = 0.0;
        var s2 = 0.0;
        var cnt = 0.0;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let q = px + vec2<i32>(dx, dy);
                if (q.x < 0 || q.y < 0 || q.x >= w || q.y >= h) {
                    continue;
                }
                let qi = u32(q.y) * u32(w) + u32(q.x);
                if (geo[qi].w >= 0.9999999) {
                    continue;
                }
                let lq = luma_of(src[qi].rgb);
                s1 += lq;
                s2 += lq * lq;
                cnt += 1.0;
            }
        }
        if (cnt > 1.0) {
            let mu = s1 / cnt;
            var_c = max(var_c, max(s2 / cnt - mu * mu, 0.0));
        }
        // Variance boost: a young history's estimate is unreliable in
        // BOTH directions, and underestimating is the expensive error
        // (a 1-spp outlier with variance 0 survives every iteration as
        // a false edge). Floor it so fresh texels blend spatially until
        // their temporal estimate matures.
        var_c = max(var_c, 0.25);
    }

    // 3x3 gaussian prefilter of the variance (paper 4.2): keeps a
    // single hot texel from stopping its own smoothing.
    var vsum = var_c * 0.25;
    var vwsum = 0.25;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let q = px + vec2<i32>(dx, dy);
            if (q.x < 0 || q.y < 0 || q.x >= w || q.y >= h) {
                continue;
            }
            let qi = u32(q.y) * u32(w) + u32(q.x);
            if (geo[qi].w >= 0.9999999) {
                continue;
            }
            let gw = select(0.0625, 0.125, dx == 0 || dy == 0);
            vsum += max(src[qi].w, 0.0) * gw;
            vwsum += gw;
        }
    }
    let sigma_l_denom = SIGMA_L * sqrt(max(vsum / vwsum, 0.0)) + 1e-3;

    // Depth gradient (central differences on linear depth) scales the
    // depth edge-stop so steep-slope surfaces stay connected while
    // depth discontinuities still stop the filter (paper eq. 3).
    var dzdx = 0.0;
    var dzdy = 0.0;
    if (px.x > 0 && px.x < w - 1) {
        dzdx = (lin_depth_a(geo[cidx + 1u].w) - lin_depth_a(geo[cidx - 1u].w)) * 0.5;
    }
    if (px.y > 0 && px.y < h - 1) {
        dzdy = (lin_depth_a(geo[cidx + u32(w)].w) - lin_depth_a(geo[cidx - u32(w)].w)) * 0.5;
    }

    var sum = vec3<f32>(0.0);
    var sum_v = 0.0;
    var wsum = 0.0;
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let q = px + vec2<i32>(dx, dy) * step;
            if (q.x < 0 || q.y < 0 || q.x >= w || q.y >= h) {
                continue;
            }
            let qi = u32(q.y) * u32(w) + u32(q.x);
            let g_q = geo[qi];
            if (g_q.w >= 0.9999999) {
                continue;
            }
            let s = src[qi];
            let zq = lin_depth_a(g_q.w);
            let z_denom = abs(dzdx) * f32(abs(dx) * step)
                + abs(dzdy) * f32(abs(dy) * step)
                + 0.01 * zc + 1e-4;
            let wz = exp(-abs(zq - zc) / z_denom);
            let wl = exp(-abs(luma_of(s.rgb) - lc) / sigma_l_denom);
            let wgt = kern(dx) * kern(dy) * wz * wl;
            sum += s.rgb * wgt;
            // Variance contracts with the SQUARED weights — the
            // estimate shrinks exactly as the filtered noise does.
            sum_v += max(s.w, 0.0) * wgt * wgt;
            wsum += wgt;
        }
    }
    if (wsum < 1e-6) {
        return center;
    }
    return vec4<f32>(sum / wsum, sum_v / (wsum * wsum));
}

@compute @workgroup_size(8, 8, 1)
fn cs_mid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(ap.p.z);
    let h = i32(ap.p.w);
    if (i32(gid.x) >= w || i32(gid.y) >= h) {
        return;
    }
    let px = vec2<i32>(i32(gid.x), i32(gid.y));
    dst[gid.y * u32(w) + gid.x] = filter_at(px, w, h, i32(ap.p.x), ap.p.y > 0.5);
}

// Final pass runs at FULL resolution: depth-guided joint-bilateral
// upsample of the filtered irradiance, re-modulated by the full-res
// G-buffer albedo. Sky pixels (full-res depth at far plane) are never
// written so the raster sky survives. When the trace grid IS the full
// grid it degenerates to a plain modulate-and-write.
@compute @workgroup_size(8, 8, 1)
fn cs_final(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fw = i32(ap.p2.x);
    let fh = i32(ap.p2.y);
    if (i32(gid.x) >= fw || i32(gid.y) >= fh) {
        return;
    }
    let px = vec2<i32>(i32(gid.x), i32(gid.y));
    // The traced diffuse (p2.z = 1): one texel a trace texel, irradiance over pi as filtered, no
    // albedo; 0 for sky (the composite multiplies it by the albedo target and adds it).
    if (ap.p2.z > 0.5) {
        let gidx = gid.y * u32(fw) + gid.x;
        let sky = geo[gidx].w >= 0.9999999;
        textureStore(out_hdr_a, px, select(vec4<f32>(src[gidx].rgb, 1.0), vec4<f32>(0.0), sky));
        return;
    }
    let d = textureLoad(depth_full, px, 0);
    if (d >= 0.9999999) {
        return;
    }
    let hw = i32(ap.p.z);
    let hh = i32(ap.p.w);
    let alb = max(textureLoad(albedo_full, px, 0).rgb, vec3<f32>(0.05));
    if (hw == fw) {
        let cidx = gid.y * u32(fw) + gid.x;
        if (geo[cidx].w >= 0.9999999) {
            return;
        }
        textureStore(out_hdr_a, px, vec4<f32>(src[cidx].rgb * alb, 1.0));
        return;
    }
    // 3x3 taps around the trace texel, weighted by SUB-TEXEL tent distance
    // and relative linear-depth agreement with THIS full-res pixel. The
    // weights used to centre on the CONTAINING texel (integer mapping, no
    // fractional phase), which reconstructed the lighting as trace-texel-
    // sized constant blocks — and because the trace grid's sample phase
    // rotates every frame, the block boundaries CRAWLED under motion (the
    // residual "pixelated while moving" indoors). Tent weights at the
    // continuous position make this a true bilinear-plus-depth joint
    // bilateral: smooth gradients, stable under the phase rotation. The
    // epsilon keeps thin foreground geometry (whose taps all mismatch)
    // softly averaged rather than black.
    let zc = lin_depth_a(d);
    // Generalized ratio mapping (trace grid is budget-capped, not
    // always exactly half of full res), texel centres aligned.
    let fx = (f32(px.x) + 0.5) * f32(hw) / f32(fw) - 0.5;
    let fy = (f32(px.y) + 0.5) * f32(hh) / f32(fh) - 0.5;
    let bx = i32(floor(fx));
    let by = i32(floor(fy));
    let frx = fx - f32(bx);
    let fry = fy - f32(by);
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let qx = bx + dx;
            let qy = by + dy;
            if (qx < 0 || qy < 0 || qx >= hw || qy >= hh) {
                continue;
            }
            let qi = u32(qy) * u32(hw) + u32(qx);
            if (geo[qi].w >= 0.9999999) {
                continue;
            }
            let s = src[qi];
            let wx = max(0.0, 1.0 - abs(f32(dx) - frx));
            let wy = max(0.0, 1.0 - abs(f32(dy) - fry));
            let wz = exp(-abs(lin_depth_a(geo[qi].w) - zc) / (0.08 * zc + 0.02));
            let wgt = wx * wy * wz + 1e-5;
            sum += s.rgb * wgt;
            wsum += wgt;
        }
    }
    if (wsum < 1e-6) {
        return;
    }
    textureStore(out_hdr_a, px, vec4<f32>((sum / wsum) * alb, 1.0));
}
"#;
