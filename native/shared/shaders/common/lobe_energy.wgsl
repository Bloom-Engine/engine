// The diffuse under a specular lobe, its energy coupled to the lobe (issue 671). Prepended to the
// scene shader (renderer/shaders/core.rs).

// The share of a light's diffuse a surface keeps for this pixel's view (issue 671): what the
// specular lobe leaves over this view, 1 - E(n.v), over what it leaves on average, 1 - E_avg
// (Kulla-Conty's coupling of a diffuse base under a specular coat; E the lobe's directional albedo
// with this F0, by the BRDF table's analytic fit). Each light then adds its own 1 - E(n.l). The
// single factor 1 - F(v.h) of one light's half vector let a glossy white surface give back more
// light than it got at flat views. Negative until fs_main sets it: the old factor.
var<private> diffuse_keep_view: vec3<f32> = vec3<f32>(-1.0);

// The specular lobe's directional albedo with F0 `f0` at cosine `mu` and `roughness`: the BRDF
// table's two terms by Karis' analytic fit of them (2014): arithmetic, no lookup per lamp.
fn lobe_albedo(f0: vec3<f32>, mu: f32, roughness: f32) -> vec3<f32> {
    let r = roughness * vec4<f32>(-1.0, -0.0275, -0.572, 0.022) + vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let a004 = min(r.x * r.x, exp2(-9.28 * mu)) * r.x + r.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + vec3<f32>(ab.y);
}

// Sets diffuse_keep_view for this pixel: E_avg = 2 * integral of E(mu) mu dmu by three-point
// Gauss-Legendre. `off` (set_diffuse_coupling_study) leaves the old factor, for a cost comparison.
fn set_diffuse_keep_view(f0: vec3<f32>, n_dot_v: f32, roughness: f32, off: bool) {
    if (off) {
        return;
    }
    let e_avg = 2.0 * (0.2777778 * 0.1127017 * lobe_albedo(f0, 0.1127017, roughness)
        + 0.4444444 * 0.5 * lobe_albedo(f0, 0.5, roughness)
        + 0.2777778 * 0.8872983 * lobe_albedo(f0, 0.8872983, roughness));
    diffuse_keep_view = (vec3<f32>(1.0) - lobe_albedo(f0, n_dot_v, roughness))
        / max(vec3<f32>(1.0) - e_avg, vec3<f32>(0.05));
}

// What a light's diffuse keeps: diffuse_keep_view times 1 - E(n.l), or the old 1 - F(v.h) `f`
// while it is unset or switched off.
fn diffuse_keep(f: vec3<f32>, f0: vec3<f32>, n_dot_l: f32, roughness: f32) -> vec3<f32> {
    if (diffuse_keep_view.x < 0.0) {
        return vec3<f32>(1.0) - f;
    }
    return diffuse_keep_view * (vec3<f32>(1.0) - lobe_albedo(f0, n_dot_l, roughness));
}
