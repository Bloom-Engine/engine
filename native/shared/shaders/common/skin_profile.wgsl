// Direct reflectance of skin. Normalize each wrapped cosine over the sphere.
// Longer red scattering distances carry warm light across the terminator.
// The material uses the three spare spec/gloss lanes of the MR workflow.
var<private> skin_weight: f32;
// Bind-pose surface curvature at this fragment, 1/m (skin_boundary.rs).
var<private> skin_curvature: f32;
// Scattering (renderer/skin_scattering.rs; read by its variant of this shader only).
// The direct light entering the skin, without the albedo, summed over the lights.
var<private> skin_entering: vec3<f32>;
// What the caller multiplies the next light's result by (the sun's shadow); one call's.
var<private> skin_light_scale: f32 = 1.0;
// The wrap stands for scattering the picture cannot resolve: 0 where the scattering passes spread the light themselves.
var<private> skin_wrap_scale: f32 = 1.0;

// 1 where a pixel is wider than the light's mean path under the skin (material.spec_gloss.a,
// metres), 0 where the path spans two pixels and more.
fn skin_wrap_fade(world_pos: vec3<f32>) -> f32 {
    let pixel = min(length(dpdx(world_pos)), length(dpdy(world_pos)));
    return 1.0 - smoothstep(0.5, 2.0, material.spec_gloss.a / max(pixel, 1.0e-9));
}

// The fifth colour target: the light entering the skin and the view depth.
fn skin_light_out(indirect_diffuse: vec3<f32>, albedo: vec3<f32>, view_depth: f32) -> vec4<f32> {
    let entering = skin_entering
        + clamp(skin_weight, 0.0, 1.0) * indirect_diffuse / max(albedo, vec3<f32>(1.0e-4));
    return vec4<f32>(select(vec3<f32>(0.0), entering, entering == entering), view_depth);
}

// Light travels a roughly fixed distance under skin, so the angle it carries
// across the terminator grows with curvature (Penner 2011): wide on a nose, an
// ear or a lip, near nothing on a cheek or a forehead. The authored widths are
// the wrap at this radius of curvature; flatter skin wraps in proportion.
// A width that ignored curvature laid a centimetres-wide band of red-only
// light along every terminator on the face, cut off hard by the shadow map.
const SKIN_PROFILE_RADIUS: f32 = 0.01;

fn shade_pbr_f0(
    n: vec3<f32>, v: vec3<f32>, l_dir: vec3<f32>, light_color: vec3<f32>,
    intensity: f32, diffuse_color: vec3<f32>, authored_f0: vec3<f32>, roughness: f32,
) -> vec3<f32> {
    let entering_scale = skin_light_scale * clamp(skin_weight, 0.0, 1.0);
    skin_light_scale = 1.0;
    if (skin_weight <= 0.0) {
        return skin_base_brdf(n, v, l_dir, light_color, intensity, diffuse_color, authored_f0, roughness);
    }
    let nl = dot(n, l_dir);
    let wrap = material.spec_gloss.rgb * (clamp(skin_curvature * SKIN_PROFILE_RADIUS, 0.0, 1.0) * skin_wrap_scale);
    let norm = 1.0 + wrap;
    let incident = max(vec3<f32>(nl) + wrap, vec3<f32>(0.0)) / (norm * norm);
    let half_sum = v + l_dir;
    let h = half_sum * inverseSqrt(max(dot(half_sum, half_sum), 1e-8));
    // The oil film on skin is a dielectric (IOR ~1.4).
    let fresnel = f_schlick(clamp(dot(v, h), 0.0, 1.0), vec3<f32>(0.028));
    // (micro-shadowing, core.rs: the wrapped cosine, so the crease darkens the light the wrap brings too)
    let micro = micro_shadow(nl + max(wrap.r, max(wrap.g, wrap.b)));
    let entering = incident * (1.0 - fresnel) / PI * micro;
    skin_entering += entering * light_color * (intensity * entering_scale);
    var reflected = diffuse_color * entering;
    if (nl > 0.0) {
        let nh = clamp(dot(n, h), 0.0, 1.0);
        let nv = max(dot(n, v), 0.0001);
        // Share the reflected energy between a broad skin lobe and a narrower
        // oily surface lobe. Both follow the footprint-filtered roughness.
        let broad = clamp(roughness + 0.08, 0.4, 1.0);
        let oil = max(0.25, roughness * 0.62);
        let a = broad * broad;
        let b = oil * oil;
        let broad_lobe = d_ggx(nh, a*a) * v_smith_ggx_correlated(nl, nv, a*a);
        let oil_lobe = d_ggx(nh, b*b) * v_smith_ggx_correlated(nl, nv, b*b);
        let spec = fresnel * mix(broad_lobe, oil_lobe, 0.16);
        reflected += (nl * micro) * spec / (1.0 + dot(spec, vec3<f32>(0.2126, 0.7152, 0.0722)) / 4.0);
    }
    let skin = reflected * light_color * intensity;
    if (skin_weight >= 1.0) { return skin; }
    return mix(skin_base_brdf(n, v, l_dir, light_color, intensity, diffuse_color, authored_f0, roughness),
               skin, skin_weight);
}
