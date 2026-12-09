// Direct reflectance of skin. Normalize each wrapped cosine over the sphere.
// Longer red scattering distances carry warm light across the terminator.
// The material uses the three spare spec/gloss lanes of the MR workflow.
var<private> skin_weight: f32;

fn shade_pbr_f0(
    n: vec3<f32>, v: vec3<f32>, l_dir: vec3<f32>, light_color: vec3<f32>,
    intensity: f32, diffuse_color: vec3<f32>, authored_f0: vec3<f32>, roughness: f32,
) -> vec3<f32> {
    if (skin_weight <= 0.0) {
        return skin_base_brdf(n, v, l_dir, light_color, intensity, diffuse_color, authored_f0, roughness);
    }
    let nl = dot(n, l_dir);
    let wrap = material.spec_gloss.rgb;
    let norm = 1.0 + wrap;
    let incident = max(vec3<f32>(nl) + wrap, vec3<f32>(0.0)) / (norm * norm);
    let half_sum = v + l_dir;
    let h = half_sum * inverseSqrt(max(dot(half_sum, half_sum), 1e-8));
    // The oil film on skin is a dielectric (IOR ~1.4).
    let fresnel = f_schlick(clamp(dot(v, h), 0.0, 1.0), vec3<f32>(0.028));
    var reflected = diffuse_color * incident * (1.0 - fresnel) / PI;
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
        reflected += nl * spec / (1.0 + dot(spec, vec3<f32>(0.2126, 0.7152, 0.0722)) / 4.0);
    }
    let skin = reflected * light_color * intensity;
    if (skin_weight >= 1.0) { return skin; }
    return mix(skin_base_brdf(n, v, l_dir, light_color, intensity, diffuse_color, authored_f0, roughness),
               skin, skin_weight);
}
