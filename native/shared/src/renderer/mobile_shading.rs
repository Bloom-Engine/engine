//! The mobile scene shading: on mobile GPUs the scene shader's
//! `shade_main_scene` is replaced by `shaders/scene_mobile.wgsl`, a lighter
//! forward base pass (as Unreal's mobile renderer and Unity URP have). Same
//! inputs, outputs, lights and shadows (the sun's with the 4-tap tent
//! filter only, chosen when the shader is built); the full shader's normal-variance
//! roughness, BRDF LUT (an analytic fit instead), coverage-dithered masks, cloud
//! shadows and firefly caps are left out. Those cost a mobile GPU most of the
//! main pass through register pressure, not arithmetic (Pixel 4a, Adreno
//! 618).
//!
//! Applied to the main scene shader before its froxel and virtual-shadow
//! specializations (the mobile function keeps their markers), so the scene
//! pipelines, their prepassed variant and the GPU-driven variant all shade
//! with it. The layered-material and layered-refraction shaders keep the full
//! shading.

use std::borrow::Cow;

const MOBILE_SHADE_MAIN_SCENE: &str = include_str!("shaders/scene_mobile.wgsl");
/// The low-tier shading (low_tier.rs): one texture read a pixel, for the phones that need it.
const LOW_TIER_SHADE_MAIN_SCENE: &str = include_str!("shaders/scene_lowtier.wgsl");
const SHADE_MAIN_SCENE: &str =
    "fn shade_main_scene(in: VertexOutputScene, front_facing: bool) -> SceneOut {";
const AFTER_SHADE_MAIN_SCENE: &str = "@fragment\nfn fs_main_scene(";
const SAMPLE_CASCADE: &str =
    "fn sample_cascade(cascade: i32, shadow_uv: vec2<f32>, depth_ref: f32) -> f32 {";
const SAMPLE_CASCADE_FILTERED: &str =
    "fn sample_cascade_filtered(cascade: i32, shadow_uv: vec2<f32>, depth_ref: f32) -> f32 {";
const MOBILE_SAMPLE_CASCADE: &str =
    "fn sample_cascade(cascade: i32, shadow_uv: vec2<f32>, depth_ref: f32) -> f32 {
    let texel = 1.0 / vec2<f32>(textureDimensions(shadow_tex));
    let lit = pcf_tent4(cascade, shadow_uv, texel, depth_ref) * 0.25;
    return mix(lit, 1.0, cascade_edge_fade(cascade, shadow_uv));
}
";

/// Mobile shading on Android by default; `BLOOM_MOBILE_SHADING=0|1` overrides
/// it (to compare the two on a device, or to try the mobile shading on a
/// desktop GPU).
pub(super) fn mobile_shading_enabled() -> bool {
    match std::env::var("BLOOM_MOBILE_SHADING").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => cfg!(target_os = "android"),
    }
}

/// `source` with the mobile `shade_main_scene` in place of the full one, when
/// mobile shading is on.
pub(super) fn scene_shader(source: &'static str) -> Cow<'static, str> {
    if super::low_tier::low_tier() {
        return with_shading(source, LOW_TIER_SHADE_MAIN_SCENE).into();
    }
    if !mobile_shading_enabled() {
        return source.into();
    }
    with_mobile_shading(source).into()
}

// A fading mask writes its own depth. Reuse the prepass test for identical coverage.
pub(super) fn fade_shader(source: &str) -> String {
    let (before, rest) = source
        .split_once("//PREPASS_STRIP_BEGIN")
        .expect("cutout start");
    let (_, after) = rest.split_once("//PREPASS_STRIP_END").expect("cutout end");
    let before = before.replace("@fragment\nfn fs_depth_prepass(", "fn test_fade_coverage(");
    format!("{before}test_fade_coverage(in);{after}")
}

/// `source` with each shading: full, mobile, low tier. For tests that hold an edit to all three.
#[cfg(test)]
pub(super) fn every_scene_shader(source: &str) -> [String; 3] {
    [
        source.to_owned(),
        with_mobile_shading(source),
        with_shading(source, LOW_TIER_SHADE_MAIN_SCENE),
    ]
}

fn with_mobile_shading(source: &str) -> String {
    with_shading(source, MOBILE_SHADE_MAIN_SCENE)
}

/// `source` with `shading` in place of its `shade_main_scene` and the tent-only shadow filter.
fn with_shading(source: &str, shading: &str) -> String {
    let start = source
        .find(SHADE_MAIN_SCENE)
        .expect("scene shader missing shade_main_scene");
    let end = start
        + source[start..]
            .find(AFTER_SHADE_MAIN_SCENE)
            .expect("scene shader missing fs_main_scene after shade_main_scene");
    let source = format!("{}{}{}", &source[..start], shading, &source[end..]);
    // The sun shadow takes the 4-tap tent only. The 16-tap Poisson disc
    // behind the runtime filter switch costs a mobile GPU even when it never
    // runs (its code is the pass's register budget): 10 ms of a 36 ms main
    // pass on a Pixel 4a.
    let start = source
        .find(SAMPLE_CASCADE)
        .expect("scene shader missing sample_cascade");
    let end = start
        + source[start..]
            .find("\n}\n")
            .expect("sample_cascade without an end")
        + "\n}\n".len();
    let source = format!(
        "{}{}{}",
        &source[..start],
        MOBILE_SAMPLE_CASCADE,
        &source[end..]
    );
    // The full filter the full `sample_cascade` wraps goes too: unused, but its text is still
    // the pass's register budget on some compilers.
    let start = source
        .find(SAMPLE_CASCADE_FILTERED)
        .expect("scene shader missing sample_cascade_filtered");
    let end = start
        + source[start..]
            .find("\n}\n")
            .expect("sample_cascade_filtered without an end")
        + "\n}\n".len();
    format!("{}{}", &source[..start], &source[end..])
}

#[cfg(test)]
mod tests {
    use super::super::shaders::SCENE_SHADER;
    use super::*;
    use crate::gpu;

    #[test]
    fn reduced_fades_use_prepass_mips_and_edge_rejection() {
        for source in every_scene_shader(SCENE_SHADER).into_iter().skip(1) {
            for source in [crate::character_shadows::scene_shader(&source), source] {
                let fade = fade_shader(&source);
                let test = fade
                    .split_once("fn test_fade_coverage(")
                    .unwrap()
                    .1
                    .split_once("\n}")
                    .unwrap()
                    .0;
                for check in ["dissolved(", "mask_coverage_survives(", "cutout_edge_on("] {
                    assert!(test.contains(check));
                }
                assert!(fade.contains("test_fade_coverage(in);"));
                let module = gpu::naga::front::wgsl::parse_str(&fade).unwrap();
                gpu::naga::valid::Validator::new(
                    gpu::naga::valid::ValidationFlags::all(),
                    gpu::naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap();
            }
        }
    }

    #[test]
    fn mobile_scene_shader_validates_and_replaces_the_full_shading() {
        let mobile = with_mobile_shading(SCENE_SHADER);
        let module = gpu::naga::front::wgsl::parse_str(&mobile)
            .unwrap_or_else(|error| panic!("mobile scene WGSL failed: {error:?}"));
        gpu::naga::valid::Validator::new(
            gpu::naga::valid::ValidationFlags::all(),
            gpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("mobile scene WGSL invalid: {error:?}"));
        assert_eq!(mobile.matches(SHADE_MAIN_SCENE).count(), 1);
        // the full shading's LUT and variance terms are gone
        assert!(!mobile.contains("brdf_lut_tex, brdf_lut_samp, vec2<f32>(n_dot_v_ibl"));
        assert!(!mobile.contains("sigma2_toksvig"));
        // the shadow filter is the tent alone, faded at the last cascade's edge as the full one
        assert!(!mobile.contains("pcf_poisson16(cascade"));
        assert!(mobile.contains("return mix(lit, 1.0, cascade_edge_fade(cascade, shadow_uv));"));
        assert!(
            SCENE_SHADER.contains("return mix(lit, 1.0, cascade_edge_fade(cascade, shadow_uv));")
        );
        assert_eq!(mobile.matches(SAMPLE_CASCADE).count(), 1);
        // the markers the prepass, froxel and VSM variants rely on
        for marker in [
            "//PREPASS_STRIP_BEGIN",
            "//PREPASS_STRIP_END",
            "// BEGIN-POINT-LIGHT-LOOP",
            "// END-POINT-LIGHT-LOOP",
            "pl.color.w * atten2",
        ] {
            assert_eq!(mobile.matches(marker).count(), 1, "{marker}");
        }
    }

    #[test]
    fn low_tier_scene_shader_validates_and_takes_every_variant() {
        let low = with_shading(SCENE_SHADER, LOW_TIER_SHADE_MAIN_SCENE);
        for (label, source) in [
            ("plain", low.clone()),
            (
                "clustered",
                super::super::froxel::clustered_scene_shader(&low),
            ),
            (
                "gpu-driven",
                super::super::gpu_driven::make_gpu_scene_shader(&low),
            ),
        ] {
            let module = gpu::naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("low-tier {label} WGSL failed: {error:?}"));
            gpu::naga::valid::Validator::new(
                gpu::naga::valid::ValidationFlags::all(),
                gpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("low-tier {label} WGSL invalid: {error:?}"));
        }
        // one texture read for the surface: the normal and MR maps are not sampled
        assert!(!low.contains("textureSampleBias(normal_tex, normal_samp, normal_uv"));
        assert!(!low.contains("textureSample(mr_tex, mr_samp, mr_uv)"));
        for marker in [
            "//PREPASS_STRIP_BEGIN",
            "//PREPASS_STRIP_END",
            "// BEGIN-POINT-LIGHT-LOOP",
            "// END-POINT-LIGHT-LOOP",
            "pl.color.w * atten2",
        ] {
            assert_eq!(low.matches(marker).count(), 1, "{marker}");
        }
    }

    #[test]
    fn mobile_scene_shader_takes_the_froxel_and_gpu_driven_variants() {
        let mobile = with_mobile_shading(SCENE_SHADER);
        let clustered = super::super::froxel::clustered_scene_shader(&mobile);
        gpu::naga::front::wgsl::parse_str(&clustered)
            .unwrap_or_else(|error| panic!("clustered mobile WGSL failed: {error:?}"));
        let gpu = super::super::gpu_driven::make_gpu_scene_shader(&mobile);
        gpu::naga::front::wgsl::parse_str(&gpu)
            .unwrap_or_else(|error| panic!("GPU-driven mobile WGSL failed: {error:?}"));
    }
}
