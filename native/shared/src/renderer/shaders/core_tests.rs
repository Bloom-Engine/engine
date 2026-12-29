use super::core::SCENE_SHADER;
use super::core_refractive::scene_refractive_shader_source;
use super::legacy::SHADER_2D;
use super::weighted::scene_weighted_transparency_shader_source;
use crate::gpu;
use crate::renderer::temporal_reactive::scene_transparent_reactive_shader_source;

#[test]
fn extracted_batched_2d_shader_parses() {
    gpu::naga::front::wgsl::parse_str(SHADER_2D)
        .unwrap_or_else(|error| panic!("batched 2D WGSL failed: {error:?}"));
}

#[test]
fn scene_vertex_shader_preserves_the_missing_tangent_sentinel() {
    assert!(SCENE_SHADER.contains("fn safe_scene_tangent("));
    // Check both vertex paths. Fragment shading also uses this helper for fibers.
    assert!(SCENE_SHADER.contains("safe_scene_tangent(tan4.xyz)"));
    assert!(
        SCENE_SHADER.contains("safe_scene_tangent((u.model * vec4<f32>(in.tangent.xyz, 0.0)).xyz)")
    );
    assert!(SCENE_SHADER.contains("length_squared > 1e-8"));
    assert!(!SCENE_SHADER.contains("normalize(tan4.xyz)"));
    assert!(!SCENE_SHADER.contains("normalize((u.model * vec4<f32>(in.tangent.xyz, 0.0)).xyz)"));
}

/// Every shading that orthogonalizes the mesh tangent does it through the guarded helper.
#[test]
fn a_tangent_along_the_normal_is_never_normalized() {
    let [full, mobile, _] = super::super::mobile_shading::every_scene_shader(SCENE_SHADER);
    let refractive = scene_refractive_shader_source(SCENE_SHADER, false, false, false);
    for (name, source, uses) in [
        ("full", &full, 1),
        ("mobile", &mobile, 1),
        ("refractive", &refractive, 2),
    ] {
        assert_eq!(
            source
                .matches("= mesh_tangent_across(in.tangent.xyz, n);")
                .count(),
            uses,
            "{name}"
        );
        assert!(!source.contains("normalize(t - n * dot(n, t))"), "{name}");
        assert!(
            !source.contains("normalize(tangent - n * dot(n, tangent))"),
            "{name}"
        );
    }
}

/// SSR reads the opaque draws' depth and material: only those may leave it a share of their sky.
/// The low tier has no sky reflection to share.
#[test]
fn only_opaque_draws_leave_ssr_a_share_of_their_sky() {
    let [full, mobile, low] = super::super::mobile_shading::every_scene_shader(SCENE_SHADER);
    for (name, source) in [("full", &full), ("mobile", &mobile)] {
        let (_, share) = source
            .split_once("let ssr_own = select(0.0, clamp(")
            .unwrap_or_else(|| panic!("{name}: the share is not selected by the draw"));
        let (share, _) = share.split_once(';').unwrap();
        assert!(share.contains("lighting.dir_light_count.z"), "{name}");
        assert!(share.ends_with("0.0, 1.0), opaque_receiver)"), "{name}");
        assert_eq!(source.matches("let ssr_own =").count(), 1, "{name}");
        assert_eq!(source.matches("(1.0 - ssr_own)").count(), 1, "{name}");
    }
    assert!(!low.contains("ssr_own"));

    // The opaque entry point opts in, and none of the transparent ones added to it does.
    for scene in [&full, &mobile, &low] {
        for source in [
            scene.clone(),
            scene_transparent_reactive_shader_source(scene),
            scene_weighted_transparency_shader_source(scene),
            scene_refractive_shader_source(scene, false, false, false),
        ] {
            gpu::naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("scene WGSL failed: {error}"));
            assert_eq!(source.matches("opaque_receiver = true;").count(), 1);
            let (_, opaque) = source.split_once("fn fs_main_scene(").unwrap();
            let (opaque, _) = opaque.split_once("\n}").unwrap();
            assert!(opaque.contains("opaque_receiver = true;"));
        }
    }
}

#[test]
fn textured_specular_glossiness_keeps_authored_diffuse_and_f0_independent() {
    gpu::naga::front::wgsl::parse_str(SCENE_SHADER)
        .unwrap_or_else(|error| panic!("ordinary scene WGSL failed: {error:?}"));
    // Both workflows light through one BRDF taking a diffuse colour and an F0.
    assert!(SCENE_SHADER.contains("fn shade_pbr_f0("));
    assert!(!SCENE_SHADER.contains("fn shade_specular_glossiness_pbr("));
    assert!(SCENE_SHADER.contains(
        "let light_diffuse = select(base_color * (1.0 - metallic), base_color, has_spec_gloss);"
    ));
    assert_eq!(
        SCENE_SHADER
            .matches("light_diffuse, light_f0, roughness")
            .count(),
        3
    );
    assert!(SCENE_SHADER.contains("let f0 = select(mr_f0, authored_specular, has_spec_gloss);"));
    assert!(
        SCENE_SHADER.contains("let diffuse_weight = select(1.0 - metallic, 1.0, has_spec_gloss);")
    );
    assert!(SCENE_SHADER.contains("ssr_base_color = converted.rgb;"));
    assert!(!SCENE_SHADER.contains("\n        base_color = converted.rgb;"));
}

#[test]
fn ordinary_specular_energy_reaches_the_display_tonemapper() {
    // Direct MR, direct spec-gloss, and environment reflection retain only a
    // high outlier knee. A display-range knee here acts as a second tonemapper
    // per material and produces flat highlight bands on smooth Bistro props.
    assert_eq!(SCENE_SHADER.matches("direct_luma / 4.0").count(), 2);
    assert_eq!(SCENE_SHADER.matches("cap2_luma / 4.0").count(), 1);
    assert!(!SCENE_SHADER.contains("direct_luma / 0.3"));
    assert!(!SCENE_SHADER.contains("cap2_luma / 0.3"));
}

#[test]
fn shadow_cascade_selection_matches_the_fitted_view_frustum_depth() {
    assert!(SCENE_SHADER
        .contains("let view_pos = lighting.shadow_view_matrix * vec4<f32>(world_pos, 1.0);"));
    assert!(SCENE_SHADER.contains("let view_depth = max(-view_pos.z, 0.0);"));
    assert!(SCENE_SHADER.contains("split_far - view_depth"));
    assert!(!SCENE_SHADER.contains("length(world_pos - cam)"));
}

#[test]
fn shadow_cascade_transition_takes_one_lookup_per_pixel() {
    // An ordered dither picks one cascade in the band; no second lookup.
    assert!(SCENE_SHADER.contains("bayer4(u32(frag_xy.x), u32(frag_xy.y)) > keep"));
    assert!(!SCENE_SHADER.contains("let next_val = sample_cascade("));
    assert!(SCENE_SHADER.contains("return sample_cascade(cascade, shadow_uv, depth_ref);"));
}

#[test]
fn shadow_cascade_transition_never_samples_outside_the_next_fit() {
    assert!(SCENE_SHADER.contains(
        "if (all(abs(next_ndc.xy) <= vec2<f32>(1.0)) && next_ndc.z >= 0.0 && next_ndc.z <= 1.0) {"
    ));
}

#[test]
fn shadow_cascade_transition_uses_one_continuous_receiver_position() {
    assert!(SCENE_SHADER.contains("fit_r = mix(fit_r, next_fit_r, toward_next);"));
    assert!(SCENE_SHADER
        .contains("lighting.shadow_cascade_vps[cascade + 1] * vec4<f32>(recv_pos, 1.0)"));
    assert!(!SCENE_SHADER.contains("let next_pos = world_pos + geo_n"));
}

#[test]
fn selected_shadow_cascade_miss_hands_off_instead_of_punching_a_lit_hole() {
    assert!(SCENE_SHADER.contains("for (var handoff = 0; handoff < 2; handoff = handoff + 1)"));
    assert!(SCENE_SHADER.contains("cascade = cascade + 1;"));
    assert!(SCENE_SHADER.contains("the next valid cascade"));
}

#[test]
fn masked_coverage_phase_follows_authored_texture_coordinates() {
    gpu::naga::front::wgsl::parse_str(SCENE_SHADER)
        .unwrap_or_else(|error| panic!("ordinary scene WGSL failed: {error:?}"));
    assert!(SCENE_SHADER.contains("let phase_lod = max(floor(lod), 1.0);"));
    assert!(SCENE_SHADER.contains("wrapped_uv * mip_dimensions"));
    assert!(!SCENE_SHADER.contains("mask_coverage_threshold(in.clip_position.xy"));
}

#[test]
fn native_and_folded_refractive_variants_parse_without_touching_ordinary_shader() {
    assert!(!SCENE_SHADER.contains("fs_refractive_scene"));
    for (folded, screen_space_reflections) in [(false, false), (false, true), (true, false)] {
        for secondary_uv in [false, true] {
            let source = scene_refractive_shader_source(
                SCENE_SHADER,
                folded,
                screen_space_reflections,
                secondary_uv,
            );
            gpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|error| {
                panic!(
                    "{}{} refractive WGSL failed: {error}",
                    if folded {
                        "folded"
                    } else if screen_space_reflections {
                        "native reflection hierarchy"
                    } else {
                        "native environment-only"
                    },
                    if secondary_uv { " UV1" } else { "" },
                )
            });
            assert!(source.contains("fn fs_refractive_scene"));
            assert_eq!(
                source.contains("@group(4) @binding(0) var refractive_scene_color_tex"),
                !folded
            );
            assert_eq!(
                source.contains("fn refractive_screen_reflection"),
                screen_space_reflections
            );
            assert_eq!(
                source.contains("@group(4) @binding(3) var<uniform> refractive_reflection"),
                screen_space_reflections
            );
            assert_eq!(
                source.contains("@group(4) @binding(4) var refractive_planar_tex"),
                screen_space_reflections
            );
            assert_eq!(
                source.contains("fn refractive_planar_sample"),
                screen_space_reflections
            );
            assert_eq!(
                source.contains("if (planar_reflected.a < 0.0)"),
                screen_space_reflections,
                "only non-planar glass may pay for the bounded screen march"
            );
            assert_eq!(
                source.contains("@location(8) secondary_uv"),
                secondary_uv,
                "UV1 must exist only in the lazy refractive variant"
            );
        }
    }
}
