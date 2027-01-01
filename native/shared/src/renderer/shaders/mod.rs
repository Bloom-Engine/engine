// Shader sources are grouped by pass cluster (2000-line file policy);
// everything re-exports from here so call sites keep `shaders::NAME`.

mod core;
use crate::gpu;
pub(super) use core::SCENE_SHADER;
mod core_refractive;
pub(super) use core_refractive::scene_refractive_shader_source;
#[cfg(test)]
mod core_tests;
mod legacy;
pub(super) use legacy::{SHADER_2D, SHADER_3D};
mod weighted;
pub(super) use weighted::{
    scene_weighted_transparency_shader_source, WEIGHTED_TRANSPARENCY_RESOLVE_SHADER,
};
mod env;
pub(super) use env::{
    AERIAL_PERSPECTIVE_SHADER_WGSL, EQUIRECT_FROM_SKY_VIEW_SHADER_WGSL, PREFILTER_SHADER_WGSL,
    PROCEDURAL_SKY_SHADER_WGSL, REFLECT_SCENE_WGSL, SKY_SHADER_WGSL, SKY_VIEW_LUT_SHADER_WGSL,
};
mod ao;
pub(super) use ao::{
    HIZ_DOWNSAMPLE_SHADER_WGSL, HIZ_LINEARIZE_SHADER_WGSL, SSAO_BLUR_SHADER_WGSL, SSAO_SHADER_WGSL,
};
mod gi;
pub(super) use gi::{
    CARD_CAPTURE_WGSL, CARD_LIGHT_HW_WGSL, CARD_LIGHT_WGSL, SDF_BAKE_WGSL, SDF_CLIPMAP_BAKE_WGSL,
    WSRC_BAKE_HW_WGSL, WSRC_BAKE_WGSL,
};
mod ssgi;
pub(super) use ssgi::{
    PROBE_HELPERS_WGSL, SSGI_PROBE_PLACE_WGSL, SSGI_PROBE_TRACE_HW_WGSL, SSGI_PROBE_TRACE_SDF_WGSL,
    SSGI_PROBE_TRACE_SW_WGSL,
};
mod ssgi_temporal;
pub(super) use ssgi_temporal::SSGI_PROBE_TEMPORAL_WGSL;
mod ssgi_resolve;
pub(super) use ssgi_resolve::SSGI_PROBE_RESOLVE_WGSL;
mod ssr;
pub(super) use ssr::{SSR_SHADER_WGSL, SSR_TEMPORAL_SHADER_WGSL};
mod pt;
mod pt_atrous;
mod pt_skin;
#[cfg(test)]
mod sky_depth_tests;
#[cfg(test)]
pub(super) use pt::PT_KERNEL_WGSL;
pub(super) use pt::{pt_fault_constants, pt_kernel_variant};
pub(super) use pt_atrous::PT_ATROUS_WGSL;
pub(super) use pt_skin::PT_SKIN_WGSL;

/// Naga's Metal lowering completes a query in `rayQueryInitialize`; its
/// non-modern `rayQueryProceed` only reads a `ready` flag that never clears.
/// Metal must skip that loop, while DX12/Vulkan retain canonical WGSL flow.
pub(super) fn ray_query_backend_variant(device: &gpu::Device) -> &'static str {
    ray_query_backend_variant_for(device.adapter_info().backend)
}

fn ray_query_backend_variant_for(backend: gpu::Backend) -> &'static str {
    if backend == gpu::Backend::Metal {
        "const BLOOM_RAY_QUERY_NEEDS_PROCEED: bool = false;\n"
    } else {
        "const BLOOM_RAY_QUERY_NEEDS_PROCEED: bool = true;\n"
    }
}

#[cfg(test)]
mod ray_query_variant_tests {
    use super::*;

    #[test]
    fn metal_skips_proceed_and_explicit_query_backends_keep_it() {
        assert!(ray_query_backend_variant_for(gpu::Backend::Metal).contains("false"));
        assert!(ray_query_backend_variant_for(gpu::Backend::Dx12).contains("true"));
        assert!(ray_query_backend_variant_for(gpu::Backend::Vulkan).contains("true"));
    }

    #[test]
    fn every_hardware_query_loop_has_the_backend_guard() {
        let production_pt = pt_kernel_variant(false);
        for source in [
            production_pt.as_ref(),
            SSGI_PROBE_TRACE_HW_WGSL,
            WSRC_BAKE_HW_WGSL,
            CARD_LIGHT_HW_WGSL,
        ] {
            assert_eq!(
                source.matches("rayQueryProceed").count(),
                source.matches("if (BLOOM_RAY_QUERY_NEEDS_PROCEED)").count(),
            );
        }
    }

    #[test]
    fn wsrc_corner_wrap_is_shared_by_software_and_hardware_bakes() {
        assert!(PROBE_HELPERS_WGSL.contains("select(oct_size - 1, 0, padded.x == padded_max)"));
        assert!(PROBE_HELPERS_WGSL.contains("select(oct_size - 1, 0, padded.y == padded_max)"));
        for source in [WSRC_BAKE_WGSL, WSRC_BAKE_HW_WGSL] {
            assert_eq!(
                source.matches("wsrc_real_octel(vec2<i32>(lid.xy))").count(),
                1
            );
            assert!(!source.contains("Corner — nearest-inside"));
        }

        let software = format!("{PROBE_HELPERS_WGSL}{WSRC_BAKE_WGSL}");
        gpu::naga::front::wgsl::parse_str(&software)
            .unwrap_or_else(|error| panic!("software WSRC WGSL failed: {error:?}"));
        let hardware = format!(
            "enable wgpu_ray_query;\n\
             const BLOOM_RAY_QUERY_NEEDS_PROCEED: bool = false;\n\
             {PROBE_HELPERS_WGSL}{WSRC_BAKE_HW_WGSL}"
        );
        gpu::naga::front::wgsl::parse_str(&hardware)
            .unwrap_or_else(|error| panic!("hardware WSRC WGSL failed: {error:?}"));
        let card_light_hardware = format!(
            "enable wgpu_ray_query;\n\
             const BLOOM_RAY_QUERY_NEEDS_PROCEED: bool = false;\n\
             {CARD_LIGHT_HW_WGSL}"
        );
        gpu::naga::front::wgsl::parse_str(&card_light_hardware)
            .unwrap_or_else(|error| panic!("hardware card-light WGSL failed: {error:?}"));
    }

    #[test]
    fn hardware_indirect_sun_visibility_is_baked_in_world_space() {
        assert!(SSGI_PROBE_TRACE_HW_WGSL.contains("card_radiance_atlas"));
        assert!(SSGI_PROBE_TRACE_HW_WGSL
            .contains("facade-sized light fragments when that sample changes"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("stable_visibility"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("textureSampleCompareLevel"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("probe_sun_visibility"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("shadow_query"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("hw_wsrc_sun_visibility"));
        assert!(SSGI_PROBE_TRACE_HW_WGSL.contains("Match the Hi-Z miss contract"));
        assert!(SSGI_PROBE_TRACE_HW_WGSL.contains("return vec3<f32>(0.0);"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("return hw_gi_cap(u.sky_color.xyz * up * up);"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("hw_wsrc_sample(origin_ws + dir_ws * max_t"));
        assert!(CARD_LIGHT_HW_WGSL.contains("pos_ws + sun_dir * 0.02"));
        assert!(CARD_LIGHT_HW_WGSL.contains("coarse_visibility"));
        assert!(!CARD_LIGHT_HW_WGSL.contains("textureSampleCompareLevel"));
        assert!(!CARD_CAPTURE_WGSL.contains("@builtin(front_facing)"));
        assert!(CARD_CAPTURE_WGSL.contains("dot(in.normal_os, face) >= 0.0"));
        assert!(CARD_CAPTURE_WGSL.contains("let capture_facing_normal = select("));
        assert!(CARD_CAPTURE_WGSL.contains("card_oct_encode(capture_facing_normal)"));
        assert!(CARD_LIGHT_WGSL.contains("never manufacture direct sunlight in the GI feed"));
        assert!(WSRC_BAKE_HW_WGSL
            .contains("cache_probe_sun_visibility = hw_bake_trace_sun_visibility(probe_pos);"));
        assert!(WSRC_BAKE_HW_WGSL.contains("vec4<f32>(radiance, cache_probe_sun_visibility)"));
        assert!(WSRC_BAKE_WGSL.contains("vec4<f32>(radiance, shadow)"));
        assert!(WSRC_BAKE_HW_WGSL.contains("pos_ws + sun_dir * 0.02"));
        assert!(!WSRC_BAKE_HW_WGSL.contains("textureSampleCompareLevel"));
    }

    #[test]
    fn mesh_cards_reuse_material_alpha_for_face_oriented_hit_normals() {
        assert!(
            CARD_CAPTURE_WGSL.contains("let normal_oct = card_oct_encode(capture_facing_normal);")
        );
        assert!(CARD_CAPTURE_WGSL.contains("vec4<f32>(albedo, normal_oct.x)"));
        assert!(CARD_CAPTURE_WGSL.contains("normal_oct.y"));
        assert!(SSGI_PROBE_TRACE_HW_WGSL.contains("vec2<f32>(albedo_sample.a, emissive_sample.a)"));
        assert!(SSGI_PROBE_TRACE_HW_WGSL.contains("if (dot(normal_ws, incoming_dir_ws) > 0.0)"));
    }

    /// A card's emission is stored divided by its scale: each shader that reads it multiplies.
    #[test]
    fn every_reader_of_card_emission_scales_it_back() {
        assert!(CARD_CAPTURE_WGSL.contains("clamp(emissive, vec3<f32>(0.0), vec3<f32>(1.0))"));
        assert!(CARD_LIGHT_WGSL.contains("emissive * slot_m.aabb_min.w"));
        assert!(CARD_LIGHT_HW_WGSL.contains("emissive_sample.rgb * slot_m.aabb_min.w"));
        assert!(WSRC_BAKE_HW_WGSL.contains("emissive * inst.card_slot.w"));
        assert!(SSGI_PROBE_TRACE_HW_WGSL.contains("emissive_sample.rgb * inst.card_slot.w"));
        gpu::naga::front::wgsl::parse_str(CARD_CAPTURE_WGSL)
            .unwrap_or_else(|error| panic!("card capture WGSL failed: {error:?}"));
    }

    /// Without a card, emission is added as it is stored: not times the base colour (issue #655).
    #[test]
    fn flat_emission_keeps_its_own_colour() {
        let glow = "vec3<f32>(inst.emissive_r, inst.card_slot.y, inst.card_slot.z)";
        for source in [PT_KERNEL_WGSL, WSRC_BAKE_HW_WGSL, SSGI_PROBE_TRACE_HW_WGSL] {
            assert_eq!(source.matches(glow).count(), 1);
            assert!(!source.contains("emissive_luma"));
        }
        assert!(PT_KERNEL_WGSL.contains("radiance += throughput * glow;"));
        assert!(SSGI_PROBE_TRACE_SDF_WGSL.contains(&glow.replace("inst.", "glass.")));
    }

    #[test]
    fn every_card_consumer_matches_capture_framebuffer_y() {
        let flipped_hit_v =
            "let v_norm = 1.0 - clamp((v_os - v_lo) / max(v_hi - v_lo, 1e-4), 0.0, 1.0);";
        assert_eq!(SSGI_PROBE_TRACE_HW_WGSL.matches(flipped_hit_v).count(), 1);
        assert_eq!(SSGI_PROBE_TRACE_SDF_WGSL.matches(flipped_hit_v).count(), 1);
        assert_eq!(WSRC_BAKE_HW_WGSL.matches(flipped_hit_v).count(), 1);
        assert_eq!(PT_KERNEL_WGSL.matches(flipped_hit_v).count(), 1);
        assert!(CARD_LIGHT_WGSL.contains("let v_norm = 1.0 - (sy + 0.5) / sd;"));
        assert!(CARD_LIGHT_HW_WGSL.contains("uv.y = 1.0 - uv.y;"));
    }

    #[test]
    fn ssgi_sampling_is_temporally_stable_and_world_point_owned() {
        let traces = [
            SSGI_PROBE_TRACE_SW_WGSL,
            SSGI_PROBE_TRACE_HW_WGSL,
            SSGI_PROBE_TRACE_SDF_WGSL,
        ];
        for source in traces {
            assert!(source.contains("probe_trace_direction("));
            assert!(source.contains("header.world_pos.xyz,"));
            assert!(source.contains("n_ws,"));
            assert!(source.contains("u.params.x,"));
            assert!(!source.contains("textureLoad(prev_history"));
            assert!(!source.contains("octel_jitter("));
            assert!(!source.contains("intensity * ndotd"));
            assert!(!source.contains("u.params.y * ndotd"));
        }
        for source in traces {
            // Eight probes by eight rays per workgroup: one-probe groups of
            // eight threads cost a mobile GPU more in scheduling than in tracing.
            assert!(source.contains("@compute @workgroup_size(8, 8, 1)"));
            assert!(source.contains("ray.x >= PROBE_TRACE_RAYS"));
            assert!(!source.contains("lid.y >= PROBE_OCT_SIZE / 2u"));
        }
        assert!(PROBE_HELPERS_WGSL.contains("fn probe_lattice_jitter(phase_in: u32)"));
        assert!(SSGI_PROBE_PLACE_WGSL
            .contains("let placement_jitter = probe_lattice_jitter(u32(round(u.params.x)))"));
        assert!(SSGI_PROBE_PLACE_WGSL.contains("u.params.z > 0.5"));
        assert!(SSGI_PROBE_PLACE_WGSL.contains("0.5 + placement_jitter.x"));
        assert!(SSGI_PROBE_PLACE_WGSL.contains("world_pos = vec4<f32>(sampled_world_pos, 1.0)"));
        assert!(SSGI_PROBE_TRACE_HW_WGSL.contains("card_radiance_atlas"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("textureSampleCompareLevel"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("let view_z = -(u.view"));
        assert!(CARD_LIGHT_WGSL
            .contains("for (var cascade: i32 = 0; cascade < 3; cascade = cascade + 1)"));
        assert!(!CARD_LIGHT_WGSL.contains("let view_z = -(u.view_matrix"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL
            .contains("probes[reprojected_history_probe].previous_diffuse.rgb"));
        assert!(!SSGI_PROBE_TEMPORAL_WGSL.contains("reprojected_history_alpha"));
        assert!(!SSGI_PROBE_TEMPORAL_WGSL.contains("motion_refresh"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("phase_slot != current_phase"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("let history_layer = i32(32u + phase_slot)"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("phase_sum * u.params.x"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("if (lane < PROBE_TRACE_RAYS)"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("current_integrated_shared"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("u.confidence.x < 0.5"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("mean_luminance * 5.0"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL
            .contains("u.confidence.x < 0.5 && ray_luminance > solid_angle_cap"));
        for source in [SSGI_PROBE_TRACE_HW_WGSL, WSRC_BAKE_HW_WGSL] {
            assert_eq!(source.matches("card_axis_at_hit(").count(), 1);
        }
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("concentrated for this sampling density"));
        assert!(!SSGI_PROBE_TEMPORAL_WGSL.contains("spatially_filter_current_sample"));
        assert_eq!(
            SSGI_PROBE_TEMPORAL_WGSL.matches("history_in,").count(),
            2,
            "only phase radiance and its paired world owner may load temporal texture history",
        );
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("i32(48u + phase_slot)"));
        assert!(PROBE_HELPERS_WGSL.contains("fn probe_trace_direction("));
        assert!(PROBE_HELPERS_WGSL.contains("fn probe_spatial_azimuth("));
        assert!(PROBE_HELPERS_WGSL.contains("probe_spatial_azimuth(world_pos)"));
        assert!(PROBE_HELPERS_WGSL.contains("continuous world-space rotation"));
        assert!(!PROBE_HELPERS_WGSL.contains("floor(world_pos"));
        assert!(!PROBE_HELPERS_WGSL.contains("temporal_shift"));
        assert!(PROBE_HELPERS_WGSL.contains("frame_index: f32"));
        assert!(PROBE_HELPERS_WGSL.contains("u32(frame_index) & 15u"));
        assert!(PROBE_HELPERS_WGSL.contains("temporal_phase / 16.0"));
        assert!(!PROBE_HELPERS_WGSL.contains("frame_index * 0.7548776662466927"));
        assert!(PROBE_HELPERS_WGSL.contains("cosine-weighted hemisphere"));
        assert!(PROBE_HELPERS_WGSL.contains("const PROBE_TRACE_RAYS: u32 = 8u"));
        assert!(PROBE_HELPERS_WGSL.contains("n * z + radius * (tangent * cos(phi)"));
        assert!(PROBE_HELPERS_WGSL.contains("let bitangent = cross(n, tangent)"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("diffuse.w = confidence_error"));
        assert!(SSGI_PROBE_TRACE_HW_WGSL.contains("if (lane < PROBE_TRACE_RAYS)"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("trace_refinement_requested"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("@compute @workgroup_size(8, 2, 1)"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("fn cs_refine("));
        assert!(!SSGI_PROBE_TEMPORAL_WGSL.contains("atomicAdd("));
        assert!(SSGI_PROBE_TRACE_HW_WGSL.contains("hw_gi_trace_sample"));
        assert!(PROBE_HELPERS_WGSL.contains("cosine-weighted hemisphere"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("fn cs_spatial("));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("same surface"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("sample.diffuse.rgb * weight"));
        // History is bounded by neighborhood mean ± spread, never a hard
        // min/max of one frame's binomially noisy realizations.
        assert!(!SSGI_PROBE_TEMPORAL_WGSL
            .contains("clamp(center.diffuse.rgb, current_min, current_max)"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL
            .contains("clamp(\n            center.diffuse.rgb,\n            current_mean - slack,\n            current_mean + slack,\n        )"));
        assert!(
            SSGI_PROBE_TEMPORAL_WGSL.contains("if (u.confidence.x < 0.5 && weight_sum > 0.0001)")
        );
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("abs(current_mean) * 0.02"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("let hardware_history = u.confidence.x > 0.5;"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("select(1, 2, confidence_error > 0.08)"));
        assert!(
            SSGI_PROBE_TEMPORAL_WGSL.contains("clamp(0.30 + confidence_error * 4.0, 0.30, 1.0)")
        );
        assert!(!SSGI_PROBE_TEMPORAL_WGSL.contains("vec3<f32>(0.005)"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("let reconstructed_energy_ratio = select("));
        assert!(SSGI_PROBE_TEMPORAL_WGSL
            .contains("clamp(reconstructed_luminance / history_luminance, 0.0, 4.0)"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL
            .contains("vec4<f32>(history_clamped, reconstructed_energy_ratio)"));
        assert!(!SSGI_PROBE_PLACE_WGSL.contains("previous_diffuse = probes[probe_idx].diffuse"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("maximum_plane_shift"));
        assert!(!SSGI_PROBE_TEMPORAL_WGSL.contains("robust_group_radiance"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("independent_estimator_error"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("estimator_variance"));
        // The strata feed the confidence signal only. Winsorizing the output
        // to a rank statistic was discontinuous in the hit count and carved
        // real bright bounce into camera-following patches.
        assert!(!SSGI_PROBE_TEMPORAL_WGSL.contains("robust_reference"));
        assert!(!SSGI_PROBE_TEMPORAL_WGSL.contains("robust_ceiling"));
        // Coherent card lighting fades in through the host ramp instead of
        // popping when the delayed bake handoff completes.
        assert!(SSGI_PROBE_TRACE_HW_WGSL
            .contains("let coherent_fade = clamp(u.shadow_params.z, 0.0, 1.0);"));
        assert!(SSGI_PROBE_TRACE_HW_WGSL.contains("mix(interim, pre_lit, coherent_fade)"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("mix(header.diffuse.rgb, angular_estimate"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("fn refinement_direction("));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("angular_outlier"));
        assert!(!SSGI_PROBE_TRACE_HW_WGSL.contains("fine_world_pos"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("textureStore(history_out, coord"));
        assert!(!SSGI_PROBE_TEMPORAL_WGSL.contains("hist = curr"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("w_corner * w_plane * w_normal *"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("normal_support * plane_support"));
        assert!(SSGI_PROBE_RESOLVE_WGSL
            .contains("textureLoad(radiance_tex, vec3<i32>(probe_coord, 0), 0)"));
        assert_eq!(
            SSGI_PROBE_RESOLVE_WGSL
                .matches("textureLoad(radiance_tex")
                .count(),
            1,
            "probe resolve must keep one explicit point-load site for reconstructed radiance",
        );
        assert!(!SSGI_PROBE_RESOLVE_WGSL.contains("textureSampleLevel(radiance_tex"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("fallback_count >= 2u"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("fallback_weight >= 0.25"));
        // A pixel that none of its four probes fits looks further (issue 662).
        assert_eq!(
            SSGI_PROBE_RESOLVE_WGSL
                .matches("nearest_fitting_probe(")
                .count(),
            2
        );
        let resolve = format!("{PROBE_HELPERS_WGSL}{SSGI_PROBE_RESOLVE_WGSL}");
        gpu::naga::front::wgsl::parse_str(&resolve)
            .unwrap_or_else(|error| panic!("probe resolve WGSL failed: {error:?}"));
        assert!(
            SSGI_PROBE_RESOLVE_WGSL.contains("var fallback_corner_weight = max(w_corner, 0.125)")
        );
        assert!(SSGI_PROBE_RESOLVE_WGSL
            .contains("fallback_radiance + fallback_source * fallback_corner_weight"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("fn continuous_probe_coordinate(t: f32)"));
        assert!(
            SSGI_PROBE_RESOLVE_WGSL.contains("let smooth_tx = continuous_probe_coordinate(tx);")
        );
        assert!(
            SSGI_PROBE_RESOLVE_WGSL.contains("let smooth_ty = continuous_probe_coordinate(ty);")
        );
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("fallback_corner_weight = w_corner;"));
        assert!(
            SSGI_PROBE_RESOLVE_WGSL.contains("fallback_source = sample_probe(vec2<i32>(gx, gy))")
        );
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("let broad_only = view_facing <= 0.65;"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("let blend_broad = view_facing < 0.80;"));
        assert!(!SSGI_PROBE_RESOLVE_WGSL.contains("quadratic_bspline_weight"));
        assert!(SSGI_PROBE_RESOLVE_WGSL
            .contains("let placement_jitter = probe_lattice_jitter(u32(round(u.temporal.x)))"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("u.temporal.y > 0.5"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("- 0.5 - placement_jitter.x"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("u32(round(u.temporal.x))"));
        assert!(SSGI_PROBE_RESOLVE_WGSL
            .contains("blend_broad && fallback_count >= 4u && fallback_weight >= 0.75"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("fallback_probe(probe)"));
        assert!(SSGI_PROBE_RESOLVE_WGSL
            .contains("let strict_preference = smoothstep(0.65, 0.80, view_facing);"));
        assert!(SSGI_PROBE_RESOLVE_WGSL
            .contains("probe.previous_diffuse.rgb * max(probe.previous_diffuse.w, 0.0)"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("fallback_radiance / fallback_weight"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("var resolved = accum;"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("if (u.params.w > 0.5)"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("uv.x - velocity.x"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("uv.y + velocity.y"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("u.prev_view * vec4<f32>(P_ws, 1.0)"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("abs(history_depth - expected_previous_depth)"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("let moving_current_weight = 0.015625;"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("mix(1.0, moving_current_weight, motion_amount)"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("return vec4<f32>(resolved, linear_z);"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("@compute @workgroup_size(8, 8, 1)"));
        assert!(
            SSGI_PROBE_RESOLVE_WGSL.contains("resolve_out: texture_storage_2d<rgba16float, write>")
        );
        assert!(!SSGI_PROBE_RESOLVE_WGSL.contains("@fragment"));
        assert!(!SSGI_PROBE_RESOLVE_WGSL.contains("u.params.y * 0.90"));
        assert!(SSGI_PROBE_RESOLVE_WGSL.contains("(0.08 + probe_world_spacing * 0.85) * 3.0"));
        assert!(!SSGI_PROBE_RESOLVE_WGSL.contains("let nearest_probe"));
        assert!(!SSGI_PROBE_RESOLVE_WGSL.contains("w_depth"));
        assert!(SSGI_PROBE_TEMPORAL_WGSL.contains("Layers 0..7 remain current directional samples"));

        for source in [
            format!("{PROBE_HELPERS_WGSL}{SSGI_PROBE_PLACE_WGSL}"),
            format!("{PROBE_HELPERS_WGSL}{SSGI_PROBE_TRACE_SW_WGSL}"),
            format!("{PROBE_HELPERS_WGSL}{SSGI_PROBE_TRACE_SDF_WGSL}"),
            format!("{PROBE_HELPERS_WGSL}{SSGI_PROBE_TEMPORAL_WGSL}"),
            format!("{PROBE_HELPERS_WGSL}{SSGI_PROBE_RESOLVE_WGSL}"),
            format!("{PROBE_HELPERS_WGSL}{CARD_LIGHT_WGSL}"),
        ] {
            gpu::naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("stable SSGI WGSL failed: {error:?}"));
        }
        let hardware = format!(
            "enable wgpu_ray_query;\n\
             const BLOOM_RAY_QUERY_NEEDS_PROCEED: bool = false;\n\
             {PROBE_HELPERS_WGSL}{SSGI_PROBE_TRACE_HW_WGSL}"
        );
        gpu::naga::front::wgsl::parse_str(&hardware)
            .unwrap_or_else(|error| panic!("stable hardware SSGI WGSL failed: {error:?}"));
    }

    #[test]
    fn ssr_derivative_normal_faces_the_camera() {
        gpu::naga::front::wgsl::parse_str(SSR_SHADER_WGSL)
            .unwrap_or_else(|error| panic!("SSR WGSL failed: {error:?}"));
        assert!(SSR_SHADER_WGSL.contains("let n_raw = normalize(cross(dy, dx));"));
        assert!(!SSR_SHADER_WGSL.contains("let n = normalize(cross(dx, dy));"));
        assert!(SSR_SHADER_WGSL.contains("dot(n_raw, v) >= 0.0"));
    }

    #[test]
    fn ssr_uses_stable_roughness_ownership_and_hit_provenance() {
        gpu::naga::front::wgsl::parse_str(SSR_SHADER_WGSL)
            .unwrap_or_else(|error| panic!("SSR WGSL failed: {error:?}"));
        let temporal = gpu::naga::front::wgsl::parse_str(SSR_TEMPORAL_SHADER_WGSL)
            .unwrap_or_else(|error| panic!("SSR temporal WGSL failed: {error:?}"));
        gpu::naga::valid::Validator::new(
            gpu::naga::valid::ValidationFlags::all(),
            gpu::naga::valid::Capabilities::all(),
        )
        .validate(&temporal)
        .unwrap_or_else(|error| panic!("SSR temporal WGSL validation failed: {error:?}"));

        let ownership = "1.0 - smoothstep(0.45, 0.70, roughness)";
        assert!(SSR_SHADER_WGSL.contains(ownership));
        assert!(SCENE_SHADER.contains(ownership));
        assert!(SSR_SHADER_WGSL.contains("luma / 4.0"));
        assert!(SSR_TEMPORAL_SHADER_WGSL.contains("provenance_disocclusion"));
        assert!(SSR_TEMPORAL_SHADER_WGSL.contains("current_hit == history_hit"));
        assert!(
            SSR_TEMPORAL_SHADER_WGSL.find("let depth_gradient").unwrap()
                < SSR_TEMPORAL_SHADER_WGSL.find("if (off_screen)").unwrap(),
            "fragment derivatives must stay outside divergent history control flow"
        );
    }
}
pub(in crate::renderer) mod contact_occlusion;
mod dof;
pub(super) use dof::DOF_SHADER_WGSL;
mod post;
pub(super) use post::{
    BLOOM_SHADER_WGSL, COMPOSITE_SHADER_WGSL, EXPOSURE_SHADER_WGSL, MOTION_BLUR_SHADER_WGSL,
    SCENE_COMPOSE_SHADER_WGSL, SSS_SHADER_WGSL, TONEMAP_LUT_BAKE_WGSL,
};
mod post_taa;
pub(super) use post_taa::TAA_SHADER_WGSL;
mod post_upscale;
pub(super) use post_upscale::{RCAS_SHADER_WGSL, UPSCALE_SHADER_WGSL};
