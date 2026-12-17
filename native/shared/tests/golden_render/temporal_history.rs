use super::*;
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

#[path = "ssr_quality.rs"]
mod ssr_quality;
#[path = "temporal_history_helpers.rs"]
mod temporal_history_helpers;
#[path = "temporal_history_skinned.rs"]
mod temporal_history_skinned;
pub(super) use temporal_history_helpers::{
    average_rgba, configure_taa_motion_corpus, evaluate_motion_recovery, severe_pixel_fraction,
};

#[test]
fn ssr_history_lifetime_is_independent_from_the_taa_frame_counter() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    eng.renderer.set_taa_enabled(true);

    let draw_frame = |eng: &mut EngineState| {
        let r = &mut eng.renderer;
        r.set_clear_color(13.0, 18.0, 26.0, 255.0);
        r.begin_mode_3d(4.0, 3.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.add_directional_light(-0.5, -1.0, -0.3, 1.0, 0.95, 0.9, 1.2);
        r.draw_plane(0.0, 0.0, 0.0, 10.0, 10.0, 120.0, 120.0, 125.0, 255.0);
        r.draw_sphere(0.0, 0.75, 0.0, 0.75, 220.0, 228.0, 240.0, 255.0);
    };
    let advance = |eng: &mut EngineState, frames: u32| {
        for _ in 0..frames {
            eng.begin_frame();
            draw_frame(eng);
            eng.end_frame();
        }
    };

    advance(&mut eng, 3);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"temporal_history\":{\"ssr_valid\":true"));

    eng.renderer.set_ssr_enabled(false);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"temporal_history\":{\"ssr_valid\":false"));
    advance(&mut eng, 2);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"temporal_history\":{\"ssr_valid\":false"));

    eng.renderer.set_ssr_enabled(true);
    advance(&mut eng, 1);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"temporal_history\":{\"ssr_valid\":true"));

    eng.renderer.set_ssr_strength(0.75);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"temporal_history\":{\"ssr_valid\":false"));
    advance(&mut eng, 1);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"temporal_history\":{\"ssr_valid\":true"));

    eng.renderer.set_path_tracing(1);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"temporal_history\":{\"ssr_valid\":false"));
    eng.renderer.set_path_tracing(0);
    eng.renderer.set_render_scale(0.75);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"temporal_history\":{\"ssr_valid\":false"));
}

#[test]
fn ssgi_probe_history_tracks_only_frames_that_write_it() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    eng.renderer.set_taa_enabled(false);
    let draw_frame = |eng: &mut EngineState| {
        let r = &mut eng.renderer;
        r.set_clear_color(13.0, 18.0, 26.0, 255.0);
        r.begin_mode_3d(4.0, 3.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.add_directional_light(-0.5, -1.0, -0.3, 1.0, 0.95, 0.9, 1.2);
        r.draw_plane(0.0, 0.0, 0.0, 10.0, 10.0, 120.0, 120.0, 125.0, 255.0);
        r.draw_sphere(0.0, 0.75, 0.0, 0.75, 220.0, 228.0, 240.0, 255.0);
    };
    let advance = |eng: &mut EngineState, frames: u32| {
        for _ in 0..frames {
            eng.begin_frame();
            draw_frame(eng);
            eng.end_frame();
        }
    };

    advance(&mut eng, 1);
    let paths = eng.renderer.quality_runtime_paths_json();
    assert!(paths.contains("\"ssgi_probe_valid\":true"));
    let first_probe_frame = eng.renderer.probe_frame_index;
    advance(&mut eng, 2);
    assert_eq!(
        eng.renderer.probe_frame_index,
        first_probe_frame + 2,
        "SSGI angular sampling must advance while TAA is disabled"
    );
    eng.renderer.set_taa_enabled(true);
    eng.renderer.set_taa_enabled(false);
    assert_eq!(
        eng.renderer.probe_frame_index,
        first_probe_frame + 2,
        "TAA toggles must not reset the independent SSGI sequence"
    );

    eng.renderer.set_ssgi_enabled(false);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"ssgi_probe_valid\":false,\"ssgi_probe_index\":0"));
    advance(&mut eng, 2);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"ssgi_probe_valid\":false,\"ssgi_probe_index\":0"));

    eng.renderer.set_ssgi_enabled(true);
    advance(&mut eng, 1);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"ssgi_probe_valid\":true"));

    eng.renderer.set_ssgi_intensity(0.75);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"ssgi_probe_valid\":false,\"ssgi_probe_index\":0"));
    advance(&mut eng, 1);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"ssgi_probe_valid\":true"));

    eng.renderer.set_ssgi_radius(12.0);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"ssgi_probe_valid\":false,\"ssgi_probe_index\":0"));
    eng.renderer.set_path_tracing(1);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"ssgi_probe_valid\":false,\"ssgi_probe_index\":0"));
    eng.renderer.set_path_tracing(0);
    eng.renderer.set_render_scale(0.75);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"ssgi_probe_valid\":false,\"ssgi_probe_index\":0"));
}

#[test]
fn taa_history_lifetime_is_explicit_across_toggles_and_resize() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    eng.renderer.set_taa_enabled(true);
    let draw_frame = |eng: &mut EngineState| {
        let r = &mut eng.renderer;
        r.set_clear_color(13.0, 18.0, 26.0, 255.0);
        r.begin_mode_3d(4.0, 3.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.draw_plane(0.0, 0.0, 0.0, 10.0, 10.0, 120.0, 120.0, 125.0, 255.0);
    };
    let advance = |eng: &mut EngineState, frames: u32| {
        for _ in 0..frames {
            eng.begin_frame();
            draw_frame(eng);
            eng.end_frame();
        }
    };

    advance(&mut eng, 1);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"taa_valid\":true"));

    if eng.renderer.pt_supported() {
        eng.renderer.set_path_tracing(2);
        advance(&mut eng, 1);
        assert!(eng
            .renderer
            .quality_runtime_paths_json()
            .contains("\"taa_valid\":true,\"taa_index\":1,\"taa_pt_owned\":true"));
        eng.renderer.set_path_tracing(0);
        advance(&mut eng, 1);
        assert!(eng
            .renderer
            .quality_runtime_paths_json()
            .contains("\"taa_pt_owned\":false"));
    }

    eng.renderer.set_taa_enabled(false);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"taa_valid\":false,\"taa_index\":0"));
    advance(&mut eng, 2);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"taa_valid\":false,\"taa_index\":0"));

    eng.renderer.set_taa_enabled(true);
    advance(&mut eng, 1);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"taa_valid\":true"));

    eng.renderer.set_render_scale(0.75);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"taa_valid\":false,\"taa_index\":0"));
    advance(&mut eng, 1);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"taa_valid\":true"));
}

#[test]
fn exposure_history_seeds_each_enable_epoch_without_advancing_while_off() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let draw_frame = |eng: &mut EngineState| {
        let r = &mut eng.renderer;
        r.set_clear_color(13.0, 18.0, 26.0, 255.0);
        r.begin_mode_3d(4.0, 3.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.draw_plane(0.0, 0.0, 0.0, 10.0, 10.0, 120.0, 120.0, 125.0, 255.0);
    };
    let advance = |eng: &mut EngineState, frames: u32| {
        for _ in 0..frames {
            eng.begin_frame();
            draw_frame(eng);
            eng.end_frame();
        }
    };

    eng.renderer.set_auto_exposure(true);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"exposure_valid\":false,\"exposure_index\":0"));
    advance(&mut eng, 1);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"exposure_valid\":true,\"exposure_index\":1"));

    eng.renderer.set_auto_exposure(false);
    advance(&mut eng, 2);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"exposure_valid\":false,\"exposure_index\":0"));

    eng.renderer.set_auto_exposure_rate(0.0);
    eng.renderer.set_auto_exposure(true);
    advance(&mut eng, 1);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"exposure_valid\":true,\"exposure_index\":1"));
}

#[test]
fn path_tracing_mode_transitions_reset_incompatible_history() {
    let _rt_guard = lock_rt_goldens();
    let (mut eng, _) = match try_engine_rt() {
        Ok(Some(pair)) => pair,
        Ok(None) => {
            skip_rt_golden("pt_history_lifetime", "no-non-cpu-ray-query-adapter");
            return;
        }
        Err(err) => panic!("{err}"),
    };
    build_pt_scene(&mut eng);

    eng.renderer.set_path_tracing(2);
    let _ = render(&mut eng, 1, draw_pt_static_frame);
    assert!(eng.renderer.path_tracing_sample_count() > 0);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"ray_scene_preparation\":\"ssgi+pt\""));

    eng.renderer.set_path_tracing(1);
    assert_eq!(eng.renderer.path_tracing_sample_count(), 0);
    assert!(eng
        .renderer
        .quality_runtime_paths_json()
        .contains("\"pt_samples\":0,\"pt_index\":0"));

    eng.renderer.set_path_tracing(0);
    assert_eq!(eng.renderer.path_tracing_sample_count(), 0);
}

#[test]
fn realtime_path_tracing_capture_exposes_svgf_history_without_normal_frame_resources() {
    let _rt_guard = lock_rt_goldens();
    let (mut eng, _) = match try_engine_rt() {
        Ok(Some(pair)) => pair,
        Ok(None) => {
            skip_rt_golden("pt_temporal_capture", "no-non-cpu-ray-query-adapter");
            return;
        }
        Err(err) => panic!("{err}"),
    };
    build_pt_scene(&mut eng);
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_path_tracing(2);
    r.set_path_tracing_debug_view(0);
    r.set_path_tracing_seed(0);
    r.reset_path_tracing_history(0);

    let mut frame = 0u32;
    let _ = render(&mut eng, 24, |eng| {
        draw_pt_motion_frame(eng, frame);
        frame += 1;
    });
    let samples_before_capture = eng.renderer.path_tracing_sample_count();
    assert!(
        samples_before_capture >= 8,
        "realtime PT reached only {samples_before_capture} history frames before capture"
    );
    let normal_paths = eng.renderer.quality_runtime_paths_json();
    assert!(normal_paths.contains("\"ray_scene_preparation\":\"pt\""));
    assert!(normal_paths.contains("\"pt_diagnostic_persistent_bytes\":0"));
    assert!(normal_paths.contains("\"pt_diagnostic_resources_live\":false"));

    let directory = files::temp_dir().join(format!("bloom-pt-diagnostics-{}", files::process_id()));
    let _ = files::remove_dir_all(&directory);
    eng.renderer.pending_quality_capture_dir = Some(directory.to_string_lossy().into_owned());
    eng.begin_frame();
    draw_pt_motion_frame(&mut eng, frame);
    eng.end_frame();
    assert!(
        eng.renderer.path_tracing_sample_count() > samples_before_capture,
        "qualification frame did not execute the realtime PT pass"
    );

    let reasons = files::open_image(directory.join("pt-rejection-reason.png"))
        .expect("PT capture did not emit temporal rejection reasons")
        .to_rgb8();
    let accepted = reasons
        .pixels()
        .filter(|pixel| {
            (pixel[0] < 40 && pixel[1] > 140 && pixel[2] < 60) || (pixel[0] < 40 && pixel[2] > 200)
        })
        .count();
    let motion = files::open_image(directory.join("pt-motion.png"))
        .expect("PT capture did not emit motion vectors")
        .to_rgb8();
    let reprojection = files::open_image(directory.join("pt-reprojected-uv.png"))
        .expect("PT capture did not emit reprojected UVs")
        .to_rgb8();
    let valid_reprojection = reprojection.pixels().filter(|pixel| pixel[2] > 200).count();
    let confidence = files::open_image(directory.join("pt-temporal-confidence.png"))
        .expect("PT capture did not emit temporal confidence")
        .to_rgb8();
    let accumulated = confidence
        .pixels()
        .filter(|pixel| pixel[1] > 16 && pixel[2] > 16)
        .count();
    let metrics: serde_json::Value = serde_json::from_slice(
        &files::read(directory.join("hdr-scene.metrics.json"))
            .expect("PT capture did not emit raw HDR metrics"),
    )
    .unwrap();
    let non_finite = metrics["non_finite_pixels"].as_u64().unwrap();
    let max_luminance = metrics["max_luminance"].as_f64().unwrap();
    eprintln!(
        "temporal-corpus pt-svgf accepted={accepted} valid_reprojection={valid_reprojection} \
         accumulated={accumulated} non_finite={non_finite} max_luma={max_luminance:.4} total={}",
        reasons.width() * reasons.height()
    );
    assert!(
        accepted >= 100 && valid_reprojection >= 100 && accumulated >= 100,
        "settled realtime PT exposed no accepted, reprojected, accumulated history"
    );
    assert_eq!(non_finite, 0, "realtime PT emitted non-finite HDR radiance");
    assert!(max_luminance > 0.0001, "realtime PT produced no radiance");
    assert_eq!(reasons.dimensions(), motion.dimensions());
    assert_eq!(reasons.dimensions(), reprojection.dimensions());
    assert_eq!(reasons.dimensions(), confidence.dimensions());

    let paths = eng.renderer.quality_runtime_paths_json();
    assert!(paths.contains("\"pt_diagnostic_persistent_bytes\":0"));
    assert!(paths.contains("\"pt_diagnostic_capture_passes\":1"));
    assert!(paths.contains("\"pt_diagnostic_resources_live\":false"));
    if std::env::var_os("BLOOM_KEEP_TEMPORAL_DIAGNOSTICS").is_some() {
        eprintln!("kept PT diagnostics at {directory:?}");
    } else {
        let _ = files::remove_dir_all(directory);
    }
}

#[test]
fn realtime_path_tracing_rigid_motion_bounds_trails_and_keeps_history() {
    fn transform(x: f32, angle: f32) -> [[f32; 4]; 4] {
        let (sin, cos) = angle.sin_cos();
        [
            [cos, 0.0, -sin, 0.0],
            [0.0, 1.4, 0.0, 0.0],
            [sin, 0.0, cos, 0.0],
            [x, 1.0, -0.4, 1.0],
        ]
    }

    let _rt_guard = lock_rt_goldens();
    let (mut eng, _) = match try_engine_rt() {
        Ok(Some(pair)) => pair,
        Ok(None) => {
            skip_rt_golden("pt_rigid_motion", "no-non-cpu-ray-query-adapter");
            return;
        }
        Err(err) => panic!("{err}"),
    };
    build_pt_scene(&mut eng);
    let (vertices, indices) = cube_verts(0.7, [0.95, 0.06, 0.02, 1.0]);
    let node = eng.scene.create_node();
    eng.scene.update_geometry(node, vertices, indices);
    eng.scene.set_material_pbr(node, 0.15, 0.3);
    eng.scene.set_material_color(node, 0.95, 0.06, 0.02, 1.0);
    eng.scene.set_transform(node, transform(-2.0, -0.65));

    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_path_tracing(2);
    r.set_path_tracing_debug_view(0);
    r.set_path_tracing_seed(0);
    r.reset_path_tracing_history(0);
    let _ = render(&mut eng, 24, draw_pt_static_frame);
    let old_pose = render(&mut eng, 1, draw_pt_static_frame).2;

    eng.scene.set_transform(node, transform(2.0, 0.8));
    let directory =
        files::temp_dir().join(format!("bloom-pt-rigid-motion-{}", files::process_id()));
    let _ = files::remove_dir_all(&directory);
    eng.renderer.pending_quality_capture_dir = Some(directory.to_string_lossy().into_owned());
    let mut frames = Vec::new();
    for _ in 0..24 {
        frames.push(render(&mut eng, 1, draw_pt_static_frame).2);
    }
    evaluate_motion_recovery("pt-rigid", &old_pose, &frames);

    let motion = files::open_image(directory.join("pt-motion.png"))
        .expect("moving PT capture did not emit motion vectors")
        .to_rgb8();
    let moving = motion.pixels().filter(|pixel| pixel[2] > 16).count();
    let reasons = files::open_image(directory.join("pt-rejection-reason.png"))
        .expect("moving PT capture did not emit rejection reasons")
        .to_rgb8();
    let mut motion_history = 0usize;
    let mut motion_rejected = 0usize;
    let mut motion_flip = 0usize;
    for (motion, reason) in motion.pixels().zip(reasons.pixels()) {
        if motion[2] <= 16 {
            continue;
        }
        motion_history +=
            usize::from(reason[0] < 40 && reason[1] > 40 && reason[1] < 100 && reason[2] > 220);
        motion_rejected +=
            usize::from(reason[0] > 220 && reason[1] < 40 && (reason[2] > 160 || reason[2] < 40));
        motion_flip += usize::from(reason[0] < 40 && reason[1] > 200 && reason[2] > 220);
    }
    let classified_motion = motion_history + motion_rejected + motion_flip;
    eprintln!(
        "temporal-corpus pt-rigid moving={moving} retained={motion_history} \
         rejected={motion_rejected} footprint_flip={motion_flip} total={}",
        motion.width() * motion.height()
    );
    assert!(moving >= 100, "rigid PT motion wrote no velocity coverage");
    assert!(
        motion_history >= 25,
        "overlapping rigid PT motion retained no reprojected history"
    );
    assert!(
        classified_motion * 10 >= moving * 9,
        "moving PT texels were neither retained nor explicitly rejected"
    );
    if std::env::var_os("BLOOM_KEEP_TEMPORAL_DIAGNOSTICS").is_some() {
        eprintln!("kept PT rigid-motion diagnostics at {directory:?}");
    } else {
        let _ = files::remove_dir_all(directory);
    }
}

#[test]
fn realtime_path_tracing_lighting_changes_converge_without_reset_or_lag() {
    fn evaluate_lighting(label: &str, previous: &[u8], frames: &[Vec<u8>]) {
        let stable = average_rgba(&frames[12..]);
        let change = calculate_diff_metrics(previous, &stable, W, H);
        let recovery = frames[..13]
            .iter()
            .map(|frame| calculate_diff_metrics(&stable, frame, W, H))
            .collect::<Vec<_>>();
        let stable_flicker = frames[12..]
            .iter()
            .map(|frame| calculate_diff_metrics(&stable, frame, W, H).mean_rgb)
            .sum::<f64>()
            / (frames.len() - 12) as f64;
        eprintln!(
            "temporal-corpus {label} change_mean={:.4} initial_mean={:.4} \
             frame4_mean={:.4} frame8_mean={:.4} frame12_outliers={:.4}% \
             stable_flicker={stable_flicker:.4}",
            change.mean_rgb,
            recovery[0].mean_rgb,
            recovery[4].mean_rgb,
            recovery[8].mean_rgb,
            recovery[12].outlier_pixel_fraction * 100.0,
        );
        assert!(
            change.mean_rgb >= 1.0 && change.outlier_pixel_fraction >= 0.01,
            "{label} negative control did not produce a visible lighting change"
        );
        assert!(
            recovery[8].mean_rgb <= recovery[0].mean_rgb * 0.65 + 0.25,
            "{label} retained stale lighting beyond eight frames"
        );
        assert!(
            recovery[12].outlier_pixel_fraction <= 0.02,
            "{label} retained coherent stale lighting after twelve frames"
        );
        assert!(
            stable_flicker <= 2.0,
            "{label} did not settle to a stable stochastic estimate"
        );
    }

    let _rt_guard = lock_rt_goldens();
    let (mut eng, _) = match try_engine_rt() {
        Ok(Some(pair)) => pair,
        Ok(None) => {
            skip_rt_golden("pt_lighting_change", "no-non-cpu-ray-query-adapter");
            return;
        }
        Err(err) => panic!("{err}"),
    };
    build_pt_scene(&mut eng);
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_path_tracing(2);
    r.set_path_tracing_debug_view(0);
    r.set_path_tracing_seed(0);
    r.reset_path_tracing_history(0);
    let draw = |eng: &mut EngineState, bright: bool| {
        draw_pt_static_frame(eng);
        eng.renderer.set_directional_light(
            0.5,
            1.0,
            0.3,
            255.0,
            242.25,
            229.5,
            if bright { 2.4 } else { 0.15 },
        );
    };
    let capture_state =
        |eng: &mut EngineState, bright: bool| render(eng, 1, |eng| draw(eng, bright)).2;

    let _ = render(&mut eng, 24, |eng| draw(eng, false));
    let dark = capture_state(&mut eng, false);
    let before_bright = eng.renderer.path_tracing_sample_count();
    let mut bright_frames = Vec::new();
    for _ in 0..24 {
        bright_frames.push(capture_state(&mut eng, true));
    }
    assert_eq!(
        eng.renderer.path_tracing_sample_count(),
        before_bright + 24,
        "lighting change reset realtime PT history"
    );
    evaluate_lighting("pt-light-on", &dark, &bright_frames);

    let bright = average_rgba(&bright_frames[12..]);
    let before_dark = eng.renderer.path_tracing_sample_count();
    let mut dark_frames = Vec::new();
    for _ in 0..24 {
        dark_frames.push(capture_state(&mut eng, false));
    }
    assert_eq!(
        eng.renderer.path_tracing_sample_count(),
        before_dark + 24,
        "lighting removal reset realtime PT history"
    );
    evaluate_lighting("pt-light-off", &bright, &dark_frames);
}

#[test]
fn realtime_path_tracing_resets_are_byte_exact_fresh_seeds() {
    let _rt_guard = lock_rt_goldens();
    let (mut eng, _) = match try_engine_rt() {
        Ok(Some(pair)) => pair,
        Ok(None) => {
            skip_rt_golden("pt_reset_seed", "no-non-cpu-ray-query-adapter");
            return;
        }
        Err(err) => panic!("{err}"),
    };
    build_pt_scene(&mut eng);
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_path_tracing(2);
    r.set_path_tracing_debug_view(0);
    r.set_path_tracing_seed(0);
    let draw = |eng: &mut EngineState, camera: [f32; 3]| {
        let r = &mut eng.renderer;
        r.set_clear_color(0.05, 0.07, 0.1, 1.0);
        r.begin_mode_3d(
            camera[0], camera[1], camera[2], 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0,
        );
        r.set_directional_light(0.5, 1.0, 0.3, 255.0, 242.25, 229.5, 1.2);
    };
    let capture =
        |eng: &mut EngineState, camera: [f32; 3]| render(eng, 1, |eng| draw(eng, camera)).2;
    let camera_a = [-5.5, 3.2, 5.0];
    let camera_b = [5.0, 4.0, 7.0];

    // Drain shared card/TLAS warm-up before establishing the seed oracle.
    let _ = render(&mut eng, 8, |eng| draw(eng, camera_b));
    eng.renderer.reset_temporal_history();
    let fresh_b = capture(&mut eng, camera_b);
    assert_eq!(eng.renderer.path_tracing_sample_count(), 1);

    let _ = render(&mut eng, 16, |eng| draw(eng, camera_a));
    eng.renderer.reset_temporal_history();
    let directory = files::temp_dir().join(format!("bloom-pt-reset-seed-{}", files::process_id()));
    let _ = files::remove_dir_all(&directory);
    eng.renderer.pending_quality_capture_dir = Some(directory.to_string_lossy().into_owned());
    let cut_b = capture(&mut eng, camera_b);
    let cut_metrics = calculate_diff_metrics(&fresh_b, &cut_b, W, H);
    assert_eq!(
        cut_metrics.max_diff, 0,
        "explicit PT reset retained pixels from the prior camera"
    );
    assert_eq!(eng.renderer.path_tracing_sample_count(), 1);
    let reasons = files::open_image(directory.join("pt-rejection-reason.png"))
        .expect("PT reset capture did not emit rejection reasons")
        .to_rgb8();
    let non_seed = reasons
        .pixels()
        .filter(|pixel| pixel[0].abs_diff(pixel[1]) > 2 || pixel[1].abs_diff(pixel[2]) > 2)
        .count();
    assert_eq!(
        non_seed, 0,
        "fresh PT history was not entirely classified as seed/sky"
    );

    let _ = render(&mut eng, 16, |eng| draw(eng, camera_a));
    eng.renderer.set_path_tracing(0);
    let _ = capture(&mut eng, camera_a);
    eng.renderer.set_path_tracing(2);
    let toggled_b = capture(&mut eng, camera_b);
    let toggle_metrics = calculate_diff_metrics(&fresh_b, &toggled_b, W, H);
    eprintln!(
        "temporal-corpus pt-reset cut_max={} toggle_max={} non_seed={non_seed}",
        cut_metrics.max_diff, toggle_metrics.max_diff,
    );
    assert_eq!(
        toggle_metrics.max_diff, 0,
        "PT off/on transition retained pixels from the prior ownership epoch"
    );
    assert_eq!(eng.renderer.path_tracing_sample_count(), 1);
    if std::env::var_os("BLOOM_KEEP_TEMPORAL_DIAGNOSTICS").is_some() {
        eprintln!("kept PT reset diagnostics at {directory:?}");
    } else {
        let _ = files::remove_dir_all(directory);
    }
}

#[test]
fn common_camera_cut_reset_invalidates_every_temporal_owner() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    eng.renderer.set_taa_enabled(true);
    eng.renderer.set_ssao_enabled(true);
    eng.renderer.set_ssr_enabled(true);
    eng.renderer.set_ssgi_enabled(true);
    eng.renderer.set_auto_exposure(true);

    let draw_frame = |eng: &mut EngineState, fov: f32| {
        let r = &mut eng.renderer;
        r.set_clear_color(13.0, 18.0, 26.0, 255.0);
        r.begin_mode_3d(4.0, 3.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, fov, 0.0);
        r.draw_plane(0.0, 0.0, 0.0, 10.0, 10.0, 120.0, 120.0, 125.0, 255.0);
    };
    for _ in 0..2 {
        eng.begin_frame();
        draw_frame(&mut eng, 45.0);
        eng.end_frame();
    }
    let before = eng.renderer.quality_runtime_paths_json();
    assert!(before.contains("\"ssr_valid\":true"));
    assert!(before.contains("\"ssgi_probe_valid\":true"));
    assert!(before.contains("\"taa_valid\":true"));
    assert!(before.contains("\"exposure_valid\":true"));

    eng.renderer.reset_temporal_history();
    let reset = eng.renderer.quality_runtime_paths_json();
    assert!(reset.contains("\"ssr_valid\":false"));
    assert!(reset.contains("\"ssgi_probe_valid\":false"));
    assert!(reset.contains("\"taa_valid\":false"));
    assert!(reset.contains("\"exposure_valid\":false"));
    assert!(reset.contains("\"pt_samples\":0,\"pt_index\":0"));
    assert!(reset.contains("\"ssao_frames\":0,\"ssao_index\":0"));
    assert!(reset.contains("\"camera_cut_pending\":true,\"camera_cut_active\":false"));

    eng.begin_frame();
    draw_frame(&mut eng, 70.0);
    eng.end_frame();
    let after = eng.renderer.quality_runtime_paths_json();
    assert!(after.contains("\"camera_cut_pending\":false,\"camera_cut_active\":true"));
    assert!(after.contains("\"taa_valid\":true"));
    assert!(after.contains("\"ssr_valid\":true"));
    assert!(after.contains("\"ssgi_probe_valid\":true"));
    assert!(after.contains("\"exposure_valid\":true"));
}

#[test]
fn taa_capture_emits_per_pixel_diagnostics_without_retaining_resources() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    eng.renderer.set_taa_enabled(true);
    eng.renderer.set_ssao_enabled(false);
    eng.renderer.set_ssr_enabled(false);
    eng.renderer.set_ssgi_enabled(false);
    eng.renderer.set_bloom_enabled(false);
    eng.renderer.set_shadows_enabled(false);
    let (reactive_vertices, reactive_indices) = cube_verts(0.7, [0.1, 0.8, 1.0, 0.95]);
    let reactive_node = eng.scene.create_node();
    eng.scene
        .update_geometry(reactive_node, reactive_vertices, reactive_indices);
    eng.scene.set_transform(
        reactive_node,
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.25, 0.0, 1.0],
        ],
    );
    eng.scene
        .set_material_gltf_alpha(reactive_node, MaterialAlphaMode::Blend, 0.0, false);
    eng.scene
        .set_material_color(reactive_node, 0.1, 0.8, 1.0, 0.95);
    let draw_frame = |eng: &mut EngineState, camera_x: f32| {
        let r = &mut eng.renderer;
        r.set_clear_color(13.0, 18.0, 26.0, 255.0);
        r.begin_mode_3d(
            4.0 + camera_x,
            3.0,
            6.0,
            camera_x,
            0.5,
            0.0,
            0.0,
            1.0,
            0.0,
            45.0,
            0.0,
        );
        r.draw_plane(0.0, 0.0, 0.0, 10.0, 10.0, 120.0, 120.0, 125.0, 255.0);
        r.draw_sphere(0.0, 0.75, 0.0, 0.75, 220.0, 228.0, 240.0, 255.0);
    };
    for _ in 0..6 {
        eng.begin_frame();
        draw_frame(&mut eng, 0.0);
        eng.end_frame();
    }

    let directory =
        files::temp_dir().join(format!("bloom-taa-diagnostics-{}", files::process_id()));
    let _ = files::remove_dir_all(&directory);
    eng.renderer.pending_quality_capture_dir = Some(directory.to_string_lossy().into_owned());
    eng.begin_frame();
    draw_frame(&mut eng, 0.25);
    eng.end_frame();

    for name in [
        "taa-rejection-reason",
        "taa-motion",
        "taa-reprojected-uv",
        "taa-temporal-confidence",
        "taa-reactive-history",
        "taa-history-policy",
        "taa-reconstruction-footprint",
        "taa-detail-lock",
    ] {
        let path = directory.join(format!("{name}.png"));
        let bytes = files::read(&path)
            .unwrap_or_else(|error| panic!("missing diagnostic {path:?}: {error}"));
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(
            bytes.len() > 64,
            "diagnostic {path:?} is unexpectedly empty"
        );
        if name == "taa-rejection-reason" {
            let pixels = files::open_image(&path).unwrap().to_rgb8();
            let first = pixels.get_pixel(0, 0);
            assert!(
                pixels.pixels().any(|pixel| pixel != first),
                "rejection map must distinguish at least two per-pixel outcomes"
            );
            let palette = [
                [64u8, 64, 64],
                [255, 13, 5],
                [0, 230, 255],
                [255, 0, 204],
                [255, 191, 0],
                [13, 64, 255],
                [13, 166, 26],
            ];
            let mut counts = [0usize; 7];
            for pixel in pixels.pixels() {
                let nearest = palette
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, color)| {
                        (0..3)
                            .map(|channel| {
                                let delta = i32::from(pixel[channel]) - i32::from(color[channel]);
                                delta * delta
                            })
                            .sum::<i32>()
                    })
                    .unwrap()
                    .0;
                counts[nearest] += 1;
            }
            let pixel_count = u64::from(pixels.width()) * u64::from(pixels.height());
            let non_accepted = 1.0 - counts[6] as f64 / pixel_count as f64;
            eprintln!(
                "temporal-corpus rejection_ratio={:.4}% reasons={counts:?}",
                non_accepted * 100.0
            );
            assert!(
                counts[1] > 0,
                "motion capture must expose off-screen history"
            );
            assert!(
                counts[2] > 0,
                "transparent coverage must appear as a reactive rejection"
            );
            assert!(
                counts[4] > 0,
                "motion capture must exercise history clamping"
            );
        } else if name == "taa-temporal-confidence" {
            let pixels = files::open_image(&path).unwrap().to_rgb8();
            let growing = pixels
                .pixels()
                .filter(|pixel| pixel[1] > pixel[0].saturating_add(2))
                .count();
            let reset = pixels
                .pixels()
                .filter(|pixel| pixel[0] > 2 && pixel[1].saturating_add(2) < pixel[0])
                .count();
            let retaining = pixels.pixels().filter(|pixel| pixel[2] > 2).count();
            eprintln!(
                "temporal-corpus confidence_growing={growing} confidence_reset={reset} \
                 retaining_history={retaining}"
            );
            assert!(
                growing > 0,
                "compatible pixels must grow persistent confidence"
            );
            assert!(
                reset > 0,
                "rejected pixels must reset persistent confidence"
            );
            assert!(
                retaining > 0,
                "accepted pixels must retain temporal history"
            );
        } else if name == "taa-reactive-history" {
            let pixels = files::open_image(&path).unwrap().to_rgb8();
            let current = pixels.pixels().filter(|pixel| pixel[0] > 8).count();
            let history = pixels.pixels().filter(|pixel| pixel[1] > 8).count();
            let union = pixels.pixels().filter(|pixel| pixel[2] > 8).count();
            eprintln!(
                "temporal-corpus reactive_current={current} reactive_history={history} \
                 reactive_union={union}"
            );
            assert!(
                current > 0 && history > 0 && union >= current.max(history),
                "reactive diagnostics must expose current, history, and union coverage"
            );
        } else if name == "taa-history-policy" {
            let pixels = files::open_image(&path).unwrap().to_rgb8();
            let clamped = pixels.pixels().filter(|pixel| pixel[0] > 2).count();
            let current_weighted = pixels.pixels().filter(|pixel| pixel[1] > 2).count();
            let rejected = pixels.pixels().filter(|pixel| pixel[2] > 2).count();
            let minimum_current_weight = pixels.pixels().map(|pixel| pixel[1]).min().unwrap();
            let maximum_current_weight = pixels.pixels().map(|pixel| pixel[1]).max().unwrap();
            eprintln!(
                "temporal-corpus history_clamped={clamped} \
                 history_current_weighted={current_weighted} history_rejected={rejected} \
                 current_weight_range={minimum_current_weight}..={maximum_current_weight}"
            );
            assert!(
                clamped > 0
                    && current_weighted > 0
                    && rejected > 0
                    && minimum_current_weight < maximum_current_weight,
                "history-policy diagnostics must expose clamp, blend, and rejection decisions"
            );
        } else if name == "taa-reconstruction-footprint" {
            let pixels = files::open_image(&path).unwrap().to_rgb8();
            let reconstructed = pixels.pixels().filter(|pixel| pixel[0] > 2).count();
            let varying = pixels.pixels().filter(|pixel| pixel[1] > 2).count();
            let rectified = pixels.pixels().filter(|pixel| pixel[2] > 2).count();
            let reconstructed_rectified = pixels
                .pixels()
                .filter(|pixel| pixel[0] > 2 && pixel[2] > 2)
                .count();
            eprintln!(
                "temporal-corpus footprint_reconstructed={reconstructed} \
                 footprint_varying={varying} footprint_rectified={rectified} \
                 footprint_reconstructed_rectified={reconstructed_rectified}"
            );
            assert!(
                reconstructed > 0 && varying > 0 && rectified > 0 && reconstructed_rectified > 0,
                "reconstruction-footprint diagnostics must expose source residual, \
                 local variance, rectification pressure, and their actionable overlap"
            );
        } else if name == "taa-detail-lock" {
            let pixels = files::open_image(&path).unwrap().to_rgb8();
            let current_locks = pixels.pixels().filter(|pixel| pixel[0] > 127).count();
            let incoming_locks = pixels.pixels().filter(|pixel| pixel[1] > 127).count();
            let outgoing_locks = pixels.pixels().filter(|pixel| pixel[2] > 127).count();
            let invented_locks = pixels
                .pixels()
                .filter(|pixel| pixel[2] > pixel[0].max(pixel[1]).saturating_add(2))
                .count();
            eprintln!(
                "temporal-corpus detail_lock_current={current_locks} incoming={incoming_locks} \
                 outgoing={outgoing_locks} invented={invented_locks}"
            );
            assert!(
                invented_locks == 0,
                "detail-lock diagnostics must not create outgoing persistence \
                 without a current or reprojected source"
            );
        }
    }
    assert!(eng.renderer.pending_quality_capture_dir.is_none());
    let paths = eng.renderer.quality_runtime_paths_json();
    assert!(paths.contains("\"diagnostic_persistent_bytes\":0"));
    assert!(paths.contains("\"diagnostic_capture_passes\":1"));
    assert!(paths.contains("\"diagnostic_resources_live\":false"));
    if std::env::var_os("BLOOM_KEEP_TEMPORAL_DIAGNOSTICS").is_some() {
        eprintln!("kept TAA diagnostics at {directory:?}");
    } else {
        let _ = files::remove_dir_all(directory);
    }
}

#[test]
fn camera_motion_sequence_bounds_ghosting_flicker_and_cut_residue() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    configure_taa_motion_corpus(&mut eng.renderer);

    let draw_pose = |eng: &mut EngineState, angle: f32, fov: f32| {
        let radius = 7.2;
        let r = &mut eng.renderer;
        r.set_clear_color(8.0, 10.0, 18.0, 255.0);
        r.begin_mode_3d(
            angle.sin() * radius,
            2.6,
            angle.cos() * radius,
            0.0,
            0.7,
            0.0,
            0.0,
            1.0,
            0.0,
            fov,
            0.0,
        );
        r.add_directional_light(-0.4, -1.0, -0.2, 1.0, 0.95, 0.88, 2.0);
        r.add_point_light(0.0, 2.5, -1.5, 8.0, 1.0, 0.15, 0.05, 7.0);
        r.draw_plane(0.0, 0.0, 0.0, 14.0, 14.0, 35.0, 42.0, 55.0, 255.0);
        r.draw_cube(-1.5, 0.9, 0.2, 1.8, 1.8, 1.8, 240.0, 42.0, 35.0, 255.0);
        r.draw_cube(1.2, 1.5, -1.2, 1.2, 3.0, 1.2, 25.0, 210.0, 245.0, 255.0);
        r.draw_sphere(0.3, 0.8, 1.5, 0.8, 245.0, 220.0, 35.0, 255.0);
    };
    let advance = |eng: &mut EngineState, frames: u32, angle: f32, fov: f32| {
        for _ in 0..frames {
            eng.begin_frame();
            draw_pose(eng, angle, fov);
            eng.end_frame();
        }
    };
    let capture = |eng: &mut EngineState, angle: f32, fov: f32| {
        render(eng, 1, |eng| draw_pose(eng, angle, fov)).2
    };

    let old_angle = -0.55;
    let new_angle = 0.65;
    eng.renderer.reset_temporal_history();
    let fresh_new_pose = capture(&mut eng, new_angle, 58.0);
    advance(&mut eng, 8, old_angle, 42.0);
    eng.renderer.reset_temporal_history();
    let cut_new_pose = capture(&mut eng, new_angle, 58.0);
    let cut_metrics = calculate_diff_metrics(&fresh_new_pose, &cut_new_pose, W, H);
    assert_eq!(
        cut_metrics.max_diff, 0,
        "an explicit camera cut retained pixels from the prior camera"
    );

    // A projection-only jump is currently remapped through the common motion
    // vectors rather than automatically invalidated. Compare it with a fresh
    // history epoch at the same Halton phases before approving that policy.
    eng.renderer.reset_temporal_history();
    let mut fresh_fov = Vec::new();
    for _ in 0..8 {
        fresh_fov.push(capture(&mut eng, 0.0, 70.0));
    }
    eng.renderer.reset_temporal_history();
    advance(&mut eng, 16, 0.0, 42.0);
    let mut stepped_fov = Vec::new();
    for _ in 0..8 {
        stepped_fov.push(capture(&mut eng, 0.0, 70.0));
    }
    let fov_step_metrics = fresh_fov
        .iter()
        .zip(&stepped_fov)
        .map(|(fresh, stepped)| calculate_diff_metrics(fresh, stepped, W, H))
        .collect::<Vec<_>>();
    for (frame, metrics) in fov_step_metrics.iter().enumerate() {
        eprintln!(
            "temporal-corpus fov-step frame={frame} mean_rgb={:.4} outliers={:.4}% \
             max={} ssim={:.6}",
            metrics.mean_rgb,
            metrics.outlier_pixel_fraction * 100.0,
            metrics.max_diff,
            metrics.ssim,
        );
    }
    assert!(
        fov_step_metrics.iter().all(|metrics| {
            metrics.mean_rgb <= 0.35
                && metrics.outlier_pixel_fraction <= 0.01
                && metrics.ssim >= 0.992
        }),
        "FOV reprojection diverged materially from a fresh matched history epoch"
    );
    let fov_recovered = &fov_step_metrics[7];
    assert!(
        fov_recovered.mean_rgb <= 0.15 && fov_recovered.outlier_pixel_fraction <= 0.002,
        "FOV reprojection did not converge to fresh output within eight frames: \
         {fov_recovered:?}"
    );

    eng.renderer.reset_temporal_history();
    advance(&mut eng, 8, old_angle, 42.0);
    let mut fast_rotation = Vec::new();
    for _ in 0..24 {
        fast_rotation.push(capture(&mut eng, new_angle, 42.0));
    }
    let stable_reference = average_rgba(&fast_rotation[8..]);
    let convergence = fast_rotation[..8]
        .iter()
        .map(|frame| calculate_diff_metrics(&stable_reference, frame, W, H))
        .collect::<Vec<_>>();
    let severe_trails = fast_rotation[..8]
        .iter()
        .map(|frame| severe_pixel_fraction(&stable_reference, frame))
        .collect::<Vec<_>>();
    for (index, metrics) in convergence.iter().enumerate() {
        eprintln!(
            "temporal-corpus fast-rotation frame={index} mean_rgb={:.4} \
             outliers={:.4}% severe_trail={:.4}% ssim={:.6}",
            metrics.mean_rgb,
            metrics.outlier_pixel_fraction * 100.0,
            severe_trails[index] * 100.0,
            metrics.ssim,
        );
    }
    assert!(
        convergence[4].mean_rgb <= convergence[0].mean_rgb * 0.6 + 0.25,
        "fast-rotation history did not converge within four recovery frames"
    );
    assert!(
        convergence[4].outlier_pixel_fraction <= 0.02,
        "fast-rotation ghost trail exceeded 2% of pixels after four frames"
    );
    let ghost_trail_frames = severe_trails
        .iter()
        .enumerate()
        .find(|(index, _)| {
            severe_trails[*index..]
                .iter()
                .all(|fraction| *fraction <= 0.005)
        })
        .map(|(index, _)| index)
        .unwrap_or(severe_trails.len());
    eprintln!("temporal-corpus ghost_trail_frames={ghost_trail_frames}");
    assert!(
        ghost_trail_frames <= 4,
        "severe fast-rotation trail persisted beyond four frames"
    );
    let stable_metrics = fast_rotation[8..]
        .iter()
        .map(|frame| calculate_diff_metrics(&stable_reference, frame, W, H))
        .collect::<Vec<_>>();
    let stable_mean = stable_metrics
        .iter()
        .map(|metrics| metrics.mean_rgb)
        .sum::<f64>()
        / stable_metrics.len() as f64;
    eprintln!("temporal-corpus stable-reference mean_flicker={stable_mean:.4}");
    assert!(
        stable_mean <= 2.0,
        "settled TAA jitter cycle did not converge to a stable estimate"
    );

    eng.renderer.reset_temporal_history();
    advance(&mut eng, 8, 0.0, 50.0);
    let mut slow_pan = Vec::new();
    for frame in 0..8 {
        slow_pan.push(capture(&mut eng, frame as f32 * 0.0025, 50.0));
    }
    let slow_deltas = slow_pan
        .windows(2)
        .map(|pair| calculate_diff_metrics(&pair[0], &pair[1], W, H))
        .collect::<Vec<_>>();
    let mean_flicker = slow_deltas
        .iter()
        .map(|metrics| metrics.mean_rgb)
        .sum::<f64>()
        / slow_deltas.len() as f64;
    let max_outliers = slow_deltas
        .iter()
        .map(|metrics| metrics.outlier_pixel_fraction)
        .fold(0.0f64, f64::max);
    eprintln!(
        "temporal-corpus slow-pan mean_flicker={mean_flicker:.4} \
         max_outliers={:.4}%",
        max_outliers * 100.0,
    );
    assert!(
        mean_flicker <= 4.0,
        "slow-pan temporal flicker is unbounded"
    );
    assert!(
        max_outliers <= 0.03,
        "slow-pan coherent flicker exceeded 3% of pixels"
    );
}

#[test]
fn fractional_fast_orbit_tracks_native_motion_and_fresh_recovery() {
    const TRANSITION_FRAMES: usize = 4;
    const RECOVERY_FRAMES: usize = 8;
    const SETTLE_FRAMES: u32 = 16;
    const OLD_ANGLE: f32 = -0.55;
    const NEW_ANGLE: f32 = 0.65;

    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    configure_taa_motion_corpus(&mut eng.renderer);

    let draw_pose = |eng: &mut EngineState, angle: f32| {
        let radius = 7.2;
        let r = &mut eng.renderer;
        r.set_clear_color(8.0, 10.0, 18.0, 255.0);
        r.begin_mode_3d(
            angle.sin() * radius,
            2.6,
            angle.cos() * radius,
            0.0,
            0.7,
            0.0,
            0.0,
            1.0,
            0.0,
            48.0,
            0.0,
        );
        r.set_ambient_light(150.0, 165.0, 190.0, 0.25);
        r.add_directional_light(-0.4, -1.0, -0.2, 1.0, 0.95, 0.88, 2.0);
        r.add_point_light(0.0, 2.5, -1.5, 8.0, 1.0, 0.15, 0.05, 7.0);
        r.draw_grid(72, 0.16);
        for column in -16..=16 {
            let bright = column & 1 == 0;
            r.draw_cube(
                f64::from(column) * 0.20,
                0.65,
                -0.55 + f64::from(column & 3) * 0.11,
                0.07,
                1.30,
                0.07,
                if bright { 238.0 } else { 28.0 },
                if bright { 220.0 } else { 62.0 },
                if bright { 188.0 } else { 96.0 },
                255.0,
            );
        }
        r.draw_cube(-1.5, 0.9, 0.2, 1.8, 1.8, 1.8, 240.0, 42.0, 35.0, 255.0);
        r.draw_cube(1.2, 1.5, -1.2, 1.2, 3.0, 1.2, 25.0, 210.0, 245.0, 255.0);
        r.draw_sphere(0.3, 0.8, 1.5, 0.8, 245.0, 220.0, 35.0, 255.0);
    };
    let settle = |eng: &mut EngineState, angle: f32| {
        for _ in 0..SETTLE_FRAMES {
            eng.begin_frame();
            draw_pose(eng, angle);
            eng.end_frame();
        }
    };
    let capture = |eng: &mut EngineState, angle: f32| render(eng, 1, |eng| draw_pose(eng, angle)).2;
    let poses = (0..TRANSITION_FRAMES + RECOVERY_FRAMES)
        .map(|frame| {
            if frame < TRANSITION_FRAMES {
                let t = (frame + 1) as f32 / TRANSITION_FRAMES as f32;
                OLD_ANGLE + (NEW_ANGLE - OLD_ANGLE) * t
            } else {
                NEW_ANGLE
            }
        })
        .collect::<Vec<_>>();
    let mut capture_path = |render_scale: f32| {
        eng.renderer.set_render_scale(render_scale);
        eng.renderer.reset_temporal_history();
        settle(&mut eng, OLD_ANGLE);
        poses
            .iter()
            .map(|angle| capture(&mut eng, *angle))
            .collect::<Vec<_>>()
    };
    let native = capture_path(1.0);
    let fractional = capture_path(0.75);
    drop(capture_path);

    eng.renderer.set_render_scale(0.75);
    eng.renderer.reset_temporal_history();
    let fresh_endpoint = (0..TRANSITION_FRAMES + RECOVERY_FRAMES)
        .map(|_| capture(&mut eng, NEW_ANGLE))
        .collect::<Vec<_>>();

    let native_metrics = native
        .iter()
        .zip(&fractional)
        .map(|(native, fractional)| calculate_diff_metrics(native, fractional, W, H))
        .collect::<Vec<_>>();
    let recovery_metrics = fresh_endpoint[TRANSITION_FRAMES..]
        .iter()
        .zip(&fractional[TRANSITION_FRAMES..])
        .map(|(fresh, recovered)| calculate_diff_metrics(fresh, recovered, W, H))
        .collect::<Vec<_>>();
    let derivative_error = native
        .windows(2)
        .zip(fractional.windows(2))
        .map(|(native, fractional)| {
            let mut error = 0u64;
            let mut samples = 0u64;
            for (((native_previous, native_current), fractional_previous), fractional_current) in
                native[0]
                    .chunks_exact(4)
                    .zip(native[1].chunks_exact(4))
                    .zip(fractional[0].chunks_exact(4))
                    .zip(fractional[1].chunks_exact(4))
            {
                for channel in 0..3 {
                    let native_delta =
                        i16::from(native_current[channel]) - i16::from(native_previous[channel]);
                    let fractional_delta = i16::from(fractional_current[channel])
                        - i16::from(fractional_previous[channel]);
                    error += u64::from(native_delta.abs_diff(fractional_delta));
                    samples += 1;
                }
            }
            error as f64 / samples as f64
        })
        .sum::<f64>()
        / (native.len() - 1) as f64;
    let mean_rgb = native_metrics
        .iter()
        .map(|metrics| metrics.mean_rgb)
        .sum::<f64>()
        / native_metrics.len() as f64;
    let minimum_ssim = native_metrics
        .iter()
        .map(|metrics| metrics.ssim)
        .fold(1.0f64, f64::min);
    let maximum_mean_rgb = native_metrics
        .iter()
        .map(|metrics| metrics.mean_rgb)
        .fold(0.0f64, f64::max);
    let recovery_mean_rgb = recovery_metrics
        .iter()
        .map(|metrics| metrics.mean_rgb)
        .sum::<f64>()
        / recovery_metrics.len() as f64;
    let recovery_maximum_outliers = recovery_metrics
        .iter()
        .map(|metrics| metrics.outlier_pixel_fraction)
        .fold(0.0f64, f64::max);
    let movement = calculate_diff_metrics(&native[0], &native[TRANSITION_FRAMES - 1], W, H);
    let world_translation = 2.0 * 7.2 * f64::from((NEW_ANGLE - OLD_ANGLE) * 0.5).sin();
    eprintln!(
        "temporal-corpus fractional-fast-orbit translation_m={world_translation:.6} \
         movement_rgb={:.6} movement_outliers={:.4}% \
         native_mean_rgb={mean_rgb:.6} native_max_rgb={maximum_mean_rgb:.6} \
         native_min_ssim={minimum_ssim:.6} derivative_error={derivative_error:.6} \
         recovery_mean_rgb={recovery_mean_rgb:.6} recovery_max_outliers={:.4}% \
         native_frames={native_metrics:?} recovery_frames={recovery_metrics:?}",
        movement.mean_rgb,
        movement.outlier_pixel_fraction * 100.0,
        recovery_maximum_outliers * 100.0,
    );

    assert!(
        world_translation >= 6.0,
        "fast-orbit corpus did not cover the required six-metre translation"
    );
    assert!(
        movement.mean_rgb >= 5.0 && movement.outlier_pixel_fraction >= 0.05,
        "fast-orbit negative control did not produce a material camera transition: {movement:?}"
    );
    // Reference fidelity and temporal derivative are independent: stale
    // history can look stable while lagging the moving native image, so a
    // lower derivative error cannot compensate for worse RGB/SSIM.
    assert!(
        mean_rgb <= 1.12 && maximum_mean_rgb <= 1.34 && minimum_ssim >= 0.962,
        "fractional fast orbit diverged from matched native TAA: \
         mean_rgb={mean_rgb:.6}, maximum_mean_rgb={maximum_mean_rgb:.6}, \
         minimum_ssim={minimum_ssim:.6}"
    );
    assert!(
        derivative_error <= 1.16,
        "fractional fast orbit added excessive motion-derivative error: \
         {derivative_error:.6}"
    );
    let final_recovery = recovery_metrics.last().unwrap();
    assert!(
        recovery_mean_rgb <= 0.20 && recovery_maximum_outliers <= 0.006,
        "fast orbit retained excessive path-dependent history during recovery: \
         mean_rgb={recovery_mean_rgb:.6}, maximum_outliers={recovery_maximum_outliers:.6}"
    );
    assert!(
        final_recovery.mean_rgb <= 0.11
            && final_recovery.ssim >= 0.9994
            && final_recovery.mean_rgb <= recovery_metrics[0].mean_rgb * 0.25,
        "fast orbit did not converge to its phase-matched fresh epoch within eight frames: \
         initial={:?}, final={final_recovery:?}",
        recovery_metrics[0],
    );
}

#[test]
fn settled_static_taa_bounds_complete_jitter_cycle_flicker() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    configure_taa_motion_corpus(&mut eng.renderer);

    // A single stable receiver isolates texture-phase shimmer from geometry
    // rejection. Its deliberately unfiltered, near-pixel-frequency checker
    // makes every Halton phase observable without changing depth or velocity.
    let mut checker = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64 {
        for x in 0..64 {
            let value = if (x + y) & 1 == 0 { 245 } else { 8 };
            checker.extend_from_slice(&[value, value, value, 255]);
        }
    }
    let texture = eng.renderer.register_texture_no_mips(64, 64, &checker);
    let vertices = [
        ([-3.0, -1.7, 0.0], [0.0, 2.0]),
        ([3.0, -1.7, 0.0], [4.0, 2.0]),
        ([3.0, 1.7, 0.0], [4.0, 0.0]),
        ([-3.0, 1.7, 0.0], [0.0, 0.0]),
    ]
    .into_iter()
    .map(|(position, uv)| Vertex3D {
        position,
        normal: [0.0, 0.0, 1.0],
        color: [1.0; 4],
        uv,
        joints: [0.0; 4],
        weights: [0.0; 4],
        tangent: [1.0, 0.0, 0.0, 1.0],
    })
    .collect();
    let receiver = eng.scene.create_node();
    eng.scene
        .update_geometry(receiver, vertices, vec![0, 1, 2, 0, 2, 3]);
    eng.scene.set_material_texture(receiver, texture);
    eng.scene.set_material_pbr(receiver, 1.0, 0.0);

    // A settled TAA history should integrate the complete finite phase cycle
    // instead of continuing to expose the current phase at the authored
    // native-resolution blend weight.
    let draw_frame = |eng: &mut EngineState| {
        let r = &mut eng.renderer;
        r.set_clear_color(4.0, 5.0, 8.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 5.2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 42.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 1.0);
    };

    // The checker's contrast on the receiver in a settled frame: the mean of its brighter half less
    // that of its darker half, in 8-bit codes (green). The fractional bounds are per unit of it, so
    // a change of shading that makes the checker crisper or flatter does not read as more or less
    // phase flicker (a fix to the environment's multi-scatter term raised it 3.05 % and the
    // adjacent change 3.01 %: the history behaved the same).
    let contrast_of = |frame: &[u8]| {
        let mut values: Vec<f64> = frame
            .chunks_exact(4)
            .enumerate()
            .filter(|(i, _)| {
                let (x, y) = (*i as u32 % W, *i as u32 / W);
                x > W / 4 && x < W * 3 / 4 && y > H / 4 && y < H * 3 / 4
            })
            .map(|(_, pixel)| f64::from(pixel[1]))
            .collect();
        values.sort_by(f64::total_cmp);
        let half = values.len() / 2;
        values[half..].iter().sum::<f64>() / (values.len() - half) as f64
            - values[..half].iter().sum::<f64>() / half as f64
    };
    // What one settled run measures: adjacent change, mean range, the share of channels whose range
    // passes `threshold` codes (scaled by the contrast), and the contrast. `broken`: the history is
    // dropped every fourth frame, the negative control.
    let measure = |eng: &mut EngineState, render_scale: f32, broken: bool, per_contrast: bool| {
        eng.renderer.set_render_scale(render_scale);
        eng.renderer.reset_temporal_history();
        for _ in 0..32 {
            eng.begin_frame();
            draw_frame(eng);
            eng.end_frame();
        }
        let frames = (0..32)
            .map(|frame| {
                // (Dropping it starts the jitter cycle again too, so it is dropped every fourth
                // frame: each frame then has a history of three frames at most.)
                if broken && frame % 4 == 0 {
                    eng.renderer.reset_temporal_history();
                }
                render(eng, 1, |eng| draw_frame(eng)).2
            })
            .collect::<Vec<_>>();
        let contrast = contrast_of(&frames[0]);
        let threshold = if per_contrast {
            8.0 * contrast / SETTLED_CHECKER_CONTRAST
        } else {
            8.0
        };
        let adjacent_mean = frames
            .windows(2)
            .map(|pair| calculate_diff_metrics(&pair[0], &pair[1], W, H).mean_rgb)
            .sum::<f64>()
            / (frames.len() - 1) as f64;
        let mut range_sum = 0u64;
        // Ranges are whole codes: the share over a threshold between two of them is interpolated,
        // so it follows the contrast smoothly (at the contrast the limits were set at, it is the
        // share over 8).
        let below = threshold.floor();
        let part = threshold - below;
        let mut over = [0usize; 2];
        let channel_count = (W * H * 3) as usize;
        for channel in 0..channel_count {
            let pixel = channel / 3;
            let component = channel % 3;
            let offset = pixel * 4 + component;
            let minimum = frames.iter().map(|frame| frame[offset]).min().unwrap();
            let maximum = frames.iter().map(|frame| frame[offset]).max().unwrap();
            let range = maximum - minimum;
            range_sum += u64::from(range);
            over[0] += usize::from(f64::from(range) > below);
            over[1] += usize::from(f64::from(range) > below + 1.0);
        }
        let share = over.map(|n| n as f64 / channel_count as f64);
        (
            adjacent_mean,
            range_sum as f64 / channel_count as f64,
            (1.0 - part) * share[0] + part * share[1],
            contrast,
            share,
            below,
        )
    };

    for (label, render_scale) in [("native", 1.0), ("fractional", 0.75)] {
        let fractional = render_scale < 1.0;
        let (adjacent_mean, mean_range, range_outlier_fraction, contrast, share, below) =
            measure(&mut eng, render_scale, false, fractional);
        eprintln!(
            "temporal-corpus complete-jitter-cycle scale={label} \
             adjacent_mean={adjacent_mean:.4} mean_range={mean_range:.4} \
             range_outliers={:.4}% (over {below}: {:.4}%, over {}: {:.4}%) \
             checker_contrast={contrast:.2}",
            range_outlier_fraction * 100.0,
            share[0] * 100.0,
            below + 1.0,
            share[1] * 100.0,
        );
        if label == "fractional" {
            if let Some(root) = std::env::var_os("BLOOM_KEEP_TAA_CHECKER_DIAGNOSTIC") {
                let directory = PathBuf::from(root);
                for phase in 0..16 {
                    let phase_directory = directory.join(format!("phase-{phase:02}"));
                    eng.renderer.pending_quality_capture_dir =
                        Some(phase_directory.to_string_lossy().into_owned());
                    eng.begin_frame();
                    draw_frame(&mut eng);
                    eng.end_frame();
                }
                eprintln!("kept fractional checker diagnostics at {directory:?}");
            }
        }
        if !fractional {
            // The former perpetual 0.10 current-frame weight measures 1.3058
            // mean adjacent change, 4.1401 range, and 4.186% range outliers.
            assert!(
                adjacent_mean <= 0.65,
                "settled native TAA exposed too much current jitter phase: \
                 {adjacent_mean:.4}"
            );
            assert!(
                mean_range <= 2.5 && range_outlier_fraction <= 0.015,
                "settled native TAA retained a visible phase-cycle range: \
                 mean={mean_range:.4}, outliers={:.4}%",
                range_outlier_fraction * 100.0,
            );
        } else {
            // Fractional reconstruction sees a deliberately unfiltered
            // checker above its input Nyquist limit. Bound regressions against
            // the alpha-weighted detail-update baseline (adjacent 2.1950,
            // range 9.3381, outliers 54.049% at a checker contrast of 14.76)
            // instead of forcing it into the native envelope or hiding
            // instability with a broad history lock: the limits 2.25, 9.60 and
            // 56 % taken per unit of that contrast.
            assert!(
                contrast >= 10.0,
                "the checker is too flat to measure flicker on: contrast {contrast:.2}"
            );
            let within = |adjacent: f64, range: f64, outliers: f64, contrast: f64| {
                adjacent / contrast <= 2.25 / SETTLED_CHECKER_CONTRAST
                    && range / contrast <= 9.60 / SETTLED_CHECKER_CONTRAST
                    && outliers <= 0.56
            };
            assert!(
                within(adjacent_mean, mean_range, range_outlier_fraction, contrast),
                "settled fractional TAA amplified the complete phase cycle: \
                 adjacent={adjacent_mean:.4}, range={mean_range:.4}, \
                 outliers={:.4}%, contrast={contrast:.2}",
                range_outlier_fraction * 100.0,
            );
            // The negative control: with the history dropped every fourth frame
            // the same measure must fail.
            // Its contrast is far above the settled one (27 against 15): right after a drop the
            // frame is one jitter phase of the unfiltered checker, nothing averaged in yet. It
            // divides the measure down, and the control still fails by three times on adjacent.
            let (adjacent, range, outliers, contrast, _, _) =
                measure(&mut eng, render_scale, true, true);
            eprintln!(
                "temporal-corpus complete-jitter-cycle history dropped: adjacent_mean={adjacent:.4} \
                 mean_range={range:.4} range_outliers={:.4}% checker_contrast={contrast:.2}",
                outliers * 100.0
            );
            assert!(
                !within(adjacent, range, outliers, contrast),
                "the measure did not catch a history dropped every fourth frame"
            );
        }
    }
}

/// The settled fractional checker's contrast (8-bit codes) when its flicker limits were set.
const SETTLED_CHECKER_CONTRAST: f64 = 14.76;

#[test]
fn retained_rigid_and_reactive_motion_sequences_bound_trails() {
    fn transform(x: f32, angle: f32) -> [[f32; 4]; 4] {
        let (sin, cos) = angle.sin_cos();
        [
            [cos, 0.0, -sin, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [sin, 0.0, cos, 0.0],
            [x, 1.0, 0.0, 1.0],
        ]
    }
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    configure_taa_motion_corpus(&mut eng.renderer);
    eng.renderer.set_transparency_composition_mode(0);

    let (vertices, indices) = cube_verts(0.9, [0.95, 0.08, 0.04, 1.0]);
    let node = eng.scene.create_node();
    eng.scene.update_geometry(node, vertices, indices);
    eng.scene.set_material_pbr(node, 0.2, 0.35);
    eng.scene.set_material_color(node, 0.95, 0.08, 0.04, 1.0);

    let draw_scene = |eng: &mut EngineState| {
        let r = &mut eng.renderer;
        r.set_clear_color(7.0, 10.0, 20.0, 255.0);
        r.begin_mode_3d(0.0, 2.2, 6.5, 0.0, 0.8, 0.0, 0.0, 1.0, 0.0, 48.0, 0.0);
        r.add_directional_light(-0.4, -1.0, -0.25, 1.0, 0.95, 0.88, 2.2);
        r.draw_plane(0.0, 0.0, 0.0, 12.0, 12.0, 30.0, 38.0, 52.0, 255.0);
        r.draw_cube(0.0, 1.1, -1.8, 5.0, 3.2, 0.35, 30.0, 170.0, 235.0, 255.0);
    };
    let advance = |eng: &mut EngineState, frames: u32| {
        for _ in 0..frames {
            eng.begin_frame();
            draw_scene(eng);
            eng.end_frame();
        }
    };
    let capture = |eng: &mut EngineState| render(eng, 1, draw_scene).2;
    let run_motion = |eng: &mut EngineState, node: f64| {
        eng.scene.set_transform(node, transform(-1.6, -0.7));
        eng.renderer.reset_temporal_history();
        advance(eng, 8);
        let old_pose = capture(eng);
        eng.scene.set_transform(node, transform(1.6, 0.9));
        let mut frames = Vec::new();
        for _ in 0..24 {
            frames.push(capture(eng));
        }
        (old_pose, frames)
    };

    let (opaque_old, opaque) = run_motion(&mut eng, node);
    evaluate_motion_recovery("rigid-opaque", &opaque_old, &opaque);

    eng.scene
        .set_material_gltf_alpha(node, MaterialAlphaMode::Blend, 0.0, false);
    eng.scene.set_material_color(node, 0.1, 0.8, 1.0, 0.95);
    let (reactive_old, reactive) = run_motion(&mut eng, node);
    evaluate_motion_recovery("rigid-reactive", &reactive_old, &reactive);
    assert!(
        eng.renderer
            .quality_runtime_paths_json()
            .contains("\"temporal_reactive\":{\"enabled\":true,\"active\":true"),
        "transparent retained motion did not select reactive TAA coverage"
    );
    let paths: serde_json::Value = serde_json::from_str(&eng.renderer.quality_runtime_paths_json())
        .expect("reactive motion telemetry is valid JSON");
    assert_eq!(
        paths["steady_state_resources"]["bind_group_creations"]["sites"]["taa_reactive"].as_u64(),
        Some(0),
        "warmed reactive TAA must reuse its plan/generation/history-specific bind group"
    );
    assert_eq!(
        paths["steady_state_resources"]["graph_compiles"].as_u64(),
        Some(0),
        "reactive topology must not recompile after warm-up"
    );
    assert_eq!(
        paths["steady_state_resources"]["transient_physical_creations"]["textures"].as_u64(),
        Some(0),
        "reactive graph textures must be reused after warm-up"
    );

    eng.renderer.resize(320, 192, 320, 192);
    advance(&mut eng, 3);
    eng.renderer.resize(W, H, W, H);
    advance(&mut eng, 4);
    let resized_paths: serde_json::Value =
        serde_json::from_str(&eng.renderer.quality_runtime_paths_json())
            .expect("resized reactive motion telemetry is valid JSON");
    assert_eq!(
        resized_paths["steady_state_resources"]["bind_group_creations"]["sites"]["taa_reactive"]
            .as_u64(),
        Some(0),
        "reactive TAA must rebuild for resize generation then return to zero churn"
    );
    assert_eq!(
        resized_paths["steady_state_resources"]["graph_compiles"].as_u64(),
        Some(0),
        "settled resize generation must return to cached topology"
    );
    assert_eq!(
        resized_paths["steady_state_resources"]["transient_physical_creations"]["textures"]
            .as_u64(),
        Some(0),
        "settled resize generation must reuse graph textures"
    );
}

#[test]
fn immediate_primitive_motion_writes_velocity_and_bounds_trails() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    configure_taa_motion_corpus(&mut eng.renderer);

    let draw_pose = |eng: &mut EngineState, moving_x: f64| {
        let r = &mut eng.renderer;
        r.set_clear_color(7.0, 10.0, 20.0, 255.0);
        r.begin_mode_3d(0.0, 2.2, 6.5, 0.0, 0.8, 0.0, 0.0, 1.0, 0.0, 48.0, 0.0);
        r.add_directional_light(-0.4, -1.0, -0.25, 1.0, 0.95, 0.88, 2.2);
        r.draw_plane(0.0, 0.0, 0.0, 12.0, 12.0, 30.0, 38.0, 52.0, 255.0);
        r.draw_cube(0.0, 1.1, -1.8, 5.0, 3.2, 0.35, 30.0, 170.0, 235.0, 255.0);
        r.draw_cube(
            moving_x, 0.9, 0.35, 1.35, 1.8, 1.35, 245.0, 45.0, 25.0, 255.0,
        );
    };
    let capture_pose = |eng: &mut EngineState, x| render(eng, 1, |eng| draw_pose(eng, x)).2;

    eng.renderer.reset_temporal_history();
    for _ in 0..8 {
        capture_pose(&mut eng, -1.6);
    }
    let old_pose = capture_pose(&mut eng, -1.6);
    let directory =
        files::temp_dir().join(format!("bloom-immediate-motion-{}", files::process_id()));
    let _ = files::remove_dir_all(&directory);
    eng.renderer.pending_quality_capture_dir = Some(directory.to_string_lossy().into_owned());
    let mut frames = Vec::new();
    for _ in 0..24 {
        frames.push(capture_pose(&mut eng, 1.6));
    }

    let motion = files::open_image(directory.join("taa-motion.png"))
        .expect("immediate primitive motion did not emit the TAA velocity map")
        .to_rgb8();
    let moving_pixels = motion.pixels().filter(|pixel| pixel[2] > 8).count();
    eprintln!("temporal-corpus immediate moving_pixels={moving_pixels}");
    assert!(
        moving_pixels >= 300,
        "moving immediate cube wrote no meaningful velocity"
    );
    evaluate_motion_recovery("immediate-cube", &old_pose, &frames);

    let paths: serde_json::Value =
        serde_json::from_str(&eng.renderer.quality_runtime_paths_json()).unwrap();
    assert_eq!(
        paths["temporal_history"]["immediate_motion_entries"].as_u64(),
        Some(3)
    );
    assert_eq!(
        paths["temporal_history"]["immediate_motion_gpu_bytes"].as_u64(),
        Some(0)
    );
    assert_eq!(
        paths["temporal_history"]["immediate_motion_passes"].as_u64(),
        Some(0)
    );
    let cpu_capacity = paths["temporal_history"]["immediate_motion_cpu_capacity_bytes"]
        .as_u64()
        .unwrap();
    eprintln!("temporal-corpus immediate history_cpu_capacity={cpu_capacity} bytes");
    assert!(
        cpu_capacity <= 4096,
        "three immediate primitives retained excessive history: {cpu_capacity} bytes"
    );
    if std::env::var_os("BLOOM_KEEP_TEMPORAL_DIAGNOSTICS").is_some() {
        eprintln!("kept immediate motion diagnostics at {directory:?}");
    } else {
        let _ = files::remove_dir_all(directory);
    }
}
