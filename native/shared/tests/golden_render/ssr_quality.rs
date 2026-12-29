use super::*;
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

#[path = "refractive_quality.rs"]
mod refractive_quality;
#[path = "ssgi_quality.rs"]
mod ssgi_quality;

fn transformed_box(
    eng: &mut EngineState,
    position: [f32; 3],
    size: [f32; 3],
    color: [f32; 4],
    roughness: f32,
    metalness: f32,
    emissive: [f32; 3],
) {
    let (vertices, indices) = cube_verts(0.5, color);
    let node = eng.scene.create_node();
    eng.scene.update_geometry(node, vertices, indices);
    eng.scene.set_transform(
        node,
        [
            [size[0], 0.0, 0.0, 0.0],
            [0.0, size[1], 0.0, 0.0],
            [0.0, 0.0, size[2], 0.0],
            [position[0], position[1], position[2], 1.0],
        ],
    );
    eng.scene.set_material_pbr(node, roughness, metalness);
    eng.scene
        .set_material_color(node, color[0], color[1], color[2], color[3]);
    eng.scene
        .set_material_emissive_factor(node, emissive[0], emissive[1], emissive[2]);
}

fn luma(pixel: &image::Rgb<u8>) -> f64 {
    0.2126 * f64::from(pixel[0]) + 0.7152 * f64::from(pixel[1]) + 0.0722 * f64::from(pixel[2])
}

fn isolated_hot_pixels(image: &image::RgbImage) -> usize {
    let mut isolated = 0;
    for y in 1..image.height() - 1 {
        for x in 1..image.width() - 1 {
            let center = luma(image.get_pixel(x, y));
            if center < 180.0 {
                continue;
            }
            let mut dark_neighbors = 0;
            for oy in -1..=1 {
                for ox in -1..=1 {
                    if ox == 0 && oy == 0 {
                        continue;
                    }
                    let neighbor =
                        luma(image.get_pixel(x.wrapping_add_signed(ox), y.wrapping_add_signed(oy)));
                    if neighbor + 70.0 < center {
                        dark_neighbors += 1;
                    }
                }
            }
            isolated += usize::from(dark_neighbors >= 6);
        }
    }
    isolated
}

#[test]
fn smooth_dark_dielectric_retains_bounded_direct_specular() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_motion_blur_enabled(false);
    r.set_shadows_enabled(false);
    r.set_sharpen_strength(0.0);
    r.set_env_intensity(0.0);

    // Bistro's painted scooter is a roughness ~= 0.05 dielectric. Its direct
    // highlight used to be multiplied by two roughness ramps, both of which
    // reached zero at this end of the authored range. Keep the base colour
    // nearly black so this fixture measures the Fresnel lobe rather than a
    // diffuse-lighting change.
    transformed_box(
        &mut eng,
        [0.0, 0.0, 0.0],
        [2.4, 2.4, 0.3],
        [0.01, 0.01, 0.01, 1.0],
        0.05,
        0.0,
        [0.0; 3],
    );

    let capture = |eng: &mut EngineState, intensity: f64| {
        render(eng, 1, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 1.0);
            r.begin_mode_3d(0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
            r.set_ambient_light(0.0, 0.0, 0.0, 0.0);
            r.set_directional_light(0.0, 0.0, 1.0, 255.0, 255.0, 255.0, intensity);
        })
        .2
    };
    let unlit = capture(&mut eng, 0.0);
    let lit = capture(&mut eng, 3.0);
    let region_mean = |image: &[u8]| {
        let mut sum = 0.0;
        let mut samples = 0usize;
        for y in 96..160 {
            for x in 96..160 {
                let pixel = ((y * W + x) * 4) as usize;
                sum += 0.2126 * f64::from(image[pixel])
                    + 0.7152 * f64::from(image[pixel + 1])
                    + 0.0722 * f64::from(image[pixel + 2]);
                samples += 1;
            }
        }
        sum / samples as f64
    };
    let unlit_luma = region_mean(&unlit);
    let lit_luma = region_mean(&lit);
    eprintln!("smooth-direct-dielectric unlit={unlit_luma:.4} lit={lit_luma:.4}");
    assert!(
        lit_luma >= unlit_luma + 24.0,
        "smooth dielectric direct Fresnel lobe was suppressed: \
         unlit={unlit_luma:.4}, lit={lit_luma:.4}"
    );
    assert!(
        lit_luma <= 245.0,
        "bounded smooth dielectric highlight clipped to display white: {lit_luma:.4}"
    );
}

#[test]
fn smooth_dark_dielectric_retains_environment_specular_without_ssr() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_motion_blur_enabled(false);
    r.set_shadows_enabled(false);
    r.set_sharpen_strength(0.0);

    // Near-black glossy dielectrics are the failure mode exposed by Bistro's
    // wine bottles. With no diffuse energy or direct lights, their only valid
    // response is the Fresnel reflection of the environment. A roughness
    // heuristic that suppresses that lobe turns them into flat silhouettes.
    transformed_box(
        &mut eng,
        [0.0, 0.0, 0.0],
        [2.4, 2.4, 0.3],
        [0.0, 0.0, 0.0, 1.0],
        0.02,
        0.0,
        [0.0; 3],
    );

    let capture = |eng: &mut EngineState, env_intensity: f32| {
        let r = &mut eng.renderer;
        r.set_env_intensity(env_intensity);
        render(eng, 1, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 1.0);
            r.begin_mode_3d(0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
            r.set_ambient_light(0.0, 0.0, 0.0, 0.0);
        })
        .2
    };

    let dark = capture(&mut eng, 0.0);
    let reflected = capture(&mut eng, 4.0);
    eng.renderer.set_ssr_enabled(true);
    eng.renderer.set_ssr_strength(1.0);
    eng.renderer.reset_temporal_history();
    for _ in 0..16 {
        capture(&mut eng, 4.0);
    }
    let diagnostic_dir = files::temp_dir().join(format!(
        "bloom-smooth-dielectric-ssr-{}",
        files::process_id()
    ));
    let _ = files::remove_dir_all(&diagnostic_dir);
    eng.renderer.pending_quality_capture_dir = Some(diagnostic_dir.to_string_lossy().into_owned());
    let reflected_with_ssr = capture(&mut eng, 4.0);
    let ssr_diagnostic = files::open_image(diagnostic_dir.join("ssr.png"))
        .expect("smooth-dielectric qualification did not emit SSR")
        .to_rgb8();
    let _ = files::remove_dir_all(&diagnostic_dir);
    let region_mean = |image: &[u8]| {
        let mut sum = 0.0;
        let mut samples = 0usize;
        for y in 96..160 {
            for x in 96..160 {
                let pixel = ((y * W + x) * 4) as usize;
                sum += 0.2126 * f64::from(image[pixel])
                    + 0.7152 * f64::from(image[pixel + 1])
                    + 0.0722 * f64::from(image[pixel + 2]);
                samples += 1;
            }
        }
        sum / samples as f64
    };
    let dark_luma = region_mean(&dark);
    let reflected_luma = region_mean(&reflected);
    let reflected_with_ssr_luma = region_mean(&reflected_with_ssr);
    let ssr_diagnostic_luma = ssr_diagnostic.pixels().map(luma).sum::<f64>()
        / f64::from(ssr_diagnostic.width() * ssr_diagnostic.height());
    eprintln!(
        "smooth-dark-dielectric dark_luma={dark_luma:.4} reflected_luma={reflected_luma:.4} \
         reflected_with_ssr_luma={reflected_with_ssr_luma:.4} \
         ssr_diagnostic_luma={ssr_diagnostic_luma:.4}"
    );
    assert!(
        reflected_luma >= dark_luma + 1.0,
        "smooth dark dielectric lost its environment Fresnel response"
    );
    let ownership_ratio = reflected_with_ssr_luma / reflected_luma.max(0.0001);
    assert!(
        (0.85..=1.15).contains(&ownership_ratio),
        "SSR hit-or-environment ownership changed smooth-dielectric energy: \
         off={reflected_luma:.4}, on={reflected_with_ssr_luma:.4}, ratio={ownership_ratio:.4}"
    );
}

/// The mean colour of the middle of the picture, 0 to 255 a channel.
fn middle_mean(image: &[u8]) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for y in 96..160 {
        for x in 96..160 {
            let pixel = ((y * W + x) * 4) as usize;
            for (channel, sum) in sum.iter_mut().enumerate() {
                *sum += f64::from(image[pixel + channel]);
            }
        }
    }
    sum.map(|sum| sum / (64.0 * 64.0))
}

/// A black, smooth box under an even sky of this radiance: all it sends back is that sky.
fn black_box_under_sky(eng: &mut EngineState, sky: [f32; 3]) -> f64 {
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_motion_blur_enabled(false);
    r.set_shadows_enabled(false);
    r.set_sharpen_strength(0.0);
    r.set_env_intensity(1.0);
    r.load_env_from_hdr(64, 32, &sky.repeat(64 * 32));

    let (vertices, indices) = cube_verts(0.5, [0.0, 0.0, 0.0, 1.0]);
    let node = eng.scene.create_node();
    eng.scene.update_geometry(node, vertices, indices);
    eng.scene.set_transform(
        node,
        [
            [2.4, 0.0, 0.0, 0.0],
            [0.0, 2.4, 0.0, 0.0],
            [0.0, 0.0, 0.3, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    );
    eng.scene.set_material_pbr(node, 0.02, 0.0);
    eng.scene.set_material_color(node, 0.0, 0.0, 0.0, 1.0);
    node
}

fn draw_unlit_black_box(eng: &mut EngineState) {
    let r = &mut eng.renderer;
    r.set_clear_color(0.0, 0.0, 0.0, 1.0);
    r.begin_mode_3d(0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_ambient_light(0.0, 0.0, 0.0, 0.0);
    r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
}

/// SSR reads the opaque depth and material, so it gives a transparent surface nothing back:
/// such a surface must keep its whole sky reflection while SSR runs.
#[test]
fn transparent_surfaces_keep_their_sky_while_ssr_runs() {
    for (label, mode, taa) in [
        ("sorted", 0, false),
        ("reactive", 0, true),
        ("weighted", 2, false),
        ("weighted-reactive", 2, true),
    ] {
        let Some(mut eng) = try_engine() else {
            eprintln!("skip: no GPU adapter");
            return;
        };
        let node = black_box_under_sky(&mut eng, [3.0; 3]);
        eng.scene
            .set_material_gltf_alpha(node, MaterialAlphaMode::Blend, 0.0, false);
        eng.renderer.set_transparency_composition_mode(mode);
        eng.renderer.set_taa_enabled(taa);

        let mut capture = |ssr: bool, env_intensity: f32| {
            let r = &mut eng.renderer;
            r.set_env_intensity(env_intensity);
            r.set_ssr_enabled(ssr);
            r.set_ssr_strength(1.0);
            r.reset_temporal_history();
            let image = render(&mut eng, 8, draw_unlit_black_box).2;
            assert_eq!(
                eng.renderer.active_transparency_composition_mode_code(),
                u32::from(mode == 2),
                "{label}"
            );
            middle_mean(&image)[1]
        };
        let dark = capture(false, 0.0);
        let without_ssr = capture(false, 1.0);
        let with_ssr = capture(true, 1.0);
        eprintln!(
            "transparent-sky {label} dark={dark:.4} without_ssr={without_ssr:.4} \
             with_ssr={with_ssr:.4}"
        );
        assert!(
            without_ssr >= dark + 20.0,
            "{label}: the surface shows no sky to lose: dark={dark:.4}, sky={without_ssr:.4}"
        );
        let ratio = with_ssr / without_ssr;
        assert!(
            (0.95..=1.05).contains(&ratio),
            "{label}: SSR changed a transparent surface's sky: \
             off={without_ssr:.4}, on={with_ssr:.4}, ratio={ratio:.4}"
        );
    }
}

/// Under a closed cloud deck the sky in a clearcoat goes grey, as the one in a bare surface does.
/// The coated box reflects by its coat alone (its base has no specular). The mobile and low-tier
/// scene shadings carry no weather in their sky, so the bare box's closed deck is checked under
/// the full shading only; a layered material takes the full shader under any of them, where the
/// device has the textures for that path.
#[test]
fn a_clearcoat_mirrors_the_weathers_sky() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let node = black_box_under_sky(&mut eng, [0.6, 1.5, 4.5]);
    // The scene shading's own rule (renderer/mobile_shading.rs, which is private).
    let mobile = match std::env::var("BLOOM_MOBILE_SHADING").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => cfg!(target_os = "android"),
    };
    let full_shading = !mobile && !bloom_shared::renderer::low_tier::low_tier();
    let report: serde_json::Value =
        serde_json::from_str(&eng.renderer.renderer_capability_report_json())
            .expect("the capability report is JSON");
    let layered = report["runtime_support"]["layered_pbr"]["scene_available"]
        .as_bool()
        .expect("the report says whether the layered path is available");
    let coat = MaterialLayeredPbr {
        clearcoat_authored: true,
        clearcoat_factor: 1.0,
        clearcoat_roughness_factor: 0.05,
        specular_authored: true,
        specular_factor: 0.0,
        ..Default::default()
    };
    for (label, material) in [("bare", MaterialLayeredPbr::default()), ("coated", coat)] {
        let coated = label == "coated";
        if coated && !layered {
            eprintln!("skip: weather-sky coated: this device has no layered material path");
            continue;
        }
        eng.scene.set_material_layered_pbr(node, material);
        // Blue over red: no weather, a clear day, a closed deck.
        let [unset, clear, closed] = [-1.0, 0.0, 1.0].map(|cover| {
            eng.renderer.set_weather(cover, 0.0);
            let [red, _, blue] = middle_mean(&render(&mut eng, 3, draw_unlit_black_box).2);
            eprintln!("weather-sky {label} cover={cover} red={red:.4} blue={blue:.4}");
            assert!(blue >= 20.0, "{label}: no sky at cover {cover}: {blue:.4}");
            blue / red.max(1.0)
        });
        assert!(
            unset >= 1.5 && (clear - unset).abs() <= 0.02,
            "{label}: an open sky must stay blue: unset={unset:.4}, clear={clear:.4}"
        );
        if coated || full_shading {
            assert!(
                (0.9..=1.2).contains(&closed),
                "{label}: the sky under a closed deck must be grey: {closed:.4}"
            );
        } else {
            eprintln!("skip: weather-sky bare closed deck: this shading has no weather in its sky");
        }
    }
}

#[test]
fn dark_interior_ssr_rejects_fireflies_and_preserves_smooth_reflections() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let r = &mut eng.renderer;
    r.set_taa_enabled(true);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(true);
    r.set_ssr_strength(1.0);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_motion_blur_enabled(false);
    r.set_shadows_enabled(false);

    let concrete = [0.075, 0.085, 0.105, 1.0];
    transformed_box(
        &mut eng,
        [0.0, -0.05, 0.0],
        [8.0, 0.1, 10.0],
        concrete,
        0.68,
        0.0,
        [0.0; 3],
    );
    transformed_box(
        &mut eng,
        [0.0, 3.05, 0.0],
        [8.0, 0.1, 10.0],
        concrete,
        0.68,
        0.0,
        [0.0; 3],
    );
    transformed_box(
        &mut eng,
        [0.0, 1.5, -4.0],
        [8.0, 3.0, 0.1],
        concrete,
        0.68,
        0.0,
        [0.0; 3],
    );
    for x in [-4.0, 4.0] {
        transformed_box(
            &mut eng,
            [x, 1.5, 0.0],
            [0.1, 3.0, 10.0],
            concrete,
            0.68,
            0.0,
            [0.0; 3],
        );
    }
    transformed_box(
        &mut eng,
        [0.0, 1.65, -3.9],
        [2.2, 1.5, 0.08],
        [1.0, 0.92, 0.72, 1.0],
        0.25,
        0.0,
        [2000.0, 1600.0, 900.0],
    );
    // On-screen bright geometry above the floor is the traced-hit negative
    // control. The back-wall opening alone can legitimately miss because SSR
    // cannot reflect content that leaves the viewport.
    transformed_box(
        &mut eng,
        [-0.6, 1.2, -1.3],
        [3.2, 2.4, 0.8],
        [1.0, 0.32, 0.08, 1.0],
        0.2,
        0.0,
        [80.0, 6.0, 0.5],
    );
    transformed_box(
        &mut eng,
        [0.6, 0.02, -0.8],
        [4.8, 0.08, 4.0],
        [0.32, 0.36, 0.42, 1.0],
        0.08,
        1.0,
        [0.0; 3],
    );

    let draw = |eng: &mut EngineState, camera_x: f32| {
        let r = &mut eng.renderer;
        r.set_clear_color(1.0, 1.0, 2.0, 255.0);
        r.begin_mode_3d(
            camera_x, 2.2, 4.5, camera_x, 0.6, -0.8, 0.0, 1.0, 0.0, 55.0, 0.0,
        );
        r.set_ambient_light(10.0, 12.0, 18.0, 0.08);
        r.add_directional_light(-0.3, -1.0, -0.2, 0.3, 0.36, 0.5, 0.18);
    };
    let capture =
        |eng: &mut EngineState, camera_x: f32| render(eng, 1, |eng| draw(eng, camera_x)).2;

    eng.renderer.reset_temporal_history();
    for _ in 0..24 {
        capture(&mut eng, 0.0);
    }
    let directory = files::temp_dir().join(format!("bloom-ssr-interior-{}", files::process_id()));
    let _ = files::remove_dir_all(&directory);
    let static_directory = directory.join("static");
    eng.renderer.pending_quality_capture_dir =
        Some(static_directory.to_string_lossy().into_owned());
    capture(&mut eng, 0.0);
    let static_rejection = files::open_image(static_directory.join("ssr-rejection-reason.png"))
        .expect("static SSR qualification did not emit temporal rejection reasons")
        .to_rgb8();
    let accepted_history = static_rejection
        .pixels()
        .filter(|pixel| pixel[0] < 40 && pixel[1] > 140 && pixel[2] < 60)
        .count();
    let static_confidence = files::open_image(static_directory.join("ssr-temporal-confidence.png"))
        .expect("static SSR qualification did not emit temporal confidence")
        .to_rgb8();
    let retained_history = static_confidence
        .pixels()
        .filter(|pixel| pixel[2] > 200)
        .count();

    eng.renderer.pending_quality_capture_dir = Some(directory.to_string_lossy().into_owned());
    // Translate the settled view immediately before the diagnostic capture.
    // This makes the old frame's bright reflection overlap newly revealed
    // wall/floor pixels, reproducing the camera-locked bright patch that only
    // appeared while navigating the Bistro.
    let moved_camera_x = 0.24;
    let ssr_enabled = capture(&mut eng, moved_camera_x);
    let ssr = files::open_image(directory.join("ssr.png"))
        .expect("SSR qualification capture did not emit its logical graph resource")
        .to_rgb8();
    let active = ssr.pixels().filter(|pixel| luma(pixel) > 10.0).count();
    let hot = ssr.pixels().filter(|pixel| luma(pixel) > 220.0).count();
    let isolated = isolated_hot_pixels(&ssr);
    let metrics: serde_json::Value = serde_json::from_slice(
        &files::read(directory.join("ssr.metrics.json"))
            .expect("SSR qualification capture did not emit raw HDR metrics"),
    )
    .unwrap();
    let max_luminance = metrics["max_luminance"].as_f64().unwrap();
    let p999_luminance = metrics["p999_luminance"].as_f64().unwrap();
    let raw_isolated = metrics["isolated_local_outliers"].as_u64().unwrap();
    let non_finite = metrics["non_finite_pixels"].as_u64().unwrap();
    let hit_alpha_pixels = metrics["hit_alpha_pixels"].as_u64().unwrap();
    let raw_metrics: serde_json::Value = serde_json::from_slice(
        &files::read(directory.join("ssr-raw.metrics.json"))
            .expect("SSR qualification capture did not emit raw-march HDR metrics"),
    )
    .unwrap();
    let raw_hit_alpha_pixels = raw_metrics["hit_alpha_pixels"].as_u64().unwrap();
    let raw_march_max = raw_metrics["max_luminance"].as_f64().unwrap();
    let rejection = files::open_image(directory.join("ssr-rejection-reason.png"))
        .expect("SSR qualification capture did not emit temporal rejection reasons")
        .to_rgb8();
    let neighborhood_clamps = rejection
        .pixels()
        .filter(|pixel| pixel[0] > 220 && pixel[1] > 150 && pixel[2] < 40)
        .count();
    let geometric_rejections = rejection
        .pixels()
        .filter(|pixel| pixel[0] > 220 && pixel[1] < 40 && pixel[2] > 160)
        .count();
    let moved_confidence = files::open_image(directory.join("ssr-temporal-confidence.png"))
        .expect("SSR qualification capture did not emit temporal confidence")
        .to_rgb8();
    let motion_refreshed = moved_confidence
        .pixels()
        .filter(|pixel| pixel[2] < 80)
        .count();
    eprintln!(
        "temporal-corpus dark-interior-ssr active={active} hot={hot} isolated={isolated} \
         raw_max={max_luminance:.4} raw_p999={p999_luminance:.4} \
         raw_isolated={raw_isolated} hit_alpha={hit_alpha_pixels} \
         march_max={raw_march_max:.4} march_hits={raw_hit_alpha_pixels} \
         non_finite={non_finite} accepted={accepted_history} \
         geometric_rejections={geometric_rejections} \
         clamps={neighborhood_clamps} retained={retained_history} \
         motion_refreshed={motion_refreshed}"
    );
    assert!(
        active >= 100,
        "negative control produced no SSR reflections"
    );
    assert_eq!(non_finite, 0, "SSR history retained NaN/Inf radiance");
    assert!(
        max_luminance <= 8.01 && raw_march_max <= 8.01,
        "SSR radiance exceeded the documented firefly bound"
    );
    assert_eq!(
        raw_isolated, 0,
        "SSR history contains isolated high-radiance fireflies"
    );
    assert!(
        accepted_history >= 100 && retained_history >= 100,
        "SSR diagnostics did not expose retained temporal history"
    );
    assert!(
        neighborhood_clamps > 0,
        "bright-interior scene did not exercise SSR neighborhood clamping"
    );
    assert!(
        geometric_rejections > 0,
        "moving-camera scene did not reject geometrically stale SSR history"
    );
    assert!(
        motion_refreshed >= 100,
        "moving-camera SSR history was not refreshed aggressively"
    );

    eng.renderer.set_ssr_enabled(false);
    eng.renderer.reset_temporal_history();
    for _ in 0..16 {
        capture(&mut eng, moved_camera_x);
    }
    let ssr_disabled = capture(&mut eng, moved_camera_x);
    let reflection_delta = calculate_diff_metrics(&ssr_disabled, &ssr_enabled, W, H).mean_rgb;
    eprintln!("temporal-corpus dark-interior-ssr reflection_delta={reflection_delta:.4}");
    assert!(
        reflection_delta >= 0.05,
        "smooth metal negative control did not retain a visible SSR contribution"
    );
    let paths = eng.renderer.quality_runtime_paths_json();
    assert!(paths.contains("\"ssr_diagnostic_persistent_bytes\":0"));
    assert!(paths.contains("\"ssr_diagnostic_capture_passes\":1"));
    assert!(paths.contains("\"ssr_diagnostic_resources_live\":false"));

    if std::env::var_os("BLOOM_KEEP_TEMPORAL_DIAGNOSTICS").is_some() {
        eprintln!("kept dark-interior SSR diagnostics at {directory:?}");
    } else {
        let _ = files::remove_dir_all(directory);
    }
}
