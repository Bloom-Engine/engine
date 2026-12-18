use super::*;
use bloom_shared::{models::SkinLodPlacement::Only, renderer::IDENTITY_MAT4};
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;
use std::sync::Arc;

#[test]
fn skin_lod_midpoint_covers_the_same_pixels_as_both_endpoints() {
    midpoint(false);
}

#[test]
fn cor_to_linear_fade_covers_each_pixel_once() {
    midpoint(true);
}

fn midpoint(cor: bool) {
    let Some(mut eng) = try_engine() else { return };
    eng.set_quality_fixed_timestep(Some(0.125));
    let handle = eng.models.gen_mesh_cube(2.4, 2.4, 0.1);
    let model = eng.models.models.get_mut(handle).unwrap();
    // Coincident faces expose depth tests that let both levels shade the same pixel.
    let panel = &model.meshes[0];
    model.meshes = [[1., 0., 0., 1.], [0., 1., 0., 1.]]
        .map(|color| {
            let mut mesh = (**panel).clone();
            // The back of a two-sided triangle must survive the fade too.
            mesh.indices.truncate(6);
            mesh.indices.swap(4, 5);
            let mut vertices = mesh.vertices.to_vertices();
            for vertex in &mut vertices {
                vertex.weights = [1., 0., 0., 0.];
                vertex.color = color;
            }
            mesh.vertices = vertices.into();
            Arc::new(mesh)
        })
        .into();
    if cor {
        let fine = Arc::make_mut(&mut model.meshes[0]);
        let mut vertices = fine.vertices.to_vertices();
        // Keep the unused corners on joint 0 so base bounds cover the coarse panel.
        for v in &mut vertices[..4] {
            v.joints = [1., 2., 0., 0.];
            v.weights = [0.5, 0.5, 0., 0.];
        }
        fine.vertices = vertices.into();
        let count = fine.vertices.len();
        fine.vertices.cor = Some(Arc::new(bloom_shared::models_cor::Centers {
            positions: vec![[0.; 3]; count],
            linear: vec![false; count],
        }));
    }
    model.mesh_transforms.push(IDENTITY_MAT4);
    model.mesh_cast_shadows.push(true);
    model.mesh_sources.push(None);
    model.skin_lod.thresholds = vec![40.];
    model.skin_lod.placements = vec![Only(0), Only(1)];
    let r = &mut eng.renderer;
    assert!(r.cache_model_data(handle.to_bits(), model));
    r.set_auto_exposure(false);
    r.set_bloom_enabled(false);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_sharpen_strength(0.);
    let capture =
        |eng: &mut EngineState, bias, frames, dissolve: Option<f32>, hide: Option<usize>| {
            eng.renderer.set_skin_lod_bias(bias);
            render(eng, frames, |eng| {
                let r = &mut eng.renderer;
                r.set_clear_color(0., 0., 0., 255.);
                r.begin_mode_3d(0., 0., 3., 0., 0., 0., 0., 1., 0., 60., 0.);
                r.set_ambient_light(255., 255., 255., 1.);
                r.set_env_intensity(0.);
                let mut pose = [IDENTITY_MAT4; 3];
                if let Some(level) = hide {
                    // Move one panel offscreen without interrupting the transition.
                    for joint in if level == 0 {
                        &mut pose[1..]
                    } else {
                        &mut pose[..1]
                    } {
                        joint[3][0] = 100.;
                    }
                }
                r.set_joint_matrices_scaled(7, &pose, 1., [0.; 3], 0., 1.);
                if let Some(d) = dissolve {
                    r.set_immediate_dissolve(d);
                }
                r.draw_model_cached_skinned(handle.to_bits(), [0.; 3], 1., [1.; 4]);
            })
            .2
        };
    let before = capture(&mut eng, 1., 2, None, None);
    let middle = capture(&mut eng, 0., 2, None, None);
    let after = capture(&mut eng, 0., 1, None, None);
    // Replay the switch at the same time so the dither picks the same pixels.
    let switch = |eng: &mut EngineState, d, hide| {
        eng.set_quality_fixed_timestep(Some(0.125));
        eng.renderer.forget_animation(7);
        capture(eng, 1., 2, None, None);
        capture(eng, 0., 2, Some(d), hide)
    };
    if cor {
        let fine = switch(&mut eng, 0., Some(1));
        let coarse = switch(&mut eng, 0., Some(0));
        let lit = |p: &[u8]| p[..3].iter().any(|&v| v > 3);
        for ((full, a), b) in before
            .chunks_exact(4)
            .zip(fine.chunks_exact(4))
            .zip(coarse.chunks_exact(4))
        {
            assert_eq!(lit(a) as u8 + lit(b) as u8, lit(full) as u8);
        }
    }
    let replay = |eng: &mut EngineState, d| switch(eng, d, None);
    assert!(
        replay(&mut eng, 0.) == middle,
        "zero dissolve changed the image"
    );
    let faded = replay(&mut eng, 0.5);
    let mut counts = [0usize; 2];
    let mut discarded = 0;
    let matches = |a: &[u8], b: &[u8]| (0..3).all(|c| a[c].abs_diff(b[c]) <= 3);
    for (((a, b), pixel), dim) in before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .zip(middle.chunks_exact(4))
        .zip(faded.chunks_exact(4))
    {
        if a[0].abs_diff(b[0]) > 50 {
            let old = matches(pixel, a);
            let new = matches(pixel, b);
            assert!(old ^ new, "unexpected {pixel:?} between {a:?} and {b:?}");
            counts[new as usize] += 1;
            // At 0.5 the draw removes exactly the outgoing level's half.
            let gone = matches(dim, &[0; 3]);
            assert_eq!(gone, old, "unexpected {dim:?} at midpoint {pixel:?}");
            assert!(gone || matches(dim, b), "unexpected survivor {dim:?}");
            discarded += gone as usize;
        }
    }
    let total = counts[0] + counts[1];
    eprintln!("midpoint pixels per level {counts:?}, discarded {discarded}");
    assert!(total.abs_diff(2 * discarded) < total / 20);
    assert!(
        total > 10000 && counts[0].abs_diff(counts[1]) < total / 20,
        "{counts:?}"
    );

    // Capture the pair separately so depth testing cannot hide overlapping pixels.
    // Independent rounding at this tie would leave a gap of 1/32.
    for d in [0.375, 31.0_f32 / 64.] {
        let q = (d * 32.).round() / 32.;
        let incoming = replay(&mut eng, q);
        let outgoing = replay(&mut eng, q - 1.);
        let mut visible = 0;
        for ((pixel, a), b) in middle
            .chunks_exact(4)
            .zip(incoming.chunks_exact(4))
            .zip(outgoing.chunks_exact(4))
        {
            if matches(pixel, &[0; 3]) {
                assert!(matches(a, pixel) && matches(b, pixel));
                continue;
            }
            let kept = matches(a, pixel);
            assert_eq!(matches(b, pixel), !kept, "pair {a:?}, {b:?} at {pixel:?}");
            assert!(matches(if kept { b } else { a }, &[0; 3]));
            visible += kept as usize;
        }
        assert!(
            visible.abs_diff((total as f32 * (1. - q)) as usize) < total / 20,
            "{visible}/{total}"
        );
    }
}

#[test]
fn skin_lod_fading_mask_keeps_edge_rejection() {
    let Some(mut eng) = try_engine() else { return };
    let handle = eng.models.gen_mesh_cube(2., 2., 0.01);
    let mut card = (*eng.models.get(handle).unwrap().meshes[0]).clone();
    card.indices.truncate(6);
    card.alpha_mode = bloom_shared::models::MaterialAlphaMode::Mask;
    card.alpha_cutoff = 0.5;
    let mut vertices = card.vertices.to_vertices();
    for v in &mut vertices {
        v.weights = [1., 0., 0., 0.];
    }
    card.vertices = vertices.into();
    let r = &mut eng.renderer;
    assert!(r.cache_model_if_static(handle.to_bits(), &[card]));
    r.set_auto_exposure(false);
    r.set_bloom_enabled(false);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    let capture = |eng: &mut EngineState, threshold, d| {
        eng.set_quality_fixed_timestep(Some(0.125));
        render(eng, 2, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0., 0., 0., 255.);
            r.begin_mode_3d(0., 0., 4., 0., 0., 0., 0., 1., 0., 60., 0.);
            r.set_ambient_light(255., 255., 255., 1.);
            r.set_cutout_edge_fade(threshold, threshold);
            r.set_immediate_dissolve(d);
            let (s, c) = 1.25_f32.sin_cos();
            r.set_joint_matrices_scaled(7, &[IDENTITY_MAT4], 1., [0.; 3], s, c);
            r.draw_model_cached_skinned(handle.to_bits(), [0.; 3], 1., [1.; 4]);
        })
        .2
    };
    let visible = capture(&mut eng, 0., 0.);
    let edge = capture(&mut eng, 0.8, 0.);
    let fading = capture(&mut eng, 0.8, 0.5);
    if visible == edge && bloom_shared::renderer::scene_shading_reduced() {
        // Reduced shading without a prepass uses a plain alpha test throughout.
        assert!(fading == capture(&mut eng, 0., 0.5));
    } else {
        assert!(visible != edge, "edge fade did not hide the card");
        assert!(
            edge == fading,
            "the rejected card reappeared during the fade"
        );
    }
}
