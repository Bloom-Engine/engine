use super::*;
use bloom_shared::{models::SkinLodPlacement::Only, renderer::IDENTITY_MAT4};
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;
use std::sync::Arc;

#[test]
fn skin_lod_midpoint_covers_the_same_pixels_as_both_endpoints() {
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
    let capture = |eng: &mut EngineState, bias, frames| {
        eng.renderer.set_skin_lod_bias(bias);
        render(eng, frames, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0., 0., 0., 255.);
            r.begin_mode_3d(0., 0., 3., 0., 0., 0., 0., 1., 0., 60., 0.);
            r.set_ambient_light(255., 255., 255., 1.);
            r.set_env_intensity(0.);
            r.set_joint_matrices_scaled(7, &[IDENTITY_MAT4], 1., [0.; 3], 0., 1.);
            r.draw_model_cached_skinned(handle.to_bits(), [0.; 3], 1., [1.; 4]);
        })
        .2
    };
    let before = capture(&mut eng, 1., 2);
    let middle = capture(&mut eng, 0., 2);
    let after = capture(&mut eng, 0., 1);
    let mut counts = [0usize; 2];
    let matches = |a: &[u8], b: &[u8]| (0..3).all(|c| a[c].abs_diff(b[c]) <= 3);
    for ((a, b), pixel) in before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .zip(middle.chunks_exact(4))
    {
        if a[0].abs_diff(b[0]) > 50 {
            let old = matches(pixel, a);
            let new = matches(pixel, b);
            assert!(old ^ new, "unexpected {pixel:?} between {a:?} and {b:?}");
            counts[new as usize] += 1;
        }
    }
    let total = counts[0] + counts[1];
    eprintln!("midpoint pixels per level {counts:?}");
    assert!(
        total > 10000 && counts[0].abs_diff(counts[1]) < total / 20,
        "{counts:?}"
    );
}
