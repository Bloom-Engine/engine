use super::*;
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

/// A tier change after upload must restore exactly the same forward draw.
#[test]
fn skin_profile_switch_restores_cached_material_pixels() {
    let Some(mut eng) = try_engine() else { return };
    // A centimetre, about a nose's tip: the profile wraps light by curvature, so a cube of a metre
    // got 0.6 % of the width, and whether one pixel changed was left to rounding (issue 564).
    let handle = eng.models.gen_mesh_cube(0.01, 0.01, 0.01);
    let mut mesh = (*eng.models.get(handle).unwrap().meshes[0]).clone();
    mesh.material_name = Some("actor_face".into());
    let mut vertices = mesh.vertices.to_vertices();
    for vertex in &mut vertices {
        vertex.weights = [1.0, 0.0, 0.0, 0.0];
        vertex.joints = [0.0; 4];
    }
    mesh.vertices = vertices.into();
    assert!(eng
        .renderer
        .cache_model_if_static(handle.to_bits(), &[mesh]));
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_ssao_enabled(false);
    eng.renderer.set_ssgi_enabled(false);
    eng.renderer.set_ssr_enabled(false);
    let capture = |eng: &mut EngineState| {
        render(eng, 2, |eng| {
            let r = &mut eng.renderer;
            r.begin_mode_3d(0.063, 0.025, 0.19, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 6.5, 0.0);
            // (from behind the faces in view: what reaches them is the wrapped light)
            r.add_directional_light(-1.0, -0.5, -0.4, 1.0, 0.85, 0.70, 2.0);
            r.set_joint_matrices_scaled(
                7,
                &[bloom_shared::renderer::IDENTITY_MAT4],
                1.0,
                [0.0; 3],
                0.0,
                1.0,
            );
            r.draw_model_cached_skinned(handle.to_bits(), [0.0; 3], 1.0, [1.0; 4]);
        })
        .2
    };
    let original = capture(&mut eng);
    assert!(eng
        .renderer
        .set_skin_material_profile("_hand", [0.5, 0.2, 0.1]));
    assert!(original == capture(&mut eng), "unmatched mesh changed");
    assert!(eng
        .renderer
        .set_skin_material_profile("_face", [0.5, 0.2, 0.1]));
    let matched = capture(&mut eng);
    // (red, which the profile wraps farthest)
    let redder = original
        .chunks_exact(4)
        .zip(matched.chunks_exact(4))
        .filter(|(before, after)| after[0] >= before[0].saturating_add(8))
        .count();
    println!("skin profile: {redder} pixels redder by 8 steps or more");
    assert!(
        redder > 1000,
        "matched mesh did not change: {redder} pixels redder by 8 steps or more"
    );
    assert!(eng.renderer.set_skin_material_profile("_face", [0.0; 3]));
    assert!(
        original == capture(&mut eng),
        "disable did not restore original pixels"
    );
}
