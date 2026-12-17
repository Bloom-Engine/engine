//! Cloth in the wind (`cloth_wind_world` in `shaders/common/foliage_wind.wgsl`): a model with a
//! wind amount of 10 or more, which `setModelClothWind` sets.
//!
//! Self-checking, no reference image. A hanging cloth (amount 11) and a stretched awning
//! (amount 21) are drawn over a fixed clock, once in wind and once in still air. In wind the
//! picture must change from frame to frame much more than in still air. The frames are also what
//! a change to the cloth shader is compared by, bit for bit (`BLOOM_FRAME_DUMP_DIR`): no other
//! golden test draws cloth.

#[allow(unused_imports)]
use super::*;

#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

/// A grid of `n` by `n` squares, each corner placed by `at(u, v)` with u and v in 0..=1.
fn cloth_mesh(n: u32, color: [f32; 4], at: impl Fn(f32, f32) -> [f32; 3]) -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
            vertices.push(Vertex3D {
                position: at(u, v),
                normal: [0.0, 0.0, 1.0],
                color,
                uv: [u, v],
                joints: [0.0; 4],
                weights: [0.0; 4],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
    }
    for j in 0..n {
        for i in 0..n {
            let a = j * (n + 1) + i;
            indices.extend_from_slice(&[a, a + 1, a + n + 2, a, a + n + 2, a + n + 1]);
        }
    }
    MeshData {
        material_name: None,
        vertices: vertices.into(),
        secondary_tex_coords: None,
        fabric: None,
        indices,
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 0.8,
        emissive_factor: [0.0; 3],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.5,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

#[test]
fn cloth_moves_in_wind_and_hangs_still_without_it() {
    const HANGING: u64 = 0xC107_0011;
    const STRETCHED: u64 = 0xC107_0021;
    const SETTLE: usize = 8;
    const FRAMES: usize = 8;

    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.target_fps = 0.0;

    // Held along its top edge (local y = 0), hanging two metres down.
    let hanging = cloth_mesh(12, [0.85, 0.2, 0.15, 1.0], |u, v| {
        [u * 2.0 - 1.0, -2.0 * v, 0.0]
    });
    // Held at its four edges, its belly sagging below the frame.
    let stretched = cloth_mesh(12, [0.9, 0.8, 0.3, 1.0], |u, v| {
        let sag = (u * (1.0 - u) * 4.0) * (v * (1.0 - v) * 4.0);
        [u * 2.4 - 1.2, -0.45 * sag, v * 1.6 - 0.8]
    });
    assert!(eng.renderer.cache_model_if_static(HANGING, &[hanging]));
    assert!(eng.renderer.cache_model_if_static(STRETCHED, &[stretched]));
    eng.renderer.set_model_foliage_wind(HANGING, 11.0);
    eng.renderer.set_model_foliage_wind(STRETCHED, 21.0);

    let draw = |eng: &mut EngineState| {
        let r = &mut eng.renderer;
        r.set_clear_color(8.0, 12.0, 25.0, 255.0);
        r.begin_mode_3d(0.0, 2.2, 8.5, 0.0, 1.8, 0.0, 0.0, 1.0, 0.0, 46.0, 0.0);
        r.add_directional_light(-0.35, -1.0, -0.4, 0.9, 1.0, 0.8, 2.0);
        r.draw_plane(0.0, 0.0, 0.0, 12.0, 12.0, 90.0, 95.0, 100.0, 255.0);
        r.draw_model_cached(HANGING, [-1.6, 3.2, 0.0], 1.0, [1.0; 4]);
        r.draw_model_cached(STRETCHED, [1.7, 2.6, 0.0], 1.0, [1.0; 4]);
    };
    let capture = |eng: &mut EngineState, strength: f32| -> Vec<Vec<u8>> {
        eng.renderer.set_wind(1.0, 0.3, strength, 1.35);
        eng.renderer.reset_temporal_history();
        for _ in 0..SETTLE {
            render(eng, 1, draw);
        }
        (0..FRAMES).map(|_| render(eng, 1, draw).2).collect()
    };
    let moved = |frames: &[Vec<u8>]| {
        let pairs = frames.windows(2);
        pairs
            .map(|pair| calculate_diff_metrics(&pair[0], &pair[1], W, H).mean_rgb)
            .sum::<f64>()
            / (frames.len() - 1) as f64
    };

    let windy = moved(&capture(&mut eng, 1.0));
    let still = moved(&capture(&mut eng, 0.0));
    eprintln!("cloth-wind mean change per frame: in wind {windy:.6}, still {still:.6}");
    assert!(
        windy >= 0.01 && windy >= still * 3.0,
        "cloth did not move in the wind: {windy:.6} a frame in wind, {still:.6} in still air"
    );
}
