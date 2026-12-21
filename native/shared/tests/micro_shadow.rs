//! Micro-shadowing (renderer/micro_shadow.rs): a material's AO map also occludes direct light.
//!
//! A flat white board faces the camera; its AO map is white with a dark vertical crease (AO 0.1)
//! down the middle. Only the sun lights it (no ambient, no environment, no shadow map), at several
//! angles. With strength 0, the default, every pixel is the same as before; with strength 1 the
//! crease darkens more the lower the sun, and the open board around it keeps its light.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 96;
const BOARD: u64 = 0x0A0C_0831;
const BOARD_NAME: &str = "test_board_crease";
const CREASE_AO: u8 = 26; // 0.1

fn engine_with(size: u32, timestamps: bool) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if adapter.get_info().device_type == gpu::DeviceType::Cpu {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: if timestamps {
            adapter.features()
        } else {
            gpu::Features::empty()
        },
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, size, size));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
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
    r.set_aerial_perspective_strength(0.0);
    r.set_shadows_enabled(false);
    r.load_env_from_hdr(4, 2, &[0.0; 4 * 2 * 3]);
    r.set_env_intensity(0.0);
    Some(eng)
}

/// A 2 m square board at z 0 facing +z, its AO map white with a dark band over the middle
/// third of u.
fn board(r: &mut Renderer) -> MeshData {
    let n = 64usize;
    let mut ao = vec![255u8; n * n * 4];
    for y in 0..n {
        for x in n / 3..2 * n / 3 {
            ao[(y * n + x) * 4..][..3].fill(CREASE_AO);
        }
    }
    let ao_idx =
        r.register_texture_kind_with_color_space(n as u32, n as u32, &ao, false, false, None);
    let v = |[x, y]: [f32; 2]| Vertex3D {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        color: [1.0; 4],
        uv: [(x + 1.0) / 2.0, (1.0 - y) / 2.0],
        joints: [0.0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    MeshData {
        material_name: Some(BOARD_NAME.into()),
        vertices: [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
            .map(v)
            .to_vec()
            .into(),
        secondary_tex_coords: None,
        fabric: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: Some(ao_idx),
        metallic_factor: 0.0,
        roughness_factor: 0.7,
        emissive_factor: [0.0; 3],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: false,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

/// The RGBA screenshot of one frame of the board under a sun whose N.L is `n_dot_l` (tilted
/// toward +x, so the specular lobe stays off the camera's axis).
fn shot(eng: &mut EngineState, n_dot_l: f32) -> (u32, u32, Vec<u8>) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    r.begin_mode_3d(0.0, 0.0, 2.6, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
    let side = (1.0 - n_dot_l * n_dot_l).max(0.0).sqrt();
    r.set_directional_light(
        f64::from(side),
        0.0,
        f64::from(n_dot_l),
        255.0,
        255.0,
        255.0,
        2.0,
    );
    r.draw_model_cached(BOARD, [0.0; 3], 1.0, [1.0; 4]);
    r.screenshot_requested = true;
    eng.end_frame();
    eng.renderer.screenshot_data.take().expect("a screenshot")
}

/// Mean luminance (0..1) of the crease and of the open board on either side, in the middle rows.
fn crease_and_open((w, h, data): &(u32, u32, Vec<u8>)) -> (f32, f32) {
    let (w, h) = (*w as usize, *h as usize);
    let luma = |x: usize, y: usize| {
        let p = &data[(y * w + x) * 4..][..3];
        (f32::from(p[0]) + f32::from(p[1]) + f32::from(p[2])) / (3.0 * 255.0)
    };
    // The board spans about the middle 80 % of the frame; the crease its middle third.
    let mean = |xs: std::ops::Range<f32>| {
        let mut sum = 0.0;
        let mut count = 0.0;
        for y in h * 2 / 5..h * 3 / 5 {
            for x in ((xs.start * w as f32) as usize)..((xs.end * w as f32) as usize) {
                sum += luma(x, y);
                count += 1.0;
            }
        }
        sum / count
    };
    let crease = mean(0.47..0.53);
    let open = (mean(0.20..0.26) + mean(0.74..0.80)) / 2.0;
    (crease, open)
}

const ANGLES: [f32; 4] = [1.0, 0.7, 0.45, 0.25];

#[test]
fn the_ao_crease_shadows_direct_light_and_strength_zero_changes_nothing() {
    let Some(mut eng) = engine_with(SIZE, false) else {
        eprintln!("skip: no GPU device");
        return;
    };
    let mesh = board(&mut eng.renderer);
    assert!(eng.renderer.cache_model_if_static(BOARD, &[mesh]));

    let before: Vec<_> = ANGLES.iter().map(|&a| shot(&mut eng, a)).collect();
    // Strength 0 by a rule, by the default, and a rule that names nothing: byte-identical.
    assert!(eng.renderer.set_material_micro_shadow("_crease", 0.0));
    assert!(eng.renderer.set_material_micro_shadow("_not_this_one", 1.0));
    assert!(eng.renderer.set_micro_shadow_default(0.0));
    for (&a, b) in ANGLES.iter().zip(&before) {
        assert!(
            shot(&mut eng, a) == *b,
            "strength 0 changed the picture at N.L {a}"
        );
    }
    // The rule's 0 wins over a global default of 1.
    assert!(eng.renderer.set_micro_shadow_default(1.0));
    assert_eq!(eng.renderer.material_micro_shadow(BOARD_NAME), 0.0);
    for (&a, b) in ANGLES.iter().zip(&before) {
        assert!(
            shot(&mut eng, a) == *b,
            "a rule of 0 did not exempt the board at N.L {a}"
        );
    }

    let mut on = Vec::new();
    for by_default in [false, true] {
        if by_default {
            // The rule removed: the global default of 1 reaches the board.
            assert!(eng.renderer.set_material_micro_shadow("_crease", -1.0));
            assert!(eng.renderer.set_micro_shadow_default(1.0));
            assert_eq!(eng.renderer.material_micro_shadow(BOARD_NAME), 1.0);
        } else {
            assert!(eng.renderer.set_micro_shadow_default(0.0));
            assert!(eng.renderer.set_material_micro_shadow("_crease", 1.0));
        }
        on = ANGLES
            .iter()
            .map(|&a| shot(&mut eng, a))
            .collect::<Vec<_>>();
        let mut last_ratio = f32::INFINITY;
        for ((&a, b), s) in ANGLES.iter().zip(&before).zip(&on) {
            let (crease_0, open_0) = crease_and_open(b);
            let (crease_1, open_1) = crease_and_open(s);
            let ratio = crease_1 / crease_0;
            println!(
                "default {by_default} N.L {a}: crease {crease_0:.4} -> {crease_1:.4} ({ratio:.3}), \
                 open {open_0:.4} -> {open_1:.4}"
            );
            assert!(crease_0 > 0.05, "the board is not lit at N.L {a}");
            assert!(
                (open_1 - open_0).abs() <= 1.0 / 255.0,
                "the open board changed at N.L {a}"
            );
            if a >= 1.0 {
                assert!(
                    ratio > 0.97,
                    "a sun straight above the crease must still reach it"
                );
            } else {
                assert!(
                    ratio < last_ratio - 0.02,
                    "a lower sun must be shadowed more (N.L {a})"
                );
            }
            last_ratio = ratio;
        }
        assert!(
            last_ratio < 0.4,
            "at N.L 0.25 the crease keeps {last_ratio} of its light"
        );
    }

    // Invalid arguments are refused.
    assert!(!eng.renderer.set_material_micro_shadow("", 1.0));
    assert!(!eng.renderer.set_material_micro_shadow("x", 1.5));
    assert!(!eng.renderer.set_micro_shadow_default(-0.1));

    if let Ok(dir) = std::env::var("BLOOM_MICRO_SHADOW_SHOTS") {
        for (i, (b, s)) in before.iter().zip(&on).enumerate() {
            write_ppm(&format!("{dir}/board_{i}_off.ppm"), b);
            write_ppm(&format!("{dir}/board_{i}_on.ppm"), s);
        }
    }
}

fn write_ppm(path: &str, (w, h, data): &(u32, u32, Vec<u8>)) {
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    for p in data.chunks_exact(4) {
        out.extend_from_slice(&p[..3]);
    }
    std::fs::write(path, out).expect("write a shot");
}

/// The picture pair of an asset with a real AO map (a helmet: vents, seams and panel creases),
/// written for a look, under a low sun: `BLOOM_MICRO_SHADOW_SHOTS=<dir>`.
#[test]
#[ignore = "pictures for a look: run with BLOOM_MICRO_SHADOW_SHOTS"]
fn helmet_pictures() {
    let Ok(dir) = std::env::var("BLOOM_MICRO_SHADOW_SHOTS") else {
        return;
    };
    let Some(mut eng) = engine_with(512, false) else {
        eprintln!("skip: no GPU device");
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/renderer-test/assets/DamagedHelmet.glb");
    let bytes = std::fs::read(&path).expect("the helmet");
    let handle =
        eng.models
            .load_model_with_textures_from_source_path(&bytes, &path, &mut eng.renderer);
    assert!(handle > 0.0);
    let bits = handle.to_bits();
    {
        let model = eng.models.get(handle).expect("resident");
        assert!(eng.renderer.cache_model_if_static_with_transforms(
            bits,
            &model.meshes,
            &model.mesh_transforms,
        ));
    }
    for (i, strength) in [0.0, 1.0].into_iter().enumerate() {
        assert!(eng.renderer.set_micro_shadow_default(strength));
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(20.0, 20.0, 24.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 3.2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 40.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.03);
        r.set_directional_light(0.8, 0.45, 0.4, 255.0, 245.0, 230.0, 3.0);
        r.draw_model_cached(bits, [0.0; 3], 1.0, [1.0; 4]);
        r.screenshot_requested = true;
        eng.end_frame();
        let shot = eng.renderer.screenshot_data.take().expect("a screenshot");
        write_ppm(&format!("{dir}/helmet_{i}.ppm"), &shot);
    }
}

/// The main pass with micro-shadowing at 0 and at 1, in alternating blocks: a 1080p frame filled
/// with the board (one material, its AO map sampled either way). Run alone.
#[test]
#[ignore = "a measurement: run it alone"]
fn measure_the_main_pass() {
    let Some(mut eng) = engine_with(1080, true) else {
        eprintln!("skip: no GPU device");
        return;
    };
    eng.renderer.resize(1920, 1080, 1920, 1080);
    let mesh = board(&mut eng.renderer);
    assert!(eng.renderer.cache_model_if_static(BOARD, &[mesh]));
    let mut labels_shown = false;
    let mut block = |eng: &mut EngineState, strength: f32| -> (f64, f64) {
        assert!(eng.renderer.set_material_micro_shadow("_crease", strength));
        eng.profiler.set_enabled(false);
        eng.profiler.set_enabled(true);
        for _ in 0..60 {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 90.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
            r.set_directional_light(0.6, 0.0, 0.8, 255.0, 255.0, 255.0, 2.0);
            for i in 0..8 {
                r.draw_model_cached(BOARD, [0.0, 0.0, -0.001 * i as f32], 1.0, [1.0; 4]);
            }
            eng.end_frame();
        }
        let rows = eng.profiler.snapshot();
        if !labels_shown {
            labels_shown = true;
            for (l, _, g) in &rows {
                println!("  pass {l}: {g:?}");
            }
        }
        let gpu = |label: &str| {
            rows.iter()
                .find_map(|(l, _, g)| (*l == label).then_some((*g)?))
                .unwrap_or(0.0)
                / 1000.0
        };
        let total: f64 = rows.iter().filter_map(|(_, _, g)| *g).sum::<f64>() / 1000.0;
        (
            gpu(&std::env::var("BLOOM_MAIN_PASS").unwrap_or("main_hdr_pass".into())),
            total,
        )
    };
    block(&mut eng, 0.0);
    block(&mut eng, 1.0);
    let (mut off, mut on) = (Vec::new(), Vec::new());
    for pair in 0..10 {
        if pair % 2 == 0 {
            off.push(block(&mut eng, 0.0));
            on.push(block(&mut eng, 1.0));
        } else {
            on.push(block(&mut eng, 1.0));
            off.push(block(&mut eng, 0.0));
        }
        println!("pair {pair}: 0 {:?}  1 {:?}", off[pair], on[pair]);
    }
    let median = |v: &mut Vec<(f64, f64)>, k: usize| {
        let mut x: Vec<f64> = v.iter().map(|p| if k == 0 { p.0 } else { p.1 }).collect();
        x.sort_by(f64::total_cmp);
        (x[4] + x[5]) / 2.0
    };
    println!(
        "main pass: strength 0 {:.3} ms, strength 1 {:.3} ms; all passes 0 {:.3} ms, 1 {:.3} ms (medians of 10)",
        median(&mut off, 0),
        median(&mut on, 0),
        median(&mut off, 1),
        median(&mut on, 1)
    );
}
