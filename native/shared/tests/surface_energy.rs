//! A surface gives back no more light than it gets (issue 671). A white, glossy dielectric plane
//! (F0 0.04) is lit by one sun at a time from 144 directions spread by cosine over the sky above it,
//! and read in linear light (the HDR capture) at the middle of the picture. Summed with the cosine
//! weights, that is its directional albedo under an even sky: at most 1 from every view.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};
use std::f32::consts::PI;

const SIZE: u32 = 64;
const PLANE: u64 = 0x671_0001;

fn engine() -> Option<EngineState> {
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
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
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
    r.set_aerial_perspective_strength(0.0);
    r.set_shadows_enabled(false);
    // no sky: the suns alone
    r.load_env_from_hdr(4, 2, &[0.0; 4 * 2 * 3]);
    r.set_env_intensity(0.0);
    Some(eng)
}

/// A 100 m square in the xy plane, its normal +z, white.
fn plane(roughness: f32) -> MeshData {
    let v = |x: f32, y: f32| Vertex3D {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        color: [1.0; 4],
        uv: [0.0; 2],
        joints: [0.0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    MeshData {
        material_name: Some("white".into()),
        vertices: vec![
            v(-50.0, -50.0),
            v(50.0, -50.0),
            v(50.0, 50.0),
            v(-50.0, 50.0),
        ]
        .into(),
        secondary_tex_coords: None,
        fabric: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: roughness,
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

/// The plane's radiance at the middle of the picture, seen from `above` degrees over it, under a
/// sun toward `l` of irradiance 1 (linear, the HDR capture).
fn radiance(eng: &mut EngineState, handle: u64, above: f32, l: [f32; 3]) -> f32 {
    let dir = std::env::temp_dir().join(format!("bloom-energy-{}-{handle}", std::process::id()));
    let a = above.to_radians();
    let eye = [0.0, -10.0 * a.cos(), 10.0 * a.sin()];
    for f in 0..2 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(
            eye[0], eye[1], eye[2], 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0,
        );
        r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
        r.set_directional_light(
            l[0] as f64,
            l[1] as f64,
            l[2] as f64,
            255.0,
            255.0,
            255.0,
            1.0,
        );
        r.draw_model_cached(handle, [0.0; 3], 1.0, [1.0; 4]);
        if f == 1 {
            r.screenshot_requested = true;
            r.pending_quality_capture_dir = Some(dir.to_string_lossy().into_owned());
        }
        eng.end_frame();
    }
    let data = std::fs::read(dir.join("hdr-scene.pfm")).expect("HDR capture");
    let _ = std::fs::remove_dir_all(&dir);
    let body = data
        .splitn(4, |b| *b == b'\n')
        .nth(3)
        .expect("a PFM header");
    let values: Vec<f32> = body
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let n = SIZE as usize;
    let k = ((n / 2) * n + n / 2) * 3;
    (values[k] + values[k + 1] + values[k + 2]) / 3.0
}

/// Directional albedo under an even sky: suns spread by cosine (stratified), each read as
/// radiance / cos, the mean times pi.
fn albedo(eng: &mut EngineState, handle: u64, above: f32) -> f32 {
    let (rings, per_ring) = (12, 12);
    let mut sum = 0.0;
    for i in 0..rings {
        for j in 0..per_ring {
            let u = (i as f32 + 0.5) / rings as f32;
            let phi = 2.0 * PI * (j as f32 + 0.5 * (i % 2) as f32) / per_ring as f32;
            // cosine-weighted: sin(theta) = sqrt(u)
            let s = u.sqrt();
            let c = (1.0 - u).sqrt();
            let l = [s * phi.cos(), s * phi.sin(), c];
            sum += radiance(eng, handle, above, l) / c;
        }
    }
    PI * sum / (rings * per_ring) as f32
}

/// (Two minutes in release: 864 frames, each with an HDR capture. Run by name.)
#[test]
#[ignore]
fn a_white_glossy_surface_gives_back_no_more_than_it_gets() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU device");
        return;
    };
    let mut rows = Vec::new();
    for (k, roughness) in [0.2f32, 0.5].into_iter().enumerate() {
        let handle = PLANE + k as u64;
        assert!(eng
            .renderer
            .cache_model_if_static(handle, &[plane(roughness)]));
        let a: Vec<f32> = [80.0f32, 24.0, 9.0]
            .iter()
            .map(|&above| albedo(&mut eng, handle, above))
            .collect();
        rows.push((roughness, a));
    }
    for (r, a) in &rows {
        println!("roughness {r}: albedo from 80, 24, 9 degrees above: {a:.3?}");
    }
    for (r, a) in &rows {
        for (above, v) in [80.0, 24.0, 9.0].iter().zip(a) {
            assert!(
                *v <= 1.02,
                "roughness {r}, seen {above} degrees above: gives back {v:.3} of the light it gets"
            );
        }
    }
}

/// Cost, run by name: the main pass's GPU time at 1920 x 1080 with a sun and 16 lamps over a field
/// of boxes (each lamp's diffuse now takes one more table lookup), printed over three windows.
#[test]
#[ignore]
fn diffuse_coupling_cost_at_1080p() {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
    else {
        return;
    };
    let Ok((device, queue)) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        // (with the adapter's features: GPU timestamps)
        required_features: adapter.features(),
        ..Default::default()
    })) else {
        return;
    };
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, 1920, 1080));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    assert!(eng.renderer.cache_model_if_static(PLANE, &[plane(0.4)]));
    eng.profiler.set_enabled(true);
    eng.profiler.set_serial_passes(Some(true));
    let frame = |eng: &mut EngineState| {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(20.0, 20.0, 30.0, 255.0);
        r.begin_mode_3d(0.0, -20.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 60.0, 0.0);
        r.set_directional_light(0.3, -0.5, 0.8, 255.0, 250.0, 240.0, 2.0);
        for k in 0..16 {
            let x = (k % 4) as f32 * 8.0 - 12.0;
            let y = (k / 4) as f32 * 8.0 - 12.0;
            r.add_point_light(x, y, 2.0, 12.0, 1.0, 0.8, 0.6, 5.0);
        }
        r.draw_model_cached(PLANE, [0.0; 3], 1.0, [1.0; 4]);
        for k in 0..64 {
            let x = (k % 8) as f64 * 4.0 - 14.0;
            let y = (k / 8) as f64 * 4.0 - 14.0;
            r.draw_cube(x, y, 1.0, 1.5, 1.5, 2.0, 200.0, 190.0, 180.0, 255.0);
        }
        eng.end_frame();
    };
    for _ in 0..30 {
        frame(&mut eng);
    }
    // In one run, the coupling on and off in alternate blocks of 24 frames (the first 8 of each
    // block left out: timestamps arrive a few frames late), so a change of the machine's load hits
    // both alike.
    let main_ms = |eng: &mut EngineState| {
        eng.profiler
            .snapshot()
            .iter()
            .find_map(|(l, _, g)| (*l == "main_hdr_pass").then_some(*g))
            .flatten()
            .map_or(f64::NAN, |us| us / 1000.0)
    };
    let (mut on, mut off) = (Vec::new(), Vec::new());
    for block in 0..80 {
        let coupled = block % 2 == 0;
        eng.renderer.set_diffuse_coupling_study(!coupled);
        for _ in 0..8 {
            frame(&mut eng);
        }
        eng.profiler.set_enabled(false);
        eng.profiler.set_enabled(true);
        for _ in 0..16 {
            frame(&mut eng);
        }
        let ms = main_ms(&mut eng);
        if coupled {
            on.push(ms)
        } else {
            off.push(ms)
        }
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let diffs: Vec<f64> = on.iter().zip(&off).map(|(a, b)| a - b).collect();
    let (mo, mf) = (median(&mut on.clone()), median(&mut off.clone()));
    let mut d = diffs.clone();
    d.sort_by(f64::total_cmp);
    let (q1, q3) = (d[d.len() / 4], d[d.len() * 3 / 4]);
    println!(
        "main_hdr_pass at 1080p, a sun and 16 lamps, 40 alternated blocks each: coupled {mo:.3} ms, \
         as before {mf:.3} ms; per-pair difference median {:.3} ms (quartiles {q1:.3} to {q3:.3})",
        d[d.len() / 2]
    );
}
