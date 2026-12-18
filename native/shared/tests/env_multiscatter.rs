//! The environment's specular on a rough non-metal against the single-scatter integral.
//!
//! A flat black dielectric faces the camera under an even sky. Black, so all it sends back is
//! specular; even, so the prefiltered sky is the sky at every roughness. Then what it reflects,
//! as a share of the sky, is the GGX single-scatter energy with Fresnel (integrated here on the
//! CPU, as the BRDF table is) plus the multi-scatter term. For a dielectric the second is small
//! (Fdez-Aguera 2019: a few per cent at most), so the whole must stay near the first. The sky is
//! measured on a white mirror (a metal at roughness 0) in the same light.
//!
//! The former term weighted the multi-scatter part by the energy of a white metal instead of the
//! material's own: a rough non-metal then reflected up to twice the single-scatter energy.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 128;
const PLANE: u64 = 0x4A13_0001;
/// The sky's radiance: low, so the soft knee on bright reflections (`cap2` in the scene
/// shader) takes off under 1.3 % from the mirror and nothing from the dielectric.
const SKY: f32 = 0.05;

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
    r.set_env_intensity(1.0);
    let (w, h) = (64u32, 32u32);
    r.load_env_from_hdr(w, h, &vec![SKY; (w * h * 3) as usize]);
    Some(eng)
}

/// What the middle of the plane sends back, as a share of the sky.
fn reflected(eng: &mut EngineState, white: f32, roughness: f32, metallic: f32) -> f32 {
    let vertices: Vec<Vertex3D> = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
        .iter()
        .map(|p: &[f32; 2]| Vertex3D {
            position: [p[0], p[1], 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [white, white, white, 1.0],
            uv: [0.0; 2],
            joints: [0.0; 4],
            weights: [0.0; 4],
            tangent: [1.0, 0.0, 0.0, 1.0],
        })
        .collect();
    let mesh = MeshData {
        material_name: None,
        vertices: vertices.into(),
        indices: vec![0, 1, 2, 0, 2, 3],
        secondary_tex_coords: None,
        fabric: None,
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: metallic,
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
    };
    static HANDLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let handle = PLANE + HANDLES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    assert!(eng.renderer.cache_model_if_static(handle, &[mesh]));
    let dir = std::env::temp_dir().join(format!(
        "bloom-env-multiscatter-{}-{handle}",
        std::process::id()
    ));
    for f in 0..3 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 20.0, 0.0);
        r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
        r.draw_model_cached(handle, [0.0; 3], 1.0, [1.0; 4]);
        if f == 2 {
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
    let image: Vec<f32> = body
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mid = SIZE as usize / 2;
    let mut sum = 0.0;
    for y in mid - 4..mid + 4 {
        for x in mid - 4..mid + 4 {
            let i = (y * SIZE as usize + x) * 3;
            sum += image[i..i + 3].iter().sum::<f32>() / 3.0;
        }
    }
    let out = sum / 64.0;
    // Undo the soft knee, out = raw / (1 + raw / 4).
    out / (1.0 - out / 4.0) / SKY
}

/// GGX single-scatter energy with Schlick's Fresnel for `f0`, looking along the normal: the
/// BRDF table's integral (`renderer/brdf_lut.rs`: alpha = roughness², k = roughness² / 2).
fn single_scatter(f0: f32, roughness: f32) -> f32 {
    let samples = 1 << 16;
    let a = roughness * roughness;
    let k = roughness * roughness / 2.0;
    let mut sum = 0.0f64;
    for i in 0..samples {
        let u = (i as f32 + 0.5) / samples as f32;
        let cos_h = ((1.0 - u) / (1.0 + (a * a - 1.0) * u)).sqrt();
        // v = n, so v.h = n.h and l makes twice the angle with n.
        let n_dot_l = 2.0 * cos_h * cos_h - 1.0;
        if n_dot_l <= 0.0 {
            continue;
        }
        let g = (1.0 / (1.0 - k + k)) * n_dot_l / (n_dot_l * (1.0 - k) + k);
        let g_vis = g; // g * v.h / (n.h * n.v), with v.h = n.h and n.v = 1
        let fresnel = f0 + (1.0 - f0) * (1.0 - cos_h).powi(5);
        sum += (fresnel * g_vis) as f64;
    }
    (sum / samples as f64) as f32
}

#[test]
fn a_rough_non_metal_reflects_about_its_single_scatter_energy() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let mirror = reflected(&mut eng, 1.0, 0.0, 1.0);
    println!("white mirror: {mirror:.4} of the sky");
    assert!(
        (mirror - 1.0).abs() < 0.08,
        "the sky is not where it should be: {mirror}"
    );
    for roughness in [0.3, 0.5, 0.7, 0.85, 0.95] {
        let measured = reflected(&mut eng, 0.0, roughness, 0.0) / mirror;
        let single = single_scatter(0.04, roughness);
        println!(
            "roughness {roughness}: reflects {measured:.4}, single scatter {single:.4}, ratio {:.3}",
            measured / single
        );
        assert!(
            measured < single * 1.08 && measured > single * 0.9,
            "roughness {roughness}: {measured:.4} against {single:.4}"
        );
    }
}

/// A white non-metal in an even white sky gives back no more than the sky (a furnace).
#[test]
fn a_white_non_metal_gives_back_no_more_than_the_sky() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let mirror = reflected(&mut eng, 1.0, 0.0, 1.0);
    for roughness in [0.1, 0.3, 0.5, 0.7, 0.85, 1.0] {
        let total = reflected(&mut eng, 1.0, roughness, 0.0) / mirror;
        println!("furnace, roughness {roughness}: {total:.4} of the sky");
        assert!(total < 1.02, "roughness {roughness}: {total:.4}");
    }
}
