//! The highlight of groomed hair follows its strands at any size.
//!
//! A pixel's step along a strand is far smaller on hair seen from near than from afar. The same
//! hair, eye and sun ten times as large give the same picture, so the same hair at its own size
//! must too.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 256;
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
const HAIR: u64 = 0x4A12_0001;
const RIBBONS: u32 = 24;
const STEPS: u32 = 9;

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
    r.set_env_intensity(0.0);
    r.set_aerial_perspective_strength(0.0);
    r.set_shadows_enabled(false);
    Some(eng)
}

/// Ribbons side by side, 10 cm long and bent towards the eye in the middle. Every third is wound
/// the other way round, so it shows its back.
fn cache_hair(eng: &mut EngineState, handle: u64, scale: f32) {
    let (mut vertices, mut indices) = (Vec::<Vertex3D>::new(), Vec::<u32>::new());
    for ribbon in 0..RIBBONS {
        let base = vertices.len() as u32;
        let x = (ribbon as f32 - (RIBBONS - 1) as f32 * 0.5) * 0.004;
        let hue = ribbon as f32 * 2.399;
        for step in 0..STEPS {
            let v = step as f32 / (STEPS - 1) as f32;
            let bend = (v - 0.5) * 2.0;
            for side in 0..2 {
                vertices.push(Vertex3D {
                    position: [
                        (x + (side as f32 - 0.5) * 0.0038) * scale,
                        (0.05 - 0.1 * v) * scale,
                        0.02 * (1.0 - bend * bend) * scale,
                    ],
                    normal: [0.0, -0.6 * bend, 0.8],
                    color: [
                        0.4 + 0.35 * hue.sin() * (1.0 - v),
                        0.4 + 0.35 * (hue + 2.1).sin() * v,
                        0.2 + 0.6 * v,
                        0.998,
                    ],
                    uv: [side as f32, v],
                    joints: [0.0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                    tangent: [0.0; 4],
                });
            }
        }
        for step in 0..STEPS - 1 {
            let a = base + 2 * step;
            let mut quad = [a, a + 2, a + 1, a + 1, a + 2, a + 3];
            if ribbon % 3 == 2 {
                quad.reverse();
            }
            indices.extend(quad);
        }
    }
    let mesh = MeshData {
        material_name: Some("test_groom_fringe".into()),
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
        roughness_factor: 0.6,
        emissive_factor: [0.0; 3],
        alpha_mode: MaterialAlphaMode::Blend,
        alpha_cutoff: -1.0,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    };
    assert!(eng.renderer.cache_model_if_static(handle, &[mesh]));
}

/// The HDR picture, rgb, of the hair `scale` times as large, from `scale` times as far.
fn render(eng: &mut EngineState, handle: u64, scale: f32) -> Vec<f32> {
    let dir = std::env::temp_dir().join(format!("bloom-strand-direction-{}", std::process::id()));
    let frames = 3;
    for f in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        let eye = [0.05 * scale, 0.03 * scale, 0.4 * scale];
        r.begin_mode_3d(
            eye[0], eye[1], eye[2], 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 18.0, 0.0,
        );
        r.set_directional_light(0.5, 0.6, 0.62, 255.0, 240.0, 220.0, 2.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.2);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(handle, [0.0; 3], 1.0, [1.0, 1.0, 1.0, 1.0]);
        if f + 1 == frames {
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
    body.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[test]
fn the_highlight_follows_the_strands_at_any_size() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    cache_hair(&mut eng, HAIR, 1.0);
    cache_hair(&mut eng, HAIR + 1, 10.0);
    assert!(eng.renderer.set_fiber_material_profile("groom_fringe", 2.0));
    let near = render(&mut eng, HAIR, 1.0);
    let large = render(&mut eng, HAIR + 1, 10.0);
    let (mut sum, mut off, mut pixels) = (0.0f32, 0.0f32, 0);
    for (a, b) in large.chunks_exact(3).zip(near.chunks_exact(3)) {
        if a.iter().sum::<f32>() > 0.02 {
            pixels += 1;
            sum += a.iter().sum::<f32>();
            off += (0..3).map(|c| (a[c] - b[c]).abs()).sum::<f32>();
        }
    }
    println!("{pixels} pixels, off by {:.4}", off / sum);
    assert!(pixels > 5000, "the hair is not in the picture: {pixels}");
    assert!(off < 0.005 * sum, "off by {} of the light", off / sum);
}
