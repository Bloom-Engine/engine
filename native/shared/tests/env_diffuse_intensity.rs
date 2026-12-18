//! `set_env_diffuse_intensity` (light_config key 14): the environment's diffuse light on its own.
//! Under a procedural sky, no sun and no ambient, a rough grey box takes the sky's diffuse light and
//! a metal box only its reflection: taking the diffuse light away darkens the grey box and leaves
//! the metal one and the sky as they were; the default is the picture as before.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const W: u32 = 320;
const H: u32 = 180;
const ROUGH: u64 = 0xED_0001;
const METAL: u64 = 0xED_0002;

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, W, H));
    eng.renderer.set_taa_enabled(false);
    eng.renderer.set_render_scale(1.0);
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_manual_exposure(4.0);
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(0.3, 0.6, 0.4, 1.0);
    Some(eng)
}

/// A 1.2 m box at the origin, one material.
fn box_mesh(metallic: f32, roughness: f32) -> MeshData {
    let (lo, hi) = ([-0.6f32; 3], [0.6f32; 3]);
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for (axis, sign) in [
        (0, -1.0f32),
        (0, 1.0),
        (1, -1.0),
        (1, 1.0),
        (2, -1.0),
        (2, 1.0),
    ] {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let base = vertices.len() as u32;
        let mut normal = [0.0f32; 3];
        normal[axis] = sign;
        for (a, b) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            let mut p = [0.0f32; 3];
            p[axis] = if sign > 0.0 { hi[axis] } else { lo[axis] };
            p[u] = if a == 0 { lo[u] } else { hi[u] };
            p[v] = if b == 0 { lo[v] } else { hi[v] };
            vertices.push(Vertex3D {
                position: p,
                normal,
                color: [1.0; 4],
                uv: [0.0; 2],
                joints: [0.0; 4],
                weights: [0.0; 4],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
        if sign > 0.0 {
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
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
    }
}

/// The picture (BGRA) with the diffuse intensity set first if `diffuse` is given.
fn picture(diffuse: Option<f32>) -> Option<Vec<u8>> {
    let mut eng = engine()?;
    if let Some(d) = diffuse {
        assert!(eng.renderer.light_config(14, d));
    }
    assert!(eng
        .renderer
        .cache_model_if_static(ROUGH, &[box_mesh(0.0, 1.0)]));
    assert!(eng
        .renderer
        .cache_model_if_static(METAL, &[box_mesh(1.0, 0.25)]));
    let mut shot = None;
    // (60 frames: the sky's lighting settles over the first ones)
    for i in 0..60 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 1.5, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.set_directional_light(0.3, 0.6, 0.4, 255.0, 255.0, 255.0, 0.0);
        r.set_ambient_light(0.0, 0.0, 0.0, 0.0);
        r.draw_model_cached(ROUGH, [-1.0, 0.6, 0.0], 1.0, [0.7, 0.7, 0.7, 1.0]);
        r.draw_model_cached(METAL, [1.0, 0.6, 0.0], 1.0, [0.9, 0.9, 0.9, 1.0]);
        r.screenshot_requested = i == 59;
        eng.end_frame();
        if i == 59 {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    let pic = shot.expect("no screenshot").2;
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_ENV_DIFFUSE") {
        let rgba: Vec<u8> = pic
            .chunks(4)
            .flat_map(|p| [p[2], p[1], p[0], 255])
            .collect();
        let name = format!(
            "env_diffuse_{}.png",
            diffuse.map_or("default".into(), |d| format!("{d:.2}"))
        );
        image::save_buffer(
            std::path::Path::new(&dir).join(name),
            &rgba,
            W,
            H,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
    Some(pic)
}

/// Mean 8-bit luminance over a box of the picture, as fractions of its width and height.
fn mean(pic: &[u8], x0: f32, x1: f32, y0: f32, y1: f32) -> f64 {
    let (mut s, mut n) = (0.0, 0.0);
    for y in (y0 * H as f32) as u32..(y1 * H as f32) as u32 {
        for x in (x0 * W as f32) as u32..(x1 * W as f32) as u32 {
            let i = ((y * W + x) * 4) as usize;
            s += 0.0722 * pic[i] as f64 + 0.7152 * pic[i + 1] as f64 + 0.2126 * pic[i + 2] as f64;
            n += 1.0;
        }
    }
    s / n
}

#[test]
fn the_environment_diffuse_light_is_scaled_on_its_own() {
    let Some(default) = picture(None) else {
        return;
    };
    // Following the environment's intensity (1 by default) is the default. Two renders of one scene
    // are not byte-identical here (a level in a few hundred bytes, and now and then a small patch
    // further off), so: fewer than half a percent of the pixels off by more than 2 levels. Colour
    // only (the fourth byte carries the composite's weight).
    let off = |a: &[u8], b: &[u8]| {
        let n = a
            .chunks(4)
            .zip(b.chunks(4))
            .filter(|(p, q)| (0..3).any(|k| (p[k] as i32 - q[k] as i32).abs() > 2))
            .count();
        n as f64 / (a.len() / 4) as f64
    };
    let d = off(&picture(Some(-1.0)).unwrap(), &default);
    assert!(
        d < 0.005,
        "a negative value is not the default ({:.1} % of the pixels)",
        d * 100.0
    );
    let d = off(&picture(Some(1.0)).unwrap(), &default);
    assert!(
        d < 0.005,
        "the environment's own intensity is not the default ({:.1} % of the pixels)",
        d * 100.0
    );
    let none = picture(Some(0.0)).unwrap();
    // (the rough box left of the middle, the metal one right of it, the sky at the top)
    let rough = |p: &[u8]| mean(p, 0.30, 0.40, 0.45, 0.60);
    let metal = |p: &[u8]| mean(p, 0.60, 0.70, 0.45, 0.60);
    let sky = |p: &[u8]| mean(p, 0.0, 1.0, 0.0, 0.12);
    eprintln!(
        "rough box {:.1} -> {:.1}, metal box {:.1} -> {:.1}, sky {:.1} -> {:.1}",
        rough(&default),
        rough(&none),
        metal(&default),
        metal(&none),
        sky(&default),
        sky(&none)
    );
    assert!(
        rough(&none) < 0.5 * rough(&default),
        "without the diffuse light the rough box keeps {:.1} of {:.1}",
        rough(&none),
        rough(&default)
    );
    assert!(
        (metal(&none) - metal(&default)).abs() < 1.0,
        "the metal box changed with the diffuse light: {:.1} -> {:.1}",
        metal(&default),
        metal(&none)
    );
    assert!(
        (sky(&none) - sky(&default)).abs() < 0.5,
        "the sky changed with the diffuse light"
    );
}
