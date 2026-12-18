//! A figure (a skinned caster) walking away from a lamp at night casts its shadow from the lamp
//! over the lamp's whole range: the shadow fades as the light does and does not switch off part
//! of the way (it stopped at 75 % of the range, as for a rigid moving prop, and a walker's shadow
//! vanished from one step to the next). Seen from above; `BLOOM_KEEP_LAMP=<dir>` keeps the frames.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const W: u32 = 640;
const H: u32 = 360;
const FIGURE: u64 = 0xF1_0001;
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
/// The lamp: a metre up at the origin, 10 m range.
const LAMP: [f32; 3] = [0.0, 1.0, 0.0];
const RANGE: f32 = 10.0;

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
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, W, H));
    eng.renderer.set_taa_enabled(false);
    eng.renderer.set_render_scale(1.0);
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_manual_exposure(1.0);
    if !eng.renderer.set_local_light_shadows(4, 512) {
        return None;
    }
    Some(eng)
}

/// A box with every vertex on joint 0: a skinned caster, 0.3 m deep toward the lamp, 0.5 m wide,
/// 1.8 m tall, its near face at x = 0.
fn cache_figure(eng: &mut EngineState) {
    let (lo, hi) = ([0.0f32, 0.0, -0.25], [0.3f32, 1.8, 0.25]);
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
                weights: [1.0, 0.0, 0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
        if sign > 0.0 {
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }
    assert!(eng.renderer.cache_model_if_static(
        FIGURE,
        &[MeshData {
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
            roughness_factor: 1.0,
            emissive_factor: [0.0; 3],
            alpha_mode: MaterialAlphaMode::Opaque,
            alpha_cutoff: 0.0,
            alpha_coverage_mips: false,
            double_sided: false,
            transmission: Default::default(),
            layered_pbr: Default::default(),
            texture_params: Default::default(),
            morph: None,
        }]
    ));
    assert!(eng.renderer.is_model_skinned(FIGURE));
}

/// The ground from above at night, lit by the lamp alone, the figure (if any) at `x`: luminance
/// per pixel, as displayed (0 to 1).
fn frame(eng: &mut EngineState, figure: Option<f32>) -> Vec<f32> {
    let mut shot = None;
    for i in 0..4 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(
            7.0, 14.0, 0.0, 7.0, 0.0, 0.0, 0.0, 0.0, -1.0, 50.0, 0.0,
        );
        r.set_directional_light(0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        r.set_ambient_light(0.0, 0.0, 0.0, 0.0);
        r.add_point_light_with_shadow(
            LAMP[0], LAMP[1], LAMP[2], RANGE, 1.0, 0.9, 0.7, 400.0,
        );
        r.draw_plane(7.0, 0.0, 0.0, 30.0, 30.0, 200.0, 200.0, 200.0, 255.0);
        if let Some(x) = figure {
            r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
            r.draw_model_cached_skinned(FIGURE, [x, 0.0, 0.0], 1.0, [0.6, 0.5, 0.4, 1.0]);
        }
        r.screenshot_requested = i == 3;
        eng.end_frame();
        if i == 3 {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    let pic = shot.expect("no screenshot").2;
    if let (Some(dir), Some(x)) = (std::env::var_os("BLOOM_KEEP_LAMP"), figure) {
        let rgba: Vec<u8> = pic.chunks(4).flat_map(|p| [p[2], p[1], p[0], 255]).collect();
        let path = std::path::Path::new(&dir).join(format!("figure_{x:04.1}.png"));
        image::save_buffer(&path, &rgba, W, H, image::ColorType::Rgba8).unwrap();
    }
    // BGRA
    pic.chunks(4)
        .map(|p| (0.0722 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.2126 * p[2] as f32) / 255.0)
        .collect()
}

#[test]
fn a_walking_figure_casts_from_a_lamp_until_its_light_ends() {
    let Some(mut eng) = engine() else {
        return;
    };
    cache_figure(&mut eng);
    let ground = frame(&mut eng, None);
    // Ground the lamp still lights visibly; the figure's own top (0.15 m², about 110 pixels at
    // this height) is in every count.
    let lit = 6.0 / 255.0;
    let mut wrong = Vec::new();
    for x in [3.0f32, 5.0, 6.5, 7.6, 8.2, 8.8, 9.4] {
        let with = frame(&mut eng, Some(x));
        let shadow = ground
            .iter()
            .zip(&with)
            .filter(|&(&g, &w)| g > lit && w < 0.5 * g)
            .count();
        let reach = x / RANGE;
        eprintln!("figure at {x:.1} m ({:.0} % of the range): {shadow} pixels darkened", reach * 100.0);
        // Up to 88 % of the range the lamp still lights the ground behind the figure well enough
        // for the shadow to show; beyond, it is too faint to count.
        if reach <= 0.88 && shadow < 300 {
            wrong.push(format!(
                "the figure at {x} m ({:.0} % of the lamp's range) casts no shadow ({shadow} pixels)",
                reach * 100.0
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
