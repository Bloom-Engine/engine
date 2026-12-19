//! A figure (a skinned caster) walking away from a lamp at night is drawn into the lamp's shadow
//! cube over the lamp's whole range: its shadow fades as the light does and does not switch off
//! part of the way (it stopped at 75 % of the range, as for a rigid moving prop, and a walker's
//! shadow vanished from one step to the next). Checked by the triangles drawn into the cube at
//! each step; the frames, seen from above, are kept with `BLOOM_KEEP_LAMP=<dir>`.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData, ModelManager};
use bloom_shared::renderer::{Renderer, Vertex3D};

const W: u32 = 640;
const H: u32 = 360;
const FIGURE: u64 = 0xF1_0001;
/// The ground: a 30 m slab, a static model (a receiver of the lamp's shadows).
const GROUND: u64 = 0xF1_0002;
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
        eprintln!("skip: a CPU adapter");
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: adapter.features(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, W, H));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.set_taa_enabled(false);
    eng.renderer.set_render_scale(1.0);
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_manual_exposure(1.0);
    eng.renderer.set_shadows_enabled(true);
    if !eng.renderer.set_local_light_shadows(4, 512) {
        eprintln!("skip: no local-light shadows on this device");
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
    let mut models = ModelManager::new();
    let slab = models.gen_mesh_cube(30.0, 0.1, 30.0);
    assert!(eng
        .renderer
        .cache_model_data(GROUND, models.get(slab).expect("the slab")));
}

/// The ground from above at night, lit by the lamp alone, the figure (if any) at `x`, stepping on
/// the spot (so it is a moving caster): luminance per pixel as displayed (0 to 1), and the
/// triangles drawn into the lamp's shadow cube over the last ten frames.
fn frame(eng: &mut EngineState, figure: Option<f32>) -> (Vec<f32>, u64) {
    let mut shot = None;
    let mut triangles = 0;
    // (a light's shadow fades in over twelve frames when its casters change)
    for i in 0..30 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(7.0, 14.0, 0.0, 7.0, 0.0, 0.0, 0.0, 0.0, -1.0, 50.0, 0.0);
        r.set_directional_light(0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        r.set_ambient_light(0.0, 0.0, 0.0, 0.0);
        r.add_point_light_with_shadow(LAMP[0], LAMP[1], LAMP[2], RANGE, 1.0, 0.9, 0.7, 60.0);
        r.draw_model_cached(GROUND, [7.0, -0.05, 0.0], 1.0, [0.8, 0.8, 0.8, 1.0]);
        if let Some(x) = figure {
            // A skinned draw stands where its joints put it: the walk is the joint's
            // translation, with a step's small bob every frame.
            let mut joint = IDENTITY;
            joint[3][0] = x;
            joint[3][1] = (i as f32 * 0.7).sin() * 0.01;
            r.set_joint_matrices_scaled(0x10_0001, &[joint], 1.0, [0.0; 3], 0.0, 1.0);
            r.draw_model_cached_skinned(FIGURE, [0.0; 3], 1.0, [0.6, 0.5, 0.4, 1.0]);
        }
        r.screenshot_requested = i == 29;
        eng.end_frame();
        if i >= 20 {
            triangles += eng.renderer.local_light_shadow_triangles();
        }
        if i == 29 {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    let pic = shot.expect("no screenshot").2;
    if let (Some(dir), Some(x)) = (std::env::var_os("BLOOM_KEEP_LAMP"), figure) {
        let rgba: Vec<u8> = pic
            .chunks(4)
            .flat_map(|p| [p[2], p[1], p[0], 255])
            .collect();
        let path = std::path::Path::new(&dir).join(format!("figure_{x:04.1}.png"));
        image::save_buffer(&path, &rgba, W, H, image::ColorType::Rgba8).unwrap();
    }
    // BGRA
    let lum = pic
        .chunks(4)
        .map(|p| (0.0722 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.2126 * p[2] as f32) / 255.0)
        .collect();
    (lum, triangles)
}

#[test]
fn a_walking_figure_casts_from_a_lamp_until_its_light_ends() {
    let Some(mut eng) = engine() else {
        return;
    };
    cache_figure(&mut eng);
    let (ground, _) = frame(&mut eng, None);
    // Ground the lamp still lights visibly; the figure's own top (0.15 m², about 110 pixels at
    // this height) is in every count.
    let lit = 6.0 / 255.0;
    let mut wrong = Vec::new();
    for x in [3.0f32, 5.0, 6.5, 7.6, 8.2, 8.8, 9.4] {
        let (with, triangles) = frame(&mut eng, Some(x));
        let shadow = ground
            .iter()
            .zip(&with)
            .filter(|&(&g, &w)| g > lit && w < 0.5 * g)
            .count();
        let reach = x / RANGE;
        eprintln!(
            "figure at {x:.1} m ({:.0} % of the range): {triangles} triangles in the lamp's cube, {shadow} pixels darkened",
            reach * 100.0
        );
        // Its near face is inside the range everywhere here: it is drawn into the lamp's cube.
        if triangles == 0 {
            wrong.push(format!(
                "the figure at {x} m ({:.0} % of the lamp's range) is not drawn into its shadow",
                reach * 100.0
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
