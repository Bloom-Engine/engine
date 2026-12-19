//! A change of the render scale alone (what a quality governor does in play) makes only the
//! render-resolution targets again: the shadow maps stay as they were drawn, where a resize of the
//! window redraws them. 200 shadowed static models on a ground; the frame after each change is
//! timed against the frames before it (printed, not judged: the machine is shared).

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const BLOCK: u64 = 0x5CA_0001;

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
        required_features: adapter.features(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, 640, 360));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.set_taa_enabled(false);
    Some(eng)
}

fn mesh(name: &str, color: [f32; 4], x0: f32, cells: u32) -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for j in 0..=cells {
        for i in 0..=cells {
            vertices.push(Vertex3D {
                position: [x0 + i as f32 / cells as f32, j as f32 / cells as f32, 0.0],
                normal: [0.0, 0.0, 1.0],
                color,
                uv: [0.0; 2],
                joints: [0.0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
    }
    for j in 0..cells {
        for i in 0..cells {
            let a = j * (cells + 1) + i;
            let b = a + cells + 1;
            indices.extend_from_slice(&[a, a + 1, b + 1, a, b + 1, b]);
        }
    }
    MeshData {
        material_name: Some(name.into()),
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
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

fn frame(eng: &mut EngineState) -> f64 {
    let start = std::time::Instant::now();
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(90.0, 120.0, 160.0, 255.0);
    r.begin_mode_3d(0.0, 6.0, 18.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
    r.set_directional_light(0.4, -1.0, 0.3, 255.0, 255.0, 255.0, 2.0);
    for k in 0..200 {
        let at = [
            (k % 20) as f32 * 1.6 - 16.0,
            0.0,
            (k / 20) as f32 * -1.6 + 4.0,
        ];
        r.draw_model_cached(BLOCK, at, 1.0, [1.0; 4]);
    }
    eng.end_frame();
    start.elapsed().as_secs_f64() * 1000.0
}

#[test]
fn a_render_scale_change_keeps_the_shadow_maps() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(true);
    eng.renderer.set_taa_enabled(true);
    eng.renderer.set_render_scale(0.75);
    assert!(eng
        .renderer
        .cache_model_if_static(BLOCK, &[mesh("block", [0.7, 0.6, 0.5, 1.0], 0.0, 24)]));
    for _ in 0..20 {
        frame(&mut eng);
    }
    assert!(
        eng.renderer.shadow_map.rendered_light_vps.is_some(),
        "the cascades were never drawn"
    );
    let mut steady = Vec::new();
    let mut after = Vec::new();
    for (n, scale) in [0.7f32, 0.75, 0.6, 0.75, 0.5, 0.75].into_iter().enumerate() {
        for _ in 0..8 {
            steady.push(frame(&mut eng));
        }
        let start = std::time::Instant::now();
        eng.renderer.set_render_scale(scale);
        let set = start.elapsed().as_secs_f64() * 1000.0;
        assert!(
            eng.renderer.shadow_map.rendered_light_vps.is_some(),
            "change {n} (to {scale}) threw away the drawn shadow maps"
        );
        let next = frame(&mut eng);
        after.push((set, next));
    }
    steady.sort_by(f64::total_cmp);
    eprintln!(
        "render scale changes: (set ms, next frame ms) {after:.1?}; steady frame median {:.1} ms",
        steady[steady.len() / 2]
    );
    // A new window size still redraws them.
    eng.renderer.resize(800, 450, 800, 450);
    assert!(
        eng.renderer.shadow_map.rendered_light_vps.is_none(),
        "a window resize kept the shadow maps drawn for the old aspect"
    );
}
