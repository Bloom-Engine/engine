//! A skinned model's ray-scene proxy (`renderer::RAY_PROXY_MATERIAL`, a mesh whose material is
//! named `_ray_proxy`): only the ray scene draws it, and with it the model's other meshes stay out
//! of the ray scene. A neutral figure: a green grid, and a red quad off to its side as the proxy.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const WITH_PROXY: u64 = 0x9A0_0001;
const WITHOUT_PROXY: u64 = 0x9A0_0002;

fn engine() -> Option<EngineState> {
    // (bgpu counts its builds and refits only when asked, before the device is made)
    std::env::set_var("BLOOM_PASS_STATS", "1");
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
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, 256, 256));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.set_taa_enabled(false);
    eng.renderer.set_ssgi_enabled(true);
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

/// `frames` frames of the model `handle`, posed anew each frame; the last picture, and the meshes
/// built and refitted for the ray scene over them.
/// The last frame's picture, and the skinned meshes in the ray scene summed over the frames: this
/// engine's own count (the process-wide build totals also took the other tests' builds).
fn draw(eng: &mut EngineState, handle: u64, frames: u32) -> (Vec<u8>, u64) {
    let mut meshes = 0;
    let mut picture = None;
    for f in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.5, 0.5, 3.0, 0.5, 0.5, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.5);
        r.set_directional_light(0.2, 0.4, 1.0, 255.0, 255.0, 255.0, 2.0);
        let mut pose = [[0.0f32; 4]; 4];
        pose[0][0] = 1.0;
        pose[1][1] = 1.0;
        pose[2][2] = 1.0;
        pose[3] = [0.0, (f as f32 * 0.3).sin() * 0.01, 0.0, 1.0];
        r.set_joint_matrices_scaled(0x9A1_0000, &[pose], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(handle, [0.0; 3], 1.0, [1.0; 4]);
        r.screenshot_requested = f + 1 == frames;
        eng.end_frame();
        meshes += eng.renderer.ray_scene_skinned_meshes() as u64;
        if f + 1 == frames {
            picture = eng.renderer.screenshot_data.take();
        }
    }
    (picture.expect("a headless picture").2, meshes)
}

#[test]
fn only_the_ray_scene_draws_a_proxy_and_the_figure_leaves_it() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU device");
        return;
    };
    // The figure (a 40 x 40 grid) and, beside it, the proxy (one quad).
    let figure = mesh("figure", [0.1, 0.9, 0.1, 1.0], 0.0, 40);
    let proxy = mesh(
        bloom_shared::renderer::RAY_PROXY_MATERIAL,
        [0.9, 0.1, 0.1, 1.0],
        1.2,
        1,
    );
    let plain = mesh("not a proxy", [0.9, 0.1, 0.1, 1.0], 1.2, 1);
    assert!(eng
        .renderer
        .cache_model_if_static(WITH_PROXY, &[figure.clone(), proxy]));
    assert!(eng
        .renderer
        .cache_model_if_static(WITHOUT_PROXY, &[figure, plain]));
    let red = |rgba: &[u8]| {
        rgba.chunks_exact(4)
            // (red in the first byte, or the third where the surface is BGRA)
            .filter(|p| p[0].max(p[2]) > p[1].saturating_add(60))
            .count()
    };
    let (picture, meshes) = draw(&mut eng, WITHOUT_PROXY, 30);
    let (proxied, proxy_meshes) = draw(&mut eng, WITH_PROXY, 30);
    eprintln!(
        "ray scene skinned meshes over 30 frames: {meshes} without the proxy, {proxy_meshes} with it; red \
         pixels {} without, {} with",
        red(&picture),
        red(&proxied)
    );
    assert!(red(&picture) > 100, "the plain quad is not in the picture");
    assert_eq!(red(&proxied), 0, "the proxy was drawn on screen");
    if meshes == 0 {
        eprintln!("skip: no ray scene here (no hardware ray queries)");
        return;
    }
    // Without the proxy the figure and its quad are in the ray scene every frame, with it the proxy
    // alone.
    assert_eq!(
        meshes, 60,
        "without the proxy: {meshes} ray-scene meshes over 30 frames"
    );
    assert_eq!(
        proxy_meshes, 30,
        "with the proxy the ray scene held {proxy_meshes} meshes over 30 frames ({meshes} without it): \
         the figure did not leave it"
    );
}

/// Triangles drawn into the lamps' shadow cubes over `frames` frames of `handle` beside a lamp.
fn lamp_triangles(eng: &mut EngineState, handle: u64, frames: u32) -> u64 {
    let mut triangles = 0;
    for f in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.5, 0.5, 3.0, 0.5, 0.5, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
        r.add_point_light_with_shadow(0.5, 0.5, 1.0, 6.0, 1.0, 1.0, 1.0, 10.0);
        let mut pose = [[0.0f32; 4]; 4];
        pose[0][0] = 1.0;
        pose[1][1] = 1.0;
        pose[2][2] = 1.0;
        pose[3] = [0.0, (f as f32 * 0.3).sin() * 0.01, 0.0, 1.0];
        r.set_joint_matrices_scaled(0x9A1_0000, &[pose], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(handle, [0.0; 3], 1.0, [1.0; 4]);
        eng.end_frame();
        triangles += eng.renderer.local_light_shadow_triangles();
    }
    triangles
}

/// The lamps' cubes take the proxy too, in the figure's stead: a few triangles instead of the
/// figure's thousands in every face it stands in.
#[test]
fn the_lamps_cubes_take_the_proxy_instead_of_the_figure() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(true);
    if !eng.renderer.set_local_light_shadows(1, 256) {
        eprintln!("skip: no local-light shadows on this device");
        return;
    }
    let figure = mesh("figure", [0.1, 0.9, 0.1, 1.0], 0.0, 40);
    let proxy = mesh(
        bloom_shared::renderer::RAY_PROXY_MATERIAL,
        [0.9, 0.1, 0.1, 1.0],
        0.0,
        1,
    );
    let plain = mesh("not a proxy", [0.9, 0.1, 0.1, 1.0], 1.2, 1);
    assert!(eng
        .renderer
        .cache_model_if_static(WITH_PROXY, &[figure.clone(), proxy]));
    assert!(eng
        .renderer
        .cache_model_if_static(WITHOUT_PROXY, &[figure, plain]));
    let without = lamp_triangles(&mut eng, WITHOUT_PROXY, 20);
    let with = lamp_triangles(&mut eng, WITH_PROXY, 20);
    eprintln!("triangles drawn into the lamp's cube over 20 frames: {without} without the proxy, {with} with it");
    if without == 0 {
        eprintln!("skip: the lamp's cube drew nothing here");
        return;
    }
    assert!(
        with > 0,
        "with the proxy nothing was cast into the lamp's cube"
    );
    assert!(
        with * 100 < without,
        "with the proxy the lamp's cube still drew {with} triangles ({without} without it)"
    );
}
