//! A mesh tangent that runs along its normal has no part across it to normalize. Normalizing
//! that zero gave NaN: black pixels, spread on by the later passes.
//!
//! A board with a tilted normal map is drawn with such tangents (both ways round) and without
//! tangents. The two take the same derivative frame, so the pictures match and hold no black
//! pixel. Opaque and transmissive, under the full scene shading and then the mobile one.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MaterialTransmission, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 96;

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
    r.load_env_from_hdr(4, 2, &[0.5; 4 * 2 * 3]);
    r.set_env_intensity(1.0);
    Some(eng)
}

/// A 2 m square board at z 0 facing +z with a normal map that leans toward +u. `tangents` are
/// those of its left and right edges.
fn board(
    r: &mut Renderer,
    tangents: [[f32; 4]; 2],
    transmission: MaterialTransmission,
) -> MeshData {
    let normals = [180u8, 128, 230, 255].repeat(16 * 16);
    let normal_idx = r.register_texture_kind(16, 16, &normals, true);
    let v = |[x, y]: [f32; 2]| Vertex3D {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        color: [1.0; 4],
        uv: [(x + 1.0) / 2.0, (1.0 - y) / 2.0],
        joints: [0.0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
        tangent: tangents[usize::from(x > 0.0)],
    };
    MeshData {
        material_name: None,
        vertices: [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
            .map(v)
            .to_vec()
            .into(),
        secondary_tex_coords: None,
        fabric: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: None,
        normal_texture_idx: Some(normal_idx),
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 0.4,
        emissive_factor: [0.0; 3],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: false,
        transmission,
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

/// The third frame of the cached board in front of a blue block, lit by a sun near the camera.
fn shot(eng: &mut EngineState, handle: u64) -> Vec<u8> {
    for frame in 0..3 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 2.6, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.2);
        r.set_directional_light(0.3, 0.0, 0.95, 255.0, 255.0, 255.0, 2.0);
        r.draw_cube(0.0, 0.0, -1.7, 6.0, 6.0, 0.25, 40.0, 150.0, 235.0, 255.0);
        r.draw_model_cached(handle, [0.0; 3], 1.0, [1.0; 4]);
        r.screenshot_requested = frame == 2;
        eng.end_frame();
    }
    let (_, _, data) = eng.renderer.screenshot_data.take().expect("a screenshot");
    data
}

/// The middle half of the frame, all of it on the board.
fn middle(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    let size = SIZE as usize;
    (size / 4..size * 3 / 4).flat_map(move |y| {
        data[(y * size + size / 4) * 4..(y * size + size * 3 / 4) * 4].chunks_exact(4)
    })
}

fn check(eng: &mut EngineState, shading: &str) {
    let glass = MaterialTransmission {
        authored: true,
        factor: 0.8,
        ior_authored: true,
        ior: 1.5,
        ..Default::default()
    };
    let mut handle = 0x7A26_0000_u64;
    let mut pictures = Vec::new();
    for (material, transmission) in [("opaque", Default::default()), ("glass", glass)] {
        let mut draw = |tangents: [[f32; 4]; 2]| {
            handle += 1;
            let mesh = board(&mut eng.renderer, tangents, transmission);
            assert!(eng.renderer.cache_model_if_static(handle, &[mesh]));
            shot(eng, handle)
        };
        let without = draw([[0.0; 4]; 2]);
        let along = draw([[0.0, 0.0, 1.0, 1.0]; 2]);
        let against = draw([[0.0, 0.0, -1.0, 1.0]; 2]);
        for (name, picture) in [("along", &along), ("against", &against)] {
            let black = middle(picture)
                .filter(|p| p[..3].iter().all(|&c| c < 8))
                .count();
            assert_eq!(black, 0, "{shading} {material}, {name}: black pixels");
            let differs = middle(picture)
                .zip(middle(&without))
                .filter(|(a, b)| a.iter().zip(*b).any(|(&a, &b)| a.abs_diff(b) > 1))
                .count();
            assert_eq!(
                differs, 0,
                "{shading} {material}, {name}: unlike the board without tangents"
            );
        }
        pictures.push(without);
    }
    assert!(
        pictures[0] != pictures[1],
        "{shading}: the glass board drew like the opaque one"
    );
}

/// One test: each engine is built under process-wide switches, whatever the caller's are.
#[test]
fn tangents_along_the_normal_shade_like_missing_ones() {
    std::env::set_var("BLOOM_LOW_TIER", "0");
    std::env::set_var("BLOOM_MOBILE_SHADING", "0");
    let Some(mut full) = engine() else {
        return;
    };
    check(&mut full, "full");
    drop(full);
    std::env::set_var("BLOOM_MOBILE_SHADING", "1");
    let Some(mut mobile) = engine() else {
        return;
    };
    check(&mut mobile, "mobile");
}
