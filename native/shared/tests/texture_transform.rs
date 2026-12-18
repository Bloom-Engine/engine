//! A loaded model's texture transform (KHR_texture_transform) on its base colour: drawn with the
//! transform, a checker comes out as the same mesh with the transform baked into its UVs, static
//! and skinned. Without the transform (as before the mesh data carried it) it does not.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{
    MaterialAlphaMode, MaterialTextureParams, MaterialTextureTransform, MeshData,
};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 128;
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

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
    r.set_shadows_enabled(false);
    Some(eng)
}

/// A square facing the camera with a checker, its UVs mapped through `baked` and its material
/// given `params`.
fn square(
    texture: u32,
    baked: impl Fn([f32; 2]) -> [f32; 2],
    params: MaterialTextureParams,
) -> MeshData {
    let vertices: Vec<Vertex3D> = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
        .iter()
        .map(|p: &[f32; 2]| Vertex3D {
            position: [p[0], p[1], 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [1.0; 4],
            uv: baked([(p[0] + 1.0) * 0.5, (1.0 - p[1]) * 0.5]),
            joints: [0.0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
        })
        .collect();
    MeshData {
        material_name: None,
        vertices: vertices.into(),
        indices: vec![0, 1, 2, 0, 2, 3],
        secondary_tex_coords: None,
        fabric: None,
        texture_idx: Some(texture),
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
        texture_params: params,
        morph: None,
    }
}

fn picture(eng: &mut EngineState, handle: u64, skinned: bool) -> Vec<u8> {
    let mut shot = None;
    for f in 0..3 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 40.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 1.0);
        if skinned {
            r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
            r.draw_model_cached_skinned(handle, [0.0; 3], 1.0, [1.0; 4]);
        } else {
            r.draw_model_cached(handle, [0.0; 3], 1.0, [1.0; 4]);
        }
        r.screenshot_requested = f == 2;
        eng.end_frame();
        shot = eng.renderer.screenshot_data.take().or(shot);
    }
    shot.expect("a screenshot").2
}

/// The largest difference of any channel, and the share of pixels more than 8 apart.
fn difference(a: &[u8], b: &[u8]) -> (u8, f64) {
    let (mut most, mut over) = (0u8, 0usize);
    for (a, b) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let d = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap();
        most = most.max(d);
        over += usize::from(d > 8);
    }
    (most, over as f64 / (a.len() / 4) as f64)
}

#[test]
fn a_base_colour_transform_draws_as_the_same_transform_baked_into_the_uvs() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let mut checker = Vec::new();
    for y in 0..8 {
        for x in 0..8 {
            let v = if (x + y) % 2 == 0 { 230 } else { 30 };
            checker.extend_from_slice(&[v, 255 - v, 80, 255]);
        }
    }
    let texture = eng.renderer.register_texture_no_mips(8, 8, &checker);
    // Three repeats across, two down, shifted and turned a little.
    let transform = MaterialTextureTransform {
        offset: [0.3, 0.1],
        rotation: 0.4,
        scale: [3.0, 2.0],
        tex_coord: 0,
    }
    .affine();
    let mut params = MaterialTextureParams::default();
    params.transforms[0] = transform;
    let bake = move |uv: [f32; 2]| {
        let (a, b) = (transform.row_0, transform.row_1);
        [
            a[0] * uv[0] + a[1] * uv[1] + a[2],
            b[0] * uv[0] + b[1] * uv[1] + b[2],
        ]
    };
    for (handle, skinned) in [(0x4A14_0001u64, false), (0x4A14_0011u64, true)] {
        let meshes = [
            square(texture, |uv| uv, params),
            square(texture, bake, MaterialTextureParams::default()),
            square(texture, |uv| uv, MaterialTextureParams::default()),
        ];
        let shots: Vec<Vec<u8>> = meshes
            .into_iter()
            .enumerate()
            .map(|(i, mesh)| {
                let handle = handle + i as u64;
                assert!(eng.renderer.cache_model_if_static(handle, &[mesh]));
                picture(&mut eng, handle, skinned)
            })
            .collect();
        let (most, over) = difference(&shots[0], &shots[1]);
        let (_, untransformed) = difference(&shots[2], &shots[1]);
        println!(
            "skinned {skinned}: against the baked UVs most {most}, over 8 on {over:.4}; \
             without the transform over 8 on {untransformed:.4}"
        );
        assert!(
            over < 0.002,
            "skinned {skinned}: {over} of the pixels differ"
        );
        assert!(
            untransformed > 0.2,
            "the negative control matched: {untransformed}"
        );
    }
}
