use super::*;
use crate::{
    gpu,
    models::{load_gltf_staged, skin_lod_glb, ModelManager, SkinLodPlacement::*},
    renderer::{Vertex3D, IDENTITY_MAT4},
};

fn renderer() -> Option<Renderer> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        "skin_lod: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "skin_lod: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    Some(Renderer::new_headless(device, queue, 100, 100))
}

fn draw(r: &mut Renderer, handle: u64, key: u64, distance: f32) -> Vec<usize> {
    r.begin_frame_at(r.skin_lod.time);
    r.begin_mode_3d(0., 0., 0., 0., 0., -1., 0., 1., 0., 90., 0.);
    r.set_joint_matrices_scaled(key, &[IDENTITY_MAT4], 1., [0.; 3], 0., 1.);
    r.stage_morph_weights(key, &[0.5; 4]);
    r.draw_model_cached_skinned(handle, [0., 0., -distance], 1., [1.; 4]);
    assert_eq!(r.next_model_uniform_slot, r.model_draw_commands.len());
    let indices = r
        .model_draw_commands
        .iter()
        .enumerate()
        .map(|(i, d)| {
            assert_eq!(d.uniform_slot, i);
            assert!(d.skinned && d.cast_shadow && d.local_cast);
            assert_eq!(d.cache_handle, handle);
            assert_eq!(d.joint_offset, 0.);
            d.mesh_idx
        })
        .collect();
    r.flush_joint_matrices();
    indices
}

fn rays(r: &Renderer) -> Vec<usize> {
    r.pt_dynamic_draws.iter().map(|d| d.mesh_idx).collect()
}

#[test]
fn skin_lod_draws_only_selected_placements_and_keeps_base_bounds() {
    let Some(mut r) = renderer() else { return };
    let mut models = ModelManager::new();
    let bytes = skin_lod_glb(Some(true));
    let handle = models.load_model_with_textures(&bytes, &mut r);
    let model = models.get(handle).expect("synchronous import");
    assert_eq!(model.skin_lod.thresholds, [10., 5.]);
    assert_eq!(
        model.skin_lod.placements,
        [
            Always,
            Only(0),
            Only(0),
            Always,
            Only(0),
            Only(0),
            Only(1),
            Only(2),
            Always
        ]
    );
    assert!(r.cache_model_data(1, model));
    let per_mesh = (3 * (std::mem::size_of::<Vertex3D>() + std::mem::size_of::<u32>())) as u64;
    assert_eq!(r.cached_skin_geometry_bytes(), 9 * per_mesh);
    // Inspect submissions without requiring a ray-capable device or building a BLAS.
    r.hw_rt_enabled = true;
    r.ray_scene_allowed = true;
    r.ssgi_enabled = true;
    let base = [0, 1, 2, 3, 4, 5, 8];
    let mut bounds = None;
    for (level, expected) in [
        (0, &base[..]),
        (1, &[0, 3, 6, 8]),
        (2, &[0, 3, 7, 8]),
        (99, &[0, 3, 7, 8]),
    ] {
        r.set_skin_lod_force(level);
        assert_eq!(draw(&mut r, 1, 12, 2.), expected);
        assert_eq!(rays(&r), base);
        assert!(r.pt_dynamic_draws.iter().all(|d| d.morphed));
        assert_eq!(r.morph_frame_stats().jobs, if level == 0 { 7 } else { 8 });
        assert_eq!(r.has_blend_model_draws, level == 1);
        let b = r.model_draw_commands[0].bounds_override.unwrap();
        assert!((b.1[0] - 3.1).abs() < 1e-4);
        assert_eq!(*bounds.get_or_insert(b), b);
    }

    r.set_ray_scene(false);
    assert_eq!(draw(&mut r, 1, 12, 2.), [0, 3, 7, 8]);
    assert!(rays(&r).is_empty());
    assert_eq!(r.morph_frame_stats().jobs, 4);
    r.set_ray_scene(true);

    r.set_skin_lod_first(1);
    let staged = load_gltf_staged(&bytes).unwrap().model;
    assert!(r.cache_model_data(2, &staged));
    assert_eq!(r.model_gpu_cache[&2].as_ref().unwrap().len(), 5);
    assert_eq!(r.skin_lod.models[&2].sources, [0, 3, 6, 7, 8]);
    assert_eq!(r.cached_skin_geometry_bytes(), 14 * per_mesh);
    r.set_skin_lod_force(0);
    assert_eq!(draw(&mut r, 1, 12, 2.), base);
    assert_eq!(draw(&mut r, 2, 12, 2.), [0, 1, 2, 4]);
    r.set_skin_lod_force(2);
    assert_eq!(draw(&mut r, 2, 12, 2.), [0, 1, 3, 4]);
    assert_eq!(rays(&r), [0, 1, 2, 4]);
    assert_eq!(r.morph_frame_stats().jobs, 5);
    assert_eq!(r.model_draw_commands[0].bounds_override, bounds);
    r.evict_model_cache(2);
    assert_eq!(r.cached_skin_geometry_bytes(), 9 * per_mesh);

    r.set_skin_lod_first(u32::MAX);
    assert!(r.cache_model_data(2, &staged));
    assert_eq!(r.skin_lod.models[&2].sources, [0, 3, 7, 8]);
    r.set_skin_lod_force(-1);
    assert_eq!(draw(&mut r, 2, 12, 1.), [0, 1, 2, 3]);

    let plain = load_gltf_staged(&skin_lod_glb(None)).unwrap().model;
    assert!(r.cache_model_data(3, &plain));
    assert_eq!(draw(&mut r, 3, 12, 100.), (0..9).collect::<Vec<_>>());
    let uniforms = r.model_uniform_scratch.clone();
    r.set_skin_lod_force(0);
    assert_eq!(draw(&mut r, 3, 12, 100.), (0..9).collect::<Vec<_>>());
    assert_eq!(r.model_uniform_scratch, uniforms);
    assert_eq!(rays(&r), (0..9).collect::<Vec<_>>());

    r.set_skin_lod_force(-1);
    r.begin_skin_lod_frame(1.);
    assert_eq!(draw(&mut r, 1, 20, 4.), base);
    assert_eq!(draw(&mut r, 1, 21, 6.), [0, 3, 6, 8]);
    // The palette order changes and both poses are inside the same band.
    assert_eq!(draw(&mut r, 1, 21, 5.), [0, 3, 6, 8]);
    assert_eq!(draw(&mut r, 1, 20, 5.), base);
    r.set_skin_lod_bias(0.25);
    assert_eq!(draw(&mut r, 1, 20, 4.), [0, 3, 7, 8]);
    r.set_skin_lod_bias(1.);
    r.begin_skin_lod_frame(1.49);
    assert_eq!(draw(&mut r, 1, 20, 4.), [0, 3, 7, 8]);
    r.begin_skin_lod_frame(1.5);
    assert_eq!(draw(&mut r, 1, 20, 4.), base);
    r.forget_animation(20);
    assert!(!r
        .skin_lod
        .figures
        .contains_key(&(1, PoseKey::Animation(20))));
    r.begin_skin_lod_frame(5.);
    assert!(r.skin_lod.figures.is_empty());
}
