use super::*;
use crate::{
    gpu,
    models::{load_gltf_staged, skin_lod_glb, ModelManager, SkinLodPlacement::*},
    renderer::{Uniforms3D, Vertex3D, IDENTITY_MAT4, MODEL_UNIFORM_STRIDE},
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

fn uniform(r: &Renderer, slot: usize) -> Uniforms3D {
    let start = slot * MODEL_UNIFORM_STRIDE;
    bytemuck::pod_read_unaligned(&r.model_uniform_scratch[start..start + size_of::<Uniforms3D>()])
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
            assert!(d.skinned);
            let u = uniform(r, i);
            assert_eq!(u.fade[1..], [0.; 3]);
            assert_eq!(d.fading, u.fade[0] != 0.);
            assert_eq!(d.cast_shadow, d.local_cast);
            if !d.fading {
                assert!(d.cast_shadow);
            }
            assert_eq!(d.cache_handle, handle);
            assert_eq!(d.joint_offset, 0.);
            d.mesh_idx
        })
        .collect();
    r.flush_joint_matrices();
    indices
}

#[test]
fn skin_lod_draws_both_levels_but_only_one_shadow() {
    let Some(mut r) = renderer() else { return };
    let model = load_gltf_staged(&skin_lod_glb(Some(true))).unwrap().model;
    assert!(r.cache_model_data(1, &model));
    r.hw_rt_enabled = true;
    r.ray_scene_allowed = true;
    r.ssgi_enabled = true;
    let base = [0, 1, 2, 3, 4, 5, 8];
    assert_eq!(draw(&mut r, 1, 12, 2.), base);
    for (time, t) in [(1., 0.), (1.0625, 0.25), (1.125, 0.5), (1.1875, 0.75)] {
        r.begin_skin_lod_frame(time);
        assert_eq!(draw(&mut r, 1, 12, 20.), [0, 1, 2, 3, 4, 5, 7, 8]);
        assert_eq!(rays(&r), base);
        assert_eq!(r.morph_frame_stats().jobs, 8);
        for cmd in &r.model_draw_commands {
            let (d, casts) = match cmd.mesh_idx {
                0 | 3 | 8 => (0., true),
                7 => (1. - t, t >= 0.5),
                _ => (-t, t < 0.5),
            };
            let u = uniform(&r, cmd.uniform_slot);
            assert_eq!(u.fade, [d, 0., 0., 0.]);
            assert_eq!(u.misc[..2], [0., 1.]);
            assert!(u.misc[3] > 0.);
            assert_eq!(cmd.cast_shadow, casts);
        }
    }
    r.set_skin_lod_force(1);
    assert_eq!(draw(&mut r, 1, 12, 20.), [0, 3, 6, 8]);
    assert!(r.model_draw_commands.iter().all(|cmd| !cmd.fading));
    r.set_skin_lod_force(-1);
    assert_eq!(draw(&mut r, 1, 12, 2.), base);
}

fn rays(r: &Renderer) -> Vec<usize> {
    r.pt_dynamic_draws.iter().map(|d| d.mesh_idx).collect()
}

#[test]
fn draw_dissolve_persists_in_static_uniforms_until_reset() {
    let Some(mut r) = renderer() else { return };
    let mut models = ModelManager::new();
    let cube = models.gen_mesh_cube(1., 1., 1.);
    assert!(r.cache_model_data(2, models.get(cube).unwrap()));
    r.begin_frame_at(0.);
    for (input, expected) in [
        (-2., -1.),
        (2., 1.),
        (0.35, 11. / 32.),
        (f32::INFINITY, 0.),
        (f32::NEG_INFINITY, 0.),
        (f32::NAN, 0.),
    ] {
        r.set_immediate_dissolve(input);
        assert_eq!(r.immediate_dissolve, expected);
    }

    r.set_immediate_dissolve(0.35 - 1.);
    r.draw_model_cached(99, [0.; 3], 1., [1.; 4]);
    r.draw_model_cached(2, [0.; 3], 1., [1.; 4]);
    r.draw_model_cached_rotated(2, [0.; 3], 1., 0., [1.; 4]);
    r.draw_model_cached_transform(2, IDENTITY_MAT4, [1.; 4]);
    assert!(r.draw_model_cached_meshes(2, [0.; 3], 1., [1.; 4], &[0]));
    let expected = Uniforms3D {
        mvp: IDENTITY_MAT4,
        model: IDENTITY_MAT4,
        prev_mvp: IDENTITY_MAT4,
        model_tint: [1.; 4],
        misc: [-21. / 32., 0., 0., 0.],
        fade: [0.; 4],
    };
    assert_eq!(r.model_draw_commands.len(), 4);
    for cmd in &r.model_draw_commands {
        let u = uniform(&r, cmd.uniform_slot);
        assert_eq!(bytemuck::bytes_of(&u), bytemuck::bytes_of(&expected));
        assert!(!cmd.fading);
        assert!(cmd.cast_shadow && cmd.local_cast);
    }
    assert_eq!(r.immediate_dissolve, -21. / 32.);
    r.set_immediate_dissolve(0.);
    r.draw_model_cached(2, [0.; 3], 1., [1.; 4]);
    assert_eq!(uniform(&r, 4).misc[0], 0.);
    r.set_immediate_dissolve(0.5);
    r.begin_frame_at(1.);
    assert_eq!(r.immediate_dissolve, 0.);
}

/// Sample the scene before TAA can blend a discarded pixel with its history.
fn dissolve_mask(r: &Renderer) -> Vec<bool> {
    let mut encoder = r.device.create_command_encoder(&Default::default());
    let read = r.record_quality_texture(
        &mut encoder,
        &r.hdr_rt_texture,
        "dissolve",
        crate::renderer::quality_readback::ReadbackKind::Hdr,
        gpu::TextureAspect::All,
        8,
    );
    r.queue.submit([encoder.finish()]);
    let slice = read.buffer.slice(..);
    slice.map_async(gpu::MapMode::Read, |result| result.unwrap());
    let _ = r.device.poll(gpu::PollType::wait_indefinitely());
    let mask = slice
        .get_mapped_range()
        .chunks_exact(read.padded_bytes_per_row as usize)
        .flat_map(|row| row[..read.width as usize * 8].chunks_exact(8))
        .map(|px| half::f16::from_le_bytes([px[0], px[1]]).to_f32() > 0.01)
        .collect();
    read.buffer.unmap();
    mask
}

#[test]
fn paused_dissolve_tracks_taa_and_matches_material_abi() {
    let Some(mut r) = renderer() else { return };
    let mut scene = crate::scene::SceneGraph::new();
    let mut profiler = crate::profiler::Profiler::new();
    let mut models = ModelManager::new();
    // The front face fills the viewport even at the extremes of camera jitter.
    let cube = models.gen_mesh_cube(4., 4., 0.1);
    assert!(r.cache_model_data(1, models.get(cube).unwrap()));
    let material = r
        .compile_material(
            r#"
#include "material_abi.wgsl"
@vertex fn vs_main(v: VertexInput) -> @builtin(position) vec4<f32> {
    return draw.mvp * vec4<f32>(v.position, 1.0);
}
@fragment fn fs_main(@builtin(position) p: vec4<f32>) -> OpaqueOut {
    if (draw_dissolved(p.xy)) { discard; }
    var out: OpaqueOut;
    out.hdr = vec4<f32>(1.0);
    return out;
}
"#,
        )
        .unwrap();
    r.set_render_scale(1.);
    r.set_platform_upscaler(false);
    r.set_env_intensity(0.);
    r.set_ssgi_enabled(false);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);

    let builtin = |r: &mut Renderer| {
        r.set_immediate_dissolve(0.5);
        r.draw_model_cached(1, [0.; 3], 1., [1.; 4]);
    };
    let custom = |r: &mut Renderer| r.submit_material_draw_dissolve(material, 1, 0, -0.5);
    let mut render = |taa: bool, draw: &dyn Fn(&mut Renderer)| {
        // Replay from frame zero so separate masks see exactly the same phases.
        r.set_taa_enabled(false);
        r.set_taa_enabled(taa);
        let mut masks = Vec::new();
        for frame in 0..8 {
            assert_eq!(r.taa_frame_index, if taa { frame } else { 0 });
            r.begin_frame_at(0.);
            r.set_clear_color(0., 0., 0., 255.);
            r.begin_mode_3d(0., 0., 3., 0., 0., 0., 0., 1., 0., 60., 0.);
            r.set_ambient_light(255., 255., 255., 1.);
            draw(&mut r);
            // Freeze wind time as well as the clock passed to begin_frame_at.
            r.material_system_begin_frame(0., 0.);
            r.end_frame_with_scene(&mut scene, &mut profiler);
            masks.push(dissolve_mask(&r));
        }
        masks
    };
    let on = render(true, &builtin);
    let off = render(false, &builtin);
    let outgoing = render(true, &custom);
    let pair = render(true, &|r| {
        builtin(r);
        custom(r);
    });

    let pixels = on[0].len();
    assert!(pixels > 0);
    // Without TAA the counter stays at zero and the pattern is static.
    assert!(off.iter().all(|mask| mask == &on[0]));
    for (frame, mask) in on.iter().enumerate() {
        let visible = mask.iter().filter(|&&kept| kept).count();
        assert!(
            visible.abs_diff(pixels / 2) < pixels / 100,
            "frame {frame}: {visible}/{pixels}"
        );
        if frame > 0 {
            let changed = mask
                .iter()
                .zip(&on[frame - 1])
                .filter(|(a, b)| a != b)
                .count();
            assert!(
                changed > pixels / 2,
                "frame {frame}: {changed}/{pixels} changed"
            );
        }
        // Check the masks separately too, since depth testing could hide overlap.
        for i in 0..pixels {
            assert!(pair[frame][i], "hole at frame {frame}, pixel {i}");
            assert_ne!(mask[i], outgoing[frame][i], "frame {frame}, pixel {i}");
        }
    }
    for i in 0..pixels {
        let kept = on.iter().filter(|mask| mask[i]).count();
        assert!((3..=5).contains(&kept), "pixel {i} kept {kept}/8 times");
    }
}

#[test]
fn skinned_draw_dissolve_preserves_joints_and_casts_until_fully_gone() {
    let Some(mut r) = renderer() else { return };
    let model = load_gltf_staged(&skin_lod_glb(None)).unwrap().model;
    assert!(r.cache_model_data(1, &model));
    r.hw_rt_enabled = true;
    r.ray_scene_allowed = true;
    r.ssgi_enabled = true;
    r.begin_frame_at(0.);
    for (offset, (input, expected)) in [
        (Some(-0.97), -31. / 32.),
        (None, -31. / 32.),
        (Some(0.97), 31. / 32.),
        (Some(-1.), -1.),
        (Some(1.), 1.),
        (Some(0.), 0.),
    ]
    .into_iter()
    .enumerate()
    {
        if let Some(d) = input {
            r.set_immediate_dissolve(d);
        }
        let start = r.model_draw_commands.len();
        let ray_start = r.pt_dynamic_draws.len();
        r.set_joint_matrices(&[IDENTITY_MAT4]);
        r.draw_model_cached_skinned(1, [0.; 3], 1., [1.; 4]);
        let commands = &r.model_draw_commands[start..];
        assert_eq!(commands.len(), model.meshes.len());
        assert_eq!(r.pt_dynamic_draws.len() - ray_start, model.meshes.len());
        for cmd in commands {
            let u = uniform(&r, cmd.uniform_slot);
            assert_eq!(u.misc[..2], [offset as f32, 1.]);
            assert_eq!(u.fade, [0., expected, 0., 0.]);
            assert_eq!(cmd.fading, expected != 0.);
            assert_eq!(cmd.cast_shadow, expected.abs() < 1.);
            assert_eq!(cmd.local_cast, expected.abs() < 1.);
        }
    }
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
    // BLOOM_MEM_STATS: nine meshes of the same size, four of them at the finest level alone
    let (all, finest) = r.skinned_vertex_bytes();
    assert!(all > 0);
    assert_eq!(finest * 9, all * 4);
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
    // the second copy left its finest level out: five more meshes, none at the finest level alone
    assert_eq!(r.skinned_vertex_bytes(), (all / 9 * 14, finest));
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
    for slot in 0..9 {
        assert_eq!(uniform(&r, slot).fade, [0.; 4]);
    }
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
    let both = [0, 1, 2, 3, 4, 5, 7, 8];
    assert_eq!(draw(&mut r, 1, 20, 4.), both);
    r.set_skin_lod_bias(1.);
    r.begin_skin_lod_frame(1.25);
    assert_eq!(draw(&mut r, 1, 20, 4.), [0, 3, 7, 8]);
    r.begin_skin_lod_frame(1.49);
    assert_eq!(draw(&mut r, 1, 20, 4.), [0, 3, 7, 8]);
    r.begin_skin_lod_frame(1.5);
    assert_eq!(draw(&mut r, 1, 20, 4.), both);
    r.begin_skin_lod_frame(1.75);
    assert_eq!(draw(&mut r, 1, 20, 4.), base);
    r.forget_animation(20);
    assert!(!r
        .skin_lod
        .figures
        .contains_key(&(1, PoseKey::Animation(20), 0)));
    r.begin_skin_lod_frame(5.);
    assert!(r.skin_lod.figures.is_empty());
}

#[test]
fn skin_lod_morph_is_local_to_the_model_at_a_shared_offset() {
    let Some(mut r) = renderer() else { return };
    let model = load_gltf_staged(&skin_lod_glb(Some(true))).unwrap().model;
    r.set_skin_lod_first(1);
    assert!(r.cache_model_data(1, &model));
    assert!(r.cache_model_data(2, &model));
    r.begin_frame_at(0.);
    r.set_skin_lod_force(2);
    r.set_joint_matrices_scaled(12, &[IDENTITY_MAT4], 1., [0.; 3], 0., 1.);
    r.stage_morph_weights(12, &[0.5; 4]);
    for handle in [1, 2] {
        r.draw_model_cached_skinned(handle, [0.; 3], 1., [1.; 4]);
    }
    r.flush_joint_matrices();
    assert_eq!(r.model_draw_commands.len(), 8);
    for cmd in &r.model_draw_commands {
        assert_eq!(cmd.joint_offset, 0.);
        let mesh = &r.model_gpu_cache[&cmd.cache_handle].as_ref().unwrap()[cmd.mesh_idx];
        let draw = r.gpu_driven.mesh_draw(&mesh.geometry, mesh.index_count);
        let actual = r.morph.morph_vertex(draw, cmd);
        assert_eq!(
            std::ptr::eq(draw.vertex, actual.vertex),
            cmd.cache_handle == 2
        );
    }
}

#[test]
fn skin_lod_skipped_draw_discards_its_pose() {
    let Some(mut r) = renderer() else { return };
    let model = load_gltf_staged(&skin_lod_glb(Some(true))).unwrap().model;
    assert!(r.cache_model_data(1, &model));
    r.begin_frame_at(0.);
    for key in [11, 12] {
        r.set_joint_matrices_scaled(key, &[IDENTITY_MAT4], 1., [key as f32, 0., 0.], 0., 1.);
        if key == 11 {
            r.stage_morph_weights(key, &[0.5; 4]);
        }
    }
    r.set_immediate_dissolve(1.);
    r.draw_model_cached_skinned(99, [0.; 3], 1., [1.; 4]);
    r.draw_model_cached_skinned(1, [0.; 3], 1., [1.; 4]);
    assert_eq!(uniform(&r, 0).fade, [0., 1., 0., 0.]);
    assert_eq!(r.frame_joint_data[0][3][0], 12.);
    assert!(r.pending_skin_groups_prev.is_empty());
    r.flush_joint_matrices();
    assert_eq!(r.morph_frame_stats().jobs, 0);
    r.set_skin_lod_first(1);
    assert!(!r.cache_lod_placements(2, &model, [1, 2].into_iter()));
    assert!(!r.is_model_in_cache(2));
}

#[test]
fn skin_lod_uses_the_most_demanding_active_camera() {
    use crate::renderer::split_views::SplitCamera;
    let Some(mut r) = renderer() else { return };
    let model = load_gltf_staged(&skin_lod_glb(Some(true))).unwrap().model;
    assert!(r.cache_model_data(1, &model));
    r.set_split_view_count(2);
    r.set_split_view_camera(0, SplitCamera::default());
    r.set_split_view_camera(
        1,
        SplitCamera {
            pos: [0., 0., -48.],
            target: [0., 0., -50.],
            fovy: 90.,
            ..Default::default()
        },
    );
    let base = [0, 1, 2, 3, 4, 5, 8];
    assert_eq!(draw(&mut r, 1, 10, 50.), base);
    assert_eq!(draw(&mut r, 1, 11, 2.), base);
    r.set_split_view_camera(
        1,
        SplitCamera {
            projection: 1.,
            fovy: 8.,
            ..Default::default()
        },
    );
    assert_eq!(draw(&mut r, 1, 12, 50.), [0, 3, 6, 8]);
    r.set_split_view_count(0);
    assert_eq!(draw(&mut r, 1, 13, 50.), [0, 3, 7, 8]);
}

#[test]
fn skin_lod_shared_animation_keeps_history_in_draw_order() {
    let Some(mut r) = renderer() else { return };
    let model = load_gltf_staged(&skin_lod_glb(Some(true))).unwrap().model;
    assert!(r.cache_model_data(1, &model));
    for (time, distances) in [(0., [2., 20.]), (0.1, [5.2, 9.5]), (1., [5.2, 9.5])] {
        r.begin_frame_at(time);
        r.begin_mode_3d(0., 0., 0., 0., 0., -1., 0., 1., 0., 90., 0.);
        for distance in distances {
            let pos = [0., 0., -distance];
            r.set_joint_matrices_scaled(12, &[IDENTITY_MAT4], 1., pos, 0., 1.);
            r.draw_model_cached_skinned(1, pos, 1., [1.; 4]);
        }
        let indices: Vec<_> = r.model_draw_commands.iter().map(|d| d.mesh_idx).collect();
        assert_eq!(indices, [0, 1, 2, 3, 4, 5, 8, 0, 3, 7, 8]);
        r.flush_joint_matrices();
    }
}

#[test]
fn skin_lod_cache_eviction_drops_rigid_joints() {
    let Some(mut r) = renderer() else { return };
    let mut model = load_gltf_staged(&skin_lod_glb(None)).unwrap().model;
    model.mesh_joints = vec![Some(0); model.meshes.len()];
    assert!(r.cache_model_data(1, &model));
    assert!(r.model_joints.contains_key(&1));
    r.evict_model_cache(1);
    assert!(!r.model_joints.contains_key(&1));
}

#[test]
fn skin_lod_rejected_import_releases_ordinary_textures() {
    use serde_json::json;
    let Some(mut r) = renderer() else { return };
    let mut models = ModelManager::new();
    let textured = |conflict| {
        crate::models::edit_skin_lod_glb(Some(true), |doc| {
            doc["images"] = json!([{"uri":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGOo////PwAH+wN9ka2bvQAAAABJRU5ErkJggg=="}]);
            doc["textures"] = json!([{"source":0}]);
            doc["materials"][0]["pbrMetallicRoughness"] = json!({"baseColorTexture":{"index":0}});
            if conflict {
                doc["nodes"][1]["extras"] = doc["nodes"][0]["extras"].clone();
                doc["nodes"][1]["extras"]["skin_lod"][0]["from_m"] = 4.into();
            }
        })
    };
    let keep = models.load_model_with_textures(&textured(false), &mut r);
    let slot = models.get(keep).unwrap().meshes[0].texture_idx.unwrap() as usize;
    assert_ne!(slot, 0);
    let start = r.texture_sizes.len();
    for _ in 0..2 {
        assert_eq!(models.load_model_with_textures(&textured(true), &mut r), 0.);
        assert!(r.texture_sizes[start..].iter().all(|&size| size == (0, 0)));
        assert_eq!(r.texture_sizes[slot], (1, 1));
    }
}

#[test]
fn skin_lod_streams_only_raster_and_ray_placements() {
    use crate::renderer::texture_streaming::StreamedTexture;
    let Some(mut r) = renderer() else { return };
    let model = load_gltf_staged(&skin_lod_glb(Some(true))).unwrap().model;
    assert!(r.cache_model_data(1, &model));
    r.set_skin_lod_force(2);
    r.hw_rt_enabled = true;
    r.ssgi_enabled = true;
    r.begin_frame_at(0.);
    for (idx, slot) in [(1, 21), (6, 22), (7, 23)] {
        r.model_gpu_cache.get_mut(&1).unwrap().as_mut().unwrap()[idx].material_textures[0] = slot;
        r.texture_streaming
            .entries
            .insert(slot, StreamedTexture::test_entry());
    }
    for rays in [false, true] {
        r.set_ray_scene(rays);
        r.draw_model_cached_skinned(1, [0., 0., -2.], 1., [1.; 4]);
        let requested = [21, 22, 23].map(|slot| r.texture_streaming.entries[&slot].was_requested());
        assert_eq!(requested, [rays, false, true]);
    }
}

#[test]
fn skin_lod_force_only_resets_the_forced_figure() {
    let Some(mut r) = renderer() else { return };
    let model = load_gltf_staged(&skin_lod_glb(Some(true))).unwrap().model;
    assert!(r.cache_model_data(1, &model));
    let pose = Some(PoseKey::Animation(12));
    for (time, distance, expected) in [(0., 2., None), (1., 20., Some(0.)), (1.125, 2., Some(0.5))]
    {
        r.begin_frame_at(time);
        r.begin_mode_3d(0., 0., 0., 0., 0., -1., 0., 1., 0., 90., 0.);
        let first = r.select_skin_lod(1, [0., 0., -distance], pose, false);
        assert_eq!(first.fade.map(|f| f.t), expected);
        if time == 1.125 {
            let second = r.select_skin_lod(1, [0., 0., -2.], pose, false);
            assert_eq!(second.level, 0);
            assert!(second.fade.is_none());
        } else {
            r.set_skin_lod_force(1);
            let second = r.select_skin_lod(1, [0., 0., -2.], pose, false);
            assert_eq!(second.level, 1);
            r.set_skin_lod_force(-1);
        }
    }
}

#[test]
fn skin_lod_weighted_route_counts_visible_placements() {
    use crate::{models::MaterialAlphaMode, scene::SceneGraph};
    let Some(mut r) = renderer() else { return };
    let mut model = load_gltf_staged(&skin_lod_glb(Some(true))).unwrap().model;
    Arc::make_mut(&mut model.meshes[7]).alpha_mode = MaterialAlphaMode::Blend;
    assert!(r.cache_model_data(1, &model));
    let scene = SceneGraph::new();
    r.set_transparency_composition_mode(1);
    for (time, distance) in [(0., 7.), (1., 20.), (1.125, 20.)] {
        r.begin_frame_at(time);
        r.begin_mode_3d(0., 0., 0., 0., 0., -1., 0., 1., 0., 90., 0.);
        let submit = |r: &mut Renderer, distance: f32| {
            let pos = [0., 0., -distance];
            r.set_joint_matrices_scaled(12, &[IDENTITY_MAT4], 1., pos, 0., 1.);
            r.draw_model_cached_skinned(1, pos, 1., [1.; 4]);
        };
        submit(&mut r, distance);
        assert_eq!(r.model_draw_commands.len(), if time == 0. { 4 } else { 5 });
        for _ in 0..62 {
            submit(&mut r, 7.);
        }
        assert!(!r.select_transparency_routes(&scene).0);
        for d in [1., -1.] {
            r.set_immediate_dissolve(d);
            submit(&mut r, 7.);
            assert!(!r.select_transparency_routes(&scene).0);
        }
        r.set_immediate_dissolve(0.);
        submit(&mut r, 7.);
        assert!(r.select_transparency_routes(&scene).0);
        r.flush_joint_matrices();
    }
}

#[test]
fn draw_dissolve_clamps_script_numbers_before_narrowing() {
    let Some(mut r) = renderer() else { return };
    for (input, expected) in [
        (1e100, 1.),
        (-1e100, -1.),
        (f64::INFINITY, 0.),
        (f64::NEG_INFINITY, 0.),
        (f64::NAN, 0.),
    ] {
        r.set_immediate_dissolve(input);
        assert_eq!(r.immediate_dissolve, expected);
    }
}

#[test]
fn cor_skin_lod_fade_shares_pose_and_switches_shadow_at_midpoint() {
    let Some(mut r) = renderer() else { return };
    r.hw_rt_enabled = true;
    r.ray_scene_allowed = true;
    r.ssgi_enabled = true;
    for n in [1, 2] {
        let bytes = crate::models::edit_skin_lod_glb(Some(true), |doc| {
            doc["skins"][0]["extras"] = serde_json::json!({"bloomCenterOfRotation":true});
            if n == 2 {
                doc["skins"][0]["extras"]["bloomCenterOfRotationLevels"] = 2.into();
            }
        });
        let model = load_gltf_staged(&bytes).unwrap().model;
        let h = n as u64;
        assert!(r.cache_model_data(h, &model));
        let meshes = r.model_gpu_cache[&h].as_ref().unwrap();
        assert!(meshes[1].cor.is_some());
        assert_eq!(meshes[6].cor.is_some(), n == 2);
        assert!(meshes[7].cor.is_none());
        let start = 2. * n as f64;
        r.begin_skin_lod_frame(start);
        let base = draw(&mut r, h, 12, 2.);
        for (dt, t) in [(0., 0.), (0.0625, 0.25), (0.125, 0.5), (0.1875, 0.75)] {
            r.begin_skin_lod_frame(start + 1. + dt);
            assert_eq!(draw(&mut r, h, 12, 7.), [0, 1, 2, 3, 4, 5, 6, 8]);
            assert_eq!(rays(&r), base);
            for ray in &r.pt_dynamic_draws {
                assert_eq!(ray.cor, n == 2 && ray.mesh_idx != 8);
            }
            for cmd in &r.model_draw_commands {
                let (d, casts) = match cmd.mesh_idx {
                    0 | 3 | 8 => (0., true),
                    6 => (1. - t, t >= 0.5),
                    _ => (-t, t < 0.5),
                };
                let outgoing = matches!(cmd.mesh_idx, 1 | 2 | 4 | 5);
                assert_eq!(cmd.cor, outgoing || (cmd.mesh_idx != 8 && n == 2));
                assert_eq!(uniform(&r, cmd.uniform_slot).fade, [d, 0., 0., 0.]);
                assert_eq!(cmd.cast_shadow, casts);
            }
        }
    }
}

#[test]
fn cor_without_levels_uses_the_pixel_threshold_and_separate_histories() {
    let Some(mut r) = renderer() else { return };
    for (handle, limit) in [
        (1, serde_json::Value::Null),
        (2, 10.into()),
        (3, (-1).into()),
    ] {
        let bytes = crate::models::edit_skin_lod_glb(None, |doc| {
            doc["skins"][0]["extras"] = serde_json::json!({
                "bloomCenterOfRotation":true,
                "bloomCenterOfRotationLevels":3,
                "bloomCenterOfRotationMinPixelsPerMetre":limit
            });
        });
        let model = load_gltf_staged(&bytes).unwrap().model;
        assert!(r.cache_model_data(handle, &model));
    }
    let check = |r: &mut Renderer, h, time, values: &[(f32, bool)]| {
        r.begin_frame_at(time);
        r.begin_mode_3d(0., 0., 0., 0., 0., -1., 0., 1., 0., 90., 0.);
        for &(ppm, expected) in values {
            let at = [0., 0., -50. / ppm];
            r.set_joint_matrices_scaled(7, &[IDENTITY_MAT4], 1., at, 0., 1.);
            let first = r.model_draw_commands.len();
            r.draw_model_cached_skinned(h, at, 1., [1.; 4]);
            let draws = &r.model_draw_commands[first..];
            assert_eq!(draws.len(), 9);
            for draw in draws {
                assert!(!draw.fading && draw.cast_shadow);
                assert_eq!(
                    draw.cor,
                    expected && draw.mesh_idx != 8,
                    "h={h} t={time} ppm={ppm} mesh={}",
                    draw.mesh_idx
                );
            }
        }
        r.flush_joint_matrices();
    };
    check(&mut r, 1, 0., &[(118., true), (116., false)]);
    r.set_skin_cor_min_pixels_per_metre(20.);
    check(&mut r, 1, 1., &[(19., true), (21., false)]);
    check(&mut r, 1, 1.1, &[(17., false), (23., true)]);
    check(&mut r, 1, 1.59, &[(40., false), (5., true)]);
    check(&mut r, 1, 1.61, &[(23., true), (17., false)]);
    check(&mut r, 2, 2., &[(10., true), (9., false)]);
    check(&mut r, 3, 2., &[(15., false)]);
    r.set_skin_lod_bias(2.);
    check(&mut r, 3, 3., &[(15., true)]);
}
