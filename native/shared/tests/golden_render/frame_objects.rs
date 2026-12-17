//! Objects the renderer keeps from frame to frame instead of making them
//! anew: a kept one must not outlive what it was made from.

use super::*;
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

// A test of Bloom's own WebGPU backend only (its error text), declared here because
// golden_render.rs is at its line limit.
#[cfg(feature = "webgpu-backend")]
#[path = "pipeline_error.rs"]
mod pipeline_error;

const IDENTITY: [[f32; 4]; 4] = bloom_shared::renderer::IDENTITY_MAT4;

fn skinned_box(half: [f32; 3]) -> MeshData {
    let (mut vertices, indices) = cube_verts(0.5, [0.8, 0.3, 0.2, 1.0]);
    for vertex in &mut vertices {
        for axis in 0..3 {
            vertex.position[axis] *= 2.0 * half[axis];
        }
        vertex.joints = [0.0; 4];
        vertex.weights = [1.0, 0.0, 0.0, 0.0];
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
    }
}

/// The path tracer's pre-skin keeps a bind group per dynamic slot. Two models
/// of the same vertex count change places between the slots, one leaves and
/// comes back: the traced sun visibility is that of an engine which only ever
/// saw the last frames.
#[test]
fn a_dynamic_slot_traces_the_model_it_holds_now() {
    const FLAT: u64 = 0x7AA5_5001;
    const TALL: u64 = 0x7AA5_5002;
    let _guard = lock_rt_goldens();

    // Draws `order` for the last frames, after the frames of `before`.
    let run = |before: &[&[u64]], order: &[u64]| -> Option<Vec<u8>> {
        let (mut eng, _) = try_engine_rt().expect("ray-query device")?;
        let (floor_v, floor_i) = cube_verts(0.5, [0.6, 0.6, 0.6, 1.0]);
        let floor = eng.scene.create_node();
        eng.scene.update_geometry(floor, floor_v, floor_i);
        let mut transform = IDENTITY;
        transform[0][0] = 16.0;
        transform[1][1] = 0.2;
        transform[2][2] = 16.0;
        transform[3][1] = -0.1;
        eng.scene.set_transform(floor, transform);
        for (handle, half) in [(FLAT, [1.2, 0.15, 0.4]), (TALL, [0.25, 1.1, 0.25])] {
            assert!(eng
                .renderer
                .cache_model_if_static(handle, &[skinned_box(half)]));
            assert!(eng.renderer.is_model_skinned(handle));
        }
        eng.renderer.set_path_tracing(1);
        eng.renderer.set_path_tracing_debug_view(4);
        let mut draw = |order: &[u64], frames: u32| {
            eng.renderer.set_path_tracing_seed(0);
            eng.renderer.reset_path_tracing_history(0);
            render(&mut eng, frames, |eng| {
                draw_pt_static_frame(eng);
                for &handle in order {
                    let x = if handle == FLAT { -1.6 } else { 1.6 };
                    eng.renderer.set_joint_matrices_scaled(
                        handle,
                        &[IDENTITY],
                        1.0,
                        [x, 1.3, 0.0],
                        0.0,
                        1.0,
                    );
                    eng.renderer
                        .draw_model_cached_skinned(handle, [0.0; 3], 1.0, [1.0; 4]);
                }
            })
            .2
        };
        for order in before {
            draw(order, 3);
        }
        Some(draw(order, 4))
    };

    let Some(fresh) = run(&[], &[FLAT, TALL]) else {
        skip_rt_golden(
            "a_dynamic_slot_traces_the_model_it_holds_now",
            "no-non-cpu-ray-query-adapter",
        );
        return;
    };
    let only_flat = run(&[], &[FLAT]).unwrap();
    let changed = |a: &[u8], b: &[u8]| {
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 8))
            .count()
    };
    let shadow = changed(&fresh, &only_flat);
    assert!(shadow > 300, "the second model traces nothing: {shadow}");
    let both = run(&[&[TALL, FLAT], &[TALL]], &[FLAT, TALL]).unwrap();
    let alone = run(&[&[TALL, FLAT]], &[FLAT]).unwrap();
    let (both, alone) = (changed(&fresh, &both), changed(&only_flat, &alone));
    eprintln!("second model {shadow} px, after swaps {both} px and {alone} px differ");
    assert!(both < shadow / 20, "stale slot after a swap: {both} px");
    assert!(alone < shadow / 20, "stale slot after a leave: {alone} px");
}

/// A see-through material in its draw's own tint.
fn compile_tint_material(eng: &mut EngineState) -> u32 {
    eng.renderer
        .compile_material_with_options(
            r#"
#include "material_abi.wgsl"
@vertex
fn vs_main(in: VertexInput) -> @builtin(position) vec4<f32> {
  return draw.mvp * vec4<f32>(in.position, 1.0);
}
@fragment
fn fs_main() -> TranslucentOut {
  var out: TranslucentOut;
  out.hdr = draw.model_tint;
  return out;
}
"#,
            bloom_shared::renderer::material_pipeline::FragmentProfile::Translucent,
            bloom_shared::renderer::material_pipeline::Bucket::Transparent,
            false,
            false,
        )
        .expect("material compiles")
}

/// CPU time of a frame with many material draws. Prints; run it alone.
#[test]
#[ignore = "a measurement"]
fn measure_many_material_draws() {
    const HANDLE: u64 = 0x7AA5_5003;
    let Some(mut eng) = try_engine() else {
        return;
    };
    let mut mesh = skinned_box([0.04; 3]);
    let mut vertices = mesh.vertices.to_vertices();
    vertices.iter_mut().for_each(|v| v.weights = [0.0; 4]);
    mesh.vertices = vertices.into();
    assert!(eng.renderer.cache_model_if_static(HANDLE, &[mesh]));
    let material = compile_tint_material(&mut eng);
    for draws in [0u32, 200, 1000] {
        let mut times = Vec::new();
        let mut last = Instant::now();
        render(&mut eng, 240, |eng| {
            times.push(last.elapsed().as_secs_f64() * 1e3);
            last = Instant::now();
            draw_pt_static_frame(eng);
            for i in 0..draws {
                let position = [(i % 40) as f32 * 0.1 - 2.0, (i / 40) as f32 * 0.1, 0.0];
                eng.renderer.submit_material_draw(
                    material,
                    HANDLE,
                    0,
                    position,
                    1.0,
                    [0.2, 0.5, 0.9, 0.5],
                );
            }
        });
        let mut times = times.split_off(40);
        times.sort_by(f64::total_cmp);
        println!(
            "{draws} material draws: frame CPU median {:.3} ms, 10th percentile {:.3} ms",
            times[times.len() / 2],
            times[times.len() / 10]
        );
    }
}

/// Split screen draws the frame's material draws once per view with the clip
/// matrices derived again for each: every view shows its own draws in their
/// own places, over several frames.
#[test]
fn split_views_draw_every_material_draw_from_its_own_slot() {
    use bloom_shared::renderer::split_views::SplitCamera;
    const HANDLE: u64 = 0x7AA5_5004;
    // x of the draw and its tint; the top view stands at -20, the bottom at 20
    const DRAWS: [(f32, [f32; 4]); 4] = [
        (-21.0, [1.0, 0.0, 0.0, 1.0]),
        (-19.0, [0.0, 1.0, 0.0, 1.0]),
        (19.0, [0.0, 0.0, 1.0, 1.0]),
        (21.0, [1.0, 1.0, 0.0, 1.0]),
    ];
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let mut mesh = skinned_box([0.6, 0.6, 0.05]);
    let mut vertices = mesh.vertices.to_vertices();
    vertices.iter_mut().for_each(|v| v.weights = [0.0; 4]);
    mesh.vertices = vertices.into();
    assert!(eng.renderer.cache_model_if_static(HANDLE, &[mesh]));
    let material = compile_tint_material(&mut eng);
    eng.renderer.set_manual_exposure(1.0);
    eng.renderer.set_split_view_count(2);
    for (view, x) in [(0, -20.0), (1, 20.0)] {
        eng.renderer.set_split_view_camera(
            view,
            SplitCamera {
                pos: [x, 0.0, 6.0],
                target: [x, 0.0, 0.0],
                ..Default::default()
            },
        );
    }
    for frames in [1, 3] {
        let (width, height, rgba) = render(&mut eng, frames, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
            for (x, tint) in DRAWS {
                r.submit_material_draw(material, HANDLE, 0, [x, 0.0, 0.0], 1.0, tint);
            }
        });
        // A draw one unit beside the axis, seen from 6 units at 45 degrees
        // into a view twice as wide as high.
        let half = height as f32 / 4.0;
        let beside = half / (6.0 * 22.5f32.to_radians().tan());
        for (index, (_, tint)) in DRAWS.into_iter().enumerate() {
            let side = if index % 2 == 0 { -1.0 } else { 1.0 };
            let x = (width as f32 / 2.0 + side * beside) as u32;
            let y = (half * (1.0 + 2.0 * (index / 2) as f32)) as u32;
            let at = ((y * width + x) * 4) as usize;
            let pixel = &rgba[at..at + 3];
            for channel in 0..3 {
                assert_eq!(
                    pixel[channel] > 100,
                    tint[channel] > 0.5,
                    "draw {index} at {x},{y}: {pixel:?}, tint {tint:?}, {frames} frames"
                );
            }
        }
    }
}

/// Issue 430: a skinned mesh's refit must be ordered after the previous frame's trace through it.
/// On Metal with a residency set, trace passes name the TLAS but not the meshes, and hazard
/// tracking orders encoders only by what they name; other backends order it with their barriers.
///
/// Twelve skinned boxes change pose every frame (a stretch and a shear by joint, never rigid, so
/// every frame refits every one) under the realtime path tracer (mode 2), whose history carries a
/// corrupted frame into the later ones. Three headless frames are in flight, so frame N's trace
/// can overlap frame N+1's refit. The same frames are drawn again with each frame waiting for the
/// device first (no overlap): the two pictures must agree. With every pose held they must not, or
/// the refitted boxes are not in the picture and the check sees nothing.
/// `tools/war_probe.sh` runs it many times, also with `BLOOM_METAL_RESIDENCY_SET=0`.
#[test]
fn a_refit_is_ordered_after_the_previous_trace() {
    let _guard = lock_rt_goldens();
    let Some(overlapped) = refit_frames(false, false) else {
        skip_rt_golden(
            "a_refit_is_ordered_after_the_previous_trace",
            "no-non-cpu-ray-query-adapter",
        );
        return;
    };
    let waited = refit_frames(true, false).unwrap();
    let still = refit_frames(false, true).unwrap();
    let differ = |a: &[u8], b: &[u8]| {
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 8))
            .count()
    };
    let pixels = overlapped.len() / 4;
    let (race, posed) = (differ(&overlapped, &waited), differ(&waited, &still));
    eprintln!(
        "war-check: hash {:016x}, {race} of {pixels} px differ from the waited frames, \
         {posed} from the held poses",
        fnv(&overlapped)
    );
    assert!(
        posed > pixels / 100,
        "the refitted boxes are not in the picture: {posed} px"
    );
    assert!(
        race <= pixels / 1000,
        "frames in flight differ from waited frames in {race} px: a refit overlapped a trace"
    );
}

// FNV-1a: stable across runs and builds, unlike the standard library's hasher.
fn fnv(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The frames of `a_refit_is_ordered_after_the_previous_trace`; `None` without a ray-query device.
fn refit_frames(wait: bool, still: bool) -> Option<Vec<u8>> {
    const BOXES: u64 = 12;
    // `WAR_PROBE_FRAMES`: another frame count, for trying the check longer or shorter.
    let frames: u32 = std::env::var("WAR_PROBE_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    let (mut eng, _) = try_engine_rt().expect("ray-query device")?;
    let (floor_v, floor_i) = cube_verts(0.5, [0.6, 0.6, 0.6, 1.0]);
    let floor = eng.scene.create_node();
    eng.scene.update_geometry(floor, floor_v, floor_i);
    let mut transform = IDENTITY;
    transform[0][0] = 16.0;
    transform[1][1] = 0.2;
    transform[2][2] = 16.0;
    transform[3][1] = -0.1;
    eng.scene.set_transform(floor, transform);
    let handle = |k: u64| 0x7AA5_4300 + k;
    for k in 0..BOXES {
        assert!(eng
            .renderer
            .cache_model_if_static(handle(k), &[skinned_box([0.2, 0.9, 0.2])]));
    }
    eng.renderer.set_path_tracing(2);
    eng.renderer.set_path_tracing_seed(0);
    eng.renderer.reset_path_tracing_history(0);
    let mut frame = 0u32;
    let (_, _, data) = render(&mut eng, frames, |eng| {
        if wait {
            let _ = eng.renderer.device.poll(gpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }
        draw_pt_static_frame(eng);
        for k in 0..BOXES {
            let phase = if still {
                k as f32
            } else {
                frame as f32 * 0.7 + k as f32
            };
            let mut pose = IDENTITY;
            pose[1][1] = 1.0 + 0.3 * phase.sin();
            pose[1][0] = 0.4 * phase.cos();
            let x = -2.75 + 0.5 * k as f32;
            let z = if k % 2 == 0 { -0.6 } else { 0.6 };
            eng.renderer
                .set_joint_matrices_scaled(handle(k), &[pose], 1.0, [x, 1.0, z], 0.0, 1.0);
            eng.renderer
                .draw_model_cached_skinned(handle(k), [0.0; 3], 1.0, [1.0; 4]);
        }
        frame += 1;
    });
    Some(data)
}
