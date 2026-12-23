//! The ray scene's copy of a morphed skinned mesh is the drawn one, on the same frame: the pre-skin
//! (`pt_dynamic_skin.rs`) reads the instance's morphed vertex buffer (`morph_pass.rs`), which this
//! frame's weights wrote, and never the file's default weights (issue 859 asked whether it did).
//!
//! A model whose glTF meshes say every target's default weight is 1 is drawn with live weights
//! that differ from it and from each other frame to frame; after each frame the positions the
//! BLAS is built from are read back from the megabuffer and compared with bind pose + live
//! weight x delta, with the skin pool off and on, and with the model's geometry on the GPU alone
//! (figure_geometry.rs): the ray scene then copies the bind pose and the indices from its buffers.

use crate::engine::EngineState;
use crate::gpu;
use crate::models::{edit_skin_lod_glb, load_gltf_staged, MeshData};
use crate::renderer::{Renderer, IDENTITY_MAT4};
use std::sync::Arc;

const HANDLE: u64 = 0x859_0001;
const KEY: u64 = 0x859;
/// Every vertex's delta in the test file (`edit_skin_lod_glb`): 0.1 up.
const DELTA_Y: f32 = 0.1;

fn engine() -> Option<EngineState> {
    let what = "pt_morph_tests.rs";
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        &format!("{what}: no adapter"),
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    if !adapter
        .features()
        .contains(gpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        crate::test_device::proved_nothing(&format!("{what}: no hardware ray queries"));
        return None;
    }
    let (device, queue) = crate::test_device::found(
        &format!("{what}: no device"),
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("pt_morph_test"),
            required_features: gpu::Features::EXPERIMENTAL_RAY_QUERY,
            required_limits: adapter.limits(),
            experimental_features: unsafe { gpu::ExperimentalFeatures::enabled() },
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, 64, 64));
    if !eng.renderer.hw_rt_enabled {
        crate::test_device::proved_nothing(&format!("{what}: the renderer took no ray queries"));
        return None;
    }
    eng.renderer.set_path_tracing(2);
    eng.renderer.set_path_tracing_seed(7);
    Some(eng)
}

fn readback(device: &gpu::Device, queue: &gpu::Queue, buffer: &gpu::Buffer) -> Vec<f32> {
    let staging = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("pt_morph_test_readback"),
        size: buffer.size(),
        usage: gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(gpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    receiver
        .recv()
        .expect("readback callback dropped")
        .expect("readback mapping failed");
    let words = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
    staging.unmap();
    words
}

/// One frame drawn with live weight `w`; the largest distance of a ray-scene vertex from the
/// bind pose moved by `w`, and how many ray-scene windows were checked.
fn frame(eng: &mut EngineState, bind: &[Arc<MeshData>], w: f32) -> (f32, usize) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(0.0, 0.5, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.add_directional_light(0.0, 0.0, -1.0, 1.0, 1.0, 1.0, 3.0);
    r.set_joint_matrices_scaled(KEY, &[IDENTITY_MAT4], 1.0, [0.0; 3], 0.0, 1.0);
    // (the test file's four meshes name their targets apart: four slots)
    r.stage_morph_weights(KEY, &[w; 4]);
    r.draw_model_cached_skinned(HANDLE, [0.0; 3], 1.0, [0.9, 0.5, 0.2, 1.0]);
    eng.end_frame();
    let r = &eng.renderer;
    let words = readback(
        &r.device,
        &r.queue,
        r.pt_geo_vertex_buffer
            .as_ref()
            .expect("a ray-scene megabuffer"),
    );
    let indices = readback(
        &r.device,
        &r.queue,
        r.pt_geo_index_buffer
            .as_ref()
            .expect("a ray-scene index megabuffer"),
    );
    let mut worst = 0f32;
    for win in &r.pt_dyn_windows {
        assert_eq!(win.cache_handle, HANDLE);
        let mesh = &bind[win.mesh_idx];
        let from = win.i_base as usize;
        let traced: Vec<u32> = indices[from..from + win.i_count as usize]
            .iter()
            .map(|word| word.to_bits())
            .collect();
        assert_eq!(traced, mesh.indices, "the ray scene's indices");
        let base = mesh.vertices.positions();
        assert_eq!(base.len(), win.v_count as usize);
        for (v, position) in base.iter().enumerate() {
            let at = (win.v_base as usize + v) * 24;
            let traced = [words[at], words[at + 1], words[at + 2]];
            let drawn = [position[0], position[1] + w * DELTA_Y, position[2]];
            for a in 0..3 {
                worst = worst.max((traced[a] - drawn[a]).abs());
            }
        }
    }
    (worst, r.pt_dyn_windows.len())
}

fn check(pool: bool, gpu_only: bool) {
    // Past the test harness, which hides what a passing test prints: a log says which cases ran.
    let say = |what: &str| {
        use std::io::Write;
        let line = format!("pt_morph_tests: {what}: pool {pool}, GPU alone {gpu_only}");
        let _ = writeln!(std::io::stderr(), "{line}");
    };
    let Some(mut eng) = engine() else {
        say("skip: no device with ray queries");
        return;
    };
    eng.renderer.set_ray_scene_skin_pool(pool);
    // The file's default weights: every target fully on.
    let file = edit_skin_lod_glb(None, |doc| {
        for mesh in doc["meshes"].as_array_mut().unwrap() {
            mesh["weights"] = serde_json::json!([1.0]);
        }
    });
    let mut model = load_gltf_staged(&file).unwrap().model;
    let bind = model.meshes.clone();
    if gpu_only {
        model.move_skinned_to_gpu(&eng.renderer);
        assert!(model.meshes.iter().all(|mesh| mesh.gpu_only().is_some()));
    }
    assert!(eng.renderer.cache_model_data(HANDLE, &model));
    assert!(eng.renderer.is_model_skinned(HANDLE));
    assert_eq!(eng.renderer.cached_skin_geometry_bytes() == 0, gpu_only);
    // Zero (the morph pass does nothing: the shared bind pose), then weights that change every
    // frame (one frame late would be off by a whole step), then back to zero.
    let mut off = Vec::new();
    for w in [0.0, 0.25, 0.75, 0.5, 0.5, 0.0, 0.0] {
        let (worst, windows) = frame(&mut eng, &bind, w);
        assert!(
            windows > 0,
            "pool {pool}: no ray-scene window for the model"
        );
        off.push((w, worst));
    }
    eprintln!("pool {pool}: (live weight, ray scene's distance from the drawn mesh) {off:?}");
    for (w, worst) in off {
        assert!(
            worst < 1e-3,
            "pool {pool}, weight {w}: the ray scene is {worst} m from the drawn mesh"
        );
    }
    say("ran");
}

#[test]
fn the_ray_scene_takes_this_frames_morph_weights_not_the_files() {
    check(false, false);
}

#[test]
fn the_ray_scene_takes_this_frames_morph_weights_not_the_files_in_the_skin_pool() {
    check(true, false);
}

#[test]
fn the_ray_scene_copies_a_model_that_is_on_the_gpu_alone() {
    check(false, true);
}

#[test]
fn the_ray_scene_copies_a_model_that_is_on_the_gpu_alone_in_the_skin_pool() {
    check(true, true);
}
