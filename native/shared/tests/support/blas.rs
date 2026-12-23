//! What the tests of the static meshes' acceleration structures share: an engine that traces rays,
//! meshes to put in it, and what their memory is.
//! Each test binary uses its own part of it.
#![allow(dead_code)]

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::gpu::memory::{self, Kind};
use bloom_shared::renderer::{blas_pending, Renderer, Vertex3D};
use bloom_shared::scene::StaticBlasMemory;
use std::sync::{Mutex, MutexGuard};

/// The counts of memory are the process's: one test at a time.
pub fn one() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub fn engine_with(rays: bool, (w, h): (u32, u32), budget: u64) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let ray_query = gpu::Features::EXPERIMENTAL_RAY_QUERY;
    if rays && !adapter.features().contains(ray_query) {
        return None;
    }
    let features = if rays {
        adapter.features()
    } else {
        adapter.features() - ray_query
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features: features,
        required_limits: adapter.limits(),
        experimental_features: unsafe { gpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, w, h));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.scene.set_blas_compaction_budget(budget);
    eng.renderer.set_ssgi_enabled(true);
    (eng.renderer.hw_rt_enabled == rays).then_some(eng)
}

/// An engine that traces rays, or the test's `skip:` line.
pub fn engine(test: &str, budget: u64) -> Option<EngineState> {
    let eng = engine_with(true, (96, 96), budget);
    if eng.is_none() {
        eprintln!("skip: {test}: no ray queries on this device");
    }
    eng
}

/// A square of `2 n n` triangles with some relief; `seed` makes its geometry its own.
pub fn sheet(n: u32, size: f32, seed: f32) -> (Vec<Vertex3D>, Vec<u32>) {
    let row = n + 1;
    let vertices = (0..row * row).map(|i| {
        let (u, v) = ((i % row) as f32 / n as f32, (i / row) as f32 / n as f32);
        Vertex3D {
            position: [
                (u - 0.5) * size,
                ((u * 9.0 + seed).sin() * (v * 7.0).cos()) * 0.2,
                (v - 0.5) * size,
            ],
            normal: [0.0, 1.0, 0.0],
            color: [0.8, 0.5 + 0.3 * u, 0.4, 1.0],
            uv: [u, v],
            joints: [0.0; 4],
            weights: [0.0; 4],
            tangent: [1.0, 0.0, 0.0, 1.0],
        }
    });
    let indices = (0..n * n).flat_map(|i| {
        let a = i / n * row + i % n;
        let b = a + row;
        [a, b + 1, a + 1, a, b, b + 1]
    });
    (vertices.collect(), indices.collect())
}

pub fn add(eng: &mut EngineState, n: u32, seed: f32, at: [f32; 3]) -> f64 {
    let (vertices, indices) = sheet(n, 2.0, seed);
    let node = eng.scene.create_node();
    eng.scene.update_geometry(node, vertices, indices);
    let mut place = [[0.0; 4]; 4];
    (0..4).for_each(|i| place[i][i] = 1.0);
    place[3][..3].copy_from_slice(&at);
    eng.scene.set_transform(node, place);
    node
}

pub fn frame(eng: &mut EngineState) {
    eng.begin_frame();
    eng.renderer
        .begin_mode_3d(0.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
    eng.renderer
        .add_directional_light(-0.4, -1.0, -0.3, 1.0, 1.0, 1.0, 2.0);
    eng.end_frame();
}

/// Frames until nothing waits to be built or compacted, and how many.
pub fn settle(eng: &mut EngineState) -> usize {
    for frames in 1..=600 {
        frame(eng);
        if blas_pending() == 0 && eng.scene.static_blas_memory().waiting == 0 {
            return frames;
        }
    }
    panic!(
        "still waiting after 600 frames: {:?}",
        eng.scene.static_blas_memory()
    );
}

/// The structures the scene no longer names are freed: what the backend counts is what it names.
pub fn assert_the_old_are_freed(eng: &mut EngineState) {
    let named = eng.scene.static_blas_memory().bytes as i64;
    if !memory::counted() {
        return;
    }
    for _ in 0..20 {
        if memory::live(Kind::Blas) == named {
            return;
        }
        frame(eng);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!(
        "{} bytes of BLASes live, {named} named by the scene",
        memory::live(Kind::Blas)
    );
}

/// A device whose structures get smaller (the software ones' do not).
pub fn compacts(test: &str, m: StaticBlasMemory) -> bool {
    if m.compacted == 0 {
        eprintln!("skip: {test}: this device's structures get no smaller: {m:?}");
    }
    m.compacted > 0
}
