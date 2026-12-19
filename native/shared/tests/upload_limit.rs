//! How much waits to go to the GPU while a level comes in (`upload_gate`). The counts are the
//! process's, so this file holds one test.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::{Renderer, Vertex3D, VertexLayout};
use bloom_shared::upload_gate;

const MIB: u64 = 1 << 20;
const LIMIT: u64 = 4 * MIB;
/// What a frame may write after the last look at the limit: one node's geometry (its own buffers and
/// its part of the shared arena), and the frame's own uniforms and tables.
const ROOM: u64 = 8 * MIB;
const NODES: usize = 48;
const SIDE: usize = 128;

fn try_engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, 64, 64));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    Some(eng)
}

/// A flat grid of `SIDE` x `SIDE` vertices, different for every `index`.
fn grid(index: usize) -> (Vec<Vertex3D>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(SIDE * SIDE);
    for at in 0..SIDE * SIDE {
        let mut vertex = Vertex3D::default();
        vertex.position = [(at % SIDE) as f32, index as f32, (at / SIDE) as f32];
        vertex.normal = [0.0, 1.0, 0.0];
        vertex.color = [1.0; 4];
        vertices.push(vertex);
    }
    let mut indices = Vec::new();
    for z in 0..SIDE - 1 {
        for x in 0..SIDE - 1 {
            let a = (z * SIDE + x) as u32;
            let below = a + SIDE as u32;
            indices.extend([a, below, a + 1, a + 1, below, below + 1]);
        }
    }
    (vertices, indices)
}

fn add_nodes(eng: &mut EngineState, first: usize, visible: bool) {
    for index in first..first + NODES {
        let node = eng.scene.create_node();
        let (vertices, indices) = grid(index);
        eng.scene.update_geometry(node, vertices, indices);
        eng.scene.set_visible(node, visible);
        eng.scene.set_warm(node, !visible);
    }
}

fn frame(eng: &mut EngineState) -> (u64, u64) {
    eng.begin_frame();
    eng.renderer.begin_mode_3d(
        60.0, 200.0, 200.0, 60.0, 0.0, 60.0, 0.0, 1.0, 0.0, 60.0, 0.0,
    );
    eng.end_frame();
    upload_gate::take_highest()
}

fn uploaded() -> u64 {
    gpu::uploaded_bytes().iter().sum()
}

#[test]
fn a_level_is_uploaded_within_the_limit() {
    let Some(mut eng) = try_engine() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    // (the renderer's own tables go up in the first frames)
    for _ in 0..3 {
        frame(&mut eng);
    }
    upload_gate::set_limit(LIMIT);

    // Shown at once: all of it in this frame, with waits.
    add_nodes(&mut eng, 0, true);
    let before = uploaded();
    let (highest, waits) = frame(&mut eng);
    let level = uploaded() - before;
    // Every node's vertices, in whatever layout static meshes have, and its indices: in 16 bits
    // where they all fit, as the engine stores them (renderer/index_buffer.rs; the shared arena
    // keeps 32, so this is the least either way).
    let vertices = (SIDE * SIDE) as u64 * VertexLayout::arena().stride();
    let (_, grid_indices) = grid(0);
    let width = if grid_indices.iter().all(|&i| u16::try_from(i).is_ok()) {
        2
    } else {
        4
    };
    let indices = grid_indices.len() as u64 * width;
    let least = NODES as u64 * (vertices + indices);
    assert!(
        least > 4 * LIMIT,
        "the level is too small to need the limit"
    );
    assert!(level >= least, "only {level} of {least} bytes went up");
    assert!(highest < LIMIT + ROOM, "{highest} bytes waited at once");
    assert!(waits >= 4, "{waits} waits");

    // Warm: over several frames, without a wait, until none is pending.
    add_nodes(&mut eng, NODES, false);
    let mut frames = 0;
    loop {
        let (highest, waits) = frame(&mut eng);
        frames += 1;
        assert!(highest < LIMIT + ROOM, "{highest} bytes waited at once");
        assert_eq!(waits, 0, "frame {frames} waited for the GPU");
        if eng.scene.warm_pending() == 0 {
            break;
        }
        assert!(frames < 200, "the warm nodes never came in");
    }
    assert!(frames > 2, "everything went up in {frames} frames");
}
