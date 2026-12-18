//! The ray scene (a BLAS for each mesh, and the TLAS) is built only once something traces it: SSGI
//! or the path tracer on a ray-query device, and the game allows it (`setRayScene`). Once built it
//! stays when they go off; only `setRayScene(false)` frees it. Skips without a ray-query device.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 96;

fn try_engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let features = gpu::Features::EXPERIMENTAL_RAY_QUERY;
    if !adapter.features().contains(features) {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features: features,
        required_limits: adapter.limits(),
        experimental_features: unsafe { gpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.hw_rt_enabled.then_some(eng)
}

fn add_ground(eng: &mut EngineState) -> f64 {
    let corner = |x: f32, z: f32| Vertex3D {
        position: [x, 0.0, z],
        normal: [0.0, 1.0, 0.0],
        color: [0.8, 0.8, 0.8, 1.0],
        uv: [0.0, 0.0],
        joints: [0.0; 4],
        weights: [0.0; 4],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    let vertices = vec![
        corner(-4.0, -4.0),
        corner(4.0, -4.0),
        corner(4.0, 4.0),
        corner(-4.0, 4.0),
    ];
    let node = eng.scene.create_node();
    eng.scene
        .update_geometry(node, vertices, vec![0, 2, 1, 0, 3, 2]);
    node
}

fn frames(eng: &mut EngineState, count: usize) {
    for _ in 0..count {
        eng.begin_frame();
        eng.renderer
            .begin_mode_3d(0.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
        eng.renderer
            .add_directional_light(-0.4, -1.0, -0.3, 1.0, 1.0, 1.0, 2.0);
        eng.end_frame();
    }
}

/// (the node has a BLAS, the TLAS is there)
fn kept(eng: &EngineState, node: f64) -> (bool, bool) {
    let blas = eng.scene.nodes.get(node).unwrap().blas.is_some();
    (blas, eng.renderer.tlas.is_some())
}

#[test]
fn the_ray_scene_is_built_once_traced_and_freed_on_request() {
    let Some(mut eng) = try_engine() else {
        eprintln!("no ray-query device: skipped");
        return;
    };
    eng.renderer.set_ssgi_enabled(false);
    let node = add_ground(&mut eng);
    frames(&mut eng, 3);
    assert_eq!(
        kept(&eng, node),
        (false, false),
        "built with nothing tracing it"
    );

    eng.renderer.set_ssgi_enabled(true);
    frames(&mut eng, 3);
    assert_eq!(kept(&eng, node), (true, true), "SSGI on: not built");
    assert_eq!(bloom_shared::renderer::blas_pending(), 0);

    // SSGI off (night): the meshes' BLASes and the TLAS stay, so coming back is one TLAS build
    eng.renderer.set_ssgi_enabled(false);
    frames(&mut eng, 10);
    assert_eq!(kept(&eng, node), (true, true), "freed with SSGI off");
    eng.renderer.set_ssgi_enabled(true);
    frames(&mut eng, 1);
    assert_eq!(kept(&eng, node), (true, true));
    assert_eq!(
        bloom_shared::renderer::blas_pending(),
        0,
        "rebuilt on coming back"
    );

    // the game says no: all of it goes, and stays gone while SSGI is on
    assert!(eng.renderer.set_ray_scene(false));
    eng.renderer.set_ssgi_enabled(true);
    frames(&mut eng, 3);
    assert_eq!(
        kept(&eng, node),
        (false, false),
        "built though the game said no"
    );
    assert!(!eng.renderer.ray_scene_wanted());

    // allowed again: nothing until something traces it
    eng.renderer.set_ssgi_enabled(false);
    eng.renderer.set_ray_scene(true);
    frames(&mut eng, 3);
    assert_eq!(
        kept(&eng, node),
        (false, false),
        "built with nothing tracing it"
    );
    eng.renderer.set_ssgi_enabled(true);
    frames(&mut eng, 3);
    assert_eq!(
        kept(&eng, node),
        (true, true),
        "allowed and traced: not built"
    );
}
