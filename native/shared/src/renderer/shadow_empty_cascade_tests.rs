//! A static shadow cascade with nothing to draw is cleared once and then left alone (issue 375):
//! under a full-screen card the light still turns and every cascade counts as stale, but with no
//! caster in it there is no pass and no copy into the live layer. A caster that arrives is drawn,
//! and one that leaves is cleared away once.

use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::{Renderer, Vertex3D};
use crate::shadows::NUM_CASCADES;

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..gpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = crate::test_device::found(
        "shadow_empty_cascade_tests.rs: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    // A software adapter only where a device is required (the vulkan-lavapipe job).
    if adapter.get_info().device_type == gpu::DeviceType::Cpu && !crate::test_device::required() {
        crate::test_device::proved_nothing(
            "shadow_empty_cascade_tests.rs: only a software adapter",
        );
        return None;
    }
    let (device, queue) = crate::test_device::found(
        "shadow_empty_cascade_tests.rs: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("shadow_empty_cascade_test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, 64, 64));
    eng.renderer.set_shadows_enabled(true);
    Some(eng)
}

/// One frame from a fixed camera, the sun one degree further round than the frame before, so
/// that every cascade counts as stale (the light changed) whatever it holds.
fn frame(eng: &mut EngineState, n: &mut u32) {
    let angle = (30.0 + *n as f64).to_radians();
    *n += 1;
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(4.0, 3.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_directional_light(
        angle.cos() * 0.5,
        -1.0,
        angle.sin() * 0.5,
        255.0,
        250.0,
        240.0,
        1.0,
    );
    eng.end_frame();
}

fn quad(half: f32) -> (Vec<Vertex3D>, Vec<u32>) {
    let vertex = |x: f32, z: f32| Vertex3D {
        position: [x, 0.0, z],
        normal: [0.0, 1.0, 0.0],
        color: [0.8, 0.8, 0.8, 1.0],
        ..Default::default()
    };
    (
        vec![
            vertex(-half, -half),
            vertex(half, -half),
            vertex(half, half),
            vertex(-half, half),
        ],
        vec![0, 2, 1, 0, 3, 2],
    )
}

#[test]
fn an_empty_cascade_is_cleared_once_and_then_left_alone() {
    let Some(mut eng) = engine() else {
        return;
    };
    let mut n = 0;
    let generations = |eng: &EngineState| eng.renderer.shadow_map.live_cascade_generation;

    // Nothing casts: the first frames clear every cascade, then nothing is drawn or copied.
    for _ in 0..3 {
        frame(&mut eng, &mut n);
    }
    assert_eq!(
        eng.renderer.shadow_map.static_cache_clear,
        [true; NUM_CASCADES]
    );
    assert_eq!(
        eng.renderer.shadow_map.live_layer_clear,
        [true; NUM_CASCADES]
    );
    let idle = generations(&eng);
    for _ in 0..3 {
        frame(&mut eng, &mut n);
    }
    assert_eq!(
        generations(&eng),
        idle,
        "an empty cascade was redrawn while the light turned"
    );

    // A caster arrives: the nearest cascade draws it.
    let (vertices, indices) = quad(2.0);
    let floor = eng.scene.create_node();
    eng.scene.update_geometry(floor, vertices, indices);
    frame(&mut eng, &mut n);
    frame(&mut eng, &mut n);
    assert!(!eng.renderer.shadow_map.static_cache_clear[0]);
    assert!(!eng.renderer.shadow_map.live_layer_clear[0]);
    assert_ne!(generations(&eng)[0], idle[0], "the caster was not drawn");

    // It leaves: the cascade is cleared once, then left alone again.
    eng.scene.set_visible(floor, false);
    let drawn = generations(&eng);
    frame(&mut eng, &mut n);
    assert!(eng.renderer.shadow_map.static_cache_clear[0]);
    assert!(eng.renderer.shadow_map.live_layer_clear[0]);
    let cleared = generations(&eng);
    assert_ne!(
        cleared[0], drawn[0],
        "the caster's shadow was not cleared away"
    );
    frame(&mut eng, &mut n);
    frame(&mut eng, &mut n);
    assert_eq!(generations(&eng), cleared);
}

#[test]
fn always_fresh_still_redraws_an_empty_cascade() {
    let Some(mut eng) = engine() else {
        return;
    };
    eng.renderer.shadow_map.always_fresh = true;
    let mut n = 0;
    for _ in 0..3 {
        frame(&mut eng, &mut n);
    }
    let before = eng.renderer.shadow_map.live_cascade_generation;
    frame(&mut eng, &mut n);
    let after = eng.renderer.shadow_map.live_cascade_generation;
    for cascade in 0..NUM_CASCADES {
        assert_ne!(after[cascade], before[cascade], "cascade {cascade}");
    }
}
