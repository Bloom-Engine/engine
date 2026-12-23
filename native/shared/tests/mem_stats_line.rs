//! `BLOOM_MEM_STATS=1`: a game's loop prints the `bloom mem:` line about once a second, from the
//! end of its frames, with the GPU memory of each feature (app_services/memory_figures.rs). Its own
//! binary: the variable is read once a process.

use bloom_shared::app_services::memory_figures;
use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::Renderer;
use std::time::{Duration, Instant};

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: adapter.features(),
        ..Default::default()
    }))
    .ok()?;
    Some(EngineState::new(Renderer::new_headless(
        device, queue, 320, 180,
    )))
}

fn frame(eng: &mut EngineState) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(0.0, 2.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
    r.set_directional_light(0.4, 0.8, 0.3, 255.0, 250.0, 240.0, 3.0);
    r.draw_cube(0.0, 0.4, 0.0, 0.6, 0.8, 0.6, 180.0, 90.0, 60.0, 255.0);
    eng.end_frame();
}

#[test]
fn the_line_comes_about_once_a_second_from_the_game_loop() {
    // (before the engine exists, as a player sets it before launch)
    std::env::set_var("BLOOM_MEM_STATS", "1");
    assert!(memory_figures::enabled());
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    eng.renderer.set_shadows_enabled(true);
    // The first frames make the pipelines. On a software adapter one of them took all of the time below,
    // and the only lines were the log thread's own, from before any frame's end noted its figures.
    for _ in 0..10 {
        frame(&mut eng);
    }
    let start = Instant::now();
    let (before, _) = memory_figures::printed();
    // Three seconds of frames: a line about every second.
    while start.elapsed() < Duration::from_millis(3200) {
        frame(&mut eng);
        std::thread::sleep(Duration::from_millis(5));
    }
    let (count, line) = memory_figures::printed();
    let lines = count - before;
    // (a second at least between two; a busy machine's slow frames may push the third out)
    assert!(
        (2..=4).contains(&lines),
        "{lines} lines in 3.2 s of frames, not about one a second"
    );
    assert!(line.starts_with("bloom mem: "), "{line}");
    for feature in memory_figures::FEATURES {
        assert!(
            line.contains(&format!("{feature} ")),
            "no {feature}: {line}"
        );
    }
    assert!(line.contains("pipelines "), "no shares: {line}");
    assert!(line.contains("; static blas (MB): "), "{line}");
    // The cascades exist from the start: their memory is not 0.
    let cascades = eng.renderer.gpu_bytes_by_feature()[0];
    assert!(cascades > 0, "the shadow cascades hold no memory");
    if gpu::memory::counted() {
        for kind in [
            "textures",
            "targets",
            "uniforms",
            "other buffers",
            "staging",
        ] {
            assert!(line.contains(&format!(", {kind} ")), "no {kind}: {line}");
        }
    }
}
