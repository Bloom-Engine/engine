//! The GPU frame clock (`Profiler::set_gpu_frame_clock`): with the profiler off, a frame's GPU time
//! comes back a few frames late and is never waited for; it follows the GPU's work (the same scene
//! at 1080p reads longer than at 640x360); off, there is none.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::Renderer;

fn engine(w: u32, h: u32) -> Option<EngineState> {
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
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, w, h));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    Some(eng)
}

fn frame(eng: &mut EngineState) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(20.0, 30.0, 40.0, 255.0);
    r.begin_mode_3d(0.0, 2.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
    r.set_directional_light(0.4, 0.8, 0.3, 255.0, 250.0, 240.0, 3.0);
    r.set_ambient_light(150.0, 180.0, 230.0, 0.3);
    r.draw_plane(0.0, 0.0, 0.0, 20.0, 20.0, 120.0, 110.0, 90.0, 255.0);
    for i in 0..20 {
        let x = (i % 5) as f64 - 2.0;
        let z = (i / 5) as f64 - 2.0;
        r.draw_cube(x, 0.4, z, 0.6, 0.8, 0.6, 180.0, 90.0, 60.0, 255.0);
    }
    eng.end_frame();
}

#[test]
fn the_gpu_frame_clock_reads_frames_late_without_the_profiler() {
    let Some(mut eng) = engine(640, 360) else {
        return;
    };
    if !eng.profiler.has_gpu() {
        eprintln!("skip: no timestamp queries on this device");
        return;
    }
    // Off: nothing.
    for _ in 0..5 {
        frame(&mut eng);
    }
    assert!(
        eng.profiler.gpu_frame_time().is_none(),
        "a reading with the clock off"
    );

    assert!(eng.profiler.set_gpu_frame_clock(true));
    assert!(!eng.profiler.is_enabled(), "the profiler itself stays off");
    let mut readings = Vec::new();
    for _ in 0..60 {
        frame(&mut eng);
        if let Some(reading) = eng.profiler.gpu_frame_time() {
            readings.push(reading);
        }
    }
    eprintln!(
        "clock: {} readings in 60 frames; last {:?}",
        readings.len(),
        readings.last()
    );
    assert!(
        readings.len() >= 50,
        "the clock read only {} of 60 frames",
        readings.len()
    );
    for (ms, age) in &readings {
        assert!(*ms > 0.0 && *ms < 1000.0, "a GPU frame of {ms} ms");
        // (0 when the GPU had done the frame by the time it ended: polled, not waited for)
        assert!(*age <= 4, "a reading {age} frames old (at most 4 wanted)");
    }
    // It follows the GPU's work: the same scene at 1080p (36 times the pixels of 320x180) reads
    // clearly longer. The two engines run in alternate rounds, so whatever else the machine does
    // weighs on both; the medians of every round's readings are compared. (Not compared with the
    // profiler's own GPU time: it stops the CPU each frame until the GPU is idle, and an idle GPU
    // runs slower, so the two read 1.5 to 4 times apart here.)
    let mut small_eng = engine(320, 180).expect("a small engine");
    let mut big_eng = engine(1920, 1080).expect("a large engine");
    small_eng.profiler.set_gpu_frame_clock(true);
    big_eng.profiler.set_gpu_frame_clock(true);
    let (mut small, mut large) = (Vec::new(), Vec::new());
    for round in 0..3 {
        for (e, out) in [(&mut small_eng, &mut small), (&mut big_eng, &mut large)] {
            for f in 0..30 {
                frame(e);
                // (the first frames of a round settle the engine's own work)
                if round > 0 || f >= 10 {
                    if let Some((ms, _)) = e.profiler.gpu_frame_time() {
                        out.push(ms);
                    }
                }
            }
        }
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let (small, large) = (median(&mut small), median(&mut large));
    eprintln!("clock: {small:.3} ms a frame at 320x180, {large:.3} ms at 1920x1080");
    assert!(
        large > 1.25 * small,
        "the clock does not follow the GPU's work: {small:.3} ms at 320x180, {large:.3} ms at 1080p"
    );

    // Off again: no reading.
    eng.profiler.set_gpu_frame_clock(false);
    frame(&mut eng);
    assert!(
        eng.profiler.gpu_frame_time().is_none(),
        "a reading after the clock went off"
    );
}

/// Diagnostic, run by name: what the clock costs a frame. One engine at 1080p, the clock on and
/// off in alternate blocks of 30 frames, ten of each: the median wall time of a frame in each.
#[test]
#[ignore]
fn gpu_frame_clock_cost() {
    let Some(mut eng) = engine(1920, 1080) else {
        return;
    };
    for _ in 0..30 {
        frame(&mut eng);
    }
    let (mut on, mut off) = (Vec::new(), Vec::new());
    for block in 0..20 {
        let clock = block % 2 == 0;
        eng.profiler.set_gpu_frame_clock(clock);
        for _ in 0..30 {
            let t = std::time::Instant::now();
            frame(&mut eng);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if clock {
                on.push(ms)
            } else {
                off.push(ms)
            }
        }
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (v[v.len() / 4], v[v.len() / 2], v[3 * v.len() / 4])
    };
    eprintln!(
        "frame wall time, quartiles (ms): clock on {:?}, off {:?}",
        median(&mut on),
        median(&mut off)
    );
}
