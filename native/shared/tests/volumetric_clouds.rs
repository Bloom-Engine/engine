//! The volumetric clouds (`set_volumetric_clouds`) over a procedural sky and a ground plane: they
//! change the sky where the deck covers it and leave the ground in front of them alone, they settle
//! over frames, and their march time is printed. `BLOOM_KEEP_CLOUDS=<dir>` keeps the pictures.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::Renderer;

const W: u32 = 640;
const H: u32 = 360;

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
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, W, H));
    eng.renderer.set_taa_enabled(true);
    Some(eng)
}

/// A frame looking out over a plain toward the horizon, the sun ahead and to the side.
fn frame(eng: &mut EngineState, shot: bool) -> Option<Vec<u8>> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    r.begin_mode_3d(0.0, 2.0, 0.0, 0.0, 2.6, -10.0, 0.0, 1.0, 0.0, 75.0, 0.0);
    r.set_directional_light(0.5, 0.45, -0.7, 255.0, 244.0, 228.0, 3.0);
    r.set_ambient_light(150.0, 180.0, 230.0, 0.6);
    r.draw_plane(0.0, 0.0, -200.0, 600.0, 600.0, 110.0, 100.0, 80.0, 255.0);
    r.screenshot_requested = shot;
    eng.end_frame();
    shot.then(|| {
        eng.renderer
            .screenshot_data
            .take()
            .expect("no screenshot")
            .2
    })
}

fn keep(name: &str, rgba: &[u8]) {
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_CLOUDS") {
        let path = std::path::Path::new(&dir).join(name);
        // The screenshot is BGRA.
        let rgba: Vec<u8> = rgba
            .chunks(4)
            .flat_map(|p| [p[2], p[1], p[0], p[3]])
            .collect();
        image::save_buffer(&path, &rgba, W, H, image::ColorType::Rgba8).unwrap();
    }
}

fn differs(a: &[u8], b: &[u8], rows: std::ops::Range<u32>) -> f64 {
    let mut n = 0usize;
    let mut changed = 0usize;
    for y in rows {
        for x in 0..W {
            let i = ((y * W + x) * 4) as usize;
            n += 1;
            if (0..3).any(|c| (a[i + c] as i32 - b[i + c] as i32).abs() > 6) {
                changed += 1;
            }
        }
    }
    changed as f64 / n as f64
}

#[test]
fn volumetric_clouds_fill_the_sky_and_leave_the_ground() {
    if !Renderer::volumetric_clouds_supported() {
        eprintln!("skip: no volumetric clouds on this platform");
        return;
    }
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU device");
        return;
    };
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(0.5, 0.45, -0.7, 1.0);
    eng.renderer.set_cloud_shadows(0.0, 1200.0, 0.0006, 0.0);
    eng.profiler.set_enabled(true);
    for _ in 0..8 {
        frame(&mut eng, false);
    }
    let clear = frame(&mut eng, true).unwrap();
    let clear_next = frame(&mut eng, true).unwrap();
    keep("clouds_off.png", &clear);
    eng.renderer
        .set_volumetric_clouds(true, 1200.0, 2400.0, 0.55, 0.05);
    let first = frame(&mut eng, true).unwrap();
    keep("clouds_first.png", &first);
    for _ in 0..30 {
        frame(&mut eng, false);
    }
    let settled = frame(&mut eng, true).unwrap();
    keep("clouds_on.png", &settled);
    let next = frame(&mut eng, true).unwrap();
    let rows = eng.profiler.snapshot();
    let ms = |label: &str| {
        rows.iter()
            .find_map(|(l, _, gpu)| (*l == label).then_some(*gpu))
            .flatten()
            .map_or(-1.0, |us| us / 1000.0)
    };
    // The horizon sits at the middle row; the sky above it, the ground below.
    let sky = differs(&clear, &settled, 0..H / 2 - 8);
    let ground = differs(&clear, &settled, H / 2 + 20..H);
    let flicker = differs(&settled, &next, 0..H / 2 - 8);
    let flicker_clear = differs(&clear, &clear_next, 0..H / 2 - 8);
    eprintln!(
        "clouds: sky changed {:.1} %, ground {:.2} %, frame to frame {:.2} % ({:.2} % without clouds); march {:.2} ms, \
         apply {:.2} ms",
        sky * 100.0,
        ground * 100.0,
        flicker * 100.0,
        flicker_clear * 100.0,
        ms("vclouds_march"),
        ms("vclouds_apply"),
    );
    assert!(
        sky > 0.05,
        "the clouds changed only {:.1} % of the sky",
        sky * 100.0
    );
    assert!(
        ground < 0.01,
        "the clouds changed {:.2} % of the ground",
        ground * 100.0
    );
    assert!(
        flicker < flicker_clear + 0.02,
        "settled clouds change {:.2} % of the sky a frame, the clear sky {:.2} %",
        flicker * 100.0,
        flicker_clear * 100.0
    );
}
