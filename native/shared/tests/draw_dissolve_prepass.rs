//! A static cached model drawn with a dissolve (`set_immediate_dissolve`) takes the same dither in
//! the depth prepass as in its colour: as it fades out, what stands behind it shows through the
//! pixels it gives up. With solid prepass depth those pixels were rejected for everything behind
//! and came out empty, and a cross-fade between two levels of a model popped.
#![cfg(feature = "models3d")]

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::ModelManager;
use bloom_shared::renderer::Renderer;

const W: u32 = 320;
const H: u32 = 180;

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
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    // One frame's dither as it is, not blended over frames.
    eng.renderer.set_taa_enabled(false);
    // At the window's resolution: an upscale mixes the dither's pixels.
    eng.renderer.set_render_scale(1.0);
    Some(eng)
}

/// A frame of the model (green) in front of the red block, drawn with `dissolve`: RGB as displayed, 0 to 1.
fn frame(eng: &mut EngineState, model: u64, dissolve: f32) -> Vec<[f64; 3]> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    r.begin_mode_3d(0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_directional_light(0.0, 0.0, -1.0, 255.0, 255.0, 255.0, 1.0);
    r.set_ambient_light(255.0, 255.0, 255.0, 1.0);
    // The red block well behind, wider than the model.
    r.draw_cube(0.0, 0.0, -6.0, 12.0, 12.0, 1.0, 220.0, 20.0, 20.0, 255.0);
    r.set_immediate_dissolve(dissolve);
    r.draw_model_cached(model, [0.0, 0.0, 0.0], 3.0, [0.1, 1.0, 0.1, 1.0]);
    r.set_immediate_dissolve(0.0);
    r.screenshot_requested = true;
    eng.end_frame();
    let pic = eng
        .renderer
        .screenshot_data
        .take()
        .expect("no screenshot")
        .2;
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_DISSOLVE") {
        let rgba: Vec<u8> = pic
            .chunks(4)
            .flat_map(|p| [p[2], p[1], p[0], 255])
            .collect();
        let path = std::path::Path::new(&dir).join(format!("dissolve_{dissolve:+.2}.png"));
        image::save_buffer(&path, &rgba, W, H, image::ColorType::Rgba8).unwrap();
    }
    // BGRA, as displayed (the edge filtering mixes neighbours in these values, after the tonemap)
    pic.chunks(4)
        .map(|p| {
            [
                p[2] as f64 / 255.0,
                p[1] as f64 / 255.0,
                p[0] as f64 / 255.0,
            ]
        })
        .collect()
}

/// The model's square on screen: the middle third each way.
fn square() -> impl Iterator<Item = usize> {
    (H / 3..2 * H / 3).flat_map(|y| (W / 3..2 * W / 3).map(move |x| (y * W + x) as usize))
}

fn mean(pic: &[[f64; 3]], at: impl Iterator<Item = usize>) -> [f64; 3] {
    let (mut m, mut n) = ([0.0; 3], 0.0);
    for i in at {
        (0..3).for_each(|k| m[k] += pic[i][k]);
        n += 1.0;
    }
    m.map(|v| v / n)
}

fn lum(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// The model's share of its square, and the share left empty (dark). Each pixel is taken as a
/// share of the way from the block's red to the model's green: the picture's edge filtering mixes
/// neighbouring pixels, so one is often part of each.
fn coverage(pic: &[[f64; 3]], green: [f64; 3], red: [f64; 3]) -> (f64, f64) {
    let (mut kept, mut empty, mut n) = (0.0, 0.0, 0.0);
    let floor = 0.3 * lum(red).min(lum(green));
    let den: f64 = (0..3).map(|k| (green[k] - red[k]).powi(2)).sum();
    for i in square() {
        let c = pic[i];
        n += 1.0;
        if lum(c) < floor {
            empty += 1.0;
            continue;
        }
        let num: f64 = (0..3).map(|k| (c[k] - red[k]) * (green[k] - red[k])).sum();
        kept += (num / den).clamp(0.0, 1.0);
    }
    (kept / n, empty / n)
}

#[test]
fn a_dissolving_static_model_lets_what_is_behind_show_through() {
    let Some(mut eng) = engine() else {
        return;
    };
    let mut models = ModelManager::new();
    let cube = models.gen_mesh_cube(1.0, 1.0, 1.0);
    assert!(eng
        .renderer
        .cache_model_data(7, models.get(cube).expect("the cube")));
    // (a few frames first: pipelines made, the dither's frame noise moving)
    for _ in 0..3 {
        frame(&mut eng, 7, 0.0);
    }
    let whole = frame(&mut eng, 7, 0.0);
    let green = mean(&whole, square());
    // The block's red: a patch of it left of the model.
    let red = mean(
        &whole,
        (H / 2 - 4..H / 2 + 4)
            .flat_map(|y| (W / 6 - 4..W / 6 + 4).map(move |x| (y * W + x) as usize)),
    );
    assert!(
        green[1] > 1.5 * green[0] && red[0] > 1.5 * red[1],
        "green {green:?}, red {red:?}"
    );
    let mut wrong = Vec::new();
    for (d, kept) in [
        (-0.25, 0.75),
        (-0.5, 0.5),
        (-0.75, 0.25),
        (0.25, 0.75),
        (0.5, 0.5),
    ] {
        for _ in 0..3 {
            frame(&mut eng, 7, d);
        }
        let (got, empty) = coverage(&frame(&mut eng, 7, d), green, red);
        eprintln!("dissolve {d:+.2}: the model covers {got:.3} of its square, {empty:.3} empty");
        if (got - kept).abs() >= 0.03 {
            wrong.push(format!(
                "dissolve {d}: the model covers {got:.3} of its square ({kept} wanted)"
            ));
        }
        if empty >= 0.01 {
            wrong.push(format!(
                "dissolve {d}: {empty:.3} of the square is empty: the block behind did not show through"
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
