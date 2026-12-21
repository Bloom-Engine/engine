//! The volumetric clouds under a panning camera: the march's turn (one pixel of each 4x4 block a
//! frame, the rest carried over) leaves no blocks, streaks or bars while the camera turns.
//! `BLOOM_KEEP_CLOUDS=<dir>` keeps the pictures; `CLOUDPAN_*` set the size, frames and speed.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::Renderer;

fn engine_at(w: u32, h: u32) -> Option<EngineState> {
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
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.set_taa_enabled(true);
    Some(eng)
}

/// The clouds over a camera that pans: a deck at 2.2 to 3.4 km (big soft heaps, 1.8 edge
/// softness), settled still, then turned at 2 degrees a second (30 frames a second by default). Returns the
/// picture during the pan and, with `still`, one at the same heading after the camera rested.
/// `scale` is the render scale, `platform` asks for the platform upscaler (`CLOUDPAN_SCALE` and
/// `CLOUDS_MFX` override them).
fn pan_pictures(
    w: u32,
    h: u32,
    pan_frames: u32,
    start: f32,
    scale: f32,
    platform: bool,
    night: bool,
) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut eng = engine_at(w, h)?;
    let scale: f32 = std::env::var("CLOUDPAN_SCALE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(scale);
    eng.renderer.set_render_scale(scale);
    if platform || std::env::var_os("CLOUDS_MFX").is_some() {
        eprintln!(
            "platform upscaler: {}",
            eng.renderer.set_platform_upscaler(true)
        );
    }
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(0.5, 0.35, -0.7, 1.0);
    eng.renderer.set_cloud_shadows(0.5, 2200.0, 0.00025, 0.0);
    eng.renderer
        .set_volumetric_clouds(true, 2200.0, 3400.0, 0.5, 0.06);
    eng.renderer
        .set_volumetric_cloud_shape(5000.0, 350.0, 0.7, 1.8);
    if night {
        // The sun below the horizon, the clouds lit by the sky's and the game's ambient and a
        // moon, at a fixed exposure.
        eng.renderer.set_sun_direction(0.3, -0.3, -0.9, 0.5);
        eng.renderer.set_volumetric_cloud_light(0.3, 0.05, 30000.0);
        eng.renderer.set_auto_exposure(false);
        eng.renderer.set_manual_exposure(1.0);
    }
    let pitch: f32 = std::env::var("CLOUDPAN_PITCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if night { 0.14 } else { 0.25 });
    let shot = |eng: &mut EngineState, yaw_deg: f32, take: bool| -> Option<Vec<u8>> {
        let yaw = yaw_deg.to_radians();
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        // Looking 14 degrees up, so the deck fills most of the picture.
        r.begin_mode_3d(
            0.0,
            2.0,
            0.0,
            10.0 * yaw.sin(),
            2.0 + 10.0 * pitch,
            -10.0 * yaw.cos(),
            0.0,
            1.0,
            0.0,
            60.0,
            0.0,
        );
        if night {
            // A high, warm moon as the key light and a dim blue ambient.
            r.set_directional_light(-0.278, 0.938, 0.208, 254.0, 233.0, 195.0, 0.7);
            r.set_ambient_light(40.0, 50.0, 80.0, 0.3);
        } else {
            r.set_directional_light(0.5, 0.35, -0.7, 255.0, 244.0, 228.0, 3.0);
            r.set_ambient_light(150.0, 180.0, 230.0, 0.5);
        }
        r.draw_plane(0.0, 0.0, -200.0, 4000.0, 4000.0, 90.0, 110.0, 70.0, 255.0);
        r.screenshot_requested = take;
        eng.end_frame();
        take.then(|| {
            eng.renderer
                .screenshot_data
                .take()
                .expect("no screenshot")
                .2
        })
    };
    if std::env::var_os("CLOUDS_NO_TAA").is_some() {
        eng.renderer.set_taa_enabled(false);
    }
    for _ in 0..90 {
        shot(&mut eng, start, false);
    }
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_CLOUDS") {
        let pic = shot(&mut eng, start, true)?;
        let rgba: Vec<u8> = pic
            .chunks(4)
            .flat_map(|p| [p[2], p[1], p[0], p[3]])
            .collect();
        image::save_buffer(
            std::path::Path::new(&dir).join("pan_start.png"),
            &rgba,
            w,
            h,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
    // 2 degrees a second at 60 frames a second.
    let fps: f32 = std::env::var("CLOUDPAN_FPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30.0);
    let step = 2.0 / fps;
    let timed = std::env::var_os("CLOUDPAN_TIME").is_some();
    let cost = |eng: &mut EngineState| {
        let rows = eng.profiler.snapshot();
        let ms = |label: &str| {
            rows.iter()
                .find_map(|(l, _, gpu)| (*l == label).then_some(*gpu))
                .flatten()
                .map_or(-1.0, |us| us / 1000.0)
        };
        (ms("vclouds_carry"), ms("vclouds_march"), ms("taa_pass"))
    };
    if timed {
        eng.profiler.set_enabled(true);
        eng.profiler.set_serial_passes(Some(true));
        eng.profiler.set_enabled(false);
        eng.profiler.set_enabled(true);
    }
    for i in 1..pan_frames {
        shot(&mut eng, start + step * i as f32, false);
    }
    let end = start + step * pan_frames as f32;
    if timed {
        eprintln!(
            "CLOUDPAN cost (carry, march, taa) ms panning: {:.3?}",
            cost(&mut eng)
        );
    }
    let panned = shot(&mut eng, end, true)?;
    for _ in 0..30 {
        shot(&mut eng, end, false);
    }
    if timed {
        eng.profiler.set_enabled(false);
        eng.profiler.set_enabled(true);
    }
    for _ in 0..60 {
        shot(&mut eng, end, false);
    }
    if timed {
        eprintln!(
            "CLOUDPAN cost (carry, march, taa) ms still: {:.3?}",
            cost(&mut eng)
        );
    }
    let still = shot(&mut eng, end, true)?;
    Some((panned, still))
}

/// The vertical bars of the march's turn in a picture of the night pan: the mean of each column
/// over the clouds' body (a band in the upper right), less its 9-column mean; the largest Fourier
/// amplitude (8-bit levels) at a period of 10.5 to 13.5 columns, the 4-pixel period of the turn's
/// blocks at 3200 wide and a 0.67 render scale. About 0.003 without bars.
fn turn_columns(pic: &[u8], w: u32, h: u32) -> f64 {
    let (rows, cols) = (
        h * 123 / 1000..h * 221 / 1000,
        w * 656 / 1000..w * 937 / 1000,
    );
    let col: Vec<f64> = cols
        .clone()
        .map(|x| {
            rows.clone()
                .map(|y| {
                    let i = ((y * w + x) * 4) as usize;
                    (pic[i] as f64 + pic[i + 1] as f64 + pic[i + 2] as f64) / 3.0
                })
                .sum::<f64>()
                / rows.len() as f64
        })
        .collect();
    let n = col.len();
    let fine: Vec<f64> = (8..n - 8)
        .map(|i| col[i] - col[i - 4..=i + 4].iter().sum::<f64>() / 9.0)
        .collect();
    let n = fine.len();
    (1..n / 2)
        .filter(|&k| (10.5..13.5).contains(&(n as f64 / k as f64)))
        .map(|k| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, v) in fine.iter().enumerate() {
                let a = std::f64::consts::TAU * (k * i) as f64 / n as f64;
                re += v * a.cos();
                im -= v * a.sin();
            }
            (re * re + im * im).sqrt() / n as f64
        })
        .fold(0.0, f64::max)
}

/// A slow pan at night, the clouds lit only by the sky, the ambient and the moon, shows no
/// vertical bars. With every turn block marched in the same order, a column of each block was
/// marched in the same frames, and each column of the picture had its own age; while the camera
/// turned the carry smoothed the older ones, and the columns came out as faint bars of the turn's
/// period (amplitude 0.014 panning, 0.003 still). Each block now starts at its own turn: 0.003.
/// By day the sun's light hides them.
#[test]
fn panning_clouds_at_night_show_no_turn_columns() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let (w, h) = (3200, 2036);
    let frames = std::env::var("CLOUDPAN_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300);
    let Some((panned, still)) = pan_pictures(w, h, frames, 0.0, 0.67, true, true) else {
        return;
    };
    let (moving, rest) = (turn_columns(&panned, w, h), turn_columns(&still, w, h));
    eprintln!("CLOUDPAN night turn columns: panning {moving:.4}, still {rest:.4}");
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_CLOUDS") {
        for (name, pic) in [("night_moving.png", &panned), ("night_still.png", &still)] {
            let rgba: Vec<u8> = pic
                .chunks(4)
                .flat_map(|p| [p[2], p[1], p[0], p[3]])
                .collect();
            image::save_buffer(
                std::path::Path::new(&dir).join(name),
                &rgba,
                w,
                h,
                image::ColorType::Rgba8,
            )
            .unwrap();
        }
    }
    assert!(
        moving <= 0.005,
        "the night pan shows the march's turn as vertical bars: amplitude {moving:.4} (still {rest:.4})"
    );
}

/// How much of a picture's fine detail repeats with the march's 8-pixel period (a 4x4 block of the
/// half-resolution march): the luminance less its 9x9 mean, squared, averaged over each of the 64
/// places in an 8x8 tile; the spread of those 64 means over their average. A picture without the
/// pattern gives about 0.02 to 0.05 (the sky's own detail), the pattern well above.
fn block_energy(pic: &[u8], w: u32, rows: std::ops::Range<u32>) -> f64 {
    let lum = |x: u32, y: u32| {
        let i = ((y * w + x) * 4) as usize;
        // BGRA
        0.0722 * pic[i] as f64 + 0.7152 * pic[i + 1] as f64 + 0.2126 * pic[i + 2] as f64
    };
    let mut sum = [0f64; 64];
    let mut n = [0usize; 64];
    for y in rows.start + 4..rows.end - 4 {
        for x in 4..w - 4 {
            let mut m = 0.0;
            for dy in 0..9 {
                for dx in 0..9 {
                    m += lum(x + dx - 4, y + dy - 4);
                }
            }
            let hp = lum(x, y) - m / 81.0;
            let k = ((y % 8) * 8 + x % 8) as usize;
            sum[k] += hp * hp;
            n[k] += 1;
        }
    }
    let means: Vec<f64> = (0..64).map(|k| sum[k] / n[k].max(1) as f64).collect();
    let avg = means.iter().sum::<f64>() / 64.0;
    let var = means.iter().map(|m| (m - avg).powi(2)).sum::<f64>() / 64.0;
    var.sqrt() / avg.max(1e-9)
}

/// A panning camera keeps the clouds clean under TAA at a 0.75 render scale: no blocks along their
/// edges (the 4x4 turn the march's pixels are marched in), and no streaks. TAA's moving-detail lock
/// once held unrectified cloud history for as long as the camera turned, which smeared the clouds
/// into vertical streaks and flat blocks (rms 7.1 against the settled view, 5.0 without it).
#[test]
fn panning_clouds_stay_clean_under_taa() {
    pan_check();
}

fn pan_check() -> Option<()> {
    if !Renderer::volumetric_clouds_supported() {
        return None;
    }
    let env = |k: &str, d: u32| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (w, h) = (env("CLOUDPAN_W", 1600), env("CLOUDPAN_H", 1018));
    let frames = env("CLOUDPAN_FRAMES", 60);
    // TAA reconstructs the output from three quarters of it, the scale most quality levels use.
    let (panned, still) = pan_pictures(w, h, frames, 0.0, 0.75, false, false)?;
    // The same heading reached without a pan: settled for 90 frames, then 90 more.
    let fps: f32 = std::env::var("CLOUDPAN_FPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30.0);
    let (_, reference) =
        pan_pictures(w, h, 1, 2.0 / fps * (frames - 1) as f32, 0.75, false, false)?;
    let lum = |pic: &[u8], i: usize| {
        0.0722 * pic[i * 4] as f64 + 0.7152 * pic[i * 4 + 1] as f64 + 0.2126 * pic[i * 4 + 2] as f64
    };
    let rows_n = (h * 55 / 100) as usize;
    let diff: Vec<u8> = (0..rows_n * w as usize)
        .flat_map(|i| {
            let d = (128.0 + 4.0 * (lum(&panned, i) - lum(&reference, i))).clamp(0.0, 255.0) as u8;
            [d, d, d, 255]
        })
        .collect();
    let rms = ((0..rows_n * w as usize)
        .map(|i| (lum(&panned, i) - lum(&reference, i)).powi(2))
        .sum::<f64>()
        / (rows_n as f64 * w as f64))
        .sqrt();
    eprintln!(
        "CLOUDPAN error against a settled view: rms {rms:.2} (8-bit), its block energy {:.3}",
        block_energy(&diff, w, 0..rows_n as u32)
    );
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_CLOUDS") {
        let rgba: Vec<u8> = reference
            .chunks(4)
            .flat_map(|p| [p[2], p[1], p[0], p[3]])
            .collect();
        image::save_buffer(
            std::path::Path::new(&dir).join("pan_reference.png"),
            &rgba,
            w,
            h,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_CLOUDS") {
        for (name, pic) in [("pan_moving.png", &panned), ("pan_still.png", &still)] {
            let rgba: Vec<u8> = pic
                .chunks(4)
                .flat_map(|p| [p[2], p[1], p[0], p[3]])
                .collect();
            image::save_buffer(
                std::path::Path::new(&dir).join(name),
                &rgba,
                w,
                h,
                image::ColorType::Rgba8,
            )
            .unwrap();
        }
    }
    let rows = 0..h * 55 / 100;
    let (moving, rest) = (
        block_energy(&panned, w, rows.clone()),
        block_energy(&still, w, rows),
    );
    eprintln!("CLOUDPAN block energy at {w}x{h}: panning {moving:.3}, still {rest:.3}");
    assert!(
        rms < 6.0,
        "the panned clouds are {rms:.2} (8-bit rms) from the same heading reached still; TAA smears them"
    );
    assert!(
        moving < rest * 2.0 + 0.05,
        "a panning camera shows the march's 8-pixel blocks: {moving:.3} against {rest:.3} at rest"
    );
    Some(())
}

/// How strongly a band of rows is striped upright: the means of its columns, less their 9-wide
/// running mean, rms (8-bit luminance).
fn column_stripes(pic: &[u8], w: u32, rows: std::ops::Range<u32>) -> f64 {
    let n = (rows.end - rows.start) as f64;
    let cols: Vec<f64> = (0..w)
        .map(|x| {
            rows.clone()
                .map(|y| {
                    let i = ((y * w + x) * 4) as usize;
                    0.0722 * pic[i] as f64 + 0.7152 * pic[i + 1] as f64 + 0.2126 * pic[i + 2] as f64
                })
                .sum::<f64>()
                / n
        })
        .collect();
    let inner = 8..cols.len() - 8;
    let len = inner.len() as f64;
    (inner
        .map(|x| (cols[x] - cols[x - 4..=x + 4].iter().sum::<f64>() / 9.0).powi(2))
        .sum::<f64>()
        / len)
        .sqrt()
}

/// A turning camera brings the sky in from above along the top of the picture. The march's pixels
/// there once carried last frame's top row (the history's filter repeats its edge), not the cloud
/// coming in, and dragged it down the picture as upright streaks in the 4-pixel period of the turn's
/// columns, through either upscaler at a render scale below 1 and through TAA at 1 as well. Checked
/// at 0.67 with the platform upscaler where there is one (TAA where not) and at 0.75 with TAA.
#[test]
fn panning_clouds_have_no_streaks_along_the_top() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let (w, h, frames) = (1600, 1018, 150);
    for (scale, platform) in [(0.67, true), (0.75, false)] {
        let Some((panned, _)) = pan_pictures(w, h, frames, 0.0, scale, platform, false) else {
            return;
        };
        let Some((_, reference)) = pan_pictures(
            w,
            h,
            1,
            2.0 / 30.0 * (frames - 1) as f32,
            scale,
            platform,
            false,
        ) else {
            return;
        };
        let top = 0..h * 3 / 100;
        let (moving, still) = (
            column_stripes(&panned, w, top.clone()),
            column_stripes(&reference, w, top.clone()),
        );
        let lum = |pic: &[u8], i: usize| {
            0.0722 * pic[i * 4] as f64
                + 0.7152 * pic[i * 4 + 1] as f64
                + 0.2126 * pic[i * 4 + 2] as f64
        };
        let n = (top.end * w) as usize;
        let rms = ((0..n)
            .map(|i| (lum(&panned, i) - lum(&reference, i)).powi(2))
            .sum::<f64>()
            / n as f64)
            .sqrt();
        eprintln!(
            "CLOUDTOP scale {scale} platform {platform}: stripes panning {moving:.3}, still {still:.3}; rms against still {rms:.2}"
        );
        if let Some(dir) = std::env::var_os("BLOOM_KEEP_CLOUDS") {
            let rgba: Vec<u8> = panned
                .chunks(4)
                .flat_map(|p| [p[2], p[1], p[0], p[3]])
                .collect();
            image::save_buffer(
                std::path::Path::new(&dir).join(format!("top_{scale}_{platform}.png")),
                &rgba,
                w,
                h,
                image::ColorType::Rgba8,
            )
            .unwrap();
        }
        // Before: rms 6.3 (0.67, platform) and 6.0 (0.75, TAA); after 3.6 and 3.1.
        assert!(
            rms < 4.5,
            "the top of the panned picture is {rms:.2} (8-bit rms) from the same heading still, at {scale} (platform upscaler {platform}): streaks"
        );
        assert!(
            moving < still * 1.5 + 0.1,
            "streaks along the top while panning at {scale} (platform upscaler {platform}): {moving:.3} against {still:.3} still"
        );
    }
}
