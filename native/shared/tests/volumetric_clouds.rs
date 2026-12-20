//! The volumetric clouds (`set_volumetric_clouds`) over a procedural sky and a ground plane: they
//! change the sky where the deck covers it and leave the ground in front of them alone, they settle
//! over frames, and their march time is printed. `BLOOM_KEEP_CLOUDS=<dir>` keeps the pictures.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::Renderer;

const W: u32 = 640;
const H: u32 = 360;

fn engine() -> Option<EngineState> {
    engine_at(W, H)
}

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

/// A frame looking out over a plain toward the horizon, the sun ahead and to the side.
fn frame(eng: &mut EngineState, shot: bool) -> Option<Vec<u8>> {
    frame_yaw(eng, shot, 0.0)
}

/// `frame` with the camera turned `yaw` radians to the right. A tall dark tower stands ahead and
/// to the left, against the sky, 60 m off.
fn frame_yaw(eng: &mut EngineState, shot: bool, yaw: f32) -> Option<Vec<u8>> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    let (s, c) = (yaw.sin(), yaw.cos());
    r.begin_mode_3d(
        0.0,
        2.0,
        0.0,
        10.0 * s,
        2.6,
        -10.0 * c,
        0.0,
        1.0,
        0.0,
        75.0,
        0.0,
    );
    r.set_directional_light(0.5, 0.45, -0.7, 255.0, 244.0, 228.0, 3.0);
    r.set_ambient_light(150.0, 180.0, 230.0, 0.6);
    r.draw_plane(0.0, 0.0, -200.0, 600.0, 600.0, 110.0, 100.0, 80.0, 255.0);
    r.draw_cube(-22.0, 30.0, -60.0, 8.0, 60.0, 8.0, 40.0, 35.0, 30.0, 255.0);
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
    // Each pass timed alone (completion shares would charge it for the passes it overlaps).
    eng.profiler.set_serial_passes(Some(true));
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
    // Timed over 40 settled frames (the profiler's averages start again).
    eng.profiler.set_enabled(false);
    eng.profiler.set_enabled(true);
    for _ in 0..40 {
        frame(&mut eng, false);
    }
    let rows = eng.profiler.snapshot();
    let settled = frame(&mut eng, true).unwrap();
    keep("clouds_on.png", &settled);
    let next = frame(&mut eng, true).unwrap();
    let ms = |label: &str| {
        rows.iter()
            .find_map(|(l, _, gpu)| (*l == label).then_some(*gpu))
            .flatten()
            .map_or(-1.0, |us| us / 1000.0)
    };
    // The horizon sits at the middle row; the sky above it, the ground below.
    let sky = differs(&clear, &settled, 0..H / 2 - 8);
    // The tower against the sky: its face in shade, columns 220 to 242 above the horizon (it
    // stands 22 m left of the view's axis, 60 m off). Its sunlit face is left out: the light the
    // sky bounces onto it changes with the clouds.
    let tower: Vec<usize> = (0..H / 2 - 8)
        .flat_map(|y| (220..242).map(move |x| (y * W + x) as usize))
        .collect();
    let tower_changed = tower
        .iter()
        .filter(|&&i| {
            (0..3).any(|c| (clear[i * 4 + c] as i32 - settled[i * 4 + c] as i32).abs() > 6)
        })
        .count();
    let ground = differs(&clear, &settled, H / 2 + 20..H);
    let flicker = differs(&settled, &next, 0..H / 2 - 8);
    let flicker_clear = differs(&clear, &clear_next, 0..H / 2 - 8);
    eprintln!(
        "clouds: sky changed {:.1} %, ground {:.2} %, frame to frame {:.2} % ({:.2} % without clouds); carry {:.2} ms, march {:.2} ms, \
         apply {:.2} ms",
        sky * 100.0,
        ground * 100.0,
        flicker * 100.0,
        flicker_clear * 100.0,
        ms("vclouds_carry"),
        ms("vclouds_march"),
        ms("vclouds_apply"),
    );
    assert!(
        tower.len() > 500,
        "the tower covers only {} sky pixels",
        tower.len()
    );
    assert!(
        tower_changed * 100 < tower.len(),
        "the clouds drew over {tower_changed} of the tower's {} pixels",
        tower.len()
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

/// The march's GPU time at 1920 x 1080 (render scale 1: the march at 960 x 540, one pixel in
/// sixteen a frame), the same sky; printed, not judged.
#[test]
fn volumetric_cloud_cost_at_1080p() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(mut eng) = engine_at(1920, 1080) else {
        return;
    };
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(0.5, 0.45, -0.7, 1.0);
    eng.renderer.set_cloud_shadows(0.0, 1200.0, 0.0006, 0.0);
    eng.renderer
        .set_volumetric_clouds(true, 1200.0, 2400.0, 0.55, 0.05);
    eng.profiler.set_enabled(true);
    eng.profiler.set_serial_passes(Some(true));
    for quality in [1u32, 0] {
        eng.renderer.set_volumetric_cloud_quality(quality);
        for _ in 0..30 {
            frame(&mut eng, false);
        }
        let mut out = Vec::new();
        for _ in 0..3 {
            eng.profiler.set_enabled(false);
            eng.profiler.set_enabled(true);
            for _ in 0..30 {
                frame(&mut eng, false);
            }
            let rows = eng.profiler.snapshot();
            let ms = |label: &str| {
                rows.iter()
                    .find_map(|(l, _, gpu)| (*l == label).then_some(*gpu))
                    .flatten()
                    .map_or(-1.0, |us| us / 1000.0)
            };
            out.push((
                ms("vclouds_carry"),
                ms("vclouds_march"),
                ms("vclouds_apply"),
                ms("vclouds_env"),
            ));
        }
        eprintln!(
            "clouds at 1080p, quality {}, (carry, march, apply, environment band) ms over three windows: {out:.2?}",
            if quality == 1 { "high" } else { "low" }
        );
    }
}

/// The low quality (phones, the TV, the web) still fills the sky with clouds where the high one does,
/// and they look alike: the same scene, both settled, 8-bit pictures compared over the sky.
#[test]
fn the_low_quality_draws_the_same_clouds() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(mut eng) = engine() else {
        return;
    };
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(0.5, 0.45, -0.7, 1.0);
    eng.renderer.set_cloud_shadows(0.0, 1200.0, 0.0006, 0.0);
    eng.renderer
        .set_volumetric_clouds(true, 1200.0, 2400.0, 0.55, 0.05);
    let mut pictures = Vec::new();
    for quality in [1u32, 0] {
        eng.renderer.set_volumetric_cloud_quality(quality);
        for _ in 0..90 {
            frame(&mut eng, false);
        }
        pictures.push(frame(&mut eng, true).unwrap());
    }
    keep("clouds_high.png", &pictures[0]);
    keep("clouds_low.png", &pictures[1]);
    let rows = 0..H / 2 - 8;
    let n = (rows.end * W * 3) as f64;
    let mse = (0..(rows.end * W) as usize)
        .flat_map(|i| (0..3).map(move |c| (i, c)))
        .map(|(i, c)| (pictures[0][i * 4 + c] as f64 - pictures[1][i * 4 + c] as f64).powi(2))
        .sum::<f64>()
        / n;
    let psnr = 10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10();
    eprintln!("low quality against high over the sky: {psnr:.1} dB");
    assert!(
        psnr > 26.0,
        "the low quality's clouds are {psnr:.1} dB from the high one's"
    );
}

/// Turning the camera: the clouds come along from their history without holes or smears. After a
/// turn of 30 degrees over 30 frames, the frame is held to one rendered after resting at the end
/// pose.
#[test]
fn volumetric_clouds_follow_a_turning_camera() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(mut eng) = engine() else {
        return;
    };
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(0.5, 0.45, -0.7, 1.0);
    eng.renderer.set_cloud_shadows(0.0, 1200.0, 0.0006, 0.0);
    eng.renderer
        .set_volumetric_clouds(true, 1200.0, 2400.0, 0.55, 0.05);
    if std::env::var_os("CLOUDS_NO_TAA").is_some() {
        eng.renderer.set_taa_enabled(false);
    }
    let turn = 30f32.to_radians();
    for _ in 0..40 {
        frame_yaw(&mut eng, false, 0.0);
    }
    for i in 1..30 {
        frame_yaw(&mut eng, false, turn * i as f32 / 30.0);
    }
    let turned = frame_yaw(&mut eng, true, turn).unwrap();
    for _ in 0..60 {
        frame_yaw(&mut eng, false, turn);
    }
    let rested = frame_yaw(&mut eng, true, turn).unwrap();
    keep("clouds_turned.png", &turned);
    keep("clouds_rested.png", &rested);
    let rows = 0..H / 2 - 8;
    let n = (rows.end * W * 3) as f64;
    let mse = (0..(rows.end * W) as usize)
        .flat_map(|i| (0..3).map(move |c| (i, c)))
        .map(|(i, c)| (turned[i * 4 + c] as f64 - rested[i * 4 + c] as f64).powi(2))
        .sum::<f64>()
        / n;
    let psnr = 10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10();
    eprintln!("clouds after a turn against at rest: {psnr:.1} dB over the sky");
    // (28 dB: whiter clouds against the blue raise the error of the same lag; at 29.6 dB the turned
    // frame shows no hole or smear, only a little softness)
    assert!(
        psnr > 28.0,
        "after a turn the sky is {psnr:.1} dB from the rested one"
    );
}

/// A thick cloud's sunlit top is about as bright as a white surface in the same sun (a cumulus
/// reflects 70 to 80 % of the light, as a white wall does). Seen from above the layer: the camera
/// at 3.3 km over a closed deck from 1.5 to 2.7 km, the sun behind it at 50 degrees, a white block
/// (sRGB 230, about 0.8 linear) floating beside the view at the camera's height. The ratio of the
/// cloud's brightness to the block's top is printed and held to at least 0.75.
#[test]
fn a_sunlit_cloud_top_is_as_bright_as_a_white_surface() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(mut eng) = engine() else {
        return;
    };
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(0.0, 0.77, 0.64, 1.0);
    eng.renderer.set_cloud_shadows(0.0, 1500.0, 0.0006, 0.0);
    eng.renderer
        .set_volumetric_clouds(true, 1500.0, 2700.0, 1.0, 0.04);
    // A low, fixed exposure: both surfaces well below the tonemapper's shoulder, where it is near
    // linear (compared near white, twice the light read as the same 8-bit value).
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_manual_exposure(0.12);
    let shot = |eng: &mut EngineState, s: bool| {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(
            0.0, 3300.0, 0.0, 0.0, 3000.0, -600.0, 0.0, 1.0, 0.0, 60.0, 0.0,
        );
        r.set_directional_light(0.0, 0.77, 0.64, 255.0, 250.0, 240.0, 3.0);
        r.set_ambient_light(150.0, 180.0, 230.0, 0.3);
        r.draw_cube(
            -60.0, 3260.0, -160.0, 40.0, 4.0, 40.0, 230.0, 230.0, 230.0, 255.0,
        );
        r.screenshot_requested = s;
        eng.end_frame();
        s.then(|| {
            eng.renderer
                .screenshot_data
                .take()
                .expect("no screenshot")
                .2
        })
    };
    for _ in 0..40 {
        shot(&mut eng, false);
    }
    let pic = shot(&mut eng, true).unwrap();
    keep("clouds_top.png", &pic);
    // BGRA, sRGB; linear luminance of a pixel
    let lin = |v: u8| {
        let c = v as f64 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let lum = |x: u32, y: u32| {
        let i = ((y * W + x) * 4) as usize;
        0.0722 * lin(pic[i]) + 0.7152 * lin(pic[i + 1]) + 0.2126 * lin(pic[i + 2])
    };
    let mean = |x0: u32, x1: u32, y0: u32, y1: u32| {
        let mut s = 0.0;
        let mut n = 0.0;
        for y in y0..y1 {
            for x in x0..x1 {
                s += lum(x, y);
                n += 1.0;
            }
        }
        s / n
    };
    // The block's top: its brightest small patch in the left half.
    let block = (0..W / 2 - 8)
        .step_by(4)
        .flat_map(|x| (0..H - 8).step_by(4).map(move |y| (x, y)))
        .map(|(x, y)| mean(x, x + 8, y, y + 8))
        .fold(0.0f64, f64::max);
    // (the brightest patch of cloud below the block's height: the deck has holes)
    let cloud = (W / 2..W - 8)
        .step_by(4)
        .flat_map(|x| (H / 2..H - 8).step_by(4).map(move |y| (x, y)))
        .map(|(x, y)| mean(x, x + 8, y, y + 8))
        .fold(0.0f64, f64::max);
    let ratio = cloud / block;
    eprintln!("cloud top {cloud:.4} against the white block {block:.4} (linear): {ratio:.2}");
    assert!(
        block < 0.5,
        "the block is near the tonemapper's shoulder ({block:.3}): lower the exposure"
    );
    assert!(
        (0.7..1.4).contains(&ratio),
        "a sunlit cloud top is {ratio:.2} times as bright as a white surface (0.7 to 1.4 wanted)"
    );
}

/// Diagnostic, run by name: the deck from beside it at its own height, the sun from the left, at a
/// low fixed exposure, kept with BLOOM_KEEP_CLOUDS (clouds_side.png).
#[test]
#[ignore]
fn cloud_side_picture() {
    let Some(mut eng) = engine() else {
        return;
    };
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(-0.8, 0.45, 0.0, 1.0);
    eng.renderer.set_cloud_shadows(0.0, 1500.0, 0.0006, 0.0);
    eng.renderer
        .set_volumetric_clouds(true, 1500.0, 2700.0, 0.4, 0.04);
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_manual_exposure(0.15);
    if let Some(v) = std::env::var_os("CLOUD_SIDE_AMBIENT") {
        let a: f32 = v.to_str().unwrap().parse().unwrap();
        eng.renderer.set_volumetric_cloud_light(a, 1.0, 30000.0);
    }
    let mut pic = None;
    for f in 0..40 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(
            0.0, 1900.0, 0.0, 0.0, 2000.0, -1000.0, 0.0, 1.0, 0.0, 60.0, 0.0,
        );
        r.set_directional_light(-0.8, 0.45, 0.0, 255.0, 250.0, 240.0, 3.0);
        r.set_ambient_light(150.0, 180.0, 230.0, 0.3);
        r.screenshot_requested = f == 39;
        eng.end_frame();
        if f == 39 {
            pic = eng.renderer.screenshot_data.take();
        }
    }
    keep("clouds_side.png", &pic.expect("no screenshot").2);
}

/// The same deck from above (its tops) and from the ground (its bases), the sun high, at a low
/// fixed exposure: the median linear luminance of the grey (cloud) pixels in each. A fair-weather
/// cumulus' base is a fraction of its sunlit top, whatever the scene's ambient (`CLOUD_AMBIENT`
/// sets it; 0.3 by default).
#[test]
fn a_cloud_base_is_darker_than_its_top() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(mut eng) = engine() else {
        return;
    };
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(0.3, 0.87, 0.4, 1.0);
    eng.renderer.set_cloud_shadows(0.0, 1500.0, 0.0006, 0.0);
    eng.renderer
        .set_volumetric_clouds(true, 1500.0, 2700.0, 0.5, 0.04);
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_manual_exposure(0.12);
    let amb: f64 = std::env::var("CLOUD_AMBIENT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.3);
    let median = |eng: &mut EngineState, eye_y: f32, look_y: f32, name: &str| {
        let mut pic = None;
        for f in 0..160 {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(
                0.0, eye_y, 0.0, 0.0, look_y, -600.0, 0.0, 1.0, 0.0, 60.0, 0.0,
            );
            r.set_directional_light(0.3, 0.87, 0.4, 255.0, 250.0, 240.0, 3.0);
            r.set_ambient_light(150.0, 180.0, 230.0, amb);
            r.screenshot_requested = f == 159;
            eng.end_frame();
            if f == 159 {
                pic = eng.renderer.screenshot_data.take();
            }
        }
        let pic = pic.expect("no screenshot").2;
        keep(name, &pic);
        let lin = |v: u8| {
            let c = v as f64 / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        let mut l: Vec<f64> = pic
            .chunks(4)
            .filter_map(|p| {
                let (b, g, r) = (lin(p[0]), lin(p[1]), lin(p[2]));
                let y = 0.0722 * b + 0.7152 * g + 0.2126 * r;
                // grey: blue no more than a fifth over red (the sky is far bluer)
                (y > 0.005 && b < r * 1.2 + 0.002).then_some(y)
            })
            .collect();
        l.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = l.len();
        (
            if n > 0 { l[n / 2] } else { 0.0 },
            n as f64 / (W * H) as f64,
        )
    };
    let (top, top_n) = median(&mut eng, 3300.0, 3000.0, "clouds_tops.png");
    let (base, base_n) = median(&mut eng, 2.0, 400.0, "clouds_bases.png");
    eprintln!(
        "cloud tops {top:.4} ({:.0} % of the picture), bases {base:.4} ({:.0} %): base/top {:.2}",
        top_n * 100.0,
        base_n * 100.0,
        base / top.max(1e-6)
    );
    let ratio = base / top.max(1e-6);
    assert!(
        (0.2..0.5).contains(&ratio),
        "the bases are {ratio:.2} of the sunlit tops (0.2 to 0.5 wanted: a base under a tower is in its shade)"
    );
}

/// How much the clouds' shading follows the sun. The deck from beside it,
/// lit by the sun alone (no ambient) from the left and then from the right, at a low fixed
/// exposure: over the pixels that are cloud in both, the mean of |L - R| / (L + R) (0: lit the same
/// from either side; 1: each side lit only from its own). It was 0.12 with the many-scattered light
/// alone, the clouds lit evenly from every side.
#[test]
fn cloud_shading_follows_the_sun() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let lit = |sun: [f32; 3]| {
        let mut eng = engine()?;
        eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
        eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
        eng.renderer.set_sun_direction(sun[0], sun[1], sun[2], 1.0);
        eng.renderer.set_cloud_shadows(0.0, 1500.0, 0.0006, 0.0);
        eng.renderer
            .set_volumetric_clouds(true, 1500.0, 2700.0, 0.4, 0.04);
        eng.renderer.set_volumetric_cloud_light(0.0, 1.0, 30000.0);
        eng.renderer.set_auto_exposure(false);
        eng.renderer.set_manual_exposure(0.12);
        let mut pic = None;
        for f in 0..160 {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(
                0.0, 1900.0, 0.0, 0.0, 2000.0, -1000.0, 0.0, 1.0, 0.0, 60.0, 0.0,
            );
            r.set_directional_light(
                sun[0] as f64,
                sun[1] as f64,
                sun[2] as f64,
                255.0,
                250.0,
                240.0,
                3.0,
            );
            r.set_ambient_light(0.0, 0.0, 0.0, 0.0);
            r.screenshot_requested = f == 159;
            eng.end_frame();
            if f == 159 {
                pic = eng.renderer.screenshot_data.take();
            }
        }
        Some(pic.expect("no screenshot").2)
    };
    // Like the other tests here, none without an adapter (a runner with no Vulkan driver).
    let (Some(l), Some(r)) = (lit([-0.8, 0.45, -0.2]), lit([0.8, 0.45, -0.2])) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    keep("clouds_lit_left.png", &l);
    keep("clouds_lit_right.png", &r);
    let lin = |v: u8| {
        let c = v as f64 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let lum =
        |p: &[u8], i: usize| 0.0722 * lin(p[i]) + 0.7152 * lin(p[i + 1]) + 0.2126 * lin(p[i + 2]);
    let (mut s, mut n) = (0.0f64, 0.0f64);
    for i in (0..l.len()).step_by(4) {
        let grey = |p: &[u8]| (p[i] as f64) < p[i + 2] as f64 * 1.2 + 2.0;
        let (a, b) = (lum(&l, i), lum(&r, i));
        if a + b > 0.01 && grey(&l) && grey(&r) {
            s += (a - b).abs() / (a + b);
            n += 1.0;
        }
    }
    let follows = s / n.max(1.0);
    eprintln!("cloud shading follows the sun: {follows:.3} over {n:.0} pixels");
    assert!(
        n > 10000.0,
        "too few cloud pixels ({n:.0}) in both pictures"
    );
    assert!(
        follows > 0.18,
        "the clouds' shading follows the sun by {follows:.3} (above 0.18 wanted: a cloud's sunlit side brighter than its far side)"
    );
}

/// A camera cut (`reset_temporal_history`) starts the clouds afresh. One engine looks at a thin
/// deck for a while, then (as after a teleport to another sky) the deck turns thick and the game
/// cuts; 32 frames later (every pixel marched twice) its sky matches that of an engine that saw
/// the thick deck all along.
/// Kept, the thin deck's history (most cloud pixels are carried over each frame and marched again
/// only one frame in sixteen) stayed in the new sky.
#[test]
fn a_camera_cut_starts_the_clouds_afresh() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let setup = |eng: &mut EngineState, cover: f32| {
        eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
        eng.renderer.set_sun_direction(0.5, 0.45, -0.7, 1.0);
        eng.renderer.set_cloud_shadows(0.0, 1200.0, 0.0006, 0.0);
        eng.renderer
            .set_volumetric_clouds(true, 1200.0, 2400.0, cover, 0.05);
    };
    let Some(mut cut) = engine() else {
        return;
    };
    setup(&mut cut, 0.3);
    for _ in 0..60 {
        frame_yaw(&mut cut, false, 0.0);
    }
    setup(&mut cut, 0.7);
    cut.renderer.reset_temporal_history();
    for _ in 0..31 {
        frame_yaw(&mut cut, false, 0.0);
    }
    let after = frame_yaw(&mut cut, true, 0.0).unwrap();
    // (the same number of frames: the clouds drift with the clock)
    let mut fresh = engine().unwrap();
    setup(&mut fresh, 0.7);
    for _ in 0..60 + 31 {
        frame_yaw(&mut fresh, false, 0.0);
    }
    let first = frame_yaw(&mut fresh, true, 0.0).unwrap();
    keep("clouds_after_cut.png", &after);
    keep("clouds_fresh.png", &first);
    // the sky: the rows above the horizon
    let d = differs(&after, &first, 0..H / 2);
    eprintln!(
        "clouds after a cut against a fresh engine: {:.1} % of the sky differs",
        d * 100.0
    );
    // (6 % with the reset, the cut engine's other histories, TAA and exposure, also started
    // afresh; 90 % without it)
    assert!(
        d < 0.15,
        "after a cut {:.1} % of the sky differs from a fresh engine's (the old sky's clouds stayed)",
        d * 100.0
    );
}

/// A game's view from the ground with auto exposure: the sun at `elevation` degrees, ahead and a
/// little to the right; the camera looking `yaw` degrees from it, a little up. Settled, 120 frames.
fn game_view(elevation: f32, yaw: f32, shape: Option<(f32, f32, f32)>) -> Option<Vec<u8>> {
    let mut eng = engine()?;
    let e = elevation.to_radians();
    let sun = [0.35 * e.cos(), e.sin(), -0.94 * e.cos()];
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(sun[0], sun[1], sun[2], 1.0);
    eng.renderer.set_cloud_shadows(0.0, 1500.0, 0.0006, 0.0);
    eng.renderer
        .set_volumetric_clouds(true, 1500.0, 2700.0, 0.45, 0.04);
    if let Some((size, detail, strength)) = shape {
        eng.renderer
            .set_volumetric_cloud_shape(size, detail, strength, 1.4);
    }
    let yaw = yaw.to_radians();
    let low = elevation < 20.0;
    let mut pic = None;
    for f in 0..120 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(
            0.0,
            2.0,
            0.0,
            10.0 * yaw.sin(),
            4.0,
            -10.0 * yaw.cos(),
            0.0,
            1.0,
            0.0,
            70.0,
            0.0,
        );
        r.set_directional_light(
            sun[0] as f64,
            sun[1] as f64,
            sun[2] as f64,
            255.0,
            if low { 200.0 } else { 248.0 },
            if low { 150.0 } else { 235.0 },
            3.0,
        );
        r.set_ambient_light(150.0, 180.0, 230.0, 0.4);
        r.draw_plane(0.0, 0.0, 0.0, 4000.0, 4000.0, 90.0, 110.0, 70.0, 255.0);
        r.screenshot_requested = f == 119;
        eng.end_frame();
        if f == 119 {
            pic = eng.renderer.screenshot_data.take();
        }
    }
    Some(pic.expect("no screenshot").2)
}

/// The detail inside the clouds of a picture: the mean |Laplacian| of 8-bit luminance over the
/// pixels of cloud (grey, above the horizon) whose 7 x 7 neighbourhood is all cloud, and the share
/// of the picture those cover.
fn cloud_detail(pic: &[u8]) -> (f64, f64) {
    let (w, h) = (W as usize, H as usize);
    // BGRA
    let lum = |x: usize, y: usize| {
        let i = (y * w + x) * 4;
        0.0722 * pic[i] as f64 + 0.7152 * pic[i + 1] as f64 + 0.2126 * pic[i + 2] as f64
    };
    let cloud = |x: usize, y: usize| {
        let i = (y * w + x) * 4;
        y < h / 2 - 12 && (pic[i] as f64) < pic[i + 2] as f64 * 1.25 + 4.0 && lum(x, y) > 40.0
    };
    let (mut sum, mut n) = (0.0, 0usize);
    for y in 4..h / 2 - 16 {
        for x in 4..w - 4 {
            if !(0..7).all(|dy| (0..7).all(|dx| cloud(x + dx - 3, y + dy - 3))) {
                continue;
            }
            let lap =
                4.0 * lum(x, y) - lum(x - 1, y) - lum(x + 1, y) - lum(x, y - 1) - lum(x, y + 1);
            sum += lap.abs();
            n += 1;
        }
    }
    (sum / n.max(1) as f64, n as f64 / (w * h) as f64)
}

/// By day and at a low sun, toward the sun and away from it: the clouds fill a fair share of the
/// sky; the interior detail is printed. Kept with BLOOM_KEEP_CLOUDS
/// (clouds_<day|low>_<toward|away>.png).
#[test]
fn clouds_by_day_and_at_a_low_sun() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    for (name, elevation) in [("day", 50f32), ("low", 8.0)] {
        for (side, yaw) in [("toward", 0f32), ("away", 180.0)] {
            let Some(pic) = game_view(elevation, yaw, None) else {
                eprintln!("skip: no GPU device");
                return;
            };
            keep(&format!("clouds_{name}_{side}.png"), &pic);
            let (detail, share) = cloud_detail(&pic);
            eprintln!(
                "clouds {name} {side}: interior detail {detail:.2} over {:.1} % of the picture",
                share * 100.0
            );
            assert!(
                share > 0.05,
                "{name} {side}: clouds inside only {:.1} % of the picture",
                share * 100.0
            );
        }
    }
}

/// `set_volumetric_cloud_shape`: a stronger detail frays the clouds more (more detail inside
/// them), and another shape size builds them of other heaps (the sky changes, the clouds stay:
/// where they are is the deck's field, `set_cloud_shadows`).
#[test]
fn the_cloud_shape_knob_changes_the_clouds() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(smooth) = game_view(50.0, 180.0, Some((0.0, 0.0, 0.1))) else {
        return;
    };
    let ragged = game_view(50.0, 180.0, Some((0.0, 0.0, 0.95))).unwrap();
    let other = game_view(50.0, 180.0, Some((12_000.0, 0.0, 0.7))).unwrap();
    let default = game_view(50.0, 180.0, None).unwrap();
    keep("clouds_shape_smooth.png", &smooth);
    keep("clouds_shape_ragged.png", &ragged);
    keep("clouds_shape_12km.png", &other);
    let (d_smooth, _) = cloud_detail(&smooth);
    let (d_ragged, _) = cloud_detail(&ragged);
    let (_, share) = cloud_detail(&other);
    let changed = differs(&default, &other, 0..H / 2 - 12);
    eprintln!(
        "cloud shape: detail {d_smooth:.2} smooth, {d_ragged:.2} ragged; a 12 km shape changes {:.0} % of the sky, clouds inside {:.1} % of it",
        changed * 100.0,
        share * 100.0
    );
    assert!(
        d_ragged > d_smooth * 1.05,
        "a ragged detail ({d_ragged:.2}) is no more detailed than a smooth one ({d_smooth:.2})"
    );
    assert!(
        changed > 0.1 && share > 0.03,
        "a 12 km shape changed {:.1} % of the sky, clouds inside {:.1} %",
        changed * 100.0,
        share * 100.0
    );
}

/// How much of the sky a pixel's cloud covers, from how much less blue it is than the clear sky at
/// that pixel: the chromaticity (b - r) / (b + r), which the exposure leaves alone. 0 clear, 1
/// cloud (grey).
fn coverage(pic: &[u8], clear: &[u8]) -> Vec<f32> {
    let chroma = |p: &[u8], i: usize| {
        let (b, r) = (p[i] as f32, p[i + 2] as f32);
        (b - r) / (b + r + 1.0)
    };
    (0..(W * H) as usize)
        .map(|k| {
            let i = k * 4;
            let sky = chroma(clear, i);
            if sky < 0.08 {
                return 0.0;
            }
            (1.0 - chroma(pic, i) / sky).clamp(0.0, 1.0)
        })
        .collect()
}

/// The edges of the clouds in the rows `rows` of a coverage map: (the 10-90 % widths of the rise
/// across each edge, in pixels, measured along the coverage's gradient; the share of the
/// outline's turning that lies in its sharpest tenth, as a measure of corners).
fn cloud_edges(c: &[f32], rows: std::ops::Range<u32>) -> (Vec<f32>, f32) {
    let (w, h) = (W as i32, H as i32);
    let at = |x: f32, y: f32| -> f32 {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let g = |xi: i32, yi: i32| c[(yi.clamp(0, h - 1) * w + xi.clamp(0, w - 1)) as usize];
        let (xi, yi) = (x0 as i32, y0 as i32);
        (g(xi, yi) * (1.0 - fx) + g(xi + 1, yi) * fx) * (1.0 - fy)
            + (g(xi, yi + 1) * (1.0 - fx) + g(xi + 1, yi + 1) * fx) * fy
    };
    let inside = |x: i32, y: i32| c[(y * w + x) as usize] >= 0.5;
    let mut widths = Vec::new();
    for y in rows.start as i32 + 2..rows.end as i32 - 2 {
        for x in 2..w - 2 {
            // an edge pixel: inside, with a neighbour outside
            if !inside(x, y)
                || (inside(x + 1, y) && inside(x - 1, y) && inside(x, y + 1) && inside(x, y - 1))
            {
                continue;
            }
            // every third edge pixel each way is plenty
            if (x + y) % 3 != 0 {
                continue;
            }
            let (gx, gy) = (
                at(x as f32 + 2.0, y as f32) - at(x as f32 - 2.0, y as f32),
                at(x as f32, y as f32 + 2.0) - at(x as f32, y as f32 - 2.0),
            );
            let len = (gx * gx + gy * gy).sqrt();
            if len < 1e-3 {
                continue;
            }
            let (dx, dy) = (gx / len, gy / len);
            // walk down the gradient to 10 %, up it to 90 %, a quarter pixel a step, 60 px at most
            let find = |sign: f32, level: f32| {
                let mut t = 0.0f32;
                while t < 60.0 {
                    let v = at(x as f32 + sign * dx * t, y as f32 + sign * dy * t);
                    if (sign < 0.0 && v <= level) || (sign > 0.0 && v >= level) {
                        return Some(t);
                    }
                    t += 0.25;
                }
                None
            };
            if let (Some(a), Some(b)) = (find(-1.0, 0.1), find(1.0, 0.9)) {
                widths.push(a + b);
            }
        }
    }
    // the outline of the largest cloud: Moore tracing of the mask's boundary
    let mut seen = vec![false; (w * h) as usize];
    let (mut best, mut best_n) = (None, 0usize);
    for y in rows.start as i32..rows.end as i32 {
        for x in 0..w {
            if !inside(x, y) || seen[(y * w + x) as usize] {
                continue;
            }
            let mut stack = vec![(x, y)];
            seen[(y * w + x) as usize] = true;
            let mut n = 0;
            while let Some((px, py)) = stack.pop() {
                n += 1;
                for (qx, qy) in [(px + 1, py), (px - 1, py), (px, py + 1), (px, py - 1)] {
                    if qx >= 0 && qx < w && qy >= rows.start as i32 && qy < rows.end as i32 {
                        let k = (qy * w + qx) as usize;
                        if !seen[k] && inside(qx, qy) {
                            seen[k] = true;
                            stack.push((qx, qy));
                        }
                    }
                }
            }
            if n > best_n {
                best_n = n;
                best = Some((x, y));
            }
        }
    }
    let mut corners = 0.0;
    if let Some(start) = best {
        let inside_r = |x: i32, y: i32| {
            x >= 0 && x < w && y >= rows.start as i32 && y < rows.end as i32 && inside(x, y)
        };
        const N8: [(i32, i32); 8] = [
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1),
        ];
        let mut contour = vec![start];
        let (mut cur, mut dir) = (start, 6usize);
        for _ in 0..20000 {
            let mut moved = false;
            for k in 0..8 {
                let d = (dir + 6 + k) % 8;
                let (nx, ny) = (cur.0 + N8[d].0, cur.1 + N8[d].1);
                if inside_r(nx, ny) {
                    cur = (nx, ny);
                    dir = d;
                    moved = true;
                    break;
                }
            }
            if !moved || cur == start {
                break;
            }
            contour.push(cur);
        }
        // resampled every 2 px of arc, turning measured over 6 px each way
        let mut pts = vec![(contour[0].0 as f32, contour[0].1 as f32)];
        let mut acc = 0.0;
        for win in contour.windows(2) {
            let d = (((win[1].0 - win[0].0).pow(2) + (win[1].1 - win[0].1).pow(2)) as f32).sqrt();
            acc += d;
            if acc >= 2.0 {
                pts.push((win[1].0 as f32, win[1].1 as f32));
                acc = 0.0;
            }
        }
        let n = pts.len();
        if n > 40 {
            let k = 3;
            let mut turns: Vec<f32> = (0..n)
                .map(|i| {
                    let (a, b, c) = (pts[(i + n - k) % n], pts[i], pts[(i + k) % n]);
                    let a1 = (b.1 - a.1).atan2(b.0 - a.0);
                    let a2 = (c.1 - b.1).atan2(c.0 - b.0);
                    let mut d = a2 - a1;
                    while d > std::f32::consts::PI {
                        d -= 2.0 * std::f32::consts::PI;
                    }
                    while d < -std::f32::consts::PI {
                        d += 2.0 * std::f32::consts::PI;
                    }
                    d.abs()
                })
                .collect();
            turns.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let total: f32 = turns.iter().sum();
            let top: f32 = turns[..n / 10].iter().sum();
            corners = top / total.max(1e-6);
        }
    }
    widths.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (widths, corners)
}

/// The clouds overhead from the ground, by day: the camera looking 50 degrees up through a 40
/// degree view (a cloud a few hundred pixels across), auto exposure,
/// with the clouds and (the reference for their coverage) without them.
fn overhead_view(clouds: bool) -> Option<Vec<u8>> {
    let mut eng = engine()?;
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(0.35, 0.77, -0.53, 1.0);
    eng.renderer.set_cloud_shadows(0.0, 1500.0, 0.0006, 0.0);
    eng.renderer
        .set_volumetric_clouds(clouds, 1500.0, 2700.0, 0.55, 0.04);
    let mut pic = None;
    for f in 0..120 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 2.0, 0.0, 0.0, 14.0, 10.0, 0.0, 1.0, 0.0, 40.0, 0.0);
        r.set_directional_light(0.35, 0.77, -0.53, 255.0, 248.0, 235.0, 3.0);
        r.set_ambient_light(150.0, 180.0, 230.0, 0.4);
        r.screenshot_requested = f == 119;
        eng.end_frame();
        if f == 119 {
            pic = eng.renderer.screenshot_data.take();
        }
    }
    Some(pic.expect("no screenshot").2)
}

/// The clouds' edges are soft, as a cumulus' are in a photograph, and their outlines curve rather
/// than turn in corners. Measured on the clouds overhead (`overhead_view`): the 10-90 % rise of
/// the coverage across each edge, in pixels along its gradient, and scaled as if the largest
/// cloud were 400 px across (photographs of winter cumulus: medians of 22 to 48 px, none under
/// 2 px); and the share of the largest cloud's outline turning in its sharpest tenth (photographs
/// 0.32 to 0.38; a thresholded trilinear noise, 0.43 to 0.60).
#[test]
fn cloud_edges_are_soft_and_curved() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(pic) = overhead_view(true) else {
        return;
    };
    let clear = overhead_view(false).unwrap();
    keep("clouds_overhead.png", &pic);
    let c = coverage(&pic, &clear);
    // the cloud's extent: the widest run of coverage over a half along a row
    let mut extent = 0;
    for y in 0..H {
        let mut run = 0;
        for x in 0..W {
            if c[(y * W + x) as usize] >= 0.5 {
                run += 1;
                extent = extent.max(run);
            } else {
                run = 0;
            }
        }
    }
    let (widths, corners) = cloud_edges(&c, 0..H);
    let q = |f: f32| {
        widths
            .get(((widths.len() as f32 - 1.0) * f) as usize)
            .copied()
            .unwrap_or(0.0)
    };
    let scale = 400.0 / extent.max(1) as f32;
    let hard =
        widths.iter().filter(|w| **w * scale <= 2.0).count() as f32 / widths.len().max(1) as f32;
    eprintln!(
        "cloud edges: {} profiles, 10-90 % width median {:.1} px (p25 {:.1}, p75 {:.1}); scaled to a 400 px cloud ({} px wide): median {:.1} px, {:.0} % at 2 px or less; corner share {corners:.2}",
        widths.len(),
        q(0.5),
        q(0.25),
        q(0.75),
        extent,
        q(0.5) * scale,
        hard * 100.0
    );
    // the clouds' bodies: pixels fully covered, their median luminance and saturation (8-bit)
    let mut lum = Vec::new();
    let mut sat = Vec::new();
    for k in 0..(W * H) as usize {
        if c[k] >= 0.95 {
            let (b, g, r) = (
                pic[k * 4] as f32,
                pic[k * 4 + 1] as f32,
                pic[k * 4 + 2] as f32,
            );
            lum.push(0.0722 * b + 0.7152 * g + 0.2126 * r);
            let (mx, mn) = (b.max(g).max(r), b.min(g).min(r));
            sat.push(if mx > 0.0 { (mx - mn) / mx } else { 0.0 });
        }
    }
    let median = |v: &mut Vec<f32>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    eprintln!(
        "cloud bodies: {} px, median luminance {:.1}, saturation {:.3}",
        lum.len(),
        median(&mut lum),
        median(&mut sat)
    );
    assert!(widths.len() > 100, "only {} edge profiles", widths.len());
    // (the cutout edge of before: a median of 6.6 px a 400 px cloud, corner share 0.42)
    assert!(
        q(0.5) * scale > 15.0 && hard < 0.02,
        "the clouds' edges rise over {:.1} px of a 400 px cloud ({:.0} % at 2 px or less): a cutout",
        q(0.5) * scale,
        hard * 100.0
    );
    assert!(
        corners < 0.40,
        "{corners:.2} of the outline's turning is in its sharpest tenth: corners, not curves"
    );
}

/// A still lake: a horizontal metal mirror (roughness `roughness`) 400 m across, cached as a model.
fn lake(eng: &mut EngineState, roughness: f32) -> u64 {
    use bloom_shared::models::{MaterialAlphaMode, MeshData};
    use bloom_shared::renderer::Vertex3D;
    let vertices: Vec<Vertex3D> = [
        [-200.0, -200.0],
        [200.0, -200.0],
        [200.0, 200.0],
        [-200.0, 200.0],
    ]
    .iter()
    .map(|p: &[f32; 2]| Vertex3D {
        position: [p[0], 0.0, p[1]],
        normal: [0.0, 1.0, 0.0],
        color: [0.9, 0.9, 0.9, 1.0],
        uv: [0.0; 2],
        joints: [0.0; 4],
        weights: [0.0; 4],
        tangent: [1.0, 0.0, 0.0, 1.0],
    })
    .collect();
    let mesh = MeshData {
        material_name: None,
        vertices: vertices.into(),
        indices: vec![0, 2, 1, 0, 3, 2],
        secondary_tex_coords: None,
        fabric: None,
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 1.0,
        roughness_factor: roughness,
        emissive_factor: [0.0; 3],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    };
    let handle = 0x7C10_0D00 + (roughness * 100.0) as u64;
    assert!(eng.renderer.cache_model_if_static(handle, &[mesh]));
    handle
}

/// The lake under the clouds, seen from 3 m above it looking out and a little down: the sky in the
/// top rows, its reflection below. `pics` frames kept after 90.
fn lake_frames(reflections: bool, roughness: f32, pics: usize) -> Option<Vec<Vec<u8>>> {
    let mut eng = engine()?;
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(0.4, 0.6, -0.7, 1.0);
    eng.renderer.set_cloud_shadows(0.0, 1500.0, 0.0006, 0.0);
    eng.renderer
        .set_volumetric_clouds(true, 1500.0, 2700.0, 0.55, 0.04);
    eng.renderer.set_volumetric_cloud_reflections(reflections);
    let model = lake(&mut eng, roughness);
    let mut out = Vec::new();
    for f in 0..90 + pics {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 3.0, 40.0, 0.0, 2.0, 30.0, 0.0, 1.0, 0.0, 70.0, 0.0);
        r.set_directional_light(0.4, 0.6, -0.7, 255.0, 245.0, 230.0, 3.0);
        r.set_ambient_light(150.0, 180.0, 230.0, 0.4);
        r.draw_model_cached(model, [0.0; 3], 1.0, [1.0; 4]);
        r.screenshot_requested = f >= 90;
        eng.end_frame();
        if f >= 90 {
            out.push(
                eng.renderer
                    .screenshot_data
                    .take()
                    .expect("no screenshot")
                    .2,
            );
        }
    }
    Some(out)
}

/// Reflections see the clouds (`set_volumetric_cloud_reflections`, on by default): a mirror lake
/// under them shows them, and it does not flicker more than the lake without them. The
/// environment is marched a band of rows a frame and re-baked once a sweep; frame to frame, over
/// two sweeps, the lake changes as much as it does with the clear sky's reflection.
#[test]
fn a_lake_reflects_the_clouds() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(on) = lake_frames(true, 0.05, 17) else {
        return;
    };
    let off = lake_frames(false, 0.05, 17).unwrap();
    keep("clouds_lake_on.png", &on[0]);
    keep("clouds_lake_off.png", &off[0]);
    // the lake: the rows well below the horizon
    let rows = H / 2 + 30..H;
    let lake_changed = differs(&off[0], &on[0], rows.clone());
    let flicker = |frames: &[Vec<u8>]| {
        frames
            .windows(2)
            .map(|w| differs(&w[0], &w[1], rows.clone()))
            .fold(0.0f64, f64::max)
    };
    let (f_on, f_off) = (flicker(&on), flicker(&off));
    eprintln!(
        "lake: {:.0} % changed by the clouds' reflection; frame to frame at most {:.2} % with them, {:.2} % without",
        lake_changed * 100.0,
        f_on * 100.0,
        f_off * 100.0
    );
    assert!(
        lake_changed > 0.2,
        "the clouds changed only {:.1} % of the lake",
        lake_changed * 100.0
    );
    assert!(
        f_on < f_off + 0.01,
        "the lake changes {:.2} % a frame with the clouds' reflection, {:.2} % without",
        f_on * 100.0,
        f_off * 100.0
    );
    // A rougher lake (0.4) shows them blurred, through the environment's mips.
    let rough_on = lake_frames(true, 0.4, 1).unwrap();
    let rough_off = lake_frames(false, 0.4, 1).unwrap();
    keep("clouds_lake_rough.png", &rough_on[0]);
    let rough_changed = differs(&rough_off[0], &rough_on[0], rows);
    eprintln!("rough lake: {:.0} % changed", rough_changed * 100.0);
    assert!(
        rough_changed > 0.2,
        "the clouds changed only {:.1} % of the rough lake",
        rough_changed * 100.0
    );
}

/// The clouds at night from the ground, looking up at their bases, with point lights `lights`
/// ((x, y, z, range, intensity), warm): `pics` frames kept after 60.
fn night_frames(lights: &[(f32, f32, f32, f32, f32)], pics: usize) -> Option<Vec<Vec<u8>>> {
    sky_frames(lights, pics, false)
}

/// `night_frames`, or (`day`) the same clouds by day with no light, at a lower exposure.
fn sky_frames(
    lights: &[(f32, f32, f32, f32, f32)],
    pics: usize,
    day: bool,
) -> Option<Vec<Vec<u8>>> {
    let sun = if day {
        [0.3, 0.6, -0.7]
    } else {
        [0.3, -0.3, -0.9]
    };
    let mut eng = engine()?;
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(sun[0], sun[1], sun[2], 1.0);
    eng.renderer.set_cloud_shadows(0.0, 800.0, 0.0006, 0.0);
    eng.renderer
        .set_volumetric_clouds(true, 800.0, 2000.0, 0.6, 0.04);
    eng.renderer.set_auto_exposure(false);
    eng.renderer
        .set_manual_exposure(if day { 0.12 } else { 0.5 });
    let mut out = Vec::new();
    for f in 0..60 + pics {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 2.0, 0.0, 0.0, 8.0, -10.0, 0.0, 1.0, 0.0, 70.0, 0.0);
        r.set_directional_light(
            sun[0] as f64,
            sun[1] as f64,
            sun[2] as f64,
            255.0,
            255.0,
            255.0,
            if day { 3.0 } else { 0.0 },
        );
        r.set_ambient_light(40.0, 50.0, 80.0, 0.05);
        for &(x, y, z, range, power) in lights {
            r.add_point_light(x, y, z, range, 1.0, 0.6, 0.3, power);
        }
        r.screenshot_requested = f >= 60;
        eng.end_frame();
        if f >= 60 {
            out.push(
                eng.renderer
                    .screenshot_data
                    .take()
                    .expect("no screenshot")
                    .2,
            );
        }
    }
    Some(out)
}

/// Point lights light the clouds (a fire under a low base, a flash inside one): a light 500 m
/// under the base with a 2 km reach brightens it, warm; one whose reach stops short of the layer
/// changes nothing; and the lit clouds change frame to frame no more than the same clouds lit by
/// the sun do (TAA's jitter and the sky's dither move a few per cent of any sky's pixels). A light switched on
/// is on the clouds the same frame (it is applied at full rate, not in the march).
#[test]
fn point_lights_light_the_clouds() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(dark) = night_frames(&[], 9) else {
        return;
    };
    let lit = night_frames(&[(0.0, 300.0, -900.0, 2000.0, 400.0)], 9).unwrap();
    let short = night_frames(&[(0.0, 2.0, -20.0, 50.0, 400.0)], 1).unwrap();
    let day = sky_frames(&[], 9, true).unwrap();
    keep("clouds_night_day.png", &day[0]);
    keep("clouds_night.png", &dark[0]);
    keep("clouds_night_lit.png", &lit[0]);
    let rows = 0..H / 2;
    let mean = |pic: &[u8], c: usize| {
        let mut s = 0.0;
        for y in rows.clone() {
            for x in 0..W {
                s += pic[((y * W + x) * 4) as usize + c] as f64;
            }
        }
        s / (rows.len() as f64 * W as f64)
    };
    // BGRA
    let (r_dark, r_lit, b_lit) = (mean(&dark[0], 2), mean(&lit[0], 2), mean(&lit[0], 0));
    let changed = differs(&dark[0], &lit[0], rows.clone());
    let unchanged = differs(&dark[0], &short[0], 0..H);
    // pixels changing by more than 4 % of their value (and 2 levels) from one frame to the next:
    // relative, as the two skies are not as bright
    let flicker = |frames: &[Vec<u8>]| {
        frames
            .windows(2)
            .map(|w| {
                let mut n = 0usize;
                for y in rows.clone() {
                    for x in 0..W {
                        let i = ((y * W + x) * 4) as usize;
                        if (0..3).any(|c| {
                            let (a, b) = (w[0][i + c] as f64, w[1][i + c] as f64);
                            (a - b).abs() > 2.0 && (a - b).abs() > 0.04 * a.max(b)
                        }) {
                            n += 1;
                        }
                    }
                }
                n as f64 / (rows.len() as f64 * W as f64)
            })
            .fold(0.0f64, f64::max)
    };
    let (f_lit, f_day) = (flicker(&lit), flicker(&day));
    eprintln!(
        "night clouds: red {r_dark:.1} -> {r_lit:.1} (blue {b_lit:.1}) with a light under them, {:.0} % of the sky changed; a short light changed {:.2} %; frame to frame {:.2} % lit by the light, {:.2} % by the sun",
        changed * 100.0,
        unchanged * 100.0,
        f_lit * 100.0,
        f_day * 100.0
    );
    assert!(
        changed > 0.2 && r_lit > r_dark + 5.0 && r_lit > b_lit,
        "a light under the clouds changed {:.1} % of the sky, red {r_dark:.1} -> {r_lit:.1}",
        changed * 100.0
    );
    assert!(
        unchanged < 0.001,
        "a light that does not reach the clouds changed {:.2} % of the picture",
        unchanged * 100.0
    );
    assert!(
        f_lit < f_day + 0.02,
        "clouds lit by a point light change {:.2} % a frame, by the sun {:.2} %",
        f_lit * 100.0,
        f_day * 100.0
    );
}

/// The apply pass's GPU time at 1920 x 1080 with no point light on the clouds and with four,
/// alternated over three windows each; printed, not judged.
#[test]
fn point_light_cost_at_1080p() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let Some(mut eng) = engine_at(1920, 1080) else {
        return;
    };
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(0.5, 0.45, -0.7, 1.0);
    eng.renderer.set_cloud_shadows(0.0, 1200.0, 0.0006, 0.0);
    eng.renderer
        .set_volumetric_clouds(true, 1200.0, 2400.0, 0.55, 0.05);
    eng.profiler.set_enabled(true);
    eng.profiler.set_serial_passes(Some(true));
    let mut run = |eng: &mut EngineState, lights: usize| {
        eng.profiler.set_enabled(false);
        eng.profiler.set_enabled(true);
        for _ in 0..30 {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(0.0, 2.0, 0.0, 0.0, 2.6, -10.0, 0.0, 1.0, 0.0, 75.0, 0.0);
            r.set_directional_light(0.5, 0.45, -0.7, 255.0, 244.0, 228.0, 3.0);
            r.set_ambient_light(150.0, 180.0, 230.0, 0.6);
            for i in 0..lights {
                r.add_point_light(
                    i as f32 * 500.0,
                    600.0,
                    -2000.0,
                    2000.0,
                    1.0,
                    0.6,
                    0.3,
                    50.0,
                );
            }
            eng.end_frame();
        }
        eng.profiler
            .snapshot()
            .iter()
            .find_map(|(l, _, gpu)| (*l == "vclouds_apply").then_some(*gpu))
            .flatten()
            .map_or(-1.0, |us| us / 1000.0)
    };
    run(&mut eng, 0);
    let mut out = Vec::new();
    for _ in 0..3 {
        out.push((run(&mut eng, 0), run(&mut eng, 4)));
    }
    eprintln!("cloud apply at 1080p, (no light, four lights) ms: {out:.3?}");
}

/// The deck seen from `eye_y` looking toward `look_y` (600 m ahead), sun high and to the side, at
/// a low fixed exposure, settled (120 frames), with `set_volumetric_cloud_base(flatness, softness)`
/// when given.
fn base_view(eye_y: f32, look_y: f32, base: Option<(f32, f32)>) -> Option<Vec<u8>> {
    let mut eng = engine()?;
    eng.renderer.set_procedural_sky(true, 1.0, 1.0, 0.1);
    eng.renderer.set_sun_direction(0.3, 0.87, 0.4, 1.0);
    eng.renderer.set_cloud_shadows(0.0, 1500.0, 0.0006, 0.0);
    eng.renderer
        .set_volumetric_clouds(true, 1500.0, 2700.0, 0.5, 0.04);
    if let Some((flatness, softness)) = base {
        eng.renderer.set_volumetric_cloud_base(flatness, softness);
    }
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_manual_exposure(0.12);
    let mut pic = None;
    for f in 0..120 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(
            0.0, eye_y, 0.0, 0.0, look_y, -600.0, 0.0, 1.0, 0.0, 60.0, 0.0,
        );
        r.set_directional_light(0.3, 0.87, 0.4, 255.0, 250.0, 240.0, 3.0);
        r.set_ambient_light(150.0, 180.0, 230.0, 0.3);
        r.screenshot_requested = f == 119;
        eng.end_frame();
        if f == 119 {
            pic = eng.renderer.screenshot_data.take();
        }
    }
    Some(pic.expect("no screenshot").2)
}

/// `set_volumetric_cloud_base`: a flatness of 0 (and no base softness) draws the clouds exactly as
/// before the knob; a flatness of 0.8 changes the undersides (seen from below and from the side)
/// and leaves the tops (seen from above) alone.
#[test]
fn a_flat_base_of_zero_changes_nothing_and_flattens_only_the_underside() {
    if !Renderer::volumetric_clouds_supported() {
        return;
    }
    let views = [
        ("below", 2.0, 400.0),
        ("side", 1500.0, 1500.0),
        ("above", 3300.0, 3000.0),
    ];
    let mut changed = Vec::new();
    for (name, eye, look) in views {
        let Some(before) = base_view(eye, look, None) else {
            return;
        };
        let zero = base_view(eye, look, Some((0.0, -1.0))).unwrap();
        let half = base_view(eye, look, Some((0.5, -1.0))).unwrap();
        let flat = base_view(eye, look, Some((0.8, -1.0))).unwrap();
        keep(&format!("clouds_base_{name}_0.png"), &zero);
        keep(&format!("clouds_base_{name}_05.png"), &half);
        keep(&format!("clouds_base_{name}_08.png"), &flat);
        assert!(
            before == zero,
            "{name}: a flatness of 0 changed the picture"
        );
        let d = differs(&before, &flat, 0..H);
        eprintln!(
            "flat base 0.8 against 0, {name}: {:.1} % of the picture differs",
            d * 100.0
        );
        changed.push(d);
    }
    assert!(
        changed[0] > 0.01 || changed[1] > 0.01,
        "a flatness of 0.8 left the undersides as they were"
    );
    // From above, the clouds' tops are what is seen; the flat bases show only through gaps.
    assert!(
        changed[2] < changed[0],
        "a flatness of 0.8 changed the tops ({:.1} %) as much as the undersides ({:.1} %)",
        changed[2] * 100.0,
        changed[0] * 100.0
    );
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
    let pitch: f32 = std::env::var("CLOUDPAN_PITCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.25);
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
        r.set_directional_light(0.5, 0.35, -0.7, 255.0, 244.0, 228.0, 3.0);
        r.set_ambient_light(150.0, 180.0, 230.0, 0.5);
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
    let (panned, still) = pan_pictures(w, h, frames, 0.0, 0.75, false)?;
    // The same heading reached without a pan: settled for 90 frames, then 90 more.
    let fps: f32 = std::env::var("CLOUDPAN_FPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30.0);
    let (_, reference) = pan_pictures(w, h, 1, 2.0 / fps * (frames - 1) as f32, 0.75, false)?;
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
        let Some((panned, _)) = pan_pictures(w, h, frames, 0.0, scale, platform) else {
            return;
        };
        let Some((_, reference)) =
            pan_pictures(w, h, 1, 2.0 / 30.0 * (frames - 1) as f32, scale, platform)
        else {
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
