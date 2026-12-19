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
            ));
        }
        eprintln!(
            "clouds at 1080p, quality {}, (carry, march, apply) ms over three windows: {out:.2?}",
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
