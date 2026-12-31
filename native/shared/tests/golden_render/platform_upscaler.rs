//! The platform upscaler through the renderer (docs/rfc/0003-platform-upscaler.md, section 5).
//!
//! A lit scene with a fence of thin poles at render scale 0.75: 32 frames with a still camera, then
//! 32 with a pan, on TAA's path and on the platform upscaler's (MetalFX on Bloom's Metal). A
//! proprietary scaler is not compared bit for bit: its frames are held to TAA's at the same scale
//! by PSNR and SSIM floors, and to a native-scale TAA frame by a margin against TAA's own distance
//! to it. The conventions Bloom hands it are pinned here too: the still frame is rendered with the
//! jitter's sign flipped on each axis, and the pan with the motion flipped and with no motion, and
//! the conventions in use must come out the closest.
//!
//! Where there is no platform upscaler, the switch turned on must give TAA's frame bit for bit (the
//! fallback is exact), and the test says "skip:". Where there is one and the frames did not go
//! through it, it fails with "KIT PROVED NOTHING".
//!
//! A second test turns the camera under a checkered panorama sky, which the platform upscaler
//! cannot find by depth as TAA does: the sky's rotation motion (written only on the platform path)
//! must bring the frame closer to a native-scale frame without TAA than the sky without it.
//!
//! First measured on an M1 Max, macOS 27.2, 15 December 2026, five runs, identical to the last
//! digit: against TAA still 40.09 dB, SSIM 0.9935, pan 36.12 dB; against native, platform 39.98 dB
//! and TAA 39.01 dB.

use super::*;
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

const SCALE: f32 = 0.75;
const STILL_FRAMES: u32 = 32;
const PAN_FRAMES: u32 = 32;
/// The eye's sideways step a frame in the pan, in metres: about 4 output pixels of motion at the
/// scene, enough for the motion vectors to matter (at 2 cm, flipped motion scored no worse).
const PAN_STEP: f32 = 0.1;

/// PSNR (8-bit RGB, dB) of the platform path's still frame against TAA's at the same scale.
/// Measured 40.09 dB; the floor leaves 4 dB for other GPUs and system versions, and still fails
/// the jitter with both signs wrong (34.53 dB measured).
const PSNR_STILL_FLOOR: f64 = 36.0;
/// SSIM (luminance) of the still frame against TAA's: measured 0.9935.
const SSIM_STILL_FLOOR: f64 = 0.98;
/// PSNR of the pan's last frame against TAA's, where the two reconstructions differ the most:
/// measured 36.12 dB, the same 4 dB of room.
const PSNR_PAN_FLOOR: f64 = 32.0;
/// How much further from the native frame than TAA the platform path may be, in dB (it measured
/// 0.97 dB closer).
const NATIVE_MARGIN_DB: f64 = 3.0;

/// The camera's turn a frame under the sky, in radians: about 6 input pixels of sky motion.
const TURN_STEP: f32 = 0.02;
/// How much closer to the native frame the sky's motion must bring the turning frame, in dB:
/// measured 2.73 dB (39.28 against 36.55).
const SKY_MOTION_GAIN_DB: f64 = 1.0;

fn draw_scene(eng: &mut EngineState, frame: u32, sky: bool) {
    let moved = frame.saturating_sub(STILL_FRAMES) as f32;
    let r = &mut eng.renderer;
    r.set_clear_color(13.0, 18.0, 26.0, 255.0);
    if sky {
        // A checkered panorama (8-texel squares), the camera low and turning on the spot.
        if frame == 0 {
            let (w, h) = (512u32, 256u32);
            let mut texels = Vec::with_capacity((w * h * 3) as usize);
            for y in 0..h {
                for x in 0..w {
                    let c = if (x / 8 + y / 8) % 2 == 0 { 0.15 } else { 0.9 };
                    texels.extend_from_slice(&[c, c * 0.9, c * 0.8]);
                }
            }
            r.load_env_from_hdr(w, h, &texels);
        }
        let yaw = moved * TURN_STEP;
        let (tx, tz) = (6.0 * yaw.sin(), 6.0 - 6.0 * yaw.cos());
        r.begin_mode_3d(0.0, 1.5, 6.0, tx, 3.0, tz, 0.0, 1.0, 0.0, 45.0, 0.0);
    } else {
        let pan = moved * PAN_STEP;
        r.begin_mode_3d(4.0 - pan, 3.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    }
    r.add_directional_light(-0.5, -1.0, -0.3, 1.0, 0.95, 0.9, 1.2);
    r.add_point_light(2.0, 2.0, 2.0, 10.0, 0.2, 0.4, 1.0, 2.0);
    r.draw_plane(0.0, 0.0, 0.0, 10.0, 10.0, 120.0, 120.0, 125.0, 255.0);
    // A fence of thin poles, about one output pixel wide: the detail a reconstruction keeps or
    // loses.
    for i in 0..17 {
        let x = -2.0 + i as f64 * 0.25;
        r.draw_cube(x, 0.4, -2.0, 0.03, 0.8, 0.03, 235.0, 235.0, 240.0, 255.0);
    }
    r.draw_cube(-1.2, 0.5, 0.0, 1.0, 1.0, 1.0, 230.0, 41.0, 55.0, 255.0);
    r.draw_sphere(1.2, 0.75, 0.5, 0.75, 0.0, 228.0, 48.0, 255.0);
    r.draw_cube(0.0, 1.6, -1.0, 0.8, 0.8, 0.8, 253.0, 249.0, 0.0, 255.0);
}

/// What a run gave: the still frame, the pan's last frame (empty without the pan), the frames the
/// platform upscaler upscaled, and whether the switch reported holding.
struct Run {
    still: Vec<u8>,
    pan: Vec<u8>,
    upscaled: u64,
    held: bool,
}

/// How a run is set up: the scale, the switch, the conventions flipped (jitter per axis, motion)
/// or left out (the sky's motion), whether to move after the still frames, TAA off (for a native
/// reference without history), and the sky scene.
#[derive(Clone, Copy, Default)]
struct Setup {
    scale: f32,
    platform: bool,
    jitter_flip: [bool; 2],
    motion_flip: bool,
    sky_motion_off: bool,
    pan: bool,
    taa_off: bool,
    sky: bool,
}

/// A fresh engine for each run.
fn run(setup: Setup) -> Run {
    let mut eng = try_engine().expect("an adapter, as found first");
    eng.renderer.set_taa_enabled(!setup.taa_off);
    eng.renderer.set_render_scale(setup.scale);
    let held = eng.renderer.set_platform_upscaler(setup.platform);
    eng.renderer.probe_platform_upscaler_conventions(
        setup.jitter_flip,
        setup.motion_flip,
        !setup.sky_motion_off,
    );
    eng.renderer.reset_temporal_history();
    let mut frame = 0;
    let (_, _, still) = render(&mut eng, STILL_FRAMES, |eng| {
        draw_scene(eng, frame, setup.sky);
        frame += 1;
    });
    let pan = if setup.pan {
        render(&mut eng, PAN_FRAMES, |eng| {
            draw_scene(eng, frame, setup.sky);
            frame += 1;
        })
        .2
    } else {
        Vec::new()
    };
    Run {
        still,
        pan,
        upscaled: eng.renderer.platform_upscaled_frames(),
        held,
    }
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let (mut squared, mut count) = (0.0f64, 0usize);
    for (a, b) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for c in 0..3 {
            let d = a[c] as f64 - b[c] as f64;
            squared += d * d;
            count += 1;
        }
    }
    let mse = squared / count as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

fn mean_luminance(rgba: &[u8]) -> f64 {
    let sum: f64 = rgba
        .chunks_exact(4)
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .sum();
    sum / (rgba.len() / 4) as f64
}

#[test]
fn platform_upscaler_runs_and_agrees() {
    let Some(probe) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let limits = probe.renderer.platform_upscaler_limits();
    drop(probe);
    let taa_setup = Setup {
        scale: SCALE,
        ..Setup::default()
    };
    let platform_setup = Setup {
        platform: true,
        ..taa_setup
    };
    let Some(limits) = limits else {
        // The fallback: the switch on, no upscaler, TAA's frame bit for bit.
        let taa = run(taa_setup);
        let on = run(platform_setup);
        assert!(
            !on.held,
            "the switch reported a platform upscaler where none exists"
        );
        assert_eq!(
            on.upscaled, 0,
            "frames went through a platform upscaler that does not exist"
        );
        assert!(
            taa.still == on.still,
            "the switch on, with no platform upscaler, changed the frame: the fallback is not exact"
        );
        eprintln!(
            "skip: no platform upscaler on this device; the switch on gave TAA's frame bit for bit"
        );
        return;
    };
    eprintln!("platform upscaler limits: {limits:?}");
    if !(limits.min_scale <= SCALE && SCALE <= limits.max_scale) {
        eprintln!("skip: render scale {SCALE} is outside this device's platform upscaler range");
        return;
    }

    let native = run(Setup {
        scale: 1.0,
        ..Setup::default()
    });
    let taa = run(Setup {
        pan: true,
        ..taa_setup
    });
    let platform = run(Setup {
        pan: true,
        ..platform_setup
    });
    let frames = (STILL_FRAMES + PAN_FRAMES) as u64;
    if !platform.held || platform.upscaled != frames {
        panic!(
            "KIT PROVED NOTHING: the platform upscaler exists ({limits:?}) but upscaled {} of \
             {frames} frames (the switch held: {})",
            platform.upscaled, platform.held
        );
    }
    assert_eq!(
        taa.upscaled, 0,
        "TAA's run went through the platform upscaler"
    );

    let lum = mean_luminance(&platform.still);
    assert!(
        lum > 10.0,
        "the platform path's frame is black: mean luminance {lum:.2}"
    );
    let ssim = calculate_diff_metrics(&taa.still, &platform.still, W, H).ssim;
    let psnr_still = psnr(&taa.still, &platform.still);
    let psnr_pan = psnr(&taa.pan, &platform.pan);
    let taa_native = psnr(&native.still, &taa.still);
    let platform_native = psnr(&native.still, &platform.still);

    // The conventions: the jitter flipped (still frames, against native), the motion flipped and
    // left out (the pan, against TAA's).
    let jitter: Vec<_> = [[true, false], [false, true], [true, true]]
        .into_iter()
        .map(|jitter_flip| {
            let r = run(Setup {
                jitter_flip,
                ..platform_setup
            });
            assert_eq!(
                r.upscaled, STILL_FRAMES as u64,
                "jitter {jitter_flip:?} not upscaled"
            );
            (
                jitter_flip,
                psnr(&native.still, &r.still),
                psnr(&taa.still, &r.still),
            )
        })
        .collect();
    let jitter_line: Vec<String> = jitter
        .iter()
        .map(|(flip, n, t)| format!("{flip:?}: {n:.2}, {t:.2}"))
        .collect();
    let motion_flipped = run(Setup {
        motion_flip: true,
        pan: true,
        ..platform_setup
    });
    let motion_flipped = psnr(&taa.pan, &motion_flipped.pan);
    eprintln!(
        "platform upscaler at {SCALE}: against TAA still {psnr_still:.2} dB (floor \
         {PSNR_STILL_FLOOR}), SSIM {ssim:.4} (floor {SSIM_STILL_FLOOR}), pan {psnr_pan:.2} dB \
         (floor {PSNR_PAN_FLOOR}); against native: platform {platform_native:.2} dB, TAA \
         {taa_native:.2} dB (margin {NATIVE_MARGIN_DB}); jitter flipped (against native, against \
         TAA): {}; motion flipped: pan {motion_flipped:.2} dB; mean luminance {lum:.1}",
        jitter_line.join("; ")
    );
    assert!(
        psnr_still >= PSNR_STILL_FLOOR,
        "still frame {psnr_still:.2} dB from TAA's, under the floor {PSNR_STILL_FLOOR}"
    );
    assert!(
        ssim >= SSIM_STILL_FLOOR,
        "still frame SSIM {ssim:.4} against TAA's, under the floor {SSIM_STILL_FLOOR}"
    );
    assert!(
        psnr_pan >= PSNR_PAN_FLOOR,
        "pan frame {psnr_pan:.2} dB from TAA's, under the floor {PSNR_PAN_FLOOR}"
    );
    assert!(
        platform_native >= taa_native - NATIVE_MARGIN_DB,
        "the platform path is {platform_native:.2} dB from native, TAA {taa_native:.2} dB: \
         worse by more than {NATIVE_MARGIN_DB} dB"
    );
    for (flip, value, _) in jitter {
        assert!(
            platform_native > value,
            "the jitter flipped {flip:?} is as close to native ({value:.2} dB) as the sign in use \
             ({platform_native:.2} dB): the sign is wrong"
        );
    }
    assert!(
        psnr_pan > motion_flipped,
        "the motion flipped tracks TAA's pan as well ({motion_flipped:.2} dB) as the motion in use \
         ({psnr_pan:.2} dB): the motion's convention is wrong"
    );
}

#[test]
fn platform_upscaler_moves_the_sky() {
    let Some(probe) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let limits = probe.renderer.platform_upscaler_limits();
    drop(probe);
    if !limits.is_some_and(|l| l.min_scale <= SCALE && SCALE <= l.max_scale) {
        eprintln!("skip: no platform upscaler for render scale {SCALE} on this device");
        return;
    }
    let turn = Setup {
        scale: SCALE,
        platform: true,
        pan: true,
        sky: true,
        ..Setup::default()
    };
    let native = run(Setup {
        scale: 1.0,
        platform: false,
        taa_off: true,
        ..turn
    });
    let taa = run(Setup {
        platform: false,
        ..turn
    });
    let moving = run(turn);
    let still_sky = run(Setup {
        sky_motion_off: true,
        ..turn
    });
    let frames = (STILL_FRAMES + PAN_FRAMES) as u64;
    if moving.upscaled != frames || still_sky.upscaled != frames {
        panic!(
            "KIT PROVED NOTHING: the platform upscaler upscaled {} and {} of {frames} frames",
            moving.upscaled, still_sky.upscaled
        );
    }
    let with = psnr(&native.pan, &moving.pan);
    let without = psnr(&native.pan, &still_sky.pan);
    eprintln!(
        "platform upscaler, turning under the sky, against native without TAA: sky motion \
         {with:.2} dB, without {without:.2} dB (gain floor {SKY_MOTION_GAIN_DB}); TAA {:.2} dB",
        psnr(&native.pan, &taa.pan)
    );
    assert!(
        with >= without + SKY_MOTION_GAIN_DB,
        "the sky's motion brought the turning frame {:.2} dB closer to native, under the \
         {SKY_MOTION_GAIN_DB} dB it must",
        with - without
    );
}

/// One upscaler serves every render scale: a change makes none, and the frames after it are those
/// of an engine that started at that scale.
#[test]
fn platform_upscaler_follows_the_render_scale() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no adapter");
        return;
    };
    eng.renderer.set_taa_enabled(true);
    eng.renderer.set_render_scale(SCALE);
    if !eng.renderer.set_platform_upscaler(true) {
        eprintln!("skip: no platform upscaler here");
        return;
    }
    render(&mut eng, 4, |eng| draw_scene(eng, 0, false));
    let made = eng.renderer.platform_upscalers_made();
    for scale in [0.5, 0.67, 1.0, 0.6] {
        let before = eng.renderer.platform_upscaled_frames();
        let start = std::time::Instant::now();
        eng.renderer.set_render_scale(scale);
        let took = start.elapsed();
        let (_, _, changed) = render(&mut eng, STILL_FRAMES, |eng| draw_scene(eng, 0, false));
        assert_eq!(
            eng.renderer.platform_upscaled_frames() - before,
            u64::from(STILL_FRAMES),
            "KIT PROVED NOTHING: frames at {scale} did not go through the upscaler"
        );
        let fresh = run(Setup {
            scale,
            platform: true,
            ..Default::default()
        });
        let same = psnr(&changed, &fresh.still);
        eprintln!("scale {scale}: changed in {took:?}, {same:.2} dB against a fresh engine");
        assert!(same > 45.0, "at {scale}: {same:.2} dB");
    }
    assert_eq!(
        eng.renderer.platform_upscalers_made(),
        made,
        "a change of the render scale made another upscaler"
    );
}

/// Left for TAA in the middle of a run, with its last frames still on the GPU: the real upscaler
/// (platform_upscale_fallback.rs; the picture bit for bit is a unit test of the renderer with a
/// stand-in).
#[test]
fn platform_upscaler_hands_over_to_taa() {
    // Past the test harness's capture: a CI log says whether the real one ran.
    let say = |line: &str| {
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "platform upscaler hand-over: {line}");
    };
    let Some(mut eng) = try_engine() else {
        say("skip: no adapter");
        return;
    };
    eng.renderer.set_taa_enabled(true);
    eng.renderer.set_render_scale(SCALE);
    if !eng.renderer.set_platform_upscaler(true) {
        say("skip: no platform upscaler on this device");
        return;
    }
    eng.renderer.reset_temporal_history();
    let (_, _, before) = render(&mut eng, 8, |eng| draw_scene(eng, 0, false));
    assert_eq!(
        eng.renderer.platform_upscaled_frames(),
        8,
        "KIT PROVED NOTHING: the frames did not go through the upscaler"
    );
    // The screenshot waited for the GPU: these two do not, and may still be on it at the hand-over.
    for _ in 0..2 {
        eng.begin_frame();
        draw_scene(&mut eng, 0, false);
        eng.end_frame();
    }
    eng.renderer.probe_platform_upscaler_timeout();
    let (_, _, first) = render(&mut eng, 1, |eng| draw_scene(eng, 0, false));
    assert!(!eng.renderer.platform_upscaler_active());
    assert!(!eng.renderer.set_platform_upscaler(true), "still left");
    let (_, _, settled) = render(&mut eng, STILL_FRAMES - 1, |eng| draw_scene(eng, 0, false));
    assert_eq!(
        eng.renderer.platform_upscaled_frames(),
        10,
        "a frame after the sign went through the upscaler"
    );
    let taa = run(Setup {
        scale: SCALE,
        ..Setup::default()
    });
    let (at_once, later) = (psnr(&before, &first), psnr(&taa.still, &settled));
    say(&format!(
        "the real upscaler left for TAA: the first frame {at_once:.2} dB from the one before, \
         {later:.2} dB from TAA's own after {STILL_FRAMES} frames"
    ));
    assert!(at_once > 25.0, "the first frame: {at_once:.2} dB");
    assert!(later > 45.0, "after {STILL_FRAMES} frames: {later:.2} dB");
    eng.renderer.set_platform_upscaler(false);
    assert!(eng.renderer.set_platform_upscaler(true), "a new try");
    render(&mut eng, 2, |eng| draw_scene(eng, 0, false));
    assert_eq!(eng.renderer.platform_upscaled_frames(), 12);
}
