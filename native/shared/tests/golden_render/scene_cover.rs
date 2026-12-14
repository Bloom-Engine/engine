//! "The scene is covered" (renderer/scene_cover.rs, issue 375): the frame shown when the card comes
//! down is compared with a run that never covered. TAA, auto-exposure, SSR, SSGI and shadows are on,
//! so every history the cover could disturb is in the picture.
use super::*;
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

const BEFORE: u32 = 12;
const COVERED: u32 = 20;

fn configure(eng: &mut EngineState) {
    eng.renderer.set_taa_enabled(true);
    eng.renderer.set_auto_exposure(true);
    eng.renderer.set_shadows_enabled(true);
}

/// One frame of the scene from camera `eye_x`, with the card on top when `card`.
fn frame(eng: &mut EngineState, eye_x: f32, card: bool) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(13.0, 18.0, 26.0, 255.0);
    r.begin_mode_3d(eye_x, 3.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_directional_light(-0.5, -1.0, -0.3, 255.0, 242.0, 230.0, 1.2);
    r.draw_plane(0.0, 0.0, 0.0, 10.0, 10.0, 120.0, 120.0, 125.0, 255.0);
    r.draw_cube(-1.2, 0.5, 0.0, 1.0, 1.0, 1.0, 230.0, 41.0, 55.0, 255.0);
    r.draw_sphere(1.2, 0.75, 0.5, 0.75, 220.0, 228.0, 240.0, 255.0);
    r.end_mode_3d();
    if card {
        r.draw_rect(0.0, 0.0, W as f64, H as f64, 20.0, 20.0, 24.0, 255.0);
    }
    eng.end_frame();
}

/// After uncover: full frames behind the card until ready (the count is returned), then the
/// first frame shown, captured.
fn uncover_and_show(eng: &mut EngineState, eye_x: f32) -> (u32, (u32, u32, Vec<u8>)) {
    eng.renderer.set_scene_covered(false);
    let mut warmup = 0;
    while !eng.renderer.scene_ready() {
        assert!(warmup < 200, "never ready");
        frame(eng, eye_x, true);
        warmup += 1;
    }
    (warmup, render(eng, 1, |eng| draw_shown(eng, eye_x)))
}

/// The shown frame's draws for `render` (which brackets begin and end itself).
fn draw_shown(eng: &mut EngineState, eye_x: f32) {
    let r = &mut eng.renderer;
    r.set_clear_color(13.0, 18.0, 26.0, 255.0);
    r.begin_mode_3d(eye_x, 3.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_directional_light(-0.5, -1.0, -0.3, 255.0, 242.0, 230.0, 1.2);
    r.draw_plane(0.0, 0.0, 0.0, 10.0, 10.0, 120.0, 120.0, 125.0, 255.0);
    r.draw_cube(-1.2, 0.5, 0.0, 1.0, 1.0, 1.0, 230.0, 41.0, 55.0, 255.0);
    r.draw_sphere(1.2, 0.75, 0.5, 0.75, 220.0, 228.0, 240.0, 255.0);
    r.end_mode_3d();
}

fn assert_close(name: &str, expected: &(u32, u32, Vec<u8>), actual: &(u32, u32, Vec<u8>)) {
    let (w, h, ref expected_rgba) = *expected;
    let metrics = metrics::calculate_diff_metrics(expected_rgba, &actual.2, w, h);
    eprintln!(
        "{name}: mean rgb {:.3}, outlier channels {:.4}, max {}",
        metrics.mean_rgb, metrics.outlier_channel_fraction, metrics.max_diff
    );
    if metrics.mean_rgb > 2.0 || metrics.outlier_channel_fraction > 0.01 {
        files::dump_frame(w, h, &actual.2);
        panic!("{name}: the shown frame differs from the run that never covered: {metrics:?}");
    }
}

/// A pause card with nothing changed under it: the frame shown when it comes down is the frame a
/// run that never covered shows after as many full frames.
#[test]
fn a_pause_card_returns_the_frame_it_covered() {
    let (Some(mut covered), Some(mut never)) = (try_engine(), try_engine()) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    configure(&mut covered);
    configure(&mut never);

    for _ in 0..BEFORE {
        frame(&mut covered, 4.0, false);
    }
    covered.renderer.set_scene_covered(true);
    assert!(!covered.renderer.scene_ready());
    for _ in 0..COVERED {
        frame(&mut covered, 4.0, true);
        assert!(!covered.renderer.scene_ready());
    }
    let (warmup, shown) = uncover_and_show(&mut covered, 4.0);
    assert_eq!(warmup, 8, "the unchanged warm-up");

    for _ in 0..BEFORE + warmup {
        frame(&mut never, 4.0, false);
    }
    let reference = render(&mut never, 1, |eng| draw_shown(eng, 4.0));
    assert!(
        never.renderer.scene_ready(),
        "a run that never covers is always ready"
    );
    assert_close("pause card", &reference, &shown);
}

/// The camera moved under the card: the long warm-up, and the frame shown matches a run that cut
/// to the new camera at the same point without a card. Against a run that has been at the new
/// camera all along, the difference is printed: that is how far from settled the first shown frame
/// is.
#[test]
fn a_camera_change_under_the_card_takes_the_long_warmup() {
    let (Some(mut covered), Some(mut cut), Some(mut settled)) =
        (try_engine(), try_engine(), try_engine())
    else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    for eng in [&mut covered, &mut cut, &mut settled] {
        configure(eng);
    }

    for _ in 0..BEFORE {
        frame(&mut covered, 4.0, false);
    }
    covered.renderer.set_scene_covered(true);
    for _ in 0..COVERED {
        frame(&mut covered, -4.0, true);
    }
    let (warmup, shown) = uncover_and_show(&mut covered, -4.0);
    assert_eq!(warmup, 24, "the changed warm-up");

    for _ in 0..BEFORE {
        frame(&mut cut, 4.0, false);
    }
    cut.renderer.reset_temporal_history();
    for _ in 0..warmup {
        frame(&mut cut, -4.0, false);
    }
    let reference = render(&mut cut, 1, |eng| draw_shown(eng, -4.0));
    assert_close("camera change", &reference, &shown);

    for _ in 0..BEFORE + COVERED + warmup {
        frame(&mut settled, -4.0, false);
    }
    let settled_frame = render(&mut settled, 1, |eng| draw_shown(eng, -4.0));
    let metrics = metrics::calculate_diff_metrics(
        &settled_frame.2,
        &shown.2,
        settled_frame.0,
        settled_frame.1,
    );
    eprintln!(
        "camera change against a settled run (printed, not a gate): mean rgb {:.3}, outlier channels {:.4}",
        metrics.mean_rgb, metrics.outlier_channel_fraction
    );
}
