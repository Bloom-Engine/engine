//! Pictures of a frame below an output scale of 1, presented at the screen's size.

use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::Renderer;

const SIZE: u32 = 256;

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(crate::gpu_env::descriptor());
    let adapter = crate::test_device::found(
        "screen scale: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "screen scale: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut r = Renderer::new_headless(device, queue, SIZE, SIZE);
    r.set_taa_enabled(false);
    r.set_auto_exposure(false);
    Some(EngineState::new(r))
}

/// A bright cube on a dark ground, and a white line one pixel wide at x = 100.
fn frame(eng: &mut EngineState) -> (u32, u32, Vec<u8>) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(0.0, 1.5, 5.0, 0.0, 1.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_ambient_light(255.0, 255.0, 255.0, 0.6);
    r.draw_cube(0.0, 1.5, 0.0, 1.5, 1.5, 1.5, 200.0, 90.0, 40.0, 255.0);
    r.end_mode_3d();
    r.draw_rect(100.0, 0.0, 1.0, 256.0, 255.0, 255.0, 255.0, 255.0);
    r.screenshot_requested = true;
    eng.end_frame();
    eng.renderer.screenshot_data.take().expect("a picture")
}

/// White text on a dark ground; the text's corner of the picture.
fn text_frame(eng: &mut EngineState) -> Vec<u8> {
    eng.begin_frame();
    let EngineState { renderer, text, .. } = eng;
    renderer.begin_mode_3d(0.0, 1.5, 5.0, 0.0, 1.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    renderer.draw_cube(0.0, -50.0, 0.0, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 255.0);
    renderer.end_mode_3d();
    let [r, g, b, a] = [255.0; 4];
    text.draw_text(renderer, "Illicit well", 8.0, 8.0, 18, r, g, b, a);
    renderer.screenshot_requested = true;
    eng.end_frame();
    let (w, h, picture) = eng.renderer.screenshot_data.take().expect("a picture");
    assert_eq!((w, h), (SIZE, SIZE));
    let rows = picture.chunks_exact((SIZE * 4) as usize).take(40);
    rows.flat_map(|row| row[..160 * 4].iter().copied())
        .collect()
}

fn mean(p: &[u8]) -> f64 {
    p.iter().map(|&v| f64::from(v)).sum::<f64>() / p.len() as f64
}

#[test]
fn the_overlay_is_drawn_at_the_screens_size_over_the_enlarged_picture() {
    let Some(mut eng) = engine() else {
        eprintln!("no GPU adapter — skipping");
        return;
    };
    let (w, h, full) = frame(&mut eng);
    assert_eq!((w, h), (SIZE, SIZE));
    eng.renderer.set_screen_scale(true);
    eng.renderer.set_output_scale(0.5);
    for _ in 0..2 {
        frame(&mut eng);
    }
    let (w, h, half) = frame(&mut eng);
    assert_eq!((w, h), (SIZE, SIZE), "the screen keeps its size");

    // The line: one white column, the ones beside it untouched by it.
    let at = |p: &[u8], x: u32, y: u32| p[((y * SIZE + x) * 4) as usize];
    for y in [10, 128, 250] {
        assert!(at(&half, 100, y) > 250, "row {y}: the line is there");
        for x in [99, 101] {
            assert!(
                at(&half, x, y).abs_diff(at(&full, x, y)) < 40,
                "row {y}: the line spread to column {x}"
            );
        }
    }
    // The picture: the same scene, at the same place and brightness.
    assert!((mean(&full) - mean(&half)).abs() < 2.0);
    let far_off = full
        .chunks_exact(4)
        .zip(half.chunks_exact(4))
        .filter(|(a, b)| a[0].abs_diff(b[0]) > 40)
        .count();
    assert!(
        far_off < (SIZE * SIZE / 50) as usize,
        "{far_off} pixels differ"
    );
}

/// Text is rasterised for the screen it is drawn on, not for the smaller picture under it.
#[test]
fn text_is_as_sharp_below_an_output_scale_of_one() {
    let Some(mut eng) = engine() else {
        eprintln!("no GPU adapter — skipping");
        return;
    };
    let width = eng.text.measure_text("Illicit well", 18);
    text_frame(&mut eng);
    let full = text_frame(&mut eng);
    assert!(full.iter().any(|&v| v > 250), "the text is there");
    eng.renderer.set_screen_scale(true);
    eng.renderer.set_output_scale(0.5);
    text_frame(&mut eng);
    let half = text_frame(&mut eng);
    let worst = full
        .iter()
        .zip(&half)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(worst < 24, "a pixel of the text is {worst} off");
    assert_eq!(eng.text.measure_text("Illicit well", 18), width);
}

/// Text in a render target is rasterised for the target, whatever the output scale.
#[test]
fn the_overlay_takes_the_size_of_a_bound_render_target() {
    let Some(mut eng) = engine() else {
        eprintln!("no GPU adapter — skipping");
        return;
    };
    let r = &mut eng.renderer;
    let (_, target) = r.create_render_texture(64, 32);
    let target = r.get_texture_ref(target).expect("a texture").clone();
    for screen_scale in [false, true] {
        r.set_screen_scale(screen_scale);
        r.set_output_scale(0.5);
        r.begin_texture_mode(&target, 64, 32);
        assert_eq!(r.overlay_size(), (64, 32));
        r.end_texture_mode();
        assert_eq!(r.overlay_size(), r.screen_size());
    }
}

#[test]
fn a_captured_screenshot_has_the_screens_size() {
    let Some(mut eng) = engine() else {
        eprintln!("no GPU adapter — skipping");
        return;
    };
    eng.renderer.set_screen_scale(true);
    eng.renderer.set_output_scale(0.5);
    frame(&mut eng);
    let (w, h, pixels) = eng.renderer.capture_screenshot().expect("a picture");
    assert_eq!((w, h), (SIZE, SIZE));
    assert_eq!(pixels.len(), (SIZE * SIZE * 4) as usize);
}
