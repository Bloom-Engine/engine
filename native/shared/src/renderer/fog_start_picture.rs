//! The fog start in a rendered frame: a wall 6 m away on the left of the
//! view, another 80 m away on the right. With the fog starting at 20 m the
//! near wall is exactly as it is without fog, and the far one is fogged.

use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::Renderer;

const WIDTH: u32 = 256;
const HEIGHT: u32 = 128;

fn scene() -> Option<EngineState> {
    let instance = gpu::Instance::new(crate::gpu_env::descriptor());
    let adapter = crate::test_device::found(
        "fog start: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "fog start: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, WIDTH, HEIGHT));
    let r = &mut eng.renderer;
    r.set_auto_exposure(false);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_platform_upscaler(false);
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_bloom_enabled(false);
    r.set_fog_color(0.9, 0.85, 0.8);
    r.set_fog_height_falloff(0.0, 0.0);
    Some(eng)
}

fn frame(eng: &mut EngineState) -> Vec<u8> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(0.0, 1.5, 0.0, 0.0, 1.5, -1.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_ambient_light(180.0, 200.0, 230.0, 0.4);
    r.set_directional_light(0.4, 1.0, 0.6, 255.0, 240.0, 220.0, 1.5);
    // Near wall: x -5..-0.5 at 6 m (left of the view's centre).
    r.draw_cube(-2.75, 1.5, -6.0, 4.5, 6.0, 0.5, 60.0, 45.0, 40.0, 255.0);
    // Far wall: x 0..80 at 80 m (right of the centre).
    r.draw_cube(40.0, 1.5, -80.0, 80.0, 80.0, 0.5, 60.0, 45.0, 40.0, 255.0);
    r.screenshot_requested = true;
    eng.end_frame();
    let (width, height, pixels) = eng.renderer.screenshot_data.take().unwrap();
    assert_eq!((width, height), (WIDTH, HEIGHT));
    pixels
}

/// The RGB of a block of pixels, `x` and `y` in pixels (half-open).
fn block(pixels: &[u8], x: std::ops::Range<u32>, y: std::ops::Range<u32>) -> Vec<[u8; 3]> {
    y.flat_map(|row| x.clone().map(move |col| (row * WIDTH + col) as usize * 4))
        .map(|at| [pixels[at], pixels[at + 1], pixels[at + 2]])
        .collect()
}

fn mean_difference(a: &[[u8; 3]], b: &[[u8; 3]]) -> f32 {
    let sum: u32 = a
        .iter()
        .zip(b)
        .flat_map(|(p, q)| (0..3).map(move |c| p[c].abs_diff(q[c]) as u32))
        .sum();
    sum as f32 / (a.len() * 3) as f32
}

#[test]
fn fog_starting_past_a_near_wall_leaves_it_and_fogs_the_far_one() {
    let Some(mut eng) = scene() else { return };
    let near = |p: &[u8]| block(p, 40..80, 44..84);
    let far = |p: &[u8]| block(p, 170..210, 44..84);

    eng.renderer.set_fog_density(0.0);
    let clear = frame(&mut eng);
    eng.renderer.set_fog_density(0.02);
    let from_camera = frame(&mut eng);
    eng.renderer.set_fog_start(20.0, 10.0);
    let started = frame(&mut eng);

    // The scene has something in both blocks, and fog from the camera
    // touches both: the test can see fog where there is some.
    assert_ne!(near(&clear)[0], [0, 0, 0]);
    assert!(mean_difference(&near(&clear), &near(&from_camera)) > 1.0);
    // Before the start, not one level of any channel changes.
    assert_eq!(near(&clear), near(&started));
    // The far wall, 80 m away, past the start: well fogged.
    let fogged = mean_difference(&far(&clear), &far(&started));
    assert!(fogged > 20.0, "far wall moved by {fogged} levels only");
    // ... and less than with the fog from the camera, by the 25 m it lost.
    assert!(mean_difference(&far(&from_camera), &far(&started)) > 0.5);

    // Back to the start at the camera: the frame from before.
    eng.renderer.set_fog_start(0.0, 0.0);
    assert_eq!(frame(&mut eng), from_camera);
}
