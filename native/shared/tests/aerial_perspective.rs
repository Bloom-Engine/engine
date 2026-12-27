//! The aerial perspective's haze follows the camera. Under a procedural sky with a low sun, a
//! black wall ten kilometres off wears far more haze when the camera looks toward the sun than
//! when it looks away (haze scatters light mostly forward), and in one picture more on the sun's
//! side: above the middle, as the sun stands above the view, and left or right as it stands
//! there. The haze alone is judged: the picture with aerial perspective less the same without.
//!
//! The volume was once baked with an inverse matrix the wrong way round: every ray ran along
//! (0, 0, -1), and all of these came out even.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::Renderer;

const SIZE: u32 = 128;
/// Where the camera stands: off the origin, so its position counts too.
const EYE: [f32; 3] = [120.0, 3.0, -40.0];
/// The sun stands over +x, this many degrees high.
const SUN_HEIGHT: f32 = 10.0;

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
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_shadows_enabled(false);
    r.set_auto_exposure(false);
    r.set_manual_exposure(4.0);
    r.set_tonemap_kind(0);
    r.set_camera_clip_planes(1.0, 30_000.0);
    r.set_procedural_sky(true, 1.0, 1.0, 0.1);
    let (up, along) = SUN_HEIGHT.to_radians().sin_cos();
    r.set_sun_direction(along, up, 0.0, 1.0);
    Some(eng)
}

/// The picture (BGRA) of the wall `yaw` degrees round from the sun's side (positive turns to the
/// right, so the sun stands left of the middle).
fn picture(eng: &mut EngineState, yaw: f32, strength: f32) -> Vec<u8> {
    let (sin, cos) = yaw.to_radians().sin_cos();
    let mut shot = None;
    for i in 0..3 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_aerial_perspective_strength(strength);
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        let [x, y, z] = EYE;
        r.begin_mode_3d(x, y, z, x + cos, y, z + sin, 0.0, 1.0, 0.0, 40.0, 0.0);
        r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
        r.set_ambient_light(0.0, 0.0, 0.0, 0.0);
        // A cube 12 km wide around a point 16 km off: its near side fills the view from every
        // yaw used here.
        r.draw_cube(
            (x + 16_000.0 * cos) as f64,
            y as f64,
            (z + 16_000.0 * sin) as f64,
            12_000.0,
            12_000.0,
            12_000.0,
            0.0,
            0.0,
            0.0,
            255.0,
        );
        r.screenshot_requested = i == 2;
        eng.end_frame();
        if i == 2 {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    shot.expect("no screenshot").2
}

/// The haze on the wall: mean 8-bit red over a box of the picture (fractions of its size), with
/// aerial perspective less without. (Red: Rayleigh's blue is nearly even to both sides.)
struct Haze(Vec<u8>, Vec<u8>);

impl Haze {
    fn new(eng: &mut EngineState, yaw: f32) -> Self {
        Haze(picture(eng, yaw, 1.0), picture(eng, yaw, 0.0))
    }

    fn mean(&self, x: std::ops::Range<f32>, y: std::ops::Range<f32>) -> f32 {
        let px = |f: f32| (f * SIZE as f32) as u32;
        let (mut sum, mut n) = (0.0, 0.0);
        for row in px(y.start)..px(y.end) {
            for column in px(x.start)..px(x.end) {
                let i = ((row * SIZE + column) * 4 + 2) as usize;
                sum += self.0[i] as f32 - self.1[i] as f32;
                n += 1.0;
            }
        }
        sum / n
    }
}

#[test]
fn haze_on_a_far_wall_is_brighter_toward_a_low_sun() {
    let Some(mut eng) = engine() else {
        return;
    };
    let toward = Haze::new(&mut eng, 0.0);
    let away = Haze::new(&mut eng, 180.0);
    let sun_left = Haze::new(&mut eng, 12.0);
    let sun_right = Haze::new(&mut eng, -12.0);

    let whole = |h: &Haze| h.mean(0.1..0.9, 0.1..0.9);
    let (top, bottom) = (
        toward.mean(0.3..0.7, 0.1..0.35),
        toward.mean(0.3..0.7, 0.65..0.9),
    );
    let sides = |h: &Haze| (h.mean(0.1..0.35, 0.1..0.5), h.mean(0.65..0.9, 0.1..0.5));
    let ((ll, lr), (rl, rr)) = (sides(&sun_left), sides(&sun_right));
    eprintln!(
        "haze toward the sun {:.1}, away {:.1}; toward it: top {top:.1}, bottom {bottom:.1}; \
         sun left: {ll:.1} | {lr:.1}; sun right: {rl:.1} | {rr:.1}",
        whole(&toward),
        whole(&away)
    );
    assert!(
        whole(&toward) > 2.0 * whole(&away).max(1.0),
        "toward the sun {:.1}, away from it {:.1}",
        whole(&toward),
        whole(&away)
    );
    assert!(
        top > 1.15 * bottom,
        "the sun stands above the middle, but the haze is {top:.1} at the top, {bottom:.1} below"
    );
    assert!(
        ll > 1.15 * lr,
        "the sun stands left, but the haze is {ll:.1} left, {lr:.1} right"
    );
    assert!(
        rr > 1.15 * rl,
        "the sun stands right, but the haze is {rl:.1} left, {rr:.1} right"
    );
}
