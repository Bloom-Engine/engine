//! An orthographic camera gets the sun's shadow (issue 544): a bar above a slab, the sun at 45
//! degrees, seen through an orthographic camera and, as a control, a perspective one. The bar's
//! shadow darkens a crisp patch of the slab in both. (The cascades were fitted to a sliver near
//! the orthographic camera's axis, taking its projection for a perspective one: here the shadow
//! came blurred from the far cascade, and in a view of a few centimetres there was none.)

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::ModelManager;
use bloom_shared::renderer::Renderer;

const W: u32 = 320;
const H: u32 = 180;
const SLAB: u64 = 0x544_0001;
const BAR: u64 = 0x544_0002;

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
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, W, H));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.set_taa_enabled(false);
    eng.renderer.set_render_scale(1.0);
    eng.renderer.set_shadows_enabled(true);
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_manual_exposure(1.0);
    let mut models = ModelManager::new();
    for (handle, (w, h, d)) in [(SLAB, (4.0, 0.1, 4.0)), (BAR, (0.15, 0.15, 1.6))] {
        let mesh = models.gen_mesh_cube(w, h, d);
        assert!(eng
            .renderer
            .cache_model_data(handle, models.get(mesh).expect("a box")));
    }
    Some(eng)
}

/// The picture's luminance (0..1), the bar drawn or not, through an orthographic camera (a view
/// 3 m high) or a perspective one framing about the same.
fn picture(eng: &mut EngineState, orthographic: bool, bar: bool) -> Vec<f32> {
    let mut shot = None;
    for i in 0..4 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(20.0, 20.0, 30.0, 255.0);
        if orthographic {
            r.begin_mode_3d(0.0, 6.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0, 1.0);
        } else {
            r.begin_mode_3d(0.0, 6.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 20.0, 0.0);
        }
        r.set_directional_light(0.7, 0.7, 0.0, 255.0, 250.0, 240.0, 3.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.15);
        r.draw_model_cached(SLAB, [0.0, -0.05, 0.0], 1.0, [0.8, 0.8, 0.8, 1.0]);
        if bar {
            r.draw_model_cached(BAR, [-0.3, 0.6, 0.0], 1.0, [0.3, 0.3, 0.3, 1.0]);
        }
        r.screenshot_requested = i == 3;
        eng.end_frame();
        if i == 3 {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    let rgba = shot.expect("no screenshot").2;
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_ORTHO") {
        let name = format!("ortho_{orthographic}_{bar}.png");
        let rgb: Vec<u8> = rgba
            .chunks(4)
            .flat_map(|p| [p[2], p[1], p[0], 255])
            .collect();
        image::save_buffer(
            std::path::Path::new(&dir).join(name),
            &rgb,
            W,
            H,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
    // BGRA
    rgba.chunks(4)
        .map(|p| (0.0722 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.2126 * p[2] as f32) / 255.0)
        .collect()
}

/// Pixels the bar's shadow darkens: lit slab without the bar, under 70 % of it with the bar,
/// and not the bar itself (its own pixels are darker than the slab ever is in its shadow).
fn shadowed(without: &[f32], with: &[f32]) -> usize {
    without
        .iter()
        .zip(with)
        .filter(|&(&a, &b)| a > 0.3 && b < 0.7 * a && b > 0.08)
        .count()
}

#[test]
fn an_orthographic_camera_gets_the_sun_shadow() {
    let Some(mut eng) = engine() else {
        return;
    };
    let mut counts = Vec::new();
    for orthographic in [false, true] {
        let without = picture(&mut eng, orthographic, false);
        let with = picture(&mut eng, orthographic, true);
        let n = shadowed(&without, &with);
        eprintln!(
            "{}: the bar's shadow darkens {n} pixels",
            if orthographic {
                "orthographic"
            } else {
                "perspective"
            }
        );
        counts.push(n);
    }
    assert!(
        counts[0] > 200,
        "the perspective control shows no shadow ({})",
        counts[0]
    );
    // (Metal: 1119 pixels; 364 before, the shadow blurred from the far cascade, the near ones
    // fitted to a sliver; at the issue's 6 cm view none at all)
    assert!(
        counts[1] > 800,
        "the orthographic camera's sun shadow is missing or blurred ({} pixels darkened; the perspective one {})",
        counts[1],
        counts[0]
    );
}
