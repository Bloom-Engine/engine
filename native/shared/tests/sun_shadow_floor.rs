//! `set_sun_shadow_floor`: the share of the sun a surface in the sun's shadow still gets. Ground in
//! the shade of a roof, the sun high, no ambient: the shaded ground loses the sun's share in
//! step with the floor, and the default (0.03) is the picture as before.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::ModelManager;
use bloom_shared::renderer::Renderer;

const W: u32 = 320;
const H: u32 = 180;
const ROOF: u64 = 0x5F_0001;
const GROUND: u64 = 0x5F_0002;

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
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.set_taa_enabled(false);
    eng.renderer.set_render_scale(1.0);
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_manual_exposure(0.3);
    eng.renderer.set_shadows_enabled(true);
    Some(eng)
}

/// The picture (BGRA) after a few frames, the floor set first if `floor` is given.
fn picture(floor: Option<f32>) -> Option<Vec<u8>> {
    let mut eng = engine()?;
    if let Some(f) = floor {
        assert!(eng.renderer.light_config(13, f));
    }
    // The roof: a cached model (it casts into the sun's cascades), 8 m square.
    let mut models = ModelManager::new();
    let slab = models.gen_mesh_cube(8.0, 0.2, 8.0);
    assert!(eng
        .renderer
        .cache_model_data(ROOF, models.get(slab).expect("the roof")));
    // The ground: a cached slab too (it receives the cascades' shadow as models do).
    let ground = models.gen_mesh_cube(40.0, 0.1, 40.0);
    assert!(eng
        .renderer
        .cache_model_data(GROUND, models.get(ground).expect("the ground")));
    let mut shot = None;
    for i in 0..4 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 1.0, 8.0, 0.0, 0.3, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
        // (toward the sun, high and a little tilted: straight up gives the cascades no view)
        r.set_directional_light(0.2, 0.9, -0.3, 255.0, 255.0, 255.0, 3.0);
        r.set_ambient_light(0.0, 0.0, 0.0, 0.0);
        r.draw_model_cached(GROUND, [0.0, -0.05, 0.0], 1.0, [0.8, 0.8, 0.8, 1.0]);
        // 2.5 m up, over the middle of the view
        r.draw_model_cached(ROOF, [0.0, 2.5, 0.0], 1.0, [0.5, 0.5, 0.5, 1.0]);
        r.screenshot_requested = i == 3;
        eng.end_frame();
        if i == 3 {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    let pic = shot.expect("no screenshot").2;
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_FLOOR") {
        let rgba: Vec<u8> = pic
            .chunks(4)
            .flat_map(|p| [p[2], p[1], p[0], 255])
            .collect();
        let name = format!(
            "floor_{}.png",
            floor.map_or("default".into(), |f| format!("{f:.3}"))
        );
        image::save_buffer(
            std::path::Path::new(&dir).join(name),
            &rgba,
            W,
            H,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
    Some(pic)
}

/// Mean linear luminance of the ground under the roof (a patch below the picture's middle).
fn shade(pic: &[u8]) -> f64 {
    let lin = |v: u8| {
        let c = v as f64 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let (mut s, mut n) = (0.0, 0.0);
    for y in H * 55 / 100..H * 65 / 100 {
        for x in W * 40 / 100..W * 60 / 100 {
            let i = ((y * W + x) * 4) as usize;
            s += 0.0722 * lin(pic[i]) + 0.7152 * lin(pic[i + 1]) + 0.2126 * lin(pic[i + 2]);
            n += 1.0;
        }
    }
    s / n
}

#[test]
fn the_sun_shadow_floor_sets_how_much_sun_the_shade_keeps() {
    let Some(default) = picture(None) else {
        return;
    };
    let full = picture(Some(0.03)).unwrap();
    assert!(default == full, "the default is not the floor of 0.03");
    let half = picture(Some(0.015)).unwrap();
    let none = picture(Some(0.0)).unwrap();
    let (d, h, z) = (shade(&default), shade(&half), shade(&none));
    eprintln!("the shade's luminance: floor 0.03 {d:.5}, 0.015 {h:.5}, 0 {z:.5}");
    assert!(
        d - z > 0.002,
        "the floor makes no difference to the shade ({d:.5} against {z:.5})"
    );
    // The sun's share in the shade, halved with the floor (the rest, the sky's light, stays).
    let ratio = (h - z) / (d - z);
    assert!(
        (0.35..0.65).contains(&ratio),
        "half the floor gave {ratio:.2} of its light in the shade (0.5 wanted)"
    );
    // Out of range: clamped to the default's 0.03 at most.
    assert!(
        picture(Some(1.0)).unwrap() == full,
        "a floor above 0.03 is not clamped to it"
    );
}
