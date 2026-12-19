//! GTAO's history is the surface's own: an inner corner (dark with ambient occlusion) that a panel
//! in front of it uncovers takes its own occlusion at once, not the panel's. The history knows the
//! depth of the surface its AO belongs to and is not blended into another one; kept, the corner
//! stayed as open as the panel for several frames (a static pixel keeps three quarters of its
//! history a frame, and a frame moves it by 0.15 at most).

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::ModelManager;
use bloom_shared::renderer::Renderer;

const W: u32 = 320;
const H: u32 = 180;
const WALL: u64 = 0xA0_0001;
const FIN: u64 = 0xA0_0002;
const PANEL: u64 = 0xA0_0003;
const ROOF: u64 = 0xA0_0004;
const FLOOR: u64 = 0xA0_0005;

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
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_manual_exposure(1.0);
    eng.renderer.set_shadows_enabled(true);
    eng.renderer.set_ssao_enabled(true);
    // strong, wide occlusion: the corner's and the panel's differ by much
    eng.renderer.set_ssao_strength(2.0);
    eng.renderer.set_ssao_radius(1.5);
    let mut models = ModelManager::new();
    for (handle, (w, h, d)) in [
        (WALL, (6.0, 4.0, 0.2)),
        (FIN, (0.2, 4.0, 3.0)),
        (PANEL, (2.0, 3.0, 0.1)),
        (ROOF, (14.0, 0.2, 14.0)),
        (FLOOR, (14.0, 0.1, 14.0)),
    ] {
        let mesh = models.gen_mesh_cube(w, h, d);
        assert!(eng
            .renderer
            .cache_model_data(handle, models.get(mesh).expect("a box")));
    }
    Some(eng)
}

/// A frame: the camera looks at the inner corner where the fin meets the wall, all of it in the
/// roof's shade (lit by the ambient, so the AO shows); the panel stands at `panel_x` in front of
/// the corner, or not at all.
fn frame(eng: &mut EngineState, panel_x: Option<f32>, shot: bool) -> Option<Vec<u8>> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    r.begin_mode_3d(0.0, 1.5, 4.0, 0.0, 1.5, -1.0, 0.0, 1.0, 0.0, 50.0, 0.0);
    r.set_directional_light(0.2, 0.9, -0.3, 255.0, 255.0, 255.0, 3.0);
    r.set_ambient_light(255.0, 255.0, 255.0, 1.0);
    r.draw_model_cached(FLOOR, [0.0, -0.05, 0.0], 1.0, [0.8, 0.8, 0.8, 1.0]);
    r.draw_model_cached(ROOF, [0.0, 5.0, 0.0], 1.0, [0.5, 0.5, 0.5, 1.0]);
    r.draw_model_cached(WALL, [0.0, 2.0, -1.1], 1.0, [0.8, 0.8, 0.8, 1.0]);
    r.draw_model_cached(FIN, [0.0, 2.0, 0.5], 1.0, [0.8, 0.8, 0.8, 1.0]);
    if let Some(x) = panel_x {
        r.draw_model_cached(PANEL, [x, 1.5, 1.5], 1.0, [0.8, 0.8, 0.8, 1.0]);
    }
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

/// Mean linear luminance of the corner: a patch either side of the picture's middle column,
/// low on the wall (BGRA, sRGB).
fn corner(pic: &[u8]) -> f64 {
    let lin = |v: u8| {
        let c = v as f64 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let (mut s, mut n) = (0.0, 0.0);
    for y in H * 45 / 100..H * 70 / 100 {
        for x in (W / 2 - 24..W / 2 - 4).chain(W / 2 + 4..W / 2 + 24) {
            let i = ((y * W + x) * 4) as usize;
            s += 0.0722 * lin(pic[i]) + 0.7152 * lin(pic[i + 1]) + 0.2126 * lin(pic[i + 2]);
            n += 1.0;
        }
    }
    s / n
}

#[test]
fn an_uncovered_corner_takes_its_own_occlusion_at_once() {
    let Some(mut covered) = engine() else {
        return;
    };
    for _ in 0..40 {
        frame(&mut covered, Some(0.0), false);
    }
    // the panel goes; two frames later
    frame(&mut covered, Some(20.0), false);
    let after = frame(&mut covered, Some(20.0), true).unwrap();
    let mut bare = engine().unwrap();
    for _ in 0..41 {
        frame(&mut bare, None, false);
    }
    let reference = frame(&mut bare, None, true).unwrap();
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_GTAO") {
        for (name, pic) in [
            ("gtao_after.png", &after),
            ("gtao_reference.png", &reference),
        ] {
            let rgba: Vec<u8> = pic
                .chunks(4)
                .flat_map(|p| [p[2], p[1], p[0], 255])
                .collect();
            image::save_buffer(
                std::path::Path::new(&dir).join(name),
                &rgba,
                W,
                H,
                image::ColorType::Rgba8,
            )
            .unwrap();
        }
    }
    let (a, r) = (corner(&after), corner(&reference));
    eprintln!("the corner two frames after it was uncovered {a:.4}, never covered {r:.4}");
    assert!(
        // (0.4 % with the depth check, 7.9 % without)
        (a - r).abs() < 0.025 * r,
        "the uncovered corner is {a:.4} against {r:.4} never covered (the panel's occlusion stayed)"
    );
}
