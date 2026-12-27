//! The irradiance volume's contact term (`set_irradiance_volume(.., contact = true)`) on static
//! geometry at close range (issue 859). The term is screen-space: the GTAO pass's 12-step march
//! toward the light through the half-resolution depth (`shaders/ao.rs`), the multibounce
//! composite, the trilinear probe blend and specular occlusion. It traces no ray scene.
//!
//! An open wall 0.78 m away, seen face on, obliquely, at a grazing angle and from below, and the
//! top of a convex dome, take nothing from it: no pixel moves by more than two 8-bit levels
//! between the term on and off (a uniform volume, so the probe blends agree). A ledge on the wall
//! (a 1 cm lip, as up close the term counts only what is that thin) does throw a contact shadow,
//! so the term is running, and an irradiance box (`set_irradiance_box`) with the same light starts
//! it as well. `BLOOM_KEEP_CONTACT=<dir>` saves the
//! pictures.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::ModelManager;
use bloom_shared::renderer::Renderer;

const W: u32 = 480;
const H: u32 = 270;
const WALL: u64 = 0xC0_0001;
const DOME: u64 = 0xC0_0002;
const FLOOR: u64 = 0xC0_0003;
const LEDGE: u64 = 0xC0_0004;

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
    let mut models = ModelManager::new();
    for (handle, (w, h, d)) in [
        (WALL, (4.0, 4.0, 0.2)),
        (FLOOR, (4.0, 0.2, 4.0)),
        (LEDGE, (0.6, 0.01, 0.012)),
    ] {
        let mesh = models.gen_mesh_cube(w, h, d);
        assert!(eng
            .renderer
            .cache_model_data(handle, models.get(mesh).expect("a box")));
    }
    // A dome 0.12 m high and 0.24 m across, about as round as a cheek.
    let n = 128u32;
    let mut img = vec![0u8; (n * n * 4) as usize];
    for z in 0..n {
        for x in 0..n {
            let u = (x as f32 / (n - 1) as f32 - 0.5) * 2.0;
            let v = (z as f32 / (n - 1) as f32 - 0.5) * 2.0;
            let g = ((1.0 - u * u - v * v).max(0.0).sqrt() * 255.0).round() as u8;
            let i = ((z * n + x) * 4) as usize;
            img[i..i + 4].copy_from_slice(&[g, g, g, 255]);
        }
    }
    let dome = models.gen_mesh_heightmap(&img, n, n, 0.24, 0.12, 0.24);
    assert!(eng
        .renderer
        .cache_model_data(DOME, models.get(dome).expect("a dome")));
    Some(eng)
}

/// A uniform 4x3x4 volume: every probe the same, so the trilinear and tetrahedral blends agree.
fn volume() -> String {
    let mut s = String::from("-10 -10 -10 6.6667 10 6.6667");
    for _ in 0..48 * 4 {
        s.push_str(" 0.5 0 0 0");
    }
    s
}

/// The same light over the same place from an irradiance box.
fn boxed() -> String {
    let mut s = String::from("-10 -10 -10 5 10 5 5 3 5");
    for _ in 0..5 * 3 * 5 {
        s.push_str(&" 0.5 0 0 0".repeat(4));
        s.push_str(" 1");
    }
    s
}

#[derive(Clone, Copy, PartialEq)]
enum Set {
    Wall,
    Ledge,
    Dome,
}

struct Shot {
    eye: [f32; 3],
    /// Toward the light.
    light: [f32; 3],
    set: Set,
    /// Light from the box, not from the volume.
    boxed: bool,
}

fn frame(eng: &mut EngineState, s: &Shot, contact: bool, shot: bool) -> Option<Vec<u8>> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    if s.boxed {
        assert!(r.set_irradiance_box(0.0, &boxed(), contact));
    } else {
        assert!(r.set_irradiance_volume(&volume(), contact));
    }
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    let [ex, ey, ez] = s.eye;
    let up = if s.set == Set::Dome {
        [0.0, 0.0, -1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    r.begin_mode_3d(ex, ey, ez, 0.0, 0.0, 0.0, up[0], up[1], up[2], 50.0, 0.0);
    // Night: a dim cold moon, and the ambient.
    let [lx, ly, lz] = s.light.map(f64::from);
    r.set_directional_light(lx, ly, lz, 200.0, 210.0, 255.0, 0.3);
    r.set_ambient_light(255.0, 255.0, 255.0, 0.3);
    let tint = [0.7, 0.6, 0.5, 1.0];
    if s.set == Set::Dome {
        r.draw_model_cached(FLOOR, [0.0, -0.1, 0.0], 1.0, tint);
        r.draw_model_cached(DOME, [0.0, 0.0, 0.0], 1.0, tint);
    } else {
        r.draw_model_cached(WALL, [0.0, 0.0, -0.1], 1.0, tint);
        if s.set == Set::Ledge {
            r.draw_model_cached(LEDGE, [0.0, 0.08, 0.006], 1.0, tint);
        }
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

/// The settled picture with the term off and on (BGRA).
fn pictures(name: &str, s: &Shot) -> [Vec<u8>; 2] {
    let pics = [false, true].map(|contact| {
        let mut eng = engine().expect("a device");
        for _ in 0..12 {
            frame(&mut eng, s, contact, false);
        }
        frame(&mut eng, s, contact, true).expect("a picture")
    });
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_CONTACT") {
        for (pic, which) in pics.iter().zip(["off", "on"]) {
            let rgba: Vec<u8> = pic
                .chunks(4)
                .flat_map(|p| [p[2], p[1], p[0], 255])
                .collect();
            image::save_buffer(
                std::path::Path::new(&dir).join(format!("contact_{name}_{which}.png")),
                &rgba,
                W,
                H,
                image::ColorType::Rgba8,
            )
            .expect("saved");
        }
    }
    pics
}

/// The most any channel of a pixel inside `rect` (x0, y0, x1, y1) moved, in 8-bit levels.
fn largest_change(pics: &[Vec<u8>; 2], rect: (u32, u32, u32, u32)) -> u8 {
    let mut most = 0;
    for y in rect.1..rect.3 {
        for x in rect.0..rect.2 {
            let i = ((y * W + x) * 4) as usize;
            for c in 0..3 {
                most = most.max(pics[0][i + c].abs_diff(pics[1][i + c]));
            }
        }
    }
    most
}

const ABOVE: [f32; 3] = [0.0, 0.9, 0.3];

#[test]
fn the_contact_term_leaves_an_open_wall_and_a_round_top_alone_at_close_range() {
    if engine().is_none() {
        return;
    }
    let whole = (0, 0, W, H);
    for (name, eye) in [
        ("front", [0.0, 0.0, 0.78]),
        ("oblique", [0.6, 0.0, 0.5]),
        ("grazing", [0.75, 0.1, 0.2]),
        ("below", [0.0, -0.4, 0.66]),
    ] {
        let shot = Shot {
            eye,
            light: ABOVE,
            set: Set::Wall,
            boxed: false,
        };
        let most = largest_change(&pictures(name, &shot), whole);
        assert!(
            most <= 2,
            "{name}: the contact term moved an open wall by {most} levels"
        );
    }
    // The dome's top, seen from 0.78 m above, lit from beyond it (its base throws a contact
    // shadow onto the floor in front, outside the middle).
    let dome = Shot {
        eye: [0.0, 0.78, 0.0001],
        light: [0.0, 0.6, -0.8],
        set: Set::Dome,
        boxed: false,
    };
    let middle = (W / 2 - 30, H / 2 - 30, W / 2 + 30, H / 2 + 30);
    let most = largest_change(&pictures("dome", &dome), middle);
    assert!(
        most <= 2,
        "the contact term moved the dome's top by {most} levels"
    );
    // A ledge does throw one: the term is on.
    let ledge = Shot {
        eye: [0.0, 0.0, 0.78],
        light: ABOVE,
        set: Set::Ledge,
        boxed: false,
    };
    let of_the_volume = pictures("ledge", &ledge);
    let most = largest_change(&of_the_volume, whole);
    assert!(
        most > 6,
        "the ledge threw no contact shadow ({most} levels)"
    );
    let ledge = Shot {
        boxed: true,
        ..ledge
    };
    let of_the_box = pictures("ledge_box", &ledge);
    for (which, contact) in ["off", "on"].into_iter().enumerate() {
        let pair = [of_the_volume[which].clone(), of_the_box[which].clone()];
        let most = largest_change(&pair, whole);
        assert!(
            most <= 2,
            "contact {contact}: the box's picture is {most} levels from the volume's"
        );
    }
}
