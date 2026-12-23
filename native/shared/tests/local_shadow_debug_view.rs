//! The local-light shadow debug view (`renderer/debug_view.rs`, issue #874), checked on the
//! picture. Two shadowed lamps stand left and right of a box on a floor, seen from straight
//! above; a shelf hangs over the left lamp, so its cube has a face looking up at something.
//! All lamps together must show both lamps' shadows, each lamp alone only its own, and the
//! face view six colours, the legend's. The views are kept with
//! `BLOOM_KEEP_DEBUG_VIEW=<dir>`.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::ModelManager;
use bloom_shared::renderer::{
    DebugViewMode, Renderer, DEBUG_VIEW_LOCAL_SHADOWS, DEBUG_VIEW_LOCAL_SHADOW_FACES,
    DEBUG_VIEW_OFF,
};

const W: u32 = 640;
const H: u32 = 360;
const FLOOR: u64 = 0xDB_0001;
const BOX: u64 = 0xDB_0002;
const SHELF: u64 = 0xDB_0003;
/// The lamps, 1.5 m up either side of the box; lamp 0 is asked for first.
const LAMPS: [[f32; 3]; 2] = [[-2.5, 1.5, 0.0], [2.5, 1.5, 0.0]];
const RANGE: f32 = 8.0;
/// The camera, straight above the origin, and its vertical field of view.
const EYE: f32 = 14.0;
const FOVY: f32 = 60.0;
/// What the views draw where there is no surface (`DEBUG_SKY` in the shader).
const SKY: [u8; 3] = [20, 26, 82];

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if adapter.get_info().device_type == gpu::DeviceType::Cpu {
        eprintln!("skip: a CPU adapter");
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: adapter.features(),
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
    if !eng.renderer.set_local_light_shadows(4, 512) {
        eprintln!("skip: no local-light shadows on this device");
        return None;
    }
    let mut models = ModelManager::new();
    for (handle, size) in [
        (FLOOR, [20.0, 0.1, 20.0]),
        (BOX, [1.0, 1.0, 1.0]),
        (SHELF, [1.2, 0.1, 1.2]),
    ] {
        let mesh = models.gen_mesh_cube(size[0], size[1], size[2]);
        assert!(eng
            .renderer
            .cache_model_data(handle, models.get(mesh).expect("the mesh")));
    }
    Some(eng)
}

/// Draw `frames` frames of the scene; the last one's picture, RGBA.
fn frames(eng: &mut EngineState, frames: usize) -> Vec<u8> {
    let mut shot = None;
    for i in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, EYE, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, FOVY, 0.0);
        r.set_directional_light(0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.05);
        for lamp in LAMPS {
            r.add_point_light_with_shadow(lamp[0], lamp[1], lamp[2], RANGE, 1.0, 0.9, 0.7, 30.0);
        }
        let grey = [0.8, 0.8, 0.8, 1.0];
        r.draw_model_cached(FLOOR, [0.0, -0.05, 0.0], 1.0, grey);
        r.draw_model_cached(BOX, [0.0, 0.5, 0.0], 1.0, grey);
        r.draw_model_cached(SHELF, [LAMPS[0][0], 3.0, 0.0], 1.0, grey);
        r.screenshot_requested = i + 1 == frames;
        eng.end_frame();
        if i + 1 == frames {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    let (w, h, pixels) = shot.expect("no screenshot");
    assert_eq!((w, h), (W, H));
    // BGRA to RGBA
    pixels
        .chunks_exact(4)
        .flat_map(|p| [p[2], p[1], p[0], 255])
        .collect()
}

fn keep(name: &str, rgba: &[u8]) {
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_DEBUG_VIEW") {
        let path = std::path::Path::new(&dir).join(format!("{name}.png"));
        image::save_buffer(&path, rgba, W, H, image::ColorType::Rgba8).unwrap();
    }
}

/// The pixel a point of the floor (y = 0) lands on.
fn pixel(x: f32, z: f32) -> (u32, u32) {
    let half_h = EYE * (FOVY.to_radians() * 0.5).tan();
    let half_w = half_h * W as f32 / H as f32;
    let px = (W as f32 * 0.5 * (1.0 + x / half_w)) as u32;
    let py = (H as f32 * 0.5 * (1.0 + z / half_h)) as u32;
    (px, py)
}

/// Mean grey (0 to 255) of the 7 x 7 pixels around a point of the floor.
fn grey_at(rgba: &[u8], x: f32, z: f32) -> f32 {
    let (cx, cy) = pixel(x, z);
    let mut sum = 0.0;
    for y in cy - 3..=cy + 3 {
        for x in cx - 3..=cx + 3 {
            let p = &rgba[((y * W + x) * 4) as usize..][..3];
            sum += (p[0] as f32 + p[1] as f32 + p[2] as f32) / 3.0;
        }
    }
    sum / 49.0
}

fn rgb_at(rgba: &[u8], px: u32, py: u32) -> [u8; 3] {
    let p = &rgba[((py * W + px) * 4) as usize..][..3];
    [p[0], p[1], p[2]]
}

fn close(a: [u8; 3], b: [u8; 3]) -> bool {
    (0..3).all(|c| a[c].abs_diff(b[c]) <= 6)
}

#[test]
fn the_local_shadow_debug_view_shows_each_lamps_shadow() {
    let Some(mut eng) = engine() else {
        return;
    };
    if std::env::var_os("BLOOM_DEBUG_VIEW").is_none() {
        assert_eq!(
            eng.renderer.debug_view(),
            DebugViewMode::Off,
            "on by default"
        );
    }
    // The cubes are drawn over three frames and fade in over twelve; the rest lets the
    // temporal passes settle for the comparison at the end.
    let picture = frames(&mut eng, 60);
    keep("picture", &picture);

    // On the floor: right of the box, in lamp 0's shadow (and under lamp 1); left of it, in
    // lamp 1's shadow (under lamp 0); and in front of it, where both lamps reach.
    let (right, left, open) = ((3.0, 0.0), (-5.0, 0.0), (0.0, -4.0));
    let mut views = Vec::new();
    for (name, index) in [("all", -1), ("lamp0", 0), ("lamp1", 1)] {
        assert!(eng.renderer.set_debug_view(DEBUG_VIEW_LOCAL_SHADOWS, index));
        let view = frames(&mut eng, 2);
        keep(&format!("local_shadows_{name}"), &view);
        let at = |p: (f32, f32)| grey_at(&view, p.0, p.1);
        eprintln!(
            "local_shadows {name}: right of the box {:.0}, left {:.0}, in front {:.0}",
            at(right),
            at(left),
            at(open)
        );
        // Grey: every pixel's three channels agree, but for the sky's dark blue.
        let coloured = view
            .chunks_exact(4)
            .filter(|p| p[0] != p[1] || p[1] != p[2])
            .filter(|p| !close([p[0], p[1], p[2]], SKY))
            .count();
        assert_eq!(
            coloured, 0,
            "{name}: {coloured} pixels neither grey nor sky"
        );
        views.push((name, at(right), at(left), at(open)));
    }
    let lit = 240.0;
    let dark = 40.0;
    let expect = [
        ("all", false, false),
        ("lamp0", false, true),
        ("lamp1", true, false),
    ];
    let mut wrong = Vec::new();
    for ((name, right, left, open), (_, right_lit, left_lit)) in views.iter().zip(expect) {
        for (place, value, want_lit) in [
            ("right of the box", *right, right_lit),
            ("left of the box", *left, left_lit),
            ("in front of the box", *open, true),
        ] {
            if (want_lit && value < lit) || (!want_lit && value > dark) {
                wrong.push(format!(
                    "{name}: {place} reads {value:.0}, expected {}",
                    if want_lit { "lit" } else { "shadow" }
                ));
            }
        }
    }

    // The faces of lamp 0's cube: the legend's six colours, each covering part of the scene.
    assert!(eng
        .renderer
        .set_debug_view(DEBUG_VIEW_LOCAL_SHADOW_FACES, 0));
    let faces = frames(&mut eng, 2);
    keep("local_shadow_faces_lamp0", &faces);
    // (swatches of 24 pixels from (12, 12))
    let legend: Vec<[u8; 3]> = (0..6).map(|i| rgb_at(&faces, 24 + i * 24, 24)).collect();
    eprintln!("legend {legend:?}");
    for i in 0..6 {
        for j in 0..i {
            if close(legend[i], legend[j]) {
                wrong.push(format!("legend swatches {j} and {i} are one colour"));
            }
        }
    }
    let mut counts = [0usize; 6];
    for py in 0..H {
        for px in 0..W {
            if px < 12 + 6 * 24 + 4 && py < 40 {
                continue;
            }
            let rgb = rgb_at(&faces, px, py);
            if let Some(face) = legend.iter().position(|swatch| close(*swatch, rgb)) {
                counts[face] += 1;
            }
        }
    }
    eprintln!("local_shadow_faces lamp 0: pixels per face (+X -X +Y -Y +Z -Z) {counts:?}");
    for (face, count) in counts.iter().enumerate() {
        if *count < 50 {
            wrong.push(format!("face {face} covers {count} pixels"));
        }
    }
    // Right of the box is +X of lamp 0, in front of it -Z.
    for ((x, z), face) in [((3.0, 0.0), 0), ((-2.5, -3.0), 5)] {
        let (px, py) = pixel(x, z);
        if !close(rgb_at(&faces, px, py), legend[face]) {
            wrong.push(format!(
                "the floor at ({x}, {z}) is {:?}, not face {face} {:?}",
                rgb_at(&faces, px, py),
                legend[face]
            ));
        }
    }

    // Off again: the picture as it was, to within what the temporal passes still move a pixel
    // between two settled frames of this scene (2 to 3 of 255, the view never on).
    assert!(eng.renderer.set_debug_view(DEBUG_VIEW_OFF, 0));
    let again = frames(&mut eng, 2);
    let largest = picture
        .iter()
        .zip(&again)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    if largest > 4 {
        wrong.push(format!(
            "with the view off again the picture differs by up to {largest}"
        ));
    }
    assert!(!eng.renderer.set_debug_view(7, 0), "an unknown mode");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
