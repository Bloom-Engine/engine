//! The irradiance volume's contact term at close range behind thin occluders (issue 859): a
//! lash-thin bar 1 cm in front of a wall (as a lid's edge stands off the cheek below it), an
//! arm-thick post standing off a wall, and a nose-like block 4 cm out from a cheek-like wall, all
//! 0.78 m from the camera under a light from above, TAA on.
//!
//! The contact march (`shaders/ao.rs`) marched 0.38 m in 12 even steps from every pixel, read the
//! half-resolution depth at each step's exact position and called anything 1.5 to 18 cm in front
//! a hit. Up close a step is tens of texels long, so whether a pixel's march lands on a one-texel
//! lash depends on its row: rows of dark dashes below the lash, and rows left out of the shadow
//! the march threw over a whole wall beside a post (the "bright rows"). What it should give: no
//! rows (few jumps from one row to the next down a column, against the term off), and no shadow
//! far below the lash, but a shadow right under it. Up close the term counts only lids, lashes
//! and creases: the nose's shadow on the cheek is the shadow map's, and the term leaves the cheek
//! beside it alone. And a still picture stays still from frame to frame.
//! `BLOOM_KEEP_CONTACT=<dir>` saves the pictures.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::ModelManager;
use bloom_shared::renderer::Renderer;

const W: u32 = 960;
const H: u32 = 540;
const WALL: u64 = 0xC1_0001;
const LASH: u64 = 0xC1_0002;
const POST: u64 = 0xC1_0003;
const NOSE: u64 = 0xC1_0004;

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
    eng.renderer.set_taa_enabled(true);
    eng.renderer.set_render_scale(1.0);
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_manual_exposure(1.0);
    eng.renderer.set_shadows_enabled(true);
    eng.renderer.set_ssao_enabled(true);
    let mut models = ModelManager::new();
    for (handle, (w, h, d)) in [
        (WALL, (4.0, 4.0, 0.2)),
        (LASH, (0.3, 0.003, 0.003)),
        (POST, (0.08, 0.6, 0.08)),
        (NOSE, (0.03, 0.05, 0.04)),
    ] {
        let mesh = models.gen_mesh_cube(w, h, d);
        assert!(eng
            .renderer
            .cache_model_data(handle, models.get(mesh).expect("a box")));
    }
    Some(eng)
}

/// A uniform volume: the probe blends agree with the term on and off.
fn volume() -> String {
    let mut s = String::from("-10 -10 -10 6.6667 10 6.6667");
    for _ in 0..48 * 4 {
        s.push_str(" 0.5 0 0 0");
    }
    s
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Lash,
    Post,
    Nose,
}

fn frame(eng: &mut EngineState, set: Set, contact: bool, shot: bool) -> Option<Vec<u8>> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    assert!(r.set_irradiance_volume(&volume(), contact));
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    r.begin_mode_3d(0.0, 0.0, 0.78, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
    // Night: a dim moon high in front, and the ambient (the term weighs most where the light
    // is indirect).
    match set {
        Set::Lash => r.set_directional_light(0.0, 0.97, 0.22, 200.0, 210.0, 255.0, 0.3),
        Set::Post => r.set_directional_light(-0.4, 0.9, 0.2, 200.0, 210.0, 255.0, 0.3),
        Set::Nose => r.set_directional_light(-0.5, 0.8, 0.3, 200.0, 210.0, 255.0, 0.3),
    }
    r.set_ambient_light(255.0, 255.0, 255.0, 0.3);
    let tint = [0.7, 0.6, 0.5, 1.0];
    r.draw_model_cached(WALL, [0.0, 0.0, -0.1], 1.0, tint);
    match set {
        Set::Lash => r.draw_model_cached(LASH, [0.0, 0.06, 0.01], 1.0, [0.2, 0.15, 0.1, 1.0]),
        Set::Post => r.draw_model_cached(POST, [0.06, 0.0, 0.14], 1.0, [0.4, 0.3, 0.25, 1.0]),
        Set::Nose => r.draw_model_cached(NOSE, [0.0, 0.0, 0.02], 1.0, [0.7, 0.6, 0.5, 1.0]),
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

fn luminance(pic: &[u8], x: u32, y: u32) -> f64 {
    let i = ((y * W + x) * 4) as usize;
    let lin = |v: u8| {
        let c = v as f64 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    0.0722 * lin(pic[i]) + 0.7152 * lin(pic[i + 1]) + 0.2126 * lin(pic[i + 2])
}

/// Settled pictures: the term off, and on for two frames in a row.
fn pictures(set: Set) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let settle = |eng: &mut EngineState, contact| {
        for _ in 0..40 {
            frame(eng, set, contact, false);
        }
    };
    let mut off = engine().expect("a device");
    settle(&mut off, false);
    let off = frame(&mut off, set, false, true).expect("a picture");
    let mut on = engine().expect("a device");
    settle(&mut on, true);
    let first = frame(&mut on, set, true, true).expect("a picture");
    let second = frame(&mut on, set, true, true).expect("a picture");
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_CONTACT") {
        for (pic, which) in [(&off, "off"), (&first, "on")] {
            let rgba: Vec<u8> = pic
                .chunks(4)
                .flat_map(|p| [p[2], p[1], p[0], 255])
                .collect();
            image::save_buffer(
                std::path::Path::new(&dir).join(format!("rows_{set:?}_{which}.png")),
                &rgba,
                W,
                H,
                image::ColorType::Rgba8,
            )
            .expect("saved");
        }
    }
    (off, first, second)
}

/// Over the wall in `cols` x `rows`: the on/off ratio's jumps of more than 3 % from one row to
/// the next, per column; and its mean.
fn rows_and_mean(off: &[u8], on: &[u8], cols: (u32, u32), rows: (u32, u32)) -> (f64, f64) {
    let ratio = |x, y| luminance(on, x, y) / luminance(off, x, y).max(1e-6);
    let (mut jumps, mut sum, mut n) = (0usize, 0.0, 0usize);
    for x in cols.0..cols.1 {
        for y in rows.0..rows.1 {
            let r = ratio(x, y);
            sum += r;
            n += 1;
            if y + 1 < rows.1 && (ratio(x, y + 1) - r).abs() > 0.03 {
                jumps += 1;
            }
        }
    }
    (jumps as f64 / (cols.1 - cols.0) as f64, sum / n as f64)
}

/// The share of the wall within `radius` of `centre`, outside `clear` (half sizes) about it,
/// that the term darkens by more than 3 %.
fn cheek_darkened(
    off: &[u8],
    on: &[u8],
    centre: (u32, u32),
    clear: (u32, u32),
    radius: u32,
) -> f64 {
    let (mut dark, mut n) = (0usize, 0usize);
    for y in centre.1 - radius..centre.1 + radius {
        for x in centre.0 - radius..centre.0 + radius {
            if x.abs_diff(centre.0) <= clear.0 && y.abs_diff(centre.1) <= clear.1 {
                continue;
            }
            n += 1;
            if luminance(on, x, y) < 0.97 * luminance(off, x, y) {
                dark += 1;
            }
        }
    }
    dark as f64 / n as f64
}

/// Pixels (of all) that moved by more than 3 levels between two still frames.
fn flicker(a: &[u8], b: &[u8]) -> f64 {
    let moved = a
        .chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(p, q)| p.iter().zip(q.iter()).any(|(x, y)| x.abs_diff(*y) > 3))
        .count();
    moved as f64 / (W * H) as f64
}

#[test]
fn a_thin_occluder_up_close_throws_no_rows() {
    if engine().is_none() {
        return;
    }
    // The lash is above the middle (y 0.06 m at 0.78 m: about row 225 of 540, columns 370 to
    // 590); the wall below it, clear of the lash's own picture, and 10 cm below it.
    let (off, on, next) = pictures(Set::Lash);
    let (lash_rows, _) = rows_and_mean(&off, &on, (400, 560), (240, 500));
    let (_, far) = rows_and_mean(&off, &on, (400, 560), (330, 500));
    let (_, under) = rows_and_mean(&off, &on, (400, 560), (229, 236));
    let lash_flicker = flicker(&on, &next);
    // The post stands right of the middle; the wall left of it, where the light comes from the
    // left, and right of it.
    let (off, on, next) = pictures(Set::Post);
    let (post_rows, post_mean) = rows_and_mean(&off, &on, (580, 760), (60, 480));
    let post_flicker = flicker(&on, &next);
    // The nose is in the middle (about 24 by 40 pixels); the cheek around it, clear of it.
    let (off, on, _) = pictures(Set::Nose);
    let cheek = cheek_darkened(&off, &on, (480, 270), (22, 32), 160);
    eprintln!(
        "lash: {lash_rows:.2} row jumps a column, far below {far:.3} of off, flicker {lash_flicker:.4}; \
         post: {post_rows:.2} row jumps a column, mean {post_mean:.3} of off, flicker {post_flicker:.4}; \
         under the lash {under:.3} of off; cheek beside the nose {cheek:.4} darkened"
    );
    assert!(
        under < 0.95,
        "the lash throws no contact shadow under it: {under:.3} of off"
    );
    assert!(
        cheek < 0.002,
        "the nose darkens the cheek through the contact term: {cheek:.4}"
    );
    assert!(
        lash_rows < 1.0,
        "rows of dashes below the lash: {lash_rows:.2} jumps a column"
    );
    assert!(
        post_rows < 1.0,
        "rows beside the post: {post_rows:.2} jumps a column"
    );
    assert!(
        far > 0.97,
        "the lash darkens the wall 10 cm below it: {far:.3} of off"
    );
    assert!(
        lash_flicker < 0.002 && post_flicker < 0.002,
        "a still picture flickers"
    );
}
