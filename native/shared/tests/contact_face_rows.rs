//! The irradiance volume's contact term on a face-like surface up close (issue 859): an
//! ellipsoid about a head's size with a thin lid-like ridge across it, 0.78 m from a held
//! camera, lit from above, TAA on, 360 frames. The head "breathes": it moves by a fraction of a
//! millimetre every frame, so its motion vectors are never zero.
//!
//! What the term may not give: lines along screen rows below the ridge; and on the same head
//! without the ridge (smooth and convex: nothing on it can shade itself), any darkening at all,
//! with the light from above at grazing angles. Measured on the term's
//! share of the picture (on over off): the mean of each row over the cheek, against the mean of
//! the rows either side of it. `BLOOM_KEEP_CONTACT=<dir>` saves the pictures.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::ModelManager;
use bloom_shared::renderer::{Renderer, Vertex3D};
use std::sync::Arc;

const W: u32 = 960;
const H: u32 = 540;
const HEAD: u64 = 0xC2_0001;
const WALL: u64 = 0xC2_0002;
/// Semi-axes of the head (x, y, z), and the ridge: its height (radial), its half-width, and
/// its latitude.
const AXES: [f32; 3] = [0.08, 0.11, 0.095];
const RIDGE: (f32, f32, f32) = (0.004, 0.0015, 0.12);
/// Toward the light: above, a little in front.
const ABOVE: [f64; 3] = [0.0, 0.95, 0.3];

/// The ellipsoid's front, lat-long, with the ridge; normals from the grid.
fn head_vertices(n: usize, ridge_height: f32) -> (Vec<Vertex3D>, Vec<u32>) {
    let at = |i: usize, j: usize| -> [f32; 3] {
        let lat = (i as f32 / (n - 1) as f32 - 0.5) * 2.6;
        let lon = (j as f32 / (n - 1) as f32 - 0.5) * 3.0;
        let ridge = ridge_height
            * (-((lat - RIDGE.2) * AXES[1] / RIDGE.1).powi(2)).exp()
            * (1.0 - (lon / 0.6).powi(2)).max(0.0);
        let k = 1.0 + ridge / AXES[2];
        [
            AXES[0] * k * lat.cos() * lon.sin(),
            AXES[1] * k * lat.sin(),
            AXES[2] * k * lat.cos() * lon.cos(),
        ]
    };
    let mut vertices = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let p = at(i, j);
            let (i0, i1) = (i.saturating_sub(1), (i + 1).min(n - 1));
            let (j0, j1) = (j.saturating_sub(1), (j + 1).min(n - 1));
            let (a, b, c, d) = (at(i1, j), at(i0, j), at(i, j1), at(i, j0));
            let du = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];
            let dv = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            let mut nrm = [
                du[1] * dv[2] - du[2] * dv[1],
                du[2] * dv[0] - du[0] * dv[2],
                du[0] * dv[1] - du[1] * dv[0],
            ];
            let l = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2])
                .sqrt()
                .max(1e-12);
            nrm = nrm.map(|v| v / l);
            if nrm[2] < 0.0 && p[2] > 0.0 {
                nrm = nrm.map(|v| -v);
            }
            vertices.push(Vertex3D {
                position: p,
                normal: nrm,
                color: [1.0; 4],
                uv: [j as f32 / (n - 1) as f32, i as f32 / (n - 1) as f32],
                joints: [0.0; 4],
                weights: [0.0; 4],
                tangent: [0.0; 4],
            });
        }
    }
    let mut indices = Vec::new();
    for i in 0..n - 1 {
        for j in 0..n - 1 {
            let a = (i * n + j) as u32;
            let (b, c, d) = (a + 1, a + n as u32, a + n as u32 + 1);
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    (vertices, indices)
}

fn engine(ridge: bool) -> Option<EngineState> {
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
    eng.renderer.set_render_scale(
        std::env::var("FACE_SCALE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0),
    );
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_manual_exposure(1.0);
    eng.renderer.set_shadows_enabled(true);
    eng.renderer.set_ssao_enabled(true);
    let mut models = ModelManager::new();
    let wall = models.gen_mesh_cube(4.0, 4.0, 0.2);
    assert!(eng
        .renderer
        .cache_model_data(WALL, models.get(wall).expect("a box")));
    // The head: a box's model with the ellipsoid's mesh in place of the box's.
    let boxed = models.gen_mesh_cube(1.0, 1.0, 1.0);
    let mut model = models.get(boxed).expect("a box").clone();
    let mut mesh = (*model.meshes[0]).clone();
    let n = std::env::var("FACE_RES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(400);
    let (vertices, indices) = head_vertices(n, if ridge { RIDGE.0 } else { 0.0 });
    mesh.vertices = vertices.into();
    mesh.indices = indices;
    model.meshes[0] = Arc::new(mesh);
    model.bbox_min = AXES.map(|a| -a * 1.1);
    model.bbox_max = AXES.map(|a| a * 1.1);
    assert!(eng.renderer.cache_model_data(HEAD, &model));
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

fn frame(
    eng: &mut EngineState,
    contact: bool,
    n: u32,
    breathe: bool,
    light: [f64; 3],
    shot: bool,
) -> Option<Vec<u8>> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    assert!(r.set_irradiance_volume(&volume(), contact));
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    // The face's front is at z 0.095: the camera 0.78 m from it.
    r.begin_mode_3d(0.0, 0.0, 0.875, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 30.0, 0.0);
    r.set_directional_light(light[0], light[1], light[2], 200.0, 210.0, 255.0, 0.3);
    r.set_ambient_light(255.0, 255.0, 255.0, 0.3);
    // Breathing: up to 0.6 mm, a period of four seconds.
    let rise = if breathe {
        0.0006 * (n as f32 / 60.0 * std::f32::consts::TAU / 4.0).sin()
    } else {
        0.0
    };
    r.draw_model_cached(WALL, [0.0, 0.0, -0.3], 1.0, [0.3, 0.3, 0.35, 1.0]);
    r.draw_model_cached(HEAD, [0.0, rise, 0.0], 1.0, [0.75, 0.55, 0.45, 1.0]);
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

/// The picture at frame `at`, the term off and on.
fn pictures(name: &str, at: u32, breathe: bool, ridge: bool, light: [f64; 3]) -> [Vec<u8>; 2] {
    let pics = [false, true].map(|contact| {
        let mut eng = engine(ridge).expect("a device");
        for n in 0..at {
            frame(&mut eng, contact, n, breathe, light, false);
        }
        frame(&mut eng, contact, at, breathe, light, true).expect("a picture")
    });
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_CONTACT") {
        for (pic, which) in pics.iter().zip(["off", "on"]) {
            let rgba: Vec<u8> = pic
                .chunks(4)
                .flat_map(|p| [p[2], p[1], p[0], 255])
                .collect();
            image::save_buffer(
                std::path::Path::new(&dir).join(format!("face_{name}_{which}.png")),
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

/// The largest line along a row: a row's mean on/off ratio over `cols` against the mean of
/// the rows either side, over `rows`.
fn row_lines(pics: &[Vec<u8>; 2], cols: (u32, u32), rows: (u32, u32)) -> f64 {
    let mean = |y: u32| {
        (cols.0..cols.1)
            .map(|x| luminance(&pics[1], x, y) / luminance(&pics[0], x, y).max(1e-6))
            .sum::<f64>()
            / (cols.1 - cols.0) as f64
    };
    let means: Vec<f64> = (rows.0..rows.1).map(mean).collect();
    means
        .windows(3)
        .map(|w| (w[1] - 0.5 * (w[0] + w[2])).abs())
        .fold(0.0, f64::max)
}

#[test]
fn a_breathing_face_up_close_shows_no_rows() {
    if engine(true).is_none() {
        return;
    }
    // The ridge crosses the middle a little above it; the cheeks below it, either side.
    let cols = (380, 580);
    let rows = (200, 330);
    let mut worst = 0f64;
    for (name, at, breathe) in [
        ("first", 2, true),
        ("still", 360, false),
        ("breathing", 360, true),
    ] {
        let pics = pictures(name, at, breathe, true, ABOVE);
        let lines = row_lines(&pics, cols, rows);
        eprintln!("{name}: largest row line {lines:.4}");
        if at > 2 {
            worst = worst.max(lines);
        }
    }
    assert!(worst < 0.01, "lines along rows on the face: {worst:.4}");
}

/// Face pixels (inside 75 % of the head's outline) the term darkens by more than 3 %, and the
/// darkest share.
fn darkened(pics: &[Vec<u8>; 2]) -> (f64, f64) {
    let (cx, cy) = (W as f64 / 2.0, H as f64 / 2.0);
    // The head's outline: 0.08 by 0.11 m about 0.875 m away under a 30 degree field.
    let half_h = H as f64 / 2.0 / (0.875 * (15f64).to_radians().tan());
    let k: f64 = std::env::var("FACE_MASK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.75);
    let (rx, ry) = (0.08 * half_h * k, 0.11 * half_h * k);
    let (mut dark, mut n, mut least) = (0usize, 0usize, 1f64);
    for y in 0..H {
        for x in 0..W {
            let (dx, dy) = ((x as f64 - cx) / rx, (y as f64 - cy) / ry);
            if dx * dx + dy * dy > 1.0 {
                continue;
            }
            let r = luminance(&pics[1], x, y) / luminance(&pics[0], x, y).max(1e-6);
            n += 1;
            least = least.min(r);
            if r < 0.97 {
                dark += 1;
            }
        }
    }
    (dark as f64 / n as f64, least)
}

#[test]
fn a_smooth_face_up_close_takes_no_contact_shadow() {
    if engine(false).is_none() {
        return;
    }
    let mut worst = 0f64;
    for (name, light) in [
        ("over", [0.0, 0.97, 0.25]),
        ("behind", [0.0, 0.9, -0.4]),
        ("side", [0.4, 0.85, 0.3]),
        ("grazing", [0.0, 0.5, -0.86]),
        ("low side", [0.8, 0.5, -0.3]),
    ] {
        let pics = pictures(&format!("smooth_{name}"), 120, true, false, light);
        let (share, least) = darkened(&pics);
        eprintln!("smooth, light {name}: {share:.4} of the face darkened, darkest {least:.3}");
        worst = worst.max(share);
    }
    assert!(
        worst < 0.002,
        "a smooth face shades itself: {worst:.4} of it darkened"
    );
}
