//! TAA keeps last frame's reactive footprint as a fraction (issue #889).
//!
//! A blended layer's coverage is a lower bound on the current frame's weight, for this frame and,
//! through the stored footprint, the next. When that footprint was one bit, any coverage above 0.01
//! rejected all history every frame, so a still thin overlay (an eye shell, a tear film, light
//! glass) showed the full render-pixel stair of every edge under it. Stored as a fraction, a still
//! 20% layer rejects 20% of the history each frame and the edge under it stays smooth, while a
//! moving layer still leaves no trail.
//!
//! Smoothness is the step energy between neighbouring rows across a slanted hard edge, over the
//! edge's contrast squared (0.111 is the whole stair); the reference is the same edge settled
//! under TAA with no overlay.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 96;
/// Render pixels per world unit on the board plane (camera at z = 3, 30 degree field of view).
const PX_PER_UNIT: f32 = SIZE as f32 / (2.0 * 0.803_847_6);
const BOARD: u64 = 0x0EAC_8891;
const SHELL: u64 = 0x0EAC_8892;
const FILM: u64 = 0x0EAC_8893;
const GLASS: u64 = 0x0EAC_8894;
const PARTICLE: u64 = 0x0EAC_8896;

fn engine_with(size: u32, timestamps: bool) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if adapter.get_info().device_type == gpu::DeviceType::Cpu {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: if timestamps {
            adapter.features()
        } else {
            gpu::Features::empty()
        },
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, size, size));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    r.set_taa_enabled(true);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_motion_blur_enabled(false);
    r.set_aerial_perspective_strength(0.0);
    r.set_shadows_enabled(false);
    r.set_transparency_composition_mode(0);
    r.load_env_from_hdr(4, 2, &[0.0; 4 * 2 * 3]);
    r.set_env_intensity(0.0);
    Some(eng)
}

/// A quad with a colour (and alpha) per corner.
fn mesh(
    name: &str,
    corners: [[f32; 2]; 4],
    z: f32,
    colors: [[f32; 4]; 4],
    emissive: f32,
    blend: bool,
) -> MeshData {
    let vertices: Vec<Vertex3D> = (0..4)
        .map(|i| Vertex3D {
            position: [corners[i][0], corners[i][1], z],
            normal: [0.0, 0.0, 1.0],
            color: colors[i],
            uv: [0.0; 2],
            joints: [0.0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
        })
        .collect();
    MeshData {
        material_name: Some(name.into()),
        vertices: vertices.into(),
        secondary_tex_coords: None,
        fabric: None,
        indices: vec![0, 1, 2, 0, 2, 3],
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 1.0,
        emissive_factor: [emissive; 3],
        alpha_mode: if blend {
            MaterialAlphaMode::Blend
        } else {
            MaterialAlphaMode::Opaque
        },
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

fn black(alpha: f32) -> [[f32; 4]; 4] {
    [[0.0, 0.0, 0.0, alpha]; 4]
}

/// A bright and a dark half meeting on an edge that leans a tenth of a pixel a row; in front of
/// it a still eye-shell-like layer at alpha 0.2, a tear-film-like one at 0.06, a tall glass pane
/// at 0.3, and a particle whose alpha falls from 0.6 to 0.1 across it.
fn cache_scene(r: &mut Renderer) {
    let bright = mesh(
        "taa889_board_bright",
        [[-1.0, -1.4], [-0.14, -1.4], [0.14, 1.4], [-1.0, 1.4]],
        0.0,
        [[1.0; 4]; 4],
        0.8,
        false,
    );
    let dark = mesh(
        "taa889_board_dark",
        [[-0.14, -1.4], [1.0, -1.4], [1.0, 1.4], [0.14, 1.4]],
        0.0,
        [[1.0; 4]; 4],
        0.08,
        false,
    );
    assert!(r.cache_model_if_static(BOARD, &[bright, dark]));
    let square = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
    assert!(r.cache_model_if_static(
        SHELL,
        &[mesh("taa889_shell", square, 0.02, black(0.2), 0.0, true)]
    ));
    assert!(r.cache_model_if_static(
        FILM,
        &[mesh("taa889_film", square, 0.02, black(0.06), 0.0, true)]
    ));
    let tall = [[-0.45, -1.2], [0.45, -1.2], [0.45, 1.2], [-0.45, 1.2]];
    let glass = [[0.35, 0.5, 0.6, 0.3]; 4];
    assert!(r.cache_model_if_static(GLASS, &[mesh("taa889_glass", tall, 0.05, glass, 0.0, true)]));
    let card = [[-0.2, -0.4], [0.2, -0.4], [0.2, 0.4], [-0.2, 0.4]];
    let falling = [
        [0.0, 0.0, 0.0, 0.6],
        [0.0, 0.0, 0.0, 0.1],
        [0.0, 0.0, 0.0, 0.1],
        [0.0, 0.0, 0.0, 0.6],
    ];
    assert!(r.cache_model_if_static(
        PARTICLE,
        &[mesh("taa889_particle", card, 0.02, falling, 0.0, true)]
    ));
}

type Shot = (u32, u32, Vec<u8>);

/// `frames` frames from a reset history; frame `i` looks from height `cam_y(i)` and draws
/// `overlay` (if any) at `overlay_x(i)`. The last frame's pixels.
fn run(
    eng: &mut EngineState,
    frames: u32,
    cam_y: impl Fn(u32) -> f32,
    overlay: Option<u64>,
    overlay_x: impl Fn(u32) -> f32,
) -> Shot {
    eng.renderer.reset_temporal_history();
    let mut shot = None;
    for i in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        let y = cam_y(i);
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, y, 3.0, 0.0, y, 0.0, 0.0, 1.0, 0.0, 30.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
        r.draw_model_cached(BOARD, [0.0; 3], 1.0, [1.0; 4]);
        if let Some(model) = overlay {
            r.draw_model_cached(model, [overlay_x(i), 0.0, 0.0], 1.0, [1.0; 4]);
        }
        r.screenshot_requested = i + 1 == frames;
        eng.end_frame();
        if i + 1 == frames {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    shot.expect("a screenshot")
}

fn still(eng: &mut EngineState, overlay: Option<u64>) -> Shot {
    run(eng, 60, |_| 0.0, overlay, |_| 0.0)
}

/// A slow pan: a fifth of a render pixel a frame along the edge, for 60 frames.
fn panned(eng: &mut EngineState, overlay: Option<u64>) -> Shot {
    run(eng, 60, |i| i as f32 * 0.2 / PX_PER_UNIT, overlay, |_| 0.0)
}

fn lum(shot: &Shot, x: usize, y: usize) -> f32 {
    let p = &shot.2[(y * shot.0 as usize + x) * 4..][..3];
    (f32::from(p[0]) + f32::from(p[1]) + f32::from(p[2])) / (3.0 * 255.0)
}

/// Row-to-row step energy across the edge, over the edge's contrast squared, per row.
fn step_energy(shot: &Shot) -> f32 {
    let n = shot.1 as usize;
    let (top, bottom) = (n / 2 - 18, n / 2 + 18);
    let (left, right) = (n / 2 - 8, n / 2 + 8);
    let mut energy = 0.0;
    let mut contrast = 0.0;
    for y in top..bottom {
        for x in left..right {
            let d = lum(shot, x, y + 1) - lum(shot, x, y);
            energy += d * d;
        }
        let side = |from: usize| (from..from + 4).map(|x| lum(shot, x, y)).sum::<f32>() / 4.0;
        contrast += side(left - 6) - side(right + 2);
    }
    let rows = (bottom - top) as f32;
    let contrast = contrast / rows;
    assert!(contrast > 0.05, "the edge is missing (contrast {contrast})");
    energy / (contrast * contrast * rows)
}

/// Mean absolute luminance difference over a region.
fn region_error(
    a: &Shot,
    b: &Shot,
    cols: std::ops::Range<usize>,
    rows: std::ops::Range<usize>,
) -> f32 {
    let mut sum = 0.0;
    let mut n = 0;
    for y in rows {
        for x in cols.clone() {
            sum += (lum(a, x, y) - lum(b, x, y)).abs();
            n += 1;
        }
    }
    sum / n as f32
}

/// With `TAA889_SHEET_DIR` set, writes the middle 48 x 48 of each shot, four times enlarged.
fn save_crops(shots: &[(&str, &Shot)]) {
    let Ok(dir) = std::env::var("TAA889_SHEET_DIR") else {
        return;
    };
    let tag = std::env::var("TAA889_TAG").unwrap_or_else(|_| "run".into());
    for (name, shot) in shots {
        let (c, s, k) = (shot.0 as usize / 2, 24usize, 4u32);
        let img = image::RgbImage::from_fn(2 * s as u32 * k, 2 * s as u32 * k, |x, y| {
            let (sx, sy) = (c - s + (x / k) as usize, c - s + (y / k) as usize);
            let p = &shot.2[(sy * shot.0 as usize + sx) * 4..][..3];
            image::Rgb([p[0], p[1], p[2]])
        });
        img.save(format!("{dir}/{tag}_{name}.png"))
            .expect("crop written");
    }
}

#[test]
fn a_still_thin_overlay_rejects_history_in_proportion_to_its_coverage() {
    let Some(mut eng) = engine_with(SIZE, false) else {
        eprintln!("skip: no GPU device");
        return;
    };
    cache_scene(&mut eng.renderer);

    eng.renderer.set_taa_enabled(false);
    let aliased_shot = run(&mut eng, 4, |_| 0.0, None, |_| 0.0);
    let aliased = step_energy(&aliased_shot);
    eng.renderer.set_taa_enabled(true);
    let clean_shot = still(&mut eng, None);
    let clean = step_energy(&clean_shot);
    let shell_shot = still(&mut eng, Some(SHELL));
    let shell = step_energy(&shell_shot);
    assert!(
        eng.renderer
            .quality_runtime_paths_json()
            .contains("\"temporal_reactive\":{\"enabled\":true,\"active\":true"),
        "the blended overlay did not select reactive TAA"
    );
    let film = step_energy(&still(&mut eng, Some(FILM)));
    let pan_clean = step_energy(&panned(&mut eng, None));
    let glass_shot = panned(&mut eng, Some(GLASS));
    let glass = step_energy(&glass_shot);
    save_crops(&[
        ("no_taa", &aliased_shot),
        ("clean", &clean_shot),
        ("shell", &shell_shot),
        ("glass_pan", &glass_shot),
    ]);
    println!(
        "row step energy / contrast^2 per row: no TAA {aliased:.4}; still: no overlay {clean:.4}, \
         shell 0.2 {shell:.4}, film 0.06 {film:.4}; slow pan: no overlay \
         {pan_clean:.4}, glass 0.3 {glass:.4}"
    );
    assert!(
        aliased > 3.0 * clean,
        "the scene must show a stair without TAA ({aliased:.4} vs {clean:.4})"
    );
    // The one-bit footprint gave the whole stair under every still thin layer, and most of it
    // under glass in a slow pan: shell 0.1111, film 0.1111 against 0.0298 without; glass 0.0769
    // against 0.0235. As a fraction: shell 0.0540, film 0.0325, glass 0.0311.
    for (label, value, reference, bound) in [
        ("film 0.06", film, clean, 1.25),
        ("shell 0.2", shell, clean, 2.0),
        ("glass 0.3 in a slow pan", glass, pan_clean, 1.6),
    ] {
        assert!(
            value <= bound * reference,
            "{label}: a thin layer must keep most of the edge's history ({value:.4} against \
             {reference:.4} without it; at most {bound}x)"
        );
    }
}

#[test]
fn a_moving_graded_particle_leaves_no_trail() {
    let Some(mut eng) = engine_with(SIZE, false) else {
        eprintln!("skip: no GPU device");
        return;
    };
    cache_scene(&mut eng.renderer);
    // One render pixel a frame to the right for 40 frames; the reference holds the last position.
    let step = 1.0 / PX_PER_UNIT;
    let start = -0.6;
    let x = |i: u32| start + i as f32 * step;
    let moving = run(&mut eng, 40, |_| 0.0, Some(PARTICLE), x);
    let last = x(39);
    let reference = run(&mut eng, 60, |_| 0.0, Some(PARTICLE), |_| last);
    let clean = still(&mut eng, None);
    let centre = SIZE as f32 / 2.0;
    let trailing = (centre + (last - 0.2) * PX_PER_UNIT).round() as usize;
    let rows = (SIZE as usize / 2 - 18)..(SIZE as usize / 2 + 18);
    let trail = region_error(
        &moving,
        &reference,
        trailing - 12..trailing - 1,
        rows.clone(),
    );
    let inside = region_error(
        &moving,
        &reference,
        trailing + 1..trailing + 20,
        rows.clone(),
    );
    // What the particle did to the trail region where it was a frame earlier (its densest part).
    let darkened = region_error(
        &clean,
        &run(&mut eng, 60, |_| 0.0, Some(PARTICLE), |_| last - 6.0 * step),
        trailing - 12..trailing - 1,
        rows,
    );
    save_crops(&[
        ("particle_moving", &moving),
        ("particle_reference", &reference),
    ]);
    println!(
        "moving particle: mean error in its trail {trail:.4}, over it {inside:.4}; it darkens that \
         trail region by {darkened:.4} where it stands"
    );
    assert!(
        darkened > 0.05,
        "the particle must darken the board ({darkened:.4})"
    );
    assert!(
        trail <= 0.12 * darkened,
        "a moving particle must leave no trail: {trail:.4} left against {darkened:.4} it casts"
    );
    // Measured 0.0024 with the one-bit footprint, 0.0054 as a fraction, against 0.0635.
    assert!(
        inside <= 0.15 * darkened,
        "the moving particle must not smear ({inside:.4} against {darkened:.4})"
    );
}

/// The TAA pass's GPU time with a still 20% layer over a 1920 x 1080 frame, in blocks of 60
/// frames. A measurement: run it alone, by name.
#[test]
#[ignore = "a measurement: run it alone"]
fn measure_the_reactive_taa_pass() {
    let Some(mut eng) = engine_with(1920, true) else {
        eprintln!("skip: no GPU device");
        return;
    };
    eng.renderer.resize(1920, 1080, 1920, 1080);
    cache_scene(&mut eng.renderer);
    let mut times = Vec::new();
    for block in 0..11 {
        eng.profiler.set_enabled(false);
        eng.profiler.set_enabled(true);
        run(&mut eng, 60, |_| 0.0, Some(SHELL), |_| 0.0);
        let rows = eng.profiler.snapshot();
        let taa = rows
            .iter()
            .find_map(|(l, _, g)| (*l == "taa_pass").then_some((*g)?))
            .unwrap_or(0.0)
            / 1000.0;
        if block > 0 {
            times.push(taa);
        }
    }
    times.sort_by(f64::total_cmp);
    println!(
        "taa_pass {:.4} ms GPU (median of 10 blocks; {:.4} to {:.4})",
        times[5], times[0], times[9]
    );
}
