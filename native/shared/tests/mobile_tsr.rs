//! The mobile temporal super resolution (`set_taa_fast` with `set_temporal_upscale`): the fast TAA
//! reconstructing at the output resolution, against the path phones ran before it (the fast TAA
//! at the render resolution, then a Catmull-Rom upscale) and against the full TSR, each at a
//! reduced render scale, all against native rendering with TAA. A field of thin poles and stripes
//! (detail finer than the reduced input's pixels) under a panning, then a still camera.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::Renderer;

const W: u32 = 480;
const H: u32 = 270;

/// The render scales compared: half resolution, or with TSR_ALL_SCALES=1 also 0.67 and 0.75.
fn scales() -> &'static [f32] {
    if std::env::var_os("TSR_ALL_SCALES").is_some() {
        &[0.5, 0.67, 0.75]
    } else {
        &[0.5]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Path {
    /// The fast TAA at the render resolution, then the spatial Catmull-Rom upscale.
    PhoneBefore,
    /// The fast TAA reconstructing at the output resolution.
    Mobile,
    /// The full TSR.
    Full,
}

fn engine(path: Path, scale: f32) -> Option<EngineState> {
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
        required_features: adapter.features(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, W, H));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    r.set_taa_enabled(true);
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_render_scale(scale);
    r.set_upscale_mode(1);
    r.set_taa_fast(path != Path::Full);
    r.set_temporal_upscale(path != Path::PhoneBefore);
    Some(eng)
}

/// One frame: the camera at `x` along the field, looking down it; BGRA.
fn frame(eng: &mut EngineState, x: f32, shot: bool) -> Option<Vec<u8>> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(140.0, 170.0, 210.0, 255.0);
    r.begin_mode_3d(x, 1.6, 6.0, x, 1.2, -10.0, 0.0, 1.0, 0.0, 50.0, 0.0);
    r.set_directional_light(0.4, 0.8, 0.4, 255.0, 250.0, 240.0, 2.0);
    r.set_ambient_light(200.0, 210.0, 230.0, 0.5);
    r.draw_plane(0.0, 0.0, -10.0, 60.0, 60.0, 90.0, 85.0, 75.0, 255.0);
    // thin poles, 3 cm, at 4 to 30 m: a pixel or less across, less in the reduced input
    for row in 0..6 {
        for col in -12..=12 {
            let z = -2.0 - row as f64 * 5.0;
            let x = col as f64 * 0.7 + row as f64 * 0.23;
            r.draw_cube(x, 1.2, z, 0.03, 2.4, 0.03, 30.0, 30.0, 30.0, 255.0);
        }
    }
    // a striped wall far off: bars 6 cm wide, 6 cm apart
    for i in 0..120 {
        let x = -7.2 + i as f64 * 0.12;
        r.draw_cube(x, 1.5, -32.0, 0.06, 3.0, 0.05, 235.0, 235.0, 235.0, 255.0);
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

/// The pan (32 frames, 2 cm a frame) then the still camera (16 frames), after a warm-up.
fn sequence(eng: &mut EngineState) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    for _ in 0..20 {
        frame(eng, 0.0, false);
    }
    let pan = (0..32)
        .map(|i| frame(eng, i as f32 * 0.02, true).unwrap())
        .collect();
    let still = (0..16).map(|_| frame(eng, 0.64, true).unwrap()).collect();
    (pan, still)
}

fn luma(p: &[u8]) -> Vec<f64> {
    p.chunks(4)
        .map(|c| (0.0722 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.2126 * c[2] as f64) / 255.0)
        .collect()
}

fn rmse(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

struct Metrics {
    /// Frame RMSE against native over the pan.
    frame: f64,
    /// RMSE of the frame-to-frame change against native's over the pan.
    motion: f64,
    /// Mean frame-to-frame change over the still frames (shimmer).
    shimmer: f64,
}

fn metrics(native: &(Vec<Vec<u8>>, Vec<Vec<u8>>), got: &(Vec<Vec<u8>>, Vec<Vec<u8>>)) -> Metrics {
    let np: Vec<Vec<f64>> = native.0.iter().map(|p| luma(p)).collect();
    let gp: Vec<Vec<f64>> = got.0.iter().map(|p| luma(p)).collect();
    let frame = np.iter().zip(&gp).map(|(a, b)| rmse(a, b)).sum::<f64>() / np.len() as f64;
    let diff = |v: &[Vec<f64>], i: usize| -> Vec<f64> {
        v[i].iter().zip(&v[i - 1]).map(|(a, b)| a - b).collect()
    };
    let motion = (1..np.len())
        .map(|i| rmse(&diff(&np, i), &diff(&gp, i)))
        .sum::<f64>()
        / (np.len() - 1) as f64;
    let gs: Vec<Vec<f64>> = got.1.iter().map(|p| luma(p)).collect();
    let shimmer = (1..gs.len())
        .map(|i| {
            gs[i]
                .iter()
                .zip(&gs[i - 1])
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                / gs[i].len() as f64
        })
        .sum::<f64>()
        / (gs.len() - 1) as f64;
    Metrics {
        frame,
        motion,
        shimmer,
    }
}

/// The TAA pass's GPU time, ms: the profiler's average over 60 still frames.
fn taa_ms(eng: &mut EngineState) -> Option<f64> {
    eng.profiler.set_enabled(true);
    eng.profiler.set_serial_passes(Some(true));
    for _ in 0..60 {
        frame(eng, 0.64, false);
    }
    let ms = eng
        .profiler
        .snapshot()
        .into_iter()
        .find(|(label, _, _)| *label == "taa_pass")
        .and_then(|(_, _, gpu)| gpu)
        .map(|us| us / 1000.0);
    eng.profiler.set_enabled(false);
    ms
}

#[test]
fn the_mobile_tsr_beats_the_old_phone_path() {
    let Some(mut native_eng) = engine(Path::Full, 1.0) else {
        return;
    };
    let native = sequence(&mut native_eng);
    if let Some(dir) = std::env::var_os("BLOOM_KEEP_TSR") {
        let p = native.1.last().unwrap();
        let rgba: Vec<u8> = p.chunks(4).flat_map(|c| [c[2], c[1], c[0], 255]).collect();
        image::save_buffer(
            std::path::Path::new(&dir).join("tsr_native.png"),
            &rgba,
            W,
            H,
            image::ColorType::Rgba8,
        )
        .unwrap();
    }
    let native_shimmer = metrics(&native, &native).shimmer;
    eprintln!("native: shimmer {native_shimmer:.5}");
    let mut worse = Vec::new();
    for &scale in scales() {
        let mut row = Vec::new();
        for path in [Path::PhoneBefore, Path::Mobile, Path::Full] {
            let mut eng = engine(path, scale).unwrap();
            let got = sequence(&mut eng);
            if let Some(dir) = std::env::var_os("BLOOM_KEEP_TSR") {
                let p = got.1.last().unwrap();
                let rgba: Vec<u8> = p.chunks(4).flat_map(|c| [c[2], c[1], c[0], 255]).collect();
                let name = format!("tsr_{scale:.2}_{path:?}.png");
                image::save_buffer(
                    std::path::Path::new(&dir).join(name),
                    &rgba,
                    W,
                    H,
                    image::ColorType::Rgba8,
                )
                .unwrap();
            }
            let m = metrics(&native, &got);
            let ms = taa_ms(&mut eng);
            eprintln!(
                "scale {scale:.2} {path:?}: frame {:.5}, motion {:.5}, shimmer {:.5}, taa {}",
                m.frame,
                m.motion,
                m.shimmer,
                ms.map_or("-".into(), |v| format!("{v:.3} ms"))
            );
            row.push(m);
        }
        let (before, mobile) = (&row[0], &row[1]);
        // At half resolution (the weakest devices' scale): a closer picture and no more shimmer.
        // (Above it the full TSR is the closer one; the motion metric favours the softest
        // output at every scale and is printed, not asserted.)
        if scale < 0.6 && (mobile.frame > before.frame || mobile.shimmer > before.shimmer * 1.1) {
            worse.push(format!(
                "at {scale}: the mobile TSR (frame {:.5}, shimmer {:.5}) is not better than the old phone path ({:.5}, {:.5})",
                mobile.frame, mobile.shimmer, before.frame, before.shimmer
            ));
        }
    }
    assert!(worse.is_empty(), "{}", worse.join("\n"));
}

/// A cube with a fine checker texture (two-texel checks, as the textured native-match golden)
/// moving and turning before a still camera, then standing still: the content the full TSR was
/// qualified on. Its node, made on `eng`.
fn textured_setup(eng: &mut EngineState) -> f64 {
    let mut texels = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64 {
        for x in 0..64 {
            let bright = ((x / 2) + (y / 2)) & 1 == 0;
            texels.extend_from_slice(if bright {
                &[245, 218, 32, 255]
            } else {
                &[18, 42, 230, 255]
            });
        }
    }
    let texture = eng.renderer.register_texture_no_mips(64, 64, &texels);
    let mut models = bloom_shared::models::ModelManager::new();
    let cube = models.gen_mesh_cube(1.0, 1.0, 1.0);
    let mesh = &models.get(cube).expect("a cube").meshes[0];
    let node = eng.scene.create_node();
    eng.scene
        .update_geometry(node, mesh.vertices.to_vertices(), mesh.indices.clone());
    eng.scene.set_material_pbr(node, 0.12, 0.38);
    eng.scene.set_material_color(node, 1.0, 1.0, 1.0, 1.0);
    eng.scene.set_material_texture(node, texture);
    node
}

fn textured_frame(eng: &mut EngineState, node: f64, t: f32, shot: bool) -> Option<Vec<u8>> {
    let (x, turn) = (-1.6 + 3.2 * t, -0.55 + 1.25 * t);
    let (s, c) = (turn.sin(), turn.cos());
    eng.scene.set_transform(
        node,
        [
            [c, 0.0, -s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [s, 0.0, c, 0.0],
            [x, 0.9, 0.0, 1.0],
        ],
    );
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(7.0, 10.0, 20.0, 255.0);
    r.begin_mode_3d(0.0, 2.4, 7.0, 0.0, 0.9, 0.0, 0.0, 1.0, 0.0, 48.0, 0.0);
    r.set_directional_light(0.4, 1.0, 0.25, 255.0, 242.0, 210.0, 2.2);
    r.set_ambient_light(200.0, 210.0, 230.0, 0.4);
    r.draw_cube(0.0, 1.2, -2.0, 6.0, 3.4, 0.3, 28.0, 155.0, 225.0, 255.0);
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

fn textured_sequence(eng: &mut EngineState) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let node = textured_setup(eng);
    for _ in 0..20 {
        textured_frame(eng, node, 0.0, false);
    }
    let moving = (0..32)
        .map(|i| textured_frame(eng, node, i as f32 / 31.0, true).unwrap())
        .collect();
    let still = (0..16)
        .map(|_| textured_frame(eng, node, 1.0, true).unwrap())
        .collect();
    (moving, still)
}

#[test]
fn the_mobile_tsr_on_a_moving_textured_cube() {
    let Some(mut native_eng) = engine(Path::Full, 1.0) else {
        return;
    };
    let native = textured_sequence(&mut native_eng);
    eprintln!(
        "textured native: shimmer {:.5}",
        metrics(&native, &native).shimmer
    );
    let mut worse = Vec::new();
    for &scale in scales() {
        let mut row = Vec::new();
        for path in [Path::PhoneBefore, Path::Mobile, Path::Full] {
            let mut eng = engine(path, scale).unwrap();
            let got = textured_sequence(&mut eng);
            let m = metrics(&native, &got);
            eprintln!(
                "textured scale {scale:.2} {path:?}: frame {:.5}, motion {:.5}, shimmer {:.5}",
                m.frame, m.motion, m.shimmer
            );
            if let Some(dir) = std::env::var_os("BLOOM_KEEP_TSR") {
                let p = got.1.last().unwrap();
                let rgba: Vec<u8> = p.chunks(4).flat_map(|c| [c[2], c[1], c[0], 255]).collect();
                let name = format!("tex_{scale:.2}_{path:?}.png");
                image::save_buffer(
                    std::path::Path::new(&dir).join(name),
                    &rgba,
                    W,
                    H,
                    image::ColorType::Rgba8,
                )
                .unwrap();
            }
            row.push(m);
        }
        let (before, mobile) = (&row[0], &row[1]);
        // At half resolution (the weakest devices' scale): a closer picture and no more shimmer.
        // (Above it the full TSR is the closer one; the motion metric favours the softest
        // output at every scale and is printed, not asserted.)
        if scale < 0.6 && (mobile.frame > before.frame || mobile.shimmer > before.shimmer * 1.1) {
            worse.push(format!(
                "at {scale}: the mobile TSR (frame {:.5}, shimmer {:.5}) is not better than the old phone path ({:.5}, {:.5})",
                mobile.frame, mobile.shimmer, before.frame, before.shimmer
            ));
        }
    }
    assert!(worse.is_empty(), "{}", worse.join("\n"));
}
