//! Glossy metal folds isolate the environment lobe. The constant sky exposes
//! banding, while a gradient makes the two faces readable in the PNGs.
use super::{quality_readback::ReadbackKind, Renderer, Vertex3D};
use crate::{engine::EngineState, gpu};
use half::f16;

const W: usize = 512;
const H: usize = 320;
const FOLD: u64 = 783;
const SHADE: u64 = 784;

fn engine(w: u32, h: u32) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        "specular AO: no GPU",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    eprintln!("specular AO on {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: adapter.features() & gpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .unwrap();
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, w, h));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(true);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_sharpen_strength(0.);
    r.set_film_grain(0.);
    r.set_aerial_perspective_strength(0.0);
    r.set_shadows_enabled(false);
    r.load_env_from_hdr(64, 32, &[2.; 64 * 32 * 3]);
    r.set_env_intensity(1.);

    let cube = eng.models.gen_mesh_cube(1., 1., 1.);
    let mesh = (*eng.models.get(cube).unwrap().meshes[0]).clone();
    assert!(r.cache_model_if_static(SHADE, &[mesh.clone()]));
    fold(
        &mut eng,
        mesh,
        FOLD,
        [(-4., 0., 0.), (0., 2., 1.35)],
        [0.3, 0.22, 0.16, 1.],
    );
    Some(eng)
}

fn fold(
    eng: &mut EngineState,
    mut mesh: crate::models::MeshData,
    id: u64,
    faces: [(f32, f32, f32); 2],
    color: [f32; 4],
) {
    let mut vertices = Vec::new();
    for (left, right, slope) in faces {
        let c = 1. / (1. + slope * slope).sqrt();
        for (x, y) in [(left, -3.), (right, -3.), (right, 3.), (left, 3.)] {
            vertices.push(Vertex3D {
                position: [x, y, x * slope],
                normal: [-slope * c, 0., c],
                color,
                uv: [0.; 2],
                joints: [0.; 4],
                weights: [0.; 4],
                tangent: [c, 0., slope * c, 1.],
            });
        }
    }
    mesh.vertices = vertices.into();
    mesh.indices = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    mesh.metallic_factor = 1.;
    mesh.roughness_factor = 0.2;
    assert!(eng.renderer.cache_model_if_static(id, &[mesh]));
}

fn draw(eng: &mut EngineState, enabled: bool, blocker: Option<f32>, capture: bool) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.disable_specular_ao = !enabled;
    r.begin_mode_3d(0., 0., 4., 0., 0., 0., 0., 1., 0., 40., 0.);
    // The sun casts a shadow but contributes no radiance to the measurement.
    r.set_directional_light(0., 1., 1., 255., 255., 255., 0.);
    r.set_ambient_light(255., 255., 255., 0.);
    r.draw_model_cached(FOLD, [0.; 3], 1., [1.; 4]);
    if r.shadow_map.enabled {
        r.draw_model_cached(SHADE, [0., 3., 2.], 1., [1.; 4]);
    }
    if let Some(x) = blocker {
        r.draw_model_cached(FOLD, [x, 0., 1.], 0.5, [1.; 4]);
    }
    r.screenshot_requested = capture;
    eng.end_frame();
}

fn shot(eng: &mut EngineState, enabled: bool) -> Vec<u8> {
    draw(eng, enabled, None, true);
    screenshot(&mut eng.renderer)
}

fn screenshot(r: &mut Renderer) -> Vec<u8> {
    let (_, _, mut rgba) = r.screenshot_data.take().unwrap();
    if matches!(
        r.surface_format(),
        gpu::TextureFormat::Bgra8Unorm | gpu::TextureFormat::Bgra8UnormSrgb
    ) {
        for p in rgba.chunks_exact_mut(4) {
            p.swap(0, 2);
        }
    }
    rgba
}

fn read<T: bytemuck::Pod>(r: &Renderer, texture: &gpu::Texture) -> Vec<T> {
    let mut encoder = r.device.create_command_encoder(&Default::default());
    let bytes = std::mem::size_of::<T>() as u32;
    let kind = if bytes == 8 {
        ReadbackKind::Hdr
    } else {
        ReadbackKind::Rgba8
    };
    let read = r.record_quality_texture(
        &mut encoder,
        texture,
        "specular AO",
        kind,
        gpu::TextureAspect::All,
        bytes,
    );
    r.queue.submit([encoder.finish()]);
    let slice = read.buffer.slice(..);
    slice.map_async(gpu::MapMode::Read, |result| result.unwrap());
    let _ = r.device.poll(gpu::PollType::wait_indefinitely());
    assert_eq!(read.padded_bytes_per_row, read.width * bytes);
    let out = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
    read.buffer.unmap();
    out
}

fn hdr(r: &Renderer) -> Vec<[u16; 4]> {
    read(r, &r.hdr_rt_texture)
}
fn red(p: [u16; 4]) -> f32 {
    f16::from_bits(p[0]).to_f32()
}

fn bilinear(ao: &[[u8; 4]], x: usize, y: usize, k: usize) -> f32 {
    let at = |x: usize, y: usize| ao[(y / 2) * (W / 2) + x / 2][k] as f32;
    let (i, j) = (x + 2 * (x % 2) - 1, y + 2 * (y % 2) - 1);
    (9. * at(x, y) + 3. * at(i, y) + 3. * at(x, j) + at(i, j)) / (16. * 255.)
}

// Only these measurements need to copy the filtered AO and albedo to the CPU.
// Install readable targets before the first draw and rebind the panorama to them.
fn enable_readback(r: &mut Renderer) {
    let readable = |target: &gpu::Texture| {
        let texture = r.device.create_texture(&gpu::TextureDescriptor {
            label: Some("specular AO readback"),
            size: target.size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: target.format(),
            usage: gpu::TextureUsages::RENDER_ATTACHMENT
                | gpu::TextureUsages::TEXTURE_BINDING
                | gpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        (texture, view)
    };
    (r.albedo_rt_texture, r.albedo_rt_view) = readable(&r.albedo_rt_texture);
    (r.ssao_blur_rt_texture, r.ssao_blur_rt_view) = readable(&r.ssao_blur_rt_texture);
    r.swap_lighting_bg_to_panorama();
}

fn check_fold(eng: &mut EngineState, shadows: bool) {
    eng.renderer.set_shadows_enabled(shadows);
    eng.renderer.reset_temporal_history();
    for _ in 0..8 {
        draw(eng, false, None, false);
    }
    let before = shot(eng, false);
    let base = hdr(&eng.renderer);
    let ao = read::<[u8; 4]>(&eng.renderer, &eng.renderer.ssao_blur_rt_texture);
    let after = shot(eng, true);
    let shaded = hdr(&eng.renderer);
    let albedo = read::<[u8; 4]>(&eng.renderer, &eng.renderer.albedo_rt_texture);
    let mut lit = 0;
    let mut dark = 0;
    let mut drop = 0i32;
    let mut worst = 0_f32;
    for y in 40..H - 40 {
        for x in W / 2 - 9..W / 2 - 3 {
            let i = y * W + x;
            let a = bilinear(&ao, x, y, 0);
            let g = bilinear(&ao, x, y, 1);
            let w = albedo[i][3] as f32 / 255.;
            let f = 2. * (20_f32.to_radians()).tan() / H as f32;
            let dx = (x as f32 + 0.5 - W as f32 / 2.) * f;
            let dy = (y as f32 + 0.5 - H as f32 / 2.) * f;
            let ndv = 1. / (1. + dx * dx + dy * dy).sqrt();
            let so = ((ndv + a).powf(2_f32.powf(-4.2)) - 1. + a).clamp(0., 1.);
            let expected = (so / (1. + w * (a * g - 1.)).max(0.001)).clamp(so, 1.);
            assert!(red(base[i]) > 0.);
            let actual = red(shaded[i]) / red(base[i]);
            worst = worst.max((actual - expected).abs());
            if a < 0.92 && w < 0.01 {
                lit += 1;
                drop += before[i * 4] as i32 - after[i * 4] as i32;
            }
            if a < 0.92 && w > 0.99 {
                dark += 1;
            }
        }
        for x in 60..140 {
            let i = (y * W + x) * 4;
            for k in 0..3 {
                assert!(before[i + k].abs_diff(after[i + k]) <= 1);
            }
        }
    }
    eprintln!("shadows {shadows}: lit {lit} dark {dark} total drop {drop} worst error {worst}");
    assert!(lit > 100 && drop > lit * 2 && worst < 0.012);
    assert!(!shadows || dark > 100);
}

#[test]
fn glossy_crease() {
    let Some(mut eng) = engine(W as u32, H as u32) else {
        return;
    };
    enable_readback(&mut eng.renderer);
    check_fold(&mut eng, false);
    check_fold(&mut eng, true);
}

#[test]
fn ssao_off_is_identical_and_history_restarts() {
    let Some(mut eng) = engine(W as u32, H as u32) else {
        return;
    };
    let e = &mut eng;
    e.renderer.set_ssao_enabled(false);
    for ssr in [false, true] {
        e.renderer.set_ssr_enabled(ssr);
        draw(e, false, None, false);
        let before = shot(e, false);
        let after = shot(e, true);
        assert!(before == after, "SSAO off, SSR {ssr}");
        if !ssr {
            // Compare across GPUs with the golden tolerance, and exactly on this GPU above.
            let expected = image::open(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/golden/specocc_ssao_off.png"),
            )
            .unwrap()
            .into_rgba8();
            assert_eq!(expected.dimensions(), (W as u32, H as u32));
            let deltas = after
                .iter()
                .zip(expected.as_raw())
                .map(|(&a, &b)| a.abs_diff(b));
            let outliers = deltas.clone().filter(|&d| d > 32).count();
            let total: usize = deltas.map(usize::from).sum();
            assert!(
                total <= 2 * after.len() && outliers <= after.len() / 100,
                "SSAO-off difference {total}, {outliers} outliers"
            );
        }
    }
    e.renderer.set_ssr_enabled(false);
    e.renderer.set_ssao_enabled(true);
    draw(e, true, None, false);
    let neutral = hdr(&e.renderer);
    draw(e, true, None, false);
    assert!(neutral != hdr(&e.renderer));
    e.renderer.reset_temporal_history();
    draw(e, true, None, false);
    assert!(neutral == hdr(&e.renderer), "camera cut retained AO");
    e.renderer.set_render_scale(0.75);
    draw(e, true, None, false);
    let resized = hdr(&e.renderer);
    draw(e, false, None, false);
    assert!(resized == hdr(&e.renderer), "scale change retained AO");
    e.renderer.set_taa_enabled(true);
    draw(e, true, None, false);
    assert_eq!(e.renderer.lighting_uniforms.specular_history[2], 0.);
    draw(e, true, None, false);
    assert_eq!(e.renderer.lighting_uniforms.specular_history[2], 1.);
    e.renderer.taa_history_valid = false;
    draw(e, true, None, false);
    assert_eq!(e.renderer.lighting_uniforms.specular_history[2], 0.);
}

#[test]
#[ignore = "1080p GPU timing"]
fn cost() {
    let Some(mut eng) = engine(1920, 1080) else {
        return;
    };
    assert!(eng.profiler.has_gpu());
    let mut samples = [[Vec::new(), Vec::new()], [Vec::new(), Vec::new()]];
    for i in 0..144 {
        let mode = i % 2;
        eng.profiler.set_enabled(false);
        eng.profiler.set_enabled(true);
        draw(&mut eng, mode == 1, None, false);
        if i < 24 {
            continue;
        }
        let pass = eng
            .profiler
            .snapshot()
            .into_iter()
            .find(|row| row.0 == "main_hdr_pass")
            .unwrap()
            .2
            .unwrap();
        samples[mode][0].push(pass);
        samples[mode][1].push(eng.profiler.avg_frame_gpu_us());
    }
    let mut deltas: Vec<_> = samples[1][0]
        .iter()
        .zip(&samples[0][0])
        .map(|(on, off)| on - off)
        .collect();
    deltas.sort_by(f64::total_cmp);
    eprintln!(
        "paired main_hdr_pass GPU us median {:.2} middle half {:.2}..{:.2}",
        (deltas[29] + deltas[30]) / 2.,
        (deltas[14] + deltas[15]) / 2.,
        (deltas[44] + deltas[45]) / 2.
    );
    for (mode, rows) in samples.iter_mut().enumerate() {
        for (label, row) in ["main_hdr_pass", "frame"].into_iter().zip(rows) {
            row.sort_by(f64::total_cmp);
            eprintln!(
                "{mode} {label} GPU us median {:.2} middle half {:.2}..{:.2}",
                (row[29] + row[30]) / 2.,
                (row[14] + row[15]) / 2.,
                (row[44] + row[45]) / 2.
            );
        }
    }
}

#[test]
fn newly_revealed_fold_rejects_the_nearer_fold() {
    let Some(mut eng) = engine(W as u32, H as u32) else {
        return;
    };
    enable_readback(&mut eng.renderer);
    for ssgi in [false, true] {
        eng.renderer.set_ssgi_enabled(ssgi);
        eng.renderer.reset_temporal_history();
        check_revealed_fold(&mut eng);
    }
}

fn check_revealed_fold(eng: &mut EngineState) {
    draw(eng, false, None, false);
    let bare = hdr(&eng.renderer);
    for x in [-0.3, -0.1, 0., 0., 0., 0.] {
        draw(eng, true, Some(x), false);
    }
    let old = read::<[u8; 4]>(&eng.renderer, &eng.renderer.ssao_blur_rt_texture);
    draw(eng, true, Some(-4.), false);
    let revealed = hdr(&eng.renderer);
    draw(eng, true, None, false);
    let settled = hdr(&eng.renderer);
    let mut checked = 0;
    for y in 90..H - 90 {
        for x in W / 2 - 9..W / 2 - 3 {
            let i = y * W + x;
            if bilinear(&old, x, y, 0) < 0.92 && red(settled[i]) < 0.96 * red(bare[i]) {
                assert_eq!(revealed[i], bare[i]);
                checked += 1;
            }
        }
    }
    assert!(checked > 100, "{checked} occluded pixels");
}

#[test]
fn ssr_misses_use_current_ao() {
    let Some(mut eng) = engine(W as u32, H as u32) else {
        return;
    };
    eng.renderer.set_ssr_enabled(true);
    eng.renderer.set_ssr_strength(1.);
    for shadows in [false, true] {
        eng.renderer.set_shadows_enabled(shadows);
        check_misses(&mut eng);
    }
}

fn check_misses(eng: &mut EngineState) {
    let mut images = Vec::new();
    let mut rays = Vec::new();
    for enabled in [false, true] {
        eng.renderer.reset_temporal_history();
        // The first frame has no forward history. Any difference must come from SSR.
        images.push(shot(eng, enabled));
        rays.push(read::<[u16; 4]>(
            &eng.renderer,
            &eng.renderer.ssr_rt_texture,
        ));
    }
    let mut misses = 0;
    let mut drop = 0;
    for y in 40..H - 40 {
        for x in W / 2 - 10..W / 2 - 2 {
            let i = y * W + x;
            drop += images[0][i * 4] as i32 - images[1][i * 4] as i32;
            let ray = (y / 4) * (W / 4) + x / 4;
            if rays[0][ray][3] == 0 && red(rays[1][ray]) < red(rays[0][ray]) * 0.96 {
                misses += 1;
            }
        }
        for x in 60..140 {
            let i = (y * W + x) * 4;
            for k in 0..3 {
                assert!(images[0][i + k].abs_diff(images[1][i + k]) <= 1);
            }
        }
    }
    assert!(
        misses > 100 && drop > 1000,
        "misses {misses}, total drop {drop}"
    );
}

// Average vertically to isolate coherent bands, then remove the local trend
// with a 17-column box. Stay outside both the 5% horizon search and blur.
fn stripes(image: &[u8]) -> (f32, f32, f32) {
    let columns: Vec<f32> = (0..W)
        .map(|x| {
            (40..H - 40)
                .map(|y| {
                    let i = (y * W + x) * 4;
                    0.2126 * image[i] as f32
                        + 0.7152 * image[i + 1] as f32
                        + 0.0722 * image[i + 2] as f32
                })
                .sum::<f32>()
                / (H - 80) as f32
        })
        .collect();
    let mut peak = 0_f32;
    let mut energy = 0.;
    let mut mean = 0.;
    for x in 304..464 {
        let residual = columns[x] - columns[x - 8..=x + 8].iter().sum::<f32>() / 17.;
        peak = peak.max(residual.abs());
        energy += residual * residual;
        mean += columns[x];
    }
    (peak, (energy / 160.).sqrt(), mean / 160.)
}

#[test]
fn inclined_face_stripes() {
    let Some(mut eng) = engine(W as u32, H as u32) else {
        return;
    };
    let mut peaks = [0.; 2];
    let mut means = [0.; 2];
    for enabled in [false, true] {
        eng.renderer.reset_temporal_history();
        for frame in 1..=64 {
            if frame == 10 || frame == 64 {
                let image = shot(&mut eng, enabled);
                let (peak, rms, mean) = stripes(&image);
                eprintln!("specular AO {enabled} frame {frame}: peak {peak:.4}, RMS {rms:.4}, mean {mean:.4}");
                peaks[enabled as usize] = peak;
                means[enabled as usize] = mean;
            } else {
                draw(&mut eng, enabled, None, false);
            }
        }
    }
    // A perfectly smooth but falsely occluded plane must also fail.
    assert!((means[1] - means[0]).abs() <= 1., "face means {means:?}");
    assert!(peaks[1] <= peaks[0] + 1., "stripe peaks {peaks:?}");
}

#[test]
#[ignore = "write 720p specular AO comparisons to target/specocc"]
fn render_groove() {
    use image::{imageops, RgbaImage};
    const GROOVE: u64 = 785;
    let Some(mut eng) = engine(1280, 720) else {
        return;
    };
    let cube = eng.models.gen_mesh_cube(1., 1., 1.);
    let mesh = (*eng.models.get(cube).unwrap().meshes[0]).clone();
    fold(
        &mut eng,
        mesh,
        GROOVE,
        [(-1.36, 0., -0.8), (0., 1.3, 1.05)],
        [0.09, 0.09, 0.095, 1.],
    );

    // A warm horizon in the east, blue sky overhead and darker ground.
    let mut sky = Vec::new();
    for y in 0..128 {
        let theta = std::f32::consts::PI * (y as f32 + 0.5) / 128.;
        let elevation = theta.cos();
        let daylight = (0.5 + elevation * 6.).clamp(0., 1.);
        for x in 0..256 {
            let east = theta.sin() * (std::f32::consts::TAU * (x as f32 + 0.5) / 256.).cos();
            let warm = (-50. * (elevation - 0.06).powi(2)).exp() * (1. + east);
            sky.extend([
                0.06 + 0.9 * daylight + 8. * warm,
                0.09 + 2.4 * daylight + 3.2 * warm,
                0.15 + 5.5 * daylight + 0.8 * warm,
            ]);
        }
    }
    eng.renderer.load_env_from_hdr(256, 128, &sky);
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/specocc");
    std::fs::create_dir_all(&dir).unwrap();
    for (suffix, intensity) in [("", 0.), ("-sun", 2.)] {
        let mut strip = RgbaImage::new(1280, 720);
        for (index, name) in ["before", "after"].into_iter().enumerate() {
            eng.renderer.reset_temporal_history();
            for frame in 1..=64 {
                eng.begin_frame();
                let r = &mut eng.renderer;
                r.disable_specular_ao = index == 0;
                r.begin_mode_3d(0.35, 0.12, 4., 0., 0., 0., -0.3, 1., 0., 40., 0.);
                r.set_directional_light(0.96, 0.14, 0.29, 255., 235., 203., intensity);
                r.set_ambient_light(255., 255., 255., 0.);
                r.draw_model_cached(GROOVE, [0.; 3], 1., [1.; 4]);
                r.screenshot_requested = frame == 64;
                eng.end_frame();
            }
            let image = RgbaImage::from_raw(1280, 720, screenshot(&mut eng.renderer)).unwrap();
            image.save(dir.join(format!("{name}{suffix}.png"))).unwrap();
            let crop = imageops::crop_imm(&image, 560, 270, 160, 180).to_image();
            let zoom = imageops::resize(&crop, 640, 720, imageops::FilterType::Nearest);
            imageops::replace(&mut strip, &zoom, index as i64 * 640, 0);
        }
        strip.save(dir.join(format!("crease{suffix}.png"))).unwrap();
    }
}
