//! Hair lit along its strands (`set_strand_light`) against the same hair lit per pixel.
//!
//! Every ribbon has a colour of its own that changes along it, so a sample read from another
//! strand, or from another place on the right one, is a wrong colour in the picture.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

const SIZE: u32 = 256;
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
const HAIR: u64 = 0x4A12_0001;
const RIBBONS: u32 = 24;
const STEPS: u32 = 9;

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
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    r.set_env_intensity(0.0);
    r.set_aerial_perspective_strength(0.0);
    r.set_shadows_enabled(false);
    Some(eng)
}

/// Ribbons side by side, 10 cm long and bent towards the eye in the middle. Every third is wound
/// the other way round, so it shows its back, and every second twists by half a turn in its last two
/// steps, as hair does at its tips: there one triangle of a step shows its front and the other
/// its back. `unseen` more ribbons come first in the mesh, a metre above the picture.
fn cache_hair(eng: &mut EngineState, unseen: u32) {
    let (mut vertices, mut indices) = (Vec::<Vertex3D>::new(), Vec::<u32>::new());
    for index in 0..unseen + RIBBONS {
        let (ribbon, above) = match index.checked_sub(unseen) {
            Some(ribbon) => (ribbon, 0.0),
            None => (index % RIBBONS, 1.0),
        };
        let base = vertices.len() as u32;
        let x = (ribbon as f32 - (RIBBONS - 1) as f32 * 0.5) * 0.004;
        let hue = ribbon as f32 * 2.399;
        for step in 0..STEPS {
            let v = step as f32 / (STEPS - 1) as f32;
            let bend = (v - 0.5) * 2.0;
            let past = (step as f32 - (STEPS - 3) as f32).max(0.0) / 2.0;
            let twist = if ribbon % 2 == 1 { past } else { 0.0 } * std::f32::consts::PI;
            for side in 0..2 {
                vertices.push(Vertex3D {
                    position: [
                        x + (side as f32 - 0.5) * 0.0038 * twist.cos(),
                        above + 0.05 - 0.1 * v,
                        0.02 * (1.0 - bend * bend) + (side as f32 - 0.5) * 0.0038 * twist.sin(),
                    ],
                    // 17 degrees either way across, as a ribbon standing for a round lock has
                    normal: [(side as f32 - 0.5) * 0.6, -0.6 * bend, 0.8],
                    color: [
                        0.4 + 0.35 * hue.sin() * (1.0 - v),
                        0.4 + 0.35 * (hue + 2.1).sin() * v,
                        0.2 + 0.6 * v,
                        0.998,
                    ],
                    uv: [side as f32, v],
                    joints: [0.0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                    tangent: [0.0; 4],
                });
            }
        }
        for step in 0..STEPS - 1 {
            let a = base + 2 * step;
            let mut quad = [a, a + 2, a + 1, a + 1, a + 2, a + 3];
            if ribbon % 3 == 2 {
                quad.reverse();
            }
            indices.extend(quad);
        }
    }
    let mesh = MeshData {
        material_name: Some("test_groom_fringe".into()),
        vertices: vertices.into(),
        secondary_tex_coords: None,
        fabric: None,
        indices,
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 0.6,
        emissive_factor: [0.0; 3],
        alpha_mode: MaterialAlphaMode::Blend,
        alpha_cutoff: -1.0,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        morph: None,
    };
    assert!(eng.renderer.cache_model_if_static(HAIR, &[mesh]));
}

/// The HDR picture, rgb, and how many draws were lit along their strands. `turned`: the hair
/// seen from behind.
fn render(eng: &mut EngineState, turned: bool) -> (Vec<f32>, usize) {
    // The tests run side by side: a folder each time.
    static PICTURES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let picture = PICTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "bloom-strand-light-{}-{picture}",
        std::process::id()
    ));
    let frames = 3;
    for f in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        let eye = if turned { -0.4 } else { 0.4 };
        r.begin_mode_3d(0.05, 0.03, eye, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 18.0, 0.0);
        r.set_directional_light(0.5, 0.6, 0.62, 255.0, 240.0, 220.0, 2.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.2);
        r.add_point_light(-0.15, 0.1, 0.2, 1.0, 1.0, 0.6, 0.3, 1.5);
        r.add_point_light(0.2, -0.1, -0.2, 1.0, 0.3, 0.5, 1.0, 1.5);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 1.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(HAIR, [0.0; 3], 1.0, [1.0, 1.0, 1.0, 1.0]);
        if f + 1 == frames {
            r.screenshot_requested = true;
            r.pending_quality_capture_dir = Some(dir.to_string_lossy().into_owned());
        }
        eng.end_frame();
    }
    let data = std::fs::read(dir.join("hdr-scene.pfm")).expect("HDR capture");
    let _ = std::fs::remove_dir_all(&dir);
    let body = data
        .splitn(4, |b| *b == b'\n')
        .nth(3)
        .expect("a PFM header");
    let image = body
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    (image, eng.renderer.strand_light_draws())
}

/// Over the pixels `today` has hair in: how many, the mean of `today`, and the mean, the 99th
/// percentile and the 99.9th of the difference as shares of it.
fn compare(today: &[f32], other: &[f32]) -> (usize, f32, [f32; 3]) {
    let (mut sum, mut differences) = (0.0f32, Vec::new());
    for (a, b) in today.chunks_exact(3).zip(other.chunks_exact(3)) {
        if a.iter().sum::<f32>() > 0.02 {
            sum += a.iter().sum::<f32>() / 3.0;
            differences.push((0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max));
        }
    }
    let n = differences.len().max(1);
    let mean = sum / n as f32;
    differences.sort_by(f32::total_cmp);
    let off = differences.iter().sum::<f32>() / n as f32;
    let at = |share: usize| differences.get(n * share / 1000).copied().unwrap_or(0.0);
    (
        differences.len(),
        mean,
        [off, at(990), at(999)].map(|v| v / mean),
    )
}

#[test]
fn hair_lit_along_its_strands_looks_as_hair_lit_per_pixel() {
    looks_as_lit_per_pixel(0);
}

/// The map holds 2048 ribbons side by side: these are on its second line.
#[test]
fn hair_of_more_ribbons_than_the_map_is_wide_looks_the_same() {
    looks_as_lit_per_pixel(2100);
}

fn looks_as_lit_per_pixel(unseen: u32) {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    cache_hair(&mut eng, unseen);
    assert!(eng.renderer.set_fiber_material_profile("groom_fringe", 2.0));
    for turned in [false, true] {
        eng.renderer.set_strand_light(0.0);
        let (today, none) = render(&mut eng, turned);
        assert_eq!(none, 0);
        for spacing in [1.0, 4.0] {
            eng.renderer.set_strand_light(spacing);
            let (strands, draws) = render(&mut eng, turned);
            assert_eq!(draws, 1, "the hair did not take the strand path");
            let (pixels, mean, [off, p99, p999]) = compare(&today, &strands);
            println!("turned {turned}, every {spacing} px: {pixels} pixels, mean {mean:.4}, off by {off:.4}, p99 {p99:.4}, p99.9 {p999:.4}");
            assert!(pixels > 5000, "the hair is not in the picture: {pixels}");
            assert!(off < 0.02 && p999 < 0.10, "off by {off}, p99.9 {p999}");
        }
    }
}

#[test]
fn a_mesh_that_is_not_groomed_hair_is_lit_per_pixel() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    cache_hair(&mut eng, 0);
    eng.renderer.set_strand_light(2.0);
    assert_eq!(render(&mut eng, false).1, 0, "no groom profile is set");
}
