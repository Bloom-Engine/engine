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

fn engine(size: u32) -> Option<EngineState> {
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
    // What the high tier asks for, where the adapter has it: lamps with shadow maps need that tier.
    let high = gpu::Features::EXPERIMENTAL_RAY_QUERY
        | gpu::Features::TEXTURE_BINDING_ARRAY
        | gpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features: adapter.features() & high,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, size, size));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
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
    cache_hair_of(eng, unseen, |_| 1.0);
}

/// The same, each ribbon `long(ribbon)` times as long.
fn cache_hair_of(eng: &mut EngineState, unseen: u32, long: impl Fn(u32) -> f32) {
    let mesh = hair_mesh(unseen, long);
    assert!(eng.renderer.cache_model_if_static(HAIR, &[mesh]));
}

fn hair_mesh(unseen: u32, long: impl Fn(u32) -> f32) -> MeshData {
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
                        above + 0.05 - 0.1 * v * long(ribbon),
                        0.02 * (1.0 - bend * bend) * long(ribbon)
                            + (side as f32 - 0.5) * 0.0038 * twist.sin(),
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
    MeshData {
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
        texture_params: Default::default(),
        morph: None,
    }
}

/// The HDR picture, rgb, and how many draws were lit along their strands. `turned`: the hair
/// seen from behind.
fn render(eng: &mut EngineState, turned: bool) -> (Vec<f32>, usize) {
    render_from(eng, if turned { -0.4 } else { 0.4 }, IDENTITY)
}

/// One frame of the hair, its one joint at `joint`, from `eye` metres in front of it.
fn draw_hair(r: &mut Renderer, eye: f32, joint: [[f32; 4]; 4]) {
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    r.begin_mode_3d(0.05, 0.03, eye, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 18.0, 0.0);
    r.set_directional_light(0.5, 0.6, 0.62, 255.0, 240.0, 220.0, 2.0);
    r.set_ambient_light(255.0, 255.0, 255.0, 0.2);
    r.add_point_light(-0.15, 0.1, 0.2, 1.0, 1.0, 0.6, 0.3, 1.5);
    r.add_point_light(0.2, -0.1, -0.2, 1.0, 0.3, 0.5, 1.0, 1.5);
    r.set_joint_matrices_scaled(0x10_0001, &[joint], 1.0, [0.0; 3], 0.0, 1.0);
    r.draw_model_cached_skinned(HAIR, [0.0; 3], 1.0, [1.0, 1.0, 1.0, 1.0]);
}

fn render_from(eng: &mut EngineState, eye: f32, joint: [[f32; 4]; 4]) -> (Vec<f32>, usize) {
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
        draw_hair(r, eye, joint);
        if f + 1 == frames {
            r.screenshot_requested = true;
            r.pending_quality_capture_dir = Some(dir.to_string_lossy().into_owned());
        }
        eng.end_frame();
    }
    let image = captured(&dir);
    (image, eng.renderer.strand_light_draws())
}

/// The HDR picture a frame left in `dir`, which goes with it.
fn captured(dir: &std::path::Path) -> Vec<f32> {
    let data = std::fs::read(dir.join("hdr-scene.pfm")).expect("HDR capture");
    let _ = std::fs::remove_dir_all(dir);
    let body = data
        .splitn(4, |b| *b == b'\n')
        .nth(3)
        .expect("a PFM header");
    body.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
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

/// Vertices no triangle uses, as hairs taken out of a groom leave them: before, between and
/// after the ribbons', an odd number of them.
fn with_loose_vertices(mut mesh: MeshData) -> MeshData {
    let vertices = mesh.vertices.to_vertices();
    // Inside the hair, so the model's bounds stay, with a uv no ribbon's step has.
    let mut stray = vertices[vertices.len() / 2];
    stray.uv = [0.5, 0.123];
    let mut loose = Vec::with_capacity(vertices.len() + 7);
    let mut moved = Vec::with_capacity(vertices.len());
    for (i, vertex) in vertices.iter().enumerate() {
        if i == 0 || i == vertices.len() / 2 {
            loose.extend([stray; 3]);
        }
        moved.push(loose.len() as u32);
        loose.push(*vertex);
    }
    loose.push(stray);
    mesh.indices = mesh.indices.iter().map(|&i| moved[i as usize]).collect();
    mesh.vertices = loose.into();
    mesh
}

#[test]
fn hair_with_loose_vertices_is_lit_along_its_strands() {
    let (Some(mut clean), Some(mut loose)) = (strand_engine(), strand_engine()) else {
        return;
    };
    cache_hair(&mut clean, 0);
    let mesh = with_loose_vertices(hair_mesh(0, |_| 1.0));
    assert!(loose.renderer.cache_model_if_static(HAIR, &[mesh]));
    let mut pictures = Vec::new();
    for eng in [&mut clean, &mut loose] {
        assert!(eng.renderer.set_fiber_material_profile("groom_fringe", 2.0));
        eng.renderer.set_strand_light(2.0);
        let (picture, draws) = render(eng, false);
        assert_eq!(draws, 1, "the hair did not take the strand path");
        pictures.push((picture, eng.renderer.strand_light_steps(), map_alpha(eng)));
    }
    let (with, without) = (pictures.pop().unwrap(), pictures.pop().unwrap());
    assert_eq!(with.1, without.1, "rows of the map");
    assert!(with.2 == without.2, "the samples lit");
    let differ = (with.0.iter().zip(&without.0))
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!((with.0.len(), differ), (without.0.len(), 0));
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr(),
        "strand loose: 7 vertices in no triangle: lit along the strands, 0 of {} values differ",
        with.0.len()
    );
}

/// The map holds 2048 ribbons side by side: these are on its second line.
#[test]
fn hair_of_more_ribbons_than_the_map_is_wide_looks_the_same() {
    looks_as_lit_per_pixel(2100);
}

fn looks_as_lit_per_pixel(unseen: u32) {
    let Some(mut eng) = engine(SIZE) else {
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

/// The map's alpha, row by row, and its width: 1 where a sample was lit.
fn map_alpha(eng: &EngineState) -> (Vec<bool>, usize) {
    let r = &eng.renderer;
    let map = r.strand_light_map().expect("a map");
    let (width, height) = (map.width(), map.height());
    let bpr = (width * 8).next_multiple_of(256);
    let buffer = r.device.create_buffer(&gpu::BufferDescriptor {
        label: Some("strand_map_readback"),
        size: u64::from(bpr) * u64::from(height),
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = r
        .device
        .create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    encoder.copy_texture_to_buffer(
        gpu::TexelCopyTextureInfo {
            texture: map,
            mip_level: 0,
            origin: gpu::Origin3d::ZERO,
            aspect: gpu::TextureAspect::All,
        },
        gpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(height),
            },
        },
        gpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    r.queue.submit(std::iter::once(encoder.finish()));
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(gpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let _ = r.device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().expect("map callback").expect("map ok");
    let data = slice.get_mapped_range();
    let lit = data
        .chunks_exact(bpr as usize)
        .flat_map(|row| row[..width as usize * 8].chunks_exact(8))
        // 1.0 as a half float
        .map(|texel| u16::from_le_bytes([texel[6], texel[7]]) == 0x3C00)
        .collect();
    (lit, width as usize)
}

/// With few rows a short ribbon ends before the middle of its first one.
#[test]
fn no_ribbon_is_black_however_few_rows_the_map_has() {
    let Some(mut eng) = engine(SIZE) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let long = |ribbon: u32| [1.0, 0.06, 0.3, 0.01][ribbon as usize % 4];
    cache_hair_of(&mut eng, 0, long);
    assert!(eng.renderer.set_fiber_material_profile("groom_fringe", 2.0));
    let (today, _) = render(&mut eng, false);
    eng.renderer.set_strand_light(64.0);
    for (floor, most) in [(2.0, 8), (4.0, 8), (24.0, 24)] {
        eng.renderer.set_strand_light_steps(floor);
        // By default, from 24 rows up, the faces no pixel reads are left out.
        eng.renderer.set_strand_light_both_faces(false);
        let (strands, draws) = render(&mut eng, false);
        let rows = eng.renderer.strand_light_steps();
        assert_eq!(draws, 1, "the hair did not take the strand path");
        assert!(rows >= floor as u32 && rows <= most, "{rows} rows");
        let (mut hair, mut black) = (0, 0);
        for (a, b) in today.chunks_exact(3).zip(strands.chunks_exact(3)) {
            if a.iter().sum::<f32>() > 0.02 {
                hair += 1;
                black += usize::from(b.iter().sum::<f32>() < 0.001);
            }
        }
        println!("{rows} rows: {black} of {hair} pixels black");
        assert!(hair > 1000, "the hair is not in the picture: {hair}");
        assert!(black * 200 <= hair, "{black} of {hair} pixels are black");
        // With both faces lit, every row a ribbon is read from is lit on both.
        eng.renderer.set_strand_light_both_faces(true);
        render(&mut eng, false);
        assert_eq!(eng.renderer.strand_light_steps(), rows);
        let (lit, width) = map_alpha(&eng);
        for ribbon in 0..RIBBONS {
            let last = (long(ribbon) * rows as f32 - 0.51).floor().max(0.0) as usize;
            for row in 0..=last {
                for column in 0..4 {
                    let at = row * width + ribbon as usize * 4 + column;
                    assert!(
                        lit[at],
                        "ribbon {ribbon}, row {row} of {rows}, column {column}"
                    );
                }
            }
        }
    }
}

/// The hair's ribbons twist by half a turn at their ends, and a third of them are wound the other
/// way round. Mirrored, all of them are.
#[test]
fn the_faces_left_unlit_are_never_read() {
    if engine(SIZE).is_none() {
        eprintln!("skip: no GPU adapter");
        return;
    }
    let mut mirror = IDENTITY;
    mirror[0][0] = -1.0;
    for (eye, spacing) in [(0.4, 1.0), (0.4, 8.0), (1.2, 4.0)] {
        for (turned, joint) in [(1.0, IDENTITY), (-1.0, IDENTITY), (1.0, mirror)] {
            // An engine each, so both have drawn as many frames.
            let [all, some] = [true, false].map(|both| {
                let mut eng = engine(SIZE).expect("as before");
                cache_hair(&mut eng, 0);
                assert!(eng.renderer.set_fiber_material_profile("groom_fringe", 2.0));
                eng.renderer.set_strand_light(spacing);
                eng.renderer.set_strand_light_both_faces(both);
                let (picture, draws) = render_from(&mut eng, eye * turned, joint);
                assert_eq!(draws, 1, "the hair did not take the strand path");
                let lit = map_alpha(&eng).0.into_iter().filter(|lit| *lit).count();
                (picture, lit)
            });
            let largest = (all.0.iter().zip(&some.0))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            let hair = all.0.chunks_exact(3).filter(|p| p[0] + p[1] + p[2] > 0.02);
            let hair = hair.count();
            let mirrored = joint[0][0] < 0.0;
            println!(
                "{} m, every {spacing} px, mirrored {mirrored}: {} of {} samples lit, off by {largest}",
                eye * turned, some.1, all.1
            );
            assert!(hair > 500, "the hair is not in the picture: {hair}");
            assert!(largest < 1e-4, "the picture changed by {largest}");
            assert!(some.1 * 4 < all.1 * 3, "{} of {} are lit", some.1, all.1);
        }
    }
}

#[test]
fn the_rows_of_a_small_head_change_seldom() {
    let Some(mut eng) = engine(SIZE) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    cache_hair(&mut eng, 0);
    assert!(eng.renderer.set_fiber_material_profile("groom_fringe", 2.0));
    eng.renderer.set_strand_light(16.0);
    let rows_at = |eng: &mut EngineState, eye: f32| {
        eng.begin_frame();
        draw_hair(&mut eng.renderer, eye, IDENTITY);
        eng.end_frame();
        eng.renderer.strand_light_steps()
    };
    assert_eq!(rows_at(&mut eng, 1.0), 24, "the default");
    eng.renderer.set_strand_light_steps(3.0);
    let away: Vec<(f32, u32)> = (0..60)
        .map(|i| 0.4 * 1.03f32.powi(i))
        .map(|eye| (eye, rows_at(&mut eng, eye)))
        .collect();
    println!("rows by distance: {away:?}");
    assert!(away.windows(2).all(|pair| pair[1].1 <= pair[0].1));
    let changes: Vec<f32> = away
        .windows(2)
        .filter(|pair| pair[0].1 != pair[1].1)
        .map(|pair| pair[1].0)
        .collect();
    assert!((2..=7).contains(&changes.len()), "{changes:?}");
    // Swaying by 4 % around each place the rows changed at.
    for eye in changes {
        let first = rows_at(&mut eng, eye * 1.04);
        for i in 0..12 {
            let sway = if i % 2 == 0 { 0.96 } else { 1.04 };
            assert_eq!(rows_at(&mut eng, eye * sway), first, "at {eye} m");
        }
    }
}

#[test]
fn a_mesh_that_is_not_groomed_hair_is_lit_per_pixel() {
    let Some(mut eng) = engine(SIZE) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    cache_hair(&mut eng, 0);
    eng.renderer.set_strand_light(2.0);
    assert_eq!(render(&mut eng, false).1, 0, "no groom profile is set");
}

/// The picture the edge is measured in: 512 pixels, 1 mm each at the hair, which is drawn four
/// times as large (40 cm long, its ribbons 15 mm wide).
const EDGE_SIZE: u32 = 512;
const BOARD: u64 = 0x4A12_0002;

/// The hair under one lamp with a shadow map, with or without a board that hides the lamp from
/// one half. The lamp is in the plane of the board's edge, so the edge of its shadow is a straight
/// line at `at`: across the strands, or along them.
fn render_edge(eng: &mut EngineState, along: bool, at: f32, board: bool) -> Vec<f32> {
    let dir = std::env::temp_dir().join(format!("bloom-strand-edge-{}", std::process::id()));
    // A lamp's map is not drawn again in every frame.
    let frames = 12;
    for f in 0..frames {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 1.62, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 18.0, 0.0);
        r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
        // From the side the edge runs to, and both out of the picture.
        let (lamp, centre) = if along {
            ([at, 0.9, 0.9], [at + 0.15, 0.6, 0.6])
        } else {
            ([-0.9, at, 0.9], [-0.6, at + 0.15, 0.6])
        };
        r.add_point_light_with_shadow(lamp[0], lamp[1], lamp[2], 4.0, 1.0, 1.0, 1.0, 20.0);
        r.set_joint_matrices_scaled(0x10_0001, &[IDENTITY], 4.0, [0.0; 3], 0.0, 1.0);
        r.draw_model_cached_skinned(HAIR, [0.0; 3], 4.0, [1.0, 1.0, 1.0, 1.0]);
        if board {
            r.draw_model_cached(BOARD, centre, 1.0, [0.0, 0.0, 0.0, 1.0]);
        }
        if f + 1 == frames {
            r.screenshot_requested = true;
            r.pending_quality_capture_dir = Some(dir.to_string_lossy().into_owned());
        }
        eng.end_frame();
    }
    captured(&dir)
}

/// How wide the shadow's edge is, 10 to 90 % of the way, in pixels: the light the board leaves,
/// as a share, over the rows (or the columns, for an edge along the strands).
fn edge_width(eng: &mut EngineState, along: bool, at: f32) -> f32 {
    let lit = render_edge(eng, along, at, false);
    let shadowed = render_edge(eng, along, at, true);
    let size = EDGE_SIZE as usize;
    let profile: Vec<f32> = (size / 2 - 60..size / 2 + 60)
        .filter_map(|line| {
            let (mut a, mut b, mut n) = (0.0, 0.0, 0);
            for other in size * 2 / 5..size * 3 / 5 {
                let (x, y) = if along { (line, other) } else { (other, line) };
                let i = (y * size + x) * 3;
                let light: f32 = lit[i..i + 3].iter().sum();
                if light > 0.02 {
                    a += shadowed[i..i + 3].iter().sum::<f32>();
                    b += light;
                    n += 1;
                }
            }
            (n > 20).then(|| a / b)
        })
        .collect();
    let (low, high) = profile
        .iter()
        .fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
    assert!(high - low > 0.5, "no shadow on the hair: {low} to {high}");
    // Where the profile first and last is between, to a part of a pixel.
    let share: Vec<f32> = profile.iter().map(|v| (v - low) / (high - low)).collect();
    let rising = share[share.len() - 1] > 0.5;
    let share: Vec<f32> = if rising {
        share
    } else {
        share.into_iter().rev().collect()
    };
    let cross = |level: f32| {
        let i = share
            .iter()
            .position(|v| *v >= level)
            .expect("it rises")
            .max(1);
        i as f32 - (share[i] - level) / (share[i] - share[i - 1]).max(1e-6)
    };
    cross(0.9) - cross(0.1)
}

/// An engine with the hair, the board and one lamp's shadow map; none where lamps have none.
fn edge_engine(spacing: f32) -> Option<EngineState> {
    let mut eng = engine(EDGE_SIZE)?;
    eng.renderer.set_shadows_enabled(true);
    if !eng.renderer.set_local_light_shadows(1, 1024) {
        return None;
    }
    cache_hair(&mut eng, 0);
    let vertices: Vec<Vertex3D> = [[-0.15, -0.15], [0.15, -0.15], [0.15, 0.15], [-0.15, 0.15]]
        .iter()
        .map(|p: &[f32; 2]| Vertex3D {
            position: [p[0], p[1], 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [1.0; 4],
            uv: [0.0; 2],
            joints: [0.0; 4],
            weights: [0.0; 4],
            tangent: [1.0, 0.0, 0.0, 1.0],
        })
        .collect();
    let mesh = MeshData {
        material_name: None,
        vertices: vertices.into(),
        indices: vec![0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2],
        secondary_tex_coords: None,
        fabric: None,
        texture_idx: None,
        normal_texture_idx: None,
        metallic_roughness_texture_idx: None,
        specular_glossiness_factor: None,
        emissive_texture_idx: None,
        occlusion_texture_idx: None,
        metallic_factor: 0.0,
        roughness_factor: 1.0,
        emissive_factor: [0.0; 3],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    };
    assert!(eng.renderer.cache_model_if_static(BOARD, &[mesh]));
    assert!(eng.renderer.set_fiber_material_profile("groom_fringe", 2.0));
    eng.renderer.set_strand_light(spacing);
    Some(eng)
}

/// A hard shadow edge on the hair is softer from the map. Measured on an M1 Max, 10 to 90 %:
/// across the strands 3 px lit per pixel, 4 to 6 with a sample every 4 px, 6 to 12 with one every
/// 8; along them 1 to 3 px, and 1 to 6 with the map (a ribbon is 15 px wide here).
#[test]
fn a_hard_shadow_edge_on_hair() {
    if edge_engine(0.0).is_none() {
        eprintln!("skip: no shadow maps for lamps here");
        return;
    }
    for along in [false, true] {
        let mut today = 0.0;
        for spacing in if along {
            vec![0.0, 8.0]
        } else {
            vec![0.0, 4.0, 8.0]
        } {
            // The edge at three places, for where it falls between two samples.
            let widths = [0.008, 0.0107, 0.0133].map(|at| {
                let mut eng = edge_engine(spacing).expect("as before");
                edge_width(&mut eng, along, at)
            });
            let widest = widths.iter().copied().fold(0.0, f32::max);
            println!("edge along {along}, every {spacing} px: 10-90 % over {widths:.1?} px");
            if spacing == 0.0 {
                today = widest;
            }
            let room = if along { 15.0 } else { 1.5 * spacing };
            assert!(widest <= today + room + 0.5, "{widest} px against {today}");
        }
    }
}

/// Past libtest, which keeps the prints of a test that passes.
fn say(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "strand light ahead: {line}");
}

/// None, and why, where hair is never lit along its strands.
fn strand_engine() -> Option<EngineState> {
    let Some(eng) = engine(SIZE) else {
        say("skipped, no GPU adapter (a software one is not used)");
        return None;
    };
    if bloom_shared::renderer::scene_shading_reduced() {
        say("skipped, the reduced scene shading has no strand light");
        return None;
    }
    Some(eng)
}

/// A frame of a loading screen: nothing of the 3D scene is drawn.
fn empty_frame(eng: &mut EngineState) {
    eng.begin_frame();
    eng.end_frame();
}

/// Waits until `count` of the pipelines hair is drawn with are compiled, and draws nothing.
fn wait_for(eng: &EngineState, count: usize) {
    let start = std::time::Instant::now();
    while eng.renderer.strand_light_compiled() < count {
        assert!(start.elapsed().as_secs() < 240, "never compiled");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Hair that is cached and never drawn has its shaders compiled in the background, from the frame
/// on in which the strand light is on; with it off, or without such hair, nothing is compiled.
#[test]
fn the_shaders_are_compiled_before_the_hair_is_drawn() {
    let Some(mut eng) = strand_engine() else {
        return;
    };
    // On, and no hair.
    eng.renderer.set_strand_light(4.0);
    assert!(eng.renderer.set_fiber_material_profile("groom_fringe", 2.0));
    empty_frame(&mut eng);
    assert!(eng.strand_light_ready(), "there is no hair");
    assert_eq!(eng.renderer.strand_light_compiled(), 0);
    // Hair, and off.
    eng.renderer.set_strand_light(0.0);
    cache_hair(&mut eng, 0);
    empty_frame(&mut eng);
    assert!(eng.strand_light_ready(), "the strand light is off");
    assert_eq!(eng.renderer.strand_light_compiled(), 0);

    // Both: the frame alone starts it. The light's pipeline and the one on screen.
    eng.renderer.set_strand_light(4.0);
    empty_frame(&mut eng);
    wait_for(&eng, 2);
    assert!(eng.strand_light_ready());
    assert_eq!(eng.renderer.strand_light_draws(), 0, "nothing was drawn");

    // With temporal antialiasing the hair is drawn with another one.
    eng.renderer.set_taa_enabled(true);
    let _ = eng.strand_light_ready();
    wait_for(&eng, 2);
    assert!(eng.strand_light_ready());
    eng.renderer.set_taa_enabled(false);

    assert_eq!(
        render(&mut eng, false).1,
        1,
        "the hair takes the strand path"
    );
    say("cached hair: ran");
}

/// A model is cached when it is first drawn. One that is only loaded counts too, until it is
/// unloaded. Its mesh levels make it a figure, as for the cache: no vertex here has a weight.
#[cfg(feature = "models3d")]
#[test]
fn hair_that_is_only_loaded_has_its_shaders_compiled() {
    let Some(mut eng) = strand_engine() else {
        return;
    };
    eng.renderer.set_strand_light(4.0);
    assert!(eng.renderer.set_fiber_material_profile("groom_fringe", 2.0));
    empty_frame(&mut eng);
    let mut hair = hair_mesh(0, |_| 1.0);
    let mut vertices = hair.vertices.to_vertices();
    for vertex in &mut vertices {
        vertex.weights = [0.0; 4];
    }
    hair.vertices = vertices.into();
    let model = eng.models.models.alloc(bloom_shared::models::ModelData {
        meshes: vec![std::sync::Arc::new(hair)],
        mesh_transforms: vec![IDENTITY],
        mesh_cast_shadows: vec![true],
        mesh_sources: vec![None],
        mesh_joints: Vec::new(),
        skin_lod: bloom_shared::models::SkinLod {
            placements: vec![bloom_shared::models::SkinLodPlacement::Always],
            thresholds: vec![100.0],
        },
        source_geometry_sha256: None,
        bbox_min: [-0.05; 3],
        bbox_max: [0.05; 3],
    });
    empty_frame(&mut eng);
    wait_for(&eng, 2);
    assert!(eng.strand_light_ready());
    // Unloaded: temporal antialiasing would need another pipeline, and nobody needs it.
    assert!(eng.models.models.free(model).is_some());
    eng.renderer.set_taa_enabled(true);
    assert!(eng.strand_light_ready(), "there is no hair any more");
    say("loaded hair: ran");
}
