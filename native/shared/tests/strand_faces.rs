//! The strand light pass draws only the triangles whose samples a pixel reads
//! (`renderer/strand_faces.rs`): the picture is the same, bit for bit, as with every ribbon drawn
//! for both faces, whatever moves the hair.
#![cfg(feature = "models3d")]

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::models_cor::Centers;
use bloom_shared::morph_targets::MorphTargetsBuilder;
use bloom_shared::renderer::{Renderer, Vertex3D};
use std::sync::Arc;

const SIZE: u32 = 256;
const HAIR: u64 = 0x4A12_0003;
const POSE: u64 = 0x10_0002;
const RIBBONS: u32 = 240;
const STEPS: u32 = 9;
const FRAMES: u32 = 4;

/// Past libtest, which keeps the prints of a test that passes.
fn say(line: std::fmt::Arguments) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "strand light: {line}");
}

/// An engine, and whether it draws in software.
fn engine() -> Option<(EngineState, bool)> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let software = adapter.get_info().device_type == gpu::DeviceType::Cpu;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features: adapter.features() & gpu::Features::INDIRECT_FIRST_INSTANCE,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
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
    Some((eng, software))
}

#[derive(Clone, Copy, Debug)]
struct Case {
    name: &'static str,
    /// Where the camera is from the head, in metres.
    eye: [f32; 3],
    /// Where the head is.
    at: [f32; 3],
    /// How far the head turns in a frame, in radians.
    turning: f32,
    /// The hair hangs on two joints, not one.
    joints: bool,
    /// It is skinned round centres of its own.
    centres: bool,
    /// The weight of a shape that moves and twists it.
    shape: f32,
    /// Pixels between samples, and the fewest rows of the map.
    spacing: f32,
    rows: f32,
    /// The largest share of the triangles that may be left.
    most: f32,
}

const PLAIN: Case = Case {
    name: "front",
    eye: [0.0, 0.02, 0.6],
    at: [0.0; 3],
    turning: 0.0,
    joints: false,
    centres: false,
    shape: 0.0,
    spacing: 2.0,
    rows: 24.0,
    most: 0.7,
};

/// A head of ribbons that fall from a ball of 10 cm. Every third is wound the other way round,
/// and every second twists by half a turn in its last two steps.
fn hair(case: &Case) -> MeshData {
    let (mut vertices, mut indices) = (Vec::<Vertex3D>::new(), Vec::<u32>::new());
    let (mut moved, mut centres) = (Vec::<[f32; 3]>::new(), Vec::<[f32; 3]>::new());
    for ribbon in 0..RIBBONS {
        let base = vertices.len() as u32;
        let up = 1.0 - 1.6 * (ribbon as f32 + 0.5) / RIBBONS as f32;
        let round = (1.0 - up * up).sqrt();
        let (sin, cos) = (ribbon as f32 * 2.399).sin_cos();
        let out = [round * cos, up, round * sin];
        for step in 0..STEPS {
            let v = step as f32 / (STEPS - 1) as f32;
            let past = (step as f32 - (STEPS - 3) as f32).max(0.0) / 2.0;
            let twist = if ribbon % 2 == 1 { past } else { 0.0 } * std::f32::consts::PI;
            let from_head = 0.1 + 0.02 * (v * std::f32::consts::PI).sin();
            for side in 0..2 {
                let half = (side as f32 - 0.5) * 0.005;
                let across = [
                    -sin * twist.cos() + cos * twist.sin(),
                    0.0,
                    cos * twist.cos() + sin * twist.sin(),
                ];
                let position = [0, 1, 2]
                    .map(|k| out[k] * from_head + half * across[k] - [0.0, 0.08 * v, 0.0][k]);
                let second = if case.joints { 0.7 * v } else { 0.0 };
                vertices.push(Vertex3D {
                    position,
                    normal: [0, 1, 2].map(|k| out[k] + half * 120.0 * across[k]),
                    color: [0.3 + 0.3 * sin, 0.3 + 0.3 * v, 0.3 + 0.3 * cos, 0.998],
                    uv: [side as f32, v],
                    joints: [0.0, 1.0, 0.0, 0.0],
                    weights: [1.0 - second, second, 0.0, 0.0],
                    tangent: [0.0; 4],
                });
                // Out to one side, and turned over on its way.
                moved.push([
                    0.03 * v,
                    0.02 * v * half * 200.0,
                    -2.0 * half * across[2] * v,
                ]);
                centres.push([0.0, -0.05, 0.0]);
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
    let count = vertices.len();
    let mut targets = MorphTargetsBuilder::new(count);
    targets.add_target(0, Some(&moved), None, None, |_, delta| delta);
    let mut mesh = MeshData {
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
        morph: (case.shape != 0.0)
            .then(|| targets.build(Arc::new(vec!["aside".into()])))
            .flatten()
            .map(Arc::new),
    };
    if case.centres {
        mesh.vertices.cor = Some(Arc::new(Centers {
            positions: centres,
            linear: vec![false; count],
        }));
    }
    mesh
}

/// A turn about the y axis, and one about z.
fn turned(y: f32, z: f32) -> [[f32; 4]; 4] {
    let ((sy, cy), (sz, cz)) = (y.sin_cos(), z.sin_cos());
    [
        [cy * cz, sz, -sy * cz, 0.0],
        [-cy * sz, cz, sy * sz, 0.0],
        [sy, 0.0, cy, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn draw(r: &mut Renderer, case: &Case, frame: u32) {
    let ([x, y, z], [ex, ey, ez]) = (case.at, case.eye);
    let behind = [-ex, -ez].map(f64::from);
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    r.begin_mode_3d(
        x + ex,
        y + ey,
        z + ez,
        x,
        y - 0.03,
        z,
        0.0,
        1.0,
        0.0,
        30.0,
        0.0,
    );
    // The sun and one lamp from behind the head, one lamp from the camera's side.
    r.set_directional_light(behind[0], 0.3, behind[1], 255.0, 240.0, 220.0, 2.0);
    r.set_ambient_light(255.0, 255.0, 255.0, 0.2);
    r.add_point_light(x - ex * 0.5, y + 0.1, z - ez * 0.5, 2.0, 1.0, 0.6, 0.3, 2.0);
    r.add_point_light(x + ex * 0.5, y + 0.2, z + ez * 0.4, 2.0, 0.3, 0.5, 1.0, 1.0);
    let angle = 0.2 + case.turning * frame as f32;
    let pose = [turned(angle, 0.0), turned(angle + 0.3, 0.5)];
    r.set_joint_matrices_scaled(POSE, &pose, 1.0, case.at, 0.0, 1.0);
    if case.shape != 0.0 {
        r.stage_morph_weights(POSE, &[case.shape]);
    }
    r.draw_model_cached_skinned(HAIR, case.at, 1.0, [1.0, 1.0, 1.0, 1.0]);
}

struct Shown {
    picture: Vec<f32>,
    /// Triangles of the light pass with every ribbon drawn for both faces, and those drawn.
    triangles: Option<(u32, u32)>,
    /// The device has what lists need.
    can_list: bool,
    lit: usize,
}

/// The last of a few frames, with lists of triangles or without.
fn show(case: &Case, lists: bool) -> Option<Shown> {
    static PICTURES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let picture = PICTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "bloom-strand-faces-{}-{picture}",
        std::process::id()
    ));
    let (mut eng, _) = engine()?;
    assert!(eng.renderer.cache_model_if_static(HAIR, &[hair(case)]));
    assert!(eng.renderer.set_fiber_material_profile("groom_fringe", 2.0));
    eng.renderer.set_strand_light(case.spacing);
    eng.renderer.set_strand_light_steps(case.rows);
    eng.renderer.set_strand_light_lists(lists);
    eng.renderer.set_strand_light_both_faces(!lists);
    // Nothing is drawn, and the shaders compile.
    eng.begin_frame();
    eng.end_frame();
    let start = std::time::Instant::now();
    while !eng.renderer.strand_light_lists_ready() {
        assert!(start.elapsed().as_secs() < 240, "never compiled");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    for frame in 0..FRAMES {
        eng.begin_frame();
        draw(&mut eng.renderer, case, frame);
        if frame + 1 == FRAMES {
            eng.renderer.screenshot_requested = true;
            eng.renderer.pending_quality_capture_dir = Some(dir.to_string_lossy().into_owned());
        }
        eng.end_frame();
    }
    let r = &eng.renderer;
    assert_eq!(
        r.strand_light_draws(),
        1,
        "{}: not on the strand path",
        case.name
    );
    let jobs = r.morph_frame_stats().jobs;
    assert_eq!(jobs, u32::from(case.shape != 0.0), "{}", case.name);
    let triangles = r.strand_light_lists().map(|(all, heads, arguments)| {
        assert_eq!(heads, 1);
        let words = read(
            r,
            |encoder, to| encoder.copy_buffer_to_buffer(arguments, 0, to, 0, 40),
            40,
        );
        let word = |at: usize| u32::from_le_bytes([0, 1, 2, 3].map(|k| words[4 * at + k]));
        (all, (word(0) + word(5)) / 3)
    });
    let map = r.strand_light_map().expect("a map");
    let (width, height) = (map.width(), map.height());
    let row = (width * 8).next_multiple_of(256);
    let texels = read(
        r,
        |encoder, to| {
            encoder.copy_texture_to_buffer(
                gpu::TexelCopyTextureInfo {
                    texture: map,
                    mip_level: 0,
                    origin: gpu::Origin3d::ZERO,
                    aspect: gpu::TextureAspect::All,
                },
                gpu::TexelCopyBufferInfo {
                    buffer: to,
                    layout: gpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(height),
                    },
                },
                gpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            )
        },
        u64::from(row) * u64::from(height),
    );
    let lit = (texels.chunks_exact(row as usize))
        .flat_map(|row| row[..width as usize * 8].chunks_exact(8))
        // 1.0 as a half float
        .filter(|texel| texel[6..] == [0x00, 0x3C])
        .count();
    let data = std::fs::read(dir.join("hdr-scene.pfm")).expect("HDR capture");
    let _ = std::fs::remove_dir_all(dir);
    let body = data.splitn(4, |b| *b == b'\n').nth(3).expect("a header");
    let picture = (body.chunks_exact(4))
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Some(Shown {
        picture,
        triangles,
        can_list: (r.device.features()).contains(gpu::Features::INDIRECT_FIRST_INSTANCE)
            && r.device.limits().max_storage_buffers_per_shader_stage >= 7,
        lit,
    })
}

/// What `copy` puts into a buffer of `size` bytes.
fn read(
    r: &Renderer,
    copy: impl FnOnce(&mut gpu::CommandEncoder, &gpu::Buffer),
    size: u64,
) -> Vec<u8> {
    let buffer = r.device.create_buffer(&gpu::BufferDescriptor {
        label: Some("strand_faces_readback"),
        size,
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = r
        .device
        .create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    copy(&mut encoder, &buffer);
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
    let bytes = slice.get_mapped_range().to_vec();
    bytes
}

/// Both ways of one case: the same picture from fewer triangles.
fn same_picture(case: &Case) -> Option<Shown> {
    let (all, some) = (show(case, false)?, show(case, true)?);
    assert!(all.triangles.is_none(), "{}: lists while off", case.name);
    let hair = (all.picture.chunks_exact(3))
        .filter(|p| p[0] + p[1] + p[2] > 0.02)
        .count();
    let differ = (all.picture.iter().zip(&some.picture))
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let largest = (all.picture.iter().zip(&some.picture))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let Some((before, after)) = some.triangles else {
        assert!(!some.can_list, "{}: no lists", case.name);
        say(format_args!("{}: this device has no lists", case.name));
        assert_eq!(differ, 0, "{}: off by {largest}", case.name);
        return None;
    };
    say(format_args!(
        "{}: {before} triangles before, {after} after; {} samples lit before, {} after; {differ} \
         of {} values differ, by {largest} at most; {hair} pixels of hair",
        case.name,
        all.lit,
        some.lit,
        all.picture.len()
    ));
    assert_eq!(before, RIBBONS * (STEPS - 1) * 2 * 2);
    assert!(hair > 300, "{}: no hair in the picture", case.name);
    assert_eq!(differ, 0, "{}: off by {largest}", case.name);
    assert!(after * 3 > before, "{}: too few triangles", case.name);
    let left = [
        after as f32 / before as f32,
        some.lit as f32 / all.lit as f32,
    ];
    assert!(left[0] < case.most, "{}: {left:?} are left", case.name);
    assert!(
        left[1] < case.most + 0.1,
        "{}: {left:?} are left",
        case.name
    );
    Some(some)
}

#[test]
fn the_picture_is_the_same_from_the_triangles_a_pixel_reads() {
    let Some((_, software)) = engine() else {
        say(format_args!("skipped, no adapter"));
        return;
    };
    if bloom_shared::renderer::scene_shading_reduced() {
        say(format_args!("skipped, the reduced scene shading has none"));
        return;
    }
    let moving = Case {
        name: "moving, two joints, a shape",
        turning: 0.13,
        joints: true,
        shape: 0.8,
        ..PLAIN
    };
    let cases = [
        moving,
        PLAIN,
        Case {
            name: "side",
            eye: [0.6, 0.02, 0.0],
            ..PLAIN
        },
        Case {
            name: "behind",
            eye: [0.0, 0.1, -0.6],
            ..PLAIN
        },
        Case {
            name: "moving, one joint",
            turning: 0.13,
            ..PLAIN
        },
        Case {
            name: "two joints, side",
            eye: [0.5, 0.2, 0.3],
            joints: true,
            ..PLAIN
        },
        Case {
            name: "a shape, one joint",
            shape: 1.0,
            ..PLAIN
        },
        Case {
            name: "far from the origin",
            at: [43.0, 2.0, -61.0],
            // World positions are rounded more there, so more triangles count for both faces.
            most: 0.75,
            ..moving
        },
        Case {
            name: "small, few rows",
            eye: [0.3, 0.1, 1.6],
            spacing: 8.0,
            rows: 3.0,
            // A row is a third of a ribbon, and the twist at its end is within one of most of it.
            most: 0.9,
            ..moving
        },
    ];
    // A software adapter takes long for each.
    let count = if software { 1 } else { cases.len() };
    for case in &cases[..count] {
        same_picture(case);
    }
}

/// Skinned round centres of its own the hair lies elsewhere, and the lists follow it there.
#[test]
fn hair_with_centres_of_its_own_looks_the_same_too() {
    let Some((_, software)) = engine() else {
        say(format_args!("skipped, no adapter"));
        return;
    };
    if software || bloom_shared::renderer::scene_shading_reduced() {
        say(format_args!("centres: skipped, a software adapter"));
        return;
    }
    for shape in [0.0, 0.8] {
        let linear = Case {
            name: "centres",
            turning: 0.13,
            joints: true,
            shape,
            ..PLAIN
        };
        let centred = Case {
            centres: true,
            ..linear
        };
        let (Some(one), Some(other)) = (same_picture(&centred), show(&linear, true)) else {
            return;
        };
        assert!(one.picture != other.picture, "the centres change nothing");
    }
}
