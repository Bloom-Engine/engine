//! Virtual geometry shaded in material buckets (no texture binding arrays:
//! WebGPU, low-end Android) gives the same picture as tier A's binding array.
//!
//! Eight squares, each its own virtual mesh and material, lie on the ground
//! under an oblique camera: base colour, normal, metallic-roughness, emissive
//! and occlusion textures in different combinations, two squares sharing
//! textures, one untextured, one with all five. Each path renders in a child
//! process of its own (the start-up mode is read once):
//!
//! - tier A, with the primitive index (the reference);
//! - buckets (`BLOOM_VIRTUAL_MATERIAL_BUCKETS=1`), with the primitive index;
//! - buckets without the primitive index (`BLOOM_VISIBILITY_NO_PRIMITIVE_INDEX`
//!   too), the browser's and the low-end phones' combination.
//!
//! `BLOOM_VG_BUCKET_PICTURES=<dir>` writes the three pictures there.

use bloom_geometry_format::{
    sha256, CLUSTER_RECORD_BYTES, ENDIAN_TAG, FLAG_COARSE_ROOT, FLAG_DOUBLE_SIDED, HEADER_BYTES,
    MAGIC, MIN_PAGE_BYTES, NO_RELATION, PAGE_RECORD_BYTES, VERSION,
};
use bloom_shared::gpu;
use bloom_shared::models::{
    MaterialAlphaMode, MaterialLayeredPbr, MaterialTransmission, MeshData, ModelData,
    ModelPrimitiveSource,
};
use bloom_shared::renderer::{Renderer, Vertex3D};
use bloom_shared::virtual_geometry::{
    GpuVirtualGeometryConfig, GpuVirtualInstance, GpuVirtualTraversalConfig, VirtualGeometryAsset,
};
use std::sync::Arc;

#[path = "support/warp.rs"]
mod warp;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 200;
const SIDE: f32 = 1.5;
const SQUARES: usize = 8;
const QUAD: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [SIDE, 0.0, 0.0],
    [SIDE, 0.0, SIDE],
    [0.0, 0.0, SIDE],
];
const QUAD_INDICES: [u32; 6] = [0, 2, 1, 0, 3, 2];
const CHILD: &str = "BLOOM_VG_BUCKET_CHILD";

fn vertex(position: [f32; 3]) -> Vertex3D {
    Vertex3D {
        position,
        normal: [0.0, 1.0, 0.0],
        color: [1.0; 4],
        uv: [position[0], position[2]],
        tangent: [1.0, 0.0, 0.0, 1.0],
        ..Default::default()
    }
}

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(bytes: &mut Vec<u8>, value: f32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// A one-cluster, one-page archive of [`QUAD`] (float32 vertices), UV equal
/// to the square's x and z, so textures repeat 1.5 times across it.
fn quad_archive(source_sha256: [u8; 32]) -> VirtualGeometryAsset {
    let mut payload = Vec::new();
    for position in QUAD {
        for value in position
            .into_iter()
            .chain([0.0, 1.0, 0.0])
            .chain([1.0, 0.0, 0.0, 1.0])
            .chain([position[0], position[2]])
            .chain([0.0, 0.0])
            .chain([1.0, 1.0, 1.0, 1.0])
        {
            payload.extend_from_slice(&value.to_le_bytes());
        }
    }
    let index_offset = payload.len() as u64;
    payload.extend(QUAD_INDICES.iter().map(|&index| index as u8));
    payload.resize(payload.len().div_ceil(16) * 16, 0);
    let payload_hash = sha256(&payload);
    let page_table_offset = HEADER_BYTES + CLUSTER_RECORD_BYTES;
    let compatibility_table_offset = page_table_offset + PAGE_RECORD_BYTES;
    let payload_offset = compatibility_table_offset;
    let file_bytes = payload_offset + payload.len();
    let mut bytes = Vec::with_capacity(file_bytes);
    bytes.extend_from_slice(&MAGIC);
    push_u32(&mut bytes, VERSION);
    push_u32(&mut bytes, HEADER_BYTES as u32);
    push_u32(&mut bytes, ENDIAN_TAG);
    push_u32(&mut bytes, 0);
    bytes.extend_from_slice(&source_sha256);
    bytes.extend_from_slice(&payload_hash);
    push_u32(&mut bytes, 1);
    push_u32(&mut bytes, 1);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 0);
    push_u64(&mut bytes, HEADER_BYTES as u64);
    push_u64(&mut bytes, page_table_offset as u64);
    push_u64(&mut bytes, compatibility_table_offset as u64);
    push_u64(&mut bytes, payload_offset as u64);
    push_u64(&mut bytes, payload.len() as u64);
    push_u64(&mut bytes, file_bytes as u64);
    push_u32(&mut bytes, MIN_PAGE_BYTES);
    push_u32(&mut bytes, 0);

    // The cluster: mesh 0, primitive 0, material 0, a coarse root.
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, FLAG_COARSE_ROOT | FLAG_DOUBLE_SIDED);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, QUAD.len() as u32);
    push_u32(&mut bytes, QUAD_INDICES.len() as u32 / 3);
    push_u32(&mut bytes, 0);
    push_u64(&mut bytes, 0);
    push_u64(&mut bytes, index_offset);
    for value in [0.0, 0.0, 0.0, SIDE, 0.0, SIDE] {
        push_f32(&mut bytes, value);
    }
    for value in [SIDE * 0.5, 0.0, SIDE * 0.5] {
        push_f32(&mut bytes, value);
    }
    push_f32(&mut bytes, SIDE * std::f32::consts::FRAC_1_SQRT_2);
    for value in [0.0, 1.0, 0.0] {
        push_f32(&mut bytes, value);
    }
    push_f32(&mut bytes, -1.0);
    push_f32(&mut bytes, 0.0);
    push_u32(&mut bytes, NO_RELATION);
    push_u32(&mut bytes, NO_RELATION);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 72);
    push_u32(&mut bytes, 0);
    assert_eq!(bytes.len(), page_table_offset);

    push_u64(&mut bytes, 0);
    push_u32(&mut bytes, payload.len() as u32);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 1);
    push_u32(&mut bytes, 0);
    bytes.extend_from_slice(&payload_hash);
    push_u64(&mut bytes, 0);
    assert_eq!(bytes.len(), payload_offset);
    bytes.extend_from_slice(&payload);
    VirtualGeometryAsset::from_bytes(bytes).expect("the square's archive is valid")
}

/// A 32x32 pattern: stripes of `period` texels between two colours, so
/// sampling position and mip level both show in the picture.
fn pattern(a: [u8; 4], b: [u8; 4], period: usize, diagonal: bool) -> Vec<u8> {
    let mut data = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32 {
        for x in 0..32 {
            let t = if diagonal { x + y } else { x };
            data.extend_from_slice(if (t / period) % 2 == 0 { &a } else { &b });
        }
    }
    data
}

/// A normal map of ridges along x.
fn ridges() -> Vec<u8> {
    let mut data = Vec::with_capacity(32 * 32 * 4);
    for _y in 0..32 {
        for x in 0..32 {
            let slope = ((x as f32 / 32.0) * std::f32::consts::TAU * 2.0).sin() * 0.6;
            let n = [slope, 0.0, 1.0];
            let len = (n[0] * n[0] + n[2] * n[2]).sqrt();
            data.extend_from_slice(&[
                ((n[0] / len * 0.5 + 0.5) * 255.0) as u8,
                128,
                ((n[2] / len * 0.5 + 0.5) * 255.0) as u8,
                255,
            ]);
        }
    }
    data
}

#[derive(Default, Clone, Copy)]
struct Textures {
    base: Option<u32>,
    normal: Option<u32>,
    metal_rough: Option<u32>,
    emissive: Option<u32>,
    occlusion: Option<u32>,
}

fn mesh(textures: Textures, metallic: f32, roughness: f32) -> MeshData {
    MeshData {
        material_name: None,
        vertices: QUAD.iter().map(|&p| vertex(p)).collect::<Vec<_>>().into(),
        secondary_tex_coords: None,
        fabric: None,
        indices: QUAD_INDICES.to_vec(),
        texture_idx: textures.base,
        normal_texture_idx: textures.normal,
        metallic_roughness_texture_idx: textures.metal_rough,
        specular_glossiness_factor: None,
        emissive_texture_idx: textures.emissive,
        occlusion_texture_idx: textures.occlusion,
        metallic_factor: metallic,
        roughness_factor: roughness,
        emissive_factor: if textures.emissive.is_some() {
            [0.6, 0.6, 0.6]
        } else {
            [0.0; 3]
        },
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: MaterialTransmission::default(),
        layered_pbr: MaterialLayeredPbr::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

fn take_rgba(renderer: &mut Renderer) -> Vec<u8> {
    let (_, _, mut pixels) = renderer
        .screenshot_data
        .take()
        .expect("the frame produced a screenshot");
    if matches!(
        renderer.surface_format(),
        gpu::TextureFormat::Bgra8Unorm | gpu::TextureFormat::Bgra8UnormSrgb
    ) {
        for pixel in pixels.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
    }
    pixels
}

/// The child: render the squares and write "<buckets>|<composition>\n" and
/// the picture to the path in [`CHILD`].
#[test]
fn material_bucket_child() {
    let Some(path) = std::env::var_os(CHILD) else {
        return;
    };
    unsafe { std::env::set_var("BLOOM_VISIBILITY_BUFFER", "shade") };
    unsafe { std::env::set_var("BLOOM_SKIP_SKY", "1") };
    if warp::virtual_geometry_skips() {
        std::fs::write(&path, b"skip").expect("write skip");
        return;
    }
    let mut engine =
        match bloom_shared::attach::attach_headless_engine(gpu::Backends::PRIMARY, WIDTH, HEIGHT) {
            Ok(engine) => engine,
            Err(error) if error.contains("no compatible adapter") => {
                std::fs::write(&path, b"skip").expect("write skip");
                return;
            }
            Err(error) => panic!("headless renderer failed: {error}"),
        };
    {
        let r = &mut engine.renderer;
        r.set_render_scale(1.0);
        r.set_taa_enabled(false);
        r.set_ssao_enabled(false);
        r.set_ssr_enabled(false);
        r.set_ssgi_enabled(false);
        r.set_bloom_enabled(false);
        r.set_motion_blur_enabled(false);
        r.set_sharpen_strength(0.0);
        r.set_auto_exposure(false);
        r.set_shadows_enabled(false);
    }
    let pages = SQUARES as u32;
    if engine
        .renderer
        .enable_virtual_geometry(
            GpuVirtualGeometryConfig {
                capacity_bytes: u64::from(MIN_PAGE_BYTES) * u64::from(pages),
                page_stride_bytes: MIN_PAGE_BYTES,
                max_meshes: pages,
                max_page_records: pages,
                max_cluster_records: pages,
                max_clusters_per_group: 4,
                max_hierarchy_levels: 4,
                max_upload_bytes_per_frame: u64::from(MIN_PAGE_BYTES) * u64::from(pages),
                max_upload_pages_per_frame: pages,
                max_evictions_per_frame: 1,
            },
            GpuVirtualTraversalConfig {
                max_instances: pages,
                max_selected_clusters: 64,
                max_page_requests: pages,
            },
        )
        .is_err()
    {
        std::fs::write(&path, b"skip").expect("write skip");
        return;
    }

    let r = &mut engine.renderer;
    let mut texture = |data: Vec<u8>| r.register_texture(32, 32, &data);
    let red = texture(pattern([200, 40, 30, 255], [90, 20, 10, 255], 4, false));
    let green = texture(pattern([40, 180, 60, 255], [230, 230, 200, 255], 3, true));
    let blue = texture(pattern([40, 70, 200, 255], [10, 10, 40, 255], 8, false));
    let yellow = texture(pattern([220, 200, 40, 255], [60, 50, 10, 255], 2, true));
    let grey = texture(pattern(
        [150, 150, 150, 255],
        [100, 100, 100, 255],
        5,
        false,
    ));
    let mr_a = texture(pattern([0, 40, 0, 255], [0, 230, 255, 255], 4, true));
    let mr_b = texture(pattern([0, 120, 200, 255], [0, 200, 30, 255], 6, false));
    let emissive = texture(pattern([255, 120, 0, 255], [0, 0, 0, 255], 8, true));
    let occlusion = texture(pattern([255, 255, 255, 255], [60, 60, 60, 255], 4, false));
    let normal_a = r.register_texture_kind(32, 32, &ridges(), true);
    let squares = [
        (
            Textures {
                base: Some(red),
                ..Default::default()
            },
            0.0,
            0.8,
        ),
        (
            Textures {
                base: Some(green),
                normal: Some(normal_a),
                ..Default::default()
            },
            0.0,
            0.5,
        ),
        (
            Textures {
                base: Some(blue),
                metal_rough: Some(mr_a),
                ..Default::default()
            },
            1.0,
            1.0,
        ),
        // The same texture as the first, other factors: shares its bucket.
        (
            Textures {
                base: Some(red),
                ..Default::default()
            },
            0.5,
            0.3,
        ),
        (Textures::default(), 0.0, 0.6),
        (
            Textures {
                base: Some(yellow),
                normal: Some(normal_a),
                metal_rough: Some(mr_b),
                emissive: Some(emissive),
                occlusion: Some(occlusion),
            },
            1.0,
            1.0,
        ),
        (
            Textures {
                base: Some(grey),
                normal: Some(normal_a),
                ..Default::default()
            },
            0.0,
            0.4,
        ),
        (
            Textures {
                base: Some(blue),
                metal_rough: Some(mr_b),
                ..Default::default()
            },
            1.0,
            1.0,
        ),
    ];
    let queue = engine.renderer.queue.clone();
    let mut instances = Vec::new();
    for (index, (textures, metallic, roughness)) in squares.into_iter().enumerate() {
        let source_hash = [index as u8 + 1; 32];
        let virtual_mesh = engine
            .renderer
            .virtual_geometry_pool_mut()
            .expect("enabled")
            .register_mesh(&queue, Arc::new(quad_archive(source_hash)))
            .expect("the square registers");
        let model = ModelData {
            meshes: vec![Arc::new(mesh(textures, metallic, roughness))],
            mesh_transforms: vec![bloom_shared::renderer::IDENTITY_MAT4],
            mesh_cast_shadows: vec![true],
            mesh_joints: Vec::new(),
            skin_lod: Default::default(),
            mesh_sources: vec![Some(ModelPrimitiveSource {
                mesh_index: 0,
                primitive_index: 0,
                placement_index: 0,
            })],
            source_geometry_sha256: Some(source_hash),
            bbox_min: [0.0; 3],
            bbox_max: [SIDE, 0.0, SIDE],
        };
        engine
            .renderer
            .bind_model_virtual_materials(virtual_mesh, &model)
            .expect("the square's material binds");
        let x = (index % 4) as f32 * (SIDE + 0.1) - 2.0 * (SIDE + 0.1);
        let z = (index / 4) as f32 * (SIDE + 0.1) - (SIDE + 0.1);
        let placement = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [x, 0.0, z, 1.0],
        ];
        instances.push(
            GpuVirtualInstance::with_render_state(virtual_mesh, 1, placement, placement, [1.0; 4])
                .expect("a valid placement"),
        );
    }

    let mut picture = None;
    let frames = 8;
    for frame in 0..frames {
        engine.begin_frame();
        let r = &mut engine.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 1.0);
        r.begin_mode_3d(0.0, 3.2, 4.2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.08);
        r.set_directional_light(-0.5, 1.0, 0.3, 255.0, 240.0, 220.0, 0.6);
        r.submit_virtual_geometry_current_view(&instances, 1.0)
            .expect("the virtual submission is bounded");
        r.screenshot_requested = frame + 1 == frames;
        engine.end_frame();
        if frame + 1 == frames {
            picture = Some(take_rgba(&mut engine.renderer));
        }
    }
    let report: serde_json::Value =
        serde_json::from_str(&engine.renderer.renderer_capability_report_json())
            .expect("capability report");
    let composition = report["runtime_support"]["gpu_driven"]["visibility_buffer_runtime"]
        ["composition"]
        .as_str()
        .unwrap_or("?")
        .to_owned();
    let buckets = engine
        .renderer
        .virtual_geometry_material_buckets()
        .map_or("none".to_owned(), |count| count.to_string());
    let mut bytes = format!("{buckets}|{composition}\n").into_bytes();
    bytes.extend(picture.expect("a picture"));
    std::fs::write(&path, bytes).expect("write the picture");
}

fn run_child(
    directory: &std::path::Path,
    name: &str,
    env: &[(&str, &str)],
) -> Option<(String, Vec<u8>)> {
    let out = directory.join(name);
    let mut command = std::process::Command::new(std::env::current_exe().expect("test binary"));
    command
        .args(["--exact", "material_bucket_child", "--nocapture"])
        .env(CHILD, &out)
        .env_remove("BLOOM_VIRTUAL_MATERIAL_BUCKETS")
        .env_remove("BLOOM_VISIBILITY_NO_PRIMITIVE_INDEX");
    for (key, value) in env {
        command.env(key, value);
    }
    let status = command.status().expect("run the child");
    assert!(status.success(), "the {name} child failed");
    let bytes = std::fs::read(&out).expect("the child's picture");
    if bytes == b"skip" {
        return None;
    }
    let split = bytes.iter().position(|b| *b == b'\n').expect("header");
    Some((
        String::from_utf8_lossy(&bytes[..split]).into_owned(),
        bytes[split + 1..].to_vec(),
    ))
}

/// Largest channel difference over RGB, and the number of pixels that differ.
fn difference(a: &[u8], b: &[u8]) -> (u8, usize) {
    let mut largest = 0;
    let mut differing = 0;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let delta = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        largest = largest.max(delta);
        differing += usize::from(delta > 0);
    }
    (largest, differing)
}

#[test]
fn material_buckets_draw_what_the_binding_array_draws() {
    if std::env::var_os(CHILD).is_some() {
        return;
    }
    let directory = std::env::temp_dir().join(format!("bloom-vg-buckets-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("bucket folder");
    let Some((reference_header, reference)) = run_child(&directory, "binding-array", &[]) else {
        eprintln!("skip: no virtual geometry on this device");
        return;
    };
    let (buckets_header, buckets) = run_child(
        &directory,
        "buckets",
        &[("BLOOM_VIRTUAL_MATERIAL_BUCKETS", "1")],
    )
    .expect("the bucket child ran where the reference did");
    let (web_header, web) = run_child(
        &directory,
        "buckets-virtual-only",
        &[
            ("BLOOM_VIRTUAL_MATERIAL_BUCKETS", "1"),
            ("BLOOM_VISIBILITY_NO_PRIMITIVE_INDEX", "1"),
        ],
    )
    .expect("the virtual-only bucket child ran");
    eprintln!(
        "reference {reference_header}; buckets {buckets_header}; virtual-only buckets {web_header}"
    );
    if let Some(folder) = std::env::var_os("BLOOM_VG_BUCKET_PICTURES") {
        for (name, pixels) in [
            ("binding-array", &reference),
            ("buckets", &buckets),
            ("buckets-virtual-only", &web),
        ] {
            let mut ppm = format!("P6\n{WIDTH} {HEIGHT}\n255\n").into_bytes();
            for pixel in pixels.chunks_exact(4) {
                ppm.extend_from_slice(&pixel[..3]);
            }
            std::fs::write(
                std::path::Path::new(&folder).join(format!("{name}.ppm")),
                ppm,
            )
            .expect("write picture");
        }
    }
    let _ = std::fs::remove_dir_all(&directory);
    if reference_header.starts_with("none|") {
        // The device has binding arrays: the reference is tier A, the forced
        // children are buckets.
        let count: usize = buckets_header
            .split('|')
            .next()
            .and_then(|count| count.parse().ok())
            .expect("the forced child drew with buckets");
        assert!(
            count >= 3,
            "the squares' materials take several buckets, got {count}"
        );
        assert!(web_header.ends_with("virtual-only+forward"), "{web_header}");
    } else {
        eprintln!("this device has no binding arrays: every child drew with buckets");
    }
    // The squares are in the picture, and they differ from each other.
    let lit = reference
        .chunks_exact(4)
        .filter(|pixel| pixel[0].max(pixel[1]).max(pixel[2]) > 8)
        .count() as f64
        / (reference.len() / 4) as f64;
    let colours: std::collections::BTreeSet<[u8; 3]> = reference
        .chunks_exact(4)
        .map(|pixel| [pixel[0] / 32, pixel[1] / 32, pixel[2] / 32])
        .collect();
    eprintln!("lit {:.1} %, {} colour cells", lit * 100.0, colours.len());
    assert!(lit > 0.15, "the picture is mostly empty");
    assert!(colours.len() > 20, "the squares' textures do not show");
    for (name, pixels) in [("buckets", &buckets), ("virtual-only buckets", &web)] {
        let (largest, differing) = difference(&reference, pixels);
        eprintln!("{name} against the binding array: largest difference {largest}, {differing} pixels differ");
        assert_eq!(
            differing, 0,
            "{name} differ from the binding array: {differing} pixels, up to {largest}"
        );
    }
}
