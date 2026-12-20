//! A one-cluster virtual-geometry square for the shadow picture tests
//! (`virtual_geometry_shadow_runtime.rs`, `virtual_geometry_tile_page_shadows.rs`):
//! its archive, the same square as an ordinary mesh, and the pictures'
//! comparison. Included with `#[path]`; not a test of its own.

#![allow(dead_code)]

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
    GpuVirtualGeometryConfig, GpuVirtualTraversalConfig, VirtualGeometryAsset, VirtualMeshId,
};
use std::sync::Arc;

/// The square's side, in metres.
pub const SIDE: f32 = 1.5;

/// The square in its own space: corners (0,0,0) to (SIDE,0,SIDE), facing +y.
pub const QUAD: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [SIDE, 0.0, 0.0],
    [SIDE, 0.0, SIDE],
    [0.0, 0.0, SIDE],
];
pub const QUAD_INDICES: [u32; 6] = [0, 2, 1, 0, 3, 2];

pub fn vertex(position: [f32; 3], normal: [f32; 3]) -> Vertex3D {
    Vertex3D {
        position,
        normal,
        color: [0.8, 0.8, 0.8, 1.0],
        uv: [position[0], position[2]],
        tangent: [1.0, 0.0, 0.0, 1.0],
        ..Default::default()
    }
}

pub fn mesh(vertices: Vec<Vertex3D>, indices: Vec<u32>) -> MeshData {
    MeshData {
        material_name: None,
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
        roughness_factor: 1.0,
        emissive_factor: [0.0; 3],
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

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(bytes: &mut Vec<u8>, value: f32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

/// A one-cluster, one-page archive of [`QUAD`], double-sided, in the
/// version 1 (float32) vertex layout.
pub fn quad_archive(source_sha256: [u8; 32]) -> VirtualGeometryAsset {
    let mut payload = Vec::new();
    for position in QUAD {
        for value in position
            .into_iter()
            .chain([0.0, 1.0, 0.0])
            .chain([1.0, 0.0, 0.0, 1.0])
            .chain([position[0], position[2]])
            .chain([0.0, 0.0])
            .chain([0.8, 0.8, 0.8, 1.0])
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

    // The cluster: mesh 0, primitive 0, default material, a coarse root.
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

pub fn take_rgba(renderer: &mut Renderer) -> Vec<u8> {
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

/// Mean absolute difference over RGB (0-255) and the share of pixels whose
/// largest channel difference is above `threshold`.
pub fn difference(a: &[u8], b: &[u8], threshold: u8) -> (f64, f64) {
    let mut sum = 0u64;
    let mut over = 0usize;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let deltas = [0, 1, 2].map(|c| pa[c].abs_diff(pb[c]));
        sum += deltas.iter().map(|&d| u64::from(d)).sum::<u64>();
        if deltas.into_iter().max().unwrap_or(0) > threshold {
            over += 1;
        }
    }
    let pixels = a.len() / 4;
    (
        sum as f64 / (pixels * 3) as f64,
        over as f64 / pixels as f64,
    )
}

/// Enable virtual geometry with a pool for the square; false (and why, on
/// stderr) where this device or start-up mode has none.
pub fn enable(renderer: &mut Renderer) -> bool {
    let report: serde_json::Value =
        serde_json::from_str(&renderer.renderer_capability_report_json())
            .expect("capability report is JSON");
    if report["runtime_support"]["gpu_driven"]["visibility_buffer_runtime"]["enabled"] != true {
        eprintln!("skip: visibility shading unavailable on this device");
        return false;
    }
    if let Err(error) = renderer.enable_virtual_geometry(
        GpuVirtualGeometryConfig {
            capacity_bytes: u64::from(MIN_PAGE_BYTES) * 2,
            page_stride_bytes: MIN_PAGE_BYTES,
            max_meshes: 2,
            max_page_records: 4,
            max_cluster_records: 4,
            max_clusters_per_group: 4,
            max_hierarchy_levels: 4,
            max_upload_bytes_per_frame: u64::from(MIN_PAGE_BYTES) * 2,
            max_upload_pages_per_frame: 2,
            max_evictions_per_frame: 1,
        },
        GpuVirtualTraversalConfig {
            max_instances: 4,
            max_selected_clusters: 64,
            max_page_requests: 4,
        },
    ) {
        eprintln!("skip: virtual geometry unavailable ({error})");
        return false;
    }
    true
}

/// The square registered with the pool and its material bound; and its
/// vertices, for the same square as an ordinary node.
pub fn register(renderer: &mut Renderer) -> (VirtualMeshId, Vec<Vertex3D>) {
    let source_hash = [7; 32];
    let asset = Arc::new(quad_archive(source_hash));
    let queue = renderer.queue.clone();
    let virtual_mesh = renderer
        .virtual_geometry_pool_mut()
        .expect("enabled")
        .register_mesh(&queue, asset)
        .expect("the square registers");
    let quad_vertices: Vec<Vertex3D> = QUAD.iter().map(|&p| vertex(p, [0.0, 1.0, 0.0])).collect();
    let model = ModelData {
        meshes: vec![Arc::new(mesh(quad_vertices.clone(), QUAD_INDICES.to_vec()))],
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
    renderer
        .bind_model_virtual_materials(virtual_mesh, &model)
        .expect("the square's material binds");
    (virtual_mesh, quad_vertices)
}

/// Write a picture (RGBA rows) as a PPM into `BLOOM_VG_SHADOW_PICTURES`, if set.
pub fn keep(name: &str, width: u32, height: u32, pixels: &[u8]) {
    let Some(directory) = std::env::var_os("BLOOM_VG_SHADOW_PICTURES") else {
        return;
    };
    let path = std::path::Path::new(&directory).join(format!("{name}.ppm"));
    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    for pixel in pixels.chunks_exact(4) {
        ppm.extend_from_slice(&pixel[..3]);
    }
    std::fs::write(path, ppm).expect("write picture");
}
