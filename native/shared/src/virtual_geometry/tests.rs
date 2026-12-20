#[cfg(not(target_arch = "wasm32"))]
use super::decode::VIRTUAL_GEOMETRY_DECODE_WGSL;
#[cfg(not(target_arch = "wasm32"))]
use super::traversal::select_cpu_reference;
use super::*;
use crate::gpu;
use bloom_geometry_format::{
    hex_hash, sha256, CompatibilityReason, GeometryArchive, PageRecord, CLUSTER_RECORD_BYTES,
    COMPATIBILITY_RECORD_BYTES, ENDIAN_TAG, FLAG_ALPHA_MASKED, FLAG_COARSE_ROOT, HEADER_BYTES,
    MAGIC, MIN_PAGE_BYTES, NO_RELATION, PAGE_RECORD_BYTES, QUANTIZED_VERSION, VERSION,
};
use std::sync::Arc;
#[path = "gpu_hierarchy_tests.rs"]
mod gpu_hierarchy_tests;
#[cfg(not(target_arch = "wasm32"))]
const VIRTUAL_GEOMETRY_DECODE_PROBE_WGSL: &str =
    include_str!("../../shaders/virtual_geometry/decode_probe.wgsl");
#[path = "gpu_pool_budget_tests.rs"]
mod gpu_pool_budget_tests;
#[path = "hiz_tests.rs"]
mod hiz_tests;
#[path = "proxy_tests.rs"]
mod proxy_tests;
#[cfg(not(target_arch = "wasm32"))]
#[path = "shadow_raster_tests.rs"]
mod shadow_raster_tests;
#[path = "shadow_tests.rs"]
mod shadow_tests;
#[path = "source_routing_tests.rs"]
mod source_routing_tests;
#[cfg(not(target_arch = "wasm32"))]
#[path = "store_tests.rs"]
mod store_tests;
#[path = "streaming_tests.rs"]
mod streaming_tests;
#[cfg(not(target_arch = "wasm32"))]
#[path = "temporal_material_tests.rs"]
mod temporal_material_tests;
#[cfg(not(target_arch = "wasm32"))]
#[path = "virtual_visibility_tests.rs"]
mod virtual_visibility_tests;
fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_u16(bytes: &mut Vec<u8>, value: u16) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_i16(bytes: &mut Vec<u8>, value: i16) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(bytes: &mut Vec<u8>, value: f32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_f32x3(bytes: &mut Vec<u8>, value: [f32; 3]) {
    for component in value {
        push_f32(bytes, component);
    }
}

fn align_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

fn metadata_only_archive() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(HEADER_BYTES);
    bytes.extend_from_slice(&MAGIC);
    push_u32(&mut bytes, VERSION);
    push_u32(&mut bytes, HEADER_BYTES as u32);
    push_u32(&mut bytes, ENDIAN_TAG);
    push_u32(&mut bytes, 0);
    bytes.extend_from_slice(&sha256(b"source"));
    bytes.extend_from_slice(&sha256(&[]));
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 0);
    push_u32(&mut bytes, 0);
    for _ in 0..4 {
        push_u64(&mut bytes, HEADER_BYTES as u64);
    }
    push_u64(&mut bytes, 0);
    push_u64(&mut bytes, HEADER_BYTES as u64);
    push_u32(&mut bytes, MIN_PAGE_BYTES);
    push_u32(&mut bytes, 0);
    assert_eq!(bytes.len(), HEADER_BYTES);
    bytes
}

fn cluster(
    page_index: u32,
    lod_level: u32,
    parent: u32,
    first_child: u32,
    child_count: u32,
    coarse_root: bool,
) -> ClusterRecord {
    ClusterRecord {
        mesh_index: 0,
        primitive_index: 0,
        material_index: None,
        flags: if coarse_root { FLAG_COARSE_ROOT } else { 0 },
        page_index,
        vertex_count: 3,
        triangle_count: 1,
        lod_level,
        vertex_offset: 0,
        index_offset: 216,
        aabb_min: [0.0; 3],
        aabb_max: [1.0; 3],
        sphere_center: [0.5; 3],
        sphere_radius: 1.0,
        normal_cone_axis: [0.0, 0.0, 1.0],
        normal_cone_cutoff: -1.0,
        geometric_error: lod_level as f32,
        parent,
        parent_count: u32::from(parent != NO_RELATION),
        first_child,
        child_count,
        vertex_stride: 72,
    }
}

fn page(payload_offset: u64, first_cluster: u32, cluster_count: u32) -> PageRecord {
    PageRecord {
        payload_offset,
        payload_bytes: 100,
        first_cluster,
        cluster_count,
        sha256: [0; 32],
    }
}

fn hierarchy_archive() -> GeometryArchive {
    GeometryArchive {
        format_version: VERSION,
        vertex_encoding: VertexEncoding::Float32,
        source_sha256: [1; 32],
        payload_sha256: [2; 32],
        page_budget_bytes: MIN_PAGE_BYTES,
        file_payload_offset: 0,
        clusters: vec![
            cluster(0, 2, NO_RELATION, 2, 1, true),
            cluster(0, 2, NO_RELATION, 3, 1, true),
            cluster(1, 1, 0, 4, 2, false),
            cluster(2, 1, 1, 6, 2, false),
            cluster(3, 0, 2, NO_RELATION, 0, false),
            cluster(3, 0, 2, NO_RELATION, 0, false),
            cluster(4, 0, 3, NO_RELATION, 0, false),
            cluster(4, 0, 3, NO_RELATION, 0, false),
        ],
        pages: vec![
            page(0, 0, 2),
            page(100, 2, 1),
            page(200, 3, 1),
            page(300, 4, 2),
            page(400, 6, 2),
        ],
        compatibility: vec![CompatibilityRecord {
            mesh_index: 7,
            primitive_index: 0,
            reason: CompatibilityReason::Skinned,
            detail: 0,
        }],
    }
}

fn hierarchy_asset(archive: GeometryArchive) -> Arc<VirtualGeometryAsset> {
    Arc::new(VirtualGeometryAsset::from_bytes(encode_archive(archive)).unwrap())
}

fn branching_hierarchy_archive() -> GeometryArchive {
    let mut clusters = vec![
        cluster(0, 2, NO_RELATION, 2, 4, true),
        cluster(0, 2, NO_RELATION, 2, 4, true),
        cluster(1, 1, 0, 6, 2, false),
        cluster(1, 1, 0, 6, 2, false),
        cluster(2, 1, 0, 8, 2, false),
        cluster(2, 1, 0, 8, 2, false),
        cluster(3, 0, 2, NO_RELATION, 0, false),
        cluster(3, 0, 2, NO_RELATION, 0, false),
        cluster(4, 0, 4, NO_RELATION, 0, false),
        cluster(4, 0, 4, NO_RELATION, 0, false),
    ];
    for child in &mut clusters[2..6] {
        child.parent_count = 2;
    }
    for leaf in &mut clusters[6..8] {
        leaf.parent_count = 2;
    }
    for leaf in &mut clusters[8..10] {
        leaf.parent_count = 2;
    }
    GeometryArchive {
        format_version: VERSION,
        vertex_encoding: VertexEncoding::Float32,
        source_sha256: [3; 32],
        payload_sha256: [4; 32],
        page_budget_bytes: MIN_PAGE_BYTES,
        file_payload_offset: 0,
        clusters,
        pages: vec![
            page(0, 0, 2),
            page(100, 2, 2),
            page(200, 4, 2),
            page(300, 6, 2),
            page(400, 8, 2),
        ],
        compatibility: Vec::new(),
    }
}

fn split_leaf_group_archive() -> GeometryArchive {
    let mut archive = hierarchy_archive();
    archive.clusters[5].page_index = 4;
    archive.clusters[6].page_index = 5;
    archive.clusters[7].page_index = 5;
    archive.pages = vec![
        page(0, 0, 2),
        page(100, 2, 1),
        page(200, 3, 1),
        page(300, 4, 1),
        page(400, 5, 1),
        page(500, 6, 2),
    ];
    archive
}

fn large_intermediate_page_archive() -> GeometryArchive {
    let mut archive = hierarchy_archive();
    archive.clusters[2].vertex_count = 48;
    archive
}

fn encode_archive(mut archive: GeometryArchive) -> Vec<u8> {
    let mut payload = Vec::new();
    for (page_index, page) in archive.pages.iter_mut().enumerate() {
        let page_start = payload.len();
        let cluster_start = page.first_cluster as usize;
        let cluster_end = cluster_start + page.cluster_count as usize;
        for cluster in &mut archive.clusters[cluster_start..cluster_end] {
            cluster.page_index = page_index as u32;
            cluster.vertex_offset = payload.len() as u64;
            cluster.vertex_stride = archive.vertex_encoding.stride();
            for vertex_index in 0..cluster.vertex_count {
                let position = match vertex_index % 3 {
                    0 => [0.0, 0.0, 0.0],
                    1 => [1.0, 0.0, 0.0],
                    _ => [0.0, 1.0, 0.0],
                };
                encode_test_vertex(&mut payload, position, archive.vertex_encoding);
            }
            cluster.index_offset = payload.len() as u64;
            payload.extend_from_slice(&[0, 1, 2]);
            payload.resize(align_up(payload.len(), 16), 0);
        }
        page.payload_offset = page_start as u64;
        page.payload_bytes = (payload.len() - page_start) as u32;
        page.sha256 = sha256(&payload[page_start..]);
    }
    archive.payload_sha256 = sha256(&payload);

    let page_table_offset = HEADER_BYTES + archive.clusters.len() * CLUSTER_RECORD_BYTES;
    let compatibility_table_offset = page_table_offset + archive.pages.len() * PAGE_RECORD_BYTES;
    let payload_offset = align_up(
        compatibility_table_offset + archive.compatibility.len() * COMPATIBILITY_RECORD_BYTES,
        16,
    );
    let file_bytes = payload_offset + payload.len();
    let mut bytes = Vec::with_capacity(file_bytes);
    bytes.extend_from_slice(&MAGIC);
    push_u32(&mut bytes, archive.format_version);
    push_u32(&mut bytes, HEADER_BYTES as u32);
    push_u32(&mut bytes, ENDIAN_TAG);
    push_u32(&mut bytes, 0);
    bytes.extend_from_slice(&archive.source_sha256);
    bytes.extend_from_slice(&archive.payload_sha256);
    push_u32(&mut bytes, archive.clusters.len() as u32);
    push_u32(&mut bytes, archive.pages.len() as u32);
    push_u32(&mut bytes, archive.compatibility.len() as u32);
    push_u32(&mut bytes, 0);
    push_u64(&mut bytes, HEADER_BYTES as u64);
    push_u64(&mut bytes, page_table_offset as u64);
    push_u64(&mut bytes, compatibility_table_offset as u64);
    push_u64(&mut bytes, payload_offset as u64);
    push_u64(&mut bytes, payload.len() as u64);
    push_u64(&mut bytes, file_bytes as u64);
    push_u32(&mut bytes, archive.page_budget_bytes);
    push_u32(&mut bytes, 0);

    for cluster in &archive.clusters {
        push_u32(&mut bytes, cluster.mesh_index);
        push_u32(&mut bytes, cluster.primitive_index);
        push_u32(&mut bytes, cluster.material_index.unwrap_or(u32::MAX));
        push_u32(&mut bytes, cluster.flags);
        push_u32(&mut bytes, cluster.page_index);
        push_u32(&mut bytes, cluster.vertex_count);
        push_u32(&mut bytes, cluster.triangle_count);
        push_u32(&mut bytes, cluster.lod_level);
        push_u64(&mut bytes, cluster.vertex_offset);
        push_u64(&mut bytes, cluster.index_offset);
        push_f32x3(&mut bytes, cluster.aabb_min);
        push_f32x3(&mut bytes, cluster.aabb_max);
        push_f32x3(&mut bytes, cluster.sphere_center);
        push_f32(&mut bytes, cluster.sphere_radius);
        push_f32x3(&mut bytes, cluster.normal_cone_axis);
        push_f32(&mut bytes, cluster.normal_cone_cutoff);
        push_f32(&mut bytes, cluster.geometric_error);
        push_u32(&mut bytes, cluster.parent);
        push_u32(&mut bytes, cluster.first_child);
        push_u32(&mut bytes, cluster.child_count);
        push_u32(&mut bytes, cluster.vertex_stride);
        push_u32(&mut bytes, cluster.parent_count);
    }
    for page in &archive.pages {
        push_u64(&mut bytes, page.payload_offset);
        push_u32(&mut bytes, page.payload_bytes);
        push_u32(&mut bytes, page.first_cluster);
        push_u32(&mut bytes, page.cluster_count);
        push_u32(&mut bytes, 0);
        bytes.extend_from_slice(&page.sha256);
        push_u64(&mut bytes, 0);
    }
    for record in &archive.compatibility {
        push_u32(&mut bytes, record.mesh_index);
        push_u32(&mut bytes, record.primitive_index);
        push_u32(&mut bytes, record.reason as u32);
        push_u32(&mut bytes, record.detail);
    }
    bytes.resize(payload_offset, 0);
    bytes.extend_from_slice(&payload);
    assert_eq!(bytes.len(), file_bytes);
    bytes
}

fn encode_test_vertex(output: &mut Vec<u8>, position: [f32; 3], encoding: VertexEncoding) {
    match encoding {
        VertexEncoding::Float32 => {
            for value in position
                .into_iter()
                .chain([0.0, 0.0, 1.0])
                .chain([1.0, 0.0, 0.0, 1.0])
                .chain([position[0], position[1]])
                .chain([position[0] * 0.5, position[1] * 0.5])
                .chain([1.0, 0.5, 0.25, 1.0])
            {
                push_f32(output, value);
            }
        }
        VertexEncoding::Quantized => {
            for value in position {
                push_u16(output, if value == 0.0 { 0 } else { u16::MAX });
            }
            push_i16(output, 0);
            push_i16(output, 0);
            push_i16(output, i16::MAX);
            push_i16(output, 0);
            for value in [
                position[0],
                position[1],
                position[0] * 0.5,
                position[1] * 0.5,
            ] {
                push_u16(output, half::f16::from_f32(value).to_bits());
            }
            output.extend_from_slice(&[255, 128, 64, 255]);
            push_i16(output, i16::MAX);
            push_u16(output, 1);
            push_u16(output, 0);
        }
    }
}

#[test]
fn runtime_loader_rejects_corruption_and_verifies_index_identity() {
    let bytes = metadata_only_archive();
    let identity = ArtifactIdentity {
        bytes: bytes.len() as u64,
        format_version: VERSION,
        file_sha256: sha256(&bytes),
        payload_sha256: sha256(&[]),
        source_sha256: sha256(b"source"),
    };
    let asset = VirtualGeometryAsset::from_indexed_bytes(bytes.clone(), identity).unwrap();
    assert_eq!(asset.archive().format_version, VERSION);
    assert!(asset.archive().pages.is_empty());

    let mut corrupt = bytes.clone();
    corrupt[0] ^= 1;
    assert!(VirtualGeometryAsset::from_bytes(corrupt)
        .unwrap_err()
        .to_string()
        .contains("magic"));

    let mut wrong_identity = identity;
    wrong_identity.file_sha256[0] ^= 1;
    let error = VirtualGeometryAsset::from_indexed_bytes(bytes, wrong_identity).unwrap_err();
    assert!(error.to_string().contains("artifact hash mismatch"));
    assert!(error
        .to_string()
        .contains(&hex_hash(wrong_identity.file_sha256)));
}

#[test]
fn coarse_roots_are_pinned_and_fallback_is_deterministic() {
    let asset = hierarchy_asset(hierarchy_archive());
    let mut residency = VirtualGeometryResidency::new(asset, 1_120).unwrap();
    assert_eq!(residency.pinned_upload_pages(), 0..1);
    assert!(residency.is_page_resident(0));
    assert_eq!(residency.telemetry().resident_bytes, 448);

    let root = residency.resolve_cluster(4).unwrap().unwrap();
    assert_eq!(
        root.group,
        ClusterGroup {
            first_cluster: 0,
            cluster_count: 1
        }
    );
    assert_eq!(root.fallback_levels, 2);

    let mid_a = residency.make_group_resident(2).unwrap();
    assert_eq!(mid_a.upload_pages, vec![1]);
    assert!(mid_a.evict_pages.is_empty());
    let middle = residency.resolve_cluster(4).unwrap().unwrap();
    assert_eq!(
        middle.group,
        ClusterGroup {
            first_cluster: 2,
            cluster_count: 1
        }
    );
    assert_eq!(middle.fallback_levels, 1);

    let mid_b = residency.make_group_resident(3).unwrap();
    assert_eq!(mid_b.upload_pages, vec![2]);
    assert!(mid_b.evict_pages.is_empty());
    assert_eq!(residency.telemetry().resident_bytes, 896);
    assert_eq!(
        residency.resolve_cluster(4).unwrap().unwrap().group,
        ClusterGroup {
            first_cluster: 2,
            cluster_count: 1
        }
    );

    let leaves_a = residency.make_group_resident(4).unwrap();
    assert_eq!(leaves_a.upload_pages, vec![3]);
    assert_eq!(leaves_a.evict_pages, vec![2]);
    assert_eq!(leaves_a.resident_bytes, 1_120);
    let exact = residency.resolve_cluster(5).unwrap().unwrap();
    assert_eq!(
        exact.group,
        ClusterGroup {
            first_cluster: 4,
            cluster_count: 2
        }
    );
    assert_eq!(exact.fallback_levels, 0);
    assert!(residency.telemetry().resident_bytes <= residency.telemetry().budget_bytes);
}

#[test]
fn insufficient_budgets_fail_without_mutating_residency() {
    let archive = hierarchy_archive();
    let asset = hierarchy_asset(archive.clone());
    assert_eq!(
        VirtualGeometryResidency::new(Arc::clone(&asset), 447).unwrap_err(),
        ResidencyError::RootBudgetExceeded {
            required_bytes: 448,
            budget_bytes: 447,
        }
    );

    let mut residency =
        VirtualGeometryResidency::new(hierarchy_asset(split_leaf_group_archive()), 672).unwrap();
    let before = residency.telemetry();
    let error = residency.make_group_resident(4).unwrap_err();
    assert!(matches!(
        error,
        ResidencyError::GroupBudgetExceeded {
            required_bytes: 448,
            available_bytes: 224,
            ..
        }
    ));
    assert_eq!(residency.telemetry(), before);
    assert!(residency.is_page_resident(0));
    assert!(!residency.is_page_resident(3));
    assert!(!residency.is_page_resident(4));
}

#[cfg(not(target_arch = "wasm32"))]
fn try_device() -> Option<(gpu::Device, gpu::Queue)> {
    crate::test_device::found("tests.rs: no device from try_device", try_device_or_none())
}

#[cfg(not(target_arch = "wasm32"))]
fn try_device_or_none() -> Option<(gpu::Device, gpu::Queue)> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if crate::test_device::virtual_geometry_skips(&adapter) {
        return None;
    }
    pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        label: Some("virtual_geometry_pool_test_device"),
        required_limits: gpu::Limits::downlevel_defaults(),
        ..Default::default()
    }))
    .ok()
}

#[cfg(not(target_arch = "wasm32"))]
fn try_traversal_device() -> Option<(gpu::Device, gpu::Queue)> {
    crate::test_device::found(
        "tests.rs: no device from try_traversal_device",
        try_traversal_device_or_none(),
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn try_traversal_device_or_none() -> Option<(gpu::Device, gpu::Queue)> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if crate::test_device::virtual_geometry_skips(&adapter) {
        return None;
    }
    let mut limits = gpu::Limits::downlevel_defaults();
    limits.max_storage_buffers_per_shader_stage = 8;
    let optional_indirect = gpu::Features::INDIRECT_FIRST_INSTANCE
        | gpu::Features::MULTI_DRAW_INDIRECT_COUNT
        | gpu::Features::PRIMITIVE_INDEX;
    pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        label: Some("virtual_geometry_traversal_test_device"),
        required_limits: limits,
        required_features: adapter.features() & optional_indirect,
        ..Default::default()
    }))
    .ok()
}

#[cfg(not(target_arch = "wasm32"))]
fn gpu_config(slot_count: u64) -> GpuVirtualGeometryConfig {
    GpuVirtualGeometryConfig {
        capacity_bytes: slot_count * u64::from(MIN_PAGE_BYTES),
        page_stride_bytes: MIN_PAGE_BYTES,
        max_meshes: 2,
        max_page_records: 16,
        max_cluster_records: 32,
        max_clusters_per_group: 16,
        max_hierarchy_levels: 8,
        max_upload_bytes_per_frame: 8 * u64::from(MIN_PAGE_BYTES),
        max_upload_pages_per_frame: 8,
        max_evictions_per_frame: 8,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn read_gpu_buffer(
    device: &gpu::Device,
    queue: &gpu::Queue,
    source: &gpu::Buffer,
    bytes: u64,
) -> Vec<u8> {
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("virtual_geometry_test_readback"),
        size: bytes,
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_test_readback_encoder"),
    });
    encoder.copy_buffer_to_buffer(source, 0, &readback, 0, bytes);
    queue.submit(std::iter::once(encoder.finish()));
    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(gpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    receiver
        .recv()
        .expect("virtual-geometry readback callback dropped")
        .expect("virtual-geometry readback mapping failed");
    let mapped = slice.get_mapped_range();
    let result = mapped.to_vec();
    drop(mapped);
    readback.unmap();
    result
}

#[cfg(not(target_arch = "wasm32"))]
fn traversal_config() -> GpuVirtualTraversalConfig {
    GpuVirtualTraversalConfig {
        max_instances: 4,
        max_selected_clusters: 16,
        max_page_requests: 16,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn traversal_view(target_error_pixels: f32) -> VirtualGeometryView {
    VirtualGeometryView {
        frustum_planes: [[0.0, 0.0, 0.0, 1.0]; 6],
        view_projection: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        camera_position: [0.5, 0.5, 10.0],
        projection_scale: 100.0,
        target_error_pixels,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_records<T: bytemuck::Pod>(bytes: &[u8], count: usize) -> Vec<T> {
    bytes
        .chunks_exact(std::mem::size_of::<T>())
        .take(count)
        .map(bytemuck::pod_read_unaligned)
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuDecodedVirtualVertex {
    position: [f32; 4],
    normal: [f32; 4],
    tangent: [f32; 4],
    uv0_uv1: [f32; 4],
    color: [f32; 4],
    current_world: [f32; 4],
    previous_world: [f32; 4],
    tinted_color: [f32; 4],
    world_normal: [f32; 4],
    info: [u32; 4],
}

#[cfg(not(target_arch = "wasm32"))]
const _: () = assert!(std::mem::size_of::<GpuDecodedVirtualVertex>() == 160);

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuVirtualDecodeProbeParams {
    selected_count: u32,
    max_corners: u32,
    output_capacity: u32,
    reserved: u32,
}

#[cfg(not(target_arch = "wasm32"))]
fn gpu_buffer_binding(binding: u32, buffer: &gpu::Buffer) -> gpu::BindGroupEntry<'_> {
    gpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_virtual_decode_probe(
    device: &gpu::Device,
    queue: &gpu::Queue,
    pool: &GpuVirtualGeometryPool,
    selector: &GpuVirtualHierarchySelector,
    selected_count: u32,
    max_corners: u32,
) -> Vec<GpuDecodedVirtualVertex> {
    let output_count = selected_count
        .checked_mul(max_corners)
        .expect("virtual decode probe output count overflow");
    let output_bytes =
        u64::from(output_count) * std::mem::size_of::<GpuDecodedVirtualVertex>() as u64;
    let output = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("virtual_geometry_decode_probe_output"),
        size: output_bytes,
        usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let params = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("virtual_geometry_decode_probe_params"),
        size: std::mem::size_of::<GpuVirtualDecodeProbeParams>() as u64,
        usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &params,
        0,
        bytemuck::bytes_of(&GpuVirtualDecodeProbeParams {
            selected_count,
            max_corners,
            output_capacity: output_count,
            reserved: 0,
        }),
    );

    let shader_source = [
        "@group(0) @binding(0) var<storage, read> virtual_page_words: BloomVirtualRawWords;\n",
        VIRTUAL_GEOMETRY_DECODE_WGSL,
        VIRTUAL_GEOMETRY_DECODE_PROBE_WGSL,
    ]
    .concat();
    let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("virtual_geometry_decode_probe_shader"),
        source: gpu::ShaderSource::Wgsl(shader_source.into()),
    });
    let pipeline = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
        label: Some("virtual_geometry_decode_probe_pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("decode_selected_corners"),
        compilation_options: Default::default(),
        cache: None,
    });
    let layout = pipeline.get_bind_group_layout(0);
    let bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("virtual_geometry_decode_probe_bind_group"),
        layout: &layout,
        entries: &[
            gpu_buffer_binding(0, pool.physical_buffer()),
            gpu_buffer_binding(1, pool.cluster_table_buffer()),
            gpu_buffer_binding(2, selector.selected_buffer()),
            gpu_buffer_binding(3, &output),
            gpu_buffer_binding(4, &params),
            gpu_buffer_binding(5, selector.instance_buffer()),
        ],
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_decode_probe_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("virtual_geometry_decode_probe"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(max_corners.div_ceil(32), selected_count, 1);
    }
    queue.submit(std::iter::once(encoder.finish()));
    decode_records(
        &read_gpu_buffer(device, queue, &output, output_bytes),
        output_count as usize,
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn assert_f32x4_close(actual: [f32; 4], expected: [f32; 4]) {
    for (component, expected) in actual.into_iter().zip(expected) {
        assert!(
            (component - expected).abs() <= 1.0e-5,
            "decoded component {component} did not match {expected}; actual vector was {actual:?}"
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn assert_decoded_test_vertices(
    decoded: &[GpuDecodedVirtualVertex],
    selected: &[GpuSelectedVirtualCluster],
    expected_color: [f32; 4],
) {
    let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for (selected_index, selection) in selected.iter().enumerate() {
        for (corner, position) in positions.into_iter().enumerate() {
            let vertex = decoded[selected_index * 3 + corner];
            assert_f32x4_close(
                vertex.position,
                [position[0], position[1], position[2], 1.0],
            );
            assert_f32x4_close(vertex.normal, [0.0, 0.0, 1.0, 0.0]);
            assert_f32x4_close(vertex.tangent, [1.0, 0.0, 0.0, 1.0]);
            assert_f32x4_close(
                vertex.uv0_uv1,
                [
                    position[0],
                    position[1],
                    position[0] * 0.5,
                    position[1] * 0.5,
                ],
            );
            assert_f32x4_close(vertex.color, expected_color);
            assert_f32x4_close(
                vertex.current_world,
                [position[0], position[1], position[2], 1.0],
            );
            assert_f32x4_close(
                vertex.previous_world,
                [position[0], position[1], position[2], 1.0],
            );
            assert_f32x4_close(vertex.tinted_color, expected_color);
            assert_f32x4_close(vertex.world_normal, [0.0, 0.0, 1.0, 0.0]);
            assert_eq!(
                vertex.info,
                [
                    selected_index as u32,
                    selection.cluster_table_index,
                    corner as u32,
                    corner as u32,
                ]
            );
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_traversal(
    device: &gpu::Device,
    queue: &gpu::Queue,
    pool: &GpuVirtualGeometryPool,
    selector: &GpuVirtualHierarchySelector,
    instances: &[GpuVirtualInstance],
    view: VirtualGeometryView,
) -> (
    Vec<GpuSelectedVirtualCluster>,
    Vec<GpuVirtualPageRequest>,
    GpuVirtualTraversalCounters,
) {
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_traversal_test_encoder"),
    });
    selector
        .record(queue, &mut encoder, pool, instances, view)
        .unwrap();
    queue.submit(std::iter::once(encoder.finish()));

    let counter_bytes = read_gpu_buffer(
        device,
        queue,
        selector.counter_buffer(),
        std::mem::size_of::<GpuVirtualTraversalCounters>() as u64,
    );
    let counters = bytemuck::pod_read_unaligned::<GpuVirtualTraversalCounters>(&counter_bytes);
    let selected_bytes = read_gpu_buffer(
        device,
        queue,
        selector.selected_buffer(),
        selector.selected_buffer().size(),
    );
    let request_bytes = read_gpu_buffer(
        device,
        queue,
        selector.page_request_buffer(),
        selector.page_request_buffer().size(),
    );
    let selected = decode_records(
        &selected_bytes,
        counters
            .selected_count
            .min(selector.config().max_selected_clusters) as usize,
    );
    let requests = decode_records(
        &request_bytes,
        counters
            .page_request_count
            .min(selector.config().max_page_requests) as usize,
    );
    (selected, requests, counters)
}

#[cfg(not(target_arch = "wasm32"))]
fn assert_traversal_matches_cpu(
    device: &gpu::Device,
    queue: &gpu::Queue,
    pool: &GpuVirtualGeometryPool,
    selector: &GpuVirtualHierarchySelector,
    instances: &[GpuVirtualInstance],
    view: VirtualGeometryView,
) -> (
    Vec<GpuSelectedVirtualCluster>,
    Vec<GpuVirtualPageRequest>,
    GpuVirtualTraversalCounters,
) {
    let (mut selected, mut requests, counters) =
        run_traversal(device, queue, pool, selector, instances, view);
    let mut cpu = select_cpu_reference(pool, selector.config(), instances, view).unwrap();
    selected.sort_unstable();
    requests.sort_unstable();
    cpu.selected.sort_unstable();
    cpu.requests.sort_unstable();
    assert_eq!(selected, cpu.selected);
    assert_eq!(requests, cpu.requests);
    assert_eq!(counters, cpu.counters);
    (selected, requests, counters)
}

#[cfg(not(target_arch = "wasm32"))]
fn bind_test_materials(pool: &mut GpuVirtualGeometryPool, queue: &gpu::Queue, mesh: VirtualMeshId) {
    if pool.mesh_entry(mesh).unwrap().flags & GPU_VIRTUAL_MESH_MATERIALS_BOUND != 0 {
        return;
    }
    let mut sources = pool
        .asset(mesh)
        .unwrap()
        .archive()
        .clusters
        .iter()
        .map(|cluster| cluster.material_index)
        .collect::<Vec<_>>();
    sources.sort_unstable();
    sources.dedup();
    let bindings = sources
        .into_iter()
        .enumerate()
        .map(|(index, source_material_index)| VirtualMaterialBinding {
            source_material_index,
            material_id: index as u32 + 1,
        })
        .collect::<Vec<_>>();
    pool.bind_mesh_materials(queue, mesh, &bindings).unwrap();
}

#[cfg(not(target_arch = "wasm32"))]
fn make_hierarchy_fully_resident(
    pool: &mut GpuVirtualGeometryPool,
    queue: &gpu::Queue,
    mesh: VirtualMeshId,
) {
    bind_test_materials(pool, queue, mesh);
    pool.begin_frame(2);
    for cluster in [2, 3, 4, 6] {
        pool.make_group_resident(queue, mesh, cluster).unwrap();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn assert_gpu_raw_page_decode(
    device: &gpu::Device,
    queue: &gpu::Queue,
    archive: GeometryArchive,
    expected_color: [f32; 4],
) {
    let mut pool = GpuVirtualGeometryPool::new(device, gpu_config(5)).unwrap();
    let mesh = pool.register_mesh(queue, hierarchy_asset(archive)).unwrap();
    make_hierarchy_fully_resident(&mut pool, queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(device, &pool, traversal_config()).unwrap();
    let (selected, requests, counters) = run_traversal(
        device,
        queue,
        &pool,
        &selector,
        &[GpuVirtualInstance::identity(mesh, 69)],
        traversal_view(50.0),
    );
    assert_eq!(counters.selected_count, 4);
    assert_eq!(counters.selected_overflow, 0);
    assert_eq!(counters.invalid_records, 0);
    assert_eq!(counters.missing_current_pages, 0);
    assert!(requests.is_empty());
    assert_eq!(selected.len(), 4);
    let decoded = run_virtual_decode_probe(device, queue, &pool, &selector, 4, 3);
    assert_eq!(decoded.len(), 12);
    assert_decoded_test_vertices(&decoded, &selected, expected_color);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_raw_page_vertex_decoder_matches_float32_and_quantized_archives() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping raw-page decode oracle");
        return;
    };
    assert_gpu_raw_page_decode(&device, &queue, hierarchy_archive(), [1.0, 0.5, 0.25, 1.0]);

    let mut quantized = hierarchy_archive();
    quantized.format_version = QUANTIZED_VERSION;
    quantized.vertex_encoding = VertexEncoding::Quantized;
    assert_gpu_raw_page_decode(
        &device,
        &queue,
        quantized,
        [1.0, 128.0 / 255.0, 64.0 / 255.0, 1.0],
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn run_draw_emission(
    device: &gpu::Device,
    queue: &gpu::Queue,
    pool: &GpuVirtualGeometryPool,
    selector: &GpuVirtualHierarchySelector,
    emitter: &GpuVirtualDrawEmitter,
    instances: &[GpuVirtualInstance],
    view: VirtualGeometryView,
) -> (
    Vec<GpuVirtualDrawIndirect>,
    GpuVirtualDrawEmissionState,
    GpuVirtualDispatchIndirect,
) {
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_draw_emission_test_encoder"),
    });
    selector
        .record(queue, &mut encoder, pool, instances, view)
        .unwrap();
    emitter.record(queue, &mut encoder, selector).unwrap();
    queue.submit(std::iter::once(encoder.finish()));
    let state_bytes = read_gpu_buffer(
        device,
        queue,
        emitter.state_buffer(),
        std::mem::size_of::<GpuVirtualDrawEmissionState>() as u64,
    );
    let state = bytemuck::pod_read_unaligned::<GpuVirtualDrawEmissionState>(&state_bytes);
    let dispatch_bytes = read_gpu_buffer(
        device,
        queue,
        emitter.dispatch_buffer(),
        std::mem::size_of::<GpuVirtualDispatchIndirect>() as u64,
    );
    let dispatch = bytemuck::pod_read_unaligned::<GpuVirtualDispatchIndirect>(&dispatch_bytes);
    let command_bytes = read_gpu_buffer(
        device,
        queue,
        emitter.command_buffer(),
        emitter.command_buffer().size(),
    );
    let commands = decode_records(&command_bytes, state.draw_count as usize);
    (commands, state, dispatch)
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_virtual_draw_emission_compacts_selected_clusters_into_exact_indirect_commands() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping virtual draw emission oracle");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let emitter = GpuVirtualDrawEmitter::new(&device, &selector).unwrap();
    let (commands, state, dispatch) = run_draw_emission(
        &device,
        &queue,
        &pool,
        &selector,
        &emitter,
        &[GpuVirtualInstance::identity(mesh, 71)],
        traversal_view(50.0),
    );
    assert_eq!(
        dispatch,
        GpuVirtualDispatchIndirect {
            workgroups_x: 1,
            workgroups_y: 1,
            workgroups_z: 1,
        }
    );
    assert_eq!(state.draw_count, 4);
    assert_eq!(state.batch_fallback, 0);
    assert_eq!(state.selector_selected_count, 4);
    assert_eq!(state.selector_selected_overflow, 0);
    assert_eq!(state.selector_invalid_or_missing, 0);
    assert_eq!(state.emitted_triangles, 4);
    assert_eq!(state.emitted_draws, 4);
    assert_eq!(
        commands,
        (0..4)
            .map(|draw_index| GpuVirtualDrawIndirect {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: draw_index,
            })
            .collect::<Vec<_>>()
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_virtual_draw_commands_execute_with_exact_first_instance_values() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping virtual indirect draw oracle");
        return;
    };
    if !device
        .features()
        .contains(gpu::Features::INDIRECT_FIRST_INSTANCE)
    {
        eprintln!("adapter lacks indirect first-instance — skipping virtual indirect draw oracle");
        return;
    }
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let emitter = GpuVirtualDrawEmitter::new(&device, &selector).unwrap();

    let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("virtual_geometry_indirect_draw_oracle_shader"),
        source: gpu::ShaderSource::Wgsl(
            r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) draw_id: u32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-0.24, -1.0),
        vec2<f32>(0.24, -1.0),
        vec2<f32>(0.0, 1.0),
    );
    let center_x = -0.75 + f32(instance_index) * 0.5;
    var output: VertexOutput;
    output.position = vec4<f32>(positions[vertex_index] + vec2<f32>(center_x, 0.0), 0.0, 1.0);
    output.draw_id = instance_index + 1u;
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<u32> {
    return vec4<u32>(input.draw_id, 0u, 0u, 255u);
}
"#
            .into(),
        ),
    });
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("virtual_geometry_indirect_draw_oracle_pipeline"),
        layout: None,
        vertex: gpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        primitive: gpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: gpu::MultisampleState::default(),
        fragment: Some(gpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(gpu::ColorTargetState {
                format: gpu::TextureFormat::Rgba8Uint,
                blend: None,
                write_mask: gpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    });
    let target = device.create_texture(&gpu::TextureDescriptor {
        label: Some("virtual_geometry_indirect_draw_oracle_target"),
        size: gpu::Extent3d {
            width: 4,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: gpu::TextureFormat::Rgba8Uint,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&gpu::TextureViewDescriptor::default());
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("virtual_geometry_indirect_draw_oracle_readback"),
        size: 256,
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_indirect_draw_oracle_encoder"),
    });
    selector
        .record(
            &queue,
            &mut encoder,
            &pool,
            &[GpuVirtualInstance::identity(mesh, 77)],
            traversal_view(50.0),
        )
        .unwrap();
    emitter.record(&queue, &mut encoder, &selector).unwrap();
    {
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("virtual_geometry_indirect_draw_oracle_pass"),
            color: &[Some(gpu::ColorTarget::new(
                &target_view,
                gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                gpu::StoreOp::Store,
            ))],
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&pipeline);
        if device
            .features()
            .contains(gpu::Features::MULTI_DRAW_INDIRECT_COUNT)
        {
            pass.multi_draw_indirect_count(
                emitter.command_buffer(),
                0,
                emitter.state_buffer(),
                0,
                emitter.draw_capacity(),
            );
        } else {
            pass.multi_draw_indirect(emitter.command_buffer(), 0, 4);
        }
    }
    encoder.copy_texture_to_buffer(
        gpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: gpu::Origin3d::ZERO,
            aspect: gpu::TextureAspect::All,
        },
        gpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(1),
            },
        },
        gpu::Extent3d {
            width: 4,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));
    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(gpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    receiver
        .recv()
        .expect("virtual indirect draw callback dropped")
        .expect("virtual indirect draw readback failed");
    let bytes = slice.get_mapped_range();
    for pixel in 0..4usize {
        assert_eq!(
            &bytes[pixel * 4..pixel * 4 + 4],
            &[(pixel + 1) as u8, 0, 0, 255],
            "indirect draw {pixel} did not rasterize its first_instance value"
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_virtual_draw_emission_suppresses_the_whole_batch_on_selection_overflow() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping virtual draw fallback oracle");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(
        &device,
        &pool,
        GpuVirtualTraversalConfig {
            max_instances: 1,
            max_selected_clusters: 2,
            max_page_requests: 2,
        },
    )
    .unwrap();
    let emitter = GpuVirtualDrawEmitter::new(&device, &selector).unwrap();
    let (commands, state, dispatch) = run_draw_emission(
        &device,
        &queue,
        &pool,
        &selector,
        &emitter,
        &[GpuVirtualInstance::identity(mesh, 73)],
        traversal_view(50.0),
    );
    assert!(commands.is_empty());
    assert_eq!(
        dispatch,
        GpuVirtualDispatchIndirect {
            workgroups_x: 0,
            workgroups_y: 1,
            workgroups_z: 1,
        }
    );
    assert_eq!(state.draw_count, 0);
    assert_eq!(state.batch_fallback, 1);
    assert_eq!(state.selector_selected_count, 4);
    assert_eq!(state.selector_selected_overflow, 2);
    assert_eq!(state.emitted_triangles, 0);
    assert_eq!(state.emitted_draws, 0);

    let other_selector = GpuVirtualHierarchySelector::new(
        &device,
        &pool,
        GpuVirtualTraversalConfig {
            max_instances: 1,
            max_selected_clusters: 2,
            max_page_requests: 2,
        },
    )
    .unwrap();
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_draw_emitter_identity_encoder"),
    });
    assert_eq!(
        emitter
            .record(&queue, &mut encoder, &other_selector)
            .unwrap_err(),
        VirtualGeometryDrawEmissionError::SelectorMismatch
    );

    let mut partial_pool = GpuVirtualGeometryPool::new(&device, gpu_config(3)).unwrap();
    let partial_mesh = partial_pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    bind_test_materials(&mut partial_pool, &queue, partial_mesh);
    partial_pool.begin_frame(2);
    partial_pool
        .make_group_resident(&queue, partial_mesh, 2)
        .unwrap();
    partial_pool
        .make_group_resident(&queue, partial_mesh, 3)
        .unwrap();
    let partial_selector = GpuVirtualHierarchySelector::new(
        &device,
        &partial_pool,
        GpuVirtualTraversalConfig {
            max_instances: 1,
            max_selected_clusters: 4,
            max_page_requests: 1,
        },
    )
    .unwrap();
    let partial_emitter = GpuVirtualDrawEmitter::new(&device, &partial_selector).unwrap();
    let (commands, state, _) = run_draw_emission(
        &device,
        &queue,
        &partial_pool,
        &partial_selector,
        &partial_emitter,
        &[GpuVirtualInstance::identity(partial_mesh, 79)],
        traversal_view(50.0),
    );
    assert_eq!(commands.len(), 2);
    assert_eq!(state.draw_count, 2);
    assert_eq!(state.batch_fallback, 0);
    assert_eq!(state.selector_selected_overflow, 0);
    assert_eq!(state.selector_invalid_or_missing, 0);
}
