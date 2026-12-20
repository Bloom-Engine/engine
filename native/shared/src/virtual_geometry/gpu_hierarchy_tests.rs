//! GPU hierarchy selector and GPU pool tests. Split from tests.rs.

#[allow(unused_imports)]
use super::*;
use crate::gpu;

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_matches_cpu_across_lod_and_frustum_decisions() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping hierarchy selector oracle");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let instances = [GpuVirtualInstance::identity(mesh, 17)];

    let (leaf, requests, counters) = assert_traversal_matches_cpu(
        &device,
        &queue,
        &pool,
        &selector,
        &instances,
        traversal_view(50.0),
    );
    assert_eq!(
        leaf.iter()
            .map(|record| record.cluster_table_index)
            .collect::<Vec<_>>(),
        [4, 5, 6, 7]
    );
    assert!(requests.is_empty());
    assert_eq!(counters.refined_groups, 4);
    assert_eq!(counters.fallback_groups, 0);

    let (middle, _, _) = assert_traversal_matches_cpu(
        &device,
        &queue,
        &pool,
        &selector,
        &instances,
        traversal_view(150.0),
    );
    assert_eq!(
        middle
            .iter()
            .map(|record| record.cluster_table_index)
            .collect::<Vec<_>>(),
        [2, 3]
    );

    let (coarse, _, _) = assert_traversal_matches_cpu(
        &device,
        &queue,
        &pool,
        &selector,
        &instances,
        traversal_view(250.0),
    );
    assert_eq!(
        coarse
            .iter()
            .map(|record| record.cluster_table_index)
            .collect::<Vec<_>>(),
        [0, 1]
    );

    let mut outside = traversal_view(50.0);
    outside.frustum_planes[0] = [1.0, 0.0, 0.0, -100.0];
    let (culled, requests, counters) =
        assert_traversal_matches_cpu(&device, &queue, &pool, &selector, &instances, outside);
    assert!(culled.is_empty());
    assert!(requests.is_empty());
    assert_eq!(counters.frustum_culled_groups, 2);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_follows_every_branched_child_range() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping branched hierarchy oracle");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(branching_hierarchy_archive()))
        .unwrap();
    assert_ne!(
        pool.cluster_entry(mesh, 0).unwrap().identity[3]
            & super::gpu_pool::GPU_VIRTUAL_CLUSTER_UNIFORM_CHILD_RANGE,
        0,
        "the root group should retain the uniform-child fast path"
    );
    assert_eq!(
        pool.cluster_entry(mesh, 2).unwrap().identity[3]
            & super::gpu_pool::GPU_VIRTUAL_CLUSTER_UNIFORM_CHILD_RANGE,
        0,
        "the genuinely branched group must take the complete child scan"
    );
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    pool.make_group_resident(&queue, mesh, 8).unwrap();
    assert_eq!(
        pool.protect_group_pages(mesh, 6, 1.0f32.to_bits()).unwrap(),
        4,
        "leaf feedback must retain its leaf, complete branched parent, and root pages"
    );
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let (selected, requests, counters) = assert_traversal_matches_cpu(
        &device,
        &queue,
        &pool,
        &selector,
        &[GpuVirtualInstance::identity(mesh, 171)],
        traversal_view(50.0),
    );

    assert_eq!(
        selected
            .iter()
            .map(|record| record.cluster_table_index)
            .collect::<Vec<_>>(),
        [6, 7, 8, 9]
    );
    assert!(requests.is_empty());
    assert_eq!(counters.refined_groups, 2);
    assert_eq!(counters.fallback_groups, 0);
    assert_eq!(counters.invalid_records, 0);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_refines_atomic_groups_that_straddle_frustum_planes() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping group-frustum oracle");
        return;
    };
    let mut archive = hierarchy_archive();
    for root in &mut archive.clusters[0..2] {
        root.first_child = 2;
        root.child_count = 2;
    }
    for middle in &mut archive.clusters[2..4] {
        middle.parent = 0;
        middle.parent_count = 2;
        middle.first_child = 4;
        middle.child_count = 4;
    }
    for leaf in &mut archive.clusters[4..8] {
        leaf.parent = 2;
        leaf.parent_count = 2;
    }
    archive.clusters[2].aabb_min = [-2.0, 0.0, 0.0];
    archive.clusters[2].aabb_max = [-1.0, 1.0, 1.0];
    archive.clusters[2].sphere_center = [-1.5, 0.5, 0.5];
    archive.clusters[3].aabb_min = [2.0, 0.0, 0.0];
    archive.clusters[3].aabb_max = [3.0, 1.0, 1.0];
    archive.clusters[3].sphere_center = [2.5, 0.5, 0.5];

    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(archive))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let instances = [GpuVirtualInstance::identity(mesh, 19)];
    let mut view = traversal_view(50.0);
    view.frustum_planes = [[0.0, 0.0, 0.0, 1.0]; 6];
    view.frustum_planes[0] = [1.0, 0.0, 0.0, 0.0];
    view.frustum_planes[1] = [-1.0, 0.0, 0.0, 1.0];

    let (selected, requests, counters) =
        assert_traversal_matches_cpu(&device, &queue, &pool, &selector, &instances, view);
    assert_eq!(
        selected
            .iter()
            .map(|record| record.cluster_table_index)
            .collect::<Vec<_>>(),
        [4, 5, 6, 7]
    );
    assert!(requests.is_empty());
    assert_eq!(counters.frustum_culled_groups, 0);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_fails_open_laterally_for_near_clipped_groups() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping near-clip frustum oracle");
        return;
    };
    let mut archive = hierarchy_archive();
    for cluster in &mut archive.clusters {
        cluster.aabb_min = [0.02, -0.005, -0.03];
        cluster.aabb_max = [0.03, 0.005, 0.0];
        cluster.sphere_center = [0.025, 0.0, -0.015];
        cluster.sphere_radius = 0.0175;
    }

    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(archive))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let view_projection =
        crate::renderer::mat4_perspective(60.0_f32.to_radians(), 1.0, 0.01, 1_000.0);
    let view = VirtualGeometryView {
        frustum_planes: crate::scene::extract_frustum_planes(&view_projection),
        view_projection,
        camera_position: [0.0; 3],
        projection_scale: 100.0,
        target_error_pixels: 1.0,
    };

    let near_clipped = [GpuVirtualInstance::identity(mesh, 20)];
    let (selected, requests, counters) =
        assert_traversal_matches_cpu(&device, &queue, &pool, &selector, &near_clipped, view);
    assert_eq!(
        selected
            .iter()
            .map(|record| record.cluster_table_index)
            .collect::<Vec<_>>(),
        [4, 5, 6, 7]
    );
    assert!(requests.is_empty());
    assert_eq!(counters.frustum_culled_groups, 0);

    let mut far_offscreen_model = crate::renderer::IDENTITY_MAT4;
    far_offscreen_model[3][0] = 5.0;
    far_offscreen_model[3][2] = -2.0;
    let far_offscreen = [GpuVirtualInstance::new(mesh, 21, far_offscreen_model).unwrap()];
    let (selected, requests, counters) =
        assert_traversal_matches_cpu(&device, &queue, &pool, &selector, &far_offscreen, view);
    assert!(selected.is_empty());
    assert!(requests.is_empty());
    assert_eq!(counters.frustum_culled_groups, 2);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_preserves_near_clipped_priority_order() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping near-clip priority oracle");
        return;
    };
    let mut archive = hierarchy_archive();
    for cluster in &mut archive.clusters {
        cluster.aabb_min = [0.02, -0.005, -0.03];
        cluster.aabb_max = [0.03, 0.005, 0.0];
        cluster.sphere_center = [0.025, 0.0, -0.015];
        cluster.sphere_radius = 0.0175;
    }
    archive.clusters[2].geometric_error = 1.0;
    archive.clusters[3].geometric_error = 2.0;

    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(3)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(archive))
        .unwrap();
    bind_test_materials(&mut pool, &queue, mesh);
    pool.begin_frame(2);
    pool.make_group_resident(&queue, mesh, 2).unwrap();
    pool.make_group_resident(&queue, mesh, 3).unwrap();
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let view_projection =
        crate::renderer::mat4_perspective(60.0_f32.to_radians(), 1.0, 0.01, 1_000.0);
    let view = VirtualGeometryView {
        frustum_planes: crate::scene::extract_frustum_planes(&view_projection),
        view_projection,
        camera_position: [0.0; 3],
        projection_scale: 100.0,
        target_error_pixels: 1.0,
    };

    let (_, requests, counters) = assert_traversal_matches_cpu(
        &device,
        &queue,
        &pool,
        &selector,
        &[GpuVirtualInstance::identity(mesh, 22)],
        view,
    );
    assert_eq!(requests.len(), 2);
    let priorities = requests
        .iter()
        .map(|request| (request.page_index, f32::from_bits(request.priority_bits)))
        .collect::<std::collections::BTreeMap<_, _>>();
    assert!(priorities[&3].is_finite());
    assert!(priorities[&4].is_finite());
    assert!(priorities[&4] > priorities[&3]);
    assert_eq!(counters.fallback_groups, 2);
    assert_eq!(counters.frustum_culled_groups, 0);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_keeps_resident_ancestors_and_requests_missing_pages() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping hierarchy fallback oracle");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(3)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    bind_test_materials(&mut pool, &queue, mesh);
    pool.begin_frame(2);
    pool.make_group_resident(&queue, mesh, 2).unwrap();
    pool.make_group_resident(&queue, mesh, 3).unwrap();
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let instances = [GpuVirtualInstance::identity(mesh, 23)];

    let (selected, requests, counters) = assert_traversal_matches_cpu(
        &device,
        &queue,
        &pool,
        &selector,
        &instances,
        traversal_view(50.0),
    );
    assert_eq!(
        selected
            .iter()
            .map(|record| record.cluster_table_index)
            .collect::<Vec<_>>(),
        [2, 3]
    );
    assert_eq!(
        requests
            .iter()
            .map(|request| request.page_index)
            .collect::<Vec<_>>(),
        [3, 4]
    );
    assert_eq!(counters.refined_groups, 2);
    assert_eq!(counters.fallback_groups, 2);
    assert_eq!(counters.missing_current_pages, 0);
    assert_eq!(counters.invalid_records, 0);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_keeps_request_and_residency_priorities_consistent() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping priority consistency oracle");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    bind_test_materials(&mut pool, &queue, mesh);
    pool.begin_frame(2);
    pool.make_group_resident(&queue, mesh, 2).unwrap();
    pool.make_group_resident(&queue, mesh, 3).unwrap();
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let instances = [GpuVirtualInstance::identity(mesh, 24)];

    let (_, requests, _) = assert_traversal_matches_cpu(
        &device,
        &queue,
        &pool,
        &selector,
        &instances,
        traversal_view(50.0),
    );
    let requested_priorities = requests
        .iter()
        .map(|request| (request.source_cluster, request.priority_bits))
        .collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(requested_priorities.len(), 2);

    pool.begin_frame(3);
    pool.make_group_resident(&queue, mesh, 4).unwrap();
    pool.make_group_resident(&queue, mesh, 6).unwrap();
    let (_, requests, counters) = assert_traversal_matches_cpu(
        &device,
        &queue,
        &pool,
        &selector,
        &instances,
        traversal_view(50.0),
    );
    assert!(requests.is_empty());
    let page_use_bytes = read_gpu_buffer(
        &device,
        &queue,
        selector.page_use_buffer(),
        selector.page_use_buffer().size(),
    );
    let page_uses = decode_records::<GpuVirtualPageUse>(
        &page_use_bytes,
        counters
            .page_use_count
            .min(selector.config().max_page_requests) as usize,
    );
    let resident_priorities = page_uses
        .iter()
        .filter(|page_use| requested_priorities.contains_key(&page_use.source_cluster))
        .map(|page_use| (page_use.source_cluster, page_use.priority_bits))
        .collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(resident_priorities, requested_priorities);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_reports_bounded_output_overflow_without_overwriting() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping hierarchy overflow oracle");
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
            max_page_requests: 1,
        },
    )
    .unwrap();
    let instances = [GpuVirtualInstance::identity(mesh, 29)];
    let (selected, requests, counters) = run_traversal(
        &device,
        &queue,
        &pool,
        &selector,
        &instances,
        traversal_view(50.0),
    );
    assert_eq!(selected.len(), 2);
    assert!(selected
        .iter()
        .all(|record| (4..=7).contains(&record.cluster_table_index)));
    assert!(requests.is_empty());
    assert_eq!(counters.selected_count, 4);
    assert_eq!(counters.selected_overflow, 2);
    assert_eq!(counters.request_overflow, 0);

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
    let partial_instances = [GpuVirtualInstance::identity(partial_mesh, 31)];
    let (_, requests, counters) = run_traversal(
        &device,
        &queue,
        &partial_pool,
        &partial_selector,
        &partial_instances,
        traversal_view(50.0),
    );
    assert_eq!(requests.len(), 1);
    assert!([3, 4].contains(&requests[0].page_index));
    assert_eq!(counters.page_request_count, 2);
    assert_eq!(counters.request_overflow, 1);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_cone_culling_is_conservative_for_transform_class() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping hierarchy cone oracle");
        return;
    };
    let mut archive = hierarchy_archive();
    for cluster in &mut archive.clusters {
        cluster.normal_cone_axis = [0.0, 0.0, 1.0];
        cluster.normal_cone_cutoff = 1.0;
    }
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(1)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(archive))
        .unwrap();
    bind_test_materials(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();

    let front = [GpuVirtualInstance::identity(mesh, 41)];
    let mut front_view = traversal_view(1_000.0);
    front_view.camera_position = [0.5, 0.5, 10.0];
    let (selected, _, counters) =
        assert_traversal_matches_cpu(&device, &queue, &pool, &selector, &front, front_view);
    assert_eq!(selected.len(), 2);
    assert_eq!(counters.cone_culled_clusters, 0);

    let mut back_view = front_view;
    back_view.camera_position = [0.5, 0.5, -10.0];
    let (selected, _, counters) =
        assert_traversal_matches_cpu(&device, &queue, &pool, &selector, &front, back_view);
    assert!(selected.is_empty());
    assert_eq!(counters.cone_culled_clusters, 2);

    let non_uniform = [GpuVirtualInstance::new(
        mesh,
        43,
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    .unwrap()];
    assert!(!non_uniform[0].cone_cull_safe());
    let (selected, _, counters) =
        assert_traversal_matches_cpu(&device, &queue, &pool, &selector, &non_uniform, back_view);
    assert_eq!(selected.len(), 2);
    assert_eq!(counters.cone_culled_clusters, 0);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_is_stateless_across_camera_cuts_and_fast_instance_motion() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping hierarchy motion oracle");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let translated = |instance_id, x| {
        GpuVirtualInstance::new(
            mesh,
            instance_id,
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [x, 0.0, 0.0, 1.0],
            ],
        )
        .unwrap()
    };

    let before = [translated(51, 0.0), translated(53, 10.0)];
    let (_, requests, counters) = assert_traversal_matches_cpu(
        &device,
        &queue,
        &pool,
        &selector,
        &before,
        traversal_view(50.0),
    );
    assert!(requests.is_empty());
    assert_eq!(counters.selected_count, 8);
    assert_eq!(counters.selected_overflow, 0);

    let after = [translated(51, -15.0), translated(53, 25.0)];
    let mut cut_view = traversal_view(50.0);
    cut_view.camera_position = [-100.0, 80.0, -60.0];
    let (selected, requests, counters) =
        assert_traversal_matches_cpu(&device, &queue, &pool, &selector, &after, cut_view);
    assert_eq!(selected.len(), 8);
    assert!(requests.is_empty());
    assert_eq!(counters.selected_count, 8);
    assert_eq!(counters.missing_current_pages, 0);
    assert_eq!(counters.invalid_records, 0);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_pool_uploads_validated_pages_and_matches_its_gpu_tables() {
    let Some((device, queue)) = try_device() else {
        eprintln!("no GPU adapter — skipping virtual-geometry pool oracle");
        return;
    };
    let asset = hierarchy_asset(hierarchy_archive());
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(3)).unwrap();
    assert_eq!(pool.physical_buffer().size(), 3 * u64::from(MIN_PAGE_BYTES));
    assert_eq!(
        pool.page_table_buffer().size(),
        u64::from(pool.config().max_page_records)
            * std::mem::size_of::<GpuVirtualPageEntry>() as u64
    );
    assert_eq!(
        pool.mesh_table_buffer().size(),
        u64::from(pool.config().max_meshes) * std::mem::size_of::<GpuVirtualMeshEntry>() as u64
    );
    assert_eq!(
        pool.cluster_table_buffer().size(),
        u64::from(pool.config().max_cluster_records)
            * std::mem::size_of::<GpuVirtualClusterEntry>() as u64
    );
    let mesh = pool.register_mesh(&queue, Arc::clone(&asset)).unwrap();
    assert_eq!(
        pool.telemetry().resident_slot_bytes,
        u64::from(MIN_PAGE_BYTES)
    );
    assert_eq!(pool.telemetry().pinned_pages, 1);

    pool.begin_frame(2);
    pool.make_group_resident(&queue, mesh, 2).unwrap();
    pool.make_group_resident(&queue, mesh, 3).unwrap();
    let transition = pool.make_group_resident(&queue, mesh, 4).unwrap();
    assert_eq!(transition.uploaded.len(), 1);
    assert_eq!(transition.evicted.len(), 1);
    assert_eq!(
        transition.resident_slot_bytes,
        3 * u64::from(MIN_PAGE_BYTES)
    );
    assert_eq!(
        pool.resolve_cluster(mesh, 4)
            .unwrap()
            .unwrap()
            .fallback_levels,
        0
    );

    let page = VirtualPageId {
        mesh,
        page_index: 3,
    };
    let page_entry = pool.page_entry(page).unwrap();
    assert_ne!(page_entry.slot_plus_one, 0);
    assert_eq!(page_entry.mesh_id, mesh.raw());
    let physical = read_gpu_buffer(
        &device,
        &queue,
        pool.physical_buffer(),
        pool.config().capacity_bytes,
    );
    let physical_offset =
        (page_entry.slot_plus_one as usize - 1) * pool.config().page_stride_bytes as usize;
    let expected = asset.page_bytes(3).unwrap();
    assert_eq!(
        &physical[physical_offset..physical_offset + expected.len()],
        expected
    );

    let page_table = read_gpu_buffer(
        &device,
        &queue,
        pool.page_table_buffer(),
        u64::from(pool.config().max_page_records)
            * std::mem::size_of::<GpuVirtualPageEntry>() as u64,
    );
    let gpu_pages = bytemuck::cast_slice::<u8, GpuVirtualPageEntry>(&page_table);
    let mesh_entry = pool.mesh_entry(mesh).unwrap();
    assert_eq!(
        gpu_pages[(mesh_entry.page_table_base + page.page_index) as usize],
        page_entry
    );
    let mesh_table = read_gpu_buffer(
        &device,
        &queue,
        pool.mesh_table_buffer(),
        u64::from(pool.config().max_meshes) * std::mem::size_of::<GpuVirtualMeshEntry>() as u64,
    );
    let gpu_meshes = bytemuck::cast_slice::<u8, GpuVirtualMeshEntry>(&mesh_table);
    assert_eq!(gpu_meshes[mesh.descriptor_index() as usize - 1], mesh_entry);
    let cluster_table = read_gpu_buffer(
        &device,
        &queue,
        pool.cluster_table_buffer(),
        u64::from(pool.config().max_cluster_records)
            * std::mem::size_of::<GpuVirtualClusterEntry>() as u64,
    );
    let gpu_clusters = bytemuck::cast_slice::<u8, GpuVirtualClusterEntry>(&cluster_table);
    let cluster_entry = pool.cluster_entry(mesh, 4).unwrap();
    assert_eq!(
        gpu_clusters[(mesh_entry.cluster_table_base + 4) as usize],
        cluster_entry
    );
    assert_eq!(cluster_entry.page_lod_counts, [3, 0, 3, 1]);
    assert_eq!(cluster_entry.payload, [0, 216, 72, mesh_entry.mesh_id]);

    let telemetry = pool.telemetry();
    assert_eq!(telemetry.capacity_bytes, 3 * u64::from(MIN_PAGE_BYTES));
    assert_eq!(telemetry.page_stride_bytes, MIN_PAGE_BYTES);
    assert_eq!(telemetry.resident_slot_bytes, telemetry.capacity_bytes);
    assert_eq!(
        telemetry.peak_resident_slot_bytes,
        telemetry.resident_slot_bytes
    );
    assert_eq!(telemetry.resident_payload_bytes, 1_120);
    assert_eq!(telemetry.page_table_bytes, 256);
    assert_eq!(telemetry.mesh_table_bytes, 96);
    assert_eq!(telemetry.cluster_table_bytes, 4_096);
    assert_eq!(telemetry.metadata_gpu_bytes, 4_448);
    assert_eq!(telemetry.total_gpu_bytes, 16_736);
    assert_eq!(telemetry.live_cluster_records, 8);
    assert_eq!(telemetry.frame_upload_pages, 3);
    assert_eq!(telemetry.frame_upload_bytes, 896);
    assert_eq!(telemetry.frame_evictions, 1);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_pool_cluster_table_exhaustion_is_preflight_atomic() {
    let Some((device, queue)) = try_device() else {
        eprintln!("no GPU adapter — skipping virtual-geometry cluster-capacity oracle");
        return;
    };
    let mut config = gpu_config(1);
    config.max_cluster_records = 7;
    let mut pool = GpuVirtualGeometryPool::new(&device, config).unwrap();
    let before = pool.telemetry();
    assert_eq!(
        pool.register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
            .unwrap_err(),
        VirtualGeometryGpuError::ClusterTableExhausted
    );
    assert_eq!(pool.telemetry(), before);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_rejects_other_pools_and_retiring_meshes_before_dispatch() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping selector ownership oracle");
        return;
    };
    let asset = hierarchy_asset(hierarchy_archive());
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(1)).unwrap();
    let mesh = pool.register_mesh(&queue, Arc::clone(&asset)).unwrap();
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let mut other_pool = GpuVirtualGeometryPool::new(&device, gpu_config(1)).unwrap();
    let other_mesh = other_pool.register_mesh(&queue, asset).unwrap();
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_selector_ownership_encoder"),
    });
    assert_eq!(
        selector
            .record(
                &queue,
                &mut encoder,
                &other_pool,
                &[GpuVirtualInstance::identity(other_mesh, 61)],
                traversal_view(50.0),
            )
            .unwrap_err(),
        VirtualGeometryTraversalError::PoolMismatch
    );

    pool.retire_mesh(&queue, mesh).unwrap();
    assert!(matches!(
        selector.record(
            &queue,
            &mut encoder,
            &pool,
            &[GpuVirtualInstance::identity(mesh, 63)],
            traversal_view(50.0),
        ),
        Err(VirtualGeometryTraversalError::Pool(
            VirtualGeometryGpuError::RetiringMesh(id)
        )) if id == mesh
    ));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_pool_rejects_an_atomic_group_when_only_one_slot_is_replaceable() {
    let Some((device, queue)) = try_device() else {
        eprintln!("no GPU adapter — skipping virtual-geometry atomicity oracle");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(2)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(split_leaf_group_archive()))
        .unwrap();
    pool.begin_frame(2);
    let before = pool.telemetry();
    let before_a = pool
        .page_entry(VirtualPageId {
            mesh,
            page_index: 3,
        })
        .unwrap();
    let before_b = pool
        .page_entry(VirtualPageId {
            mesh,
            page_index: 4,
        })
        .unwrap();
    assert_eq!(
        pool.make_group_resident(&queue, mesh, 4).unwrap_err(),
        VirtualGeometryGpuError::PhysicalPoolExhausted {
            requested_pages: 2,
            available_pages: 1,
        }
    );
    assert_eq!(pool.telemetry(), before);
    assert_eq!(
        pool.page_entry(VirtualPageId {
            mesh,
            page_index: 3,
        })
        .unwrap(),
        before_a
    );
    assert_eq!(
        pool.page_entry(VirtualPageId {
            mesh,
            page_index: 4,
        })
        .unwrap(),
        before_b
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn retired_mesh_ids_and_slots_are_reused_only_after_gpu_completion() {
    let Some((device, queue)) = try_device() else {
        eprintln!("no GPU adapter — skipping virtual-geometry retirement oracle");
        return;
    };
    let asset = hierarchy_asset(hierarchy_archive());
    let mut config = gpu_config(2);
    config.max_meshes = 1;
    let mut pool = GpuVirtualGeometryPool::new(&device, config).unwrap();
    let old = pool.register_mesh(&queue, Arc::clone(&asset)).unwrap();
    pool.retire_mesh(&queue, old).unwrap();
    assert!(matches!(
        pool.mesh_entry(old),
        Err(VirtualGeometryGpuError::RetiringMesh(id)) if id == old
    ));
    assert_eq!(pool.telemetry().retiring_slots, 1);
    assert_eq!(
        pool.register_mesh(&queue, Arc::clone(&asset)).unwrap_err(),
        VirtualGeometryGpuError::MeshTableExhausted
    );

    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    assert_eq!(pool.collect_completed(), 1);
    pool.begin_frame(2);
    let new = pool.register_mesh(&queue, asset).unwrap();
    assert_ne!(old.raw(), new.raw());
    assert!(matches!(
        pool.mesh_entry(old),
        Err(VirtualGeometryGpuError::StaleMesh(id)) if id == old
    ));
    assert_eq!(new.descriptor_index(), old.descriptor_index());
}

/// One root over a middle group of 33 clusters, each with a leaf of its own:
/// more child groups than one invocation's stack holds.
#[cfg(not(target_arch = "wasm32"))]
fn wide_hierarchy_archive() -> GeometryArchive {
    const MIDDLE: u32 = 33;
    let mut clusters = vec![cluster(0, 2, NO_RELATION, 1, MIDDLE, true)];
    for index in 0..MIDDLE {
        clusters.push(cluster(1 + index / 11, 1, 0, 1 + MIDDLE + index, 1, false));
    }
    for index in 0..MIDDLE {
        clusters.push(cluster(4 + index / 11, 0, 1 + index, NO_RELATION, 0, false));
    }
    GeometryArchive {
        format_version: VERSION,
        vertex_encoding: VertexEncoding::Float32,
        source_sha256: [5; 32],
        payload_sha256: [6; 32],
        page_budget_bytes: MIN_PAGE_BYTES,
        file_payload_offset: 0,
        clusters,
        pages: vec![
            page(0, 0, 1),
            page(100, 1, 11),
            page(200, 12, 11),
            page(300, 23, 11),
            page(400, 34, 11),
            page(500, 45, 11),
            page(600, 56, 11),
        ],
        compatibility: Vec::new(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_refines_more_child_groups_than_one_stack_holds() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping wide hierarchy oracle");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(
        &device,
        GpuVirtualGeometryConfig {
            max_cluster_records: 128,
            max_clusters_per_group: 64,
            ..gpu_config(7)
        },
    )
    .unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(wide_hierarchy_archive()))
        .unwrap();
    bind_test_materials(&mut pool, &queue, mesh);
    pool.begin_frame(2);
    pool.make_group_resident(&queue, mesh, 1).unwrap();
    for leaf in 34..67 {
        pool.make_group_resident(&queue, mesh, leaf).unwrap();
    }
    let selector = GpuVirtualHierarchySelector::new(
        &device,
        &pool,
        GpuVirtualTraversalConfig {
            max_instances: 4,
            max_selected_clusters: 128,
            max_page_requests: 64,
        },
    )
    .unwrap();
    let (selected, requests, counters) = assert_traversal_matches_cpu(
        &device,
        &queue,
        &pool,
        &selector,
        &[GpuVirtualInstance::identity(mesh, 7)],
        traversal_view(0.5),
    );

    // Walked on one bounded stack, the middle group could not refine: its 33
    // child groups do not fit 32 entries, and it was drawn in their place.
    // Handed to the queue, each child is an invocation of its own.
    assert_eq!(
        selected
            .iter()
            .map(|record| record.cluster_table_index)
            .collect::<Vec<_>>(),
        (34..67).collect::<Vec<_>>()
    );
    assert!(requests.is_empty());
    assert_eq!(counters.refined_groups, 2);
    assert_eq!(counters.depth_limit_fallbacks, 0);
    assert_eq!(counters.invalid_records, 0);
}

/// A root over one middle group of `middle` clusters strung along x (one
/// metre apart), each over leaves of its own: `per_leaf_group` consecutive
/// middle clusters share one leaf group of that many clusters. The middle
/// group is far wider than a workgroup, so a queued level walks it with
/// every invocation of one.
#[cfg(not(target_arch = "wasm32"))]
fn strung_hierarchy_archive(middle: u32, per_leaf_group: u32, seed: u8) -> GeometryArchive {
    let placed = |mut record: ClusterRecord, x: f32| {
        record.aabb_min = [x, 0.0, 0.0];
        record.aabb_max = [x + 1.0, 1.0, 1.0];
        record.sphere_center = [x + 0.5, 0.5, 0.5];
        record
    };
    let leaf_first = 1 + middle;
    let middle_pages = middle.div_ceil(10);
    let mut clusters = vec![cluster(0, 2, NO_RELATION, 1, middle, true)];
    for index in 0..middle {
        let group = index / per_leaf_group;
        clusters.push(placed(
            cluster(
                1 + index / 10,
                1,
                0,
                leaf_first + group * per_leaf_group,
                per_leaf_group,
                false,
            ),
            index as f32,
        ));
    }
    for index in 0..middle {
        let group = index / per_leaf_group;
        let mut leaf = placed(
            cluster(
                1 + middle_pages + group,
                0,
                1 + group * per_leaf_group,
                NO_RELATION,
                0,
                false,
            ),
            index as f32,
        );
        leaf.parent_count = per_leaf_group;
        clusters.push(leaf);
    }
    let mut pages = vec![page(0, 0, 1)];
    for page_index in 0..middle_pages {
        let first = 1 + page_index * 10;
        pages.push(page(0, first, 10.min(middle - page_index * 10)));
    }
    for group in 0..middle / per_leaf_group {
        pages.push(page(0, leaf_first + group * per_leaf_group, per_leaf_group));
    }
    for (index, record) in pages.iter_mut().enumerate() {
        record.payload_offset = index as u64 * 100;
    }
    GeometryArchive {
        format_version: VERSION,
        vertex_encoding: VertexEncoding::Float32,
        source_sha256: [seed; 32],
        payload_sha256: [seed.wrapping_add(1); 32],
        page_budget_bytes: MIN_PAGE_BYTES,
        file_payload_offset: 0,
        clusters,
        pages,
        compatibility: Vec::new(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gpu_hierarchy_selector_matches_cpu_for_groups_wider_than_a_workgroup() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping wide group oracle");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(
        &device,
        GpuVirtualGeometryConfig {
            max_meshes: 4,
            max_page_records: 512,
            max_cluster_records: 1024,
            max_clusters_per_group: 256,
            max_upload_bytes_per_frame: 512 * u64::from(MIN_PAGE_BYTES),
            max_upload_pages_per_frame: 512,
            ..gpu_config(400)
        },
    )
    .unwrap();
    // Every leaf resident: the 150-cluster middle group refines into 50
    // queued leaf groups.
    let resident = pool
        .register_mesh(
            &queue,
            hierarchy_asset(strung_hierarchy_archive(150, 3, 11)),
        )
        .unwrap();
    // Every other leaf group missing: the middle group stands in and asks.
    let streaming = pool
        .register_mesh(
            &queue,
            hierarchy_asset(strung_hierarchy_archive(150, 3, 21)),
        )
        .unwrap();
    // 100 leaf groups of one cluster: more child groups than a workgroup
    // holds, so invocation 0 walks the group alone.
    let branching = pool
        .register_mesh(
            &queue,
            hierarchy_asset(strung_hierarchy_archive(100, 1, 31)),
        )
        .unwrap();
    for (mesh, middle, per_leaf_group, every) in [
        (resident, 150, 3, 1),
        (streaming, 150, 3, 2),
        (branching, 100, 1, 1),
    ] {
        bind_test_materials(&mut pool, &queue, mesh);
        pool.begin_frame(2);
        pool.make_group_resident(&queue, mesh, 1).unwrap();
        for group in (0..middle / per_leaf_group).step_by(every) {
            pool.make_group_resident(&queue, mesh, 1 + middle + group * per_leaf_group)
                .unwrap();
        }
    }
    let selector = GpuVirtualHierarchySelector::new(
        &device,
        &pool,
        GpuVirtualTraversalConfig {
            max_instances: 4,
            max_selected_clusters: 1024,
            max_page_requests: 128,
        },
    )
    .unwrap();
    let instances = [
        GpuVirtualInstance::identity(resident, 1),
        GpuVirtualInstance::identity(streaming, 2),
        GpuVirtualInstance::identity(branching, 3),
    ];
    let (selected, requests, counters) = assert_traversal_matches_cpu(
        &device,
        &queue,
        &pool,
        &selector,
        &instances,
        traversal_view(0.5),
    );
    assert!(selected
        .iter()
        .any(|record| record.instance_index == 0 && record.cluster_table_index >= 151));
    assert!(!requests.is_empty());
    assert!(counters.fallback_groups >= 1);
    assert!(counters.refined_groups >= 3);
    assert_eq!(counters.invalid_records, 0);

    // A plane through the middle of the string: groups straddle it, and
    // their error comes from the clusters inside alone.
    let mut half = traversal_view(0.5);
    half.frustum_planes[0] = [-1.0, 0.0, 0.0, 75.0];
    let (selected, _, counters) =
        assert_traversal_matches_cpu(&device, &queue, &pool, &selector, &instances, half);
    assert!(!selected.is_empty());
    assert!(counters.frustum_culled_groups > 0);

    // Coarser: some middle clusters stop refining, others do not.
    assert_traversal_matches_cpu(
        &device,
        &queue,
        &pool,
        &selector,
        &instances,
        traversal_view(4.0),
    );
}
