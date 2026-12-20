//! Shadow-view cluster selection: coarser at lower shadow resolution, the
//! same cut on the GPU as the CPU reference, no normal-cone rejection, and
//! views that share one encoder with the camera's selection.

use super::*;

/// An orthographic sun view over x and y in [-8, 8] and z in [-10, 10],
/// depth 0 at z = 10: 1/8 clip units per world unit across.
fn sun_view_projection() -> [[f32; 4]; 4] {
    [
        [0.125, 0.0, 0.0, 0.0],
        [0.0, 0.125, 0.0, 0.0],
        [0.0, 0.0, -0.05, 0.0],
        [0.0, 0.0, 0.5, 1.0],
    ]
}

fn sun_view(resolution: u32) -> VirtualGeometryView {
    // 50 texels: the test hierarchy's errors are whole units (leaves 0,
    // middle 1, roots 2), so the cut moves between 2048, 512 and 128 texels.
    VirtualGeometryView::for_shadow_map(sun_view_projection(), [0.0; 3], resolution, 50.0)
}

fn cluster_indices(selected: &[GpuSelectedVirtualCluster]) -> Vec<u32> {
    let mut indices = selected
        .iter()
        .map(|record| record.cluster_table_index)
        .collect::<Vec<_>>();
    indices.sort_unstable();
    indices
}

#[test]
fn shadow_view_scale_is_texels_per_world_unit() {
    let view = sun_view(2048);
    assert_eq!(view.projection_scale, 128.0);
    assert_eq!(sun_view(512).projection_scale, 32.0);
    assert_eq!(view.target_error_pixels, 50.0);
    // A light's face: perspective, the scale is the projection's own.
    let face = VirtualGeometryView::for_shadow_map(
        [
            [0.9, 0.0, 0.0, 0.0],
            [0.0, 0.9, 0.0, 0.0],
            [0.0, 0.0, -1.0, -1.0],
            [0.0, 0.0, -0.1, 0.0],
        ],
        [0.0; 3],
        512,
        1.0,
    );
    assert!((face.projection_scale - 0.5 * 512.0 * 0.9).abs() < 1.0e-3);
}

#[cfg(not(target_arch = "wasm32"))]
fn run_shadow_traversal(
    device: &gpu::Device,
    queue: &gpu::Queue,
    pool: &GpuVirtualGeometryPool,
    selector: &GpuVirtualHierarchySelector,
    instances: &[GpuVirtualInstance],
    view: VirtualGeometryView,
) -> (Vec<GpuSelectedVirtualCluster>, GpuVirtualTraversalCounters) {
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_shadow_test_encoder"),
    });
    selector
        .record_shadow_view(
            queue,
            &mut encoder,
            pool,
            instances,
            view,
            2,
            VirtualShadowCasters::All,
            true,
            None,
        )
        .unwrap();
    queue.submit(std::iter::once(encoder.finish()));
    read_selection(device, queue, selector)
}

#[cfg(not(target_arch = "wasm32"))]
fn read_selection(
    device: &gpu::Device,
    queue: &gpu::Queue,
    selector: &GpuVirtualHierarchySelector,
) -> (Vec<GpuSelectedVirtualCluster>, GpuVirtualTraversalCounters) {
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
    let selected = decode_records(
        &selected_bytes,
        counters
            .selected_count
            .min(selector.config().max_selected_clusters) as usize,
    );
    (selected, counters)
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn shadow_selection_is_coarser_at_lower_shadow_resolution() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping shadow selection");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let instances = [GpuVirtualInstance::identity(mesh, 5)];

    let mut previous_triangles = u32::MAX;
    for (resolution, expected) in [
        (2048, vec![4, 5, 6, 7]),
        (512, vec![2, 3]),
        (128, vec![0, 1]),
    ] {
        let view = sun_view(resolution);
        let (gpu, counters) =
            run_shadow_traversal(&device, &queue, &pool, &selector, &instances, view);
        let cpu = select_cpu_reference(&pool, selector.config(), &instances, view).unwrap();
        assert_eq!(cluster_indices(&gpu), expected, "{resolution} texels");
        assert_eq!(cluster_indices(&gpu), cluster_indices(&cpu.selected));
        assert_eq!(counters.selected_count, cpu.counters.selected_count);
        let levels = gpu
            .iter()
            .map(|record| record.lod_level)
            .collect::<Vec<_>>();
        let triangles = gpu.iter().map(|record| record.triangle_count).sum::<u32>();
        eprintln!("shadow map {resolution}: clusters {expected:?}, levels {levels:?}, triangles {triangles}");
        assert!(gpu
            .iter()
            .all(|record| record.lod_level == gpu[0].lod_level));
        assert!(triangles <= previous_triangles);
        previous_triangles = triangles;
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn shadow_views_cast_both_faces_and_skip_instances_that_do_not_cast() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping shadow selection");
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
    let instance = GpuVirtualInstance::identity(mesh, 41);

    // The camera behind the clusters rejects them by their normal cone...
    let mut camera = traversal_view(1_000.0);
    camera.camera_position = [0.5, 0.5, -10.0];
    let (selected, _, counters) =
        run_traversal(&device, &queue, &pool, &selector, &[instance], camera);
    assert!(selected.is_empty());
    assert_eq!(counters.cone_culled_clusters, 2);

    // ...a shadow view from the same place keeps them: both faces cast.
    let shadow =
        VirtualGeometryView::for_shadow_map(sun_view_projection(), [0.5, 0.5, -10.0], 128, 1_000.0);
    let (selected, counters) =
        run_shadow_traversal(&device, &queue, &pool, &selector, &[instance], shadow);
    assert_eq!(cluster_indices(&selected), [0, 1]);
    assert_eq!(counters.cone_culled_clusters, 0);

    let hidden = instance.with_shadow_casting(false);
    assert!(!hidden.casts_shadow());
    assert!(hidden.with_shadow_casting(true).casts_shadow());
    let (selected, _) = run_shadow_traversal(&device, &queue, &pool, &selector, &[hidden], shadow);
    assert!(
        selected.is_empty(),
        "an instance that casts no shadow is skipped"
    );
    let (selected, _, _) = run_traversal(
        &device,
        &queue,
        &pool,
        &selector,
        &[hidden],
        traversal_view(1_000.0),
    );
    assert_eq!(selected.len(), 2, "the camera still draws it");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn shadow_and_camera_views_select_in_command_order_within_one_encoder() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping shadow selection");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let emitter = GpuVirtualDrawEmitter::new(&device, &selector).unwrap();
    let instances = [GpuVirtualInstance::identity(mesh, 9)];

    // Two shadow views and then the camera, as a frame records them: each
    // view must select with its own parameters, and the camera's selection
    // must be what is left in the buffers.
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_shadow_order_encoder"),
    });
    for (slot, resolution) in [(0, 128), (1, 2048)] {
        selector
            .record_shadow_view(
                &queue,
                &mut encoder,
                &pool,
                &instances,
                sun_view(resolution),
                slot,
                VirtualShadowCasters::All,
                true,
                None,
            )
            .unwrap();
        emitter.record(&queue, &mut encoder, &selector).unwrap();
    }
    selector
        .record(
            &queue,
            &mut encoder,
            &pool,
            &instances,
            traversal_view(150.0),
        )
        .unwrap();
    queue.submit(std::iter::once(encoder.finish()));
    let (camera, counters) = read_selection(&device, &queue, &selector);
    assert_eq!(cluster_indices(&camera), [2, 3]);
    assert_eq!(
        counters.selected_count, 2,
        "counters were cleared between views"
    );

    // And the other way round: the last shadow view's cut is the one left.
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_shadow_order_encoder"),
    });
    selector
        .record(
            &queue,
            &mut encoder,
            &pool,
            &instances,
            traversal_view(150.0),
        )
        .unwrap();
    selector
        .record_shadow_view(
            &queue,
            &mut encoder,
            &pool,
            &instances,
            sun_view(128),
            3,
            VirtualShadowCasters::All,
            true,
            None,
        )
        .unwrap();
    queue.submit(std::iter::once(encoder.finish()));
    let (shadow, _) = read_selection(&device, &queue, &selector);
    assert_eq!(cluster_indices(&shadow), [0, 1]);

    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_shadow_slot_encoder"),
    });
    assert!(matches!(
        selector.record_shadow_view(
            &queue,
            &mut encoder,
            &pool,
            &instances,
            sun_view(128),
            VIRTUAL_SHADOW_VIEW_SLOTS,
            VirtualShadowCasters::All,
            true,
            None,
        ),
        Err(VirtualGeometryTraversalError::ShadowViewSlotOutOfRange { .. })
    ));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn shadow_views_split_moving_instances_from_those_that_hold_still() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping shadow selection");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let still = GpuVirtualInstance::identity(mesh, 1);
    let moving = GpuVirtualInstance::identity(mesh, 2).with_shadow_moving(true);
    assert!(moving.shadow_moving() && !still.shadow_moving());
    assert!(!moving.with_shadow_moving(false).shadow_moving());
    let instances = [still, moving];
    let select = |casters| {
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("virtual_geometry_shadow_split_encoder"),
        });
        selector
            .record_shadow_view(
                &queue,
                &mut encoder,
                &pool,
                &instances,
                sun_view(128),
                0,
                casters,
                true,
                None,
            )
            .unwrap();
        queue.submit(std::iter::once(encoder.finish()));
        let (selected, _) = read_selection(&device, &queue, &selector);
        let mut owners = selected
            .iter()
            .map(|record| record.instance_index)
            .collect::<Vec<_>>();
        owners.sort_unstable();
        owners
    };
    assert_eq!(select(VirtualShadowCasters::All), [0, 0, 1, 1]);
    assert_eq!(select(VirtualShadowCasters::Static), [0, 0]);
    assert_eq!(select(VirtualShadowCasters::Moving), [1, 1]);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_cube_view_selects_once_for_six_faces_and_tags_the_faces_each_cluster_reaches() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping shadow selection");
        return;
    };
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let instances = [GpuVirtualInstance::identity(mesh, 3)];
    let select = |position: [f32; 3], resolution: u32| {
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("virtual_geometry_shadow_cube_encoder"),
        });
        selector
            .record_shadow_cube(
                &queue,
                &mut encoder,
                &pool,
                &instances,
                VirtualGeometryView::for_shadow_cube(position, 20.0, 0.1, 0.99, resolution, 50.0),
                4,
                VirtualShadowCasters::All,
                true,
                None,
            )
            .unwrap();
        queue.submit(std::iter::once(encoder.finish()));
        read_selection(&device, &queue, &selector).0
    };
    // The light 5 m along -X of the clusters (they sit in [0, 1]): all of
    // them in its +X face. The error is by the distance along that axis,
    // 5.5 m less the sphere's 1 m, so 2048 texels take the leaves, 128 the
    // roots (errors 0, 1, 2; 50 texels).
    let light = [-5.0, 0.5, 0.5];
    let fine = select(light, 2048);
    let coarse = select(light, 128);
    assert_eq!(cluster_indices(&fine), [4, 5, 6, 7]);
    assert_eq!(cluster_indices(&coarse), [0, 1]);
    let faces =
        |record: &GpuSelectedVirtualCluster| record.flags >> VIRTUAL_CUBE_FACE_FLAG_SHIFT & 0x3f;
    assert!(
        fine.iter().all(|record| faces(record) == 0b000001),
        "+X only"
    );
    // Above the clusters, looking down: the -Y face.
    let above = select([0.5, 6.0, 0.5], 2048);
    assert!(!above.is_empty());
    assert!(
        above.iter().all(|record| faces(record) == 0b001000),
        "-Y only"
    );
    // Out of reach: nothing.
    assert!(select([60.0, 0.5, 0.5], 2048).is_empty());
}

#[cfg(not(target_arch = "wasm32"))]
fn read_requests(
    device: &gpu::Device,
    queue: &gpu::Queue,
    selector: &GpuVirtualHierarchySelector,
    count: u32,
) -> Vec<GpuVirtualPageRequest> {
    let bytes = read_gpu_buffer(
        device,
        queue,
        selector.page_request_buffer(),
        selector.page_request_buffer().size(),
    );
    decode_records(
        &bytes,
        count.min(selector.config().max_page_requests) as usize,
    )
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn shadow_views_request_pages_within_their_budget_ahead_of_the_camera() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping shadow requests");
        return;
    };
    // Only the coarse roots are resident: a fine shadow view wants more.
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    bind_test_materials(&mut pool, &queue, mesh);
    let mut selector =
        GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let instances = [GpuVirtualInstance::identity(mesh, 6)];
    let frame = |selector: &GpuVirtualHierarchySelector, camera_error: f32| {
        selector.begin_feedback_frame();
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("virtual_geometry_shadow_request_encoder"),
        });
        selector
            .record_shadow_view(
                &queue,
                &mut encoder,
                &pool,
                &instances,
                sun_view(2048),
                0,
                VirtualShadowCasters::All,
                true,
                None,
            )
            .unwrap();
        selector
            .record(
                &queue,
                &mut encoder,
                &pool,
                &instances,
                traversal_view(camera_error),
            )
            .unwrap();
        queue.submit(std::iter::once(encoder.finish()));
        let (_, counters) = read_selection(&device, &queue, selector);
        let requests = read_requests(&device, &queue, selector, counters.page_request_count);
        (counters, requests)
    };

    // Off (the default): the camera, content with the roots, asks for nothing.
    assert_eq!(selector.shadow_feedback_budget(), 0);
    let (counters, requests) = frame(&selector, 250.0);
    assert_eq!(counters.page_request_count, 0);
    assert!(requests.is_empty());

    // On: the shadow view's requests reach the table the camera's feedback
    // is read back from, though the camera selected after it.
    selector.set_shadow_feedback_budget(8);
    let (counters, requests) = frame(&selector, 250.0);
    let shadow: Vec<_> = requests.iter().filter(|r| r.mesh_id != 0).collect();
    assert!(
        !shadow.is_empty(),
        "the shadow view asked for its finer pages"
    );
    assert!(shadow
        .iter()
        .all(|r| r.mesh_id == mesh.raw() && r.priority_bits > 0));
    assert_eq!(counters.request_overflow, 0);
    // One request per missing group.
    let mut groups: Vec<_> = shadow.iter().map(|r| r.source_cluster).collect();
    groups.sort_unstable();
    groups.dedup();
    assert_eq!(groups.len(), shadow.len());

    // A view that is told not to request writes nothing, budget or not.
    selector.begin_feedback_frame();
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_shadow_no_request_encoder"),
    });
    selector
        .record_shadow_view(
            &queue,
            &mut encoder,
            &pool,
            &instances,
            sun_view(2048),
            0,
            VirtualShadowCasters::All,
            false,
            None,
        )
        .unwrap();
    queue.submit(std::iter::once(encoder.finish()));
    let (_, counters) = read_selection(&device, &queue, &selector);
    assert_eq!(counters.page_request_count, 0);
    assert_eq!(counters.page_use_count, 0);

    // A budget of one: one shadow request at most, never overflow; the
    // camera's own requests follow it, exactly as it makes them alone.
    selector.set_shadow_feedback_budget(1);
    let (counters, requests) = frame(&selector, 50.0);
    let camera_alone = super::traversal::select_cpu_reference(
        &pool,
        selector.config(),
        &instances,
        traversal_view(50.0),
    )
    .unwrap();
    assert!(!camera_alone.requests.is_empty());
    assert_eq!(counters.request_overflow, 0);
    let shadow_count = requests.len() - camera_alone.requests.len();
    assert!(shadow_count >= 1);
    assert!(
        requests[..shadow_count]
            .iter()
            .filter(|r| r.mesh_id != 0)
            .count()
            <= 1
    );
    let mut camera = requests[shadow_count..].to_vec();
    let mut expected = camera_alone.requests.clone();
    camera.sort_unstable();
    expected.sort_unstable();
    assert_eq!(camera, expected);
}
