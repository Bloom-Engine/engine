//! The shadow raster on the real GPU, on every backend that runs the library's
//! tests (Metal; Vulkan through MoltenVK locally and lavapipe in CI): the
//! selected clusters land in a depth target at the view's depth, both with
//! draws counted by the GPU and with the binned fallback, and a face of a cube
//! selection draws only the clusters tagged for it. Needs no primitive index,
//! unlike the camera's visibility raster.

use super::*;

const SIZE: u32 = 64;

/// Orthographic over x and y in [-0.5, 1.5], depth 0.5 at z = 0: the test
/// archive's triangle, (0,0,0) (1,0,0) (0,1,0), covers an eighth of the target.
fn tight_view_projection() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -0.05, 0.0],
        [-0.5, -0.5, 0.5, 1.0],
    ]
}

#[cfg(not(target_arch = "wasm32"))]
fn depth_target(device: &gpu::Device) -> gpu::Texture {
    device.create_texture(&gpu::TextureDescriptor {
        label: Some("virtual_geometry_shadow_raster_test_depth"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: gpu::TextureFormat::Depth32Float,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn read_depth(
    device: &gpu::Device,
    queue: &gpu::Queue,
    mut encoder: gpu::CommandEncoder,
    target: &gpu::Texture,
) -> Vec<f32> {
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("virtual_geometry_shadow_raster_test_readback"),
        size: u64::from(SIZE * SIZE * 4),
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        gpu::TexelCopyTextureInfo {
            texture: target,
            mip_level: 0,
            origin: gpu::Origin3d::ZERO,
            aspect: gpu::TextureAspect::DepthOnly,
        },
        gpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 4),
                rows_per_image: Some(SIZE),
            },
        },
        gpu::Extent3d {
            width: SIZE,
            height: SIZE,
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
        .expect("shadow raster readback dropped")
        .expect("shadow raster readback failed");
    let mapped = slice.get_mapped_range();
    let depths = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
    drop(mapped);
    readback.unmap();
    depths
}

/// One shadow view drawn into a fresh depth target: `record` selects and
/// emits, then the raster draws slot `slot`.
#[cfg(not(target_arch = "wasm32"))]
fn draw_view(
    device: &gpu::Device,
    queue: &gpu::Queue,
    raster: &GpuVirtualShadowRaster,
    emitter: &GpuVirtualDrawEmitter,
    slot: u32,
    record: impl FnOnce(&mut gpu::CommandEncoder),
) -> Vec<f32> {
    let target = depth_target(device);
    let view = target.create_view(&gpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("virtual_geometry_shadow_raster_test_encoder"),
    });
    record(&mut encoder);
    {
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("virtual_geometry_shadow_raster_test_pass"),
            color: &[],
            depth: Some(gpu::DepthTarget::new(
                &view,
                gpu::LoadOp::Clear(1.0),
                gpu::StoreOp::Store,
            )),
            timestamps: None,
        });
        raster.draw(&mut pass, emitter, slot).unwrap();
    }
    read_depth(device, queue, encoder, &target)
}

/// Texels drawn, and their depths' range.
fn covered(depths: &[f32]) -> (usize, f32, f32) {
    let drawn: Vec<f32> = depths
        .iter()
        .copied()
        .filter(|depth| *depth < 0.99)
        .collect();
    let low = drawn.iter().copied().fold(f32::MAX, f32::min);
    let high = drawn.iter().copied().fold(f32::MIN, f32::max);
    (drawn.len(), low, high)
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn the_shadow_raster_draws_selected_clusters_at_their_depth_on_every_submission_path() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping the shadow raster");
        return;
    };
    if !device
        .features()
        .contains(gpu::Features::INDIRECT_FIRST_INSTANCE)
    {
        eprintln!("skip: no first-instance indirect draws — the shadow raster proved nothing");
        return;
    }
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let instances = [GpuVirtualInstance::identity(mesh, 2)];
    let view = VirtualGeometryView::for_shadow_map(tight_view_projection(), [0.0; 3], SIZE, 1.0e6);
    let counted = device
        .features()
        .contains(gpu::Features::MULTI_DRAW_INDIRECT_COUNT);
    let mut emitters = vec![(
        "binned",
        GpuVirtualDrawEmitter::new_binned_for_test(&device, &selector).unwrap(),
    )];
    if counted {
        emitters.push((
            "counted",
            GpuVirtualDrawEmitter::new(&device, &selector).unwrap(),
        ));
    }
    for (path, emitter) in &emitters {
        let raster = GpuVirtualShadowRaster::new(
            &device,
            &pool,
            &selector,
            emitter,
            gpu::TextureFormat::Depth32Float,
        )
        .unwrap();
        raster
            .prepare_view(&queue, 3, tight_view_projection())
            .unwrap();
        let depths = draw_view(&device, &queue, &raster, emitter, 3, |encoder| {
            selector
                .record_shadow_view(
                    &queue,
                    encoder,
                    &pool,
                    &instances,
                    view,
                    3,
                    VirtualShadowCasters::All,
                    false,
                    None,
                )
                .unwrap();
            emitter.record(&queue, encoder, &selector).unwrap();
        });
        let (texels, low, high) = covered(&depths);
        eprintln!("shadow raster ({path}): {texels} texels at depth {low:.4}..{high:.4}");
        // Two root clusters, the same triangle: half of a quarter of 64 x 64.
        assert!((400..=620).contains(&texels), "{path}: {texels} texels");
        assert!(low > 0.49 && high < 0.52, "{path}: depth {low}..{high}");
    }

    // A cube selection from above (its -Z face, bit 5): drawn with face 5,
    // dropped with face 0.
    let emitter = &emitters[0].1;
    let raster = GpuVirtualShadowRaster::new(
        &device,
        &pool,
        &selector,
        emitter,
        gpu::TextureFormat::Depth32Float,
    )
    .unwrap();
    let cube = VirtualGeometryView::for_shadow_cube([0.3, 0.3, 5.0], 20.0, 0.1, 0.99, SIZE, 1.0e6);
    for (face, expect_drawn) in [(5, true), (0, false)] {
        raster
            .prepare_view_of_face(&queue, 4, tight_view_projection(), Some(face))
            .unwrap();
        let depths = draw_view(&device, &queue, &raster, emitter, 4, |encoder| {
            selector
                .record_shadow_cube(
                    &queue,
                    encoder,
                    &pool,
                    &instances,
                    cube,
                    4,
                    VirtualShadowCasters::All,
                    false,
                    None,
                )
                .unwrap();
            emitter.record(&queue, encoder, &selector).unwrap();
        });
        let (texels, _, _) = covered(&depths);
        eprintln!("cube face {face}: {texels} texels");
        assert_eq!(texels > 0, expect_drawn, "face {face}: {texels} texels");
    }
}

/// Orthographic over x and y in [-32, 32], depth as `tight_view_projection`:
/// a grid of 32 pages a side puts 2 units in a page, and the test archive's
/// triangle (its clusters' spheres of radius 1 around (0.5, 0.5, 0.5)) in
/// the 2 x 2 pages from (15, 15).
fn level_view_projection() -> [[f32; 4]; 4] {
    [
        [1.0 / 32.0, 0.0, 0.0, 0.0],
        [0.0, 1.0 / 32.0, 0.0, 0.0],
        [0.0, 0.0, -0.05, 0.0],
        [0.0, 0.0, 0.5, 1.0],
    ]
}

/// Page `(column, row)` of the 32-page grid over `level_view_projection`,
/// with no border: the projection that draws it, as the virtual shadow pages
/// crop their level.
fn page_view_projection(column: u32, row: u32) -> [[f32; 4]; 4] {
    // (a page is 2 / 32 of normalized device x and y wide)
    let scale = 32.0;
    let center_x = (column as f32 + 0.5) / 16.0 - 1.0;
    let center_y = 1.0 - (row as f32 + 0.5) / 16.0;
    let crop = [
        [scale, 0.0, 0.0, 0.0],
        [0.0, scale, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [-center_x * scale, -center_y * scale, 0.0, 1.0],
    ];
    crate::renderer::mat4_multiply(crop, level_view_projection())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn pages_selected_together_each_draw_only_the_clusters_that_reach_them() {
    let Some((device, queue)) = try_traversal_device() else {
        eprintln!("no eight-storage-buffer GPU adapter — skipping the shadow raster");
        return;
    };
    if !device
        .features()
        .contains(gpu::Features::INDIRECT_FIRST_INSTANCE)
    {
        eprintln!("skip: no first-instance indirect draws — the shadow raster proved nothing");
        return;
    }
    let mut pool = GpuVirtualGeometryPool::new(&device, gpu_config(5)).unwrap();
    let mesh = pool
        .register_mesh(&queue, hierarchy_asset(hierarchy_archive()))
        .unwrap();
    make_hierarchy_fully_resident(&mut pool, &queue, mesh);
    let selector = GpuVirtualHierarchySelector::new(&device, &pool, traversal_config()).unwrap();
    let instances = [GpuVirtualInstance::identity(mesh, 2)];
    let emitter = GpuVirtualDrawEmitter::new_binned_for_test(&device, &selector).unwrap();
    let raster = GpuVirtualShadowRaster::new(
        &device,
        &pool,
        &selector,
        &emitter,
        gpu::TextureFormat::Depth32Float,
    )
    .unwrap();
    // The grid: 32 pages a side over the level, in pages.
    let grid = crate::renderer::mat4_multiply(
        [
            [16.0, 0.0, 0.0, 0.0],
            [0.0, -16.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [16.0, 16.0, 0.0, 1.0],
        ],
        level_view_projection(),
    );
    let pages = VirtualGeometryView::for_shadow_pages(
        grid,
        crate::scene::extract_frustum_planes(&level_view_projection()),
        0.0,
        SIZE,
        1.0e6,
    );
    // Page (16, 15) holds the triangle (x and y in 0..2), pages (17, 15)
    // and (2, 2) are out of the clusters' reach: through (16, 15)'s
    // projection, only its own tag draws, and only the instances the filter
    // keeps (this one holds still).
    for (page, casters, expect_drawn) in [
        ([16, 15], VirtualShadowCasters::All, true),
        ([16, 15], VirtualShadowCasters::Static, true),
        ([16, 15], VirtualShadowCasters::Moving, false),
        ([17, 15], VirtualShadowCasters::All, false),
        ([2, 2], VirtualShadowCasters::All, false),
    ] {
        raster
            .prepare_view_filtered(
                &queue,
                5,
                page_view_projection(16, 15),
                VirtualShadowRasterFilter {
                    face: None,
                    page: Some(page),
                    casters,
                },
            )
            .unwrap();
        let depths = draw_view(&device, &queue, &raster, &emitter, 5, |encoder| {
            selector
                .record_shadow_pages(
                    &queue,
                    encoder,
                    &pool,
                    &instances,
                    pages,
                    5,
                    VirtualShadowCasters::All,
                    false,
                    None,
                )
                .unwrap();
            emitter.record(&queue, encoder, &selector).unwrap();
        });
        let (texels, low, high) = covered(&depths);
        eprintln!("page {page:?} {casters:?}: {texels} texels");
        if expect_drawn {
            // The triangle, an eighth of the page, at its depth.
            assert!(
                (400..=620).contains(&texels),
                "page {page:?} {casters:?}: {texels}"
            );
            assert!(low > 0.49 && high < 0.52, "depth {low}..{high}");
        } else {
            assert_eq!(texels, 0, "page {page:?} {casters:?}");
        }
    }
    // A face and a page at once is refused.
    assert!(raster
        .prepare_view_filtered(
            &queue,
            5,
            tight_view_projection(),
            VirtualShadowRasterFilter {
                face: Some(0),
                page: Some([0, 0]),
                casters: VirtualShadowCasters::All,
            },
        )
        .is_err());
}
