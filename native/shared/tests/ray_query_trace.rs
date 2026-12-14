//! One ray against one known triangle, and one past it: acceleration structures built and a scene
//! bound, on whichever backend the build has (Bloom's Vulkan in a `vulkan-backend` build, where
//! `BLOOM_VULKAN_RAYS=1` offers ray queries even on Android, where they are off by default; Bloom's
//! Direct3D 12 in a `d3d12-backend` build, where they are on unless `BLOOM_D3D12_RAYS=0`; this
//! test sets both to 1).
//!
//! Without ray queries on the adapter the test says so and passes, unless
//! `BLOOM_REQUIRE_RAY_QUERY=1`: then it fails, so a run that was meant to trace cannot pass
//! without tracing.

use bloom_shared::gpu;
use bloom_shared::gpu::util::DeviceExt;

const SHADER: &str = r#"
enable wgpu_ray_query;

@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var<storage, read_write> out: array<f32, 8>;

fn trace(origin: vec3<f32>, at: u32) {
    var query: ray_query;
    rayQueryInitialize(&query, scene, RayDesc(0u, 0xFFu, 0.0, 100.0, origin, vec3<f32>(0.0, 0.0, 1.0)));
    loop {
        if (!rayQueryProceed(&query)) { break; }
    }
    let hit = rayQueryGetCommittedIntersection(&query);
    out[at] = f32(hit.kind);
    out[at + 1u] = hit.t;
    out[at + 2u] = f32(hit.instance_custom_data);
    out[at + 3u] = hit.barycentrics.x;
}

@compute @workgroup_size(1)
fn main() {
    // Through the triangle, which the instance moves to z = 2.
    trace(vec3<f32>(0.25, 0.25, -1.0), 0u);
    // Beside it.
    trace(vec3<f32>(5.0, 5.0, -1.0), 4u);
}
"#;

#[test]
fn a_ray_hits_a_known_triangle_and_another_misses() {
    // Before the adapter is asked for its features (Android has them off by default); the only
    // test of this binary.
    std::env::set_var("BLOOM_VULKAN_RAYS", "1");
    std::env::set_var("BLOOM_D3D12_RAYS", "1");
    let required = std::env::var("BLOOM_REQUIRE_RAY_QUERY").as_deref() == Ok("1");
    // WGPU_VALIDATION=1 turns the validation layer on, as in the golden suite.
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
    });
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
    else {
        assert!(!required, "no adapter, and BLOOM_REQUIRE_RAY_QUERY=1");
        eprintln!("ray query trace: skipped, no adapter");
        return;
    };
    let info = adapter.get_info();
    if !adapter
        .features()
        .contains(gpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        assert!(
            !required,
            "{} ({:?}) offers no ray queries, and BLOOM_REQUIRE_RAY_QUERY=1",
            info.name, info.backend
        );
        eprintln!(
            "ray query trace: skipped, {} offers no ray queries",
            info.name
        );
        return;
    }
    eprintln!("ray query trace: {} ({:?})", info.name, info.backend);
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features: gpu::Features::EXPERIMENTAL_RAY_QUERY,
        // wgpu refuses an experimental feature without this (ExperimentalFeaturesNotEnabled);
        // Bloom's backends ignore it.
        experimental_features: unsafe { gpu::ExperimentalFeatures::enabled() },
        // And the counts of acceleration structures, which it validates a build against (0 by
        // default): the adapter's own.
        required_limits:
            gpu::Limits::default().using_acceleration_structure_values(adapter.limits()),
        ..Default::default()
    }))
    .expect("a device with ray queries");

    let corners: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let vertices = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
        label: Some("triangle"),
        contents: bytemuck::cast_slice(&corners),
        usage: gpu::BufferUsages::BLAS_INPUT | gpu::BufferUsages::VERTEX,
    });
    let indices = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
        label: Some("triangle indices"),
        contents: bytemuck::cast_slice(&[0u32, 1, 2]),
        usage: gpu::BufferUsages::BLAS_INPUT | gpu::BufferUsages::INDEX,
    });
    let size = gpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: gpu::VertexFormat::Float32x3,
        vertex_count: 3,
        index_format: Some(gpu::IndexFormat::Uint32),
        index_count: Some(3),
        flags: gpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    let blas = device.create_blas(
        &gpu::CreateBlasDescriptor {
            label: Some("triangle"),
            flags: gpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: gpu::AccelerationStructureUpdateMode::Build,
        },
        gpu::BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![size.clone()],
        },
    );
    let mut tlas = device.create_tlas(&gpu::CreateTlasDescriptor {
        label: Some("scene"),
        max_instances: 2,
        flags: gpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: gpu::AccelerationStructureUpdateMode::Build,
    });
    // Rows of 4: moved 2 along z. Slot 0 stays empty: the hit is the instance in slot 1.
    let moved = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0];
    tlas.set(1, Some(gpu::TlasInstance::new(&blas, moved, 7, 0xff)));

    let out = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("hits"),
        size: 32,
        usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("hits read"),
        size: 32,
        usage: gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("trace"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
        label: Some("trace"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("trace"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::AccelerationStructure(&tlas),
            },
            gpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    encoder.build_acceleration_structures(
        std::iter::once(gpu::BlasBuildEntry {
            blas: &blas,
            geometry: gpu::BlasGeometries::TriangleGeometries(vec![gpu::BlasTriangleGeometry {
                size: &size,
                vertex_buffer: &vertices,
                first_vertex: 0,
                vertex_stride: 12,
                index_buffer: Some(&indices),
                first_index: Some(0),
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        }),
        &tlas,
    );
    {
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("trace"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, 32);
    queue.submit(std::iter::once(encoder.finish()));

    let slice = read.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(gpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().expect("map callback").expect("map ok");
    let data = slice.get_mapped_range();
    let hits: Vec<f32> = bytemuck::pod_collect_to_vec::<u8, f32>(&data[..]);
    drop(data);
    eprintln!("ray query trace: {hits:?}");

    // RAY_QUERY_INTERSECTION_TRIANGLE is 1, NONE is 0.
    assert_eq!(hits[0], 1.0, "the first ray hits a triangle: {hits:?}");
    assert!((hits[1] - 3.0).abs() < 1e-4, "at t = 3: {hits:?}");
    assert_eq!(hits[2], 7.0, "of the instance with custom data 7: {hits:?}");
    // (0.25, 0.25) in the triangle (0,0), (1,0), (0,1): 0.25 of the second corner.
    assert!((hits[3] - 0.25).abs() < 1e-4, "barycentrics: {hits:?}");
    assert_eq!(hits[4], 0.0, "the second ray misses: {hits:?}");
}
