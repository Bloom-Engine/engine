//! A refit is ordered after the trace that read the structure before it (docs/rfc/0004-bgpu.md,
//! step 5; the API half of the engine's `a_refit_is_ordered_after_the_previous_trace`, issue 430).
//! On Metal with a residency set, a trace pass names the TLAS but not the meshes under it, and
//! hazard tracking orders passes only by what they name; the other backends order it with their
//! barriers.
//!
//! A 64 x 64 grid of vertices is moved every frame by a compute pass, its BLAS refitted, and 4096
//! rays traced against it into that frame's part of a results buffer: 40 frames submitted without
//! waiting, so frame N's trace can overlap frame N+1's refit, then the same frames each waited
//! for. Every frame's hits must be on that frame's surface (computed here too), and the two runs
//! must agree. `BGPU_REFIT_FRAMES` sets another frame count.
//!
//! Without ray queries on the adapter the test says so and passes, unless
//! `BGPU_REQUIRE_RAY_QUERY=1`.

mod common;

use bgpu::gpu;
use bgpu::gpu::util::{BufferInitDescriptor, DeviceExt};

const SIDE: u32 = 64;
const RAYS: u32 = SIDE * SIDE;

const MOVE: &str = r#"
struct Frame { index: u32, phase: f32 }

fn height(x: f32, y: f32, phase: f32) -> f32 {
    return 2.0 + 0.5 * sin(phase + 6.0 * x) * cos(0.7 * phase + 5.0 * y);
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read_write> vertices: array<f32>;

@compute @workgroup_size(64) fn move_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = f32(id.x % 64u) / 63.0;
    let y = f32(id.x / 64u) / 63.0;
    vertices[id.x * 3u] = x;
    vertices[id.x * 3u + 1u] = y;
    vertices[id.x * 3u + 2u] = height(x, y, frame.phase);
}
"#;

const TRACE: &str = r#"
enable wgpu_ray_query;

struct Frame { index: u32, phase: f32 }

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var scene: acceleration_structure;
@group(0) @binding(2) var<storage, read_write> hits: array<f32>;

@compute @workgroup_size(64) fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let origin = vec3<f32>((f32(id.x % 64u) + 0.5) / 64.0, (f32(id.x / 64u) + 0.5) / 64.0, 0.0);
    var query: ray_query;
    rayQueryInitialize(&query, scene, RayDesc(0u, 0xFFu, 0.0, 100.0, origin, vec3<f32>(0.0, 0.0, 1.0)));
    loop {
        if (!rayQueryProceed(&query)) { break; }
    }
    let hit = rayQueryGetCommittedIntersection(&query);
    hits[frame.index * 4096u + id.x] = select(-1.0, hit.t, hit.kind != 0u);
}
"#;

fn phase(frame: u32) -> f32 {
    frame as f32 * 0.7
}

/// The surface of frame `frame` at (x, y), as the shader moves the grid there.
fn height(x: f32, y: f32, phase: f32) -> f32 {
    2.0 + 0.5 * (phase + 6.0 * x).sin() * (0.7 * phase + 5.0 * y).cos()
}

/// The height the ray `ray` of frame `frame` must hit: the surface between the grid's vertices,
/// within the triangles' flatness (spacing 1/63: under 0.001 for these waves).
fn expected(frame: u32, ray: u32) -> f32 {
    let x = ((ray % SIDE) as f32 + 0.5) / SIDE as f32;
    let y = ((ray / SIDE) as f32 + 0.5) / SIDE as f32;
    height(x, y, phase(frame))
}

#[test]
fn a_refit_is_ordered_after_the_previous_trace() {
    refits_are_ordered(None, "residency sets as the backend has them");
}

/// The residency case: without residency sets (the instance told it lacks them), a Metal trace
/// pass names the meshes under its TLAS itself, and the refit must still wait for it. Elsewhere,
/// where there are no residency sets, the same run as above.
#[test]
fn a_refit_is_ordered_after_the_previous_trace_without_residency_sets() {
    refits_are_ordered(Some(true), "no residency sets");
}

fn refits_are_ordered(lacking_residency_sets: Option<bool>, what: &str) {
    let required = std::env::var("BGPU_REQUIRE_RAY_QUERY").as_deref() == Ok("1");
    let mut descriptor = gpu::InstanceDescriptor::new_without_display_handle_from_env();
    descriptor.flags = descriptor.flags.with_env();
    descriptor.options.lacking.residency_sets = lacking_residency_sets;
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..descriptor
    });
    let found =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()));
    let Ok(adapter) = found else {
        common::proved_nothing("no GPU adapter");
        return;
    };
    let info = adapter.get_info();
    let rays = gpu::Features::EXPERIMENTAL_RAY_QUERY;
    if !adapter.features().contains(rays) {
        assert!(
            !required,
            "{} ({:?}) offers no ray queries, and BGPU_REQUIRE_RAY_QUERY=1",
            info.name, info.backend
        );
        eprintln!(
            "skip: {} offers no ray queries; the test proved nothing",
            info.name
        );
        return;
    }
    let frames: u32 = std::env::var("BGPU_REFIT_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features: rays,
        experimental_features: unsafe { gpu::ExperimentalFeatures::enabled() },
        required_limits:
            gpu::Limits::default().using_acceleration_structure_values(adapter.limits()),
        ..Default::default()
    }))
    .expect("a device with ray queries");

    let overlapped = run(&device, &queue, frames, false);
    let waited = run(&device, &queue, frames, true);
    for (run, hits) in [("waited", &waited), ("in flight", &overlapped)] {
        let mut off = Vec::new();
        for frame in 0..frames {
            for ray in 0..RAYS {
                let hit = hits[(frame * RAYS + ray) as usize];
                let want = expected(frame, ray);
                if (hit - want).abs() > 0.01 {
                    off.push((frame, ray, hit, want));
                }
            }
        }
        assert!(
            off.is_empty(),
            "{run}: {} of {} rays off their frame's surface, the first {:?} \
             (frame, ray, hit, surface)",
            off.len(),
            frames * RAYS,
            &off[..off.len().min(4)]
        );
    }
    let differ = overlapped
        .iter()
        .zip(&waited)
        .filter(|(a, b)| (*a - *b).abs() > 1e-4)
        .count();
    assert_eq!(
        differ, 0,
        "frames in flight differ from waited frames in {differ} rays"
    );
    eprintln!(
        "refit ordering, {what}: {} ({:?}): {frames} frames of {RAYS} rays, in flight as waited",
        info.name, info.backend
    );
}

/// The hits of `frames` frames, every frame waited for when `wait`.
fn run(device: &gpu::Device, queue: &gpu::Queue, frames: u32, wait: bool) -> Vec<f32> {
    let mut indices = Vec::new();
    for y in 0..SIDE - 1 {
        for x in 0..SIDE - 1 {
            let at = y * SIDE + x;
            indices.extend_from_slice(&[at, at + 1, at + SIDE, at + 1, at + SIDE + 1, at + SIDE]);
        }
    }
    let vertices = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("grid"),
        size: (RAYS * 12) as u64,
        usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::BLAS_INPUT,
        mapped_at_creation: false,
    });
    let index_buffer = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("grid indices"),
        contents: bytemuck::cast_slice(&indices),
        usage: gpu::BufferUsages::BLAS_INPUT,
    });
    // One 256-byte slot a frame: its index and phase.
    let mut slots = vec![0u8; (frames * 256) as usize];
    for frame in 0..frames {
        let at = (frame * 256) as usize;
        slots[at..at + 4].copy_from_slice(&frame.to_le_bytes());
        slots[at + 4..at + 8].copy_from_slice(&phase(frame).to_le_bytes());
    }
    let slots = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("frames"),
        contents: &slots,
        usage: gpu::BufferUsages::UNIFORM,
    });
    let hits_size = (frames * RAYS * 4) as u64;
    let hits = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("hits"),
        size: hits_size,
        usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let size = gpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: gpu::VertexFormat::Float32x3,
        vertex_count: RAYS,
        index_format: Some(gpu::IndexFormat::Uint32),
        index_count: Some(indices.len() as u32),
        flags: gpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    let blas = device.create_blas(
        &gpu::CreateBlasDescriptor {
            label: Some("grid"),
            flags: gpu::AccelerationStructureFlags::ALLOW_UPDATE
                | gpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: gpu::AccelerationStructureUpdateMode::PreferUpdate,
        },
        gpu::BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![size.clone()],
        },
    );
    let mut tlas = device.create_tlas(&gpu::CreateTlasDescriptor {
        label: Some("scene"),
        max_instances: 1,
        flags: gpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: gpu::AccelerationStructureUpdateMode::Build,
    });
    let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    tlas.set(0, Some(gpu::TlasInstance::new(&blas, identity, 0, 0xff)));

    let compute = |source: &str, entry: &str| {
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some(entry),
            source: gpu::ShaderSource::Wgsl(source.into()),
        });
        device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let (mover, tracer) = (compute(MOVE, "move_grid"), compute(TRACE, "trace"));
    let slot = |frame: u32| {
        gpu::BindingResource::Buffer(gpu::BufferBinding {
            buffer: &slots,
            offset: (frame * 256) as u64,
            size: std::num::NonZeroU64::new(8),
        })
    };

    for frame in 0..frames {
        let move_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("move"),
            layout: &mover.get_bind_group_layout(0),
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: slot(frame),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: vertices.as_entire_binding(),
                },
            ],
        });
        let trace_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("trace"),
            layout: &tracer.get_bind_group_layout(0),
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: slot(frame),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::AccelerationStructure(&tlas),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: hits.as_entire_binding(),
                },
            ],
        });
        let mut encoder =
            device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("move"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&mover);
            pass.set_bind_group(0, &move_group, &[]);
            pass.dispatch_workgroups(RAYS / 64, 1, 1);
        }
        encoder.build_acceleration_structures(
            std::iter::once(gpu::BlasBuildEntry {
                blas: &blas,
                geometry: gpu::BlasGeometries::TriangleGeometries(vec![
                    gpu::BlasTriangleGeometry {
                        size: &size,
                        vertex_buffer: &vertices,
                        first_vertex: 0,
                        vertex_stride: 12,
                        index_buffer: Some(&index_buffer),
                        first_index: Some(0),
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    },
                ]),
            }),
            &tlas,
        );
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("trace"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&tracer);
            pass.set_bind_group(0, &trace_group, &[]);
            pass.dispatch_workgroups(RAYS / 64, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        if wait {
            let _ = device.poll(gpu::PollType::wait_indefinitely());
        }
    }

    let read = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("hits read"),
        size: hits_size,
        usage: gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    encoder.copy_buffer_to_buffer(&hits, 0, &read, 0, hits_size);
    queue.submit(Some(encoder.finish()));
    let (send, receive) = std::sync::mpsc::channel();
    read.slice(..).map_async(gpu::MapMode::Read, move |result| {
        let _ = send.send(result);
    });
    let _ = device.poll(gpu::PollType::wait_indefinitely());
    receive.recv().expect("the callback").expect("mapped");
    let data = read.slice(..).get_mapped_range();
    bytemuck::cast_slice::<u8, f32>(&data[..]).to_vec()
}
