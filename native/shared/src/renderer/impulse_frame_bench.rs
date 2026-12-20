//! Offscreen frame = field history copy, field update and opaque grass pass.
use super::{ImpulseField, MAX_SPLATS_PER_FRAME};
use crate::gpu::{self, util::DeviceExt};
use crate::renderer::{
    formats, mat4_look_at, mat4_multiply, mat4_ortho,
    material_pipeline::{Bucket, FragmentProfile},
    material_system::{MaterialSystem, PerViewUniforms},
    skin_scattering, IndexBuffer, MeshDrawRef, Vertex3D, VertexLayout, IDENTITY_MAT4,
};

const BLADES: u32 = 200_000;
const WARMUP: usize = 32;
const FRAMES: usize = 201;
const BLADE: &str = r#"
#include "material_abi.wgsl"
@vertex fn vs_main(@location(0) pos: vec3<f32>, @location(7) root: vec3<f32>)
    -> @builtin(position) vec4<f32> {
    var world = root + pos;
    // bend
    return view.view_proj * vec4<f32>(world, 1.0);
}
@fragment fn fs_main() -> OpaqueOut {
    let grass = vec4<f32>(0.12, 0.32, 0.04, 1.0);
    return OpaqueOut(grass, vec2<f32>(0.0, 0.9), vec2<f32>(0.0), grass);
}
"#;
const BEND: &str = r#"
    let push = impulse_push(root.xz);
    let down = impulse_at(root.xz);
    world += (pos.y / 0.6) * vec3<f32>(0.3 * push.x, -0.5 * down, 0.3 * push.y);
"#;
// The bend plus the live bodies, the spring and the trample memory.
const FOLIAGE: &str = r#"
    let push = impulse_push(root.xz);
    let down = impulse_at(root.xz);
    let spring = impulse_spring_at(root.xz);
    let flat = impulse_memory_at(root.xz);
    let tip = pos.y / 0.6;
    world += tip * (vec3<f32>(0.3 * (push.x + spring.x), -0.5 * max(down, flat), 0.3 * (push.y + spring.y))
        + interactor_push(world));
"#;

fn grass(device: &gpu::Device, queue: &gpu::Queue) -> (MaterialSystem, [u32; 3]) {
    let joint = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("grass_joint_stub"),
        size: 64 << 10,
        usage: gpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let mut sys = MaterialSystem::new(device, queue, &joint);
    let bent = format!(
        "// bloom: reads_impulse\n{}",
        BLADE.replace("// bend", BEND)
    );
    let foliage = format!(
        "// bloom: reads_impulse\n{}",
        BLADE.replace("// bend", FOLIAGE)
    );
    let materials = [BLADE, &bent, &foliage].map(|source| {
        sys.compile(
            device,
            source,
            FragmentProfile::Opaque,
            Bucket::Opaque,
            false,
            true,
            formats::HDR_FORMAT,
            formats::MATERIAL_FORMAT,
            formats::VELOCITY_FORMAT,
            gpu::TextureFormat::Rgba8Unorm,
            formats::DEPTH_FORMAT,
        )
        .unwrap()
    });
    // Fixed jittered grid, one persistent instance buffer shared by both variants.
    let mut seed = 42u32;
    let mut jitter = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216.0
    };
    let mut roots = Vec::with_capacity(BLADES as usize * 9);
    for i in 0..BLADES {
        let x = ((i % 500) as f32 + jitter()) * (64.0 / 500.0) - 32.0;
        let z = ((i / 500) as f32 + jitter()) * (64.0 / 400.0) - 32.0;
        roots.extend([x, 0., z, 0., 1., 1., 1., 1., 1.]);
    }
    let instances = sys.create_instance_buffer(device, queue, &roots, BLADES);
    let id = IDENTITY_MAT4;
    sys.submit_draw_instanced(
        device,
        &joint,
        materials[0],
        1,
        0,
        instances,
        BLADES,
        id,
        id,
        id,
        [1.; 4],
        [0; 4],
        1.,
        ([0.; 3], None),
    );
    sys.flush_per_draw(queue);
    (sys, materials)
}

fn target(device: &gpu::Device, format: gpu::TextureFormat) -> gpu::TextureView {
    device
        .create_texture(&gpu::TextureDescriptor {
            label: Some("grass_target"),
            size: gpu::Extent3d {
                width: 1920,
                height: 1080,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn report(label: &str, mut ms: Vec<f64>) -> f64 {
    ms.sort_unstable_by(f64::total_cmp);
    let median = ms[FRAMES / 2];
    eprintln!(
        "{label}: {median:.4} ms [P25 {:.4}, P75 {:.4}]",
        ms[FRAMES / 4],
        ms[3 * FRAMES / 4]
    );
    median
}

pub(super) fn time_grass_frames(device: &gpu::Device, queue: &gpu::Queue) {
    let (mut sys, materials) = grass(device, queue);
    let vertices = [
        [-0.025, 0.0],
        [0.025, 0.0],
        [-0.022, 0.2],
        [0.022, 0.2],
        [-0.015, 0.4],
        [0.015, 0.4],
        [0.0, 0.6],
    ]
    .map(|[x, y]| Vertex3D {
        position: [x, y, 0.0],
        ..Default::default()
    });
    let vb = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
        label: Some("blade"),
        contents: bytemuck::cast_slice(&vertices),
        usage: gpu::BufferUsages::VERTEX,
    });
    let indices = [0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5, 4, 5, 6];
    let ib = IndexBuffer::new(device, "blade", &indices, gpu::BufferUsages::INDEX);
    let colors: Vec<_> = skin_scattering::main_pass_targets(None)
        .into_iter()
        .map(|t| target(device, t.unwrap().format))
        .collect();
    let attachments: Vec<_> = colors
        .iter()
        .map(|view| {
            Some(gpu::ColorTarget::new(
                view,
                gpu::LoadOp::Clear(gpu::Color::BLACK),
                gpu::StoreOp::Store,
            ))
        })
        .collect();
    let depth = target(device, formats::DEPTH_FORMAT);

    // Metal skips empty passes, including their timestamps. Dispatch one
    // thread and use its end timestamp so the marker itself isn't timed.
    let marker = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
        label: Some("grass_frame_start"),
        layout: None,
        module: &device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("grass_frame_start"),
            source: gpu::ShaderSource::Wgsl("@compute @workgroup_size(1) fn start() {}".into()),
        }),
        entry_point: Some("start"),
        compilation_options: Default::default(),
        cache: None,
    });
    let queries = device.create_query_set(&gpu::QuerySetDescriptor {
        label: None,
        ty: gpu::QueryType::Timestamp,
        count: 4,
    });
    let buffer = |usage| {
        device.create_buffer(&gpu::BufferDescriptor {
            label: None,
            size: 32,
            usage,
            mapped_at_creation: false,
        })
    };
    let resolve = buffer(gpu::BufferUsages::QUERY_RESOLVE | gpu::BufferUsages::COPY_SRC);
    let readback = buffer(gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ);
    eprintln!("1920x1080, {BLADES} blades, 512² field, GPU median and middle half, {FRAMES} frames each after {WARMUP} warm-up pairs");
    // The last pair: the bend against the full foliage material with 64 bodies walking.
    for (count, bodies, pair) in [
        (MAX_SPLATS_PER_FRAME, 0, [0, 1]),
        (0, 0, [0, 1]),
        (MAX_SPLATS_PER_FRAME, super::MAX_INTERACTORS, [1, 2]),
    ] {
        // Fresh history for the empty-field control. A and B advance the field
        // every frame, as in Renderer, changing only the grass material (with no
        // splat and no body, as in the control, that runs no pass after the first).
        let mut field = ImpulseField::with_size(device, 512, 128.);
        field.follow = true;
        sys.set_impulse_views(device, &field);
        let mut samples = [Vec::new(), Vec::new()];
        for frame in 0..2 * (WARMUP + FRAMES) {
            let variant = frame % 2;
            sys.commands[0].material = materials[pair[variant]];
            let t = frame as f32 / 60.;
            let x = 1.5 * t.sin();
            let eye = [x, 20., 30.];
            field.prepare(eye);
            for i in 0..bodies {
                let (dz, dx) = (t * 0.7 + i as f32).sin_cos();
                let (x, z) = (
                    (i % 8) as f32 * 8. - 28. + dx,
                    (i / 8) as f32 * 8. - 28. + dz,
                );
                assert!(field.interactors.set(i, [x, 0.3, z], [x, 1.6, z], 0.4, 0.3));
            }
            assert!(field.interactors.set_count(bodies));
            for i in 0..count {
                let (dz, dx) = (t + i as f32).sin_cos();
                field.submit_splat(
                    (i % 8) as f32 * 8. - 28. + 2. * dx,
                    (i / 8) as f32 * 10. - 25. + 2. * dz,
                    1.5,
                    1.,
                );
            }
            let mut view: PerViewUniforms = bytemuck::Zeroable::zeroed();
            view.view_proj = mat4_multiply(
                mat4_ortho(-34., 34., -19.125, 19.125, 0.1, 80.),
                mat4_look_at(eye, [x, 0., 0.], [0., 1., 0.]),
            );
            view.impulse_rect = field.rect;
            view.impulse_prev_rect = field.prev_rect;
            sys.update_frame_uniforms(device, queue, &bytemuck::Zeroable::zeroed(), &view);

            let mut encoder = device.create_command_encoder(&Default::default());
            // Copies have no timestamp slots. Mark the start immediately before
            // the history copy and take the end of the opaque pass, once.
            {
                let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                    label: Some("grass_frame_start"),
                    timestamp_writes: Some(gpu::ComputePassTimestampWrites {
                        query_set: &queries,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }),
                });
                pass.set_pipeline(&marker);
                pass.dispatch_workgroups(1, 1, 1);
            }
            field.update(queue, &mut encoder);
            {
                let mut pass = encoder.begin_render(&gpu::RenderTargets {
                    label: Some("grass"),
                    color: &attachments,
                    depth: Some(gpu::DepthTarget::new(
                        &depth,
                        gpu::LoadOp::Clear(1.),
                        gpu::StoreOp::Store,
                    )),
                    timestamps: Some(gpu::RenderPassTimestampWrites {
                        query_set: &queries,
                        beginning_of_pass_write_index: Some(2),
                        end_of_pass_write_index: Some(3),
                    }),
                });
                sys.dispatch(&mut pass, None, None, |_, _| {
                    Some((
                        MeshDrawRef {
                            vertex: &vb,
                            index: &ib,
                            first_index: 0,
                            index_count: indices.len() as u32,
                            base_vertex: 0,
                            layout: VertexLayout::Full96,
                        },
                        [-0.025, 0., 0.],
                        [0.025, 0.6, 0.],
                    ))
                });
            }
            // Drain outside the timed interval so adjacent A/B frames cannot
            // overlap on a tile GPU. Only GPU timestamps enter the statistics.
            encoder.resolve_query_set(&queries, 0..4, &resolve, 0);
            encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, 32);
            queue.submit([encoder.finish()]);
            let slice = readback.slice(..);
            slice.map_async(gpu::MapMode::Read, |r| r.unwrap());
            let _ = device.poll(gpu::PollType::wait_indefinitely());
            let data = slice.get_mapped_range();
            let ticks: &[u64] = bytemuck::cast_slice(&data);
            assert!(
                ticks[1] > 0 && ticks[3] > ticks[2],
                "invalid frame timestamps: {ticks:?}"
            );
            // Where render and compute passes stamp different clocks (Bloom's Metal), only
            // the grass pass itself is timed; `impulse_gpu_time` times the field.
            let start = if ticks[3] > ticks[1] {
                ticks[1]
            } else {
                ticks[2]
            };
            if frame == 0 && start == ticks[2] {
                eprintln!("render and compute timestamps disagree: timing the grass pass only");
            }
            if frame >= 2 * WARMUP {
                samples[variant]
                    .push((ticks[3] - start) as f64 * queue.get_timestamp_period() as f64 / 1e6);
            }
            drop(data);
            readback.unmap();
        }
        let [a, b] = samples;
        let paired = b.iter().zip(&a).map(|(b, a)| b - a).collect();
        eprintln!("{count} splats/frame, {bodies} interactors");
        let names = [
            "plain",
            "reads_impulse",
            "foliage: + spring, memory, interactor_push",
        ];
        let a = report(&format!("A ({})", names[pair[0]]), a);
        let b = report(&format!("B ({})", names[pair[1]]), b);
        report("B - A (paired)", paired);
        eprintln!("Difference of medians: {:+.4} ms", b - a);
    }
}
