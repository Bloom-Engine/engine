//! An indirect draw's first instance reaches `@builtin(instance_index)` (#269).
//!
//! Eight indirect draws of one point each, draw `i` with first instance `i`, into a target
//! eight pixels wide: the vertex shader puts the point at the pixel its instance index names
//! and colours it by that index. With the first instance lost (wgpu 29 on DX12), every draw
//! lands on pixel 0. Plain and indexed draws, one draw at a time and many at once, and many
//! with their count from the GPU where the adapter has that.
//!
//! Runs on a non-CPU GPU adapter and skips without one, like the golden suite.

use bloom_shared::gpu;
use bloom_shared::gpu::util::DeviceExt;

const DRAWS: u32 = 8;

const WGSL: &str = r#"
struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) instance: u32,
}

@vertex
fn vs_main(@builtin(instance_index) instance: u32) -> Out {
    let x = (f32(instance) + 0.5) / 8.0 * 2.0 - 1.0;
    return Out(vec4<f32>(x, 0.0, 0.0, 1.0), instance);
}

@fragment
fn fs_main(input: Out) -> @location(0) vec4<u32> {
    return vec4<u32>(input.instance + 1u, 0u, 0u, 1u);
}
"#;

fn device() -> Option<(gpu::Device, gpu::Queue)> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..gpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if adapter.get_info().device_type == gpu::DeviceType::Cpu {
        return None;
    }
    if !adapter
        .features()
        .contains(gpu::Features::INDIRECT_FIRST_INSTANCE)
    {
        eprintln!("skip: no INDIRECT_FIRST_INSTANCE");
        return None;
    }
    let mut counted = adapter.features() & gpu::Features::MULTI_DRAW_INDIRECT_COUNT;
    // wgpu's DX12 offers counted draws but drops their first instance (#269): every draw reads
    // instance 0. Not asked for there, so that case is skipped; Bloom's Direct3D 12 keeps it.
    if !cfg!(any(feature = "d3d12-backend", bloom_d3d12))
        && adapter.get_info().backend == gpu::Backend::Dx12
    {
        eprintln!("skip of the counted draws: wgpu's DX12 drops their first instance (#269)");
        counted = gpu::Features::empty();
    }
    pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features: gpu::Features::INDIRECT_FIRST_INSTANCE | counted,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()
}

/// What the eight pixels hold after the draws `draw` records: the instance index plus one,
/// 0 where nothing was drawn.
fn render(
    device: &gpu::Device,
    queue: &gpu::Queue,
    indexed: bool,
    draw: impl FnOnce(&mut gpu::RenderPass<'_>, &gpu::Buffer),
) -> Vec<u32> {
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("first instance"),
        source: gpu::ShaderSource::Wgsl(WGSL.into()),
    });
    let layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor::default());
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("first instance"),
        layout: Some(&layout),
        vertex: gpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: gpu::PrimitiveState {
            topology: gpu::PrimitiveTopology::PointList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(gpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(gpu::ColorTargetState {
                format: gpu::TextureFormat::R32Uint,
                blend: None,
                write_mask: gpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let target = device.create_texture(&gpu::TextureDescriptor {
        label: Some("first instance"),
        size: gpu::Extent3d {
            width: DRAWS,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: gpu::TextureFormat::R32Uint,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    // Draw i: one vertex (or index), one instance, first instance i. Indexed:
    // index_count, instance_count, first_index, base_vertex, first_instance.
    let words: Vec<u32> = (0..DRAWS)
        .flat_map(|i| match indexed {
            true => vec![1, 1, 0, 0, i],
            false => vec![1, 1, 0, i],
        })
        .collect();
    let arguments = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
        label: Some("first instance arguments"),
        contents: bytemuck::cast_slice(&words),
        usage: gpu::BufferUsages::INDIRECT,
    });
    let indices = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
        label: Some("first instance indices"),
        contents: bytemuck::cast_slice(&[0u32]),
        usage: gpu::BufferUsages::INDEX,
    });
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("first instance readback"),
        size: 256,
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("first instance"),
            color: &[Some(gpu::ColorTarget::new(
                &view,
                gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                gpu::StoreOp::Store,
            ))],
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_index_buffer(indices.slice(..), gpu::IndexFormat::Uint32);
        draw(&mut pass, &arguments);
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
            width: DRAWS,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));
    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(gpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().expect("map callback").expect("map ok");
    let data = slice.get_mapped_range();
    let pixels: &[u32] = bytemuck::cast_slice(&data[..DRAWS as usize * 4]);
    pixels.to_vec()
}

fn expected() -> Vec<u32> {
    (1..=DRAWS).collect()
}

#[test]
fn first_instance_reaches_the_shader_in_indirect_draws() {
    let Some((device, queue)) = device() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let stride = |indexed: bool| if indexed { 20 } else { 16 };
    for indexed in [false, true] {
        let many = render(&device, &queue, indexed, |pass, arguments| match indexed {
            true => pass.multi_draw_indexed_indirect(arguments, 0, DRAWS),
            false => pass.multi_draw_indirect(arguments, 0, DRAWS),
        });
        assert_eq!(many, expected(), "many at once, indexed {indexed}");
        let one_by_one = render(&device, &queue, indexed, |pass, arguments| {
            for i in 0..u64::from(DRAWS) {
                let at = i * stride(indexed);
                match indexed {
                    true => pass.draw_indexed_indirect(arguments, at),
                    false => pass.draw_indirect(arguments, at),
                }
            }
        });
        assert_eq!(one_by_one, expected(), "one at a time, indexed {indexed}");
        if !device
            .features()
            .contains(gpu::Features::MULTI_DRAW_INDIRECT_COUNT)
        {
            eprintln!("skip: no MULTI_DRAW_INDIRECT_COUNT");
            continue;
        }
        // The GPU says 5 of at most 8: draws 5 to 7 are not drawn.
        let count = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("first instance count"),
            contents: bytemuck::cast_slice(&[0u32, 5]),
            usage: gpu::BufferUsages::INDIRECT,
        });
        let counted = render(&device, &queue, indexed, |pass, arguments| match indexed {
            true => pass.multi_draw_indexed_indirect_count(arguments, 0, &count, 4, DRAWS),
            false => pass.multi_draw_indirect_count(arguments, 0, &count, 4, DRAWS),
        });
        assert_eq!(
            counted,
            [1, 2, 3, 4, 5, 0, 0, 0],
            "counted, indexed {indexed}"
        );
    }
}
