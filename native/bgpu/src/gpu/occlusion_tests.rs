//! Occlusion queries on the build's backend, through the facade only
//! (`CommandEncoder::begin_render_occluded`). In one pass, query 0 holds a triangle that passes
//! the depth test and query 1 one that fails it; query 2 is never written. Resolved: 0 is not 0,
//! 1 and 2 are 0. The same set is used again with the two swapped, so a query written before is
//! written anew (Vulkan resets it, Metal and Direct3D 12 write over it).

use super::resolve_tests::device;
use crate::gpu;

const SIZE: u32 = 16;

const SHADER: &str = "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var corners = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4<f32>(corners[i], 0.5, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0);
}
";

fn pipeline(
    device: &gpu::Device,
    module: &gpu::ShaderModule,
    compare: gpu::CompareFunction,
) -> gpu::RenderPipeline {
    device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("occlusion"),
        layout: None,
        vertex: gpu::VertexState {
            module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: gpu::PrimitiveState::default(),
        depth_stencil: Some(gpu::DepthStencilState {
            format: gpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(compare),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: gpu::MultisampleState::default(),
        fragment: Some(gpu::FragmentState {
            module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(gpu::TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn texture(device: &gpu::Device, format: gpu::TextureFormat) -> gpu::Texture {
    device.create_texture(&gpu::TextureDescriptor {
        label: Some("occlusion"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

#[test]
fn occlusion_queries_count_what_passes_and_resolve_to_zero_when_unwritten() {
    let Some((device, queue)) = device() else {
        return;
    };
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("occlusion"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let seen = pipeline(&device, &module, gpu::CompareFunction::Always);
    let hidden = pipeline(&device, &module, gpu::CompareFunction::Never);
    let colour = texture(&device, gpu::TextureFormat::Rgba8Unorm);
    let depth = texture(&device, gpu::TextureFormat::Depth32Float);
    let (colour, depth) = (
        colour.create_view(&Default::default()),
        depth.create_view(&Default::default()),
    );
    let queries = device.create_query_set(&gpu::QuerySetDescriptor {
        label: Some("occlusion"),
        ty: gpu::QueryType::Occlusion,
        count: 3,
    });
    let resolved = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("occlusion resolved"),
        size: 24,
        usage: gpu::BufferUsages::QUERY_RESOLVE | gpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("occlusion readback"),
        size: 24,
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    for (round, order) in [[&seen, &hidden], [&hidden, &seen]].into_iter().enumerate() {
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("occlusion"),
        });
        {
            let color = [Some(gpu::ColorTarget::new(
                &colour,
                gpu::LoadOp::Clear(gpu::Color::BLACK),
                gpu::StoreOp::Store,
            ))];
            let targets = gpu::RenderTargets {
                label: Some("occlusion"),
                color: &color,
                depth: Some(gpu::DepthTarget::new(
                    &depth,
                    gpu::LoadOp::Clear(1.0),
                    gpu::StoreOp::Discard,
                )),
                timestamps: None,
            };
            let mut pass = encoder.begin_render_occluded(&targets, &queries);
            for (index, pipeline) in order.into_iter().enumerate() {
                pass.set_pipeline(pipeline);
                pass.begin_occlusion_query(index as u32);
                pass.draw(0..3, 0..1);
                pass.end_occlusion_query();
            }
        }
        encoder.resolve_query_set(&queries, 0..3, &resolved, 0);
        encoder.copy_buffer_to_buffer(&resolved, 0, &readback, 0, 24);
        queue.submit(Some(encoder.finish()));
        let (send, receive) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(gpu::MapMode::Read, move |result| {
                let _ = send.send(result);
            });
        let _ = device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        receive.recv().expect("the callback").expect("mapped");
        let results: Vec<u64> = readback
            .slice(..)
            .get_mapped_range()
            .chunks_exact(8)
            .map(|bytes| u64::from_le_bytes(bytes.try_into().expect("8 bytes")))
            .collect();
        readback.unmap();
        eprintln!("occlusion: round {round}: {results:?}");
        let (passed, failed) = if round == 0 { (0, 1) } else { (1, 0) };
        assert_ne!(
            results[passed], 0,
            "round {round}: the triangle that passes"
        );
        assert_eq!(results[failed], 0, "round {round}: the triangle that fails");
        assert_eq!(results[2], 0, "round {round}: a query never written");
    }
    eprintln!("occlusion: ok");
}
