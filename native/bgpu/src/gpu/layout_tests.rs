//! A render pipeline's automatic layout, through the facade only
//! (`RenderPipeline::get_bind_group_layout`): a pipeline made with `layout: None` gives the layout
//! of the group its fragment shader reads, a bind group made from that layout feeds the draw, a
//! group the shaders leave out is an empty layout, and an index at the device's `max_bind_groups`
//! is a validation error, not a panic.

use super::resolve_tests::{device, read, target};
use crate::gpu;

const FORMAT: gpu::TextureFormat = gpu::TextureFormat::Rgba8Unorm;

/// Every texel the colour of the uniform.
const SHADER: &str = "
@group(0) @binding(0) var<uniform> colour: vec4<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var corners = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4<f32>(corners[i], 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return colour;
}
";

#[test]
fn a_render_pipelines_automatic_layout_feeds_its_draw() {
    let Some((device, queue)) = device() else {
        return;
    };
    let usage = gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC;
    let drawn = target(&device, 1, usage);
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("automatic layout"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("automatic layout"),
        layout: None,
        vertex: gpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: gpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: gpu::MultisampleState::default(),
        fragment: Some(gpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(FORMAT.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let colour = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("colour"),
        size: 16,
        usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let blue = [0.0f32, 0.0, 1.0, 1.0];
    let bytes: Vec<u8> = blue.iter().flat_map(|v| v.to_le_bytes()).collect();
    queue.write_buffer(&colour, 0, &bytes);
    let group = device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("colour"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[gpu::BindGroupEntry {
            binding: 0,
            resource: colour.as_entire_binding(),
        }],
    });

    // A group the shaders leave out: an empty layout, and no error.
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    let _empty = pipeline.get_bind_group_layout(1);
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "group 1 is empty, not an error: {error:?}");
    // At the device's limit: a validation error, and still a layout.
    let past = device.limits().max_bind_groups;
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    let _past = pipeline.get_bind_group_layout(past);
    let error = pollster::block_on(scope.pop()).expect("an index at the limit is an error");
    eprintln!("automatic layout: get_bind_group_layout({past}): {error}");

    let view = drawn.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("automatic layout"),
    });
    {
        let color = [Some(gpu::ColorTarget::new(
            &view,
            gpu::LoadOp::Clear(gpu::Color::BLACK),
            gpu::StoreOp::Store,
        ))];
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("automatic layout"),
            color: &color,
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
    let (bytes, row) = read(&device, &queue, encoder, &drawn);
    let middle = (row * 32 + 32 * 4) as usize;
    assert_eq!(
        &bytes[middle..middle + 4],
        &[0, 0, 255, 255],
        "the uniform's colour"
    );
    eprintln!("automatic layout: ok");
}
