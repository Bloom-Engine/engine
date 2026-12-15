//! A read-only depth target (`DepthTarget::read_only_depth`, WebGPU's `depthReadOnly`), through
//! the facade only. A depth texture is cleared to 0.6 and stored; a second pass holds it read-only,
//! with a clear to 1 that must not happen, and draws the left half at depth 0.25 (passes Less) and
//! the right half at 0.75 (fails). On Vulkan and Metal the fragment shader samples the same depth
//! texture in that pass and writes it to red: the left half is (153, 255, 0, 255), the right half
//! the clear colour. Direct3D 12 cannot sample it in the pass yet: there the group that shows it
//! is a validation error, and a flat colour is drawn instead.

use super::resolve_tests::{device, read, target};
use crate::gpu;

const SIZE: u32 = 64;
const DEPTH: gpu::TextureFormat = gpu::TextureFormat::Depth32Float;

/// Vertices 0..6 the left half at 0.25, 6..12 the right half at 0.75.
const SHADER: &str = "
@group(0) @binding(0) var depth: texture_depth_2d;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var x = array<f32, 6>(-1.0, 0.0, -1.0, -1.0, 0.0, 0.0);
    var y = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);
    let right = f32(i / 6u);
    return vec4<f32>(x[i % 6u] + right, y[i % 6u], 0.25 + 0.5 * right, 1.0);
}
@fragment fn sampled(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(depth, vec2<i32>(at.xy), 0), 1.0, 0.0, 1.0);
}
@fragment fn flat() -> @location(0) vec4<f32> {
    return vec4<f32>(0.6, 1.0, 0.0, 1.0);
}
";

#[test]
fn a_read_only_depth_target_is_tested_against_kept_and_sampled() {
    let Some((device, queue)) = device() else {
        return;
    };
    let d3d12 = cfg!(bloom_d3d12);
    let depth = device.create_texture(&gpu::TextureDescriptor {
        label: Some("read-only depth"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: DEPTH,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth_view = depth.create_view(&Default::default());
    let usage = gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC;
    let colour = target(&device, 1, usage);
    let colour_view = colour.create_view(&Default::default());
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("read-only depth"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = |fragment: &str| {
        device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some(fragment),
            layout: None,
            vertex: gpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: gpu::PrimitiveState::default(),
            depth_stencil: Some(gpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(false),
                depth_compare: Some(gpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: gpu::MultisampleState::default(),
            fragment: Some(gpu::FragmentState {
                module: &module,
                entry_point: Some(fragment),
                compilation_options: Default::default(),
                targets: &[Some(gpu::TextureFormat::Rgba8Unorm.into())],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let (sampled, flat) = (pipeline("sampled"), pipeline("flat"));
    let group = device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("read-only depth"),
        layout: &sampled.get_bind_group_layout(0),
        entries: &[gpu::BindGroupEntry {
            binding: 0,
            resource: gpu::BindingResource::TextureView(&depth_view),
        }],
    });

    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("read-only depth"),
    });
    encoder.begin_render(&gpu::RenderTargets {
        label: Some("depth to 0.6"),
        color: &[],
        depth: Some(gpu::DepthTarget::new(
            &depth_view,
            gpu::LoadOp::Clear(0.6),
            gpu::StoreOp::Store,
        )),
        timestamps: None,
    });
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    {
        let color = [Some(gpu::ColorTarget::new(
            &colour_view,
            gpu::LoadOp::Clear(gpu::Color::BLACK),
            gpu::StoreOp::Store,
        ))];
        // The clear to 1 is not done: the depth is only read.
        let depth =
            gpu::DepthTarget::new(&depth_view, gpu::LoadOp::Clear(1.0), gpu::StoreOp::Discard)
                .read_only_depth();
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("read-only depth"),
            color: &color,
            depth: Some(depth),
            timestamps: None,
        });
        pass.set_pipeline(if d3d12 { &flat } else { &sampled });
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..12, 0..1);
    }
    let error = pollster::block_on(scope.pop());
    match d3d12 {
        true => eprintln!(
            "read-only depth: sampled in the pass: {}",
            error.expect("an error")
        ),
        false => assert!(
            error.is_none(),
            "sampling a read-only depth target: {error:?}"
        ),
    }
    let (bytes, row) = read(&device, &queue, encoder, &colour);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let at = (y * row + x * 4) as usize;
            let want = if x < SIZE / 2 {
                [153, 255, 0, 255]
            } else {
                [0, 0, 0, 255]
            };
            assert_eq!(bytes[at..at + 4], want, "texel ({x}, {y})");
        }
    }
    eprintln!("read-only depth: ok");
}
