//! The blend constant (`RenderPass::set_blend_constant`), through the facade only. A white quad is
//! blended as source × constant, destination × 0: the target takes the constant's colour. Set to
//! (0.2, 0.4, 0.6, 1) it is (51, 102, 153, 255) in every texel; never set in the pass it is
//! WebGPU's 0 (a list that last had another pass's would show it).

use super::resolve_tests::{device, read, target};
use crate::gpu;

const SIZE: u32 = 64;
const FORMAT: gpu::TextureFormat = gpu::TextureFormat::Rgba8Unorm;

const SHADER: &str = "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var corners = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4<f32>(corners[i], 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0);
}
";

fn draw(
    device: &gpu::Device,
    queue: &gpu::Queue,
    pipeline: &gpu::RenderPipeline,
    constant: Option<gpu::Color>,
) -> Vec<[u8; 4]> {
    let usage = gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC;
    let colour = target(device, 1, usage);
    let view = colour.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("blend constant"),
    });
    {
        let red = gpu::Color {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let color = [Some(gpu::ColorTarget::new(
            &view,
            gpu::LoadOp::Clear(red),
            gpu::StoreOp::Store,
        ))];
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("blend constant"),
            color: &color,
            depth: None,
            timestamps: None,
        });
        if let Some(constant) = constant {
            pass.set_blend_constant(constant);
        }
        pass.set_pipeline(pipeline);
        pass.draw(0..3, 0..1);
    }
    let (bytes, row) = read(device, queue, encoder, &colour);
    (0..SIZE * SIZE)
        .map(|i| {
            let at = ((i / SIZE) * row + (i % SIZE) * 4) as usize;
            [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
        })
        .collect()
}

#[test]
fn the_blend_constant_blends_and_is_zero_until_set() {
    let Some((device, queue)) = device() else {
        return;
    };
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("blend constant"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let component = gpu::BlendComponent {
        src_factor: gpu::BlendFactor::Constant,
        dst_factor: gpu::BlendFactor::Zero,
        operation: gpu::BlendOperation::Add,
    };
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("blend constant"),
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
            targets: &[Some(gpu::ColorTargetState {
                format: FORMAT,
                blend: Some(gpu::BlendState {
                    color: component,
                    alpha: component,
                }),
                write_mask: gpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });

    let constant = gpu::Color {
        r: 0.2,
        g: 0.4,
        b: 0.6,
        a: 1.0,
    };
    let texels = draw(&device, &queue, &pipeline, Some(constant));
    assert!(
        texels.iter().all(|t| *t == [51, 102, 153, 255]),
        "set: {:?}",
        texels[0]
    );
    eprintln!("blend constant: set: ok");
    let texels = draw(&device, &queue, &pipeline, None);
    assert!(
        texels.iter().all(|t| *t == [0, 0, 0, 0]),
        "unset: {:?}",
        texels[0]
    );
    eprintln!("blend constant: ok");
}
