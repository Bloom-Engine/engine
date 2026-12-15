//! Stencil on the build's backend, through the facade only: a stencil mask, and a stencil clear.
//! On `Depth24PlusStencil8`, which every device has without a feature, and on
//! `Depth32FloatStencil8` where the adapter has `DEPTH32FLOAT_STENCIL8`.
//!
//! - Mask: a rectangle over the left half writes the reference (Replace), then a quad over the
//!   whole target draws only where the stencil equals the reference. The left half is green and
//!   the right half the clear colour, to the texel.
//! - Clear: the stencil cleared to 2 (`DepthTarget::with_stencil`); a quad compared Equal against
//!   2 covers the whole target. A stencil not cleared to 2 leaves it black.

use super::resolve_tests::{device, read, target};
use crate::gpu;

const SIZE: u32 = 64;
const FORMAT: gpu::TextureFormat = gpu::TextureFormat::Rgba8Unorm;

/// `rect` covers x from -1 to 0, `full` the whole target; both green.
const SHADER: &str = "
fn corner(i: u32, right: f32) -> vec4<f32> {
    var x = array<f32, 6>(-1.0, right, -1.0, -1.0, right, right);
    var y = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);
    return vec4<f32>(x[i], y[i], 0.0, 1.0);
}
@vertex fn rect(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return corner(i, 0.0);
}
// Not `quad`: under MoltenVK the entry point becomes an MSL function, and `quad` is a Metal type.
@vertex fn full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return corner(i, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
";

fn pipeline(
    device: &gpu::Device,
    depth: gpu::TextureFormat,
    module: &gpu::ShaderModule,
    vertex: &str,
    compare: gpu::CompareFunction,
    pass_op: gpu::StencilOperation,
    writes: gpu::ColorWrites,
) -> gpu::RenderPipeline {
    let face = gpu::StencilFaceState {
        compare,
        fail_op: gpu::StencilOperation::Keep,
        depth_fail_op: gpu::StencilOperation::Keep,
        pass_op,
    };
    device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some(vertex),
        layout: None,
        vertex: gpu::VertexState {
            module,
            entry_point: Some(vertex),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: gpu::PrimitiveState::default(),
        depth_stencil: Some(gpu::DepthStencilState {
            format: depth,
            depth_write_enabled: Some(false),
            depth_compare: Some(gpu::CompareFunction::Always),
            stencil: gpu::StencilState {
                front: face,
                back: face,
                read_mask: 0xff,
                write_mask: 0xff,
            },
            bias: Default::default(),
        }),
        multisample: gpu::MultisampleState::default(),
        fragment: Some(gpu::FragmentState {
            module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(gpu::ColorTargetState {
                format: FORMAT,
                blend: None,
                write_mask: writes,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// One pass on a fresh colour and depth-stencil target, its colour read back.
fn draw(
    device: &gpu::Device,
    queue: &gpu::Queue,
    format: gpu::TextureFormat,
    stencil: gpu::LoadOp<u32>,
    draws: &[(&gpu::RenderPipeline, u32)],
) -> (Vec<u8>, u32) {
    let usage = gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC;
    let colour = target(device, 1, usage);
    let depth = device.create_texture(&gpu::TextureDescriptor {
        label: Some("stencil"),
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
    });
    let (colour_view, depth_view) = (
        colour.create_view(&Default::default()),
        depth.create_view(&Default::default()),
    );
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("stencil"),
    });
    {
        let color = [Some(gpu::ColorTarget::new(
            &colour_view,
            gpu::LoadOp::Clear(gpu::Color::BLACK),
            gpu::StoreOp::Store,
        ))];
        let depth =
            gpu::DepthTarget::new(&depth_view, gpu::LoadOp::Clear(1.0), gpu::StoreOp::Discard)
                .with_stencil(stencil, gpu::StoreOp::Discard);
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("stencil"),
            color: &color,
            depth: Some(depth),
            timestamps: None,
        });
        for (pipeline, reference) in draws {
            pass.set_pipeline(pipeline);
            pass.set_stencil_reference(*reference);
            pass.draw(0..6, 0..1);
        }
    }
    read(device, queue, encoder, &colour)
}

#[test]
fn a_stencil_masks_a_draw_and_clears_to_its_value() {
    let Some((device, queue)) = device() else {
        return;
    };
    masks_and_clears(
        &device,
        &queue,
        gpu::TextureFormat::Depth24PlusStencil8,
        "stencil",
    );
}

/// The same on `Depth32FloatStencil8`, with the feature asked for, where the adapter has it:
/// every Metal and Direct3D 12 device, and a Vulkan device whose D32_SFLOAT_S8_UINT can be a
/// depth-stencil target (lavapipe's can). Without it, a line says so.
#[test]
fn a_stencil_masks_and_clears_on_depth32float_stencil8() {
    let feature = gpu::Features::DEPTH32FLOAT_STENCIL8;
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
    });
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
    else {
        crate::test_device::proved_nothing("stencil d32s8: no adapter");
        return;
    };
    let info = adapter.get_info();
    if !adapter.features().contains(feature) {
        eprintln!(
            "stencil d32s8: {} ({:?}) has no DEPTH32FLOAT_STENCIL8",
            info.name, info.backend
        );
        return;
    }
    let desc = gpu::DeviceDescriptor {
        required_features: feature,
        ..Default::default()
    };
    let (device, queue) =
        pollster::block_on(adapter.request_device(&desc)).expect("a device with the feature");
    let depth = gpu::TextureFormat::Depth32FloatStencil8;
    masks_and_clears(&device, &queue, depth, "stencil d32s8");
}

/// The mask and the clear (the file's comment) on a `depth` target, reported as `name`. Also run
/// by Vulkan's `depth_format_tests` on the 24-bit formats.
pub(in crate::gpu) fn masks_and_clears(
    device: &gpu::Device,
    queue: &gpu::Queue,
    depth: gpu::TextureFormat,
    name: &str,
) {
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("stencil"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let always = gpu::CompareFunction::Always;
    let equal = gpu::CompareFunction::Equal;
    let (keep, replace) = (gpu::StencilOperation::Keep, gpu::StencilOperation::Replace);
    let nothing = gpu::ColorWrites::empty();
    let mark = pipeline(device, depth, &module, "rect", always, replace, nothing);
    let all = gpu::ColorWrites::ALL;
    let masked = pipeline(device, depth, &module, "full", equal, keep, all);
    let (green, black) = ([0, 255, 0, 255], [0, 0, 0, 255]);

    let marked = [(&mark, 1), (&masked, 1)];
    let (bytes, row) = draw(device, queue, depth, gpu::LoadOp::Clear(0), &marked);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let at = (y * row + x * 4) as usize;
            let want = if x < SIZE / 2 { green } else { black };
            assert_eq!(bytes[at..at + 4], want, "{name}: mask: texel ({x}, {y})");
        }
    }
    eprintln!("{name}: mask: ok");

    let (bytes, row) = draw(device, queue, depth, gpu::LoadOp::Clear(2), &[(&masked, 2)]);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let at = (y * row + x * 4) as usize;
            assert_eq!(
                bytes[at..at + 4],
                green,
                "{name}: clear to 2: texel ({x}, {y})"
            );
        }
    }
    eprintln!("{name}: ok");
}
