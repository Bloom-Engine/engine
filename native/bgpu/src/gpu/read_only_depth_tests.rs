//! A read-only depth target (`DepthTarget::read_only_depth`, WebGPU's `depthReadOnly`), through
//! the facade only. A depth texture is cleared to 0.6 and stored; a second pass holds it read-only,
//! with a clear to 1 that must not happen, and draws the left half at depth 0.25 (passes Less) and
//! the right half at 0.75 (fails). The fragment shader samples the same depth texture in that pass
//! and writes it to red: the left half is (153, 255, 0, 255), the right half the clear colour, and
//! no validation error. On Direct3D 12 the texture is in DIRECT_QUEUE_GENERIC_READ for that pass.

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
";

#[test]
fn a_read_only_depth_target_is_tested_against_kept_and_sampled() {
    let Some((device, queue)) = device() else {
        return;
    };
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
    let sampled = pipeline("sampled");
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
        pass.set_pipeline(&sampled);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..12, 0..1);
    }
    let error = pollster::block_on(scope.pop());
    assert!(
        error.is_none(),
        "sampling a read-only depth target: {error:?}"
    );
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

/// A full-size square at depth 0.25, drawn green.
const FLAT: &str = "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var x = array<f32, 6>(-1.0, 1.0, -1.0, -1.0, 1.0, 1.0);
    var y = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);
    return vec4<f32>(x[i], y[i], 0.25, 1.0);
}
@fragment fn green() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
";

const STENCILED: gpu::TextureFormat = gpu::TextureFormat::Depth24PlusStencil8;

/// A pipeline of `FLAT` on `STENCILED` that tests depth Less, writes depth if `depth_write`, and
/// tests the stencil with `compare`, replacing it where it passes if `stencil_write`.
fn flat(
    device: &gpu::Device,
    module: &gpu::ShaderModule,
    depth_write: bool,
    compare: gpu::CompareFunction,
    stencil_write: bool,
) -> gpu::RenderPipeline {
    let face = gpu::StencilFaceState {
        compare,
        fail_op: gpu::StencilOperation::Keep,
        depth_fail_op: gpu::StencilOperation::Keep,
        pass_op: match stencil_write {
            true => gpu::StencilOperation::Replace,
            false => gpu::StencilOperation::Keep,
        },
    };
    device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("flat"),
        layout: None,
        vertex: gpu::VertexState {
            module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: gpu::PrimitiveState::default(),
        depth_stencil: Some(gpu::DepthStencilState {
            format: STENCILED,
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(gpu::CompareFunction::Less),
            stencil: gpu::StencilState {
                front: face,
                back: face,
                read_mask: 0xff,
                write_mask: if stencil_write { 0xff } else { 0 },
            },
            bias: Default::default(),
        }),
        multisample: gpu::MultisampleState::default(),
        fragment: Some(gpu::FragmentState {
            module,
            entry_point: Some("green"),
            compilation_options: Default::default(),
            targets: &[Some(gpu::TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn stenciled(device: &gpu::Device) -> gpu::Texture {
    device.create_texture(&gpu::TextureDescriptor {
        label: Some("read-only depth, stenciled"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: STENCILED,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

/// A pass that holds the depth read-only and says nothing of the stencil loads the stencil, even
/// with a clear for the depth: the stencil is 5 from the pass before, and a pipeline that draws
/// where it equals 5 draws everywhere.
#[test]
fn an_unsaid_stencil_is_loaded_by_a_read_only_depth_pass() {
    let Some((device, queue)) = device() else {
        return;
    };
    let depth = stenciled(&device);
    let depth_view = depth.create_view(&Default::default());
    let usage = gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC;
    let colour = target(&device, 1, usage);
    let colour_view = colour.create_view(&Default::default());
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("flat"),
        source: gpu::ShaderSource::Wgsl(FLAT.into()),
    });
    let equal = flat(&device, &module, false, gpu::CompareFunction::Equal, false);
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("unsaid stencil"),
    });
    encoder.begin_render(&gpu::RenderTargets {
        label: Some("depth 0.6, stencil 5"),
        color: &[],
        depth: Some(
            gpu::DepthTarget::new(&depth_view, gpu::LoadOp::Clear(0.6), gpu::StoreOp::Store)
                .with_stencil(gpu::LoadOp::Clear(5), gpu::StoreOp::Store),
        ),
        timestamps: None,
    });
    {
        let color = [Some(gpu::ColorTarget::new(
            &colour_view,
            gpu::LoadOp::Clear(gpu::Color::BLACK),
            gpu::StoreOp::Store,
        ))];
        let depth =
            gpu::DepthTarget::new(&depth_view, gpu::LoadOp::Clear(1.0), gpu::StoreOp::Store)
                .read_only_depth();
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("read-only depth, stencil unsaid"),
            color: &color,
            depth: Some(depth),
            timestamps: None,
        });
        pass.set_pipeline(&equal);
        pass.set_stencil_reference(5);
        pass.draw(0..6, 0..1);
    }
    let (bytes, row) = read(&device, &queue, encoder, &colour);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let at = (y * row + x * 4) as usize;
            assert_eq!(bytes[at..at + 4], [0, 255, 0, 255], "texel ({x}, {y})");
        }
    }
    eprintln!("read-only depth: unsaid stencil: ok");
}

/// `set_pipeline` refuses a pipeline that writes an aspect the pass holds read-only, as WebGPU
/// does, and takes one that writes only what the pass may.
#[test]
fn a_pipeline_that_writes_a_read_only_aspect_is_refused() {
    let Some((device, _queue)) = device() else {
        return;
    };
    let depth = stenciled(&device);
    let depth_view = depth.create_view(&Default::default());
    let colour = target(&device, 1, gpu::TextureUsages::RENDER_ATTACHMENT);
    let colour_view = colour.create_view(&Default::default());
    let color = [Some(gpu::ColorTarget::new(
        &colour_view,
        gpu::LoadOp::Load,
        gpu::StoreOp::Store,
    ))];
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("flat"),
        source: gpu::ShaderSource::Wgsl(FLAT.into()),
    });
    let always = gpu::CompareFunction::Always;
    let cases = [
        // (depth read-only, stencil read-only, writes depth, writes stencil, the error)
        (true, false, true, false, Some("writes the depth,")),
        (false, true, false, true, Some("writes the stencil,")),
        (
            true,
            true,
            true,
            true,
            Some("writes the depth and stencil,"),
        ),
        (true, false, false, true, None),
        (false, true, true, false, None),
    ];
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("read-only writes"),
    });
    for (depth_read, stencil_read, depth_write, stencil_write, want) in cases {
        let pipeline = flat(&device, &module, depth_write, always, stencil_write);
        let mut target = gpu::DepthTarget::new(&depth_view, gpu::LoadOp::Load, gpu::StoreOp::Store)
            .with_stencil(gpu::LoadOp::Load, gpu::StoreOp::Store);
        if depth_read {
            target = target.read_only_depth();
        }
        if stencil_read {
            target = target.read_only_stencil();
        }
        let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("read-only writes"),
                color: &color,
                depth: Some(target),
                timestamps: None,
            });
            pass.set_pipeline(&pipeline);
        }
        let error = pollster::block_on(scope.pop()).map(|error| error.to_string());
        let case = (depth_read, stencil_read, depth_write, stencil_write);
        match want {
            Some(want) => {
                let error = error.unwrap_or_else(|| panic!("{case:?}: no error"));
                assert!(error.contains(want), "{case:?}: {error}");
            }
            None => assert!(error.is_none(), "{case:?}: {error:?}"),
        }
    }
    eprintln!("read-only depth: writes refused: ok");
}
