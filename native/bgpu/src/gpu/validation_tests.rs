//! `Validation::Full`, through the facade only. With it, a pass that draws to a depth target and
//! binds a group showing it (a texture drawn to and read in one pass) is a validation error, as
//! in WebGPU, and not a panic: the group is not bound, its command buffer is invalid, and the
//! submit that carries it submits nothing (another validation error). The colour target the
//! invalid pass would have cleared green keeps the red of the submit before.

use super::resolve_tests::{device, read, target};
use crate::gpu;

const SIZE: u32 = 64;
const DEPTH: gpu::TextureFormat = gpu::TextureFormat::Depth32Float;

const SHADER: &str = "
@group(0) @binding(0) var depth: texture_depth_2d;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var x = array<f32, 3>(-1.0, 3.0, -1.0);
    var y = array<f32, 3>(-1.0, -1.0, 3.0);
    return vec4<f32>(x[i], y[i], 0.5, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(depth, vec2<i32>(at.xy), 0), 0.0, 0.0, 1.0);
}
";

#[test]
fn full_validation_refuses_a_pass_that_samples_what_it_draws_to() {
    let Some((device, queue)) = device() else {
        return;
    };
    device.set_validation(gpu::Validation::Full);

    let usage = gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC;
    let colour = target(&device, 1, usage);
    let colour_view = colour.create_view(&Default::default());
    let depth = device.create_texture(&gpu::TextureDescriptor {
        label: Some("validation depth"),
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
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("validation"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("validation"),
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
            depth_write_enabled: Some(true),
            depth_compare: Some(gpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: gpu::MultisampleState::default(),
        fragment: Some(gpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(gpu::TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let group = device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("shows the depth target"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[gpu::BindGroupEntry {
            binding: 0,
            resource: gpu::BindingResource::TextureView(&depth_view),
        }],
    });
    let clear = |colour: gpu::Color| {
        [Some(gpu::ColorTarget::new(
            &colour_view,
            gpu::LoadOp::Clear(colour),
            gpu::StoreOp::Store,
        ))]
    };

    // Red, submitted and valid.
    let mut encoder =
        device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: Some("red") });
    let red = clear(gpu::Color::RED);
    encoder.begin_render(&gpu::RenderTargets {
        label: Some("red"),
        color: &red,
        depth: None,
        timestamps: None,
    });
    queue.submit([encoder.finish()]);

    // Green, with the depth target drawn to and bound: refused when bound.
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("green"),
    });
    let green = clear(gpu::Color::GREEN);
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    {
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("draws to its depth and reads it"),
            color: &green,
            depth: Some(gpu::DepthTarget::new(
                &depth_view,
                gpu::LoadOp::Clear(1.0),
                gpu::StoreOp::Store,
            )),
            timestamps: None,
        });
        pass.set_pipeline(&pipeline);
        // Not bound, so nothing is drawn: a draw without it would read no group.
        pass.set_bind_group(0, &group, &[]);
    }
    let error = pollster::block_on(scope.pop()).expect("an error at set_bind_group");
    let error = error.to_string();
    assert!(error.contains("of a texture it draws to"), "{error}");

    // Submitted: refused, nothing goes.
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    queue.submit([encoder.finish()]);
    let error = pollster::block_on(scope.pop()).expect("an error at submit");
    let error = error.to_string();
    assert!(error.contains("a command buffer is invalid"), "{error}");

    let encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("read back"),
    });
    let (bytes, row) = read(&device, &queue, encoder, &colour);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let at = (y * row + x * 4) as usize;
            assert_eq!(bytes[at..at + 4], [255, 0, 0, 255], "texel ({x}, {y})");
        }
    }
    eprintln!("validation full: ok");
}

/// A pipeline that failed to build, set in a pass with `Validation::Full`: a validation error
/// and not a panic. The draw after it is skipped, and the submit carrying it submits nothing; the
/// colour target keeps the red of the submit before. Also `QuerySet::destroy`, which only exists.
#[test]
fn full_validation_refuses_a_pipeline_that_failed_to_build() {
    let Some((device, queue)) = device() else {
        return;
    };
    device.set_validation(gpu::Validation::Full);

    let usage = gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC;
    let colour = target(&device, 1, usage);
    let colour_view = colour.create_view(&Default::default());
    let clear = |colour: gpu::Color| {
        [Some(gpu::ColorTarget::new(
            &colour_view,
            gpu::LoadOp::Clear(colour),
            gpu::StoreOp::Store,
        ))]
    };
    let mut encoder =
        device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: Some("red") });
    let red = clear(gpu::Color::RED);
    encoder.begin_render(&gpu::RenderTargets {
        label: Some("red"),
        color: &red,
        depth: None,
        timestamps: None,
    });
    queue.submit([encoder.finish()]);

    // Not WGSL: the module and the pipeline are errors when made.
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("not wgsl"),
        source: gpu::ShaderSource::Wgsl("this is not a shader".into()),
    });
    let layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
        label: Some("empty"),
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("unbuilt"),
        layout: Some(&layout),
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
            targets: &[Some(gpu::TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    assert!(
        pollster::block_on(scope.pop()).is_some(),
        "an error when made"
    );

    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("green"),
    });
    let green = clear(gpu::Color::GREEN);
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    {
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("with an unbuilt pipeline"),
            color: &green,
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    let error = pollster::block_on(scope.pop()).expect("an error at set_pipeline");
    let error = error.to_string();
    assert!(error.contains("failed to build"), "{error}");

    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    queue.submit([encoder.finish()]);
    let error = pollster::block_on(scope.pop()).expect("an error at submit");
    assert!(error.to_string().contains("a command buffer is invalid"));

    let set = device.create_query_set(&gpu::QuerySetDescriptor {
        label: Some("destroyed"),
        ty: gpu::QueryType::Occlusion,
        count: 1,
    });
    set.destroy();

    let encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("read back"),
    });
    let (bytes, row) = read(&device, &queue, encoder, &colour);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let at = (y * row + x * 4) as usize;
            assert_eq!(bytes[at..at + 4], [255, 0, 0, 255], "texel ({x}, {y})");
        }
    }
    eprintln!("validation unbuilt: ok");
}

const PLAIN: &str = "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var x = array<f32, 3>(-1.0, 3.0, -1.0);
    var y = array<f32, 3>(-1.0, -1.0, 3.0);
    return vec4<f32>(x[i], y[i], 0.5, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
";

/// What needs a feature the device was not asked for, with `Validation::Full`: validation
/// errors and not work the driver may refuse. A compressed texture is made invalid (writing it is
/// an error), a timestamp query set is an error, a pipeline with `unclipped_depth` is not built,
/// and a counted draw is a recording error, so its submit submits nothing.
#[test]
fn full_validation_refuses_what_needs_a_feature() {
    let Some((device, queue)) = device() else {
        return;
    };
    device.set_validation(gpu::Validation::Full);
    // The first error the scope caught, or "".
    macro_rules! error {
        ($scope:expr) => {
            pollster::block_on($scope.pop())
                .map(|error| error.to_string())
                .unwrap_or_default()
        };
    }

    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    let size = gpu::Extent3d {
        width: SIZE,
        height: SIZE,
        depth_or_array_layers: 1,
    };
    let compressed = device.create_texture(&gpu::TextureDescriptor {
        label: Some("compressed"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: gpu::TextureFormat::Bc1RgbaUnorm,
        usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let made = error!(scope);
    assert!(made.contains("TEXTURE_COMPRESSION_BC"), "{made}");
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    let blocks = vec![0u8; (SIZE * SIZE / 2) as usize];
    let layout = gpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(SIZE * 2),
        rows_per_image: Some(SIZE / 4),
    };
    queue.write_texture(compressed.as_image_copy(), &blocks, layout, size);
    let written = error!(scope);
    assert!(written.contains("is invalid"), "{written}");

    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    let _stamps = device.create_query_set(&gpu::QuerySetDescriptor {
        label: Some("stamps"),
        ty: gpu::QueryType::Timestamp,
        count: 2,
    });
    let stamps = error!(scope);
    assert!(stamps.contains("TIMESTAMP_QUERY"), "{stamps}");

    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("plain"),
        source: gpu::ShaderSource::Wgsl(PLAIN.into()),
    });
    let unclipped = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("unclipped"),
        layout: None,
        vertex: gpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: gpu::PrimitiveState {
            unclipped_depth: true,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: gpu::MultisampleState::default(),
        fragment: Some(gpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(gpu::TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let pipeline = error!(scope);
    assert!(pipeline.contains("DEPTH_CLIP_CONTROL"), "{pipeline}");

    let usage = gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC;
    let colour = target(&device, 1, usage);
    let colour_view = colour.create_view(&Default::default());
    let arguments = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("arguments"),
        size: 64,
        usage: gpu::BufferUsages::INDIRECT,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("features"),
    });
    let colours = [Some(gpu::ColorTarget::new(
        &colour_view,
        gpu::LoadOp::Clear(gpu::Color::RED),
        gpu::StoreOp::Store,
    ))];
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    {
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("counted"),
            color: &colours,
            depth: None,
            timestamps: None,
        });
        pass.multi_draw_indirect_count(&arguments, 0, &arguments, 32, 1);
        pass.set_pipeline(&unclipped);
    }
    let counted = error!(scope);
    assert!(counted.contains("count"), "{counted}");
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    queue.submit([encoder.finish()]);
    let submitted = error!(scope);
    assert!(
        submitted.contains("a command buffer is invalid"),
        "{submitted}"
    );
    eprintln!("validation features: ok");
}
