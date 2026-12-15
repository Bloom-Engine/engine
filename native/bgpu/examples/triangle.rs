//! One triangle drawn into an offscreen texture, on whatever backend this build has.
//!
//! `cargo run --example triangle` in native/bgpu. It prints the adapter and "triangle: drawn" once
//! the GPU has finished, or why it could not start.

const SHADER: &str = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(i) - 1) * 0.5;
    let y = f32(i32(i & 1u) * 2 - 1) * 0.5;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.5, 0.0, 1.0);
}
"#;

fn main() {
    let instance = bgpu::Instance::new(bgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&bgpu::RequestAdapterOptions::default()))
    else {
        eprintln!("triangle: no GPU adapter");
        return;
    };
    println!("triangle: adapter {:?}", adapter.get_info().name);
    let Ok((device, queue)) =
        pollster::block_on(adapter.request_device(&bgpu::DeviceDescriptor::default()))
    else {
        eprintln!("triangle: no device");
        return;
    };

    let format = bgpu::TextureFormat::Rgba8Unorm;
    let target = device.create_texture(&bgpu::TextureDescriptor {
        label: Some("triangle target"),
        size: bgpu::Extent3d {
            width: 256,
            height: 256,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: bgpu::TextureDimension::D2,
        format,
        usage: bgpu::TextureUsages::RENDER_ATTACHMENT | bgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&bgpu::TextureViewDescriptor::default());

    let module = device.create_shader_module(bgpu::ShaderModuleDescriptor {
        label: Some("triangle"),
        source: bgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_render_pipeline(&bgpu::RenderPipelineDescriptor {
        label: Some("triangle"),
        layout: None,
        vertex: bgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: bgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: bgpu::MultisampleState::default(),
        fragment: Some(bgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        multiview_mask: None,
        cache: None,
    });

    let mut encoder = device.create_command_encoder(&bgpu::CommandEncoderDescriptor::default());
    {
        let color = [Some(bgpu::ColorTarget::new(
            &view,
            bgpu::LoadOp::Clear(bgpu::Color::BLACK),
            bgpu::StoreOp::Store,
        ))];
        let mut pass = encoder.begin_render(&bgpu::RenderTargets {
            label: Some("triangle"),
            color: &color,
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    let waited = device.poll(bgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    match waited {
        Ok(_) => println!("triangle: drawn"),
        Err(error) => eprintln!("triangle: the wait failed: {error:?}"),
    }
}
