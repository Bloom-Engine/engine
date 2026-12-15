//! Passes that own their encoder (`owned.rs`), through the facade only. One encoder goes through
//! an owned compute pass, an owned render pass that clears the target red and one that loads it
//! and draws green over the left half; each `end` gives the encoder back to the next. The left
//! half is green and the right half red. A pass dropped without `end` drops its encoder unsubmitted.

use super::resolve_tests::{device, read, target};
use crate::gpu;

const SIZE: u32 = 64;

const SHADER: &str = "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var x = array<f32, 6>(-1.0, 0.0, -1.0, -1.0, 0.0, 0.0);
    var y = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);
    return vec4<f32>(x[i], y[i], 0.5, 1.0);
}
@fragment fn green() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
";

#[test]
fn owned_passes_give_their_encoder_back() {
    let Some((device, queue)) = device() else {
        return;
    };
    let usage = gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC;
    let colour = target(&device, 1, usage);
    let view = colour.create_view(&Default::default());
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("owned passes"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("owned passes"),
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
            entry_point: Some("green"),
            compilation_options: Default::default(),
            targets: &[Some(gpu::TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    let encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("owned passes"),
    });
    let desc = gpu::ComputePassDescriptor {
        label: Some("owned compute"),
        timestamp_writes: None,
    };
    let encoder = encoder
        .into_compute_pass(|e| e.begin_compute_pass(&desc))
        .end();

    let red = [Some(gpu::ColorTarget::new(
        &view,
        gpu::LoadOp::Clear(gpu::Color::RED),
        gpu::StoreOp::Store,
    ))];
    let targets = gpu::RenderTargets {
        label: Some("owned clear"),
        color: &red,
        depth: None,
        timestamps: None,
    };
    let encoder = encoder.into_render_pass(|e| e.begin_render(&targets)).end();

    let load = [Some(gpu::ColorTarget::new(
        &view,
        gpu::LoadOp::Load,
        gpu::StoreOp::Store,
    ))];
    let targets = gpu::RenderTargets {
        label: Some("owned draw"),
        color: &load,
        depth: None,
        timestamps: None,
    };
    // Kept as an object between calls, as a WebGPU-API program keeps its pass.
    let mut pass = encoder.into_render_pass(|e| e.begin_render(&targets));
    pass.with(|p| p.set_pipeline(&pipeline));
    pass.with(|p| p.draw(0..6, 0..1));
    let encoder = pass.end();

    let (bytes, row) = read(&device, &queue, encoder, &colour);
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "owned passes: {error:?}");
    for y in 0..SIZE {
        for x in 0..SIZE {
            let at = (y * row + x * 4) as usize;
            let want = if x < SIZE / 2 {
                [0, 255, 0, 255]
            } else {
                [255, 0, 0, 255]
            };
            assert_eq!(bytes[at..at + 4], want, "texel ({x}, {y})");
        }
    }

    // Not ended: the pass ends and its encoder is dropped, never submitted.
    let encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("owned, dropped"),
    });
    let targets = gpu::RenderTargets {
        label: Some("owned, dropped"),
        color: &load,
        depth: None,
        timestamps: None,
    };
    drop(encoder.into_render_pass(|e| e.begin_render(&targets)));
    eprintln!("owned passes: ok");
}

/// On Metal and Direct3D 12 the backend's passes and encoder are `Send`, so the owned passes
/// are: a layer keeps them in a `Mutex` in a registry that wants `Send + Sync`.
#[cfg(any(bloom_metal, bloom_d3d12))]
const _: fn() = || {
    fn send<T: Send>() {}
    send::<gpu::OwnedRenderPass>();
    send::<gpu::OwnedComputePass>();
};

/// A layer's own validation error (a call on a locked encoder) reaches the scopes as bgpu's do.
#[test]
fn a_layer_reports_a_validation_error() {
    let Some((device, _queue)) = device() else {
        return;
    };
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    device.report_validation_error("encoder is locked");
    let error = pollster::block_on(scope.pop()).expect("the layer's error");
    assert!(error.to_string().contains("encoder is locked"), "{error}");
    eprintln!("owned passes: layer error: ok");
}
