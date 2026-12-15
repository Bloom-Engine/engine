//! A multisampled target resolved into a target of one sample (`ColorTarget::resolve_target`), on
//! the build's backend, through the facade only. A triangle covering half of a 4-sample target
//! is drawn: the resolved texels away from its edge are the triangle's colour or the clear colour,
//! and texels on its edge lie between, which only an average of the samples gives. The target's
//! samples are discarded, as a WebGPU program commonly does: the resolve still happens.
//!
//! Without an adapter it says so on a "skip:" line and proves nothing; on a macOS CI runner that is
//! a failure, as in `clear_tests.rs`.

use crate::gpu;

const SIZE: u32 = 64;
const FORMAT: gpu::TextureFormat = gpu::TextureFormat::Rgba8Unorm;

/// The lower-left half of the target, green.
const SHADER: &str = "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var corners = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0));
    return vec4<f32>(corners[i], 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
";

pub(super) fn device() -> Option<(gpu::Device, gpu::Queue)> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
    });
    let found =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()
            .and_then(|adapter| {
                let info = adapter.get_info();
                eprintln!("resolve: {} ({:?})", info.name, info.backend);
                pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default())).ok()
            });
    if found.is_none() {
        // A macOS CI runner always has a GPU (Metal), so none there is a failure.
        assert!(
            std::env::var_os("CI").is_none() || !cfg!(target_os = "macos"),
            "resolve: no device on a macOS CI runner"
        );
        crate::test_device::proved_nothing("resolve: no device");
    }
    found
}

pub(super) fn target(
    device: &gpu::Device,
    samples: u32,
    usage: gpu::TextureUsages,
) -> gpu::Texture {
    device.create_texture(&gpu::TextureDescriptor {
        label: Some("resolve"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: gpu::TextureDimension::D2,
        format: FORMAT,
        usage,
        view_formats: &[],
    })
}

#[test]
fn a_multisampled_target_is_resolved_into_its_resolve_target() {
    let Some((device, queue)) = device() else {
        return;
    };
    let samples = target(&device, 4, gpu::TextureUsages::RENDER_ATTACHMENT);
    let resolved = target(
        &device,
        1,
        gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
    );
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("resolve"),
        source: gpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("resolve"),
        layout: None,
        vertex: gpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: gpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: gpu::MultisampleState {
            count: 4,
            ..Default::default()
        },
        fragment: Some(gpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(FORMAT.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let (view, resolve) = (
        samples.create_view(&Default::default()),
        resolved.create_view(&Default::default()),
    );
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("resolve"),
    });
    {
        let red = gpu::Color {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        };
        let color = [Some(
            gpu::ColorTarget::new(&view, gpu::LoadOp::Clear(red), gpu::StoreOp::Discard)
                .with_resolve_target(&resolve),
        )];
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("resolve"),
            color: &color,
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    let (bytes, row) = read(&device, &queue, encoder, &resolved);
    let texel = |x: u32, y: u32| {
        let at = (y * row + x * 4) as usize;
        [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
    };
    // Rows go down: the triangle's half is below the diagonal from the bottom left.
    assert_eq!(texel(2, SIZE - 3), [0, 255, 0, 255], "inside the triangle");
    assert_eq!(texel(SIZE - 3, 2), [255, 0, 0, 255], "outside it");
    let between = (0..SIZE)
        .map(|x| texel(x, x))
        .filter(|[r, g, ..]| (1..255).contains(g) && (1..255).contains(r))
        .count();
    eprintln!("resolve: {between} texels of the edge are averaged");
    assert!(
        between > 0,
        "no texel on the edge lies between: nothing averaged the samples"
    );
    eprintln!("resolve: ok");
}

/// Submits `encoder` with a copy of `texture` after it, and reads it back: its bytes and the bytes
/// of a row.
pub(super) fn read(
    device: &gpu::Device,
    queue: &gpu::Queue,
    mut encoder: gpu::CommandEncoder,
    texture: &gpu::Texture,
) -> (Vec<u8>, u32) {
    let row = (SIZE * 4).next_multiple_of(gpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("readback"),
        size: (row * SIZE) as u64,
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        gpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(SIZE),
            },
        },
        gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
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
    let bytes = readback.slice(..).get_mapped_range().to_vec();
    (bytes, row)
}
