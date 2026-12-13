//! A render pass that clears an integer target writes the integer given, bit for bit.
//!
//! Bloom's Vulkan once put every clear colour in the `float32` member of Vulkan's union, so an
//! `R32Uint` target cleared to 7 held 0x40E00000 (issue 329, pull request 344): the visibility IDs
//! were wrong on every GPU, and only a test that died on lavapipe compared them. This clears
//! unsigned and signed targets, one to four channels, to values whose float bits differ from their
//! integer bits, reads them back and compares the bits.
//!
//! On the build's backend, through the facade only, so every backend runs the same test wherever
//! the library tests run. Without an adapter it says so on a "skip:" line and proves nothing; with
//! `BLOOM_GPU_TESTS_REQUIRED=1` (the vulkan-lavapipe job), or on a macOS CI runner, that is a
//! failure.

use crate::gpu;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 2;

fn device() -> Option<(gpu::Device, gpu::Queue)> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
    });
    let found =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()
            .and_then(|adapter| {
                let info = adapter.get_info();
                eprintln!("integer clears: {} ({:?})", info.name, info.backend);
                pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default())).ok()
            });
    if found.is_none() {
        // A macOS CI runner always has a GPU (Metal), so none there is a failure.
        assert!(
            std::env::var_os("CI").is_none() || !cfg!(target_os = "macos"),
            "integer clears: no device on a macOS CI runner"
        );
        crate::test_device::proved_nothing("integer clears: no device");
    }
    found
}

/// Clears a `format` target to `clear`, reads it back, and returns the first texel's channels
/// as their raw 32-bit words after checking every texel holds the same.
fn cleared(
    device: &gpu::Device,
    queue: &gpu::Queue,
    format: gpu::TextureFormat,
    channels: usize,
    bytes_per_channel: usize,
    clear: gpu::Color,
) -> Vec<u32> {
    let texture = device.create_texture(&gpu::TextureDescriptor {
        label: Some("integer clear"),
        size: gpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let texel = channels * bytes_per_channel;
    let row = (WIDTH as usize * texel).next_multiple_of(gpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
    let buffer = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("integer clear readback"),
        size: (row * HEIGHT as usize) as u64,
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("integer clear"),
    });
    drop(encoder.begin_render(&gpu::RenderTargets {
        label: Some("integer clear"),
        color: &[Some(gpu::ColorTarget::new(
            &view,
            gpu::LoadOp::Clear(clear),
            gpu::StoreOp::Store,
        ))],
        depth: None,
        timestamps: None,
    }));
    encoder.copy_texture_to_buffer(
        gpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: gpu::Origin3d::ZERO,
            aspect: gpu::TextureAspect::All,
        },
        gpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row as u32),
                rows_per_image: Some(HEIGHT),
            },
        },
        gpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));
    let slice = buffer.slice(..);
    let (send, receive) = std::sync::mpsc::channel();
    slice.map_async(gpu::MapMode::Read, move |result| {
        let _ = send.send(result);
    });
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    receive
        .recv()
        .expect("the map callback ran")
        .expect("the readback mapped");
    let bytes = slice.get_mapped_range().to_vec();
    buffer.unmap();
    let word = |at: usize| -> u32 {
        let mut word = [0u8; 4];
        word[..bytes_per_channel].copy_from_slice(&bytes[at..at + bytes_per_channel]);
        u32::from_le_bytes(word)
    };
    let first: Vec<u32> = (0..channels).map(|c| word(c * bytes_per_channel)).collect();
    for y in 0..HEIGHT as usize {
        for x in 0..WIDTH as usize {
            let at = y * row + x * texel;
            let here: Vec<u32> = (0..channels)
                .map(|c| word(at + c * bytes_per_channel))
                .collect();
            assert_eq!(
                here, first,
                "{format:?}: texel ({x}, {y}) differs from texel (0, 0)"
            );
        }
    }
    first
}

#[test]
fn integer_targets_are_cleared_to_their_integers() {
    let Some((device, queue)) = device() else {
        return;
    };
    let color = |r: f64, g: f64, b: f64, a: f64| gpu::Color { r, g, b, a };
    use gpu::TextureFormat as F;
    // (format, channels, bytes a channel, clear, the words expected).
    let cases: [(F, usize, usize, gpu::Color, Vec<u32>); 7] = [
        (F::R32Uint, 1, 4, color(7.0, 0.0, 0.0, 0.0), vec![7]),
        // u32::MAX, the visibility buffer's "nothing here": 0x4F800000 if cleared as a float.
        (
            F::Rg32Uint,
            2,
            4,
            color(4294967295.0, 123456789.0, 0.0, 0.0),
            vec![u32::MAX, 123456789],
        ),
        (
            F::Rgba32Uint,
            4,
            4,
            color(1.0, 2.0, 3.0, 4.0),
            vec![1, 2, 3, 4],
        ),
        (
            F::R32Sint,
            1,
            4,
            color(-2.0, 0.0, 0.0, 0.0),
            vec![(-2i32) as u32],
        ),
        (
            F::R32Sint,
            1,
            4,
            color(-5.0, 0.0, 0.0, 0.0),
            vec![(-5i32) as u32],
        ),
        (
            F::Rgba32Sint,
            4,
            4,
            color(-1.0, 5.0, -2147483648.0, 2147483647.0),
            vec![u32::MAX, 5, 0x8000_0000, 0x7FFF_FFFF],
        ),
        (
            F::Rgba16Uint,
            4,
            2,
            color(65535.0, 3.0, 300.0, 1.0),
            vec![65535, 3, 300, 1],
        ),
    ];
    let mut wrong = Vec::new();
    for (format, channels, bytes, clear, expected) in cases {
        let got = cleared(&device, &queue, format, channels, bytes, clear);
        eprintln!("integer clears: {format:?} {got:x?}");
        if got != expected {
            wrong.push(format!("{format:?}: expected {expected:x?}, read {got:x?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "integer clears read back wrong:\n  {}",
        wrong.join("\n  ")
    );
    eprintln!("integer clears: ok");
}
