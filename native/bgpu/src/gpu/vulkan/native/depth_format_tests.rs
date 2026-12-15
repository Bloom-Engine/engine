//! WebGPU's "24plus" depth formats on a device that gives them the 24-bit Vulkan formats
//! (`DepthFormats`), as one without D32_SFLOAT_S8_UINT does (some phones and emulators). The
//! test's device takes them on a GPU that has both (`DEPTH_24`), so that the CI's lavapipe runs
//! this path too:
//!
//! - the stencil test's mask and clear on `Depth24PlusStencil8`, through a pipeline and a pass
//!   whose formats must agree;
//! - its stencil copied to a buffer: the cleared value, texel by texel;
//! - its depth, and both aspects at once, refused as copies (WebGPU has no bytes for them), as
//!   an error and not a panic.

use super::DEPTH_24;
use crate::gpu;
use ash::vk;

const SIZE: u32 = 64;

#[test]
fn the_24_bit_depth_formats_draw_and_copy_as_webgpu_says() {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::VULKAN,
        ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
    });
    let options = gpu::RequestAdapterOptions::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
        crate::test_device::proved_nothing("depth24: no adapter");
        return;
    };
    let info = adapter.get_info();
    let both = adapter.depth_stencil_target(vk::Format::D24_UNORM_S8_UINT)
        && adapter.depth_stencil_target(vk::Format::X8_D24_UNORM_PACK32);
    if !both {
        // Apple's GPUs under MoltenVK: no 24-bit depth, so the 32-bit formats are all there is.
        eprintln!("depth24: {} has no 24-bit depth targets", info.name);
        return;
    }
    DEPTH_24.with(|on| on.set(true));
    let made = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default()));
    DEPTH_24.with(|on| on.set(false));
    let (device, queue) = made.expect("depth24: a device");
    let chosen = device.0.core.depth;
    assert_eq!(chosen.depth24plus, vk::Format::X8_D24_UNORM_PACK32);
    assert_eq!(chosen.depth24plus_stencil8, vk::Format::D24_UNORM_S8_UINT);
    eprintln!("depth24: {} ({:?}): {chosen:?}", info.name, info.backend);

    let format = gpu::TextureFormat::Depth24PlusStencil8;
    crate::gpu::stencil_tests::masks_and_clears(&device, &queue, format, "depth24 stencil");

    // The stencil cleared to 5 and kept, then copied out.
    let texture = device.create_texture(&gpu::TextureDescriptor {
        label: Some("depth24"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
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
    let row = SIZE.next_multiple_of(gpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("stencil read"),
        size: (row * SIZE) as u64,
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let copy = |encoder: &mut gpu::CommandEncoder, aspect| {
        encoder.copy_texture_to_buffer(
            gpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect,
            },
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
        )
    };
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("depth24 stencil"),
    });
    {
        let depth = gpu::DepthTarget::new(&view, gpu::LoadOp::Clear(1.0), gpu::StoreOp::Store)
            .with_stencil(gpu::LoadOp::Clear(5), gpu::StoreOp::Store);
        let _pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("depth24 clear"),
            color: &[],
            depth: Some(depth),
            timestamps: None,
        });
    }
    copy(&mut encoder, gpu::TextureAspect::StencilOnly);
    queue.submit([encoder.finish()]);
    let (send, receive) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(gpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
    let _ = device.poll(gpu::PollType::wait_indefinitely());
    receive.recv().expect("the callback").expect("mapped");
    {
        let bytes = readback.slice(..).get_mapped_range();
        for y in 0..SIZE {
            for x in 0..SIZE {
                let at = (y * row + x) as usize;
                assert_eq!(bytes[at], 5, "depth24: stencil at ({x}, {y})");
            }
        }
    }
    readback.unmap();
    eprintln!("depth24: stencil copy: ok");

    for aspect in [gpu::TextureAspect::DepthOnly, gpu::TextureAspect::All] {
        let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("depth24 refused copy"),
        });
        copy(&mut encoder, aspect);
        queue.submit([encoder.finish()]);
        let error = pollster::block_on(scope.pop());
        assert!(
            error.is_some(),
            "depth24: a copy of {aspect:?} was not refused"
        );
    }
    eprintln!("depth24: ok");
}
