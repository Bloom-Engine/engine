//! Render targets that stay, change size, go away while the GPU still uses
//! them, or live for one frame: what the patched wgpu-hal's Vulkan framebuffer
//! cache has to get right (`third_party/wgpu-hal-patched/BLOOM_PATCH.md`).
//!
//! The pictures are checked on every backend. On Vulkan the test also counts
//! the framebuffers made, and is most useful under the validation layer, which
//! reports a framebuffer or view destroyed while in use, or never destroyed:
//!
//! `WGPU_BACKEND=vulkan VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo test --test framebuffer_lifetimes`
//! (on a Mac with MoltenVK, add `--features wgpu/vulkan-portability`). BLOOM_PATCH.md says how to make the layer speak.

use std::sync::atomic::{AtomicU32, Ordering};

const SIZE: u32 = 64;
const SLICES: u32 = 4;
const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

static FRAMEBUFFERS: AtomicU32 = AtomicU32::new(0);

struct CountFramebuffers;

impl log::Log for CountFramebuffers {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.target() == "wgpu_hal::vulkan::framebuffer_cache"
    }
    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            FRAMEBUFFERS.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn flush(&self) {}
}

fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::all()),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    })
}

fn device() -> Option<(wgpu::Backend, wgpu::Device, wgpu::Queue)> {
    let adapter =
        pollster::block_on(instance().request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
    Some((adapter.get_info().backend, device, queue))
}

fn texture(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    dimension: wgpu::TextureDimension,
    depth_or_array_layers: u32,
    sample_count: u32,
) -> wgpu::Texture {
    let copy = if sample_count == 1 && format == COLOR {
        wgpu::TextureUsages::COPY_SRC
    } else {
        wgpu::TextureUsages::empty()
    };
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers,
        },
        mip_level_count: 1,
        sample_count,
        dimension,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | copy,
        view_formats: &[],
    })
}

/// The views of one set of targets, kept from frame to frame.
struct Targets {
    resolved: wgpu::Texture,
    resolved_view: wgpu::TextureView,
    multisampled_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
}

impl Targets {
    fn new(device: &wgpu::Device) -> Self {
        let d2 = wgpu::TextureDimension::D2;
        let resolved = texture(device, COLOR, d2, 1, 1);
        let multisampled = texture(device, COLOR, d2, 1, 4);
        let depth = texture(device, wgpu::TextureFormat::Depth32Float, d2, 1, 4);
        Self {
            resolved_view: resolved.create_view(&Default::default()),
            multisampled_view: multisampled.create_view(&Default::default()),
            depth_view: depth.create_view(&Default::default()),
            resolved,
        }
    }
}

fn shade(frame: u32, what: u32) -> u8 {
    (frame * 3 + what * 40 + 1) as u8
}

fn clear(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    resolve_target: Option<&wgpu::TextureView>,
    depth: Option<&wgpu::TextureView>,
    depth_slice: Option<u32>,
    value: u8,
) {
    let value = f64::from(value) / 255.0;
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice,
            resolve_target,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: value,
                    g: value,
                    b: value,
                    a: 1.0,
                }),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: depth.map(|view| wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Discard,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
}

/// The red channel of every slice, which must be one value each.
fn read(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
    let layers = texture.depth_or_array_layers();
    let row = SIZE * 4;
    assert_eq!(row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * SIZE * layers),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(SIZE),
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = buffer.slice(..).get_mapped_range();
    bytes
        .chunks_exact((row * SIZE) as usize)
        .map(|slice| {
            assert!(
                slice.chunks_exact(4).all(|p| p[0] == slice[0]),
                "torn clear"
            );
            slice[0]
        })
        .collect()
}

#[test]
fn framebuffers_follow_their_views() {
    log::set_logger(&CountFramebuffers).unwrap();
    log::set_max_level(log::LevelFilter::Trace);
    let Some((backend, device, queue)) = device() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let mut targets = Targets::new(&device);
    let volume = || texture(&device, COLOR, wgpu::TextureDimension::D3, SLICES, 1);
    let mut slices = volume();
    let mut slices_view = slices.create_view(&Default::default());
    let scratch = texture(&device, COLOR, wgpu::TextureDimension::D2, 1, 1);

    // Frames are submitted without waiting, so what is dropped below is
    // usually still in use by the GPU.
    let draw = |frame: u32, targets: &Targets, slices_view: &wgpu::TextureView| {
        let mut encoder = device.create_command_encoder(&Default::default());
        clear(
            &mut encoder,
            &targets.multisampled_view,
            Some(&targets.resolved_view),
            Some(&targets.depth_view),
            None,
            shade(frame, 0),
        );
        for slice in 0..SLICES {
            clear(
                &mut encoder,
                slices_view,
                None,
                None,
                Some(slice),
                shade(frame, 1 + slice),
            );
        }
        encoder
    };

    // A steady scene: the framebuffers of the first frame serve all others.
    for frame in 0..40 {
        queue.submit([draw(frame, &targets, &slices_view).finish()]);
        if frame == 0 {
            let first = FRAMEBUFFERS.load(Ordering::Relaxed);
            eprintln!("{backend:?}: {first} framebuffers made in the first frame");
            // 1 set of targets and the slices; wgpu clears new targets in passes of its own
            assert!(
                backend != wgpu::Backend::Vulkan || first > SLICES,
                "{first}"
            );
        }
        if frame == 1 {
            FRAMEBUFFERS.store(0, Ordering::Relaxed);
        }
    }
    assert_eq!(
        FRAMEBUFFERS.load(Ordering::Relaxed),
        0,
        "made again in a steady scene"
    );
    assert_eq!(read(&device, &queue, &targets.resolved), [shade(39, 0)]);

    // Targets replaced, destroyed early, viewed for one frame, and recorded
    // but never submitted.
    let mut last = 0;
    for frame in 40..80 {
        if frame % 5 == 0 {
            targets = Targets::new(&device);
        }
        if frame % 7 == 0 {
            slices.destroy();
            slices = volume();
            slices_view = slices.create_view(&Default::default());
        }
        let mut encoder = draw(frame, &targets, &slices_view);
        let for_one_frame = scratch.create_view(&Default::default());
        clear(
            &mut encoder,
            &for_one_frame,
            None,
            None,
            None,
            shade(frame, 5),
        );
        if frame % 3 == 0 {
            drop(encoder);
        } else {
            queue.submit([encoder.finish()]);
            last = frame;
        }
        device.poll(wgpu::PollType::Poll).unwrap();
    }
    assert_eq!(read(&device, &queue, &targets.resolved), [shade(last, 0)]);
    assert_eq!(read(&device, &queue, &scratch), [shade(last, 5)]);
    let expected: Vec<u8> = (0..SLICES).map(|s| shade(last, 1 + s)).collect();
    assert_eq!(read(&device, &queue, &slices), expected);
}
