//! The patched wgpu-hal's framebuffers on a surface (`third_party/wgpu-hal-patched/BLOOM_PATCH.md`): its images
//! get a new view every frame, as the engine makes them, and yet their framebuffers are made once per image and
//! pass, until the surface is configured anew. Run it as `framebuffer_lifetimes.rs` says.
//!
//! macOS only: there a view without a window is a surface. No test harness (Cargo.toml), because AppKit wants the
//! main thread.

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
fn main() {
    surface::keeps_its_framebuffers();
}

#[cfg(target_os = "macos")]
mod surface {
    use bloom_shared::gpu;
    use std::sync::atomic::{AtomicU32, Ordering};

    const SIZE: u32 = 64;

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

    fn clear(encoder: &mut gpu::CommandEncoder, view: &gpu::TextureView, value: f64) {
        encoder.begin_render_pass(&gpu::RenderPassDescriptor {
            color_attachments: &[Some(gpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: gpu::Operations {
                    load: gpu::LoadOp::Clear(gpu::Color {
                        r: value,
                        g: value,
                        b: value,
                        a: 1.0,
                    }),
                    store: gpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
    }

    pub fn keeps_its_framebuffers() {
        use bloom_shared::gpu::rwh;
        use objc2::{class, msg_send, runtime::AnyObject};
        #[link(name = "QuartzCore", kind = "framework")]
        #[link(name = "AppKit", kind = "framework")]
        extern "C" {}

        log::set_logger(&CountFramebuffers).unwrap();
        log::set_max_level(log::LevelFilter::Trace);
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
            ..gpu::InstanceDescriptor::new_without_display_handle()
        });
        let layer: *mut AnyObject = unsafe { msg_send![class!(CAMetalLayer), new] };
        let ns_view: *mut AnyObject = unsafe { msg_send![class!(NSView), new] };
        let _: () = unsafe { msg_send![ns_view, setLayer: layer] };
        let handle = rwh::AppKitWindowHandle::new(std::ptr::NonNull::new(ns_view).unwrap().cast());
        let surface = unsafe {
            instance.create_surface_unsafe(gpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(rwh::AppKitDisplayHandle::new().into()),
                raw_window_handle: handle.into(),
            })
        }
        .unwrap();
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                ..Default::default()
            }))
        else {
            eprintln!("skip: no GPU adapter");
            return;
        };
        let backend = adapter.get_info().backend;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default())).unwrap();
        let mut config = surface.get_default_config(&adapter, SIZE, SIZE).unwrap();

        let mut held = Vec::new();
        for size in [SIZE, 2 * SIZE, SIZE, 3 * SIZE] {
            config.width = size;
            config.height = size / 2;
            surface.configure(&device, &config);
            let mut images = 0;
            for frame in 0..40 {
                let (gpu::CurrentSurfaceTexture::Success(output)
                | gpu::CurrentSurfaceTexture::Suboptimal(output)) = surface.get_current_texture()
                else {
                    panic!("no image for frame {frame} at {size}");
                };
                let view = output.texture.create_view(&Default::default());
                let mut encoder = device.create_command_encoder(&Default::default());
                // two passes, as the engine's picture and the 2D on top of it
                clear(&mut encoder, &view, 0.2);
                clear(&mut encoder, &view, 0.4);
                queue.submit([encoder.finish()]);
                output.present();
                if frame == 7 {
                    images = FRAMEBUFFERS.swap(0, Ordering::Relaxed);
                }
                if frame == 39 {
                    held.push(view); // outlives its swapchain
                }
            }
            eprintln!("{backend:?}, {size}: {images} framebuffers made in the first 8 frames");
            assert!(backend != gpu::Backend::Vulkan || (1..=8).contains(&images));
            assert_eq!(
                FRAMEBUFFERS.load(Ordering::Relaxed),
                0,
                "made again in a steady scene"
            );
        }
        drop(surface);
        drop(held);
        device.poll(gpu::PollType::wait_indefinitely()).unwrap();
        let _: () = unsafe { msg_send![ns_view, release] };
        let _: () = unsafe { msg_send![layer, release] };
    }
}
