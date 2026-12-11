//! The surface of Bloom's own Vulkan backend (`src/gpu/vulkan/native/surface.rs`), on a Mac over MoltenVK:
//! frames are taken, drawn and presented through four sizes, a window without size has no swapchain, a view
//! may outlive its swapchain and its surface, and a steady scene makes no framebuffer although the engine
//! asks for a view of the image every frame.
//!
//! Run it as `docs/vulkan-backend-known-issues.md` says, with `WGPU_VALIDATION=1`: the test passes or fails on
//! what it asserts, and the validation layer's messages are read in its output.
//!
//! macOS only: there a view without a window is a surface. No test harness (Cargo.toml), because AppKit wants
//! the main thread.

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
fn main() {
    surface::shows_frames();
}

#[cfg(target_os = "macos")]
mod surface {
    use bloom_shared::gpu;

    const SIZE: u32 = 64;

    fn clear(encoder: &mut gpu::CommandEncoder, view: &gpu::TextureView, value: f64) {
        encoder.begin_render(&gpu::RenderTargets {
            label: None,
            color: &[Some(gpu::ColorTarget::new(
                view,
                gpu::LoadOp::Clear(gpu::Color {
                    r: value,
                    g: value,
                    b: value,
                    a: 1.0,
                }),
                gpu::StoreOp::Store,
            ))],
            depth: None,
            timestamps: None,
        });
    }

    pub fn shows_frames() {
        use bloom_shared::gpu::rwh;
        use objc2::{class, msg_send, runtime::AnyObject};
        #[link(name = "QuartzCore", kind = "framework")]
        #[link(name = "AppKit", kind = "framework")]
        extern "C" {}

        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::VULKAN,
            flags: gpu::InstanceFlags::default().with_env(),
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
        let adapter = pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .expect("an adapter");
        assert!(adapter.is_surface_supported(&surface));
        let (device, queue) =
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default())).unwrap();
        let capabilities = surface.get_capabilities(&adapter);
        eprintln!("{:?}: {capabilities:?}", adapter.get_info().name);
        let mut config = surface.get_default_config(&adapter, SIZE, SIZE).unwrap();

        let mut held = Vec::new();
        for size in [SIZE, 2 * SIZE, SIZE, 3 * SIZE] {
            config.width = size;
            config.height = size / 2;
            surface.configure(&device, &config);
            let mut early = 0;
            let before = device.framebuffers_made();
            for frame in 0..40 {
                let (gpu::CurrentSurfaceTexture::Success(output)
                | gpu::CurrentSurfaceTexture::Suboptimal(output)) = surface.get_current_texture()
                else {
                    panic!("no image for frame {frame} at {size}");
                };
                assert_eq!(
                    (output.texture.width(), output.texture.height()),
                    (size, size / 2)
                );
                let view = output.texture.create_view(&Default::default());
                let mut encoder = device.create_command_encoder(&Default::default());
                // two passes, as the engine's picture and the 2D on top of it
                clear(&mut encoder, &view, 0.2);
                clear(&mut encoder, &view, 0.4);
                queue.submit([encoder.finish()]);
                output.present();
                if frame == 7 {
                    early = device.framebuffers_made() - before;
                }
                if frame == 39 {
                    held.push(view); // outlives its swapchain
                }
            }
            let made = device.framebuffers_made() - before;
            eprintln!("{size}: {early} framebuffers made in the first 8 frames, {made} in 40");
            assert!((1..=8).contains(&early), "one for each image");
            assert_eq!(made, early, "made again in a steady scene");
        }

        // A minimised window: no swapchain, and no image until it has a size again.
        config.width = 0;
        config.height = 0;
        surface.configure(&device, &config);
        let none = surface.get_current_texture();
        assert!(
            matches!(none, gpu::CurrentSurfaceTexture::Outdated),
            "{none:?}"
        );
        config.width = SIZE;
        config.height = SIZE;
        surface.configure(&device, &config);
        let again = surface.get_current_texture();
        let (gpu::CurrentSurfaceTexture::Success(output)
        | gpu::CurrentSurfaceTexture::Suboptimal(output)) = again
        else {
            panic!("no image after the window had a size again: {again:?}");
        };
        output.present();

        drop(surface);
        drop(held);
        device.poll(gpu::PollType::wait_indefinitely()).unwrap();
        let _: () = unsafe { msg_send![ns_view, release] };
        let _: () = unsafe { msg_send![layer, release] };
        eprintln!("vulkan_surface: ok");
    }
}
