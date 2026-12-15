//! The surface of Bloom's own Vulkan backend (`native/bgpu/src/gpu/vulkan/native/surface.rs`), on a Mac over MoltenVK:
//! frames are taken, drawn and presented through four sizes, a window without size has no swapchain, a view
//! may outlive its swapchain and its surface, and a steady scene makes no framebuffer although the engine
//! asks for a view of the image every frame.
//!
//! Run it as `docs/vulkan-backend-known-issues.md` says, with `BGPU_VALIDATION=1`: the test passes or fails on
//! what it asserts, and the validation layer's messages are read in its output.
//!
//! On a Mac a view without a window is the surface. On Linux it is an Xlib window, on whatever X server
//! `DISPLAY` names: in CI Xvfb, with Mesa's lavapipe (`scripts/ci-check.sh`, `vulkan-lavapipe`). There the
//! window is resized to each size first: an X11 swapchain must be the window's size. No test harness
//! (Cargo.toml), because AppKit wants the main thread.
//!
//! It opens a window, so only when asked: `BGPU_WINDOW_TESTS=1`. Without it, it says so and passes,
//! and a plain `cargo test --tests` leaves the screen alone. (CI sets it, and fails without the
//! "vulkan_surface: ok" line.)

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn main() {}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn main() {
    if std::env::var("BGPU_WINDOW_TESTS").as_deref() != Ok("1") {
        eprintln!("vulkan_surface: skipped: it opens a window (BGPU_WINDOW_TESTS=1 runs it)");
        return;
    }
    surface::shows_frames();
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod surface {
    use bgpu::gpu;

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

    /// A Mac view with a Metal layer.
    #[cfg(target_os = "macos")]
    mod window {
        use bgpu::gpu;
        use bgpu::gpu::rwh;
        use objc2::{class, msg_send, runtime::AnyObject};
        #[link(name = "QuartzCore", kind = "framework")]
        #[link(name = "AppKit", kind = "framework")]
        extern "C" {}

        pub struct Window {
            layer: *mut AnyObject,
            view: *mut AnyObject,
        }

        impl Window {
            pub fn new(_size: u32) -> Window {
                let layer: *mut AnyObject = unsafe { msg_send![class!(CAMetalLayer), new] };
                let view: *mut AnyObject = unsafe { msg_send![class!(NSView), new] };
                let _: () = unsafe { msg_send![view, setLayer: layer] };
                Window { layer, view }
            }

            pub fn target(&self) -> gpu::SurfaceTargetUnsafe {
                let handle =
                    rwh::AppKitWindowHandle::new(std::ptr::NonNull::new(self.view).unwrap().cast());
                gpu::SurfaceTargetUnsafe::RawHandle {
                    raw_display_handle: Some(rwh::AppKitDisplayHandle::new().into()),
                    raw_window_handle: handle.into(),
                }
            }

            /// A view's layer takes the swapchain's size.
            pub fn resize(&self, _width: u32, _height: u32) {}
        }

        impl Drop for Window {
            fn drop(&mut self) {
                let _: () = unsafe { msg_send![self.view, release] };
                let _: () = unsafe { msg_send![self.layer, release] };
            }
        }
    }

    /// An Xlib window on `DISPLAY`'s server. The calls are declared here: the crate has no X11 crate.
    #[cfg(target_os = "linux")]
    mod window {
        use bgpu::gpu;
        use bgpu::gpu::rwh;
        use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void};

        #[link(name = "X11")]
        extern "C" {
            fn XOpenDisplay(name: *const c_char) -> *mut c_void;
            fn XDefaultScreen(display: *mut c_void) -> c_int;
            fn XRootWindow(display: *mut c_void, screen: c_int) -> c_ulong;
            fn XCreateSimpleWindow(
                display: *mut c_void,
                parent: c_ulong,
                x: c_int,
                y: c_int,
                width: c_uint,
                height: c_uint,
                border_width: c_uint,
                border: c_ulong,
                background: c_ulong,
            ) -> c_ulong;
            fn XMapWindow(display: *mut c_void, window: c_ulong) -> c_int;
            fn XResizeWindow(
                display: *mut c_void,
                window: c_ulong,
                width: c_uint,
                height: c_uint,
            ) -> c_int;
            fn XSync(display: *mut c_void, discard: c_int) -> c_int;
            fn XDestroyWindow(display: *mut c_void, window: c_ulong) -> c_int;
            fn XCloseDisplay(display: *mut c_void) -> c_int;
        }

        pub struct Window {
            display: *mut c_void,
            window: c_ulong,
            screen: c_int,
        }

        impl Window {
            pub fn new(size: u32) -> Window {
                let display = unsafe { XOpenDisplay(std::ptr::null()) };
                assert!(
                    !display.is_null(),
                    "no X server at DISPLAY={:?} (in CI the test runs under xvfb-run)",
                    std::env::var("DISPLAY").ok()
                );
                let screen = unsafe { XDefaultScreen(display) };
                let window = unsafe {
                    let root = XRootWindow(display, screen);
                    XCreateSimpleWindow(display, root, 0, 0, size, size, 0, 0, 0)
                };
                unsafe {
                    XMapWindow(display, window);
                    XSync(display, 0);
                }
                Window {
                    display,
                    window,
                    screen,
                }
            }

            pub fn target(&self) -> gpu::SurfaceTargetUnsafe {
                let display =
                    rwh::XlibDisplayHandle::new(std::ptr::NonNull::new(self.display), self.screen);
                gpu::SurfaceTargetUnsafe::RawHandle {
                    raw_display_handle: Some(display.into()),
                    raw_window_handle: rwh::XlibWindowHandle::new(self.window).into(),
                }
            }

            /// An X11 swapchain is the window's size: the window takes each size first. A size of
            /// nothing (a minimised window) cannot be given to an X window and is not.
            pub fn resize(&self, width: u32, height: u32) {
                if width > 0 && height > 0 {
                    unsafe {
                        XResizeWindow(self.display, self.window, width, height);
                        XSync(self.display, 0);
                    }
                }
            }
        }

        impl Drop for Window {
            fn drop(&mut self) {
                unsafe {
                    XDestroyWindow(self.display, self.window);
                    XCloseDisplay(self.display);
                }
            }
        }
    }

    pub fn shows_frames() {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::VULKAN,
            flags: gpu::InstanceFlags::default().with_env(),
            ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
        });
        let window = window::Window::new(SIZE);
        let surface = unsafe { instance.create_surface_unsafe(window.target()) }.unwrap();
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
            window.resize(config.width, config.height);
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
        window.resize(config.width, config.height);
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
        drop(window);
        eprintln!("vulkan_surface: ok");
    }
}
