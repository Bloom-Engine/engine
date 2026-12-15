//! Drawing to a window, which is a `CAMetalLayer`.

use super::queue::Shared;
use super::{Adapter, Device, Instance, Texture};
use crate::gpu::metal::{self, convert};
use crate::gpu::rwh::RawWindowHandle;
use crate::gpu::SurfaceCapabilities;
use crate::gpu::SurfaceTargetUnsafe;
use crate::gpu::{
    CompositeAlphaMode, Extent3d, PresentMode, SurfaceConfiguration, TextureDescriptor,
    TextureDimension, TextureFormat, TextureUsages,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::Message;
use objc2_metal::*;
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

pub struct Surface<'window> {
    layer: Retained<CAMetalLayer>,
    configured: Mutex<Option<(Arc<Shared>, SurfaceConfiguration)>>,
    #[cfg(target_os = "macos")]
    unseen: Mutex<Unseen>,
    window: PhantomData<&'window ()>,
}

/// How long the window has said it is not visible while it is ordered in, and
/// whether it was found in front of the others at the last look.
#[cfg(target_os = "macos")]
#[derive(Default)]
struct Unseen {
    since: Option<std::time::Instant>,
    looked: Option<std::time::Instant>,
    in_front: bool,
    /// The drawing-anyway line was logged in this episode.
    told: bool,
}

// Acquiring and configuring a layer are for any thread, one at a time.
unsafe impl Send for Surface<'_> {}
unsafe impl Sync for Surface<'_> {}

impl std::fmt::Debug for Surface<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Surface")
    }
}

#[derive(Debug)]
pub struct SurfaceTexture {
    pub texture: Texture,
    drawable: Drawable,
    shared: Arc<Shared>,
}

#[derive(Clone, Debug)]
struct Drawable(Retained<ProtocolObject<dyn CAMetalDrawable>>);
unsafe impl Send for Drawable {}
unsafe impl Sync for Drawable {}

#[derive(Debug)]
pub enum CurrentSurfaceTexture {
    Success(SurfaceTexture),
    Suboptimal(SurfaceTexture),
    Timeout,
    Occluded,
    Outdated,
    Lost,
    Validation,
}

impl Instance {
    /// # Safety
    /// The view or layer must live, and outlive the surface.
    pub unsafe fn create_surface_unsafe<'window>(
        &self,
        target: SurfaceTargetUnsafe,
    ) -> Result<Surface<'window>, String> {
        let layer = match target {
            SurfaceTargetUnsafe::CoreAnimationLayer(layer) => {
                unsafe { layer.cast::<CAMetalLayer>().as_ref() }.map(|layer| layer.retain())
            }
            SurfaceTargetUnsafe::RawHandle {
                raw_window_handle, ..
            } => {
                let layer = match raw_window_handle {
                    RawWindowHandle::AppKit(handle) => unsafe {
                        raw_window_metal::Layer::from_ns_view(handle.ns_view)
                    },
                    RawWindowHandle::UiKit(handle) => unsafe {
                        raw_window_metal::Layer::from_ui_view(handle.ui_view)
                    },
                    other => return Err(format!("no Metal layer for {other:?}")),
                };
                unsafe { Retained::from_raw(layer.into_raw().as_ptr().cast()) }
            }
            #[allow(unreachable_patterns)]
            _ => return Err("a window or a layer is needed".into()),
        };
        Ok(Surface {
            layer: layer.ok_or("no layer")?,
            configured: Mutex::new(None),
            #[cfg(target_os = "macos")]
            unseen: Mutex::new(Unseen::default()),
            window: PhantomData,
        })
    }
}

impl Surface<'_> {
    pub fn get_capabilities(&self, adapter: &Adapter) -> SurfaceCapabilities {
        capabilities(adapter.raw())
    }

    pub fn get_default_config(
        &self,
        adapter: &Adapter,
        width: u32,
        height: u32,
    ) -> Option<SurfaceConfiguration> {
        Some(SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format: self.get_capabilities(adapter).formats[0],
            width,
            height,
            present_mode: PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: CompositeAlphaMode::Auto,
            view_formats: Vec::new(),
        })
    }

    pub fn configure(&self, device: &Device, config: &SurfaceConfiguration) {
        let layer = &self.layer;
        let mut configured = self.configured.lock().unwrap_or_else(|e| e.into_inner());
        // What WebGPU refuses (`Validation::Full`): an error, and unconfigured until the next
        // configuration (`get_current_texture` says `Validation`). The layer would throw at a
        // format it cannot show.
        let errors = &device.0.errors;
        if errors.full() {
            let has = capabilities(&device.0.raw);
            if let Some(why) = crate::gpu::feature_check::surface(&has, config) {
                *configured = None;
                return errors.invalid(why);
            }
        }
        layer.setOpaque(config.alpha_mode != CompositeAlphaMode::PostMultiplied);
        layer.setDevice(Some(&device.0.raw));
        layer.setPixelFormat(convert::format(config.format));
        layer.setFramebufferOnly(config.usage == TextureUsages::RENDER_ATTACHMENT);
        #[cfg(not(target_os = "tvos"))]
        {
            let bright = config.format == TextureFormat::Rgba16Float;
            if bright != layer.wantsExtendedDynamicRangeContent() {
                layer.setWantsExtendedDynamicRangeContent(bright);
            }
        }
        let latency = config.desired_maximum_frame_latency.clamp(1, 2);
        layer.setMaximumDrawableCount(latency as usize + 1);
        layer.setDrawableSize(objc2_foundation::NSSize {
            width: config.width.into(),
            height: config.height.into(),
        });
        layer.setAllowsNextDrawableTimeout(false);
        #[cfg(target_os = "macos")]
        layer.setDisplaySyncEnabled(!matches!(
            config.present_mode,
            PresentMode::Immediate | PresentMode::AutoNoVsync
        ));
        *configured = Some((device.0.clone(), config.clone()));
    }

    pub fn get_current_texture(&self) -> CurrentSurfaceTexture {
        let configured = self.configured.lock().unwrap_or_else(|e| e.into_inner());
        let Some((shared, config)) = &*configured else {
            return CurrentSurfaceTexture::Validation;
        };
        // Destroyed or lost: no drawable is taken that nothing would draw or present.
        if shared.errors.is_lost() {
            return CurrentSurfaceTexture::Lost;
        }
        #[cfg(target_os = "macos")]
        if self.hidden() {
            return CurrentSurfaceTexture::Occluded;
        }
        let drawable = objc2::rc::autoreleasepool(|_| {
            let drawable = self.layer.nextDrawable()?;
            let texture = drawable.texture();
            Some((Drawable(drawable), metal::Texture::from(texture)))
        });
        let Some((drawable, texture)) = drawable else {
            return CurrentSurfaceTexture::Timeout;
        };
        let desc = TextureDescriptor {
            label: None,
            size: Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: config.format,
            usage: config.usage,
            view_formats: &[],
        };
        CurrentSurfaceTexture::Success(SurfaceTexture {
            texture: Texture::of(shared, texture, &desc),
            drawable,
            shared: shared.clone(),
        })
    }

    /// A drawable presented to a window nobody sees comes back only after a second.
    ///
    /// macOS can leave a window's occlusionState at "not visible" for good
    /// when another app comes forward while the window first appears
    /// (docs/known-issues-macos-window.md): the window is on screen and in
    /// front, but would never be drawn. So a window that is ordered in, not
    /// minimised and not hidden, and that has said "not visible" for
    /// UNSEEN_GRACE, is asked once a second whether it is in front of every
    /// other window at one of five points; if it is, it is drawn to anyway.
    #[cfg(target_os = "macos")]
    fn hidden(&self) -> bool {
        use objc2::runtime::{AnyClass, NSObject};
        use objc2_foundation::{NSPoint, NSRect};
        use std::time::{Duration, Instant};
        const VISIBLE: usize = 1 << 1;
        const UNSEEN_GRACE: Duration = Duration::from_secs(3);
        const LOOK_EVERY: Duration = Duration::from_secs(1);
        let mut window: Option<Retained<NSObject>> = None;
        let mut layer = Some(Retained::into_super(self.layer.clone()));
        while let Some(at) = layer {
            // The view's own layer has the view as its delegate.
            if let Some(view) = at.delegate() {
                window = unsafe { objc2::msg_send![&*view, window] };
                break;
            }
            layer = at.superlayer();
        }
        let Some(window) = window else {
            return false;
        };
        let mut unseen = self.unseen.lock().unwrap_or_else(|e| e.into_inner());
        let state: usize = unsafe { objc2::msg_send![&*window, occlusionState] };
        if state & VISIBLE != 0 {
            *unseen = Unseen::default();
            return false;
        }
        let ordered_in: bool = unsafe { objc2::msg_send![&*window, isVisible] };
        let minimised: bool = unsafe { objc2::msg_send![&*window, isMiniaturized] };
        let app_hidden = AnyClass::get(c"NSApplication").is_some_and(|class| {
            let app: Option<Retained<NSObject>> =
                unsafe { objc2::msg_send![class, sharedApplication] };
            app.is_some_and(|app| unsafe { objc2::msg_send![&*app, isHidden] })
        });
        if !ordered_in || minimised || app_hidden {
            *unseen = Unseen::default();
            return true;
        }
        let now = Instant::now();
        let since = *unseen.since.get_or_insert(now);
        if now.duration_since(since) < UNSEEN_GRACE {
            return true;
        }
        if unseen
            .looked
            .is_none_or(|looked| now.duration_since(looked) >= LOOK_EVERY)
        {
            unseen.looked = Some(now);
            let number: isize = unsafe { objc2::msg_send![&*window, windowNumber] };
            let frame: NSRect = unsafe { objc2::msg_send![&*window, frame] };
            let class = AnyClass::get(c"NSWindow");
            unseen.in_front = class.is_some_and(|class| {
                [(0.5, 0.5), (0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8)].iter().any(|&(u, v)| {
                    let point = NSPoint::new(
                        frame.origin.x + u * frame.size.width,
                        frame.origin.y + v * frame.size.height,
                    );
                    let top: isize = unsafe {
                        objc2::msg_send![class, windowNumberAtPoint: point, belowWindowWithWindowNumber: 0isize]
                    };
                    top == number
                })
            });
            if unseen.in_front && !unseen.told {
                // Once per episode: the rule above is rare and worth seeing in a log.
                unseen.told = true;
                eprintln!(
                    "bloom: window reported not visible for {:.1} s while in front of all others at a sampled point: drawing anyway",
                    now.duration_since(since).as_secs_f32()
                );
            }
        }
        !unseen.in_front
    }
}

impl SurfaceTexture {
    /// After the commands that draw to it are submitted.
    pub fn present(self) {
        let commands = self.shared.new_commands(Some("present"));
        commands.presentDrawable(ProtocolObject::from_ref(&*self.drawable.0));
        let kept: metal::Dropped = vec![Box::new(self.drawable)];
        self.shared.submit([commands], [], kept, Vec::new());
    }
}

/// What a surface of `device` can be configured with (`get_capabilities`, `configure`).
fn capabilities(device: &metal::Device) -> SurfaceCapabilities {
    let mut formats = vec![
        TextureFormat::Bgra8Unorm,
        TextureFormat::Bgra8UnormSrgb,
        TextureFormat::Rgba16Float,
    ];
    if cfg!(target_os = "macos") || device.supportsFamily(MTLGPUFamily::Apple3) {
        formats.push(TextureFormat::Rgb10a2Unorm);
    }
    let mut present_modes = vec![PresentMode::Fifo];
    if cfg!(target_os = "macos") {
        present_modes.push(PresentMode::Immediate);
    }
    SurfaceCapabilities {
        formats,
        present_modes,
        alpha_modes: vec![
            CompositeAlphaMode::Opaque,
            CompositeAlphaMode::PostMultiplied,
        ],
        usages: TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::COPY_SRC
            | TextureUsages::COPY_DST
            | TextureUsages::STORAGE_BINDING,
    }
}
