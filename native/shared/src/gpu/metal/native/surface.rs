//! Drawing to a window, which is a `CAMetalLayer`.

use super::queue::Shared;
use super::{Adapter, Device, Instance, Texture};
use crate::gpu::metal::{self, convert};
use ::wgpu::wgt::SurfaceCapabilities;
use ::wgpu::{
    rwh::RawWindowHandle, CompositeAlphaMode, Extent3d, PresentMode, SurfaceConfiguration,
    SurfaceTargetUnsafe, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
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
    window: PhantomData<&'window ()>,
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
            window: PhantomData,
        })
    }
}

impl Surface<'_> {
    pub fn get_capabilities(&self, adapter: &Adapter) -> SurfaceCapabilities {
        let mut formats = vec![
            TextureFormat::Bgra8Unorm,
            TextureFormat::Bgra8UnormSrgb,
            TextureFormat::Rgba16Float,
        ];
        if cfg!(target_os = "macos") || adapter.raw().supportsFamily(MTLGPUFamily::Apple3) {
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
    #[cfg(target_os = "macos")]
    fn hidden(&self) -> bool {
        use objc2::runtime::NSObject;
        const VISIBLE: usize = 1 << 1;
        let mut layer = Some(Retained::into_super(self.layer.clone()));
        while let Some(at) = layer {
            // The view's own layer has the view as its delegate.
            if let Some(view) = at.delegate() {
                let window: Option<Retained<NSObject>> =
                    unsafe { objc2::msg_send![&*view, window] };
                return window.is_some_and(|window| {
                    let state: usize = unsafe { objc2::msg_send![&*window, occlusionState] };
                    state & VISIBLE == 0
                });
            }
            layer = at.superlayer();
        }
        false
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
