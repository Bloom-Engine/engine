//! The canvas the page shows. `js/bloom_gpu.js` holds it; its texture of the frame is put into
//! the table when asked for, and the browser shows it when the frame's task ends.

use super::super::imports;
use super::names;
use super::texture::{usage_bits, Texture};
use super::{
    Adapter, CompositeAlphaMode, Device, Extent3d, Instance, PresentMode, SurfaceConfiguration,
    SurfaceTarget, SurfaceTargetUnsafe, TextureDimension, TextureFormat, TextureUsages,
};
use std::marker::PhantomData;
use std::sync::Mutex;

#[derive(Debug)]
pub struct Surface<'window> {
    configured: Mutex<Option<(TextureFormat, TextureUsages)>>,
    _window: PhantomData<&'window ()>,
}

#[derive(Debug)]
pub struct SurfaceTexture {
    pub texture: Texture,
}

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
    /// The page gave its canvas to `bloom_gpu.js`; the target's own canvas is not looked at.
    pub fn create_surface<'window>(
        &self,
        _: impl Into<SurfaceTarget<'window>>,
    ) -> Result<Surface<'window>, String> {
        Ok(Surface {
            configured: Mutex::new(None),
            _window: PhantomData,
        })
    }

    /// # Safety
    /// None is needed: the canvas is the page's.
    pub unsafe fn create_surface_unsafe<'window>(
        &self,
        _: SurfaceTargetUnsafe,
    ) -> Result<Surface<'window>, String> {
        Ok(Surface {
            configured: Mutex::new(None),
            _window: PhantomData,
        })
    }
}

impl Adapter {
    pub fn is_surface_supported(&self, _: &Surface<'_>) -> bool {
        true
    }
}

/// The format the browser prefers for a canvas.
fn preferred() -> TextureFormat {
    names::FORMATS[unsafe { imports::canvas_format() } as usize]
}

impl Surface<'_> {
    pub fn get_capabilities(&self, _: &Adapter) -> super::borrowed::SurfaceCapabilities {
        super::borrowed::SurfaceCapabilities {
            formats: vec![preferred()],
            present_modes: vec![PresentMode::Fifo],
            alpha_modes: vec![
                CompositeAlphaMode::Opaque,
                CompositeAlphaMode::PreMultiplied,
            ],
            usages: TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::COPY_SRC
                | TextureUsages::TEXTURE_BINDING,
        }
    }

    pub fn get_default_config(
        &self,
        _: &Adapter,
        width: u32,
        height: u32,
    ) -> Option<SurfaceConfiguration> {
        Some(SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format: preferred(),
            width,
            height,
            present_mode: PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: CompositeAlphaMode::Opaque,
            view_formats: Vec::new(),
        })
    }

    /// The canvas takes the configuration's size.
    pub fn configure(&self, _: &Device, config: &SurfaceConfiguration) {
        let premultiplied = matches!(config.alpha_mode, CompositeAlphaMode::PreMultiplied) as u32;
        let views: Vec<u32> = config
            .view_formats
            .iter()
            .map(|format| names::format(*format))
            .collect();
        unsafe {
            imports::canvas_configure(
                names::format(config.format),
                usage_bits(config.usage),
                premultiplied,
                views.as_ptr(),
                views.len() as u32,
                config.width,
                config.height,
            )
        };
        *self.configured.lock().unwrap() = Some((config.format, config.usage));
    }

    pub fn get_current_texture(&self) -> CurrentSurfaceTexture {
        let Some((format, usage)) = *self.configured.lock().unwrap() else {
            return CurrentSurfaceTexture::Outdated;
        };
        let size = Extent3d {
            width: unsafe { imports::canvas_width() },
            height: unsafe { imports::canvas_height() },
            depth_or_array_layers: 1,
        };
        let handle = unsafe { imports::canvas_texture() };
        let texture = Texture::of(handle, size, 1, 1, TextureDimension::D2, format, usage);
        CurrentSurfaceTexture::Success(SurfaceTexture { texture })
    }
}

impl SurfaceTexture {
    /// The browser shows the canvas when the frame's task ends.
    pub fn present(self) {}
}
