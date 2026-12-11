//! Windows to draw into: a DXGI swap chain. Not yet: the backend is brought up headless
//! first, as the ticket asks.

use super::{Adapter, Device, Instance, Texture};
use ::wgpu::{SurfaceCapabilities, SurfaceConfiguration, SurfaceTargetUnsafe};
use std::marker::PhantomData;

/// A swap chain, which the textures it lends hold.
#[derive(Debug)]
pub struct Swap(());

pub struct Surface<'window> {
    lives: PhantomData<&'window ()>,
}

impl std::fmt::Debug for Surface<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Surface")
    }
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

impl Adapter {
    pub fn is_surface_supported(&self, _surface: &Surface<'_>) -> bool {
        false
    }
}

impl Instance {
    /// # Safety
    /// The window must live, and outlive the surface.
    pub unsafe fn create_surface_unsafe<'window>(
        &self,
        _target: SurfaceTargetUnsafe,
    ) -> Result<Surface<'window>, String> {
        Err("gpu: no windows on Direct3D 12 yet".into())
    }
}

impl Surface<'_> {
    pub fn get_capabilities(&self, _adapter: &Adapter) -> SurfaceCapabilities {
        SurfaceCapabilities::default()
    }

    pub fn get_default_config(
        &self,
        _adapter: &Adapter,
        _width: u32,
        _height: u32,
    ) -> Option<SurfaceConfiguration> {
        None
    }

    pub fn configure(&self, _device: &Device, _config: &SurfaceConfiguration) {
        let _ = self.lives;
    }

    pub fn get_current_texture(&self) -> CurrentSurfaceTexture {
        CurrentSurfaceTexture::Lost
    }
}

impl SurfaceTexture {
    pub fn present(self) {}
}
