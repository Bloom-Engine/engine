//! The window's surface. Not yet on Vulkan: frames are drawn to textures and read back.

use super::{Adapter, Device, Instance, Texture};
use ::wgpu::{SurfaceCapabilities, SurfaceConfiguration, SurfaceTargetUnsafe};
use std::ffi::CStr;
use std::marker::PhantomData;

/// What the instance must have for a surface.
pub fn instance_extensions() -> &'static [&'static CStr] {
    &[]
}

#[derive(Debug)]
pub struct Surface<'window>(PhantomData<&'window ()>);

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
    /// # Safety
    /// The window must live, and outlive the surface.
    pub unsafe fn create_surface_unsafe<'window>(
        &self,
        _: SurfaceTargetUnsafe,
    ) -> Result<Surface<'window>, String> {
        Err("gpu: no surface on Vulkan yet".into())
    }
}

impl Surface<'_> {
    pub fn get_capabilities(&self, _: &Adapter) -> SurfaceCapabilities {
        SurfaceCapabilities::default()
    }

    pub fn get_default_config(&self, _: &Adapter, _: u32, _: u32) -> Option<SurfaceConfiguration> {
        None
    }

    pub fn configure(&self, _: &Device, _: &SurfaceConfiguration) {}

    pub fn get_current_texture(&self) -> CurrentSurfaceTexture {
        CurrentSurfaceTexture::Lost
    }
}

impl SurfaceTexture {
    pub fn present(self) {}
}
