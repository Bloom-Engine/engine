//! No platform upscaler on Bloom's Direct3D 12, yet (docs/rfc/0003-platform-upscaler.md): the type has no values, so
//! the renderer's `Option<PlatformUpscaler>` is always `None` here and its branch compiles to
//! nothing.

use super::{Adapter, CommandEncoder, Device};
use crate::gpu::{PlatformUpscaleInputs, PlatformUpscalerDescriptor, PlatformUpscalerLimits};

#[derive(Debug)]
pub enum PlatformUpscaler {}

impl Adapter {
    pub fn platform_upscaler_limits(&self) -> Option<PlatformUpscalerLimits> {
        None
    }
}

impl Device {
    pub fn platform_upscaler_limits(&self) -> Option<PlatformUpscalerLimits> {
        None
    }

    pub fn create_platform_upscaler(
        &self,
        _desc: &PlatformUpscalerDescriptor,
    ) -> Option<PlatformUpscaler> {
        None
    }
}

impl CommandEncoder {
    pub fn platform_upscale(
        &mut self,
        upscaler: &mut PlatformUpscaler,
        _inputs: &PlatformUpscaleInputs<'_>,
    ) {
        match *upscaler {}
    }
}
