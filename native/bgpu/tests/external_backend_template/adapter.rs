//! The instance, its adapters, and the device and queue an adapter gives.
#![allow(unused_variables)]

use super::device::{Device, Queue};
use super::surface::Surface;
use crate::gpu::{
    AdapterInfo, Backends, DeviceDescriptor, Features, InstanceDescriptor, Limits,
    RequestAdapterError, RequestAdapterOptions, SurfaceTargetUnsafe,
};
use std::future::Ready;

#[derive(Clone, Debug)]
pub struct Instance {}

#[derive(Clone, Debug)]
pub struct Adapter {}

/// Why a device could not be had: said to the player in one line, so it is a `Display`.
#[derive(Clone, Debug)]
pub struct RequestDeviceError(pub String);

impl std::fmt::Display for RequestDeviceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RequestDeviceError {}

impl Instance {
    pub fn new(desc: InstanceDescriptor) -> Self {
        todo!()
    }
    /// A future, as on wgpu; a backend that answers at once returns `std::future::ready(..)`.
    pub fn request_adapter(
        &self,
        options: &RequestAdapterOptions<'_, '_>,
    ) -> Ready<Result<Adapter, RequestAdapterError>> {
        todo!()
    }
    pub fn enumerate_adapters(&self, backends: Backends) -> Ready<Vec<Adapter>> {
        todo!()
    }
    /// # Safety
    /// The window behind `target` outlives the surface.
    pub unsafe fn create_surface_unsafe<'window>(
        &self,
        target: SurfaceTargetUnsafe,
    ) -> Result<Surface<'window>, String> {
        todo!()
    }
}

impl Adapter {
    pub fn get_info(&self) -> AdapterInfo {
        todo!()
    }
    pub fn features(&self) -> Features {
        todo!()
    }
    pub fn limits(&self) -> Limits {
        todo!()
    }
    pub fn is_surface_supported(&self, surface: &Surface<'_>) -> bool {
        todo!()
    }
    pub fn request_device(
        &self,
        desc: &DeviceDescriptor<'_>,
    ) -> Ready<Result<(Device, Queue), RequestDeviceError>> {
        todo!()
    }
}
