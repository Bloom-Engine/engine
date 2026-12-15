//! The device, the queue, and error scopes.
#![allow(unused_variables)]

use super::buffer::Buffer;
use super::commands::CommandBuffer;
use super::texture::Texture;
use crate::gpu::{
    AdapterInfo, BufferDescriptor, DeviceLostReason, Error, ErrorFilter, Extent3d, Features,
    InternalCounters, Limits, PollError, PollStatus, PollType, TexelCopyBufferLayout,
    TexelCopyTextureInfo, TextureDescriptor, UncapturedErrorHandler,
};
use std::future::Ready;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Device {}

#[derive(Clone, Debug)]
pub struct Queue {}

/// What `Queue::submit` returns: ordered, so a wait can name the latest.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SubmissionIndex(pub u64);

/// What `Device::push_error_scope` returns; `pop` ends it.
#[derive(Debug)]
pub struct ErrorScope {}

impl ErrorScope {
    pub fn pop(self) -> Ready<Option<Error>> {
        todo!()
    }
}

/// Called by the renderer once a frame has been submitted.
pub fn frame_ended(device: &Device, queue: &Queue) {
    todo!()
}

impl Device {
    pub fn features(&self) -> Features {
        todo!()
    }
    pub fn limits(&self) -> Limits {
        todo!()
    }
    pub fn adapter_info(&self) -> AdapterInfo {
        todo!()
    }
    /// WebGPU's `GPUDevice.destroy()`: the work submitted so far finishes, then the device is lost
    /// with `DeviceLostReason::Destroyed`; after it nothing runs and nothing reports an error.
    pub fn destroy(&self) {
        todo!()
    }
    pub fn create_buffer(&self, desc: &BufferDescriptor<'_>) -> Buffer {
        todo!()
    }
    pub fn create_texture(&self, desc: &TextureDescriptor<'_>) -> Texture {
        todo!()
    }
    pub fn poll(&self, until: PollType) -> Result<PollStatus, PollError> {
        todo!()
    }
    pub fn push_error_scope(&self, filter: ErrorFilter) -> ErrorScope {
        todo!()
    }
    pub fn on_uncaptured_error(&self, handler: Arc<dyn UncapturedErrorHandler>) {
        todo!()
    }
    pub fn get_internal_counters(&self) -> InternalCounters {
        todo!()
    }
    /// Called once, when the device is lost (or destroyed).
    pub fn set_device_lost_callback(
        &self,
        callback: impl Fn(DeviceLostReason, String) + Send + 'static,
    ) {
        todo!()
    }
    /// A validation error found outside the backend (by bgpu's shared checks): to the innermost
    /// error scope, or the uncaptured-error handler.
    pub fn report_validation_error(&self, description: impl Into<String>) {
        todo!()
    }
    /// Whether two handles are the same device.
    pub fn same(&self, other: &Device) -> bool {
        todo!()
    }
}

impl Queue {
    pub fn submit(&self, commands: impl IntoIterator<Item = CommandBuffer>) -> SubmissionIndex {
        todo!()
    }
    pub fn write_buffer(&self, buffer: &Buffer, offset: u64, data: &[u8]) {
        todo!()
    }
    pub fn write_texture(
        &self,
        to: TexelCopyTextureInfo<'_>,
        data: &[u8],
        layout: TexelCopyBufferLayout,
        size: Extent3d,
    ) {
        todo!()
    }
    pub fn on_submitted_work_done(&self, callback: impl FnOnce() + Send + 'static) {
        todo!()
    }
    pub fn get_timestamp_period(&self) -> f32 {
        todo!()
    }
}
