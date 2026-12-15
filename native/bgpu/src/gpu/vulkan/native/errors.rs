//! Errors and loss of the device, kept in its shared part: `gpu/device_errors.rs`, the same on every
//! native backend.

use super::Device;
use crate::gpu::device_errors::ErrorScope;
use crate::gpu::{DeviceLostReason, ErrorFilter, UncapturedErrorHandler};
use std::sync::Arc;

impl Device {
    /// Hears the errors of this device that no scope caught. Without one, such an error ends the
    /// process.
    pub fn on_uncaptured_error(&self, handler: Arc<dyn UncapturedErrorHandler>) {
        self.0.errors.on_uncaptured_error(handler);
    }

    /// Catches the first error of its kind on this device and this thread, until it is popped.
    pub fn push_error_scope(&self, filter: ErrorFilter) -> ErrorScope {
        self.0.errors.push_scope(filter)
    }

    /// Called once when the device is lost, also when the loss came before.
    pub fn set_device_lost_callback(
        &self,
        callback: impl Fn(DeviceLostReason, String) + Send + 'static,
    ) {
        self.0.errors.set_lost_callback(Box::new(callback));
    }
}
