//! Errors and loss of the device, kept in its shared part: `gpu/device_errors.rs`, the same on every
//! native backend.

use super::Device;
use crate::gpu::device_errors::{CarriedErrorScopes, ErrorScope};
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

    /// A validation error found by a layer above (WebGPU's state rules, such as a call on a
    /// locked encoder), reported as bgpu reports its own: to this thread's innermost scope
    /// that catches it, or else to the handler.
    pub fn report_validation_error(&self, description: impl Into<String>) {
        self.0.errors.invalid(description.into());
    }

    /// How much of WebGPU this device checks: `Validation::Full` for a WebGPU-API program,
    /// `Default` (what the renderer runs with) otherwise. Commands recorded after it see it.
    // `device_errors`' own path: an external backend over this one exports its own `Validation`.
    pub fn set_validation(&self, validation: crate::gpu::device_errors::Validation) {
        let full = self.0.errors.set_validation(validation);
        self.0
            .core
            .full
            .store(full, std::sync::atomic::Ordering::SeqCst);
    }

    /// This thread's scopes on this device, to carry to a thread that works for this place (a
    /// pipeline made on a worker): `CarriedErrorScopes::run` there, and they catch its errors.
    pub fn carry_error_scopes(&self) -> CarriedErrorScopes {
        self.0.errors.carry()
    }

    /// WebGPU's `GPUDevice.destroy()`: the work submitted so far finishes, then the device is
    /// lost with `DeviceLostReason::Destroyed` and the lost callback hears it. After it a submit
    /// does nothing, writes and mappings do nothing, and what is made is invalid, all without an
    /// error. What the device held for its work is freed; a buffer's or texture's memory goes with
    /// its last handle, as before. Once: a device lost before stays lost as it was.
    pub fn destroy(&self) {
        self.0.destroy();
    }

    /// Called once when the device is lost, also when the loss came before.
    pub fn set_device_lost_callback(
        &self,
        callback: impl Fn(DeviceLostReason, String) + Send + 'static,
    ) {
        self.0.errors.set_lost_callback(Box::new(callback));
    }
}
