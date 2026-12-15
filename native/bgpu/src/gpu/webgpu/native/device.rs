//! The device and the queue: what is asked of the page's device as a whole.

use super::super::imports;
use super::commands::CommandBuffer;
use super::core;
use super::{AdapterInfo, ErrorFilter, Features, Limits, PollType};
use std::cell::RefCell;
use std::future::{ready, Ready};
use std::sync::Arc;

thread_local! {
    /// Who hears the device's errors (`Device::on_uncaptured_error`). A page has one thread.
    static HANDLER: RefCell<Option<Arc<dyn super::UncapturedErrorHandler>>> = const { RefCell::new(None) };
}

#[derive(Debug)]
pub struct Shared {
    features: Features,
    limits: Limits,
    info: AdapterInfo,
    /// Its loss (`gpu/device_errors.rs`); its errors are the browser's.
    errors: crate::gpu::device_errors::DeviceErrors,
}

#[derive(Debug, Clone)]
pub struct Device(Arc<Shared>);

#[derive(Debug, Clone)]
pub struct Queue(pub(super) Device);

/// A page's submissions are not numbered: nothing can wait for one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmissionIndex(());

/// An error scope of the browser's device. What it caught is known only later, so `pop` says
/// "nothing" and the browser's answer goes to the device's handler at the end of a frame
/// (`frame_ended`), as "error scope: <message>".
#[derive(Debug)]
pub struct ErrorScope(bool);

/// On the web the scopes are the browser's, and a page makes its pipelines on its own thread:
/// carried scopes only run the work.
#[derive(Clone, Debug)]
pub struct CarriedErrorScopes(());

impl CarriedErrorScopes {
    pub fn run<R>(&self, work: impl FnOnce() -> R) -> R {
        work()
    }
}

impl ErrorScope {
    pub fn pop(mut self) -> Ready<Option<super::Error>> {
        self.0 = true;
        unsafe { imports::error_scope_pop() };
        ready(None)
    }
}

impl Drop for ErrorScope {
    fn drop(&mut self) {
        if !self.0 {
            unsafe { imports::error_scope_pop() };
        }
    }
}

impl Device {
    pub(super) fn new(features: Features, limits: Limits, info: AdapterInfo) -> Self {
        Self(Arc::new(Shared {
            features,
            limits,
            info,
            errors: Default::default(),
        }))
    }

    pub fn features(&self) -> Features {
        self.0.features
    }

    pub fn limits(&self) -> Limits {
        self.0.limits.clone()
    }

    pub fn adapter_info(&self) -> AdapterInfo {
        self.0.info.clone()
    }

    /// A page cannot wait for its GPU: this returns at once, whatever was asked. Code that maps
    /// a buffer, polls and reads is wrong in a browser. The golden tests' build is the one
    /// exception (`web_goldens`): there a wait suspends until the browser reports the work done.
    pub fn poll(&self, _until: PollType) -> Result<super::PollStatus, super::PollError> {
        #[cfg(feature = "web-goldens")]
        if !matches!(_until, PollType::Poll) {
            crate::web_goldens::wait_for_gpu();
        }
        Ok(super::PollStatus::QueueEmpty)
    }

    /// The objects the engine holds, counted in the handle table when asked: nothing is counted
    /// while a frame is drawn. Texture memory and fences are not known here and stay zero.
    /// Without wgpu's feature `counters` (any build but the tests') the answer is nothing.
    pub fn get_internal_counters(&self) -> super::InternalCounters {
        let counters = super::InternalCounters::default();
        let hal = &counters.hal;
        let live = [
            &hal.buffers,
            &hal.textures,
            &hal.texture_views,
            &hal.bind_groups,
            &hal.bind_group_layouts,
            &hal.render_pipelines,
            &hal.compute_pipelines,
            &hal.pipeline_layouts,
            &hal.samplers,
            &hal.command_encoders,
            &hal.shader_modules,
            &hal.query_sets,
            &hal.buffer_memory,
        ];
        for (kind, counter) in live.into_iter().enumerate() {
            counter.add(unsafe { imports::live(kind as u32) } as isize);
        }
        counters
    }

    pub fn push_error_scope(&self, filter: ErrorFilter) -> ErrorScope {
        let filter = match filter {
            ErrorFilter::Validation => 0,
            ErrorFilter::OutOfMemory => 1,
            ErrorFilter::Internal => 2,
        };
        unsafe { imports::error_scope_push(filter) };
        ErrorScope(false)
    }

    /// As on the native backends; a page has one thread (`CarriedErrorScopes`).
    pub fn carry_error_scopes(&self) -> CarriedErrorScopes {
        CarriedErrorScopes(())
    }

    /// The handler hears, at the end of a frame (`frame_ended`): an error nobody caught, what an
    /// error scope caught, and a pipeline that failed to compile, as "pipeline <label>:
    /// <message>". Errors from before the handler was set wait for it in the page's queue
    /// (`bloom_gpu.js`, 64 at most).
    pub fn on_uncaptured_error(&self, handler: Arc<dyn super::UncapturedErrorHandler>) {
        HANDLER.with(|slot| *slot.borrow_mut() = Some(handler));
    }

    /// Called once when the browser's device is lost, at the end of the frame that saw it
    /// (`frame_ended`), also when the loss came before.
    pub fn set_device_lost_callback(
        &self,
        callback: impl Fn(crate::gpu::DeviceLostReason, String) + Send + 'static,
    ) {
        self.0.errors.set_lost_callback(Box::new(callback));
    }

    /// WebGPU's `GPUDevice.destroy()`, the browser's: its loss, with the reason `Destroyed`,
    /// reaches the lost callback at the end of the frame (`frame_ended`), as any loss does.
    pub fn destroy(&self) {
        unsafe { imports::device_destroy() };
    }

    /// Kept, for the same calls as the native backends'. The browser checks all of WebGPU
    /// whatever it says.
    pub fn set_validation(&self, validation: crate::gpu::Validation) {
        self.0.errors.set_validation(validation);
    }
}

impl Queue {
    pub fn submit(&self, commands: impl IntoIterator<Item = CommandBuffer>) -> SubmissionIndex {
        let buffers: Vec<CommandBuffer> = commands.into_iter().collect();
        let handles: Vec<u32> = buffers.iter().map(CommandBuffer::handle).collect();
        unsafe { imports::submit(handles.as_ptr(), handles.len() as u32) };
        SubmissionIndex(())
    }

    pub fn on_submitted_work_done(&self, callback: impl FnOnce() + Send + 'static) {
        let token = core::later(move |_| callback());
        unsafe { imports::work_done(token) };
    }

    /// WebGPU's timestamps are nanoseconds.
    pub fn get_timestamp_period(&self) -> f32 {
        1.0
    }
}

/// Hands the errors the page has queued to the device's handler. A frame without errors is one
/// call into the page and nothing else; without a handler the errors stay queued.
pub fn frame_ended(device: &Device, _queue: &Queue) {
    #[cfg(feature = "frame-buffer-check")]
    crate::gpu::frame_buffer::check::frame_ended(device, _queue);
    if unsafe { imports::error_next() } != 0 {
        deliver(device);
    }
}

#[cold]
fn deliver(device: &Device) {
    let handler = HANDLER.with(|slot| slot.borrow().clone());
    loop {
        let len = unsafe { imports::error_next() } as usize;
        if len == 0 {
            return;
        }
        let kind = unsafe { imports::error_kind() };
        // Without a handler, errors wait for one; the device's loss is its callback's.
        if kind < 3 && handler.is_none() {
            return;
        }
        let mut text = vec![0u8; len];
        let kind = unsafe { imports::error_take(text.as_mut_ptr()) };
        let description = String::from_utf8_lossy(&text).into_owned();
        if kind >= 3 {
            let reason = match kind {
                4 => crate::gpu::DeviceLostReason::Destroyed,
                _ => crate::gpu::DeviceLostReason::Unknown,
            };
            device.0.errors.lost(reason, description);
            device.0.errors.tell();
            continue;
        }
        let Some(handler) = &handler else { return };
        let source: crate::gpu::ErrorSource = description.clone().into();
        handler(match kind {
            1 => super::Error::OutOfMemory { source },
            2 => super::Error::Internal {
                source,
                description,
            },
            _ => super::Error::Validation {
                source,
                description,
            },
        });
    }
}

impl Device {
    /// Whether two handles are one device.
    pub fn same(&self, other: &Device) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
