//! A device's errors and its loss, the same on Bloom's native backends (Metal, Vulkan, Direct3D 12).
//!
//! **Scopes** are per device and per thread, as WebGPU's and wgpu's are: a scope pushed on one device
//! does not catch another device's errors, and a scope pushed on one thread does not catch an error
//! of another thread. An error no scope catches goes to the device's handler
//! (`Device::on_uncaptured_error`), and with no handler it ends the process, as before.
//!
//! **Loss**: a backend calls `lost` when the GPU says the device is gone (Vulkan's
//! `ERROR_DEVICE_LOST`, Direct3D 12's removed device, a Metal command buffer that failed with
//! `DeviceRemoved` or `AccessRevoked`), and `tell` where it holds no lock. The callback of
//! `Device::set_device_lost_callback` hears it once, also when it is set after the loss, as WebGPU's `lost` promise resolves for who awaits it
//! late. Without a callback the loss is a log line. After it the device reports no more errors.

use crate::gpu::{DeviceLostReason, Error, ErrorFilter, UncapturedErrorHandler};
use std::cell::RefCell;
use std::collections::HashMap;
use std::future::{ready, Ready};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

/// Who is told of a device's loss.
pub type DeviceLostCallback = Box<dyn Fn(DeviceLostReason, String) + Send + 'static>;

static NEXT: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// This thread's scopes, by device: innermost last.
    static SCOPES: RefCell<HashMap<u64, Vec<(ErrorFilter, Option<Error>)>>> =
        RefCell::new(HashMap::new());
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// What a device's backend keeps in the part its clones share.
pub(crate) struct DeviceErrors {
    id: u64,
    handler: Mutex<Option<Arc<dyn UncapturedErrorHandler>>>,
    is_lost: AtomicBool,
    lost: Mutex<Lost>,
}

#[derive(Default)]
struct Lost {
    /// Why, once lost.
    why: Option<(DeviceLostReason, String)>,
    /// Who waits to hear it; taken when told.
    callback: Option<DeviceLostCallback>,
    /// Whether a callback has heard it.
    told: bool,
}

impl std::fmt::Debug for DeviceErrors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceErrors")
            .field("id", &self.id)
            .field("lost", &self.is_lost())
            .finish_non_exhaustive()
    }
}

impl Default for DeviceErrors {
    fn default() -> Self {
        Self {
            id: NEXT.fetch_add(1, Relaxed),
            handler: Mutex::new(None),
            is_lost: AtomicBool::new(false),
            lost: Mutex::new(Lost::default()),
        }
    }
}

impl DeviceErrors {
    pub(crate) fn on_uncaptured_error(&self, handler: Arc<dyn UncapturedErrorHandler>) {
        *lock(&self.handler) = Some(handler);
    }

    pub(crate) fn push_scope(&self, filter: ErrorFilter) -> ErrorScope {
        SCOPES.with_borrow_mut(|scopes| {
            let stack = scopes.entry(self.id).or_default();
            stack.push((filter, None));
            ErrorScope {
                device: self.id,
                depth: stack.len() - 1,
            }
        })
    }

    /// The shader or the descriptor is wrong.
    pub(crate) fn invalid(&self, description: String) {
        self.report(
            ErrorFilter::Validation,
            Error::Validation {
                source: description.clone().into(),
                description,
            },
        );
    }

    /// The backend failed, and another attempt may not.
    pub(crate) fn failed(&self, description: String) {
        self.report(
            ErrorFilter::Internal,
            Error::Internal {
                source: description.clone().into(),
                description,
            },
        );
    }

    fn report(&self, kind: ErrorFilter, error: Error) {
        // A lost device reports nothing more: its loss says it all.
        if self.is_lost() {
            return;
        }
        let uncaught = SCOPES.with_borrow_mut(|scopes| {
            let stack = scopes
                .get_mut(&self.id)
                .map(Vec::as_mut_slice)
                .unwrap_or(&mut []);
            match stack.iter_mut().rev().find(|(filter, _)| *filter == kind) {
                Some((_, first)) => {
                    first.get_or_insert(error);
                    None
                }
                None => Some(error),
            }
        });
        if let Some(error) = uncaught {
            // Not under the lock: the handler may make objects.
            let handler = lock(&self.handler).clone();
            match handler {
                Some(handler) => handler(error),
                None => panic!("gpu: {error}"),
            }
        }
    }

    pub(crate) fn set_lost_callback(&self, callback: DeviceLostCallback) {
        let mut lost = lock(&self.lost);
        match lost.why.clone() {
            None => lost.callback = Some(callback),
            // Lost already, and nobody heard it yet: this one hears it now.
            Some((reason, message)) if !lost.told => {
                lost.told = true;
                drop(lost);
                callback(reason, message);
            }
            // Heard already: once is all.
            Some(_) => {}
        }
    }

    /// The device is gone. The first call counts; later ones are ignored. It only marks the loss:
    /// the callback hears it at the next `tell`, which a backend calls where it holds no lock of its
    /// own (the end of its `collect`, the surface's calls), since the callback may use the device.
    pub(crate) fn lost(&self, reason: DeviceLostReason, message: String) {
        let mut lost = lock(&self.lost);
        if lost.why.is_some() {
            return;
        }
        if lost.callback.is_none() {
            crate::ffi::log_error(&format!("gpu: the device was lost: {message}"));
        }
        lost.why = Some((reason, message));
        self.is_lost.store(true, Relaxed);
    }

    /// Calls the callback with the loss, if there is one to hear it and it has not yet.
    pub(crate) fn tell(&self) {
        if !self.is_lost() {
            return;
        }
        let mut lost = lock(&self.lost);
        let (Some((reason, message)), Some(callback)) = (lost.why.clone(), lost.callback.take())
        else {
            return;
        };
        lost.told = true;
        drop(lost);
        callback(reason, message);
    }

    pub(crate) fn is_lost(&self) -> bool {
        self.is_lost.load(Relaxed)
    }
}

/// Catches the first error of its kind on its device and thread, until it is popped or dropped.
#[derive(Debug)]
pub struct ErrorScope {
    device: u64,
    depth: usize,
}

impl ErrorScope {
    pub fn pop(self) -> Ready<Option<Error>> {
        ready(SCOPES.with_borrow_mut(|scopes| {
            let stack = scopes.get_mut(&self.device)?;
            stack.get_mut(self.depth).and_then(|scope| scope.1.take())
        }))
    }
}

/// Ends the scope, and any pushed on its device after it.
impl Drop for ErrorScope {
    fn drop(&mut self) {
        SCOPES.with_borrow_mut(|scopes| {
            if let Some(stack) = scopes.get_mut(&self.device) {
                stack.truncate(self.depth);
                if stack.is_empty() {
                    scopes.remove(&self.device);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn validation(errors: &DeviceErrors, what: &str) {
        errors.invalid(what.to_owned());
    }

    #[test]
    fn a_scope_catches_its_own_devices_errors_only() {
        let (one, two) = (DeviceErrors::default(), DeviceErrors::default());
        let heard: Arc<Mutex<Vec<String>>> = Arc::default();
        let into = heard.clone();
        two.on_uncaptured_error(Arc::new(move |error: Error| {
            into.lock().unwrap().push(error.to_string())
        }));
        let scope = one.push_scope(ErrorFilter::Validation);
        validation(&two, "of the second device");
        validation(&one, "of the first device");
        validation(&one, "a second error of the first");
        let caught = pollster::block_on(scope.pop()).map(|error| error.to_string());
        assert_eq!(caught.as_deref(), Some("of the first device"));
        assert_eq!(*heard.lock().unwrap(), ["of the second device"]);
    }

    #[test]
    fn scopes_nest_by_filter_and_end_when_dropped() {
        let errors = DeviceErrors::default();
        let heard: Arc<Mutex<Vec<String>>> = Arc::default();
        let into = heard.clone();
        errors.on_uncaptured_error(Arc::new(move |error: Error| {
            into.lock().unwrap().push(error.to_string())
        }));
        let outer = errors.push_scope(ErrorFilter::Validation);
        let inner = errors.push_scope(ErrorFilter::Internal);
        validation(&errors, "past the internal scope");
        errors.failed("internal".to_owned());
        assert_eq!(
            pollster::block_on(inner.pop())
                .map(|e| e.to_string())
                .as_deref(),
            Some("internal")
        );
        assert_eq!(
            pollster::block_on(outer.pop())
                .map(|e| e.to_string())
                .as_deref(),
            Some("past the internal scope")
        );
        drop(errors.push_scope(ErrorFilter::Validation));
        validation(&errors, "after the scopes");
        assert_eq!(*heard.lock().unwrap(), ["after the scopes"]);
    }

    #[test]
    fn a_scope_of_another_thread_catches_nothing_here() {
        let errors = Arc::new(DeviceErrors::default());
        let heard: Arc<Mutex<Vec<String>>> = Arc::default();
        let into = heard.clone();
        errors.on_uncaptured_error(Arc::new(move |error: Error| {
            into.lock().unwrap().push(error.to_string())
        }));
        let _scope = errors.push_scope(ErrorFilter::Validation);
        let other = errors.clone();
        std::thread::spawn(move || validation(&other, "from another thread"))
            .join()
            .unwrap();
        assert_eq!(*heard.lock().unwrap(), ["from another thread"]);
    }

    #[test]
    fn the_loss_is_heard_once_also_by_a_late_callback() {
        let errors = DeviceErrors::default();
        let (send, receive) = mpsc::channel();
        let first = send.clone();
        errors.set_lost_callback(Box::new(move |reason, message| {
            first.send((reason, message)).unwrap()
        }));
        errors.lost(DeviceLostReason::Unknown, "gone".to_owned());
        errors.lost(DeviceLostReason::Unknown, "gone twice".to_owned());
        assert!(errors.is_lost());
        assert!(receive.try_recv().is_err(), "heard only at `tell`");
        errors.tell();
        errors.tell();
        assert_eq!(
            receive.try_recv().unwrap(),
            (DeviceLostReason::Unknown, "gone".to_owned())
        );
        assert!(receive.try_recv().is_err());
        // Lost, so errors are dropped, not reported (no handler: reporting would panic).
        validation(&errors, "after the loss");

        let late = DeviceErrors::default();
        late.lost(DeviceLostReason::Unknown, "before anyone asked".to_owned());
        let again = send.clone();
        late.set_lost_callback(Box::new(move |reason, message| {
            again.send((reason, message)).unwrap()
        }));
        late.set_lost_callback(Box::new(move |reason, message| {
            send.send((reason, message)).unwrap()
        }));
        assert_eq!(
            receive.try_recv().unwrap().1,
            "before anyone asked".to_owned()
        );
        assert!(receive.try_recv().is_err());
    }
}
