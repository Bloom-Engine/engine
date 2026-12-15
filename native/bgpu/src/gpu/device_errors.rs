//! A device's errors and its loss, the same on Bloom's native backends (Metal, Vulkan, Direct3D 12).
//!
//! **Scopes** are per device and per thread, as WebGPU's and wgpu's are: a scope pushed on one device
//! does not catch another device's errors, and a scope pushed on one thread does not catch an error
//! of another thread. A thread that works for a call made on another thread (a pipeline made on a
//! worker for an asynchronous call) runs that work in `Device::carry_error_scopes()`, taken where
//! the call was made: then the scopes of that place catch its errors, as WebGPU has the scopes
//! current at `createRenderPipelineAsync` catch the pipeline's. An error no scope catches goes to the
//! device's handler (`Device::on_uncaptured_error`). With no handler, a device with
//! `Validation::Full` prints it and goes on, as WebGPU's console warning does (each message once,
//! up to `SAID`); a device at `Default` ends the process, which is how the renderer stops at its
//! own bugs.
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

/// One scope: shared by the thread that pushed it and any thread that carries it.
#[derive(Debug)]
struct Slot {
    filter: ErrorFilter,
    first: Mutex<Option<Error>>,
    /// False once popped or dropped: a carried copy catches nothing after that.
    open: AtomicBool,
}

impl Slot {
    /// Keeps `error` if the scope is open, of its kind and empty so far. Whether it caught it.
    fn catch(&self, kind: ErrorFilter, error: &mut Option<Error>) -> bool {
        if self.filter != kind || !self.open.load(Relaxed) {
            return false;
        }
        let mut first = lock(&self.first);
        if first.is_none() {
            *first = error.take();
        } else {
            error.take();
        }
        true
    }
}

thread_local! {
    /// This thread's scopes, by device: innermost last.
    static SCOPES: RefCell<HashMap<u64, Vec<Arc<Slot>>>> = RefCell::new(HashMap::new());
    /// Scopes carried into this thread (`CarriedErrorScopes::run`), by device: the latest last,
    /// each outermost first.
    static CARRIED: RefCell<HashMap<u64, Vec<Arc<[Arc<Slot>]>>>> = RefCell::new(HashMap::new());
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
    /// `Validation::Full`: WebGPU's checks the renderer does not want (`Device::set_validation`).
    full: AtomicBool,
    /// The uncaught errors printed so far, under `Full` with no handler.
    said: Mutex<std::collections::HashSet<String>>,
}

/// The most distinct uncaught errors a device prints; past them, one line says so.
const SAID: usize = 64;

#[derive(Default)]
struct Lost {
    /// Why, once lost.
    why: Option<(DeviceLostReason, String)>,
    /// Who waits to hear it; taken when told.
    callback: Option<DeviceLostCallback>,
    /// Whether a callback has heard it.
    told: bool,
}

/// How much of WebGPU a device checks (`Device::set_validation`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Validation {
    /// What keeps the GPU safe: limits, and the rest under `Diagnostics::checks` as panics. What
    /// the renderer runs with, at no cost.
    #[default]
    Default,
    /// Also WebGPU's rules that cost something to check, as validation errors: a texture drawn to
    /// and bound in one pass. A recording error makes its command buffer invalid, and a submit with
    /// one submits nothing. What a WebGPU-API program turns on. On the web the browser checks all
    /// of WebGPU whatever this says.
    ///
    /// Set it before the device makes anything: what was made or recorded before is not tracked
    /// (a bind group's buffers and textures, an encoder's uses), so a `destroy` after it may free
    /// memory those still name.
    Full,
}

/// Why commands may not be submitted, with `Validation::Full`: the first validation error they
/// were recorded with (`DeviceErrors::recording`). WebGPU's invalid command buffer.
#[derive(Debug, Default)]
#[cfg_attr(bloom_webgpu, allow(dead_code))]
pub(crate) struct Invalid(Option<Box<str>>);

#[cfg_attr(bloom_webgpu, allow(dead_code))]
impl Invalid {
    /// Something made it invalid: what it records from now on goes nowhere (`DeviceErrors::unbuilt`).
    pub(crate) fn is_set(&self) -> bool {
        self.0.is_some()
    }

    pub(crate) fn set(&mut self, why: &str) {
        if self.0.is_none() {
            self.0 = Some(why.into());
        }
    }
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
            full: AtomicBool::new(false),
            said: Mutex::default(),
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
            stack.push(Arc::new(Slot {
                filter,
                first: Mutex::new(None),
                open: AtomicBool::new(true),
            }));
            ErrorScope {
                device: self.id,
                depth: stack.len() - 1,
            }
        })
    }

    /// The scopes that would catch an error here and now, to carry to another thread.
    pub(crate) fn carry(&self) -> CarriedErrorScopes {
        let mut slots: Vec<Arc<Slot>> = CARRIED.with_borrow(|carried| {
            let entered = carried.get(&self.id).and_then(|entered| entered.last());
            entered.map(|slots| slots.to_vec()).unwrap_or_default()
        });
        SCOPES.with_borrow(|scopes| {
            slots.extend(scopes.get(&self.id).into_iter().flatten().cloned())
        });
        CarriedErrorScopes {
            device: self.id,
            slots: slots.into(),
        }
    }

    /// The shader or the descriptor is wrong.
    /// The device's validation (`Device::set_validation`).
    #[cfg_attr(bloom_webgpu, allow(dead_code))]
    pub(crate) fn full(&self) -> bool {
        self.full.load(Relaxed)
    }

    /// One way: once `Full`, a device stays so, as memory freed early by `destroy` relies on its
    /// checks from then on (`life.rs`). Asked back, a validation error. Whether it is `Full` now.
    pub(crate) fn set_validation(&self, validation: Validation) -> bool {
        if validation == Validation::Full {
            self.full.store(true, Relaxed);
        } else if self.full() {
            self.invalid(
                "set_validation(Default): a device with Validation::Full stays so (destroyed objects \
                 freed early rely on its checks)"
                    .into(),
            );
        }
        self.full()
    }

    /// A validation error while commands are recorded. With `Validation::Full` it makes them
    /// invalid too: `invalid` keeps it, and the submit is refused (`refuse`), as WebGPU refuses
    /// an invalid command buffer. Otherwise the call that erred records nothing, and the rest is
    /// submitted.
    #[cfg_attr(bloom_webgpu, allow(dead_code))]
    pub(crate) fn recording(&self, invalid: &mut Invalid, description: String) {
        if self.full() {
            invalid.set(&description);
        }
        self.invalid(description);
    }

    /// A command names `life`, a buffer or texture (`what` says which, for the message). With
    /// `Validation::Full` it is kept in `uses`, for the submit (`life.rs`), or, destroyed, is a
    /// recording error. Whether the command may be recorded: without `Full` always, as nothing is
    /// freed early then.
    #[cfg_attr(any(bloom_webgpu, bloom_d3d12, bloom_external), allow(dead_code))]
    pub(crate) fn uses(
        &self,
        invalid: &mut Invalid,
        uses: &mut crate::gpu::life::Uses,
        life: &crate::gpu::life::Life,
        what: impl FnOnce() -> String,
    ) -> bool {
        // Always: what stands for it may have another format or size, so a command that names it
        // could reach past its memory.
        if life.invalid() {
            self.recording(invalid, format!("{} {}", what(), life.why()));
            return false;
        }
        if !self.full() {
            return true;
        }
        if life.destroyed() {
            self.recording(invalid, format!("{} {}", what(), life.why()));
            return false;
        }
        uses.add(life);
        true
    }

    /// `set_pipeline` with a pipeline that failed to build, whose error was reported when it was
    /// made. With `Validation::Full`, a recording error: the command buffer is invalid, and the
    /// draws and dispatches recorded in it from then on are skipped, as none has a pipeline to run.
    /// Without it, a panic, as a draw then would have none.
    #[cfg_attr(any(bloom_webgpu, bloom_external), allow(dead_code))]
    pub(crate) fn unbuilt(&self, invalid: &mut Invalid) {
        if !self.full() {
            panic!("gpu: set_pipeline with a pipeline that failed to build");
        }
        let why =
            "set_pipeline: the pipeline failed to build (its error was reported when it was made)";
        self.recording(invalid, why.into());
    }

    /// A command that needs a feature the device was not asked for (`why` says which). With
    /// `Validation::Full`, a recording error: the command buffer is invalid and the command is
    /// skipped. Without it, a panic, as the command cannot be recorded.
    #[cfg_attr(any(bloom_webgpu, bloom_external), allow(dead_code))]
    pub(crate) fn lacks(&self, invalid: &mut Invalid, why: &str) {
        if !self.full() {
            panic!("gpu: {why}");
        }
        self.recording(invalid, why.into());
    }

    /// At a submit: whether one of the command buffers is invalid (`recording`). If so it is
    /// reported, and none of them may be submitted.
    #[cfg_attr(bloom_webgpu, allow(dead_code))]
    pub(crate) fn refuse<'a>(&self, buffers: impl IntoIterator<Item = &'a Invalid>) -> bool {
        let Some(why) = buffers.into_iter().find_map(|invalid| invalid.0.as_deref()) else {
            return false;
        };
        self.invalid(format!(
            "submit: a command buffer is invalid, so nothing is submitted (its first error: {why})"
        ));
        true
    }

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
        let mut error = Some(error);
        // This thread's own scopes first (pushed here, so innermost), then what it carries.
        let caught = SCOPES.with_borrow(|scopes| {
            let own = scopes.get(&self.id).into_iter().flatten().rev();
            own.into_iter().any(|slot| slot.catch(kind, &mut error))
        }) || CARRIED.with_borrow(|carried| {
            let entered = carried.get(&self.id).and_then(|entered| entered.last());
            let slots = entered.into_iter().flat_map(|slots| slots.iter().rev());
            slots.into_iter().any(|slot| slot.catch(kind, &mut error))
        });
        let uncaught = if caught { None } else { error };
        if let Some(error) = uncaught {
            // Not under the lock: the handler may make objects.
            let handler = lock(&self.handler).clone();
            match handler {
                Some(handler) => handler(error),
                None if self.full() => self.say(error),
                None => panic!("gpu: {error}"),
            }
        }
    }

    /// An uncaught error under `Full` with no handler: printed once, and the program goes on.
    fn say(&self, error: Error) {
        let line = error.to_string();
        let mut said = lock(&self.said);
        if said.len() > SAID || said.contains(&line) {
            return;
        }
        match said.len() == SAID {
            true => eprintln!("gpu: more uncaptured errors; no more are printed"),
            false => eprintln!("gpu: uncaptured error: {line}"),
        }
        said.insert(line);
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

/// Whether `size` bytes at `offset` lie within `whole`, without overflowing.
pub(crate) fn fits(offset: u64, size: u64, whole: u64) -> bool {
    offset.checked_add(size).is_some_and(|end| end <= whole)
}

/// Catches the first error of its kind on its device and thread, until it is popped or dropped.
#[derive(Debug)]
pub struct ErrorScope {
    device: u64,
    depth: usize,
}

impl ErrorScope {
    /// The first error it caught. Ready at once: a thread that carried it (`CarriedErrorScopes`)
    /// must have finished before, or its later errors go to an outer scope or the handler.
    pub fn pop(self) -> Ready<Option<Error>> {
        ready(SCOPES.with_borrow(|scopes| {
            let slot = scopes.get(&self.device)?.get(self.depth)?;
            slot.open.store(false, Relaxed);
            lock(&slot.first).take()
        }))
    }
}

/// Ends the scope, and any pushed on its device after it.
impl Drop for ErrorScope {
    fn drop(&mut self) {
        SCOPES.with_borrow_mut(|scopes| {
            if let Some(stack) = scopes.get_mut(&self.device) {
                for slot in stack.drain(self.depth.min(stack.len())..) {
                    slot.open.store(false, Relaxed);
                }
                if stack.is_empty() {
                    scopes.remove(&self.device);
                }
            }
        });
    }
}

/// The error scopes of one device at the place they were taken (`Device::carry_error_scopes`), to run
/// work for that place on another thread. Errors of that work, on that device, go to those scopes
/// as if they happened there; a scope the worker pushes itself catches first.
#[derive(Clone, Debug)]
pub struct CarriedErrorScopes {
    device: u64,
    slots: Arc<[Arc<Slot>]>,
}

impl CarriedErrorScopes {
    /// Runs `work` with these scopes carried into this thread.
    pub fn run<R>(&self, work: impl FnOnce() -> R) -> R {
        CARRIED.with_borrow_mut(|carried| {
            let entered = carried.entry(self.device).or_default();
            entered.push(self.slots.clone());
        });
        /// Leaves also when `work` panics.
        struct Leave(u64);
        impl Drop for Leave {
            fn drop(&mut self) {
                CARRIED.with_borrow_mut(|carried| {
                    if let Some(entered) = carried.get_mut(&self.0) {
                        entered.pop();
                        if entered.is_empty() {
                            carried.remove(&self.0);
                        }
                    }
                });
            }
        }
        let _leave = Leave(self.device);
        work()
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
    fn carried_scopes_catch_a_workers_errors_and_a_workers_own_scope_its_own() {
        let errors = Arc::new(DeviceErrors::default());
        let heard: Arc<Mutex<Vec<String>>> = Arc::default();
        let into = heard.clone();
        errors.on_uncaptured_error(Arc::new(move |error: Error| {
            into.lock().unwrap().push(error.to_string())
        }));
        let caller = errors.push_scope(ErrorFilter::Validation);
        let carried = errors.carry();
        let (worker, own) = (errors.clone(), errors.clone());
        std::thread::spawn(move || {
            carried.run(|| validation(&worker, "made for the caller"));
            // Its own scope, outside `run`: the caller's do not see it.
            let scope = own.push_scope(ErrorFilter::Validation);
            validation(&own, "the worker's own");
            let caught = pollster::block_on(scope.pop()).map(|e| e.to_string());
            assert_eq!(caught.as_deref(), Some("the worker's own"));
        })
        .join()
        .unwrap();
        assert_eq!(
            pollster::block_on(caller.pop())
                .map(|e| e.to_string())
                .as_deref(),
            Some("made for the caller")
        );
        assert!(heard.lock().unwrap().is_empty());
        // Popped: what is carried later catches nothing, and the handler hears it.
        let late = errors.carry();
        let worker = errors.clone();
        std::thread::spawn(move || late.run(|| validation(&worker, "after the pop")))
            .join()
            .unwrap();
        assert_eq!(*heard.lock().unwrap(), ["after the pop"]);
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
