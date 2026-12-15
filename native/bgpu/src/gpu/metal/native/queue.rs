//! The device and its queue: submitting, waiting, and freeing what is done.
//!
//! What is written to a buffer or a texture goes ahead of the commands submitted
//! next, as with wgpu: writes are recorded into commands of their own, which a
//! submission commits first (`uploads.rs`).

use super::fresh::{FirstUses, Zero};
use super::uploads::{Staging, Uploads};
use crate::gpu::metal::{self, Dropped, List};
use crate::gpu::PollType;
use crate::gpu::{Features, Limits};
use objc2_metal::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct Device(pub(super) Arc<Shared>);

/// The same thing as its device: there is one queue.
#[derive(Clone, Debug)]
pub struct Queue(pub(super) Arc<Shared>);

pub struct Shared {
    pub raw: metal::Device,
    pub commands: metal::Queue,
    pub features: Features,
    pub limits: Limits,
    /// Dropped, and not yet given to a submission.
    pub list: Arc<List>,
    pub counters: Arc<crate::gpu::InternalCounters>,
    pub zeros: metal::Buffer,
    pub samplers: Mutex<Vec<(super::objects::SamplerKey, metal::Sampler)>>,
    /// Scratch and instance buffers of acceleration-structure builds, kept between builds.
    pub builds: Arc<super::rays::BuildMemory>,
    /// Encoders and command buffers not submitted. They may name what is on the list.
    open: AtomicUsize,
    state: Mutex<State>,
    /// Its error scopes, its handler and its loss (`gpu/device_errors.rs`).
    pub(crate) errors: crate::gpu::device_errors::DeviceErrors,
}

pub type Callback = Box<dyn FnOnce() + Send>;

/// Guarded by one lock, so writes are committed in the order of the submissions.
#[derive(Default)]
pub struct State {
    pub uploads: Option<Uploads>,
    pub zeros: Vec<Zero>,
    /// Bytes of new memory since unused memory was last looked for.
    pub made: usize,
    pub staging: Staging,
    last: u64,
    running: VecDeque<Submission>,
    /// To be called by the next poll: nothing was running.
    ready: Vec<Callback>,
}

impl std::fmt::Debug for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "State(submission {})", self.last)
    }
}

/// Freed when its commands are done, in the order of submission.
struct Submission {
    index: u64,
    commands: Vec<metal::CommandBuffer>,
    /// Kept only to be freed with the submission.
    _dropped: Dropped,
    staging: Vec<metal::Buffer>,
    callbacks: Vec<Callback>,
}

impl Submission {
    fn done(&self) -> bool {
        let done = |c: &metal::CommandBuffer| c.status().0 >= MTLCommandBufferStatus::Completed.0;
        self.commands.iter().all(done)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SubmissionIndex(u64);

/// Counts its encoder as open until it is dropped.
#[derive(Debug)]
pub struct Open(pub Arc<Shared>);

impl Open {
    pub fn new(shared: &Arc<Shared>) -> Self {
        shared.open.fetch_add(1, SeqCst);
        Self(shared.clone())
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        self.0.open.fetch_sub(1, SeqCst);
    }
}

impl std::fmt::Debug for Shared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.raw.name())
    }
}

impl Shared {
    pub fn new(raw: metal::Device, features: Features, limits: Limits) -> Self {
        // wgpu's number. Metal's own is 64, which a loading screen can reach.
        let commands = raw.newCommandQueueWithMaxCommandBufferCount(2048);
        let zeros =
            raw.newBufferWithLength_options(metal::ZEROS, MTLResourceOptions::StorageModeShared);
        let zeros = metal::Buffer::from(zeros.expect("gpu: memory for zeros"));
        unsafe { std::ptr::write_bytes(zeros.contents().as_ptr().cast::<u8>(), 0, metal::ZEROS) };
        Self {
            commands: commands.expect("gpu: a command queue").into(),
            raw,
            features,
            limits,
            list: Default::default(),
            counters: Default::default(),
            zeros,
            samplers: Default::default(),
            builds: Default::default(),
            open: AtomicUsize::new(0),
            state: Default::default(),
            errors: Default::default(),
        }
    }

    pub fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Commands for writes. These count what they name, so it can be dropped at any time.
    pub fn new_writes(&self) -> metal::CommandBuffer {
        objc2::rc::autoreleasepool(|_| {
            let commands = self
                .commands
                .commandBuffer()
                .expect("gpu: a command buffer");
            commands.setLabel(Some(objc2_foundation::ns_string!("writes")));
            commands.into()
        })
    }

    /// New commands. Metal does not count the objects in them: the list keeps those.
    pub fn new_commands(&self, label: Option<&str>) -> metal::CommandBuffer {
        objc2::rc::autoreleasepool(|_| {
            let commands = self.commands.commandBufferWithUnretainedReferences();
            let commands = commands.expect("gpu: a command buffer");
            if let Some(label) = label {
                commands.setLabel(Some(&objc2_foundation::NSString::from_str(label)));
            }
            commands.into()
        })
    }

    /// Commits the writes so far, then `commands`, which are the first to use `fresh`. `kept` is freed when they are done.
    pub fn submit(
        &self,
        commands: impl IntoIterator<Item = metal::CommandBuffer>,
        fresh: impl IntoIterator<Item = FirstUses>,
        kept: Dropped,
        opened: Vec<Open>,
    ) -> SubmissionIndex {
        let mut state = self.state();
        // Lost or destroyed: nothing more runs (WebGPU's submit to a destroyed device does
        // nothing), looked at under the state's lock, where `destroy` marks it. Not committed,
        // the command buffers go; what they kept goes with them.
        if self.errors.is_lost() {
            let last = state.last;
            drop(state);
            drop((opened, kept));
            drop(commands.into_iter().collect::<Vec<_>>());
            drop(fresh.into_iter().collect::<Vec<_>>());
            return SubmissionIndex(last);
        }
        let mut list = Vec::with_capacity(2);
        state.zero_buffers(self);
        for uses in fresh {
            state.settle(self, uses);
        }
        if let Some(uploads) = state.uploads.take() {
            list.push(uploads.finish());
        }
        list.extend(commands);
        for commands in &list {
            commands.commit();
        }
        drop(opened);
        // What is dropped after `take` waits for the next submission. An encoder that
        // names something already dropped is open by now.
        let mut dropped = self.list.take();
        if self.open.load(SeqCst) != 0 {
            self.list.put_back(std::mem::take(&mut dropped));
        }
        dropped.extend(kept);
        state.last += 1;
        let index = state.last;
        let staging = state.staging.submitted();
        state.running.push_back(Submission {
            index,
            commands: list,
            _dropped: dropped,
            staging,
            callbacks: Vec::new(),
        });
        drop(state);
        self.collect();
        SubmissionIndex(index)
    }

    /// `Device::destroy`: the work submitted so far finishes, then the device is lost with
    /// `Destroyed`, what it held for that work is freed, and the callback hears it. Once; a
    /// device lost before stays lost as it was.
    pub fn destroy(&self) {
        // Marked under the state's lock, where `submit` looks: a submission is in `running` by
        // now, or it sees the mark and does nothing. None comes after the wait below.
        {
            let state = self.state();
            if self.errors.is_lost() {
                return;
            }
            let why = "the device was destroyed (Device::destroy)".to_string();
            self.errors
                .lost(crate::gpu::DeviceLostReason::Destroyed, why);
            drop(state);
        }
        self.wait(None, None);
        // Uploads nobody submitted: ended, so their encoder is, and not committed. Zeroings
        // nothing will run go too.
        let (uploads, zeros) = {
            let mut state = self.state();
            (state.uploads.take(), std::mem::take(&mut state.zeros))
        };
        drop(zeros);
        drop(uploads.map(|uploads| uploads.finish()));
        // Frees the finished submissions' staging and the dropped list, calls who waited, and
        // tells the callback.
        self.collect();
    }

    /// Frees what finished submissions held and calls who waited for them. Returns
    /// whether nothing is running any more.
    pub fn collect(&self) -> bool {
        let mut done = Vec::new();
        let unused;
        let (ready, idle) = {
            let mut state = self.state();
            while state.running.front().is_some_and(Submission::done) {
                let mut submission = state.running.pop_front().expect("looked at above");
                state.staging.returned(&mut submission.staging);
                done.push(submission);
            }
            let idle = state.running.is_empty();
            unused = self.unused(&state);
            (std::mem::take(&mut state.ready), idle)
        };
        for submission in &done {
            for commands in &submission.commands {
                if let Some(error) = commands.error() {
                    let code = error.code();
                    // Also what iOS says when an app draws in the background.
                    let error = error.localizedDescription();
                    crate::ffi::log_error(&format!("bloom: the GPU stopped a command: {error}"));
                    // Only these two mean the device is gone (`gpu/device_errors.rs`); a command
                    // refused in the background, or one that timed out, leaves it usable.
                    let gone = [
                        MTLCommandBufferError::DeviceRemoved,
                        MTLCommandBufferError::AccessRevoked,
                    ];
                    if gone.iter().any(|gone| gone.0 as isize == code) {
                        let message = format!("a command buffer failed: {error}");
                        self.errors
                            .lost(crate::gpu::DeviceLostReason::Unknown, message);
                    }
                }
            }
        }
        // Without the lock: callbacks may submit, and an object may hold others of the list.
        for callback in ready
            .into_iter()
            .chain(done.iter_mut().flat_map(|s| s.callbacks.drain(..)))
        {
            callback();
        }
        drop((done, unused));
        // What those held lands on the list in turn (a scene's meshes, what a submission kept
        // last): free that too, until nothing new lands. Freed one level a poll, it outlived the
        // poll that freed its holder, and what landed after the device's last poll stayed.
        self.sweep();
        // Without a lock: the callback may use the device.
        self.errors.tell();
        idle
    }

    /// What was dropped, if no commands are running or open and no writes wait for the next
    /// submission. Writes count their objects, but not their memory: a destroyed buffer or texture
    /// on the list (`metal::Purge`) empties its memory when dropped, under a pending upload or
    /// zeroing into it. So the list waits for that submission, which takes it.
    fn unused(&self, state: &State) -> Dropped {
        if !state.running.iter().all(Submission::done) {
            return Dropped::new();
        }
        // Only under `Full`, the one validation that empties destroyed memory early: otherwise
        // the list waits for nothing, as a resize's old targets would live on with the new ones.
        if self.errors.full() && (state.uploads.is_some() || !state.zeros.is_empty()) {
            return Dropped::new();
        }
        let dropped = self.list.take();
        if self.open.load(SeqCst) == 0 {
            return dropped;
        }
        self.list.put_back(dropped);
        Dropped::new()
    }

    /// Frees what it can without calling anyone.
    /// Also what freeing that puts on the list, until nothing new lands.
    pub fn sweep(&self) {
        loop {
            let unused = self.unused(&self.state());
            if unused.is_empty() {
                return;
            }
            // Not under the lock.
            drop(unused);
        }
    }

    /// Calls `callback` in the first poll or submit after all that is submitted now is done.
    pub fn when_done(&self, callback: Callback) {
        let mut state = self.state();
        match state.running.back_mut() {
            Some(submission) => submission.callbacks.push(callback),
            None => state.ready.push(callback),
        }
    }

    /// False if `timeout` passed before.
    fn wait(&self, index: Option<u64>, timeout: Option<Duration>) -> bool {
        let commands: Vec<_> = {
            let state = self.state();
            let until = index.unwrap_or(state.last);
            let submissions = state.running.iter().take_while(|s| s.index <= until);
            submissions.flat_map(|s| s.commands.clone()).collect()
        };
        let start = Instant::now();
        for commands in commands {
            match timeout {
                None => commands.waitUntilCompleted(),
                Some(timeout) => {
                    while commands.status().0 < MTLCommandBufferStatus::Completed.0 {
                        if start.elapsed() >= timeout {
                            return false;
                        }
                        std::thread::sleep(Duration::from_micros(50));
                    }
                }
            }
        }
        true
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // Its commands do not count their objects, and those are freed after this.
        self.state().zeros.clear();
        self.state().uploads = None;
        self.wait(None, None);
        self.collect();
    }
}

impl Device {
    pub fn features(&self) -> Features {
        self.0.features
    }

    pub fn limits(&self) -> Limits {
        self.0.limits.clone()
    }

    pub fn poll(&self, until: PollType) -> Result<crate::gpu::PollStatus, crate::gpu::PollError> {
        use crate::gpu::{PollError, PollStatus};
        let waited = match until {
            PollType::Poll => false,
            PollType::Wait {
                submission_index,
                timeout,
            } => {
                // Writes nothing was submitted after hold what they write to.
                // Under `Full`, zeroing too, for the dropped list waits for it (`unused`).
                let pending = |state: &State| {
                    state.uploads.is_some() || self.0.errors.full() && !state.zeros.is_empty()
                };
                if submission_index.is_none() && pending(&self.0.state()) {
                    self.0.submit([], [], Dropped::new(), Vec::new());
                }
                if !self.0.wait(submission_index.map(|i| i.0), timeout) {
                    return Err(PollError::Timeout);
                }
                true
            }
        };
        Ok(match (self.0.collect(), waited) {
            (true, _) => PollStatus::QueueEmpty,
            (false, true) => PollStatus::WaitSucceeded,
            (false, false) => PollStatus::Poll,
        })
    }
}

impl Queue {
    pub fn submit(
        &self,
        commands: impl IntoIterator<Item = super::CommandBuffer>,
    ) -> SubmissionIndex {
        let (mut raw, mut kept, mut open) = (Vec::with_capacity(1), Vec::new(), Vec::new());
        let (mut fresh, mut invalid) = (Vec::new(), Vec::new());
        for commands in commands {
            raw.push(commands.raw);
            fresh.push(commands.fresh);
            kept.extend(commands.kept);
            open.push(commands.open);
            let mut invalid_now = commands.invalid;
            // It names what was destroyed since it was recorded (`life.rs`): invalid too.
            if self.0.errors.full() && commands.uses.destroyed() {
                invalid_now.set("it names a buffer or texture destroyed since it was recorded");
            }
            invalid.push(invalid_now);
        }
        // One is invalid (`Validation::Full`): none goes, as in WebGPU; the writes so far do.
        // Never committed, the command buffers and what was made for them alone just drop.
        if self.0.errors.refuse(&invalid) {
            return self.0.submit(Vec::new(), Vec::new(), Vec::new(), open);
        }
        self.0.submit(raw, fresh, kept, open)
    }

    pub fn on_submitted_work_done(&self, callback: impl FnOnce() + Send + 'static) {
        self.0.when_done(Box::new(callback));
    }

    /// Nanoseconds per tick of a timestamp.
    pub fn get_timestamp_period(&self) -> f32 {
        if self.0.raw.name().to_string().starts_with("Intel") {
            83.333
        } else {
            1.0
        }
    }
}

/// After the last submit of a frame.
#[inline(always)]
pub fn frame_ended(device: &Device, _queue: &Queue) {
    device.0.collect();
    #[cfg(feature = "frame-buffer-check")]
    crate::gpu::frame_buffer::check::frame_ended(device, _queue);
}

impl Device {
    /// Whether two handles are one device.
    pub fn same(&self, other: &Device) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::metal::Kept;

    fn device() -> Option<(Device, Queue)> {
        let instance = crate::gpu::Instance::new(crate::gpu::InstanceDescriptor {
            backends: crate::gpu::Backends::all(),
            ..crate::gpu::InstanceDescriptor::new_without_display_handle_from_env()
        });
        let adapter = pollster::block_on(
            instance.request_adapter(&crate::gpu::RequestAdapterOptions::default()),
        )
        .ok()?;
        pollster::block_on(adapter.request_device(&Default::default())).ok()
    }

    /// A macOS CI runner has a Metal device: there, finding none fails rather than passes.
    fn no_device() {
        assert!(
            std::env::var_os("CI").is_none() || !cfg!(target_os = "macos"),
            "PROVED NOTHING: no Metal device on a macOS CI runner"
        );
        eprintln!("PROVED NOTHING: no Metal device");
    }

    /// Three levels, as a scene holds its meshes: each is put on the list only when the one
    /// holding it is freed from there.
    fn nested(list: &Arc<List>) -> Kept<Kept<Kept<u32>>> {
        Kept::new(list, Kept::new(list, Kept::new(list, 7)))
    }

    fn left(list: &List) -> usize {
        let dropped = list.take();
        let n = dropped.len();
        list.put_back(dropped);
        n
    }

    #[test]
    fn a_dropped_object_and_all_it_held_are_freed_by_one_poll() {
        let Some((device, _queue)) = device() else {
            no_device();
            return;
        };
        drop(nested(&device.0.list));
        assert!(
            left(&device.0.list) >= 1,
            "the outer object waits on the list"
        );
        let wait = PollType::Wait {
            submission_index: None,
            timeout: None,
        };
        device.poll(wait).expect("poll");
        assert_eq!(
            left(&device.0.list),
            0,
            "what it held is freed by the same poll"
        );
    }

    #[test]
    fn a_dropped_device_leaves_nothing_on_its_list() {
        let Some((device, queue)) = device() else {
            no_device();
            return;
        };
        let list = device.0.list.clone();
        let shared = Arc::downgrade(&device.0);
        drop(nested(&list));
        drop((device, queue));
        assert!(shared.upgrade().is_none(), "the device was freed");
        assert_eq!(left(&list), 0, "nothing is left on the list");
        // A held object left there would hold the list itself: a cycle that is never freed.
        assert_eq!(Arc::strong_count(&list), 1, "only this test holds the list");
    }
}
