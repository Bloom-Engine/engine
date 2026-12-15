//! The device and its queue: submitting, waiting, and freeing what is done.
//!
//! What is written to a buffer or a texture goes ahead of the commands submitted next, as with
//! wgpu: writes are recorded into commands of their own, which a submission puts first
//! (`uploads.rs`).

use super::core::{lock, Core, Dropped};
use super::recorder::{Pool, Recorded, Recorder};
use super::uploads::{Staging, Zero};
use crate::gpu::AdapterInfo;
use crate::gpu::PollType;
use crate::gpu::{Features, Limits};
use ash::vk;
use std::collections::VecDeque;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct Device(pub(super) Arc<Shared>);

/// The same thing as its device: there is one queue.
#[derive(Clone, Debug)]
pub struct Queue(pub(super) Arc<Shared>);

pub struct Shared {
    pub core: Arc<Core>,
    pub features: Features,
    pub limits: Limits,
    pub info: AdapterInfo,
    pub samplers: Mutex<Vec<(super::objects::SamplerKey, super::objects::Sampler)>>,
    /// The layout of a group a pipeline layout leaves out.
    empty: std::sync::OnceLock<Empty>,
    state: Mutex<State>,
    /// Its error scopes, its handler and its loss (`gpu/device_errors.rs`).
    pub(crate) errors: crate::gpu::device_errors::DeviceErrors,
}

pub type Callback = Box<dyn FnOnce() + Send>;
type Empty = super::core::Kept<Arc<crate::gpu::vulkan::group::GroupLayout>>;

/// Guarded by one lock, so writes go out in the order of the submissions.
#[derive(Default)]
pub struct State {
    /// What `Queue::write_buffer` and `write_texture` recorded since the last submission.
    pub writes: Option<Recorder>,
    pub zeros: Vec<Zero>,
    pub staging: Staging,
    pools: Vec<Pool>,
    fences: Vec<vk::Fence>,
    last: u64,
    running: VecDeque<Submission>,
    /// To be called by the next poll: nothing was running.
    ready: Vec<Callback>,
}

/// Freed when its commands are done, in the order of submission.
struct Submission {
    index: u64,
    fence: vk::Fence,
    pools: Vec<Pool>,
    dropped: Dropped,
    staging: Vec<super::uploads::Block>,
    callbacks: Vec<Callback>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SubmissionIndex(u64);

/// Counts its encoder as open until it is dropped.
#[derive(Debug)]
pub struct Open(Arc<Core>);

impl Open {
    pub fn new(core: &Arc<Core>) -> Self {
        core.open.fetch_add(1, SeqCst);
        Self(core.clone())
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        self.0.open.fetch_sub(1, SeqCst);
    }
}

impl std::fmt::Debug for Shared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.info.name)
    }
}

impl State {
    /// A pool for a new recorder: one the GPU is done with, or a new one.
    pub fn pool(&mut self, core: &Core) -> Pool {
        self.pools.pop().unwrap_or_else(|| Pool::new(core))
    }

    /// The recorder of the writes since the last submission.
    pub fn writes(&mut self, core: &Arc<Core>) -> &mut Recorder {
        if self.writes.is_none() {
            let pool = self.pool(core);
            self.writes = Some(Recorder::new(core, pool));
        }
        self.writes.as_mut().expect("made above")
    }
}

impl Shared {
    pub fn new(core: Arc<Core>, features: Features, limits: Limits, info: AdapterInfo) -> Self {
        Self {
            core,
            features,
            limits,
            info,
            samplers: Default::default(),
            empty: Default::default(),
            state: Default::default(),
            errors: Default::default(),
        }
    }

    pub fn empty(&self, make: impl FnOnce() -> Empty) -> &Empty {
        self.empty.get_or_init(make)
    }

    pub fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// A recorder for an encoder.
    pub fn recorder(&self) -> Recorder {
        let pool = self.state().pool(&self.core);
        Recorder::new(&self.core, pool)
    }

    /// An encoder that was dropped without being submitted: its pool is free again.
    pub fn unused(&self, recorded: Recorded) {
        let mut pool = recorded.pool;
        pool.reset(&self.core.raw);
        self.state().pools.push(pool);
    }

    /// Submits the writes so far, then `recorded` in order. `opened` are the encoders'
    /// counts, given up once their commands are with the queue.
    pub fn submit(&self, recorded: Vec<Recorded>, opened: Vec<Open>) -> SubmissionIndex {
        self.submit_signalling(recorded, opened, None)
    }

    /// As `submit`; `signal` is a semaphore the commands signal when they are done, for the
    /// presentation that waits for them.
    pub fn submit_signalling(
        &self,
        recorded: Vec<Recorded>,
        opened: Vec<Open>,
        signal: Option<vk::Semaphore>,
    ) -> SubmissionIndex {
        let core = &self.core;
        let mut state = self.state();
        // Lost or destroyed: nothing more runs (WebGPU's submit to a destroyed device does
        // nothing). Looked at under the state's lock, where `destroy` marks it.
        if self.errors.is_lost() {
            let last = state.last;
            drop(state);
            drop(opened);
            for recorded in recorded {
                self.unused(recorded);
            }
            return SubmissionIndex(last);
        }
        state.zero_all(self);
        let mut all = Vec::with_capacity(recorded.len() + 1);
        all.extend(state.writes.take().map(Recorder::finish));
        all.extend(recorded);
        let mut commands = Vec::new();
        for recorded in &mut all {
            recorded.prelude(core, &mut commands);
        }
        let fence = state.fences.pop().unwrap_or_else(|| {
            let info = vk::FenceCreateInfo::default();
            unsafe { core.raw.create_fence(&info, None) }.expect("gpu: a fence")
        });
        let signals: Vec<_> = signal.into_iter().collect();
        let info = [vk::SubmitInfo::default()
            .command_buffers(&commands)
            .signal_semaphores(&signals)];
        let submitted = unsafe {
            let queue = lock(&core.queue);
            core.raw.queue_submit(*queue, &info, fence)
        };
        match submitted {
            Ok(()) => {}
            // Its fence never signals: `done` counts every submission done once the device is lost.
            Err(vk::Result::ERROR_DEVICE_LOST) => self.lost_at("vkQueueSubmit"),
            Err(error) => panic!("gpu: commands submitted: {error:?}"),
        }
        drop(opened);
        // What is dropped after `take` waits for the next submission. An encoder that names
        // something already dropped is open by now.
        let mut dropped = core.take();
        if core.open.load(SeqCst) != 0 {
            core.put_back(std::mem::take(&mut dropped));
        }
        state.last += 1;
        let index = state.last;
        let staging = state.staging.submitted();
        state.running.push_back(Submission {
            index,
            fence,
            pools: all.into_iter().map(|recorded| recorded.pool).collect(),
            dropped,
            staging,
            callbacks: Vec::new(),
        });
        drop(state);
        self.collect();
        SubmissionIndex(index)
    }

    fn done(&self, submission: &Submission) -> bool {
        if self.errors.is_lost() {
            return true;
        }
        match unsafe { self.core.raw.get_fence_status(submission.fence) } {
            Ok(signalled) => signalled,
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.lost_at("vkGetFenceStatus");
                true
            }
            Err(_) => true,
        }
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
        // The fences themselves: `wait` and `done` count all as done once the device is lost.
        let fences: Vec<_> = self.state().running.iter().map(|s| s.fence).collect();
        if !fences.is_empty() {
            // Lost on the way: nothing more runs either.
            let _ = unsafe { self.core.raw.wait_for_fences(&fences, true, u64::MAX) };
        }
        let (writes, zeros) = {
            let mut state = self.state();
            (state.writes.take(), std::mem::take(&mut state.zeros))
        };
        drop(zeros);
        if let Some(writes) = writes {
            self.unused(writes.finish());
        }
        // Frees the finished submissions' pools and staging and the dropped list, calls who
        // waited, and tells the callback.
        self.collect();
    }

    /// Vulkan said `ERROR_DEVICE_LOST` to `call` (`gpu/device_errors.rs`). The callback hears it at
    /// the end of the next `collect`, or at once from the surface.
    pub(crate) fn lost_at(&self, call: &str) {
        let message = format!("{call} answered VK_ERROR_DEVICE_LOST");
        self.errors
            .lost(crate::gpu::DeviceLostReason::Unknown, message);
    }

    /// Frees what finished submissions held and calls who waited for them. Returns whether
    /// nothing is running any more.
    pub fn collect(&self) -> bool {
        let core = &self.core;
        let mut done = Vec::new();
        let unused;
        let (ready, idle) = {
            let mut state = self.state();
            while state.running.front().is_some_and(|s| self.done(s)) {
                let mut submission = state.running.pop_front().expect("looked at above");
                state.staging.returned(&mut submission.staging);
                for mut pool in submission.pools.drain(..) {
                    pool.reset(&core.raw);
                    state.pools.push(pool);
                }
                unsafe { core.raw.reset_fences(&[submission.fence]) }.expect("gpu: a fence reset");
                state.fences.push(submission.fence);
                done.push(submission);
            }
            let idle = state.running.is_empty();
            unused = self.unused_now(&state);
            (std::mem::take(&mut state.ready), idle)
        };
        // Without the lock: callbacks may submit, and an object may hold others of the list.
        for callback in ready
            .into_iter()
            .chain(done.iter_mut().flat_map(|s| s.callbacks.drain(..)))
        {
            callback();
        }
        drop((done, unused));
        // What those held lands on the list in turn (a bind group's views, their textures):
        // with nothing running and nothing recorded, free that too, until nothing new lands, as
        // `Core::close` does. Freed one level a poll, a dropped renderer's textures outlived it.
        if idle {
            loop {
                let more = self.unused_now(&self.state());
                if more.is_empty() {
                    break;
                }
                drop(more);
            }
        }
        // Without a lock: the callback may use the device.
        self.errors.tell();
        idle
    }

    /// What was dropped, if the GPU is idle and no encoder is open: it need not wait for a
    /// submission.
    fn unused_now(&self, state: &State) -> Dropped {
        if !state.running.is_empty() || state.writes.is_some() {
            return Dropped::new();
        }
        let dropped = self.core.take();
        if self.core.open.load(SeqCst) == 0 {
            return dropped;
        }
        self.core.put_back(dropped);
        Dropped::new()
    }

    /// Frees what it can without calling anyone.
    pub fn sweep(&self) {
        let unused = self.unused_now(&self.state());
        // Not under the lock.
        drop(unused);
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
        let fences: Vec<_> = {
            let state = self.state();
            let until = index.unwrap_or(state.last);
            let submissions = state.running.iter().take_while(|s| s.index <= until);
            submissions.map(|s| s.fence).collect()
        };
        if fences.is_empty() {
            return true;
        }
        if self.errors.is_lost() {
            return true;
        }
        let nanoseconds = timeout.map_or(u64::MAX, |t| t.as_nanos().min(u64::MAX as u128) as u64);
        match unsafe { self.core.raw.wait_for_fences(&fences, true, nanoseconds) } {
            Ok(()) => true,
            // Nothing more will finish: no wait is left.
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.lost_at("vkWaitForFences");
                true
            }
            Err(_) => false,
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let core = self.core.clone();
        // Writes nobody submitted are not needed any more; what was submitted is waited for.
        let writes = self.state().writes.take();
        if let Some(writes) = writes {
            self.unused(writes.finish());
        }
        self.state().zeros.clear();
        self.wait(None, None);
        self.collect();
        lock(&self.samplers).clear();
        self.empty.take();
        let mut state = self.state();
        state.staging.destroy();
        for pool in state.pools.drain(..) {
            pool.destroy(&core.raw);
        }
        for fence in state.fences.drain(..) {
            unsafe { core.raw.destroy_fence(fence, None) };
        }
        drop(state);
        core.close();
    }
}

impl Shared {
    /// Waits for everything submitted and frees what it held: before a swapchain goes.
    pub fn settle(&self) {
        if self.state().writes.is_some() {
            self.submit(Vec::new(), Vec::new());
        }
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
                if submission_index.is_none() && self.0.state().writes.is_some() {
                    self.0.submit(Vec::new(), Vec::new());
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
        let (mut recorded, mut open) = (Vec::with_capacity(1), Vec::new());
        for commands in commands {
            let (commands, opened) = commands.into_parts();
            recorded.push(commands);
            open.push(opened);
        }
        // One names what was destroyed since it was recorded (`life.rs`): invalid too.
        if self.0.errors.full() {
            for recorded in recorded.iter_mut().filter(|r| r.uses.destroyed()) {
                let why = "it names a buffer or texture destroyed since it was recorded";
                recorded.invalid.set(why);
            }
        }
        // One is invalid (`Validation::Full`): none goes, as in WebGPU; the writes so far do.
        if self
            .0
            .errors
            .refuse(recorded.iter().map(|r: &Recorded| &r.invalid))
        {
            for recorded in recorded {
                self.0.unused(recorded);
            }
            return self.0.submit(Vec::new(), open);
        }
        self.0.submit(recorded, open)
    }

    pub fn on_submitted_work_done(&self, callback: impl FnOnce() + Send + 'static) {
        self.0.when_done(Box::new(callback));
    }

    /// Nanoseconds per tick of a timestamp.
    pub fn get_timestamp_period(&self) -> f32 {
        let core = &self.0.core;
        let properties = unsafe {
            core.loaded
                .raw
                .get_physical_device_properties(core.physical)
        };
        properties.limits.timestamp_period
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
