//! The device and its queue: submitting, waiting, and freeing what is done.
//!
//! What is written to a buffer or a texture goes ahead of the commands submitted next, as with
//! wgpu: writes are recorded into commands of their own, which a submission puts first
//! (`uploads.rs`). One fence counts the submissions.

use super::buffer::RawBuffer;
use super::core::{lock, must, Core, Dropped, Kept};
use super::recorder::{Pool, Recorded, Recorder};
use super::texture::RawTexture;
use super::uploads::{Staging, Zero};
use crate::gpu::AdapterInfo;
use crate::gpu::PollType;
use crate::gpu::{Features, Limits};
use std::collections::VecDeque;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;
use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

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
    state: Mutex<State>,
    /// Its error scopes, its handler and its loss (`gpu/device_errors.rs`).
    pub(crate) errors: crate::gpu::device_errors::DeviceErrors,
}

pub type Callback = Box<dyn FnOnce() + Send>;

#[derive(Default)]
pub struct State {
    /// What `Queue::write_buffer` and `write_texture` recorded since the last submission.
    pub writes: Option<Recorder>,
    /// What `writes` writes into, held with them: a buffer or texture dropped before they are
    /// submitted stays until the GPU is done with them.
    written: Vec<Written>,
    pub zeros: Vec<Zero>,
    pub staging: Staging,
    pools: Vec<Pool>,
    /// The fence's value of the last submission.
    last: u64,
    running: VecDeque<Submission>,
    ready: Vec<Callback>,
}

/// A buffer or texture the writes write into.
pub enum Written {
    Buffer(#[allow(dead_code)] Kept<RawBuffer>),
    Texture(#[allow(dead_code)] Kept<RawTexture>),
}

impl Written {
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Buffer(a), Self::Buffer(b)) => a.same(b),
            (Self::Texture(a), Self::Texture(b)) => a.same(b),
            _ => false,
        }
    }
}

struct Submission {
    index: u64,
    pools: Vec<Pool>,
    /// Held until the GPU is done with the submission, then dropped.
    #[allow(dead_code)]
    dropped: Dropped,
    #[allow(dead_code)]
    written: Vec<Written>,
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
    pub fn pool(&mut self, core: &Core) -> Pool {
        self.pools.pop().unwrap_or_else(|| Pool::new(core))
    }

    /// Holds what the writes write into until they are submitted, and then until the GPU is
    /// done with them.
    pub fn hold(&mut self, written: Written) {
        if !self.written.last().is_some_and(|last| last.same(&written)) {
            self.written.push(written);
        }
    }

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
            state: Default::default(),
            errors: Default::default(),
        }
    }

    pub fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    pub fn recorder(&self) -> Recorder {
        let pool = self.state().pool(&self.core);
        Recorder::new(&self.core, pool)
    }

    /// An encoder that was dropped without being submitted: its pool is free again.
    pub fn unused(&self, recorded: Recorded) {
        let mut pool = recorded.pool;
        pool.reset();
        self.state().pools.push(pool);
    }

    /// Submits the writes so far, then `recorded` in order.
    pub fn submit(&self, recorded: Vec<Recorded>, opened: Vec<Open>) -> SubmissionIndex {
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
        let mut lists = Vec::new();
        for recorded in &mut all {
            recorded.prelude(core, &mut lists);
        }
        state.last += 1;
        let index = state.last;
        {
            let queue = lock(&core.queue);
            if !lists.is_empty() {
                unsafe { queue.ExecuteCommandLists(&lists) };
            }
            must(
                unsafe { queue.Signal(&core.fence.0, index) },
                "a fence signalled",
            );
        }
        drop(opened);
        let mut dropped = core.take();
        if core.open.load(SeqCst) != 0 {
            core.put_back(std::mem::take(&mut dropped));
        }
        let staging = state.staging.submitted();
        let written = std::mem::take(&mut state.written);
        state.running.push_back(Submission {
            index,
            pools: all.into_iter().map(|recorded| recorded.pool).collect(),
            dropped,
            written,
            staging,
            callbacks: Vec::new(),
        });
        drop(state);
        self.collect();
        SubmissionIndex(index)
    }

    /// The fence's value: `u64::MAX` once the device is removed, which marks it lost.
    fn completed(&self) -> u64 {
        let completed = unsafe { self.core.fence.GetCompletedValue() };
        if completed == u64::MAX && !self.errors.is_lost() {
            self.removed("the queue's fence");
        }
        completed
    }

    /// Direct3D 12 removed the device, as `at` found (`gpu/device_errors.rs`). The callback hears it
    /// at the end of the next `collect`, or at once from the surface.
    pub(crate) fn removed(&self, at: &str) {
        let why = unsafe { self.core.raw.GetDeviceRemovedReason() };
        let message = format!("{at}: the device was removed ({why:?})");
        self.errors
            .lost(crate::gpu::DeviceLostReason::Unknown, message);
    }

    /// Frees what finished submissions held and calls who waited for them. Returns whether
    /// nothing is running any more.
    pub fn collect(&self) -> bool {
        let unused;
        let (ready, mut done, idle) = {
            let mut state = self.state();
            let done = self.finished(&mut state);
            let idle = state.running.is_empty();
            unused = self.unused_now(&state);
            (std::mem::take(&mut state.ready), done, idle)
        };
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

    /// Takes the submissions the GPU is done with off the running ones, their pools and
    /// staging given back.
    fn finished(&self, state: &mut State) -> Vec<Submission> {
        let completed = self.completed();
        // The device is lost: nothing will finish. What waits is let go.
        let lost = completed == u64::MAX;
        let mut done = Vec::new();
        while state
            .running
            .front()
            .is_some_and(|s| lost || s.index <= completed)
        {
            let mut submission = state.running.pop_front().expect("looked at above");
            state.staging.returned(&mut submission.staging);
            for mut pool in submission.pools.drain(..) {
                if !lost {
                    pool.reset();
                    state.pools.push(pool);
                }
            }
            done.push(submission);
        }
        done
    }

    /// What was dropped, if nothing can use it: no submission runs, no encoder is open. The
    /// writes not yet submitted hold what they write into (`State::written`).
    fn unused_now(&self, state: &State) -> Dropped {
        if !state.running.is_empty() {
            return Dropped::new();
        }
        let dropped = self.core.take();
        if self.core.open.load(SeqCst) == 0 {
            return dropped;
        }
        self.core.put_back(dropped);
        Dropped::new()
    }

    /// Frees what was dropped if nothing can use it: called before memory is taken, so that
    /// what a caller replaces before its first submission (targets of a new size, say) is not
    /// held as well as its replacement.
    ///
    /// Submissions the GPU is done with are retired too; their callbacks wait for the next
    /// `collect`, as they would have.
    pub fn sweep(&self) {
        if !self.core.has_dropped() {
            return;
        }
        let (done, unused) = {
            let mut state = self.state();
            let mut done = self.finished(&mut state);
            let callbacks = done.iter_mut().flat_map(|s| s.callbacks.drain(..));
            let callbacks: Vec<Callback> = callbacks.collect();
            state.ready.extend(callbacks);
            let unused = self.unused_now(&state);
            (done, unused)
        };
        drop((done, unused));
    }

    pub fn when_done(&self, callback: Callback) {
        let mut state = self.state();
        match state.running.back_mut() {
            Some(submission) => submission.callbacks.push(callback),
            None => state.ready.push(callback),
        }
    }

    /// False if `timeout` passed before.
    fn wait(&self, index: Option<u64>, timeout: Option<Duration>) -> bool {
        let until = index.unwrap_or_else(|| self.state().last);
        if self.completed() >= until {
            return true;
        }
        let event = must(
            unsafe { CreateEventW(None, false, false, None) },
            "an event",
        );
        must(
            unsafe { self.core.fence.SetEventOnCompletion(until, event) },
            "a fence's event",
        );
        let milliseconds =
            timeout.map_or(INFINITE, |t| t.as_millis().min(INFINITE as u128 - 1) as u32);
        let waited = unsafe { WaitForSingleObject(event, milliseconds) };
        let _ = unsafe { CloseHandle(event) };
        waited == WAIT_OBJECT_0 || self.completed() >= until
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

    /// Waits for everything submitted and frees what it held: before a swap chain goes.
    pub fn settle(&self) {
        if self.state().writes.is_some() {
            self.submit(Vec::new(), Vec::new());
        }
        self.wait(None, None);
        self.collect();
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let core = self.core.clone();
        let writes = self.state().writes.take();
        if let Some(writes) = writes {
            self.unused(writes.finish());
        }
        self.state().written.clear();
        self.state().zeros.clear();
        self.wait(None, None);
        self.collect();
        lock(&self.samplers).clear();
        let mut state = self.state();
        state.staging.destroy();
        state.pools.clear();
        drop(state);
        core.close();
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
                // An index this queue did not give (another device's) would never be reached.
                if let Some(index) = &submission_index {
                    let last = self.0.state().last;
                    if index.0 > last {
                        return Err(PollError::WrongSubmissionIndex(index.0, last));
                    }
                }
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
            for recorded in recorded.iter_mut().filter(|r| r.lives.destroyed()) {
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
        let queue = lock(&self.0.core.queue);
        let frequency = unsafe { queue.GetTimestampFrequency() }.unwrap_or(1_000_000_000);
        (1e9 / frequency as f64) as f32
    }
}

/// After the last submit of a frame.
#[inline(always)]
pub fn frame_ended(device: &Device, _queue: &Queue) {
    device.0.collect();
}
