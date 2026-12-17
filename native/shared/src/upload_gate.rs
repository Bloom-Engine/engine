//! A bound on the bytes that wait to go to the GPU.
//!
//! A write to a buffer or texture is copied to staging memory, which the queue holds until a
//! submission has taken it and the GPU is done. A game that loads a level writes all of its geometry
//! and textures before one frame is submitted, so without a bound every byte is in memory twice: a
//! level of 15 million vertices held 1.2 GB of staging beside its 1.2 GB of buffers.
//!
//! Whoever uploads a lot asks here first:
//! - `relieve`: past the limit, submit what waits and wait for the GPU to take it. For work that
//!   must be done now: an import, and a scene node that is shown.
//! - `full`: past the limit, leave the rest to the next frame. For work nobody sees yet: a warm node
//!   (`setSceneNodeWarm`).
//!
//! At any time no more than the limit and the one upload that crossed it is unsubmitted. The bytes
//! are the backend's own count (`gpu::uploaded_bytes`), so writes nobody asked for count too.

use crate::gpu;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const MIB: u64 = 1 << 20;

/// The limit in bytes. A device with little memory waits more often; 64 MiB is some tens of waits for
/// a large level.
static LIMIT: AtomicU64 = AtomicU64::new(
    if cfg!(any(
        target_os = "ios",
        target_os = "tvos",
        target_os = "visionos",
        target_os = "android"
    )) {
        64 * MIB
    } else {
        256 * MIB
    },
);
/// `uploaded()` at the last submission that took everything along.
static SUBMITTED: AtomicU64 = AtomicU64::new(0);
/// The most that ever waited, and how often `relieve` waited.
static HIGHEST: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);

fn uploaded() -> u64 {
    gpu::uploaded_bytes().iter().sum()
}

/// Bytes written since the last submission.
fn waiting() -> u64 {
    let waiting = uploaded().saturating_sub(SUBMITTED.load(Relaxed));
    HIGHEST.fetch_max(waiting, Relaxed);
    waiting
}

/// Whether the limit is reached: uploads that can wait go to the next frame.
pub fn full() -> bool {
    waiting() >= LIMIT.load(Relaxed)
}

/// Once the limit is reached, submit the writes and wait until the GPU has taken them. The web can't
/// wait; there the writes are submitted, and the browser frees their memory when it can.
pub fn relieve(device: &gpu::Device, queue: &gpu::Queue) {
    crate::app_services::memory_figures::sample();
    if !full() {
        return;
    }
    let before = uploaded();
    let _submission = queue.submit(std::iter::empty());
    #[cfg(not(target_arch = "wasm32"))]
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: Some(_submission),
        timeout: None,
    });
    #[cfg(target_arch = "wasm32")]
    let _ = device.poll(gpu::PollType::Poll);
    SUBMITTED.store(before, Relaxed);
    WAITS.fetch_add(1, Relaxed);
}

/// The frame was submitted, and with it every write so far.
pub(crate) fn frame_submitted() {
    crate::app_services::memory_figures::sample();
    waiting();
    SUBMITTED.store(uploaded(), Relaxed);
}

/// The limit in bytes, at least 1.
pub fn set_limit(bytes: u64) {
    LIMIT.store(bytes.max(1), Relaxed);
}

/// The most bytes that waited at once since the last call, and the waits for the GPU since then.
pub fn take_highest() -> (u64, u64) {
    (HIGHEST.swap(0, Relaxed), WAITS.swap(0, Relaxed))
}
