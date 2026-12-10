//! Lifetimes: what the CPU drops, the GPU may still read. A dropped object goes
//! on the list of its frame and is freed when that frame's commands are done,
//! so recording never counts references.

use super::CommandBuffer;
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus};
use std::any::Any;
use std::collections::VecDeque;
use std::ops::Deref;
use std::sync::{Arc, Mutex};

/// A shared object, freed as above when the last clone is dropped. Until then,
/// and until the frame of that drop is done, it stays at one address.
#[derive(Debug)]
pub struct Kept<T: Send + Sync + 'static>(Arc<Held<T>>);

#[derive(Debug)]
struct Held<T: Send + Sync + 'static>(Option<Box<T>>);

impl<T: Send + Sync> Kept<T> {
    pub fn new(value: T) -> Self {
        Self(Arc::new(Held(Some(Box::new(value)))))
    }
}

impl<T: Send + Sync> Clone for Kept<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T: Send + Sync> Deref for Kept<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        self.0 .0.as_deref().expect("only empty while dropped")
    }
}

impl<T: Send + Sync> Drop for Held<T> {
    fn drop(&mut self) {
        if let Some(value) = self.0.take() {
            list().dropped.push(value);
        }
    }
}

type Dropped = Vec<Box<dyn Any + Send + Sync>>;

#[derive(Default)]
struct List {
    dropped: Dropped,
    last: Option<CommandBuffer>,
    frames: VecDeque<(Option<CommandBuffer>, Dropped)>,
}

static LIST: Mutex<List> = Mutex::new(List {
    dropped: Vec::new(),
    last: None,
    frames: VecDeque::new(),
});

fn list() -> std::sync::MutexGuard<'static, List> {
    LIST.lock().unwrap_or_else(|broken| broken.into_inner())
}

/// The frame being recorded ends with `commands`, unless a later call says otherwise.
pub fn frame_uses(commands: CommandBuffer) {
    list().last = Some(commands);
}

pub fn frame_ended() {
    let mut done = Vec::new();
    {
        let mut list = list();
        let frame = (list.last.take(), std::mem::take(&mut list.dropped));
        list.frames.push_back(frame);
        while list.frames.front().is_some_and(|(commands, _)| {
            commands
                .as_ref()
                .is_none_or(|c| c.status().0 >= MTLCommandBufferStatus::Completed.0)
        }) {
            done.push(list.frames.pop_front());
        }
    }
    // Freed without the lock: an object may hold others of the list.
    drop(done);
}
