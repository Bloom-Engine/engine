//! Lifetimes: what the CPU drops, the GPU may still read. A dropped object goes
//! on its device's list and is freed when the commands that can name it are
//! done, so recording never counts references.

use std::any::Any;
use std::ops::Deref;
use std::sync::{Arc, Mutex};

pub type Dropped = Vec<Box<dyn Any + Send + Sync>>;

/// What was dropped and not yet given to a submission.
#[derive(Default)]
pub struct List(Mutex<Dropped>);

impl List {
    pub fn take(&self) -> Dropped {
        std::mem::take(&mut *self.lock())
    }

    /// Dropped as a dropped object is: after the work submitted so far is done, while no encoder
    /// is open (`life.rs`).
    pub fn push(&self, object: Box<dyn Any + Send + Sync>) {
        self.lock().push(object);
    }

    /// For objects that still may be named by commands not submitted.
    pub fn put_back(&self, dropped: Dropped) {
        self.lock().extend(dropped);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Dropped> {
        self.0.lock().unwrap_or_else(|broken| broken.into_inner())
    }
}

impl std::fmt::Debug for List {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("List")
    }
}

/// A shared object, put on the list when the last clone is dropped. Until it is
/// freed from there it stays at one address.
#[derive(Debug)]
pub struct Kept<T: Send + Sync + 'static>(Arc<Held<T>>);

#[derive(Debug)]
struct Held<T: Send + Sync + 'static> {
    value: Option<Box<T>>,
    list: Arc<List>,
    /// Dropped when the value is freed.
    with: Dropped,
}

impl<T: Send + Sync> Kept<T> {
    pub fn new(list: &Arc<List>, value: T) -> Self {
        Self::with(list, value, Vec::new())
    }

    /// `with` is dropped when the value is freed.
    pub fn with(list: &Arc<List>, value: T, with: Dropped) -> Self {
        Self(Arc::new(Held {
            value: Some(Box::new(value)),
            list: list.clone(),
            with,
        }))
    }

    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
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
        self.0.value.as_deref().expect("only empty while dropped")
    }
}

impl<T: Send + Sync> Drop for Held<T> {
    fn drop(&mut self) {
        let mut list = self.list.lock();
        if let Some(value) = self.value.take() {
            list.push(value);
        }
        list.append(&mut self.with);
    }
}
