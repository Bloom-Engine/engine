//! Errors of creating objects: caught by a scope of the thread, or the end.

use super::Device;
use crate::gpu::Error;
use crate::gpu::ErrorFilter;
use crate::gpu::UncapturedErrorHandler;
use std::cell::RefCell;
use std::future::{ready, Ready};
use std::sync::{Arc, Mutex};

/// Told of an error no scope caught, in place of the end. One for the process: the engine
/// has one device.
static UNCAUGHT: Mutex<Option<Arc<dyn UncapturedErrorHandler>>> = Mutex::new(None);

thread_local! {
    static SCOPES: RefCell<Vec<(ErrorFilter, Option<Error>)>> = const { RefCell::new(Vec::new()) };
}

/// Catches the first error of its kind until it is popped or dropped.
#[derive(Debug)]
pub struct ErrorScope(usize);

impl ErrorScope {
    pub fn pop(self) -> Ready<Option<Error>> {
        ready(SCOPES.with_borrow_mut(|scopes| scopes.get_mut(self.0).and_then(|s| s.1.take())))
    }
}

impl Drop for ErrorScope {
    fn drop(&mut self) {
        SCOPES.with_borrow_mut(|scopes| scopes.truncate(self.0));
    }
}

impl Device {
    pub fn on_uncaptured_error(&self, handler: Arc<dyn UncapturedErrorHandler>) {
        *super::core::lock(&UNCAUGHT) = Some(handler);
    }

    pub fn push_error_scope(&self, filter: ErrorFilter) -> ErrorScope {
        SCOPES.with_borrow_mut(|scopes| {
            scopes.push((filter, None));
            ErrorScope(scopes.len() - 1)
        })
    }
}

/// The shader or the descriptor is wrong.
pub fn invalid(description: String) {
    report(
        ErrorFilter::Validation,
        Error::Validation {
            source: description.clone().into(),
            description,
        },
    );
}

/// Vulkan failed, and another attempt may not.
pub fn failed(description: String) {
    report(
        ErrorFilter::Internal,
        Error::Internal {
            source: description.clone().into(),
            description,
        },
    );
}

fn report(kind: ErrorFilter, error: Error) {
    let uncaught = SCOPES.with_borrow_mut(|scopes| {
        match scopes.iter_mut().rev().find(|(filter, _)| *filter == kind) {
            Some((_, first)) => {
                first.get_or_insert(error);
                None
            }
            None => Some(error),
        }
    });
    if let Some(error) = uncaught {
        // Not under the lock: the handler may make objects.
        let handler = super::core::lock(&UNCAUGHT).clone();
        match handler {
            Some(handler) => handler(error),
            None => panic!("gpu: {error}"),
        }
    }
}
