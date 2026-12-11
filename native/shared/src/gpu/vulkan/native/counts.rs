//! How many objects live, for the tests that look for leaks. wgpu's own counters: without its
//! feature `counters` they are nothing, and this compiles to nothing.

use super::core::Core;
use super::Device;
use ::wgpu::wgt::{HalCounters, InternalCounter, InternalCounters};
use std::ops::Deref;
use std::sync::Arc;

pub type Counter = fn(&HalCounters) -> &InternalCounter;

impl Core {
    #[inline(always)]
    pub fn count(&self, of: Counter, by: isize) {
        of(&self.counters.hal).add(by);
    }
}

/// An object that is counted for as long as it lives.
pub struct Counted<T>(T, Arc<Core>, Counter);

impl<T> Counted<T> {
    pub fn new(core: &Arc<Core>, of: Counter, object: T) -> Self {
        core.count(of, 1);
        Self(object, core.clone(), of)
    }
}

impl<T> Deref for Counted<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> Drop for Counted<T> {
    fn drop(&mut self) {
        self.1.count(self.2, -1);
    }
}

impl Device {
    /// Objects made here and not freed. Layouts, modules and samplers are not counted.
    pub fn get_internal_counters(&self) -> InternalCounters {
        self.0.core.counters.clone()
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for Counted<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}
