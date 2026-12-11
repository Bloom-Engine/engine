//! How many objects live, for the tests that look for leaks. wgpu's own counters:
//! without its feature `counters` they are nothing.

use super::queue::Shared;
use super::Device;
use crate::gpu::metal::Dropped;
use ::wgpu::wgt::{HalCounters, InternalCounter, InternalCounters};
use std::sync::Arc;

type Counter = fn(&HalCounters) -> &InternalCounter;

/// One object, until it is freed.
struct Token {
    counters: Arc<InternalCounters>,
    count: Counter,
    bytes: Option<(Counter, isize)>,
}

impl Drop for Token {
    fn drop(&mut self) {
        (self.count)(&self.counters.hal).sub(1);
        if let Some((of, bytes)) = self.bytes {
            of(&self.counters.hal).sub(bytes);
        }
    }
}

impl Shared {
    /// For `Kept::with`: one more of `count`, and `bytes` of memory, until the object is freed.
    pub fn count(&self, count: Counter, bytes: Option<(Counter, usize)>) -> Dropped {
        if size_of::<InternalCounter>() == 0 {
            return Vec::new();
        }
        let bytes = bytes.map(|(of, bytes)| (of, bytes as isize));
        count(&self.counters.hal).add(1);
        if let Some((of, bytes)) = bytes {
            of(&self.counters.hal).add(bytes);
        }
        vec![Box::new(Token {
            counters: self.counters.clone(),
            count,
            bytes,
        })]
    }
}

impl Device {
    /// Objects made here and not freed. Layouts, modules and samplers are not counted.
    pub fn get_internal_counters(&self) -> InternalCounters {
        (*self.0.counters).clone()
    }
}
