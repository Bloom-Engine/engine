//! Which occlusion queries of a set have been written. On Vulkan a query no pass wrote is
//! unavailable, and a copy that waits for it waits for ever; on Direct3D 12 resolving it is
//! undefined. Both give it as 0, as WebGPU's resolve of an unwritten query: what was written is
//! resolved in runs, the rest is filled with zeros.

use std::ops::Range;
use std::sync::Mutex;

#[derive(Debug)]
pub(crate) struct Written(Mutex<Box<[bool]>>);

impl Written {
    pub fn new(count: u32) -> Self {
        Self(Mutex::new(vec![false; count as usize].into()))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Box<[bool]>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn len(&self) -> u32 {
        self.lock().len() as u32
    }

    /// A recorded pass has written these.
    pub fn mark(&self, indices: &[u32]) {
        let mut written = self.lock();
        for &index in indices {
            if let Some(slot) = written.get_mut(index as usize) {
                *slot = true;
            }
        }
    }

    /// `range` in runs of written and not written queries.
    pub fn runs(&self, range: Range<u32>) -> Vec<(bool, Range<u32>)> {
        let written = self.lock();
        let at = |i: u32| written.get(i as usize).copied().unwrap_or(false);
        let mut runs: Vec<(bool, Range<u32>)> = Vec::new();
        for i in range {
            match runs.last_mut() {
                Some((kind, run)) if *kind == at(i) => run.end = i + 1,
                _ => runs.push((at(i), i..i + 1)),
            }
        }
        runs
    }
}
