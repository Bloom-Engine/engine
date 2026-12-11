//! What Bloom's own backends have recorded since launch, for the profiler's
//! counts. On wgpu the patched wgpu-core counts the same (`bloom_wgpu_counters`).

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static TOTALS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Draws, triangles, render passes and compute passes. A pass's draws are in it
/// once the pass has ended.
pub fn totals() -> [u64; 4] {
    TOTALS.each_ref().map(|total| total.load(Relaxed))
}

pub(super) fn compute_pass() {
    TOTALS[3].fetch_add(1, Relaxed);
}

/// What one render pass draws. It adds itself up when the pass ends, so that a
/// draw costs no atomic operation.
#[derive(Debug, Default)]
pub(super) struct Drawn {
    draws: u64,
    triangles: u64,
}

impl Drawn {
    #[inline(always)]
    pub fn draw(&mut self, count: &Range<u32>, instances: &Range<u32>) {
        self.draws += 1;
        self.triangles += (count.len() / 3 * instances.len()) as u64;
    }

    /// One call, however many draws it makes: the GPU has their sizes.
    #[inline(always)]
    pub fn indirect(&mut self) {
        self.draws += 1;
    }
}

impl Drop for Drawn {
    fn drop(&mut self) {
        TOTALS[0].fetch_add(self.draws, Relaxed);
        TOTALS[1].fetch_add(self.triangles, Relaxed);
        TOTALS[2].fetch_add(1, Relaxed);
    }
}
