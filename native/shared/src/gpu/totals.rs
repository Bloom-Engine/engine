//! What Bloom's own backends have recorded since launch, for the profiler's
//! counts. On wgpu the patched wgpu-core counts the same (`bloom_wgpu_counters`).

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

static TOTALS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Draws, triangles, render passes and compute passes. A pass's draws are in it
/// once the pass has ended.
pub fn totals() -> [u64; 4] {
    TOTALS.each_ref().map(|total| total.load(Relaxed))
}

pub(super) fn compute_pass() {
    TOTALS[3].fetch_add(1, Relaxed);
}

/// `BLOOM_PASS_STATS=1` (app_services/device_info.rs prints them): each render pass's counts by
/// its label, `[passes, draws, triangles]`, since the previous `pass_totals`. Off, a pass keeps no
/// label and this stays empty.
static BY_LABEL: Mutex<Vec<(Box<str>, [u64; 3])>> = Mutex::new(Vec::new());

fn by_label() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLOOM_PASS_STATS").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// The render passes ended since the previous call, by label: `[passes, draws, triangles]`.
/// Empty unless `BLOOM_PASS_STATS` is set.
pub fn pass_totals() -> Vec<(Box<str>, [u64; 3])> {
    std::mem::take(&mut *BY_LABEL.lock().unwrap_or_else(|e| e.into_inner()))
}

/// What one render pass draws. It adds itself up when the pass ends, so that a
/// draw costs no atomic operation.
#[derive(Debug, Default)]
pub(super) struct Drawn {
    draws: u64,
    triangles: u64,
    /// Only with `BLOOM_PASS_STATS`.
    label: Option<Box<str>>,
}

impl Drawn {
    /// A pass's counts, kept under its label too when `BLOOM_PASS_STATS` asks for that.
    pub fn labelled(label: Option<&str>) -> Self {
        Self {
            label: by_label().then(|| label.unwrap_or("(no label)").into()),
            ..Self::default()
        }
    }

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
        if let Some(label) = self.label.take() {
            let mut list = BY_LABEL.lock().unwrap_or_else(|e| e.into_inner());
            let counts = [1, self.draws, self.triangles];
            match list.iter_mut().find(|(at, _)| *at == label) {
                Some((_, sum)) => sum.iter_mut().zip(counts).for_each(|(sum, n)| *sum += n),
                None => list.push((label, counts)),
            }
        }
    }
}
