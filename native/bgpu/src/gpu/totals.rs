//! What Bloom's backends have recorded since launch, for the profiler's counts.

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

/// Bytes handed to `Queue::write_buffer` and `Queue::write_texture` since launch, in that order:
/// what render-perf reports as a frame's uploads (it read them from wgpu's API trace before wgpu
/// went, issue 402). The data as given, before any row padding a backend adds. Bloom's four
/// backends count; an external backend that does not call `uploaded` reads zero.
pub fn uploaded_bytes() -> [u64; 2] {
    UPLOADED.each_ref().map(|total| total.load(Relaxed))
}

static UPLOADED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A queue write of `bytes`: to a buffer, or else to a texture.
#[inline]
pub(crate) fn uploaded(to_buffer: bool, bytes: usize) {
    UPLOADED[usize::from(!to_buffer)].fetch_add(bytes as u64, Relaxed);
}

/// `BLOOM_PASS_STATS=1` (app_services/device_info.rs prints them): each render pass's counts by
/// its label, `[passes, draws, triangles]`, since the previous `pass_totals`. Off, a pass keeps no
/// label and this stays empty.
static BY_LABEL: Mutex<Vec<(Box<str>, [u64; 3])>> = Mutex::new(Vec::new());

fn by_label() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let legacy = || std::env::var("BLOOM_PASS_STATS").is_ok_and(|v| !v.is_empty() && v != "0");
    // `Diagnostics::pass_stats`, process-wide; unsaid, the variable.
    super::vocab::PASS_STATS
        .get()
        .unwrap_or_else(|| *ON.get_or_init(legacy))
}

/// The render passes ended since the previous call, by label: `[passes, draws, triangles]`.
/// Empty unless `BLOOM_PASS_STATS` is set.
pub fn pass_totals() -> Vec<(Box<str>, [u64; 3])> {
    std::mem::take(&mut *BY_LABEL.lock().unwrap_or_else(|e| e.into_inner()))
}

/// `BLOOM_PASS_STATS=1`: what building ray-tracing structures did since the previous
/// `build_totals` (issue 375): meshes built and refitted, scenes built, their instances, the
/// buffers made for it (scratch and instances) and their bytes, and the residency calls made
/// for the meshes. Off, nothing is counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BuildTotals {
    pub meshes_built: u64,
    pub meshes_refitted: u64,
    pub scenes_built: u64,
    pub instances: u64,
    pub buffers_made: u64,
    pub bytes_made: u64,
    pub residency_calls: u64,
}

static BUILDS: Mutex<BuildTotals> = Mutex::new(BuildTotals {
    meshes_built: 0,
    meshes_refitted: 0,
    scenes_built: 0,
    instances: 0,
    buffers_made: 0,
    bytes_made: 0,
    residency_calls: 0,
});

/// Adds to the build counts, when `BLOOM_PASS_STATS` is on; off, one load of a flag.
#[allow(dead_code)]
pub(super) fn count_builds(add: impl FnOnce(&mut BuildTotals)) {
    if by_label() {
        add(&mut BUILDS.lock().unwrap_or_else(|e| e.into_inner()));
    }
}

/// The ray-tracing build counts since the previous call. All zero unless `BLOOM_PASS_STATS` is
/// set.
pub fn build_totals() -> BuildTotals {
    std::mem::take(&mut *BUILDS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// What one render pass draws. It adds itself up when the pass ends, so that a
/// draw costs no atomic operation.
// Not `Default`: `..Self::default()` made a second `Drawn` that dropped at once and counted a pass
// that never was, so every render pass counted twice (PR 379 to the fix).
#[derive(Debug)]
pub(super) struct Drawn {
    draws: u64,
    triangles: u64,
    /// Only with `BLOOM_PASS_STATS`.
    label: Option<Box<str>>,
}

impl Drawn {
    /// A pass's counts, kept under its label too when `BLOOM_PASS_STATS` asks for that.
    pub fn labelled(label: Option<&str>) -> Self {
        Self::keeping(by_label().then(|| label.unwrap_or("(no label)").into()))
    }

    fn keeping(label: Option<Box<str>>) -> Self {
        Self {
            draws: 0,
            triangles: 0,
            label,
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
        #[cfg(test)]
        tests::ENDED_HERE.with(|n| n.set(n.get() + 1));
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        // The passes this thread ended: TOTALS is shared with whatever else the suite runs.
        pub(super) static ENDED_HERE: Cell<u64> = const { Cell::new(0) };
    }

    fn ended_by(make: impl FnOnce()) -> u64 {
        let before = ENDED_HERE.with(Cell::get);
        make();
        ENDED_HERE.with(Cell::get) - before
    }

    #[test]
    fn one_pass_counts_once_with_pass_stats_on_and_off() {
        // Off: no label kept. On: the label kept.
        for label in [None, Some("shadow_pass".into())] {
            assert_eq!(
                ended_by(|| drop(Drawn::keeping(label.clone()))),
                1,
                "{label:?}"
            );
        }
        // And as the backends make it, whatever BLOOM_PASS_STATS says in this run.
        assert_eq!(ended_by(|| drop(Drawn::labelled(Some("hdr")))), 1);
        assert_eq!(ended_by(|| drop(Drawn::labelled(None))), 1);
    }

    #[test]
    fn a_pass_begun_on_a_second_encoder_in_the_frame_counts_once() {
        // The frame's encoder has a pass open while another encoder (the sky's IBL bake, a probe
        // bake) begins and ends its own: a pass counts when it ends, whatever encoder it is on.
        let label = "second_encoder_pass_counted_once";
        let frame = Drawn::keeping(Some("frame_encoder_pass".into()));
        let mut second = Drawn::keeping(Some(label.into()));
        second.draw(&(0..3), &(0..1));
        assert_eq!(ended_by(|| drop(second)), 1);
        assert_eq!(ended_by(|| drop(frame)), 1);
        let counted: Vec<_> = pass_totals()
            .into_iter()
            .filter(|(l, _)| &**l == label)
            .collect();
        assert_eq!(counted, vec![(label.into(), [1, 1, 1])]);
    }

    #[test]
    fn a_pass_brings_its_draws_and_triangles_with_it() {
        let mut pass = Drawn::keeping(None);
        pass.draw(&(0..36), &(0..2));
        pass.indirect();
        assert_eq!((pass.draws, pass.triangles), (2, 24));
        assert_eq!(ended_by(|| drop(pass)), 1);
    }
}
