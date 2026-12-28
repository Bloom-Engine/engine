//! Diagnostic lever for the output-identical render optimisations: each one
//! can be recorded the earlier way, for a whole run or in alternating windows
//! of one run, so its saving is measured against the same scene, the same
//! thermal state and the same background load.
//!
//! - `BLOOM_PERF_OFF=<tags>`: the listed optimisations are off (`all`: every
//!   one). For before/after captures from one binary.
//! - `BLOOM_PERF_AB=<tags>` with `BLOOM_GPU_TIME=1`: after a warm-up, windows
//!   of [`WINDOW_FRAMES`] frames are on or off for the listed optimisations, in
//!   the order on, off, off, on, so that a slow drift weighs on both alike.
//!   Each block of [`REPORT_WINDOWS`] windows gets a line of its own: the mean
//!   GPU frame of each state, the mean CPU time to record and submit it (a
//!   window's first [`SETTLE_FRAMES`] frames are left out), the block's frames,
//!   and the least and the greatest GPU saving among its pairs of neighbouring
//!   on and off windows. A saving smaller than that spread, or one that changes
//!   from line to line, is noise. A block is printed when the next one begins.
//!
//!   A tag of the form `skip:<BLOOM_SKIP tag>` leaves that pass out of the
//!   off windows instead, which measures what the pass costs: the line's saving is
//!   off minus on, so a pass that costs something shows a negative one.
//!   `skip:material:<name>` leaves out one custom material (material_cost.rs).
//! - `BLOOM_PERF_AB_FROM=<frame>`: the frame the first window begins at
//!   (default [`WARM_UP_FRAMES`]). Before it everything is on and nothing is
//!   counted. Set it past the end of loading: the engine does not wait for that
//!   itself, as a streamed world may never have finished loading.
//!
//! The GPU time is the time from submission to completion with the CPU waiting
//! for it, so the two never overlap as they do in a normal run: it compares two
//! states, and is no frame rate. And a pass left out can uncover pixels behind
//! what it drew, which later passes then shade: `skip:` gives the frame's
//! difference, not the pass's own time.
//!
//! `BLOOM_MATERIAL_COST=1` runs these windows over every custom material in turn
//! (material_cost.rs).
//!
//! Tags: `overlay` (the 2D overlay drawn in the pass that writes the output),
//! `shadow_restore` (a cascade's static depth restored by a draw in its
//! dynamic pass). The variables are read once; with none set every
//! optimisation is on and this module costs one atomic load per query.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

const WINDOW_FRAMES: u32 = 40;
const SETTLE_FRAMES: u32 = 8;
/// Whole rounds of on, off, off, on.
const REPORT_WINDOWS: u32 = 8;
const WARM_UP_FRAMES: u32 = 240;

struct Config {
    off: Vec<String>,
    alternate: Vec<String>,
    /// The first frame of the first window.
    from: u32,
}

fn config() -> &'static Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let list = |name: &str| -> Vec<String> {
            std::env::var(name)
                .unwrap_or_default()
                .split(',')
                .map(|tag| tag.trim().to_string())
                .filter(|tag| !tag.is_empty())
                .collect()
        };
        Config {
            off: list("BLOOM_PERF_OFF"),
            alternate: list("BLOOM_PERF_AB"),
            from: std::env::var("BLOOM_PERF_AB_FROM")
                .ok()
                .and_then(|frame| frame.trim().parse().ok())
                .unwrap_or(WARM_UP_FRAMES),
        }
    })
}

static FRAME: AtomicU32 = AtomicU32::new(0);

fn listed(list: &[String], tag: &str) -> bool {
    list.iter().any(|entry| entry == tag || entry == "all")
}

/// Where a frame lies once the warm-up is over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Place {
    /// The report it belongs to.
    pub(super) block: u32,
    /// The window within the block.
    pub(super) window: usize,
    /// Past the window's first frames, so it counts.
    settled: bool,
}

/// `None` while `frame` is before `from`: warm-up.
pub(super) fn place(frame: u32, from: u32) -> Option<Place> {
    let at = frame.checked_sub(from)?;
    let window = at / WINDOW_FRAMES;
    Some(Place {
        block: window / REPORT_WINDOWS,
        window: (window % REPORT_WINDOWS) as usize,
        settled: at % WINDOW_FRAMES >= SETTLE_FRAMES,
    })
}

/// On, off, off, on, and again.
pub(super) fn is_off(window: usize) -> bool {
    matches!(window % 4, 1 | 2)
}

fn off_window(frame: u32, from: u32) -> bool {
    place(frame, from).is_some_and(|place| is_off(place.window))
}

/// The entries of `BLOOM_PERF_AB`.
pub(super) fn alternating() -> &'static [String] {
    &config().alternate
}

/// Where the frame being recorded lies; `None` during the warm-up.
pub(super) fn place_now() -> Option<Place> {
    place(FRAME.load(Ordering::Relaxed), config().from)
}

/// Whether the frame being recorded is in an off window.
pub(super) fn in_off_window() -> bool {
    place_now().is_some_and(|place| is_off(place.window))
}

/// Whether the optimisation `tag` applies to the frame being recorded.
pub(super) fn enabled(tag: &str) -> bool {
    let config = config();
    if config.off.is_empty() && config.alternate.is_empty() {
        return true;
    }
    if listed(&config.off, tag) {
        return false;
    }
    !(listed(&config.alternate, tag) && off_window(FRAME.load(Ordering::Relaxed), config.from))
}

/// Whether the pass `tag` is left out of the frame being recorded: with
/// `BLOOM_PERF_AB=skip:<tag>` the off windows skip that `BLOOM_SKIP` tag, so
/// the printed "saving" is what the pass costs. The picture is wrong in those
/// windows, as with `BLOOM_SKIP`.
pub(super) fn skip_window(tag: &str) -> bool {
    let config = config();
    !config.alternate.is_empty()
        && off_window(FRAME.load(Ordering::Relaxed), config.from)
        && config
            .alternate
            .iter()
            .any(|entry| entry.strip_prefix("skip:") == Some(tag))
}

/// When this frame's recording began and what it took up to its submission
/// (`BLOOM_GPU_TIME=1` only).
static CPU_CLOCK: Mutex<(Option<crate::Instant>, f64)> = Mutex::new((None, 0.0));

pub(super) fn gpu_time_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BLOOM_GPU_TIME").is_ok_and(|value| value == "1"))
}

/// Once per frame, before anything queries [`enabled`].
pub(super) fn begin_frame() {
    if !config().alternate.is_empty() || super::material_cost::sweeping() {
        FRAME.fetch_add(1, Ordering::Relaxed);
    }
    if gpu_time_enabled() {
        CPU_CLOCK.lock().unwrap().0 = Some(crate::Instant::now());
    }
}

/// The frame's commands are recorded and submitted: with `BLOOM_GPU_TIME=1`
/// the CPU time since [`begin_frame`] is kept, and its mean printed every 120
/// frames beside the GPU's.
pub(super) fn frame_submitted() {
    if !gpu_time_enabled() {
        return;
    }
    let mut clock = CPU_CLOCK.lock().unwrap();
    let Some(start) = clock.0.take() else {
        return;
    };
    clock.1 = start.elapsed().as_secs_f64() * 1000.0;
    static TOTAL: Mutex<(f64, u32)> = Mutex::new((0.0, 0));
    let mut total = TOTAL.lock().unwrap();
    total.0 += clock.1;
    total.1 += 1;
    if total.1 == 120 {
        eprintln!(
            "bloom cpu: {:.3} ms/frame recording and submitting (mean of 120)",
            total.0 / 120.0
        );
        *total = (0.0, 0);
    }
}

/// Sums over the frames counted.
#[derive(Clone, Copy, Default)]
struct Sum {
    gpu_ms: f64,
    cpu_ms: f64,
    frames: u32,
}

impl Sum {
    fn and(self, other: Self) -> Self {
        Self {
            gpu_ms: self.gpu_ms + other.gpu_ms,
            cpu_ms: self.cpu_ms + other.cpu_ms,
            frames: self.frames + other.frames,
        }
    }

    /// The mean GPU and CPU time; `None` without a frame.
    fn mean(self) -> Option<(f64, f64)> {
        let frames = f64::from(self.frames);
        (self.frames > 0).then(|| (self.gpu_ms / frames, self.cpu_ms / frames))
    }
}

/// The windows of one report.
#[derive(Clone, Copy)]
pub(super) struct Block {
    pub(super) index: u32,
    windows: [Sum; REPORT_WINDOWS as usize],
}

impl Block {
    pub(super) const fn new(index: u32) -> Self {
        const NOTHING: Sum = Sum {
            gpu_ms: 0.0,
            cpu_ms: 0.0,
            frames: 0,
        };
        Self {
            index,
            windows: [NOTHING; REPORT_WINDOWS as usize],
        }
    }

    /// Count a frame at `place`. The first one of another block starts that
    /// block from nothing and gives back the one before it.
    pub(super) fn record(&mut self, place: Place, gpu_ms: f64, cpu_ms: f64) -> Option<Self> {
        let finished =
            (place.block != self.index).then(|| std::mem::replace(self, Self::new(place.block)));
        if place.settled {
            let window = &mut self.windows[place.window];
            *window = window.and(Sum {
                gpu_ms,
                cpu_ms,
                frames: 1,
            });
        }
        finished
    }

    /// All windows of one state.
    fn total(&self, off: bool) -> Sum {
        self.windows
            .iter()
            .enumerate()
            .filter(|(window, _)| is_off(*window) == off)
            .fold(Sum::default(), |total, (_, sum)| total.and(*sum))
    }

    /// The least and the greatest GPU saving among the pairs of neighbouring
    /// on and off windows.
    fn spread(&self) -> Option<(f64, f64)> {
        self.windows
            .chunks_exact(2)
            .enumerate()
            .filter_map(|(pair, sums)| {
                let (first, second) = (sums[0].mean()?.0, sums[1].mean()?.0);
                Some(if is_off(2 * pair) {
                    first - second
                } else {
                    second - first
                })
            })
            .fold(None, |spread, saving| {
                let (least, most) = spread.unwrap_or((saving, saving));
                Some((least.min(saving), most.max(saving)))
            })
    }

    /// What the thing left out in the off windows costs: on minus off. `None`
    /// if no pair of windows has frames.
    pub(super) fn cost_of_on(&self) -> Option<Cost> {
        let (least, most) = self.spread()?;
        let (on_ms, _) = self.total(false).mean()?;
        let (off_ms, _) = self.total(true).mean()?;
        Some(Cost {
            mean: on_ms - off_ms,
            least: 0.0 - most,
            most: 0.0 - least,
        })
    }

    /// The printed line; `None` if no pair of windows has frames. Scripts read
    /// its fields in this order: add new ones at the end.
    fn line(&self, tags: &str, from: u32) -> Option<String> {
        let (least, most) = self.spread()?;
        let (on, off) = (self.total(false), self.total(true));
        let (on_ms, on_cpu) = on.mean()?;
        let (off_ms, off_cpu) = off.mean()?;
        let block_frames = WINDOW_FRAMES * REPORT_WINDOWS;
        let first = from + self.index * block_frames;
        Some(format!(
            "bloom perf-ab {tags}: on {on_ms:.3} ms, off {off_ms:.3} ms, saving {:.3} ms; cpu on {on_cpu:.3} ms, off {off_cpu:.3} ms, saving {:.3} ms ({} + {} frames); frames {first} to {}, saving by pair {least:.3} to {most:.3} ms",
            off_ms - on_ms,
            off_cpu - on_cpu,
            on.frames,
            off.frames,
            first + block_frames - 1,
        ))
    }
}

/// GPU milliseconds by [`Block::cost_of_on`].
#[derive(Clone, Copy)]
pub(super) struct Cost {
    pub(super) mean: f64,
    /// The least and the greatest of the pairs of neighbouring windows.
    pub(super) least: f64,
    pub(super) most: f64,
}

/// The mean GPU time of the on frames of `blocks`.
pub(super) fn mean_on_ms<'a>(blocks: impl Iterator<Item = &'a Block>) -> Option<f64> {
    let on = blocks.fold(Sum::default(), |sum, block| sum.and(block.total(false)));
    on.mean().map(|(gpu_ms, _)| gpu_ms)
}

/// The GPU time of the frame just finished (`BLOOM_GPU_TIME=1`).
pub(super) fn record_gpu_frame_ms(ms: f64) {
    let config = config();
    let sweeping = super::material_cost::sweeping();
    if config.alternate.is_empty() && !sweeping {
        return;
    }
    let Some(place) = place_now() else {
        return;
    };
    static BLOCK: Mutex<Block> = Mutex::new(Block::new(0));
    let cpu_ms = CPU_CLOCK.lock().unwrap().1;
    if sweeping {
        super::material_cost::record_gpu_frame_ms(place, ms, cpu_ms);
        return;
    }
    let finished = BLOCK.lock().unwrap().record(place, ms, cpu_ms);
    let line = finished.and_then(|block| block.line(&config.alternate.join(","), config.from));
    if let Some(line) = line {
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FROM: u32 = 100;
    const BLOCK_FRAMES: u32 = WINDOW_FRAMES * REPORT_WINDOWS;

    /// The blocks finished in the frames before `end`, each frame taking `gpu_ms(frame)`.
    fn run(end: u32, gpu_ms: impl Fn(u32) -> f64) -> Vec<Block> {
        let mut block = Block::new(0);
        (0..end)
            .filter_map(|frame| block.record(place(frame, FROM)?, gpu_ms(frame), 1.0))
            .collect()
    }

    fn saving(block: &Block) -> f64 {
        block.total(true).mean().unwrap().0 - block.total(false).mean().unwrap().0
    }

    #[test]
    fn the_warm_up_is_on_and_not_counted() {
        for frame in [0, 1, FROM - 1] {
            assert_eq!(place(frame, FROM), None);
            assert!(!off_window(frame, FROM));
        }
        let first = Place {
            block: 0,
            window: 0,
            settled: false,
        };
        assert_eq!(place(FROM, FROM), Some(first));
        assert_eq!(place(0, 0), Some(first), "no warm-up");
        // slow frames while loading leave no trace
        let blocks = run(FROM + BLOCK_FRAMES + 1, |frame| {
            if frame < FROM {
                500.0
            } else {
                4.0
            }
        });
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].total(false).mean(), Some((4.0, 1.0)));
        assert_eq!(blocks[0].spread(), Some((0.0, 0.0)));
    }

    #[test]
    fn a_window_settles_before_it_counts() {
        for window in 0..REPORT_WINDOWS {
            let start = FROM + window * WINDOW_FRAMES;
            for (offset, settled) in [
                (0, false),
                (SETTLE_FRAMES - 1, false),
                (SETTLE_FRAMES, true),
                (WINDOW_FRAMES - 1, true),
            ] {
                let expected = Place {
                    block: 0,
                    window: window as usize,
                    settled,
                };
                assert_eq!(place(start + offset, FROM), Some(expected));
            }
        }
    }

    #[test]
    fn the_order_is_balanced_so_a_drift_cancels() {
        let order: Vec<bool> = (0..REPORT_WINDOWS)
            .map(|window| off_window(FROM + window * WINDOW_FRAMES, FROM))
            .collect();
        assert_eq!(order[..4], [false, true, true, false]);
        assert_eq!(order[4..], order[..4]);
        let blocks = run(FROM + BLOCK_FRAMES + 1, |frame| 0.01 * f64::from(frame));
        assert!(saving(&blocks[0]).abs() < 1e-9, "{}", saving(&blocks[0]));
        // the pairs show it: 40 frames apart, one way and the other
        let (least, most) = blocks[0].spread().unwrap();
        assert!((least + 0.4).abs() < 1e-9 && (most - 0.4).abs() < 1e-9);
    }

    #[test]
    fn each_report_is_its_own_block() {
        // the off frames cost 2 ms more in the first block, 5 ms more in the second
        let blocks = run(FROM + 2 * BLOCK_FRAMES + 1, |frame| {
            let more = if frame < FROM + BLOCK_FRAMES {
                2.0
            } else {
                5.0
            };
            if off_window(frame, FROM) {
                4.0 + more
            } else {
                4.0
            }
        });
        assert_eq!(blocks.len(), 2);
        let counted = REPORT_WINDOWS / 2 * (WINDOW_FRAMES - SETTLE_FRAMES);
        for (block, expected) in blocks.iter().zip([2.0, 5.0]) {
            assert_eq!(saving(block), expected);
            assert_eq!(block.spread(), Some((expected, expected)));
            for off in [false, true] {
                assert_eq!(block.total(off).frames, counted);
            }
        }
        assert_eq!(
            blocks[1].line("a,b", FROM).unwrap(),
            "bloom perf-ab a,b: on 4.000 ms, off 9.000 ms, saving 5.000 ms; \
             cpu on 1.000 ms, off 1.000 ms, saving 0.000 ms (128 + 128 frames); \
             frames 420 to 739, saving by pair 5.000 to 5.000 ms"
        );
    }

    #[test]
    fn a_block_without_a_pair_prints_nothing() {
        assert!(Block::new(0).line("a", FROM).is_none());
    }
}
