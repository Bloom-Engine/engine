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
//!   `skip:material:<name>` leaves out one custom material (material_cost.rs),
//!   `skip:model:<file>` and `skip:model_material:<name>` a cached model or a
//!   glTF material (model_cost.rs).
//! - `BLOOM_PERF_AB_FROM=<frame>`: the frame the first window begins at
//!   (default [`WARM_UP_FRAMES`]). Before it everything is on and nothing is
//!   counted. Set it past the end of loading: the engine does not wait for that
//!   itself, as a streamed world may never have finished loading.
//!
//! - `BLOOM_PERF_AB_PASS=<pass>`: the pass whose own GPU time the line gives
//!   beside the frame's (default [`DEFAULT_PASS`], `none`: no pass, and no pass
//!   is timed). It is the profiler's row of that name, and strays far less than
//!   the frame's time. The profiler reports it at the end of the frame
//!   ([`Credits`]), whether it is switched on itself or not.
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
//! dynamic pass), `strand_faces` (the strand light pass draws only the triangles a pixel
//! reads; its own row is `strand_light`), `bokeh_taps` (the half grid's bokeh gather reads
//! blocks of texels far from the cell, the one tag whose pictures differ by a little; its own
//! row is `dof_gather`). The variables are read once; with none set every
//! optimisation is on and this module costs one atomic load per query.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

const WINDOW_FRAMES: u32 = 40;
const SETTLE_FRAMES: u32 = 8;
/// Whole rounds of on, off, off, on.
const REPORT_WINDOWS: u32 = 8;
/// The frames of one block.
pub(super) const BLOCK_FRAMES: u32 = WINDOW_FRAMES * REPORT_WINDOWS;
const WARM_UP_FRAMES: u32 = 240;
const DEFAULT_PASS: &str = "main_hdr_pass";
/// Frames that wait for their pass time at most. The oldest one past that
/// counts without: its report was lost.
const LATEST_FRAMES: usize = 8;

struct Config {
    off: Vec<String>,
    alternate: Vec<String>,
    /// The first frame of the first window.
    from: u32,
    /// The pass timed beside the frame.
    pass: Option<String>,
}

/// The pass `BLOOM_PERF_AB_PASS` asks for.
fn pass_of(value: Option<&str>) -> Option<String> {
    match value.map(str::trim) {
        None | Some("") => Some(DEFAULT_PASS.to_string()),
        Some("none") => None,
        Some(pass) => Some(pass.to_string()),
    }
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
            pass: pass_of(std::env::var("BLOOM_PERF_AB_PASS").ok().as_deref()),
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

/// The frame the first window begins at.
pub(super) fn first_frame() -> u32 {
    config().from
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
    /// Of the frames whose pass time is known.
    pass_ms: f64,
    pass_frames: u32,
}

impl Sum {
    fn and(self, other: Self) -> Self {
        Self {
            gpu_ms: self.gpu_ms + other.gpu_ms,
            cpu_ms: self.cpu_ms + other.cpu_ms,
            frames: self.frames + other.frames,
            pass_ms: self.pass_ms + other.pass_ms,
            pass_frames: self.pass_frames + other.pass_frames,
        }
    }

    /// The mean GPU and CPU time; `None` without a frame.
    fn mean(self) -> Option<(f64, f64)> {
        let frames = f64::from(self.frames);
        (self.frames > 0).then(|| (self.gpu_ms / frames, self.cpu_ms / frames))
    }

    fn gpu_mean(self) -> Option<f64> {
        self.mean().map(|(gpu_ms, _)| gpu_ms)
    }

    /// The mean time of the pass; `None` without a frame that has one.
    fn pass_mean(self) -> Option<f64> {
        (self.pass_frames > 0).then(|| self.pass_ms / f64::from(self.pass_frames))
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
            pass_ms: 0.0,
            pass_frames: 0,
        };
        Self {
            index,
            windows: [NOTHING; REPORT_WINDOWS as usize],
        }
    }

    /// Count a frame at `place`, with its pass time if that is known. The first
    /// one of another block starts that block from nothing and gives back the one
    /// before it.
    pub(super) fn record(
        &mut self,
        place: Place,
        gpu_ms: f64,
        cpu_ms: f64,
        pass_ms: Option<f64>,
    ) -> Option<Self> {
        let finished =
            (place.block != self.index).then(|| std::mem::replace(self, Self::new(place.block)));
        if place.settled {
            let window = &mut self.windows[place.window];
            *window = window.and(Sum {
                gpu_ms,
                cpu_ms,
                frames: 1,
                pass_ms: pass_ms.unwrap_or(0.0),
                pass_frames: u32::from(pass_ms.is_some()),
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

    /// Whether the pass took any time in the block. One left out in the off
    /// windows takes none there; one that takes none at all is not there.
    pub(super) fn has_pass_time(&self) -> bool {
        self.windows.iter().any(|sum| sum.pass_ms > 0.0)
    }

    /// The least and the greatest GPU saving among the pairs of neighbouring
    /// on and off windows.
    fn spread(&self) -> Option<(f64, f64)> {
        self.spread_of(Sum::gpu_mean)
    }

    /// The same of the time that `mean` gives.
    fn spread_of(&self, mean: impl Fn(Sum) -> Option<f64>) -> Option<(f64, f64)> {
        self.windows
            .chunks_exact(2)
            .enumerate()
            .filter_map(|(pair, sums)| {
                let (first, second) = (mean(sums[0])?, mean(sums[1])?);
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
        self.cost_by(Sum::gpu_mean)
    }

    /// The same in the time of the pass.
    pub(super) fn pass_cost_of_on(&self) -> Option<Cost> {
        self.cost_by(Sum::pass_mean)
    }

    fn cost_by(&self, mean: impl Fn(Sum) -> Option<f64>) -> Option<Cost> {
        let (least, most) = self.spread_of(&mean)?;
        Some(Cost {
            mean: mean(self.total(false))? - mean(self.total(true))?,
            least: 0.0 - most,
            most: 0.0 - least,
        })
    }

    /// The printed line; `None` if no pair of windows has frames. Without a time
    /// of `pass` it ends with the frame's fields. Scripts read its fields in this
    /// order: add new ones at the end.
    fn line(&self, tags: &str, from: u32, pass: Option<&str>) -> Option<String> {
        let (least, most) = self.spread()?;
        let (on, off) = (self.total(false), self.total(true));
        let (on_ms, on_cpu) = on.mean()?;
        let (off_ms, off_cpu) = off.mean()?;
        let block_frames = WINDOW_FRAMES * REPORT_WINDOWS;
        let first = from + self.index * block_frames;
        let mut line = format!(
            "bloom perf-ab {tags}: on {on_ms:.3} ms, off {off_ms:.3} ms, saving {:.3} ms; cpu on {on_cpu:.3} ms, off {off_cpu:.3} ms, saving {:.3} ms ({} + {} frames); frames {first} to {}, saving by pair {least:.3} to {most:.3} ms",
            off_ms - on_ms,
            off_cpu - on_cpu,
            on.frames,
            off.frames,
            first + block_frames - 1,
        );
        if let Some(pass) = pass {
            line.push_str(&self.pass_fields(pass).unwrap_or_default());
        }
        Some(line)
    }

    fn pass_fields(&self, pass: &str) -> Option<String> {
        if !self.has_pass_time() {
            return None;
        }
        let (least, most) = self.spread_of(Sum::pass_mean)?;
        let (on, off) = (self.total(false), self.total(true));
        let (on_ms, off_ms) = (on.pass_mean()?, off.pass_mean()?);
        Some(format!(
            "; pass {pass} on {on_ms:.3} ms, off {off_ms:.3} ms, saving {:.3} ms ({} + {} frames), by pair {least:.3} to {most:.3} ms",
            off_ms - on_ms,
            on.pass_frames,
            off.pass_frames,
        ))
    }
}

/// GPU milliseconds by [`Block::cost_of_on`] and [`Block::pass_cost_of_on`].
#[derive(Clone, Copy)]
pub(super) struct Cost {
    pub(super) mean: f64,
    /// The least and the greatest of the pairs of neighbouring windows.
    pub(super) least: f64,
    pub(super) most: f64,
}

/// The mean GPU time of the on frames of `blocks`.
pub(super) fn mean_on_ms<'a>(blocks: impl Iterator<Item = &'a Block>) -> Option<f64> {
    on_frames(blocks).gpu_mean()
}

/// The same of the pass.
pub(super) fn mean_on_pass_ms<'a>(blocks: impl Iterator<Item = &'a Block>) -> Option<f64> {
    on_frames(blocks).pass_mean()
}

fn on_frames<'a>(blocks: impl Iterator<Item = &'a Block>) -> Sum {
    blocks.fold(Sum::default(), |sum, block| sum.and(block.total(false)))
}

/// Where a frame's pass time is.
#[derive(Clone, Copy, PartialEq)]
enum PassTime {
    /// The frame has not ended.
    Recording,
    /// It comes with the report of this number.
    Awaited(u64),
    /// It came, or never will.
    Settled(Option<f64>),
}

/// A frame drawn, with what is known of it.
#[derive(Clone, Copy)]
struct Drawn {
    place: Place,
    gpu_ms: f64,
    cpu_ms: f64,
    pass: PassTime,
}

/// Holds each frame until its pass time is there, which can be frames later, so
/// that it counts whole in the window it was drawn in.
struct Credits {
    waiting: VecDeque<Drawn>,
}

impl Credits {
    const fn new() -> Self {
        Self {
            waiting: VecDeque::new(),
        }
    }

    fn drawn(&mut self, place: Place, gpu_ms: f64, cpu_ms: f64) {
        self.waiting.push_back(Drawn {
            place,
            gpu_ms,
            cpu_ms,
            pass: PassTime::Recording,
        });
    }

    /// The frame has ended and its passes come with the report of number
    /// `report`, if they were timed. Several views drawn in it share that report,
    /// so none of them has a pass time of its own.
    fn ended(&mut self, report: Option<u64>) {
        let recording = |frame: &Drawn| frame.pass == PassTime::Recording;
        let views = self.waiting.iter().filter(|frame| recording(frame)).count();
        let pass = match report {
            Some(report) if views == 1 => PassTime::Awaited(report),
            _ => PassTime::Settled(None),
        };
        for frame in self.waiting.iter_mut().filter(|frame| recording(frame)) {
            frame.pass = pass;
        }
        let lost = self.waiting.len().saturating_sub(LATEST_FRAMES);
        for frame in self.waiting.iter_mut().take(lost) {
            if matches!(frame.pass, PassTime::Awaited(_)) {
                frame.pass = PassTime::Settled(None);
            }
        }
    }

    /// The report of number `report` has come, with this time of the pass.
    fn came(&mut self, report: u64, pass_ms: Option<f64>) {
        for frame in &mut self.waiting {
            if frame.pass == PassTime::Awaited(report) {
                frame.pass = PassTime::Settled(pass_ms);
            }
        }
    }

    /// The next frame that is complete, in the order they were drawn, and its
    /// pass time.
    fn next(&mut self) -> Option<(Drawn, Option<f64>)> {
        let PassTime::Settled(pass_ms) = self.waiting.front()?.pass else {
            return None;
        };
        self.waiting.pop_front().map(|frame| (frame, pass_ms))
    }
}

static CREDITS: Mutex<Credits> = Mutex::new(Credits::new());

/// Whether the profiler times the pass and reports the end of every frame.
static PASS_TIMED: AtomicBool = AtomicBool::new(false);

/// The pass to print, once the profiler times it.
pub(super) fn timed_pass() -> Option<&'static str> {
    let pass = config().pass.as_deref();
    pass.filter(|_| PASS_TIMED.load(Ordering::Relaxed))
}

/// For the profiler, once its device is known: the pass it has to time for these
/// windows, if any. From then on it calls [`frame_ended`] for every frame. On a
/// device that `can_time` no pass, one line says so.
pub(crate) fn time_pass(can_time: bool) -> Option<&'static str> {
    if !gpu_time_enabled() || config().alternate.is_empty() && !super::material_cost::sweeping() {
        return None;
    }
    let pass = config().pass.as_deref()?;
    // Another engine of this process may have come before: its reports had numbers of their own.
    CREDITS.lock().unwrap().waiting.clear();
    PASS_TIMED.store(can_time, Ordering::Relaxed);
    if !can_time {
        say_once(&format!(
            "bloom perf-ab: no time of the pass {pass}, this device or backend cannot time passes"
        ));
        return None;
    }
    Some(pass)
}

/// After a block or a round in which the pass took no time.
pub(super) fn say_pass_missing(pass: &str) {
    say_once(&format!(
        "bloom perf-ab: no time of the pass {pass}: no timed pass had that name (BLOOM_PERF_AB_PASS), or the frames had more passes than the profiler can time"
    ));
}

fn say_once(line: &str) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        eprintln!("{line}");
    }
}

/// The profiler ended a frame; its passes come with the report of number `report`
/// ([`pass_time_came`]), or not at all.
pub(crate) fn frame_ended(report: Option<u64>) {
    CREDITS.lock().unwrap().ended(report);
    count_complete_frames();
}

/// The report of number `report` came; `pass_ms` is the time of the pass in it.
pub(crate) fn pass_time_came(report: u64, pass_ms: Option<f64>) {
    CREDITS.lock().unwrap().came(report, pass_ms);
    count_complete_frames();
}

fn count_complete_frames() {
    let mut credits = CREDITS.lock().unwrap();
    while let Some((frame, pass_ms)) = credits.next() {
        count(frame.place, frame.gpu_ms, frame.cpu_ms, pass_ms);
    }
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
    let cpu_ms = CPU_CLOCK.lock().unwrap().1;
    if timed_pass().is_some() {
        CREDITS.lock().unwrap().drawn(place, ms, cpu_ms);
    } else {
        count(place, ms, cpu_ms, None);
    }
}

/// Count a frame about which everything is known.
fn count(place: Place, gpu_ms: f64, cpu_ms: f64, pass_ms: Option<f64>) {
    static BLOCK: Mutex<Block> = Mutex::new(Block::new(0));
    if super::material_cost::sweeping() {
        super::material_cost::record_frame(place, gpu_ms, cpu_ms, pass_ms);
        return;
    }
    let finished = BLOCK.lock().unwrap().record(place, gpu_ms, cpu_ms, pass_ms);
    let Some(block) = finished else {
        return;
    };
    let config = config();
    let pass = timed_pass();
    if let Some(line) = block.line(&config.alternate.join(","), config.from, pass) {
        eprintln!("{line}");
        super::material_cost::say_unmatched();
        if let Some(pass) = pass.filter(|_| !block.has_pass_time()) {
            say_pass_missing(pass);
        }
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
            .filter_map(|frame| block.record(place(frame, FROM)?, gpu_ms(frame), 1.0, None))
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
            blocks[1].line("a,b", FROM, Some("main_hdr_pass")).unwrap(),
            "bloom perf-ab a,b: on 4.000 ms, off 9.000 ms, saving 5.000 ms; \
             cpu on 1.000 ms, off 1.000 ms, saving 0.000 ms (128 + 128 frames); \
             frames 420 to 739, saving by pair 5.000 to 5.000 ms"
        );
    }

    #[test]
    fn a_block_without_a_pair_prints_nothing() {
        assert!(Block::new(0).line("a", FROM, None).is_none());
    }

    #[test]
    fn the_pass_is_the_main_one_unless_named() {
        for value in [None, Some(""), Some(" ")] {
            assert_eq!(pass_of(value).as_deref(), Some("main_hdr_pass"));
        }
        assert_eq!(pass_of(Some(" ssr_pass ")).as_deref(), Some("ssr_pass"));
        assert_eq!(pass_of(Some("none")), None);
    }

    /// The blocks finished in the frames before `end`: a frame takes 10 ms, its pass
    /// `pass_ms(frame)`, and its report comes `late` frames after it (`None`: never).
    fn run_late(
        end: u32,
        late: impl Fn(u32) -> Option<u32>,
        pass_ms: impl Fn(u32) -> f64,
    ) -> Vec<Block> {
        let (mut credits, mut block) = (Credits::new(), Block::new(0));
        let mut blocks = Vec::new();
        for frame in 0..end {
            if let Some(place) = place(frame, FROM) {
                credits.drawn(place, 10.0, 1.0);
            }
            credits.ended(Some(u64::from(frame)));
            for old in frame.saturating_sub(20)..=frame {
                if late(old).is_some_and(|late| old + late == frame) {
                    credits.came(u64::from(old), Some(pass_ms(old)));
                }
            }
            while let Some((drawn, pass_ms)) = credits.next() {
                blocks.extend(block.record(drawn.place, drawn.gpu_ms, drawn.cpu_ms, pass_ms));
            }
        }
        blocks
    }

    #[test]
    fn a_late_pass_time_counts_in_the_window_of_its_frame() {
        // each frame of a window its own time, so that one frame astray would show
        let pass_ms = |frame: u32| {
            let within = f64::from((frame - FROM) % WINDOW_FRAMES);
            within + if off_window(frame, FROM) { 100.0 } else { 0.0 }
        };
        let settled = f64::from(SETTLE_FRAMES + WINDOW_FRAMES - 1) / 2.0;
        for late in [0, 1, 3, LATEST_FRAMES as u32 - 1] {
            let blocks = run_late(FROM + BLOCK_FRAMES + 1 + late, |_| Some(late), pass_ms);
            assert_eq!(blocks.len(), 1, "{late} frames late");
            for (window, sum) in blocks[0].windows.iter().enumerate() {
                let expected = settled + if is_off(window) { 100.0 } else { 0.0 };
                assert_eq!(sum.pass_mean(), Some(expected), "{late} frames late");
                assert_eq!(sum.pass_frames, WINDOW_FRAMES - SETTLE_FRAMES);
                assert_eq!(sum.frames, WINDOW_FRAMES - SETTLE_FRAMES);
            }
            assert_eq!(blocks[0].spread_of(Sum::pass_mean), Some((100.0, 100.0)));
        }
    }

    #[test]
    fn a_report_that_never_comes_costs_the_pass_time_and_not_the_frame() {
        let first = FROM + SETTLE_FRAMES;
        let blocks = run_late(
            FROM + BLOCK_FRAMES + 1,
            |frame| (frame != first).then_some(0),
            |_| 2.0,
        );
        let window = blocks[0].windows[0];
        assert_eq!(window.frames, WINDOW_FRAMES - SETTLE_FRAMES);
        assert_eq!(window.pass_frames, window.frames - 1);
        assert_eq!(window.pass_mean(), Some(2.0));
    }

    #[test]
    fn views_that_share_a_report_have_no_pass_time() {
        let mut credits = Credits::new();
        let at = place(FROM, FROM).unwrap();
        credits.drawn(at, 1.0, 1.0);
        credits.drawn(at, 2.0, 1.0);
        assert!(credits.next().is_none(), "the frame goes on");
        credits.ended(Some(7));
        credits.came(7, Some(5.0));
        for gpu_ms in [1.0, 2.0] {
            let (frame, pass_ms) = credits.next().unwrap();
            assert_eq!((frame.gpu_ms, pass_ms), (gpu_ms, None));
        }
        // a frame without timed passes does not wait
        credits.drawn(at, 3.0, 1.0);
        credits.ended(None);
        assert_eq!(credits.next().unwrap().1, None);
        assert!(credits.next().is_none());
    }

    #[test]
    fn the_line_ends_with_the_pass() {
        let pass_ms = |frame| if off_window(frame, FROM) { 3.7 } else { 4.0 };
        let blocks = run_late(FROM + BLOCK_FRAMES + 1, |_| Some(0), pass_ms);
        let frame = blocks[0].line("a", FROM, None).unwrap();
        assert!(frame.ends_with("saving by pair 0.000 to 0.000 ms"));
        assert_eq!(
            blocks[0].line("a", FROM, Some("ssr_pass")).unwrap(),
            frame
                + "; pass ssr_pass on 4.000 ms, off 3.700 ms, saving -0.300 ms \
                   (128 + 128 frames), by pair -0.300 to -0.300 ms"
        );
        // a pass that was never there adds nothing, one left out in the off windows does
        let absent = run_late(FROM + BLOCK_FRAMES + 1, |_| Some(0), |_| 0.0);
        let line = absent[0].line("a", FROM, Some("ssr")).unwrap();
        assert!(line.ends_with("saving by pair 0.000 to 0.000 ms"));
        let left_out = |frame| if off_window(frame, FROM) { 0.0 } else { 4.0 };
        let blocks = run_late(FROM + BLOCK_FRAMES + 1, |_| Some(0), left_out);
        let line = blocks[0].line("a", FROM, Some("ssr_pass")).unwrap();
        assert!(
            line.contains("off 0.000 ms, saving -4.000 ms (128"),
            "{line}"
        );
    }
}
