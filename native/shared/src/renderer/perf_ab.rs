//! Diagnostic lever for the output-identical render optimisations: each one
//! can be recorded the earlier way, for a whole run or in alternating windows
//! of one run, so its saving is measured against the same scene, the same
//! thermal state and the same background load.
//!
//! - `BLOOM_PERF_OFF=<tags>`: the listed optimisations are off (`all`: every
//!   one). For before/after captures from one binary.
//! - `BLOOM_PERF_AB=<tags>` with `BLOOM_GPU_TIME=1`: windows of
//!   [`WINDOW_FRAMES`] frames alternate between on and off for the listed
//!   optimisations; every [`REPORT_WINDOWS`] windows the mean GPU frame of
//!   each state is printed, and the mean CPU time to record and submit it (a
//!   window's first [`SETTLE_FRAMES`] frames are left out).
//!
//!   A tag of the form `skip:<BLOOM_SKIP tag>` leaves that pass out of the
//!   off windows instead, which measures what the pass costs.
//!
//! Tags: `overlay` (the 2D overlay drawn in the pass that writes the output),
//! `shadow_restore` (a cascade's static depth restored by a draw in its
//! dynamic pass). Both variables are read once; with neither set every
//! optimisation is on and this module costs one atomic load per query.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

const WINDOW_FRAMES: u32 = 40;
const SETTLE_FRAMES: u32 = 8;
const REPORT_WINDOWS: u32 = 8;

struct Config {
    off: Vec<String>,
    alternate: Vec<String>,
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
        }
    })
}

static FRAME: AtomicU32 = AtomicU32::new(0);

fn listed(list: &[String], tag: &str) -> bool {
    list.iter().any(|entry| entry == tag || entry == "all")
}

fn off_window(frame: u32) -> bool {
    (frame / WINDOW_FRAMES) % 2 == 1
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
    !(listed(&config.alternate, tag) && off_window(FRAME.load(Ordering::Relaxed)))
}

/// Whether the pass `tag` is left out of the frame being recorded: with
/// `BLOOM_PERF_AB=skip:<tag>` the off windows skip that `BLOOM_SKIP` tag, so
/// the printed "saving" is what the pass costs. The picture is wrong in those
/// windows, as with `BLOOM_SKIP`.
pub(super) fn skip_window(tag: &str) -> bool {
    let config = config();
    !config.alternate.is_empty()
        && off_window(FRAME.load(Ordering::Relaxed))
        && config
            .alternate
            .iter()
            .any(|entry| entry.strip_prefix("skip:") == Some(tag))
}

/// When this frame's recording began and what it took up to its submission
/// (`BLOOM_GPU_TIME=1` only).
static CPU_CLOCK: Mutex<(Option<crate::Instant>, f64)> = Mutex::new((None, 0.0));

fn gpu_time_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BLOOM_GPU_TIME").is_ok_and(|value| value == "1"))
}

/// Once per frame, before anything queries [`enabled`].
pub(super) fn begin_frame() {
    if !config().alternate.is_empty() {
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

/// The GPU time of the frame just finished (`BLOOM_GPU_TIME=1`).
pub(super) fn record_gpu_frame_ms(ms: f64) {
    let config = config();
    if config.alternate.is_empty() {
        return;
    }
    // [on, off]: (sum of GPU ms, sum of CPU ms, frames)
    static TOTALS: Mutex<[(f64, f64, u32); 2]> = Mutex::new([(0.0, 0.0, 0); 2]);
    let frame = FRAME.load(Ordering::Relaxed);
    let cpu_ms = CPU_CLOCK.lock().unwrap().1;
    let mut totals = TOTALS.lock().unwrap();
    if frame % WINDOW_FRAMES >= SETTLE_FRAMES {
        let state = &mut totals[usize::from(off_window(frame))];
        state.0 += ms;
        state.1 += cpu_ms;
        state.2 += 1;
    }
    if frame % (WINDOW_FRAMES * REPORT_WINDOWS) == 0 && totals[0].2 > 0 && totals[1].2 > 0 {
        let mean =
            |state: (f64, f64, u32)| (state.0 / f64::from(state.2), state.1 / f64::from(state.2));
        let (on, on_cpu) = mean(totals[0]);
        let (off, off_cpu) = mean(totals[1]);
        eprintln!(
            "bloom perf-ab {}: on {on:.3} ms, off {off:.3} ms, saving {:.3} ms; cpu on {on_cpu:.3} ms, off {off_cpu:.3} ms, saving {:.3} ms ({} + {} frames)",
            config.alternate.join(","),
            off - on,
            off_cpu - on_cpu,
            totals[0].2,
            totals[1].2,
        );
    }
}
