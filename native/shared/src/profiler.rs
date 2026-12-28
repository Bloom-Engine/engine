//! Frame profiler: CPU phase timings + optional GPU timestamp queries.
//!
//! Disabled by default (zero overhead when `enabled == false`). Enable at
//! runtime via `Profiler::set_enabled(true)` — typically wired to a FFI
//! setter so games can toggle it from TS.
//!
//! CPU side: `begin("label")` / `end("label")` stacks around the phase.
//! GPU side: `pass_timestamp_writes("label")` gives the `RenderPassTimestampWrites` to plug into
//! the pass descriptor. The queries, their resolve and their readback are bgpu's
//! `gpu::PassTimings`; how overlapping passes share the GPU's time stays here. GPU timestamps
//! require the `TIMESTAMP_QUERY` device feature (opt-in at device creation). When the feature is
//! unavailable the GPU path no-ops and only CPU numbers are reported.
//!
//! At `frame_end()` the profiler copies per-frame samples into a rolling
//! window (default 120 frames) and computes averages. `summary()` returns
//! a human-readable table. Every frame counts for every row: one in which a
//! phase or pass did not run counts as 0. Only a frame whose GPU times never
//! came back is left out of the GPU averages.
//!
//! This module intentionally keeps the data model flat (Vec of named
//! samples, not a tree) — post-FX passes are already flat and a tree
//! would be overkill for a first pass.

use crate::gpu;
#[cfg(not(feature = "web"))]
use crate::Instant;
#[cfg(feature = "web")]
use web_time::Instant;

use std::collections::HashMap;
use std::fmt::Write as _;

const ROLLING_FRAMES: usize = 120;
/// A full frame of the shooter records about 45 passes (the bloom chain, the
/// Hi-Z chain and the GI passes are several each); at 32 the tail of the frame
/// went unmeasured.
const MAX_GPU_PAIRS: u32 = 96;

#[derive(Clone, Copy)]
struct CpuSample {
    start: Instant,
}

struct FrameSample {
    label: &'static str,
    cpu_us: f64,
    gpu_us: Option<f64>,
}

pub struct Profiler {
    pub enabled: bool,
    pub gpu_enabled: bool,
    /// This engine's [`serial_passes`], where set (`set_serial_passes`).
    serial: Option<bool>,

    open_cpu: HashMap<&'static str, CpuSample>,
    /// This frame's samples, one a label.
    frame: Vec<FrameSample>,
    /// The labels that asked for GPU timing this frame, kept only where the
    /// frame's report may lack one of them (`apply_timestamps`).
    asked: Vec<&'static str>,
    rolling: HashMap<&'static str, RollingStats>,
    frame_count: u64,

    /// The GPU's pass timings (bgpu), made on the first frame that times a pass (`timer`).
    timings: Option<gpu::PassTimings>,
    /// The device and queue to make them with: `None` without `TIMESTAMP_QUERY`.
    timing_device: Option<(gpu::Device, gpu::Queue)>,
    /// The GPU frame clock (`set_gpu_frame_clock`): passes timed with the profiler off, read
    /// without waiting.
    frame_clock: bool,
    /// The newest frame's GPU busy time from the clock, in nanoseconds, and that frame's number.
    clock: Option<(u64, u64)>,
    /// Frames ended through the pass timings (their own frame count, kept in step).
    timed_frames: u64,
    /// One-shot warning guard for GPU timestamp-pair exhaustion.
    budget_warned: bool,

    /// Phase 8 — last `ROLLING_FRAMES` frame totals (sum of all
    /// samples in `frame` at frame_end), in microseconds. Ring
    /// buffer indexed by `histogram_idx`; consumers pass through
    /// `bloom_profiler_frame_history` and render a bar chart.
    frame_total_cpu_us: [f64; ROLLING_FRAMES],
    /// `None`: no GPU times came back for the frame.
    frame_total_gpu_us: [Option<f64>; ROLLING_FRAMES],
    histogram_idx: usize,
    histogram_filled: usize,

    /// This frame's CPU phase spans (start, end), for the frame total:
    /// phases nest (`queue_submit` runs inside `render_total`), so the
    /// total is the time covered by any phase, not the sum of them.
    cpu_spans: Vec<(Instant, Instant)>,
    /// This frame's GPU busy time: the union of every pass interval.
    /// Passes overlap on tile-based GPUs (the next pass's vertex work
    /// starts while the previous pass's fragments run), so a sum
    /// counts the same GPU time several times. `None` while no report with
    /// a pass in it has come back.
    gpu_union_us: Option<f64>,
}

/// Split GPU busy time between the passes that were running, so the parts add
/// up to the whole.
///
/// On a tile-based GPU a pass's interval runs from the start of its vertex
/// work to the end of its fragment work, and the next pass's vertex work starts
/// before that. Interval lengths therefore overlap and sum to several times the
/// frame. Here every instant is divided evenly between the intervals covering
/// it: the results sum to [`gpu::union_ns`] of the same intervals, and a pass
/// that only ever ran alongside two others gets a third of its span.
///
/// Returns one value per input interval, in ticks.
fn fair_shares(spans: &[(u64, u64)]) -> Vec<f64> {
    let mut cuts: Vec<u64> = spans
        .iter()
        .filter(|(b, e)| e > b)
        .flat_map(|&(b, e)| [b, e])
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut out = vec![0.0; spans.len()];
    for w in cuts.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let active: Vec<usize> = spans
            .iter()
            .enumerate()
            .filter(|(_, &(b, e))| e > b && b <= lo && e >= hi)
            .map(|(i, _)| i)
            .collect();
        if active.is_empty() {
            continue;
        }
        let each = (hi - lo) as f64 / active.len() as f64;
        for i in active {
            out[i] += each;
        }
    }
    out
}

/// GPU time per pass on a tile-based GPU that was handed the whole frame at
/// once: its fragment work runs one pass after another in submission order
/// while the vertex work of later passes runs ahead, so every interval starts
/// early and [`fair_shares`] spreads the frame evenly over the passes. Here a
/// pass gets the time from the previous pass's end (in order of completion) to
/// its own end, which is its fragment work plus whatever it waited for. The
/// parts add up to the busy time. One value per input interval, in ticks.
fn completion_shares(spans: &[(u64, u64)]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..spans.len())
        .filter(|&i| spans[i].1 > spans[i].0)
        .collect();
    order.sort_unstable_by_key(|&i| spans[i].1);
    let mut out = vec![0.0; spans.len()];
    let mut done: Option<u64> = None;
    for (rank, &i) in order.iter().enumerate() {
        let (begin, end) = spans[i];
        // the GPU was idle from `done` until the earliest pass still unfinished began
        let earliest = order[rank..]
            .iter()
            .map(|&j| spans[j].0)
            .min()
            .unwrap_or(begin);
        let from = done.map_or(earliest, |d| d.max(earliest));
        out[i] = end.saturating_sub(from) as f64;
        done = Some(end);
    }
    out
}

/// GPU time per pass is attributed by [`completion_shares`]; `BLOOM_PROFILE_GPU=fair` gives
/// [`fair_shares`] instead. Even shares were the default until a fragment-heavy pass measured a third
/// of its own time on an Apple GPU: the vertex work of the passes after it runs during its fragment
/// work, so their intervals cover it and take two thirds of it. In order of completion the pass gets
/// all of it. Where passes hardly overlap (most desktop GPUs) the two agree.
/// (`set_completion_shares(true)` forces completion shares whatever the environment says.)
static COMPLETION_SHARES: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
pub fn set_completion_shares(on: bool) {
    // (off: back to what the environment says)
    COMPLETION_SHARES.store(if on { 2 } else { 0 }, std::sync::atomic::Ordering::Relaxed);
}
fn use_completion_shares() -> bool {
    match COMPLETION_SHARES.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        _ => {
            static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ENV.get_or_init(|| std::env::var("BLOOM_PROFILE_GPU").map_or(true, |v| v != "fair"))
        }
    }
}

/// `BLOOM_PROFILE_GPU=serial`: the frame's graph submits and waits for the GPU before each node
/// ([`serial_split`]), so no two passes overlap and each row is that pass's own time, the rows
/// adding up to the frame's busy time, measured the same way on every backend (issue 375). It
/// takes the overlap between passes away and lets caches and clocks cool between them: its rows
/// are for comparing backends, not budgets. Off, one cached flag a frame.
pub fn serial_passes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLOOM_PROFILE_GPU").is_ok_and(|v| v == "serial"))
}

/// Submits what `encoder` holds, waits until the GPU has done it, and leaves a new encoder in
/// its place, for [`serial_passes`].
pub fn serial_split(
    device: &crate::gpu::Device,
    queue: &crate::gpu::Queue,
    encoder: &mut crate::gpu::CommandEncoder,
) {
    let next = device.create_command_encoder(&crate::gpu::CommandEncoderDescriptor {
        label: Some("bloom_encoder_serial"),
    });
    queue.submit(std::iter::once(std::mem::replace(encoder, next).finish()));
    let _ = device.poll(crate::gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
}

struct RollingStats {
    cpu: [f64; ROLLING_FRAMES],
    /// `None`: not known for that frame, left out of the average.
    gpu: [Option<f64>; ROLLING_FRAMES],
    /// A GPU pass of this label was timed. Without one the row has no GPU time, not 0.
    has_gpu: bool,
    idx: usize,
    filled: usize,
    /// Frame index of the most recent sample. A pass that stops running
    /// (feature toggled off) must drop out of the readouts instead of
    /// showing its frozen average forever.
    last_frame: u64,
}

#[derive(Clone, Copy)]
struct QualityStats {
    mean: f64,
    p50: f64,
    p95: f64,
    max: f64,
}

fn quality_stats_ms(values_us: impl Iterator<Item = f64>) -> QualityStats {
    let mut values: Vec<f64> = values_us
        .map(|v| if v.is_finite() { v / 1000.0 } else { 0.0 })
        .collect();
    if values.is_empty() {
        return QualityStats {
            mean: 0.0,
            p50: 0.0,
            p95: 0.0,
            max: 0.0,
        };
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let p50 = values[((values.len() - 1) as f64 * 0.50).floor() as usize];
    let p95 = values[((values.len() - 1) as f64 * 0.95).ceil() as usize];
    QualityStats {
        mean,
        p50,
        p95,
        max: *values.last().unwrap_or(&0.0),
    }
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, count) = values.fold((0.0, 0usize), |(sum, count), v| (sum + v, count + 1));
    (count > 0).then(|| sum / count as f64)
}

fn push_json_string(out: &mut String, value: &str) {
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(
                    out,
                    "\\u{:04x
        }",
                    c as u32
                );
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

impl RollingStats {
    fn new() -> Self {
        Self {
            cpu: [0.0; ROLLING_FRAMES],
            gpu: [None; ROLLING_FRAMES],
            has_gpu: false,
            idx: 0,
            filled: 0,
            last_frame: 0,
        }
    }
    fn push(&mut self, cpu: f64, gpu: Option<f64>) {
        self.cpu[self.idx] = cpu;
        self.gpu[self.idx] = gpu;
        self.idx = (self.idx + 1) % ROLLING_FRAMES;
        self.filled = (self.filled + 1).min(ROLLING_FRAMES);
    }
    fn avg_cpu(&self) -> f64 {
        if self.filled == 0 {
            return 0.0;
        }
        let sum: f64 = self.cpu.iter().take(self.filled).sum();
        sum / self.filled as f64
    }
    fn avg_gpu(&self) -> Option<f64> {
        if !self.has_gpu {
            return None;
        }
        mean(self.gpu.iter().take(self.filled).copied().flatten())
    }
}

impl Profiler {
    pub fn new() -> Self {
        Self {
            enabled: false,
            gpu_enabled: false,
            serial: None,
            open_cpu: HashMap::new(),
            frame: Vec::new(),
            asked: Vec::new(),
            rolling: HashMap::new(),
            frame_count: 0,
            timings: None,
            timing_device: None,
            frame_clock: false,
            clock: None,
            timed_frames: 0,
            budget_warned: false,
            frame_total_cpu_us: [0.0; ROLLING_FRAMES],
            frame_total_gpu_us: [None; ROLLING_FRAMES],
            histogram_idx: 0,
            histogram_filled: 0,
            cpu_spans: Vec::new(),
            gpu_union_us: None,
        }
    }

    /// Call after device creation. If the device supports `TIMESTAMP_QUERY`,
    /// sets up bgpu's pass timings so GPU timings become available.
    pub fn init_gpu(&mut self, device: &gpu::Device, queue: &gpu::Queue) {
        // The query sets come when a pass is first timed (`timer`), not here: an engine that never
        // profiles holds none. (Made here, every engine held three, one a frame in flight, and a
        // process with many engines, a test suite, ran out of Metal's counter sample buffers.)
        self.timings = None;
        self.gpu_enabled = device.features().contains(gpu::Features::TIMESTAMP_QUERY);
        self.timing_device = self.gpu_enabled.then(|| (device.clone(), queue.clone()));
    }

    /// The pass timings, made on first use.
    fn timer(&mut self) -> Option<&mut gpu::PassTimings> {
        if self.timings.is_none() {
            let (device, queue) = self.timing_device.as_ref()?;
            // (frames in flight: natively `frame_end` waits for each frame, in a browser it reads
            // them a frame or more late)
            self.timings = gpu::PassTimings::new(device, queue, MAX_GPU_PAIRS);
        }
        self.timings.as_mut()
    }

    /// Whether this engine's frame graph waits for the GPU after each node ([`serial_passes`]).
    pub fn serial_passes(&self) -> bool {
        self.serial.unwrap_or_else(serial_passes)
    }

    /// `Some(on)` sets [`Profiler::serial_passes`] for this engine alone, whatever the environment
    /// says; `None` gives it back to the environment. For a test that times one pass's own work
    /// (`ray_scene_timing`) while other engines run in the same process.
    pub fn set_serial_passes(&mut self, on: Option<bool>) {
        self.serial = on;
    }

    pub fn set_enabled(&mut self, on: bool) {
        if on && !self.enabled {
            // Fresh measuring session: without this, stats captured before
            // a disable (potentially under a different feature set) show
            // until the rolling window refills and skew the first seconds
            // of every new session.
            self.rolling.clear();
            self.frame_total_cpu_us = [0.0; ROLLING_FRAMES];
            self.frame_total_gpu_us = [None; ROLLING_FRAMES];
            self.histogram_idx = 0;
            self.histogram_filled = 0;
        }
        self.enabled = on;
    }
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }
    pub fn has_gpu(&self) -> bool {
        self.gpu_enabled
    }

    pub fn begin(&mut self, label: &'static str) {
        if !self.enabled {
            return;
        }
        self.open_cpu.insert(
            label,
            CpuSample {
                start: Instant::now(),
            },
        );
    }
    pub fn end(&mut self, label: &'static str) {
        if !self.enabled {
            return;
        }
        if let Some(s) = self.open_cpu.remove(label) {
            let now = Instant::now();
            let us = now.duration_since(s.start).as_secs_f64() * 1_000_000.0;
            self.cpu_spans.push((s.start, now));
            // (a phase that runs twice in a frame is one sample: the window counts frames)
            match self.frame.iter_mut().find(|s| s.label == label) {
                Some(sample) => sample.cpu_us += us,
                None => self.frame.push(FrameSample {
                    label,
                    cpu_us: us,
                    gpu_us: None,
                }),
            }
        }
    }

    /// Whether a pass may still be timed this frame; warns once when the budget is used up.
    fn may_time(&mut self) -> bool {
        (self.enabled || self.frame_clock) && self.gpu_enabled
    }

    /// Switches the GPU frame clock: how long the GPU worked on a frame, read a few frames late
    /// and never waited for, for a governor that picks the resolution or frame rate to suit the
    /// device (`gpu_frame_time`). Cheap enough to stay on in a shipping build: the passes write
    /// two timestamps each, and a frame's few hundred bytes come back when the GPU has done
    /// it. With the profiler on as well, its own per-frame wait feeds the clock too. Whether the
    /// device can time passes (`TIMESTAMP_QUERY`); off, nothing is timed for it.
    pub fn set_gpu_frame_clock(&mut self, on: bool) -> bool {
        if !on {
            self.clock = None;
        }
        self.frame_clock = on;
        self.gpu_enabled
    }

    /// The GPU frame clock's newest reading: how long the GPU was busy with a frame (its passes'
    /// spans together, an overlap counted once), in milliseconds, and how many frames ago that
    /// frame ended (0 to 3: 0 when the GPU had done it by its end, polled, not waited for). `None` while the clock is off, before its first frame
    /// comes back, or without timestamp queries.
    pub fn gpu_frame_time(&self) -> Option<(f64, u64)> {
        let (busy_ns, frame) = self.clock?;
        let newest = self.timed_frames.checked_sub(1)?;
        Some((busy_ns as f64 / 1.0e6, newest.saturating_sub(frame)))
    }

    /// Keeps the newest of `reports` as the frame clock's reading.
    fn clock_from(&mut self, reports: &[gpu::FrameReport]) {
        let newest = reports
            .iter()
            .filter(|r| !r.passes.is_empty())
            .max_by_key(|r| r.frame);
        if let Some(report) = newest {
            if self.clock.map_or(true, |(_, frame)| report.frame >= frame) {
                self.clock = Some((report.busy_ns(), report.frame));
            }
        }
    }

    /// Notes a pass that asked for timing after the frame's `MAX_GPU_PAIRS` were given out.
    fn note_dropped(&mut self, dropped: u32) {
        if dropped > 0 && !self.budget_warned {
            self.budget_warned = true;
            eprintln!(
                "bloom profiler: GPU timestamp budget ({} pairs) exhausted — later passes report CPU time only",
                MAX_GPU_PAIRS
            );
        }
    }

    fn note_asked(&mut self, label: &'static str) {
        if self.enabled {
            self.asked.push(label);
        }
    }

    /// Convenience: build a `RenderPassTimestampWrites` for a pass in one call.
    /// Returns None when GPU queries are disabled — the caller should plug
    /// the returned `Option` straight into `RenderTargets.timestamps`.
    pub fn pass_timestamp_writes(
        &mut self,
        label: &'static str,
    ) -> Option<gpu::RenderPassTimestampWrites<'_>> {
        if !self.may_time() {
            return None;
        }
        self.note_asked(label);
        self.timer()?.render_pass(label)
    }

    /// Same as `pass_timestamp_writes` but for a compute pass descriptor.
    pub fn compute_pass_timestamp_writes(
        &mut self,
        label: &'static str,
    ) -> Option<gpu::ComputePassTimestampWrites<'_>> {
        if !self.may_time() {
            return None;
        }
        self.note_asked(label);
        self.timer()?.compute_pass(label)
    }

    /// Resolve this frame's GPU queries for their readback. Call once
    /// per frame, after all passes are encoded and before submit.
    pub fn resolve(&mut self, encoder: &mut gpu::CommandEncoder) {
        if !self.may_time() {
            return;
        }
        if let Some(timings) = self.timings.as_mut() {
            timings.resolve(encoder);
        }
    }

    /// End-of-frame bookkeeping. Resolves this frame's GPU timestamps via
    /// a BLOCKING map (map_async + poll(Wait) — serialises CPU⇄GPU, so
    /// wall-clock fps is pessimistic while the profiler is enabled; see
    /// docs/crash-triage-windows.md), folds samples into rolling stats,
    /// and clears per-frame state for the next frame.
    pub fn frame_end(&mut self, device: &gpu::Device) {
        if !self.enabled {
            self.frame.clear();
            self.asked.clear();
            self.open_cpu.clear();
            self.cpu_spans.clear();
            self.gpu_union_us = None;
            if self.frame_clock && self.gpu_enabled {
                // The clock alone: this frame goes on its way back, and whatever frames have
                // come back since are read, never waited for.
                let reports = self.timings.as_mut().map_or_else(Vec::new, |timings| {
                    timings.end_frame(device);
                    timings.take_reports()
                });
                self.timed_frames += 1;
                self.clock_from(&reports);
            } else if let Some(timings) = self.timings.as_mut() {
                timings.discard_frame();
            }
            return;
        }

        // BLOOM_HITCH_MS=<ms>: a frame that took that long from the last one's
        // end prints its CPU phases and what the scene prepare was made of
        // (what a hitch was made of; the rest of the time was spent waiting).
        static HITCH_MS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        static LAST_END: std::sync::Mutex<Option<crate::Instant>> = std::sync::Mutex::new(None);
        let hitch_ms = *HITCH_MS.get_or_init(|| {
            std::env::var("BLOOM_HITCH_MS")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .unwrap_or(0.0)
        });
        if hitch_ms > 0.0 {
            use std::sync::atomic::Ordering::Relaxed;
            let detail = crate::scene::PREPARE_DETAIL
                .each_ref()
                .map(|v| v.swap(0, Relaxed));
            let uploads = crate::renderer::texture_streaming::UPLOAD_DETAIL
                .each_ref()
                .map(|v| v.swap(0, Relaxed));
            let now = crate::Instant::now();
            let wall_ms = LAST_END
                .lock()
                .ok()
                .and_then(|mut last| last.replace(now))
                .map_or(0.0, |last| (now - last).as_secs_f64() * 1000.0);
            if wall_ms >= hitch_ms {
                let mut line = format!("bloom: hitch frame {}: {wall_ms:.1} ms:", self.frame_count);
                for sample in &self.frame {
                    if sample.cpu_us >= 300.0 {
                        line.push_str(&format!(" {} {:.1}", sample.label, sample.cpu_us / 1000.0));
                    }
                }
                line.push_str(&format!(
                    "; prepare: {} meshes {} bytes {:.1} ms, nodes {:.1} ms, materials {:.1} ms",
                    detail[0],
                    detail[1],
                    detail[2] as f64 / 1000.0,
                    detail[3] as f64 / 1000.0,
                    detail[4] as f64 / 1000.0
                ));
                line.push_str(&format!(
                    "; texture levels: {} bytes {:.1} ms",
                    uploads[0],
                    uploads[1] as f64 / 1000.0
                ));
                crate::ffi::log_error(&line);
            }
        }

        // Natively this frame's timestamps, waited for; in a browser, where a poll cannot wait,
        // the frames that have come back since (a frame or more old) fold into this frame's
        // samples.
        if self.gpu_enabled {
            #[cfg(not(target_arch = "wasm32"))]
            let reports: Vec<gpu::FrameReport> = self
                .timings
                .as_mut()
                .and_then(|timings| timings.wait_report(device))
                .into_iter()
                .collect();
            #[cfg(target_arch = "wasm32")]
            let reports = self.timings.as_mut().map_or_else(Vec::new, |timings| {
                timings.end_frame(device);
                timings.take_reports()
            });
            self.timed_frames += 1;
            if self.frame_clock {
                self.clock_from(&reports);
            }
            for report in reports {
                self.note_dropped(report.dropped);
                self.apply_timestamps(&report);
            }
        }

        self.frame_end_cpu();
    }

    /// Folds one frame's pass times into this frame's samples.
    fn apply_timestamps(&mut self, report: &gpu::FrameReport) {
        // A label can cover several passes (the bloom mip chain), and
        // on tile-based GPUs consecutive passes overlap.
        let mut labels = Vec::with_capacity(report.passes.len());
        let mut all = Vec::with_capacity(report.passes.len());
        for pass in &report.passes {
            // (every label given out here is a `&'static str`)
            let std::borrow::Cow::Borrowed(label) = pass.label else {
                continue;
            };
            labels.push(label);
            all.push((pass.begin_ns, pass.end_ns));
        }
        let ticks_to_us = |ns: f64| ns / 1000.0;
        // Each label reports its SHARE of the GPU's busy time (see
        // `use_completion_shares`), so the rows add up to the frame total.
        let mut by_label: HashMap<&'static str, f64> = HashMap::new();
        let shares = if use_completion_shares() {
            completion_shares(&all)
        } else {
            fair_shares(&all)
        };
        for (label, share) in labels.iter().zip(shares) {
            *by_label.entry(*label).or_default() += ticks_to_us(share);
        }
        if !all.is_empty() {
            self.gpu_union_us = Some(ticks_to_us(gpu::union_ns(&all) as f64));
        }
        for s in self.frame.iter_mut() {
            s.gpu_us = by_label.remove(s.label);
        }
        // A label the report lacks did not run, unless passes are missing from the report
        // (past the budget, or with unreadable timestamps): then one that asked is not known.
        if report.dropped == 0 && report.skipped == 0 {
            self.asked.clear();
        }
        // GPU samples without a CPU counterpart — record them too.
        for (label, us) in by_label {
            self.frame.push(FrameSample {
                label,
                cpu_us: 0.0,
                gpu_us: Some(us),
            });
        }
    }

    /// CPU-only end-of-frame: histogram update + drain into rolling.
    /// Split out so tests don't need a gpu::Device. Production
    /// callers go through `frame_end` which handles GPU readback
    /// first and then delegates here.
    fn frame_end_cpu(&mut self) {
        // Phase 8 — sum the per-pass samples into a per-frame total
        // for the histogram before draining.
        // Totals are the time covered by the frame's phases and passes
        // (they nest and overlap); CPU samples without spans (tests) add up.
        let mut frame_cpu = 0.0;
        for s in &self.frame {
            frame_cpu += s.cpu_us;
        }
        if let Some(origin) = self.cpu_spans.iter().map(|(b, _)| *b).min() {
            let ns = |t: Instant| t.duration_since(origin).as_nanos() as u64;
            let spans: Vec<(u64, u64)> = self
                .cpu_spans
                .drain(..)
                .map(|(b, e)| (ns(b), ns(e)))
                .collect();
            frame_cpu = gpu::union_ns(&spans) as f64 / 1000.0;
        }
        let frame_gpu = self.gpu_union_us.take();
        self.frame_total_cpu_us[self.histogram_idx] = frame_cpu;
        self.frame_total_gpu_us[self.histogram_idx] = frame_gpu;
        self.histogram_idx = (self.histogram_idx + 1) % ROLLING_FRAMES;
        self.histogram_filled = (self.histogram_filled + 1).min(ROLLING_FRAMES);

        let fc = self.frame_count;
        // The GPU time of a label without one: 0 where the frame's report came back and shows
        // that it did not run, else not known.
        let asked = &self.asked;
        let not_run =
            |label: &'static str| (frame_gpu.is_some() && !asked.contains(&label)).then_some(0.0);
        for s in self.frame.drain(..) {
            let entry = self
                .rolling
                .entry(s.label)
                .or_insert_with(RollingStats::new);
            entry.push(s.cpu_us, s.gpu_us.or_else(|| not_run(s.label)));
            entry.has_gpu |= s.gpu_us.is_some();
            entry.last_frame = fc;
        }
        // The labels without a sample did not run this frame.
        for (&label, stats) in self.rolling.iter_mut() {
            if stats.last_frame != fc {
                stats.push(0.0, not_run(label));
            }
        }
        self.asked.clear();
        // Drop entries that have not reported for several windows so a
        // disabled feature's passes leave the map instead of lingering.
        self.rolling
            .retain(|_, s| fc.saturating_sub(s.last_frame) <= (4 * ROLLING_FRAMES) as u64);
        self.open_cpu.clear();
        self.frame_count = self.frame_count.wrapping_add(1);
    }

    /// Phase 8 — frame-history snapshot for the overlay's bar chart.
    /// Returns `(cpu_us, gpu_us)` pairs in chronological order, oldest
    /// first, exactly `ROLLING_FRAMES.min(filled)` entries long. A frame
    /// whose GPU times never came back shows 0 here; the averages skip it.
    pub fn frame_history(&self) -> Vec<(f64, f64)> {
        let n = self.histogram_filled;
        if n == 0 {
            return Vec::new();
        }
        let start = if n < ROLLING_FRAMES {
            0
        } else {
            self.histogram_idx
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let idx = (start + i) % ROLLING_FRAMES;
            let gpu = self.frame_total_gpu_us[idx].unwrap_or(0.0);
            out.push((self.frame_total_cpu_us[idx], gpu));
        }
        out
    }

    /// The GPU totals of the window's frames whose times came back.
    fn known_gpu_totals(&self) -> impl Iterator<Item = f64> + '_ {
        let filled = self.frame_total_gpu_us.iter().take(self.histogram_filled);
        filled.copied().flatten()
    }

    pub fn summary(&self) -> String {
        if !self.enabled {
            return String::from("profiler: disabled\n");
        }
        let fc = self.frame_count;
        let mut entries: Vec<(&&str, &RollingStats)> = self
            .rolling
            .iter()
            .filter(|(_, s)| fc.saturating_sub(s.last_frame) <= ROLLING_FRAMES as u64)
            .map(|(k, v)| (k, v))
            .collect();
        entries.sort_by(|a, b| {
            b.1.avg_cpu()
                .partial_cmp(&a.1.avg_cpu())
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut out = String::new();
        out.push_str(&format!(
            "profiler (avg over last {} frames, gpu={}):\n",
            ROLLING_FRAMES.min(entries.first().map(|(_, s)| s.filled).unwrap_or(0)),
            if self.gpu_enabled { "yes" } else { "no" },
        ));
        out.push_str("  phase                         cpu us     gpu us\n");
        for (label, stats) in entries {
            let gpu = stats
                .avg_gpu()
                .map(|v| format!("{:>9.1}", v))
                .unwrap_or_else(|| "        -".to_string());
            out.push_str(&format!(
                "  {:<28} {:>9.1}   {}\n",
                label,
                stats.avg_cpu(),
                gpu
            ));
        }
        out
    }

    /// Average CPU frame time across the rolling window: the time
    /// covered by the frame's profiled phases (nested phases once).
    pub fn avg_frame_cpu_us(&self) -> f64 {
        let filled = self.frame_total_cpu_us.iter().take(self.histogram_filled);
        mean(filled.copied()).unwrap_or(0.0)
    }

    /// Average GPU frame time where available: the time the frame's
    /// timed passes kept the GPU busy (overlapping passes once).
    pub fn avg_frame_gpu_us(&self) -> f64 {
        mean(self.known_gpu_totals()).unwrap_or(0.0)
    }

    /// Snapshot the rolling averages in a stable, CPU-time-descending
    /// order. Games call this once per overlay-draw frame and pull
    /// label/cpu/gpu out via the accessors below — HashMap iteration
    /// order would jitter the overlay otherwise.
    pub fn snapshot(&mut self) -> Vec<(&'static str, f64, Option<f64>)> {
        let fc = self.frame_count;
        let mut v: Vec<(&'static str, f64, Option<f64>)> = self
            .rolling
            .iter()
            .filter(|(_, s)| fc.saturating_sub(s.last_frame) <= ROLLING_FRAMES as u64)
            .map(|(k, s)| (*k, s.avg_cpu(), s.avg_gpu()))
            .collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        v
    }

    /// Serialize the deterministic qualification snapshot natively.
    ///
    /// Perry 0.5.x is intentionally kept out of this aggregation path:
    /// constructing and sorting nested TS arrays after a long render can
    /// corrupt a method receiver in its native-call trampoline. The report
    /// is written after the measured window, so this has no benchmark cost.
    pub fn quality_report_json(
        &mut self,
        present_mode: u32,
        warmup_frames: u32,
        measured_frames: u32,
        fixed_timestep: f64,
        quality_preset: u32,
        render_scale: f64,
        measurement_wall_ms: f64,
        adapter_json: &str,
        runtime_paths_json: &str,
    ) -> String {
        let history = self.frame_history();
        let cpu = quality_stats_ms(history.iter().map(|(cpu, _)| *cpu));
        let gpu = quality_stats_ms(self.known_gpu_totals());
        let rows = self.snapshot();
        let gpu_timestamps = rows.iter().any(|(_, _, gpu)| gpu.is_some());
        let mode_name = match present_mode {
            0 => "fifo",
            1 => "mailbox",
            2 => "immediate",
            3 => "auto-no-vsync",
            4 => "fifo-relaxed",
            5 => "auto-vsync",
            _ => "unknown",
        };
        let uncapped = matches!(present_mode, 1 | 2 | 3);
        let measured_frames = measured_frames.max(1);
        let wall_ms = if measurement_wall_ms.is_finite() {
            measurement_wall_ms.max(0.0)
        } else {
            0.0
        };

        let mut out = String::with_capacity(4096);
        let _ = writeln!(out, "{{");
        let _ = writeln!(out, "  \"schema\":\"bloom-quality-telemetry-v1\",");
        let _ = writeln!(out, "  \"adapter\":{adapter_json},");
        let _ = writeln!(out, "  \"renderer_paths\":{runtime_paths_json},");
        let _ = writeln!(out, "  \"present_mode\":\"{mode_name}\",");
        let _ = writeln!(out, "  \"present_mode_code\":{present_mode},");
        let _ = writeln!(out, "  \"uncapped\":{uncapped},");
        let _ = writeln!(out, "  \"warmup_excluded\":true,");
        let _ = writeln!(out, "  \"shader_compilation_excluded\":true,");
        let _ = writeln!(out, "  \"warmup_frames\":{warmup_frames},");
        let _ = writeln!(out, "  \"measured_frames\":{measured_frames},");
        let _ = writeln!(out, "  \"fixed_timestep\":{fixed_timestep:.9},");
        let _ = writeln!(out, "  \"quality_preset\":{quality_preset},");
        let _ = writeln!(out, "  \"render_scale\":{render_scale:.6},");
        let _ = writeln!(out, "  \"measurement_wall_ms\":{wall_ms:.6},");
        let _ = writeln!(
            out,
            "  \"wall_frame_mean_ms\":{:.6},",
            wall_ms / measured_frames as f64
        );
        let _ = writeln!(out, "  \"cpu_frame_mean_ms\":{:.6},", cpu.mean);
        let _ = writeln!(out, "  \"cpu_frame_p50_ms\":{:.6},", cpu.p50);
        let _ = writeln!(out, "  \"cpu_frame_p95_ms\":{:.6},", cpu.p95);
        let _ = writeln!(out, "  \"cpu_frame_max_ms\":{:.6},", cpu.max);
        let _ = writeln!(out, "  \"gpu_frame_mean_ms\":{:.6},", gpu.mean);
        let _ = writeln!(out, "  \"gpu_frame_p50_ms\":{:.6},", gpu.p50);
        let _ = writeln!(out, "  \"gpu_frame_p95_ms\":{:.6},", gpu.p95);
        let _ = writeln!(out, "  \"gpu_frame_max_ms\":{:.6},", gpu.max);
        let _ = writeln!(out, "  \"gpu_timestamps_available\":{gpu_timestamps},");
        let _ = writeln!(out, "  \"vram_peak_mb\":null,");
        out.push_str("  \"passes\":[");
        for (i, (label, cpu_us, gpu_us)) in rows.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"label\":");
            push_json_string(&mut out, label);
            let cpu_ms = if cpu_us.is_finite() {
                *cpu_us / 1000.0
            } else {
                0.0
            };
            let _ = write!(out, ",\"cpu_mean_ms\":{cpu_ms:.6},\"gpu_mean_ms\":");
            match gpu_us {
                Some(gpu_us) if gpu_us.is_finite() => {
                    let _ = write!(out, "{:.6}", gpu_us / 1000.0);
                }
                _ => out.push_str("null"),
            }
            out.push('}');
        }
        out.push_str("]\n}\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drive the profiler through `frame_end` purely on the CPU
    /// side (gpu_enabled stays false). Each "frame" pushes a single
    /// sample with the given cpu_us so the histogram totals are
    /// known.
    fn fake_frame(p: &mut Profiler, cpu_us: f64) {
        p.frame.push(FrameSample {
            label: "fake",
            cpu_us,
            gpu_us: None,
        });
        // Skip the gpu readback path (no device available) and go
        // straight to the CPU-only histogram + drain path.
        p.frame_end_cpu();
    }

    /// One frame through `apply_timestamps`: the CPU phases `phases`, and a report of the passes
    /// `passes` (label, microseconds), `None` for a frame whose report never came.
    fn gpu_frame(
        p: &mut Profiler,
        phases: &[&'static str],
        passes: Option<&[(&'static str, u64)]>,
    ) {
        for &label in phases {
            p.begin(label);
            p.end(label);
        }
        if let Some(passes) = passes {
            p.apply_timestamps(&report_of(passes));
        }
        p.frame_end_cpu();
    }

    fn report_of(passes: &[(&'static str, u64)]) -> gpu::FrameReport {
        let mut at = 1_000;
        let mut report = gpu::FrameReport::default();
        for &(label, us) in passes {
            report.passes.push(gpu::PassTime {
                label: label.into(),
                begin_ns: at,
                end_ns: at + us * 1_000,
            });
            at += us * 1_000;
        }
        report
    }

    fn gpu_of(p: &mut Profiler, label: &str) -> Option<f64> {
        let rows = p.snapshot();
        rows.iter().find(|(l, _, _)| *l == label).unwrap().2
    }

    fn assert_us(found: Option<f64>, want: f64) {
        assert!(
            found.is_some_and(|us| (us - want).abs() < 1e-6),
            "{found:?}, not {want}"
        );
    }

    #[test]
    fn a_pass_that_stops_falls_to_zero_while_its_phase_goes_on() {
        let mut p = Profiler::new();
        p.set_enabled(true);
        for _ in 0..ROLLING_FRAMES {
            gpu_frame(
                &mut p,
                &["capture"],
                Some(&[("capture", 2_000), ("main", 100)]),
            );
        }
        assert_us(gpu_of(&mut p, "capture"), 2_000.0);
        for _ in 0..ROLLING_FRAMES {
            gpu_frame(&mut p, &["capture"], Some(&[("main", 100)]));
        }
        assert_us(gpu_of(&mut p, "capture"), 0.0);
        assert_us(gpu_of(&mut p, "main"), 100.0);
    }

    /// With a CPU phase in every frame, and without any.
    #[test]
    fn a_pass_that_runs_every_second_frame_averages_half() {
        let mut p = Profiler::new();
        p.set_enabled(true);
        for i in 0..ROLLING_FRAMES {
            let passes = [("main", 100), ("phased", 300), ("bare", 500)];
            let ran = if i % 2 == 0 { 3 } else { 1 };
            gpu_frame(&mut p, &["phased"], Some(&passes[..ran]));
        }
        assert_us(gpu_of(&mut p, "phased"), 150.0);
        assert_us(gpu_of(&mut p, "bare"), 250.0);
    }

    #[test]
    fn a_missing_report_does_not_lower_the_gpu_averages() {
        let mut p = Profiler::new();
        p.set_enabled(true);
        for i in 0..ROLLING_FRAMES {
            let passes: &[_] = &[("main", 100)];
            gpu_frame(&mut p, &["main"], (i % 3 != 0).then_some(passes));
        }
        assert_us(gpu_of(&mut p, "main"), 100.0);
        assert_us(Some(p.avg_frame_gpu_us()), 100.0);
        let report = p.quality_report_json(0, 0, 1, 0.0, 0, 1.0, 1.0, "{}", "{}");
        assert!(report.contains("\"gpu_frame_mean_ms\":0.100000"));
        assert!(report.contains("\"gpu_frame_p50_ms\":0.100000"));
        assert!(report.contains("\"gpu_mean_ms\":0.100000"));
    }

    /// The report came, but without a pass that asked to be timed (past the budget).
    #[test]
    fn a_pass_missing_from_an_incomplete_report_is_not_counted_as_zero() {
        let mut p = Profiler::new();
        p.set_enabled(true);
        gpu_frame(
            &mut p,
            &[],
            Some(&[("main", 100), ("late", 40), ("idle", 60)]),
        );
        p.note_asked("main");
        p.note_asked("late");
        let mut report = report_of(&[("main", 100)]);
        report.dropped = 1;
        p.apply_timestamps(&report);
        p.frame_end_cpu();
        assert_us(gpu_of(&mut p, "late"), 40.0);
        assert_us(gpu_of(&mut p, "idle"), 30.0);
    }

    #[test]
    fn a_cpu_only_label_has_no_gpu_time() {
        let mut p = Profiler::new();
        p.set_enabled(true);
        for _ in 0..3 {
            gpu_frame(&mut p, &["update"], Some(&[("main", 100)]));
        }
        assert_eq!(gpu_of(&mut p, "update"), None);
    }

    #[test]
    fn a_phase_run_twice_in_a_frame_is_one_sample() {
        let mut p = Profiler::new();
        p.set_enabled(true);
        gpu_frame(
            &mut p,
            &["blur", "blur"],
            Some(&[("blur", 30), ("blur", 50)]),
        );
        assert_us(gpu_of(&mut p, "blur"), 80.0);
    }

    /// A fragment-heavy pass on a tile-based GPU, the two passes after it already doing their
    /// vertex work while it runs (as measured: 64 texture samples a pixel showed 4.0 of 11.8 ms in
    /// even shares). In order of completion it keeps its own time.
    #[test]
    fn a_heavy_pass_keeps_its_time_in_order_of_completion() {
        let spans = [(0, 120), (10, 125), (20, 130)];
        let fair = fair_shares(&spans);
        assert!(fair[0] < 50.0, "{fair:?}");
        let done = completion_shares(&spans);
        assert_eq!(done, vec![120.0, 5.0, 5.0]);
    }

    #[test]
    fn fair_shares_add_up_to_the_union() {
        // a: 0..10 alone for 4, shared with b for 6; b: 4..12; c: 20..25 alone;
        // d is empty and gets nothing.
        let spans = [(0, 10), (4, 12), (20, 25), (7, 7)];
        let s = fair_shares(&spans);
        assert!((s[0] - 7.0).abs() < 1e-9, "a = 4 + 6/2, got {}", s[0]);
        assert!((s[1] - 5.0).abs() < 1e-9, "b = 6/2 + 2, got {}", s[1]);
        assert!((s[2] - 5.0).abs() < 1e-9);
        assert_eq!(s[3], 0.0);
        let total: f64 = s.iter().sum();
        assert!((total - gpu::union_ns(&spans.to_vec()) as f64).abs() < 1e-9);
    }

    #[test]
    fn union_ns_counts_overlaps_once() {
        assert_eq!(gpu::union_ns(&vec![]), 0);
        assert_eq!(gpu::union_ns(&vec![(10, 20)]), 10);
        // nine overlapping bloom mips spanning 270..1080 (as measured on M1 Max)
        let bloom = vec![
            (270, 941),
            (369, 972),
            (386, 988),
            (471, 1003),
            (473, 1019),
            (512, 1027),
            (532, 1035),
            (551, 1047),
            (553, 1077),
        ];
        assert_eq!(gpu::union_ns(&bloom), 1077 - 270);
        // disjoint, nested and empty/inverted spans
        assert_eq!(
            gpu::union_ns(&vec![(0, 10), (20, 30), (22, 25), (40, 40), (50, 45)]),
            20
        );
    }

    #[test]
    fn nested_cpu_phases_count_once_in_frame_total() {
        let mut p = Profiler::new();
        p.set_enabled(true);
        p.begin("outer");
        p.begin("inner");
        std::thread::sleep(std::time::Duration::from_millis(5));
        p.end("inner");
        p.end("outer");
        p.frame_end_cpu();
        let (cpu, _) = p.frame_history()[0];
        let outer = p
            .snapshot()
            .iter()
            .find(|(l, _, _)| *l == "outer")
            .unwrap()
            .1;
        assert!(
            (cpu - outer).abs() < 1.0,
            "frame total {cpu} us must equal the outer phase {outer} us, not outer + inner"
        );
        assert!((p.avg_frame_cpu_us() - cpu).abs() < 1e-9);
    }

    #[test]
    fn frame_history_empty_before_any_frames() {
        let mut p = Profiler::new();
        p.set_enabled(true);
        assert!(p.frame_history().is_empty());
    }

    #[test]
    fn frame_history_records_in_order_under_capacity() {
        let mut p = Profiler::new();
        p.set_enabled(true);
        for i in 1..=5 {
            fake_frame(&mut p, i as f64 * 100.0);
        }
        let h = p.frame_history();
        assert_eq!(h.len(), 5);
        assert_eq!(h[0].0, 100.0);
        assert_eq!(h[4].0, 500.0);
    }

    #[test]
    fn stale_labels_drop_out_of_snapshot_and_evict() {
        let mut p = Profiler::new();
        p.set_enabled(true);
        // One label reports once, another keeps reporting.
        p.frame.push(FrameSample {
            label: "once",
            cpu_us: 5.0,
            gpu_us: None,
        });
        p.frame_end_cpu();
        for _ in 0..(ROLLING_FRAMES + 1) {
            fake_frame(&mut p, 1.0);
        }
        let snap = p.snapshot();
        assert!(snap.iter().any(|(l, _, _)| *l == "fake"));
        assert!(
            !snap.iter().any(|(l, _, _)| *l == "once"),
            "a pass that stopped reporting must leave the snapshot"
        );
        for _ in 0..(4 * ROLLING_FRAMES) {
            fake_frame(&mut p, 1.0);
        }
        assert!(
            !p.rolling.contains_key("once"),
            "stale label must eventually evict"
        );
    }

    #[test]
    fn reenable_starts_fresh_session() {
        let mut p = Profiler::new();
        p.set_enabled(true);
        fake_frame(&mut p, 100.0);
        assert!(!p.frame_history().is_empty());
        p.set_enabled(false);
        p.set_enabled(true);
        assert!(
            p.frame_history().is_empty(),
            "histogram must clear on re-enable"
        );
        assert!(
            p.snapshot().is_empty(),
            "rolling stats must clear on re-enable"
        );
    }

    #[test]
    fn frame_history_wraps_oldest_first_at_capacity() {
        let mut p = Profiler::new();
        p.set_enabled(true);
        // Push more than ROLLING_FRAMES so the ring wraps.
        for i in 1..=(ROLLING_FRAMES + 30) {
            fake_frame(&mut p, i as f64);
        }
        let h = p.frame_history();
        assert_eq!(h.len(), ROLLING_FRAMES);
        // The newest entry is whatever the last push was.
        assert_eq!(h.last().unwrap().0, (ROLLING_FRAMES + 30) as f64);
        // The oldest must be `(ROLLING_FRAMES + 30) - ROLLING_FRAMES + 1 = 31`.
        assert_eq!(h[0].0, 31.0);
        // Strictly monotonic (oldest → newest).
        for w in h.windows(2) {
            assert!(w[0].0 < w[1].0, "history must be in chronological order");
        }
    }

    #[test]
    fn quality_report_is_valid_shape_and_uses_milliseconds() {
        let mut p = Profiler::new();
        fake_frame(&mut p, 1_000.0);
        fake_frame(&mut p, 3_000.0);

        let report = p.quality_report_json(
            3,
            60,
            2,
            1.0 / 60.0,
            3,
            1.0,
            8.0,
            "{\"availability\":\"test\"}",
            "{\"ssgi_trace_backend\":\"test\"}",
        );
        assert!(report.starts_with("{\n"));
        assert!(report.ends_with("}\n"));
        assert!(report.contains("\"adapter\":{\"availability\":\"test\"}"));
        assert!(report.contains("\"present_mode\":\"auto-no-vsync\""));
        assert!(report.contains("\"uncapped\":true"));
        assert!(report.contains("\"cpu_frame_mean_ms\":2.000000"));
        assert!(report.contains("\"cpu_frame_p95_ms\":3.000000"));
        assert!(report.contains("\"wall_frame_mean_ms\":4.000000"));
        assert!(report.contains("\"gpu_timestamps_available\":false"));
    }
}
