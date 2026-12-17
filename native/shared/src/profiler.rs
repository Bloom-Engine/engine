//! Frame profiler: CPU phase timings + optional GPU timestamp queries.
//!
//! Disabled by default (zero overhead when `enabled == false`). Enable at
//! runtime via `Profiler::set_enabled(true)` — typically wired to a FFI
//! setter so games can toggle it from TS.
//!
//! CPU side: `begin("label")` / `end("label")` stacks around the phase.
//! GPU side: create pipeline using `timestamp_writes_for(&mut encoder, "label")`
//! and plug the returned `RenderPassTimestampWrites` into the pass descriptor.
//! GPU timestamps require the `TIMESTAMP_QUERY` device feature (opt-in at
//! device creation). When the feature is unavailable the GPU path no-ops
//! and only CPU numbers are reported.
//!
//! At `frame_end()` the profiler copies per-frame samples into a rolling
//! window (default 120 frames) and computes averages. `summary()` returns
//! a human-readable table.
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

/// The browser's timestamp readbacks, a ring of this many (`Profiler::read_timestamps_later`),
/// and the states of one: free, waiting for its map, mapped, or its map failed.
#[cfg(target_arch = "wasm32")]
const READBACKS: usize = 3;
#[cfg(target_arch = "wasm32")]
const FREE: u8 = 0;
#[cfg(target_arch = "wasm32")]
const MAPPING: u8 = 1;
#[cfg(target_arch = "wasm32")]
const MAPPED: u8 = 2;
#[cfg(target_arch = "wasm32")]
const FAILED: u8 = 3;

/// One frame's timestamps on their way back in a browser.
#[cfg(target_arch = "wasm32")]
struct Readback {
    buffer: gpu::Buffer,
    state: std::sync::Arc<std::sync::atomic::AtomicU8>,
    pending: Vec<(&'static str, u32, u32)>,
    count: u32,
}

pub struct Profiler {
    pub enabled: bool,
    pub gpu_enabled: bool,
    /// This engine's [`serial_passes`], where set (`set_serial_passes`).
    serial: Option<bool>,

    open_cpu: HashMap<&'static str, CpuSample>,
    frame: Vec<FrameSample>,
    rolling: HashMap<&'static str, RollingStats>,
    frame_count: u64,

    // GPU timestamp query state
    query_set: Option<gpu::QuerySet>,
    resolve_buffer: Option<gpu::Buffer>,
    readback_buffer: Option<gpu::Buffer>,
    /// In a browser a poll cannot wait: each frame's timestamps go to one of these, and a later
    /// frame reads them once the browser has mapped the buffer (`read_timestamps_later`).
    #[cfg(target_arch = "wasm32")]
    readbacks: Vec<Readback>,
    /// The ring slot this frame's `resolve` copied into, if one was free.
    #[cfg(target_arch = "wasm32")]
    copied: Option<usize>,
    timestamp_period_ns: f32,
    next_query: u32,
    // label -> (begin_index, end_index)
    pending_gpu: Vec<(&'static str, u32, u32)>,
    /// One-shot warning guard for GPU timestamp-pair exhaustion.
    budget_warned: bool,

    /// Phase 8 — last `ROLLING_FRAMES` frame totals (sum of all
    /// samples in `frame` at frame_end), in microseconds. Ring
    /// buffer indexed by `histogram_idx`; consumers pass through
    /// `bloom_profiler_frame_history` and render a bar chart.
    frame_total_cpu_us: [f64; ROLLING_FRAMES],
    frame_total_gpu_us: [f64; ROLLING_FRAMES],
    histogram_idx: usize,
    histogram_filled: usize,

    /// This frame's CPU phase spans (start, end), for the frame total:
    /// phases nest (`queue_submit` runs inside `render_total`), so the
    /// total is the time covered by any phase, not the sum of them.
    cpu_spans: Vec<(Instant, Instant)>,
    /// This frame's GPU busy time: the union of every pass interval.
    /// Passes overlap on tile-based GPUs (the next pass's vertex work
    /// starts while the previous pass's fragments run), so a sum
    /// counts the same GPU time several times.
    gpu_union_us: Option<f64>,
}

/// Total length covered by a set of (start, end) intervals, overlaps
/// counted once.
fn union_length(mut spans: Vec<(u64, u64)>) -> u64 {
    spans.retain(|(b, e)| e > b);
    spans.sort_unstable();
    let mut total = 0;
    let mut current: Option<(u64, u64)> = None;
    for (b, e) in spans {
        match current {
            Some((cb, ce)) if b <= ce => current = Some((cb, ce.max(e))),
            Some((cb, ce)) => {
                total += ce - cb;
                current = Some((b, e));
            }
            None => current = Some((b, e)),
        }
    }
    if let Some((cb, ce)) = current {
        total += ce - cb;
    }
    total
}

/// Split GPU busy time between the passes that were running, so the parts add
/// up to the whole.
///
/// On a tile-based GPU a pass's interval runs from the start of its vertex
/// work to the end of its fragment work, and the next pass's vertex work starts
/// before that. Interval lengths therefore overlap and sum to several times the
/// frame. Here every instant is divided evenly between the intervals covering
/// it: the results sum to [`union_length`] of the same intervals, and a pass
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
    gpu: [f64; ROLLING_FRAMES],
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
            gpu: [0.0; ROLLING_FRAMES],
            has_gpu: false,
            idx: 0,
            filled: 0,
            last_frame: 0,
        }
    }
    fn push(&mut self, cpu: f64, gpu: Option<f64>) {
        self.cpu[self.idx] = cpu;
        if let Some(g) = gpu {
            self.gpu[self.idx] = g;
            self.has_gpu = true;
        }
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
        if !self.has_gpu || self.filled == 0 {
            return None;
        }
        let sum: f64 = self.gpu.iter().take(self.filled).sum();
        Some(sum / self.filled as f64)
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
            rolling: HashMap::new(),
            frame_count: 0,
            query_set: None,
            resolve_buffer: None,
            readback_buffer: None,
            #[cfg(target_arch = "wasm32")]
            readbacks: Vec::new(),
            #[cfg(target_arch = "wasm32")]
            copied: None,
            timestamp_period_ns: 1.0,
            next_query: 0,
            pending_gpu: Vec::new(),
            budget_warned: false,
            frame_total_cpu_us: [0.0; ROLLING_FRAMES],
            frame_total_gpu_us: [0.0; ROLLING_FRAMES],
            histogram_idx: 0,
            histogram_filled: 0,
            cpu_spans: Vec::new(),
            gpu_union_us: None,
        }
    }

    /// Call after device creation. If the device supports `TIMESTAMP_QUERY`,
    /// allocates the query set + readback buffer so GPU timings become available.
    pub fn init_gpu(&mut self, device: &gpu::Device, queue: &gpu::Queue) {
        if !device.features().contains(gpu::Features::TIMESTAMP_QUERY) {
            return;
        }
        let query_set = device.create_query_set(&gpu::QuerySetDescriptor {
            label: Some("bloom_profiler_queryset"),
            ty: gpu::QueryType::Timestamp,
            count: MAX_GPU_PAIRS * 2,
        });
        let resolve_size = (MAX_GPU_PAIRS as u64) * 2 * 8;
        let resolve_buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("bloom_profiler_resolve"),
            size: resolve_size,
            usage: gpu::BufferUsages::QUERY_RESOLVE | gpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("bloom_profiler_readback"),
            size: resolve_size,
            usage: gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.query_set = Some(query_set);
        self.resolve_buffer = Some(resolve_buffer);
        self.readback_buffer = Some(readback_buffer);
        #[cfg(target_arch = "wasm32")]
        {
            self.readbacks = (0..READBACKS)
                .map(|_| Readback {
                    buffer: device.create_buffer(&gpu::BufferDescriptor {
                        label: Some("bloom_profiler_readback_ring"),
                        size: resolve_size,
                        usage: gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    state: Default::default(),
                    pending: Vec::new(),
                    count: 0,
                })
                .collect();
        }
        self.timestamp_period_ns = queue.get_timestamp_period();
        self.gpu_enabled = true;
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
            self.frame_total_gpu_us = [0.0; ROLLING_FRAMES];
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
            self.frame.push(FrameSample {
                label,
                cpu_us: us,
                gpu_us: None,
            });
        }
    }

    /// Reserve a pair of GPU timestamp slot indices for the given label.
    /// Callers combine the returned indices with `query_set()` to build a
    /// `RenderPassTimestampWrites` for the pass descriptor. Returns None
    /// when profiling or GPU queries are disabled, or when no slots remain.
    pub fn reserve_gpu_pair(&mut self, label: &'static str) -> Option<(u32, u32)> {
        if !self.enabled || !self.gpu_enabled {
            return None;
        }
        self.query_set.as_ref()?;
        if self.next_query + 2 > MAX_GPU_PAIRS * 2 {
            if !self.budget_warned {
                self.budget_warned = true;
                eprintln!(
                    "bloom profiler: GPU timestamp budget ({} pairs) exhausted — later passes report CPU time only",
                    MAX_GPU_PAIRS
                );
            }
            return None;
        }
        let begin = self.next_query;
        let end = self.next_query + 1;
        self.next_query += 2;
        self.pending_gpu.push((label, begin, end));
        Some((begin, end))
    }

    pub fn query_set(&self) -> Option<&gpu::QuerySet> {
        self.query_set.as_ref()
    }

    /// Convenience: build a `RenderPassTimestampWrites` for a pass in one call.
    /// Returns None when GPU queries are disabled — the caller should plug
    /// the returned `Option` straight into `RenderTargets.timestamps`.
    pub fn pass_timestamp_writes(
        &mut self,
        label: &'static str,
    ) -> Option<gpu::RenderPassTimestampWrites<'_>> {
        let (b, e) = self.reserve_gpu_pair(label)?;
        let qs = self.query_set.as_ref()?;
        Some(gpu::RenderPassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(b),
            end_of_pass_write_index: Some(e),
        })
    }

    /// Same as `pass_timestamp_writes` but for a compute pass descriptor.
    pub fn compute_pass_timestamp_writes(
        &mut self,
        label: &'static str,
    ) -> Option<gpu::ComputePassTimestampWrites<'_>> {
        let (b, e) = self.reserve_gpu_pair(label)?;
        let qs = self.query_set.as_ref()?;
        Some(gpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(b),
            end_of_pass_write_index: Some(e),
        })
    }

    /// Resolve any pending GPU queries into the readback buffer. Call once
    /// per frame, after all passes are encoded and before submit.
    pub fn resolve(&mut self, encoder: &mut gpu::CommandEncoder) {
        if !self.enabled || !self.gpu_enabled || self.next_query == 0 {
            return;
        }
        let (Some(qs), Some(resolve)) = (&self.query_set, &self.resolve_buffer) else {
            return;
        };
        encoder.resolve_query_set(qs, 0..self.next_query, resolve, 0);
        let byte_count = (self.next_query as u64) * 8;
        // In a browser: a buffer still waiting for its map, or mapped and not yet read, cannot be
        // copied to; without a free one this frame's timestamps are not kept.
        #[cfg(target_arch = "wasm32")]
        {
            use std::sync::atomic::Ordering::Acquire;
            self.copied = self
                .readbacks
                .iter()
                .position(|r| r.state.load(Acquire) == FREE);
            if let Some(slot) = self.copied {
                let to = &self.readbacks[slot].buffer;
                encoder.copy_buffer_to_buffer(resolve, 0, to, 0, byte_count);
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(readback) = &self.readback_buffer {
            encoder.copy_buffer_to_buffer(resolve, 0, readback, 0, byte_count);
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
            self.open_cpu.clear();
            self.cpu_spans.clear();
            self.gpu_union_us = None;
            self.next_query = 0;
            self.pending_gpu.clear();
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

        #[cfg(target_arch = "wasm32")]
        self.read_timestamps_later();
        #[cfg(not(target_arch = "wasm32"))]
        if self.gpu_enabled && self.next_query > 0 {
            if let Some(readback) = &self.readback_buffer {
                let byte_count = (self.next_query as u64) * 8;
                let slice = readback.slice(0..byte_count);
                slice.map_async(gpu::MapMode::Read, |_| {});
                let _ = device.poll(gpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                });
                let data = slice.get_mapped_range().to_vec();
                readback.unmap();
                let pending = std::mem::take(&mut self.pending_gpu);
                self.apply_timestamps(&data, &pending);
                self.pending_gpu = pending;
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = device;

        self.frame_end_cpu();
    }

    /// Folds one frame's resolved timestamps (`data`, 8 bytes a query) into this frame's samples.
    fn apply_timestamps(&mut self, data: &[u8], pending: &[(&'static str, u32, u32)]) {
        let period = self.timestamp_period_ns as f64;
        // A label can cover several passes (the bloom mip chain), and
        // on tile-based GPUs consecutive passes overlap.
        let mut labels = Vec::with_capacity(pending.len());
        let mut all = Vec::with_capacity(pending.len());
        for (label, b, e) in pending {
            let bo = (*b as usize) * 8;
            let eo = (*e as usize) * 8;
            if eo + 8 > data.len() {
                continue;
            }
            let bt = u64::from_le_bytes(data[bo..bo + 8].try_into().unwrap());
            let et = u64::from_le_bytes(data[eo..eo + 8].try_into().unwrap());
            // an unwritten end (an empty pass on some drivers) reads 0
            if et <= bt {
                continue;
            }
            labels.push(*label);
            all.push((bt, et));
        }
        let ticks_to_us = |t: f64| t * period / 1000.0;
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
            self.gpu_union_us = Some(ticks_to_us(union_length(all) as f64));
        }
        for s in self.frame.iter_mut() {
            if let Some(us) = by_label.remove(s.label) {
                s.gpu_us = Some(us);
            }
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

    /// In a browser: hands this frame's ring slot its labels and asks for its map; then reads every
    /// slot the browser has mapped since (a frame or more old) into this frame's samples. A poll
    /// cannot wait there, so a read as `frame_end` does it natively would find no data.
    #[cfg(target_arch = "wasm32")]
    fn read_timestamps_later(&mut self) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        if !self.gpu_enabled {
            return;
        }
        if let Some(slot) = self.copied.take() {
            let readback = &mut self.readbacks[slot];
            readback.pending = std::mem::take(&mut self.pending_gpu);
            readback.count = self.next_query;
            readback.state.store(MAPPING, Release);
            let state = readback.state.clone();
            readback
                .buffer
                .slice(0..(readback.count as u64) * 8)
                .map_async(gpu::MapMode::Read, move |result| {
                    state.store(if result.is_ok() { MAPPED } else { FAILED }, Release);
                });
        }
        for slot in 0..self.readbacks.len() {
            match self.readbacks[slot].state.load(Acquire) {
                MAPPED => {
                    let readback = &mut self.readbacks[slot];
                    let slice = readback.buffer.slice(0..(readback.count as u64) * 8);
                    let data = slice.get_mapped_range().to_vec();
                    readback.buffer.unmap();
                    let pending = std::mem::take(&mut readback.pending);
                    self.apply_timestamps(&data, &pending);
                    let state = &self.readbacks[slot].state;
                    let _ = state.compare_exchange(MAPPED, FREE, AcqRel, Acquire);
                }
                FAILED => {
                    self.readbacks[slot].pending.clear();
                    self.readbacks[slot].state.store(FREE, Release);
                }
                _ => {}
            }
        }
    }

    /// CPU-only end-of-frame: histogram update + drain into rolling.
    /// Split out so tests don't need a gpu::Device. Production
    /// callers go through `frame_end` which handles GPU readback
    /// first and then delegates here.
    fn frame_end_cpu(&mut self) {
        // Phase 8 — sum the per-pass samples into a per-frame total
        // for the histogram before draining. CPU sums every sample;
        // GPU sums only those with timestamps (rest have None).
        // Totals are the time covered by the frame's phases and passes
        // (they nest and overlap); samples without spans (tests) add up.
        let mut frame_cpu = 0.0;
        let mut frame_gpu = 0.0;
        for s in &self.frame {
            frame_cpu += s.cpu_us;
            if let Some(g) = s.gpu_us {
                frame_gpu += g;
            }
        }
        if let Some(origin) = self.cpu_spans.iter().map(|(b, _)| *b).min() {
            let ns = |t: Instant| t.duration_since(origin).as_nanos() as u64;
            let spans = self
                .cpu_spans
                .drain(..)
                .map(|(b, e)| (ns(b), ns(e)))
                .collect();
            frame_cpu = union_length(spans) as f64 / 1000.0;
        }
        if let Some(g) = self.gpu_union_us.take() {
            frame_gpu = g;
        }
        self.frame_total_cpu_us[self.histogram_idx] = frame_cpu;
        self.frame_total_gpu_us[self.histogram_idx] = frame_gpu;
        self.histogram_idx = (self.histogram_idx + 1) % ROLLING_FRAMES;
        self.histogram_filled = (self.histogram_filled + 1).min(ROLLING_FRAMES);

        let fc = self.frame_count;
        for s in self.frame.drain(..) {
            let entry = self
                .rolling
                .entry(s.label)
                .or_insert_with(RollingStats::new);
            entry.push(s.cpu_us, s.gpu_us);
            entry.last_frame = fc;
        }
        // Drop entries that have not reported for several windows so a
        // disabled feature's passes leave the map instead of lingering.
        self.rolling
            .retain(|_, s| fc.saturating_sub(s.last_frame) <= (4 * ROLLING_FRAMES) as u64);
        self.open_cpu.clear();
        self.next_query = 0;
        self.pending_gpu.clear();
        self.frame_count = self.frame_count.wrapping_add(1);
    }

    /// Phase 8 — frame-history snapshot for the overlay's bar chart.
    /// Returns `(cpu_us, gpu_us)` pairs in chronological order, oldest
    /// first, exactly `ROLLING_FRAMES.min(filled)` entries long.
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
            out.push((self.frame_total_cpu_us[idx], self.frame_total_gpu_us[idx]));
        }
        out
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
        self.avg_history(|(cpu, _)| cpu)
    }

    /// Average GPU frame time where available: the time the frame's
    /// timed passes kept the GPU busy (overlapping passes once).
    pub fn avg_frame_gpu_us(&self) -> f64 {
        self.avg_history(|(_, gpu)| gpu)
    }

    fn avg_history(&self, pick: impl Fn((f64, f64)) -> f64) -> f64 {
        let h = self.frame_history();
        if h.is_empty() {
            return 0.0;
        }
        h.iter().map(|&f| pick(f)).sum::<f64>() / h.len() as f64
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
        let gpu = quality_stats_ms(history.iter().map(|(_, gpu)| *gpu));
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
        assert!((total - union_length(spans.to_vec()) as f64).abs() < 1e-9);
    }

    #[test]
    fn union_length_counts_overlaps_once() {
        assert_eq!(union_length(vec![]), 0);
        assert_eq!(union_length(vec![(10, 20)]), 10);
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
        assert_eq!(union_length(bloom), 1077 - 270);
        // disjoint, nested and empty/inverted spans
        assert_eq!(
            union_length(vec![(0, 10), (20, 30), (22, 25), (40, 40), (50, 45)]),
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
