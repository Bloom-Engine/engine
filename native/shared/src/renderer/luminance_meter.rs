//! #819 — a scene-luminance meter the game reads: `Renderer::scene_luminance(percentile)`.
//!
//! A game that sets its own exposure (a camera-like hybrid: physical settings plus a slow metered
//! correction) needs the scene's luminance before exposure. This meters the texture the
//! auto-exposure pass meters and the composite reads — the composite source of
//! `postfx_chain.rs` (HDR, TAA/upscale, depth of field, motion blur, SSS or CAS output, whichever
//! the settings make last), linear and not pre-exposed — whether auto-exposure is on or off.
//! The units are the engine's HDR units, not cd/m²: lights are artist-scaled, tuned for an
//! exposure of 1.0. The scene compose pass caps the composite source's luminance at 50, so a
//! brighter pixel is metered as 50.
//!
//! One compute workgroup samples a 64×64 grid of that texture and sorts the samples' luminance
//! into 128 log2 bins over 2^-12..2^20 (a quarter stop each; values outside count in the end
//! bins). Each bin also keeps its lowest and highest sample, so a percentile is placed between
//! the samples actually in its bin: a flat field reads back exactly, a gradient interpolates.
//! The 1.5 KB result is copied into a ring of three mappable buffers and mapped without a wait;
//! a frame or two later the newest finished copy is read. The percentile itself is computed on
//! the CPU, so any number of them cost nothing more.
//!
//! Nothing runs until the game first asks: the pipeline and buffers are made then, and the pass
//! records only while the game asked within the last `IDLE_FRAMES` frames. In split screen only
//! the first view is metered. The auto-exposure pass and its output are untouched.

use super::Renderer;
use crate::gpu;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Histogram bins.
pub(crate) const BINS: usize = 128;
/// log2 of the lowest and highest luminance the bins span.
pub(crate) const LOG_MIN: f64 = -12.0;
pub(crate) const LOG_MAX: f64 = 20.0;
/// A sample's place within its bin is kept in this many steps.
const STEPS: f64 = 65535.0;
/// Readback buffers in flight.
const RING: usize = 3;
/// The pass stops this many frames after the game last asked.
const IDLE_FRAMES: u64 = 120;
/// Bytes of one result: counts, lows and highs, one u32 per bin each.
const RESULT_BYTES: u64 = (3 * BINS * 4) as u64;

const SHADER: &str = r#"
const BINS: u32 = 128u;
const LOG_MIN: f32 = -12.0;
const LOG_MAX: f32 = 20.0;
const GRID: u32 = 64u;
const STEPS: f32 = 65535.0;

@group(0) @binding(0) var src: texture_2d<f32>;
// counts, then each bin's lowest and highest sample (its place in the bin, 0..STEPS)
@group(0) @binding(1) var<storage, read_write> result: array<u32>;

var<workgroup> counts: array<atomic<u32>, 128>;
var<workgroup> lows: array<atomic<u32>, 128>;
var<workgroup> highs: array<atomic<u32>, 128>;

@compute @workgroup_size(256)
fn cs_meter(@builtin(local_invocation_index) i: u32) {
    if (i < BINS) {
        atomicStore(&counts[i], 0u);
        atomicStore(&lows[i], 0xffffffffu);
        atomicStore(&highs[i], 0u);
    }
    workgroupBarrier();
    let size = textureDimensions(src);
    let per = GRID * GRID / 256u;
    for (var k = 0u; k < per; k = k + 1u) {
        let n = i * per + k;
        let g = vec2<u32>(n % GRID, n / GRID);
        let p = min(
            vec2<u32>((vec2<f32>(g) + 0.5) / f32(GRID) * vec2<f32>(size)),
            size - vec2<u32>(1u));
        let c = textureLoad(src, vec2<i32>(p), 0).rgb;
        var l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
        // negative and NaN count as the darkest bin
        if (!(l > 0.0)) {
            l = 0.0;
        }
        let t = clamp(
            (log2(max(l, 1e-30)) - LOG_MIN) / (LOG_MAX - LOG_MIN) * f32(BINS),
            0.0,
            f32(BINS) - 0.001);
        let bin = u32(t);
        let q = u32((t - f32(bin)) * STEPS);
        atomicAdd(&counts[bin], 1u);
        atomicMin(&lows[bin], q);
        atomicMax(&highs[bin], q);
    }
    workgroupBarrier();
    if (i < BINS) {
        result[i] = atomicLoad(&counts[i]);
        result[BINS + i] = atomicLoad(&lows[i]);
        result[2u * BINS + i] = atomicLoad(&highs[i]);
    }
}
"#;

/// One metered frame: per bin, the sample count and its lowest and highest sample's place in the
/// bin (0..`STEPS`).
#[derive(Clone, Debug)]
pub(crate) struct Histogram {
    counts: Vec<u32>,
    lows: Vec<u32>,
    highs: Vec<u32>,
}

impl Histogram {
    /// From the pass's result words (counts, lows, highs).
    pub(crate) fn from_words(words: &[u32]) -> Self {
        Self {
            counts: words[..BINS].to_vec(),
            lows: words[BINS..2 * BINS].to_vec(),
            highs: words[2 * BINS..3 * BINS].to_vec(),
        }
    }

    /// The luminance below which `percentile` (0..100) of the samples lie; None for no samples.
    /// Within its bin the value lies between the bin's lowest and highest sample.
    pub(crate) fn percentile(&self, percentile: f64) -> Option<f64> {
        let total: u64 = self.counts.iter().map(|&c| c as u64).sum();
        if total == 0 {
            return None;
        }
        let wanted = percentile.clamp(0.0, 100.0) / 100.0 * total as f64;
        let mut below = 0.0;
        let mut last = None;
        for (bin, &count) in self.counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let count = count as f64;
            if below + count >= wanted {
                return Some(self.value(bin, ((wanted - below) / count).clamp(0.0, 1.0)));
            }
            below += count;
            last = Some(bin);
        }
        last.map(|bin| self.value(bin, 1.0))
    }

    fn value(&self, bin: usize, along: f64) -> f64 {
        let low = self.lows[bin].min(self.highs[bin]) as f64 / STEPS;
        let high = self.highs[bin] as f64 / STEPS;
        let place = low + (high - low) * along;
        let stops = (LOG_MAX - LOG_MIN) / BINS as f64;
        (LOG_MIN + (bin as f64 + place) * stops).exp2()
    }
}

struct Readback {
    buffer: gpu::Buffer,
    in_flight: bool,
    mapped: Arc<AtomicBool>,
    /// the meter's frame it was recorded in
    frame: u64,
}

struct Gpu {
    pipeline: gpu::ComputePipeline,
    layout: gpu::BindGroupLayout,
    result: gpu::Buffer,
    readbacks: Vec<Readback>,
}

impl Gpu {
    fn new(device: &gpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("luminance_meter_layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(RESULT_BYTES),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("luminance_meter_pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("luminance_meter_shader"),
            source: gpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
            label: Some("luminance_meter_pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("cs_meter"),
            compilation_options: Default::default(),
            cache: None,
        });
        let result = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("luminance_meter_result"),
            size: RESULT_BYTES,
            usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readbacks = (0..RING)
            .map(|_| Readback {
                buffer: device.create_buffer(&gpu::BufferDescriptor {
                    label: Some("luminance_meter_readback"),
                    size: RESULT_BYTES,
                    usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                in_flight: false,
                mapped: Arc::new(AtomicBool::new(false)),
                frame: 0,
            })
            .collect();
        Self {
            pipeline,
            layout,
            result,
            readbacks,
        }
    }
}

/// The meter's state; see the module comment.
#[derive(Default)]
pub(crate) struct LuminanceMeter {
    gpu: Option<Gpu>,
    /// frames the renderer offered to meter (`record` calls)
    frame: u64,
    /// the frame the game last asked in
    asked: Option<u64>,
    newest: Option<Histogram>,
    newest_frame: u64,
    next: usize,
    /// the readback recorded this frame, mapped by `after_submit`
    recorded: Option<usize>,
}

impl LuminanceMeter {
    fn armed(&self) -> bool {
        self.asked
            .is_some_and(|asked| self.frame.saturating_sub(asked) <= IDLE_FRAMES)
    }

    /// Meter `src` this frame if the game asked lately. Call once a frame, at the auto-exposure
    /// pass, with the composite source.
    pub(crate) fn record(
        &mut self,
        device: &gpu::Device,
        encoder: &mut gpu::CommandEncoder,
        src: &gpu::TextureView,
    ) {
        self.frame += 1;
        self.recorded = None;
        self.collect(device);
        if !self.armed() {
            return;
        }
        let made = self.gpu.get_or_insert_with(|| Gpu::new(device));
        let slot = self.next;
        if made.readbacks[slot].in_flight {
            // the GPU is more than the ring behind: skip, the value just stays a frame older
            return;
        }
        // made each metered frame: the composite source changes with settings and resizes
        let bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("luminance_meter_bg"),
            layout: &made.layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(src),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: made.result.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("luminance_meter_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&made.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let readback = &mut made.readbacks[slot];
        encoder.copy_buffer_to_buffer(&made.result, 0, &readback.buffer, 0, RESULT_BYTES);
        readback.frame = self.frame;
        self.recorded = Some(slot);
        self.next = (slot + 1) % RING;
    }

    /// Map this frame's copy, after the submission that carries it.
    pub(crate) fn after_submit(&mut self) {
        let (Some(slot), Some(made)) = (self.recorded.take(), self.gpu.as_mut()) else {
            return;
        };
        let readback = &mut made.readbacks[slot];
        let mapped = readback.mapped.clone();
        readback.in_flight = true;
        readback
            .buffer
            .slice(..)
            .map_async(gpu::MapMode::Read, move |result| {
                // on an error the slot stays in flight and the ring goes on with the others
                if result.is_ok() {
                    mapped.store(true, Ordering::Release);
                }
            });
    }

    /// Take in every finished copy; the newest frame's becomes the reading. Never waits.
    fn collect(&mut self, device: &gpu::Device) {
        let Some(made) = self.gpu.as_mut() else {
            return;
        };
        let _ = device.poll(gpu::PollType::Poll);
        for readback in &mut made.readbacks {
            if !readback.in_flight || !readback.mapped.load(Ordering::Acquire) {
                continue;
            }
            if readback.frame > self.newest_frame {
                let view = readback.buffer.slice(..).get_mapped_range();
                let words: Vec<u32> = view
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                drop(view);
                self.newest = Some(Histogram::from_words(&words));
                self.newest_frame = readback.frame;
            }
            readback.buffer.unmap();
            readback.in_flight = false;
            readback.mapped.store(false, Ordering::Release);
        }
    }

    /// The game asks: the newest reading's percentile, None until one has come back. Asking keeps
    /// the meter running; asking after it went idle drops the old reading first.
    pub(crate) fn read(&mut self, device: &gpu::Device, percentile: f64) -> Option<f64> {
        if !self.armed() {
            self.newest = None;
        }
        self.asked = Some(self.frame);
        self.collect(device);
        self.newest.as_ref()?.percentile(percentile)
    }

    /// How many frames old the newest reading is; None without one.
    pub(crate) fn age(&self) -> Option<u64> {
        self.newest
            .as_ref()
            .map(|_| self.frame.saturating_sub(self.newest_frame))
    }
}

impl Renderer {
    /// #819 — the scene's luminance before exposure at `percentile` (0..100; 50 is the median),
    /// in the engine's linear HDR units (not cd/m²), from a frame or two ago; None until a
    /// reading has come back (the first call starts the meter). Works with auto-exposure on or
    /// off; the meter stops 120 frames after the last call. Readings top out at 50, the scene
    /// compose pass's luminance cap.
    pub fn scene_luminance(&mut self, percentile: f64) -> Option<f64> {
        self.luminance_meter.read(&self.device, percentile)
    }

    /// How many frames old `scene_luminance`'s reading is; None without one.
    pub fn scene_luminance_age(&self) -> Option<u64> {
        self.luminance_meter.age()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn histogram(samples: &[f64]) -> Histogram {
        let mut words = vec![0u32; 3 * BINS];
        for w in &mut words[BINS..2 * BINS] {
            *w = u32::MAX;
        }
        for &l in samples {
            // as the shader sorts them
            let t = ((l.max(1e-30).log2() - LOG_MIN) / (LOG_MAX - LOG_MIN) * BINS as f64)
                .clamp(0.0, BINS as f64 - 0.001);
            let bin = t as usize;
            let q = ((t - bin as f64) * STEPS) as u32;
            words[bin] += 1;
            words[BINS + bin] = words[BINS + bin].min(q);
            words[2 * BINS + bin] = words[2 * BINS + bin].max(q);
        }
        Histogram::from_words(&words)
    }

    #[test]
    fn a_flat_field_reads_back_exactly() {
        let h = histogram(&[3.0; 4096]);
        for p in [0.0, 25.0, 50.0, 100.0] {
            let got = h.percentile(p).unwrap();
            assert!((got / 3.0 - 1.0).abs() < 1e-3, "p{p}: {got}");
        }
    }

    #[test]
    fn percentiles_follow_a_gradient_and_keep_their_order() {
        // 2^-6 .. 2^6, evenly in stops
        let samples: Vec<f64> = (0..4096)
            .map(|i| (-6.0 + 12.0 * (i as f64 + 0.5) / 4096.0).exp2())
            .collect();
        let h = histogram(&samples);
        let mut last = 0.0;
        for p in [1.0, 10.0, 25.0, 50.0, 75.0, 90.0, 99.0] {
            let got = h.percentile(p).unwrap();
            let want = (-6.0 + 12.0 * p / 100.0).exp2();
            assert!((got / want - 1.0).abs() < 0.03, "p{p}: {got} vs {want}");
            assert!(got > last, "p{p} not above the one below");
            last = got;
        }
    }

    #[test]
    fn nothing_metered_reads_none() {
        assert!(histogram(&[]).percentile(50.0).is_none());
    }

    #[test]
    fn values_outside_the_range_land_in_the_end_bins() {
        let h = histogram(&[0.0, 1e-9, 1e9, f64::INFINITY]);
        assert!(h.percentile(0.0).unwrap() <= LOG_MIN.exp2() * 1.2);
        assert!(h.percentile(100.0).unwrap() >= LOG_MAX.exp2() * 0.8);
    }

    #[test]
    fn the_meter_is_idle_until_asked() {
        let m = LuminanceMeter::default();
        assert!(!m.armed());
        assert!(m.age().is_none());
    }
}
