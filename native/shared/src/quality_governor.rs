//! The quality governor (issue #769): on a phone, tablet or TV it holds a frame-time target by
//! changing a few settings one step at a time, and backs off when the device heats up.
//!
//! It starts from what the device class chose (`device_class`) and moves five knobs:
//!
//! - render scale, in steps of about 10%, between the class's floor and 1.0 (native output);
//! - virtual geometry's error threshold, doubled per step up to `GEOMETRY_ERROR_MAX_FACTOR` x
//!   the class's, only while virtual geometry is on (`Governor::set_geometry_active`);
//! - bloom, on or off;
//! - shadows, on or off;
//! - output scale (the swapchain), in steps of about 15% down to `MIN_OUTPUT_SCALE`. A change
//!   recreates the swapchain, so after one the governor holds `OUTPUT_HOLD_S`.
//!
//! **Down**, when the smoothed frame time is over `DOWN_AT` x target (after `DOWN_COOLDOWN_S`):
//! the first of these that applies: render scale back to where the class started it, then
//! further down to the floor, then coarser virtual geometry, bloom off, shadows off, output
//! scale down.
//!
//! **Up**, when the smoothed frame time has stayed under `UP_AT` x target for `UP_HOLD_S`
//! (and `UP_COOLDOWN_S` after the last step): the reverse: output scale up, shadows on, bloom on,
//! finer virtual geometry (each only back to where the class started), then render scale up
//! towards 1.0.
//!
//! **A step that buys nothing is undone.** When a render-scale step down has not made the
//! frame at least `MIN_GAIN` faster, the scene is not limited by its pixels there (a phone
//! drawing many triangles is limited by its vertices and binning): the step is taken back and
//! render scale is left out of the steps down for `NO_GAIN_HOLD_S`. Measured on a Pixel 4a
//! with the Sponza scene, the render scale went from 0.67 to 0.40 and the main pass stayed at
//! 11.6 ms. Such a frame is what the geometry rung is for: it comes next. A geometry step
//! that buys nothing is undone and held out the same way.
//!
//! The time is the GPU's busy time of a frame where the device has timestamp queries (the GPU
//! frame clock, `Profiler::set_gpu_frame_clock`: read a few frames late, never waited for; it
//! reads lower than the profiler's blocking number, which lets the GPU clock down), else the
//! frame's wall time, smoothed with an EMA. The first
//! `GRACE_S` after the start, and any frame longer than `HITCH_FACTOR` x target (a load, a
//! pipeline compile), are not counted.
//!
//! Thermal: a reading at most once a second (Android's AThermal, Apple's thermalState). A
//! headroom of `HOT_HEADROOM` or more, or a state of serious or worse, takes a step down at
//! once and caps the steps up at where that leaves the knobs; it takes another every
//! `HOT_STEP_S` while the device stays hot. A critical state also halves a 60 fps target to 30.
//! After `COOL_HOLD_S` of cool readings the cap is lifted.
//!
//! A knob the game set itself (`quality_pins`) is never moved.

use crate::quality_pins::{Knob, Pins};

pub const DOWN_AT: f32 = 0.92;
pub const UP_AT: f32 = 0.70;
pub const DOWN_COOLDOWN_S: f32 = 0.5;
pub const UP_COOLDOWN_S: f32 = 3.0;
pub const UP_HOLD_S: f32 = 2.0;
pub const OUTPUT_HOLD_S: f32 = 10.0;
pub const GRACE_S: f32 = 3.0;
pub const HITCH_FACTOR: f32 = 4.0;
pub const MIN_GAIN: f32 = 0.03;
pub const NO_GAIN_HOLD_S: f32 = 30.0;
pub const HOT_HEADROOM: f32 = 0.85;
pub const COOL_HEADROOM: f32 = 0.70;
pub const HOT_STEP_S: f32 = 10.0;
pub const COOL_HOLD_S: f32 = 30.0;
/// The full pace is given up for half only after missing it this long with the knobs at the
/// class's start (or below).
pub const HALF_PACE_AFTER_S: f32 = 2.0;
/// Back to the full pace only after this long at half pace with the frame under `FULL_PACE_MS`.
pub const FULL_PACE_AFTER_S: f32 = 10.0;
pub const FULL_PACE_MS: f32 = 12.0;
const EMA_ALPHA: f32 = 0.1;
/// Frames after a step before its effect is judged (the EMA's window).
const SETTLE_FRAMES: u32 = 12;
/// Virtual geometry's error threshold goes up to this many times the class's (2 px on the
/// low class: 8 px).
pub const GEOMETRY_ERROR_MAX_FACTOR: f32 = 4.0;

/// The knobs' values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub render_scale: f32,
    pub output_scale: f32,
    pub bloom: bool,
    pub shadows: bool,
    /// Virtual geometry's projected-error threshold, in render pixels (larger is coarser).
    pub geometry_error: f32,
    /// Frames a second the governor paces to: the display's rate (60) or half of it (30).
    pub pace_hz: f32,
}

/// The floors the governor may go to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Floors {
    pub render_scale: f32,
    pub output_scale: f32,
}

fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

/// What the governor needs to change the renderer.
pub trait GovernorSink {
    fn set_render_scale(&mut self, scale: f32);
    fn set_output_scale(&mut self, scale: f32);
    fn set_bloom_enabled(&mut self, on: bool);
    fn set_shadows_enabled(&mut self, on: bool);
    fn set_virtual_geometry_error_pixels(&mut self, pixels: f32);
    /// Hold frames to `hz` (the engine's frame pacing); 0 = the display's own rate.
    fn set_frame_pacing(&mut self, hz: f32);
    /// Whether virtual geometry is on, so that its error threshold changes anything.
    fn virtual_geometry_active(&self) -> bool {
        false
    }
}

/// Make `to` from `from`, each knob unless the game pinned it.
pub fn apply(from: &State, to: &State, pins: &Pins, sink: &mut impl GovernorSink) {
    if to.render_scale != from.render_scale && !pins.is_pinned(Knob::RenderScale) {
        sink.set_render_scale(to.render_scale);
    }
    if to.output_scale != from.output_scale && !pins.is_pinned(Knob::OutputScale) {
        sink.set_output_scale(to.output_scale);
    }
    if to.bloom != from.bloom && !pins.is_pinned(Knob::Bloom) {
        sink.set_bloom_enabled(to.bloom);
    }
    if to.shadows != from.shadows && !pins.is_pinned(Knob::Shadows) {
        sink.set_shadows_enabled(to.shadows);
    }
    if to.geometry_error != from.geometry_error && !pins.is_pinned(Knob::VirtualGeometryError) {
        sink.set_virtual_geometry_error_pixels(to.geometry_error);
    }
    if to.pace_hz != from.pace_hz && !pins.is_pinned(Knob::FramePacing) {
        sink.set_frame_pacing(if to.pace_hz >= FULL_HZ {
            0.0
        } else {
            to.pace_hz
        });
    }
}

/// The display's rate the governor assumes as the full pace, and the half pace.
pub const FULL_HZ: f32 = 60.0;
pub const HALF_HZ: f32 = 30.0;

/// A thermal reading: the state on Apple's 0..3 scale and Android's headroom where known.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Thermal {
    pub state: Option<u32>,
    pub headroom: Option<f32>,
}

impl Thermal {
    fn hot(&self) -> bool {
        self.state.is_some_and(|s| s >= 2) || self.headroom.is_some_and(|h| h >= HOT_HEADROOM)
    }
    fn cool(&self) -> bool {
        self.state.map_or(true, |s| s < 2) && self.headroom.map_or(true, |h| h < COOL_HEADROOM)
    }
    fn critical(&self) -> bool {
        self.state.is_some_and(|s| s >= 3) || self.headroom.is_some_and(|h| h >= 1.0)
    }
}

/// Why the governor stepped, for the quality log line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Slow,
    Headroom,
    Hot,
    NoGain,
}

impl Why {
    pub const fn label(self) -> &'static str {
        match self {
            Why::Slow => "over its frame time",
            Why::Headroom => "frame time to spare",
            Why::Hot => "device hot",
            Why::NoGain => "the step bought nothing",
        }
    }
}

/// A step the governor took.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub from: State,
    pub to: State,
    pub why: Why,
    /// The smoothed frame time when it was taken.
    pub ms: f32,
}

impl Step {
    pub fn knob(&self) -> Option<Knob> {
        changed(&self.from, &self.to)
    }
}

fn changed(a: &State, b: &State) -> Option<Knob> {
    if a.pace_hz != b.pace_hz {
        Some(Knob::FramePacing)
    } else if a.output_scale != b.output_scale {
        Some(Knob::OutputScale)
    } else if a.shadows != b.shadows {
        Some(Knob::Shadows)
    } else if a.bloom != b.bloom {
        Some(Knob::Bloom)
    } else if a.geometry_error != b.geometry_error {
        Some(Knob::VirtualGeometryError)
    } else if a.render_scale != b.render_scale {
        Some(Knob::RenderScale)
    } else {
        None
    }
}

pub struct Governor {
    pub state: State,
    pub start: State,
    pub floors: Floors,
    /// The highest pace allowed: the game's frame-rate ceiling, and half of it while the
    /// device is critically hot.
    pub ceiling_hz: f32,
    /// The game's ceiling (`setTargetFPS`), before thermal halving.
    pub asked_hz: f32,
    /// While hot: the knobs may not go up past this.
    pub cap: Option<State>,
    ema_ms: f32,
    ema_frames: u32,
    age_s: f32,
    since_step_s: f32,
    below_s: f32,
    held_s: f32,
    hot_s: f32,
    cool_s: f32,
    /// A render-scale or geometry step down waiting to be judged: the smoothed time before it.
    judging: Option<(Step, f32)>,
    /// Render scale bought nothing: left out of the steps down for this long.
    render_no_gain_s: f32,
    /// Coarser geometry bought nothing: left out of the steps down for this long.
    geometry_no_gain_s: f32,
    /// Virtual geometry is on: its error threshold is a rung of the ladder.
    geometry_active: bool,
    /// How long the frame has been over its target / under `FULL_PACE_MS` at half pace.
    slow_s: f32,
    comfortable_s: f32,
}

impl Governor {
    /// `ceiling_hz`: the game's frame-rate ceiling (`setTargetFPS`; 0 or more than the
    /// display's rate: the display's rate). The governor starts at the full pace.
    pub fn new(start: State, floors: Floors, ceiling_hz: f32) -> Self {
        let ceiling = if ceiling_hz <= 0.0 {
            FULL_HZ
        } else {
            ceiling_hz.min(FULL_HZ)
        };
        let start = State {
            pace_hz: if ceiling >= FULL_HZ { FULL_HZ } else { HALF_HZ },
            ..start
        };
        Self {
            state: start,
            start,
            floors,
            ceiling_hz: ceiling,
            asked_hz: ceiling,
            cap: None,
            ema_ms: 0.0,
            ema_frames: 0,
            age_s: 0.0,
            since_step_s: 0.0,
            below_s: 0.0,
            held_s: 0.0,
            hot_s: 0.0,
            cool_s: 0.0,
            judging: None,
            render_no_gain_s: 0.0,
            geometry_no_gain_s: 0.0,
            geometry_active: false,
            slow_s: 0.0,
            comfortable_s: 0.0,
        }
    }

    pub fn target_ms(&self) -> f32 {
        1000.0 / self.state.pace_hz.max(1.0)
    }

    pub fn smoothed_ms(&self) -> f32 {
        self.ema_ms
    }

    /// Whether virtual geometry is on. Off, its rung is skipped: a coarser threshold would buy
    /// nothing.
    pub fn set_geometry_active(&mut self, active: bool) {
        self.geometry_active = active;
    }

    /// The coarsest error threshold the governor goes to.
    fn geometry_error_max(&self) -> f32 {
        self.start.geometry_error * GEOMETRY_ERROR_MAX_FACTOR
    }

    fn geometry_ok(&self, pins: &Pins) -> bool {
        self.geometry_active
            && self.start.geometry_error > 0.0
            && !pins.is_pinned(Knob::VirtualGeometryError)
    }

    /// The next state down, `None` at the bottom.
    fn down(&self, pins: &Pins) -> Option<State> {
        let s = self.state;
        let render_ok = !pins.is_pinned(Knob::RenderScale) && self.render_no_gain_s <= 0.0;
        // At the full pace the knobs go no lower than the class's start: below that the
        // picture is not worth 60 frames, and half the pace is taken instead.
        if s.pace_hz > HALF_HZ && !pins.is_pinned(Knob::FramePacing) {
            if render_ok && s.render_scale > self.start.render_scale + 1e-3 {
                let next = round2(s.render_scale * 0.9).max(self.start.render_scale);
                return Some(State {
                    render_scale: next,
                    ..s
                });
            }
            if self.slow_s < HALF_PACE_AFTER_S {
                return None;
            }
            return Some(State {
                pace_hz: HALF_HZ,
                ..s
            });
        }
        if render_ok && s.render_scale > self.floors.render_scale + 1e-3 {
            let next = round2(s.render_scale * 0.9).max(self.floors.render_scale);
            return Some(State {
                render_scale: next,
                ..s
            });
        }
        if self.geometry_ok(pins)
            && self.geometry_no_gain_s <= 0.0
            && s.geometry_error < self.geometry_error_max() - 1e-3
        {
            return Some(State {
                geometry_error: round2(s.geometry_error * 2.0).min(self.geometry_error_max()),
                ..s
            });
        }
        if s.bloom && !pins.is_pinned(Knob::Bloom) {
            return Some(State { bloom: false, ..s });
        }
        if s.shadows && !pins.is_pinned(Knob::Shadows) {
            return Some(State {
                shadows: false,
                ..s
            });
        }
        if !pins.is_pinned(Knob::OutputScale) && s.output_scale > self.floors.output_scale + 1e-3 {
            let next = round2(s.output_scale * 0.85).max(self.floors.output_scale);
            return Some(State {
                output_scale: next,
                ..s
            });
        }
        None
    }

    /// The next state up, `None` at the top or at the thermal cap.
    fn up(&self, pins: &Pins) -> Option<State> {
        let s = self.state;
        let next = if !pins.is_pinned(Knob::OutputScale)
            && s.output_scale < self.start.output_scale - 1e-3
        {
            State {
                output_scale: round2(s.output_scale / 0.85).min(self.start.output_scale),
                ..s
            }
        } else if !s.shadows && self.start.shadows && !pins.is_pinned(Knob::Shadows) {
            State { shadows: true, ..s }
        } else if !s.bloom && self.start.bloom && !pins.is_pinned(Knob::Bloom) {
            State { bloom: true, ..s }
        } else if self.geometry_ok(pins) && s.geometry_error > self.start.geometry_error + 1e-3 {
            State {
                geometry_error: round2(s.geometry_error / 2.0).max(self.start.geometry_error),
                ..s
            }
        } else if s.pace_hz < self.ceiling_hz
            && self.comfortable_s >= FULL_PACE_AFTER_S
            && !pins.is_pinned(Knob::FramePacing)
        {
            State {
                pace_hz: self.ceiling_hz,
                ..s
            }
        } else if !pins.is_pinned(Knob::RenderScale) && s.render_scale < 1.0 - 1e-3 {
            State {
                render_scale: round2(s.render_scale / 0.9).min(1.0),
                ..s
            }
        } else {
            return None;
        };
        if let Some(cap) = self.cap {
            if next.pace_hz > cap.pace_hz
                || next.output_scale > cap.output_scale
                || (next.shadows && !cap.shadows)
                || (next.bloom && !cap.bloom)
                || next.geometry_error < cap.geometry_error
                || next.render_scale > cap.render_scale
            {
                return None;
            }
        }
        Some(next)
    }

    fn take(&mut self, to: State, why: Why) -> Step {
        let step = Step {
            from: self.state,
            to,
            why,
            ms: self.ema_ms,
        };
        self.state = to;
        self.since_step_s = 0.0;
        self.below_s = 0.0;
        self.slow_s = 0.0;
        if step.knob() == Some(Knob::FramePacing) {
            self.comfortable_s = 0.0;
        }
        self.held_s = if step.knob() == Some(Knob::OutputScale) {
            OUTPUT_HOLD_S
        } else {
            0.0
        };
        // judge a render-scale or geometry step down once its effect shows
        self.judging = (why == Why::Slow
            && matches!(
                step.knob(),
                Some(Knob::RenderScale | Knob::VirtualGeometryError)
            ))
        .then_some((step, self.ema_ms));
        // the frame time after a step is a new one
        self.ema_ms = 0.0;
        self.ema_frames = 0;
        step
    }

    /// Note a thermal reading taken `dt_s` after the last one (about a second).
    pub fn thermal(&mut self, reading: Thermal, dt_s: f32, pins: &Pins) -> Option<Step> {
        self.ceiling_hz = if reading.critical() && self.asked_hz > HALF_HZ {
            HALF_HZ
        } else {
            self.asked_hz
        };
        if self.state.pace_hz > self.ceiling_hz && !pins.is_pinned(Knob::FramePacing) {
            let to = State {
                pace_hz: self.ceiling_hz,
                ..self.state
            };
            return Some(self.take(to, Why::Hot));
        }
        if reading.hot() {
            self.cool_s = 0.0;
            self.hot_s += dt_s;
            if self.cap.is_none() || self.hot_s >= HOT_STEP_S {
                self.hot_s = 0.0;
                if let Some(to) = self.down(pins) {
                    self.cap = Some(to);
                    return Some(self.take(to, Why::Hot));
                }
                self.cap = Some(self.state);
            }
        } else if reading.cool() {
            self.hot_s = 0.0;
            self.cool_s += dt_s;
            if self.cool_s >= COOL_HOLD_S {
                self.cool_s = 0.0;
                self.cap = None;
            }
        } else {
            self.hot_s = 0.0;
            self.cool_s = 0.0;
        }
        None
    }

    /// One frame of `frame_ms` (the GPU's time where measured, else the CPU's), `dt_s` after
    /// the frame before.
    pub fn frame(&mut self, frame_ms: f32, dt_s: f32, pins: &Pins) -> Option<Step> {
        self.age_s += dt_s;
        self.render_no_gain_s = (self.render_no_gain_s - dt_s).max(0.0);
        self.geometry_no_gain_s = (self.geometry_no_gain_s - dt_s).max(0.0);
        if !(frame_ms.is_finite() && frame_ms > 0.0)
            || self.age_s < GRACE_S
            || frame_ms > self.target_ms() * HITCH_FACTOR
        {
            return None;
        }
        self.ema_ms = if self.ema_frames == 0 {
            frame_ms
        } else {
            self.ema_ms + EMA_ALPHA * (frame_ms - self.ema_ms)
        };
        self.ema_frames += 1;
        self.since_step_s += dt_s;
        self.held_s = (self.held_s - dt_s).max(0.0);
        let target = self.target_ms();
        if self.ema_ms < target * UP_AT {
            self.below_s += dt_s;
        } else {
            self.below_s = 0.0;
        }
        if self.ema_ms > target * DOWN_AT {
            self.slow_s += dt_s;
        } else {
            self.slow_s = 0.0;
        }
        if self.state.pace_hz < self.ceiling_hz && self.ema_ms < FULL_PACE_MS {
            self.comfortable_s += dt_s;
        } else {
            self.comfortable_s = 0.0;
        }
        if self.ema_frames < SETTLE_FRAMES {
            return None;
        }
        if let Some((step, before)) = self.judging.take() {
            if self.ema_ms > before * (1.0 - MIN_GAIN) {
                // that knob is not what limits this frame: take the step back
                let back = if step.knob() == Some(Knob::VirtualGeometryError) {
                    self.geometry_no_gain_s = NO_GAIN_HOLD_S;
                    State {
                        geometry_error: step.from.geometry_error,
                        ..self.state
                    }
                } else {
                    self.render_no_gain_s = NO_GAIN_HOLD_S;
                    State {
                        render_scale: step.from.render_scale,
                        ..self.state
                    }
                };
                return Some(self.take(back, Why::NoGain));
            }
        }
        if self.ema_ms > target * DOWN_AT && self.since_step_s >= DOWN_COOLDOWN_S {
            if self.held_s > 0.0 {
                // an output step was just made: let it settle before the next
                return None;
            }
            if let Some(to) = self.down(pins) {
                return Some(self.take(to, Why::Slow));
            }
        } else if self.below_s >= UP_HOLD_S
            && self.since_step_s >= UP_COOLDOWN_S
            && self.held_s == 0.0
        {
            if let Some(to) = self.up(pins) {
                return Some(self.take(to, Why::Headroom));
            }
        }
        None
    }
}

/// The log line for a step.
pub fn step_line(step: &Step) -> String {
    let r = step.to;
    format!(
        "bloom quality: {} ({:.1} ms smoothed, target {:.1} ms): pace {} fps render-scale {:.2} output-scale {:.2} bloom {} shadows {} geometry-error {}",
        step.why.label(),
        step.ms,
        1000.0 / step.from.pace_hz.max(1.0),
        r.pace_hz,
        r.render_scale,
        r.output_scale,
        if r.bloom { "on" } else { "off" },
        if r.shadows { "on" } else { "off" },
        r.geometry_error,
    )
}

/// The governor at work in an engine: built at the first frame on a mobile class.
pub struct Running {
    pub governor: Governor,
    since_thermal_s: f32,
}

/// The engine's governor, when this process has one: a renderer with a window, a mobile class,
/// `BLOOM_GOVERNOR` not `0`, and the game has not taken the render scale over with
/// `setAutoResolution`.
pub fn start(renderer: &crate::renderer::Renderer, ceiling_hz: f32) -> Option<Running> {
    if std::env::var("BLOOM_GOVERNOR").is_ok_and(|v| v.trim() == "0") {
        return None;
    }
    if crate::quality_pins::is_pinned(Knob::AutoResolution) {
        return None;
    }
    // a renderer with a window: headless ones (golden tests, tools) are never governed
    renderer.surface.as_ref()?;
    let settings = crate::device_class::decided_settings()?;
    let start = State {
        render_scale: renderer.render_scale(),
        output_scale: renderer.output_scale(),
        bloom: renderer.bloom_enabled,
        shadows: renderer.shadow_map.enabled,
        #[cfg(feature = "models3d")]
        geometry_error: renderer.virtual_model_error_pixels(),
        #[cfg(not(feature = "models3d"))]
        geometry_error: 0.0,
        pace_hz: FULL_HZ,
    };
    let render_floor: f32 =
        if crate::device_class::device_class() == crate::device_class::DeviceClass::MobileLow {
            0.4
        } else {
            0.5
        };
    let floors = Floors {
        render_scale: render_floor.min(start.render_scale),
        output_scale: crate::device_class::MIN_OUTPUT_SCALE.min(start.output_scale),
    };
    let _ = settings;
    let governor = Governor::new(start, floors, ceiling_hz);
    if crate::device_class::quality_log_enabled() {
        crate::ffi::log_error(&format!(
            "bloom quality: governor on, pace {} fps (ceiling {}), render-scale {:.2} output-scale {:.2}",
            governor.state.pace_hz, governor.ceiling_hz, start.render_scale, start.output_scale
        ));
    }
    Some(Running {
        governor,
        since_thermal_s: 1.0,
    })
}

impl Running {
    /// One frame: `gpu_ms` the GPU time read this frame (late), `None` when none was read;
    /// `cpu_ms` the CPU's time of the last frame, `dt_s` the time since the frame before.
    pub fn frame(
        &mut self,
        gpu_ms: Option<f32>,
        cpu_ms: f32,
        dt_s: f32,
        sink: &mut impl GovernorSink,
    ) {
        let pins = crate::quality_pins::pins();
        self.governor
            .set_geometry_active(sink.virtual_geometry_active());
        self.since_thermal_s += dt_s;
        if self.since_thermal_s >= 1.0 {
            let reading = Thermal {
                state: Some(crate::app_services::device_info::device_metric(0))
                    .filter(|v| *v >= 0.0)
                    .map(|v| v as u32),
                headroom: Some(crate::app_services::device_info::device_metric(7))
                    .filter(|v| *v >= 0.0)
                    .map(|v| v as f32),
            };
            let dt = std::mem::take(&mut self.since_thermal_s);
            if let Some(step) = self.governor.thermal(reading, dt, pins) {
                self.take(step, sink);
            }
        }
        let Some(gpu_ms) = gpu_ms else { return };
        if let Some(step) = self.governor.frame(gpu_ms.max(cpu_ms), dt_s, pins) {
            self.take(step, sink);
        }
    }

    /// A frame on a device without GPU timestamps: the CPU's frame time alone.
    pub fn frame_cpu_only(&mut self, cpu_ms: f32, dt_s: f32, sink: &mut impl GovernorSink) {
        self.frame(Some(cpu_ms), cpu_ms, dt_s, sink);
    }

    fn take(&mut self, step: Step, sink: &mut impl GovernorSink) {
        apply(&step.from, &step.to, crate::quality_pins::pins(), sink);
        if crate::device_class::quality_log_enabled() {
            crate::ffi::log_error(&step_line(&step));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOW_START: State = State {
        render_scale: 0.67,
        output_scale: 0.68,
        bloom: true,
        shadows: true,
        geometry_error: 2.0,
        pace_hz: 30.0,
    };
    const LOW_FLOORS: Floors = Floors {
        render_scale: 0.4,
        output_scale: 0.5,
    };

    fn low_governor(hz: f32) -> Governor {
        Governor::new(LOW_START, LOW_FLOORS, hz)
    }

    /// Frames for `seconds`; each frame's time from `ms(state)`. The steps taken.
    fn run(g: &mut Governor, ms: impl Fn(&State) -> f32, seconds: f32, pins: &Pins) -> Vec<Step> {
        let mut steps = Vec::new();
        let mut t = 0.0;
        while t < seconds {
            let f = ms(&g.state);
            let dt = f.max(16.7) / 1000.0;
            if let Some(s) = g.frame(f, dt, pins) {
                steps.push(s);
            }
            t += dt;
        }
        steps
    }

    /// A frame whose cost is its pixels: render and output scale, plus bloom and shadows.
    fn pixel_bound(base: f32) -> impl Fn(&State) -> f32 {
        move |s: &State| {
            let pixels = s.render_scale * s.render_scale * s.output_scale * s.output_scale;
            base * pixels / (0.67f32 * 0.67 * 0.68 * 0.68)
                + if s.bloom { 2.0 } else { 0.0 }
                + if s.shadows { 3.0 } else { 0.0 }
                + 8.0 * s.output_scale * s.output_scale / (0.68 * 0.68)
        }
    }

    #[test]
    fn the_first_seconds_and_hitches_are_not_counted() {
        let pins = Pins::new();
        let mut g = low_governor(30.0);
        // 2.9 s of very slow frames at start: nothing
        assert!(run(&mut g, |_| 60.0, 2.9, &pins).is_empty());
        // a 1 s hitch frame later is not counted either
        let mut g = low_governor(30.0);
        run(&mut g, |_| 25.0, 4.0, &pins);
        assert!(g.frame(1000.0, 1.0, &pins).is_none());
        assert!(g.smoothed_ms() < 30.0);
    }

    #[test]
    fn a_pixel_bound_frame_steps_render_scale_down_until_it_holds() {
        let pins = Pins::new();
        let mut g = low_governor(30.0);
        // 30 ms of pixels + 13 of the rest at the start: 43 ms against 33.3
        let steps = run(&mut g, pixel_bound(30.0), 20.0, &pins);
        assert!(!steps.is_empty());
        assert!(
            steps.iter().all(|s| s.knob() == Some(Knob::RenderScale)),
            "{steps:?}"
        );
        assert!(
            g.smoothed_ms() <= g.target_ms() * DOWN_AT,
            "{}",
            g.smoothed_ms()
        );
        assert!(g.state.bloom && g.state.shadows && g.state.output_scale == 0.68);
    }

    #[test]
    fn a_render_scale_step_that_buys_nothing_is_undone_and_effects_go_instead() {
        let pins = Pins::new();
        let mut g = low_governor(30.0);
        // vertex-bound: render scale changes nothing; bloom and shadows do
        let ms =
            |s: &State| 30.0 + if s.bloom { 4.0 } else { 0.0 } + if s.shadows { 4.0 } else { 0.0 };
        let steps = run(&mut g, ms, 20.0, &pins);
        assert_eq!(steps[0].knob(), Some(Knob::RenderScale));
        assert_eq!(steps[1].why, Why::NoGain);
        assert_eq!(steps[1].to.render_scale, LOW_START.render_scale);
        assert_eq!(g.state.render_scale, LOW_START.render_scale);
        assert!(!g.state.bloom, "{steps:?}");
        assert!(g.smoothed_ms() <= g.target_ms() * DOWN_AT);
    }

    #[test]
    fn a_steady_load_near_the_target_does_not_oscillate() {
        let pins = Pins::new();
        let mut g = low_governor(30.0);
        // 27 ms: under 0.92 x 33.3 (30.7) and over 0.7 x 33.3 (23.3): stays
        assert!(run(&mut g, |_| 27.0, 60.0, &pins).is_empty());
    }

    #[test]
    fn headroom_steps_up_slowly_render_scale_last_and_up_to_native() {
        let pins = Pins::new();
        let mut g = Governor::new(
            State {
                bloom: false,
                ..LOW_START
            },
            LOW_FLOORS,
            30.0,
        );
        g.state.output_scale = 0.5;
        g.state.render_scale = 0.4;
        let steps = run(&mut g, |_| 10.0, 2.9 + GRACE_S, &pins);
        assert!(steps.is_empty());
        let steps = run(&mut g, |_| 10.0, 120.0, &pins);
        assert!(steps.iter().all(|s| s.why == Why::Headroom));
        // output first, back to the start, never past it; bloom stays as the class had it
        assert_eq!(steps[0].knob(), Some(Knob::OutputScale));
        assert_eq!(g.state.output_scale, LOW_START.output_scale);
        assert!(!g.state.bloom);
        assert_eq!(g.state.render_scale, 1.0);
        // one step per UP_COOLDOWN_S at most
        assert!(steps.len() as f32 <= 120.0 / UP_COOLDOWN_S + 1.0);
    }

    #[test]
    fn a_pinned_knob_is_never_moved() {
        let pins = Pins::new();
        pins.pin(Knob::RenderScale);
        let mut g = low_governor(30.0);
        let steps = run(&mut g, |_| 45.0, 10.0, &pins);
        assert_eq!(steps[0].knob(), Some(Knob::Bloom));
        assert!(steps.iter().all(|s| s.knob() != Some(Knob::RenderScale)));
        struct Seen(Vec<&'static str>);
        impl GovernorSink for Seen {
            fn set_render_scale(&mut self, _: f32) {
                self.0.push("render")
            }
            fn set_output_scale(&mut self, _: f32) {
                self.0.push("output")
            }
            fn set_bloom_enabled(&mut self, _: bool) {
                self.0.push("bloom")
            }
            fn set_shadows_enabled(&mut self, _: bool) {
                self.0.push("shadows")
            }
            fn set_virtual_geometry_error_pixels(&mut self, _: f32) {
                self.0.push("geometry")
            }
            fn set_frame_pacing(&mut self, _: f32) {
                self.0.push("pace")
            }
        }
        let mut seen = Seen(Vec::new());
        apply(&steps[0].from, &steps[0].to, &pins, &mut seen);
        assert_eq!(seen.0, ["bloom"]);
    }

    #[test]
    fn heat_steps_down_caps_and_cooling_lifts_the_cap() {
        let pins = Pins::new();
        let mut g = low_governor(30.0);
        let hot = Thermal {
            state: Some(1),
            headroom: Some(0.9),
        };
        let step = g.thermal(hot, 1.0, &pins).unwrap();
        assert_eq!(step.why, Why::Hot);
        let capped = g.state;
        assert_eq!(g.cap, Some(capped));
        // still hot: one more step every HOT_STEP_S
        let mut steps = 0;
        for _ in 0..20 {
            steps += g.thermal(hot, 1.0, &pins).is_some() as u32;
        }
        assert_eq!(steps, 2);
        // spare frame time cannot go past the cap
        let cap = g.cap.unwrap();
        run(&mut g, |_| 10.0, 30.0, &pins);
        assert!(g.state.render_scale <= cap.render_scale);
        // cool for COOL_HOLD_S: the cap goes
        let cool = Thermal {
            state: Some(0),
            headroom: Some(0.5),
        };
        for _ in 0..29 {
            g.thermal(cool, 1.0, &pins);
        }
        assert!(g.cap.is_some());
        g.thermal(cool, 1.0, &pins);
        assert!(g.cap.is_none());
    }

    #[test]
    fn critical_heat_halves_a_60_fps_target_and_it_comes_back() {
        let pins = Pins::new();
        let mut g = low_governor(60.0);
        g.thermal(
            Thermal {
                state: Some(3),
                headroom: None,
            },
            1.0,
            &pins,
        );
        assert_eq!(g.ceiling_hz, 30.0);
        assert_eq!(g.state.pace_hz, 30.0);
        g.thermal(Thermal::default(), 1.0, &pins);
        assert_eq!(g.ceiling_hz, 60.0);
    }

    #[test]
    fn after_an_output_step_the_governor_holds() {
        let pins = Pins::new();
        let mut g = Governor::new(
            State {
                bloom: false,
                shadows: false,
                render_scale: 0.4,
                ..LOW_START
            },
            LOW_FLOORS,
            30.0,
        );
        let steps = run(&mut g, |_| 60.0, GRACE_S + 1.0, &pins);
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].knob(), Some(Knob::OutputScale));
        // still slow, but held for OUTPUT_HOLD_S
        assert!(run(&mut g, |_| 60.0, OUTPUT_HOLD_S - 1.0, &pins).is_empty());
        assert_eq!(run(&mut g, |_| 60.0, 2.0, &pins).len(), 1);
    }

    #[test]
    fn a_game_ceiling_of_60_starts_at_60_and_halves_only_after_two_seconds_at_the_start_quality() {
        let pins = Pins::new();
        let mut g = low_governor(60.0);
        assert_eq!(g.state.pace_hz, 60.0);
        // 25 ms of work: misses 60, holds 30 easily
        let steps = run(&mut g, |_| 25.0, GRACE_S + 1.5, &pins);
        assert!(steps.is_empty(), "{steps:?}");
        let steps = run(&mut g, |_| 25.0, 1.0, &pins);
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].knob(), Some(Knob::FramePacing));
        assert_eq!(g.state.pace_hz, 30.0);
        // the knobs were not lowered at 60
        assert_eq!(steps[0].from.render_scale, LOW_START.render_scale);
        assert!(steps[0].from.bloom && steps[0].from.shadows);
    }

    #[test]
    fn at_half_pace_spare_time_goes_to_render_scale_and_full_pace_needs_ten_easy_seconds() {
        let pins = Pins::new();
        let mut g = low_governor(60.0);
        // 16 ms of work: misses 60 (needs <15.3), comfortable at 30 only under 12 ms: never
        // returns to 60, raises render scale instead
        let pixel = |s: &State| 16.0 * (s.render_scale / 0.67).powi(2);
        run(&mut g, pixel, 60.0, &pins);
        assert_eq!(g.state.pace_hz, 30.0);
        assert!(
            g.state.render_scale > LOW_START.render_scale,
            "{:?}",
            g.state
        );
        // light work: 8 ms whatever the knobs: back to 60 after FULL_PACE_AFTER_S
        let mut g = low_governor(60.0);
        run(&mut g, |_| 25.0, GRACE_S + 3.0, &pins);
        assert_eq!(g.state.pace_hz, 30.0);
        let steps = run(&mut g, |_| 8.0, 9.0, &pins);
        assert!(
            steps.iter().all(|s| s.knob() != Some(Knob::FramePacing)),
            "{steps:?}"
        );
        let steps = run(&mut g, |_| 8.0, 5.0, &pins);
        assert!(
            steps.iter().any(|s| s.knob() == Some(Knob::FramePacing)),
            "{steps:?}"
        );
        assert_eq!(g.state.pace_hz, 60.0);
    }

    #[test]
    fn a_game_that_set_its_own_pacing_keeps_it() {
        let pins = Pins::new();
        pins.pin(Knob::FramePacing);
        let mut g = low_governor(60.0);
        let steps = run(&mut g, |_| 25.0, 20.0, &pins);
        assert!(steps.iter().all(|s| s.knob() != Some(Knob::FramePacing)));
        assert_eq!(g.state.pace_hz, 60.0);
    }

    /// The knobs of every step down from `g`'s state to the bottom, and back up to the top.
    fn ladder(g: &mut Governor, pins: &Pins) -> (Vec<Option<Knob>>, Vec<Option<Knob>>) {
        let mut down = Vec::new();
        while let Some(to) = g.down(pins) {
            down.push(changed(&g.state, &to));
            g.state = to;
        }
        let mut up = Vec::new();
        while let Some(to) = g.up(pins) {
            up.push(changed(&g.state, &to));
            g.state = to;
        }
        (down, up)
    }

    #[test]
    fn with_virtual_geometry_the_ladder_has_a_geometry_rung_after_render_scale() {
        let pins = Pins::new();
        let mut g = low_governor(30.0);
        g.set_geometry_active(true);
        let (down, up) = ladder(&mut g, &pins);
        let render = Some(Knob::RenderScale);
        let geometry = Some(Knob::VirtualGeometryError);
        // 0.67 -> 0.60 -> 0.54 -> 0.49 -> 0.44 -> 0.40, then 2 -> 4 -> 8 px, then the rest
        assert_eq!(
            down,
            [
                render,
                render,
                render,
                render,
                render,
                geometry,
                geometry,
                Some(Knob::Bloom),
                Some(Knob::Shadows),
                Some(Knob::OutputScale),
                Some(Knob::OutputScale),
            ]
        );
        // up: the reverse, geometry back to the class's 2 px and no finer
        let first_render = up.iter().position(|k| *k == render).unwrap();
        assert_eq!(
            &up[..first_render],
            [
                Some(Knob::OutputScale),
                Some(Knob::OutputScale),
                Some(Knob::Shadows),
                Some(Knob::Bloom),
                geometry,
                geometry,
            ]
        );
        assert_eq!(g.state.geometry_error, LOW_START.geometry_error);
    }

    #[test]
    fn without_virtual_geometry_or_with_the_game_s_own_error_there_is_no_geometry_rung() {
        for (active, pinned) in [(false, false), (true, true)] {
            let pins = Pins::new();
            if pinned {
                pins.pin(Knob::VirtualGeometryError);
            }
            let mut g = low_governor(30.0);
            g.set_geometry_active(active);
            let (down, up) = ladder(&mut g, &pins);
            assert!(
                !down.contains(&Some(Knob::VirtualGeometryError)),
                "{down:?}"
            );
            assert!(!up.contains(&Some(Knob::VirtualGeometryError)), "{up:?}");
            assert_eq!(g.state.geometry_error, LOW_START.geometry_error);
        }
    }

    #[test]
    fn a_vertex_bound_frame_takes_coarser_geometry_after_render_scale_bought_nothing() {
        let pins = Pins::new();
        let mut g = low_governor(30.0);
        g.set_geometry_active(true);
        // triangle-bound: render scale changes nothing; coarser clusters do
        let ms = |s: &State| 20.0 + 20.0 * (2.0 / s.geometry_error).powi(2);
        let steps = run(&mut g, ms, 20.0, &pins);
        assert_eq!(steps[0].knob(), Some(Knob::RenderScale));
        assert_eq!(steps[1].why, Why::NoGain);
        assert_eq!(steps[2].knob(), Some(Knob::VirtualGeometryError));
        assert_eq!(steps[2].to.geometry_error, 4.0);
        assert_eq!(g.state.render_scale, LOW_START.render_scale);
        // 25 ms at 4 px holds 30 fps: bloom and shadows stay
        assert!(g.state.bloom && g.state.shadows, "{steps:?}");
        assert!(g.smoothed_ms() <= g.target_ms() * DOWN_AT);
        let mut seen = Vec::new();
        struct Seen<'a>(&'a mut Vec<f32>);
        impl GovernorSink for Seen<'_> {
            fn set_render_scale(&mut self, _: f32) {}
            fn set_output_scale(&mut self, _: f32) {}
            fn set_bloom_enabled(&mut self, _: bool) {}
            fn set_shadows_enabled(&mut self, _: bool) {}
            fn set_virtual_geometry_error_pixels(&mut self, px: f32) {
                self.0.push(px)
            }
            fn set_frame_pacing(&mut self, _: f32) {}
        }
        apply(&steps[2].from, &steps[2].to, &pins, &mut Seen(&mut seen));
        assert_eq!(seen, [4.0]);
        // the game's own threshold is never moved
        let pinned = Pins::new();
        pinned.pin(Knob::VirtualGeometryError);
        seen.clear();
        apply(&steps[2].from, &steps[2].to, &pinned, &mut Seen(&mut seen));
        assert!(seen.is_empty());
    }

    #[test]
    fn a_geometry_step_that_buys_nothing_is_undone_and_effects_go_instead() {
        let pins = Pins::new();
        let mut g = low_governor(30.0);
        g.set_geometry_active(true);
        // only bloom and shadows cost anything
        let ms =
            |s: &State| 30.0 + if s.bloom { 4.0 } else { 0.0 } + if s.shadows { 4.0 } else { 0.0 };
        let steps = run(&mut g, ms, 20.0, &pins);
        let geometry = steps
            .iter()
            .position(|s| s.knob() == Some(Knob::VirtualGeometryError))
            .unwrap();
        assert_eq!(steps[geometry + 1].why, Why::NoGain);
        assert_eq!(g.state.geometry_error, LOW_START.geometry_error);
        assert!(!g.state.bloom, "{steps:?}");
    }

    #[test]
    fn the_step_line_says_what_and_why() {
        let pins = Pins::new();
        let mut g = low_governor(30.0);
        let steps = run(&mut g, |_| 45.0, GRACE_S + 1.0, &pins);
        let line = step_line(&steps[0]);
        assert!(
            line.starts_with("bloom quality: over its frame time (45.0 ms smoothed, target 33.3 ms): pace 30 fps render-scale 0.60"),
            "{line}"
        );
        assert!(line.ends_with("geometry-error 2"), "{line}");
    }
}
