//! What modern pads have beyond sticks and buttons (docs/gamepads.md, "Extras"): light bar, player
//! lights, trigger effects, motion and touchpad. One `PadExtras` per pad, kept beside the core state
//! in `InputState::pad_extras`: the backend reports what it reads as an `ExtrasFrame` and drives what
//! `PadExtras::outputs` asks for; the game sees both through the `bloom_*gamepad*` functions.
//!
//! No I/O and nothing of a platform in here, so all of it is tested without a pad.
//!
//! **Axes**, for every platform (a backend converts to them), the same as SDL's and those of Sony's reports:
//! X points to the player's right, Y up out of the buttons, Z towards the player. That is right-handed, and
//! a turn is positive counter-clockwise, seen from the positive end of its axis: about X the top edge
//! (the one with the cable and the triggers) goes UP (pitch), about Y the pad turns to the left, about Z
//! the left side goes down and the right side up, a steering wheel's left turn (roll).
//! Acceleration is what the pad feels, in g: lying still, face up, it reads (0, 1, 0).

/// The bits of `ExtrasFrame::features` (`GamepadFeature` in src/core/pads.ts).
pub const FEATURE_LIGHT: u32 = 1;
pub const FEATURE_PLAYER_LIGHTS: u32 = 2;
pub const FEATURE_TRIGGER_EFFECTS: u32 = 4;
pub const FEATURE_MOTION: u32 = 8;
pub const FEATURE_TOUCHPAD: u32 = 16;
/// The pad's own motors play `gamepadRumbleAt`.
pub const FEATURE_HAPTICS: u32 = 32;

/// Fingers a touchpad tells apart.
pub const PAD_FINGERS: usize = 2;

/// A gap in the samples longer than this (seconds) makes the tilt start afresh.
const RESTART_AFTER: f32 = 0.25;
/// How fast the tilt gives in to what the accelerometer says (seconds), with a gyro and without.
const SETTLE_GYRO: f32 = 0.5;
const SETTLE_NO_GYRO: f32 = 0.1;
/// An acceleration this far from 1 g says nothing about which way is up.
const SHAKEN: f32 = 0.25;

/// `v` in 0..1; 0 for NaN.
fn unit(v: f64) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0) as f32
    }
}

/// `v` in 0..255; 0 for NaN.
fn byte(v: f64) -> u8 {
    if v.is_nan() {
        0
    } else {
        v.clamp(0.0, 255.0).round() as u8
    }
}

/// A pad, axis or finger number from the game; one no pad has for a negative number or NaN (`as usize`
/// would make those 0).
pub fn index(v: f64) -> usize {
    if v >= 0.0 {
        v as usize
    } else {
        usize::MAX
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TriggerMode {
    #[default]
    Off,
    /// The same resistance from `start` on.
    Resistance,
    /// Resistance from `start` that gives way at `end`.
    Weapon,
    /// The trigger shakes from `start` on.
    Vibration,
}

/// An adaptive trigger's effect. Every number is 0..1, 0 where the mode has no use for it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TriggerEffect {
    pub mode: TriggerMode,
    pub start: f32,
    pub end: f32,
    pub strength: f32,
    pub frequency: f32,
}

impl TriggerEffect {
    pub const OFF: Self = Self {
        mode: TriggerMode::Off,
        start: 0.0,
        end: 0.0,
        strength: 0.0,
        frequency: 0.0,
    };

    /// From the game's numbers: an unknown mode and an effect too weak to exist are OFF, and a WEAPON's
    /// end is always past its start.
    pub fn new(mode: f64, start: f64, strength: f64, end: f64, frequency: f64) -> Self {
        let (start, strength, end) = (unit(start), unit(strength), unit(end));
        let frequency = unit(frequency);
        if strength <= 0.0 {
            return Self::OFF;
        }
        match index(mode) {
            1 => Self {
                mode: TriggerMode::Resistance,
                start,
                strength,
                ..Self::OFF
            },
            2 => {
                let start = start.min(0.9);
                Self {
                    mode: TriggerMode::Weapon,
                    start,
                    end: end.max(start + 0.1).min(1.0),
                    strength,
                    ..Self::OFF
                }
            }
            3 if frequency > 0.0 => Self {
                mode: TriggerMode::Vibration,
                start,
                strength,
                frequency,
                ..Self::OFF
            },
            _ => Self::OFF,
        }
    }
}

/// What the game asks a pad to show. The default is "nothing asked": the light and the player lights are
/// left to the system then.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PadOutputs {
    pub light: Option<[u8; 3]>,
    /// 0 = none lit, else the player's number, 1..=4.
    pub player: Option<u8>,
    /// Left, right.
    pub triggers: [TriggerEffect; 2],
    pub motion: bool,
}

/// One reading of the sensors, in the axes above.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MotionSample {
    /// rad/s, right-hand rule. 0 on a pad without a gyro.
    pub gyro: [f32; 3],
    /// g, gravity included.
    pub accel: [f32; 3],
    pub has_gyro: bool,
}

impl MotionSample {
    fn is_finite(&self) -> bool {
        self.gyro.iter().chain(&self.accel).all(|v| v.is_finite())
    }
}

/// A finger on the touchpad: 0..1, x to the right, y DOWN from the top edge.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PadTouch {
    pub x: f32,
    pub y: f32,
    pub active: bool,
}

/// One poll of one pad's extras.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExtrasFrame {
    pub features: u32,
    /// None: the sensors are off or silent.
    pub motion: Option<MotionSample>,
    pub touches: [PadTouch; PAD_FINGERS],
}

/// For a backend that gets several sensor reports a frame: their mean, so that no turn is lost.
#[derive(Clone, Copy, Debug, Default)]
pub struct MotionMean {
    sum: MotionSample,
    count: f32,
    last: Option<MotionSample>,
    age: f32,
}

impl MotionMean {
    pub fn push(&mut self, sample: MotionSample) {
        for i in 0..3 {
            self.sum.gyro[i] += sample.gyro[i];
            self.sum.accel[i] += sample.accel[i];
        }
        self.sum.has_gyro = sample.has_gyro;
        self.count += 1.0;
    }

    /// This frame's sample, `dt` seconds after the last one. A frame without a report gets the last
    /// sample again; a pad silent for a tenth of a second gets None.
    pub fn take(&mut self, dt: f32) -> Option<MotionSample> {
        if self.count > 0.0 {
            let mean = |v: [f32; 3]| v.map(|v| v / self.count);
            let sample = MotionSample {
                gyro: mean(self.sum.gyro),
                accel: mean(self.sum.accel),
                has_gyro: self.sum.has_gyro,
            };
            *self = Self {
                last: Some(sample),
                ..Self::default()
            };
        } else {
            self.age += dt.max(0.0);
            if self.age > 0.1 {
                self.last = None;
            }
        }
        self.last
    }
}

/// How the pad is held, from gyro and accelerometer: the gyro turns the last answer, which is exact over a moment
/// but drifts, and the accelerometer, which knows where down is but also feels every shove, pulls it
/// back slowly, and not at all while the pad is shaken. Only pitch and roll: nothing in a pad knows
/// where north is, so a yaw could only drift.
#[derive(Clone, Copy, Debug, Default)]
pub struct TiltFusion {
    /// Up, as a unit vector in the pad's axes.
    up: Option<[f32; 3]>,
    /// Seconds without a sample.
    silent: f32,
    pitch: f32,
    roll: f32,
}

fn length(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// `v` as it reads in axes that turn by `turn` (rad, right-hand rule) while `v` itself stays.
fn seen_after_turn(v: [f32; 3], turn: [f32; 3]) -> [f32; 3] {
    let angle = length(turn);
    if angle < 1e-7 {
        return v;
    }
    let k = turn.map(|t| t / angle);
    let (sin, cos) = (-angle).sin_cos();
    let dot = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
    let cross = [
        k[1] * v[2] - k[2] * v[1],
        k[2] * v[0] - k[0] * v[2],
        k[0] * v[1] - k[1] * v[0],
    ];
    std::array::from_fn(|i| v[i] * cos + cross[i] * sin + k[i] * dot * (1.0 - cos))
}

impl TiltFusion {
    /// `sample`: the reading at the end of `dt` seconds; None (or one that is no number) keeps the last tilt.
    pub fn update(&mut self, sample: Option<&MotionSample>, dt: f32) {
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        self.silent += dt;
        let Some(sample) = sample.filter(|s| s.is_finite()) else {
            return;
        };
        if std::mem::take(&mut self.silent) > RESTART_AFTER {
            self.up = None;
        }
        let felt = length(sample.accel);
        let up = match self.up {
            None if (0.5..1.5).contains(&felt) => sample.accel.map(|a| a / felt),
            None => return,
            Some(up) => {
                let up = if sample.has_gyro {
                    seen_after_turn(up, sample.gyro.map(|w| w * dt))
                } else {
                    up
                };
                let trust = (1.0 - (felt - 1.0).abs() / SHAKEN).max(0.0);
                let settle = if sample.has_gyro {
                    SETTLE_GYRO
                } else {
                    SETTLE_NO_GYRO
                };
                let pull = (1.0 - (-dt / settle).exp()) * trust;
                if pull > 0.0 {
                    std::array::from_fn(|i| up[i] + (sample.accel[i] / felt - up[i]) * pull)
                } else {
                    up
                }
            }
        };
        let size = length(up);
        if size < 1e-3 {
            // (exactly between two opposite answers)
            self.up = None;
            return;
        }
        let up = up.map(|v| v / size);
        self.up = Some(up);
        // A pad turned by p about X sees up at (0, cos p, -sin p); one turned by r about Z at (sin r, cos r, 0).
        // On its side the pad has no pitch to speak of; the last one stays.
        if up[1].hypot(up[2]) > 0.1 {
            self.pitch = (-up[2]).atan2(up[1]);
        }
        self.roll = up[0].clamp(-1.0, 1.0).asin();
    }

    /// Radians: how far the top edge is raised, a positive turn about X, -pi..pi. 0 lying face up, pi/2
    /// held upright with the face to the player.
    pub fn pitch(&self) -> f32 {
        self.pitch
    }

    /// Radians: how far the left side is down and the right side up, -pi/2..pi/2: a positive turn about Z
    /// for a pad lying flat, and the same for one held upright and turned to the left like a wheel.
    pub fn roll(&self) -> f32 {
        self.roll
    }
}

/// One pad's extras: the last frame read, and what the game asks for.
#[derive(Clone, Copy, Debug, Default)]
pub struct PadExtras {
    frame: ExtrasFrame,
    tilt: TiltFusion,
    outputs: PadOutputs,
}

impl PadExtras {
    /// The backend's poll, `dt` seconds after its last.
    pub fn report(&mut self, frame: &ExtrasFrame, dt: f32) {
        self.frame = *frame;
        if self.outputs.motion {
            self.frame.motion = frame.motion.filter(MotionSample::is_finite);
            self.tilt.update(self.frame.motion.as_ref(), dt);
        } else {
            self.frame.motion = None;
        }
    }

    pub fn features(&self) -> u32 {
        self.frame.features
    }

    /// What the backend shall show; nothing on a pad that is gone.
    pub fn outputs(&self) -> &PadOutputs {
        &self.outputs
    }

    fn has(&self, feature: u32) -> bool {
        self.frame.features & feature != 0
    }

    // The game's requests do nothing on a pad without the feature.

    pub fn set_light(&mut self, r: f64, g: f64, b: f64) {
        if self.has(FEATURE_LIGHT) {
            self.outputs.light = Some([byte(r), byte(g), byte(b)]);
        }
    }

    pub fn set_player_lights(&mut self, player: f64) {
        if self.has(FEATURE_PLAYER_LIGHTS) {
            self.outputs.player = Some(byte(player).min(4));
        }
    }

    pub fn set_trigger_effect(&mut self, trigger: usize, effect: TriggerEffect) {
        if self.has(FEATURE_TRIGGER_EFFECTS) && trigger < 2 {
            self.outputs.triggers[trigger] = effect;
        }
    }

    pub fn set_motion_enabled(&mut self, on: bool) {
        let on = on && self.has(FEATURE_MOTION);
        if on != self.outputs.motion {
            self.outputs.motion = on;
            self.frame.motion = None;
            self.tilt = TiltFusion::default();
        }
    }

    // What the game reads: 0 where there is nothing.

    pub fn gyro(&self, axis: usize) -> f32 {
        self.frame
            .motion
            .and_then(|m| m.gyro.get(axis).copied())
            .unwrap_or(0.0)
    }

    pub fn accel(&self, axis: usize) -> f32 {
        self.frame
            .motion
            .and_then(|m| m.accel.get(axis).copied())
            .unwrap_or(0.0)
    }

    /// 0 = pitch, 1 = roll.
    pub fn tilt(&self, axis: usize) -> f32 {
        match axis {
            0 => self.tilt.pitch(),
            1 => self.tilt.roll(),
            _ => 0.0,
        }
    }

    pub fn touch_count(&self) -> usize {
        self.frame.touches.iter().filter(|t| t.active).count()
    }

    /// Part 0 = x, 1 = y, 2 = 1 while the finger is down. All 0 for a finger that is not.
    pub fn touch(&self, finger: usize, part: usize) -> f32 {
        match (self.frame.touches.get(finger), part) {
            (Some(t), 0) if t.active => t.x,
            (Some(t), 1) if t.active => t.y,
            (Some(t), 2) => f32::from(u8::from(t.active)),
            _ => 0.0,
        }
    }

    // Test input, as `bloom_inject_gamepad_axis`: the pad has the feature from then on, and the next
    // real poll overwrites it.

    /// One sample; each call is a sixtieth of a second to the tilt. Read only while motion is on, as a pad's.
    pub fn inject_motion(&mut self, gyro: [f32; 3], accel: [f32; 3]) {
        let frame = ExtrasFrame {
            features: self.frame.features | FEATURE_MOTION,
            motion: Some(MotionSample {
                gyro,
                accel,
                has_gyro: true,
            }),
            ..self.frame
        };
        self.report(&frame, 1.0 / 60.0);
    }

    pub fn inject_touch(&mut self, finger: usize, x: f64, y: f64, active: bool) {
        self.frame.features |= FEATURE_TOUCHPAD;
        if let Some(touch) = self.frame.touches.get_mut(finger) {
            *touch = PadTouch {
                x: unit(x),
                y: unit(y),
                active,
            };
        }
    }
}

#[cfg(test)]
#[path = "pad_extras_tests.rs"]
pub(crate) mod tests;
