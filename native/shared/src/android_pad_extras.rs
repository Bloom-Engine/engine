//! Rumble, lights and motion of Android's pads, without the I/O: the game's Activity owns the devices
//! (`docs/android/BloomGamepads.kt`), says what each has, passes its sensors on and asks what it shall play and
//! show. The answer is one number, so that nothing has to be made for it in Java.

use crate::input::{InputState, GAMEPAD_KIND_NINTENDO, GAMEPAD_KIND_PLAYSTATION, MAX_GAMEPADS};
use crate::pad_extras::{
    ExtrasFrame, MotionMean, MotionSample, PadOutputs, FEATURE_HAPTICS, FEATURE_LIGHT,
    FEATURE_MOTION, FEATURE_PLAYER_LIGHTS,
};

const STANDARD_GRAVITY: f32 = 9.80665;

/// What the Activity can drive. Android has no way to a pad's trigger effects, and gives the touchpad to the
/// mouse pointer.
const POSSIBLE: u32 = FEATURE_HAPTICS | FEATURE_LIGHT | FEATURE_PLAYER_LIGHTS | FEATURE_MOTION;

/// A `SensorEvent` pair of a pad (gyro in rad/s, acceleration in m/s2) in the axes of `pad_extras`. Android
/// passes on the axes of the kernel's driver as they are (its key layout files say "sensor 0x00 ACCELEROMETER X" and
/// so on), so they are Sony's own, which are ours, or hid-nintendo's: X towards the triggers, Y to the left, Z up
/// out of the buttons. None for other pads: nobody says what theirs are.
pub fn android_motion(kind: u8, gyro: [f32; 3], accel: [f32; 3]) -> Option<MotionSample> {
    let turn = |v: [f32; 3]| match kind {
        GAMEPAD_KIND_PLAYSTATION => Some(v),
        GAMEPAD_KIND_NINTENDO => Some([-v[1], v[2], -v[0]]),
        _ => None,
    };
    Some(MotionSample {
        gyro: turn(gyro)?,
        accel: turn(accel)?.map(|a| a / STANDARD_GRAVITY),
        has_gyro: true,
    })
}

/// What a pad shall play and show, packed for `nativePadOutput`: bits 0..8 and 8..16 the motors (0..255, low and high),
/// 16..40 the light as 0xRRGGBB, 40 whether a light is asked for, 41..44 the player, 44 whether
/// one is asked for, 45 the sensors.
fn pack(low: f32, high: f32, asked: &PadOutputs) -> i64 {
    let level = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as i64;
    let mut out = level(low) | level(high) << 8;
    if let Some([r, g, b]) = asked.light {
        out |= i64::from(r) << 32 | i64::from(g) << 24 | i64::from(b) << 16 | 1 << 40;
    }
    if let Some(player) = asked.player {
        out |= i64::from(player & 7) << 41 | 1 << 44;
    }
    out | i64::from(asked.motion) << 45
}

struct Pad {
    id: i32,
    features: u32,
    /// The sensors' readings since the last frame, as Android gave them.
    mean: MotionMean,
    output: i64,
}

/// Every pad's extras, by Android's device id.
#[derive(Default)]
pub struct AndroidExtras {
    pads: Vec<Pad>,
}

impl AndroidExtras {
    pub const fn new() -> Self {
        Self { pads: Vec::new() }
    }

    /// What a pad has (`FEATURE_*` bits). May be said again.
    pub fn features(&mut self, id: i32, features: u32) {
        let features = features & POSSIBLE;
        match self.pads.iter_mut().find(|pad| pad.id == id) {
            Some(pad) => pad.features = features,
            None => self.pads.push(Pad {
                id,
                features,
                mean: MotionMean::default(),
                output: 0,
            }),
        }
    }

    pub fn motion(&mut self, id: i32, gyro: [f32; 3], accel: [f32; 3]) {
        if let Some(pad) = self.pads.iter_mut().find(|pad| pad.id == id) {
            pad.mean.push(MotionSample {
                gyro,
                accel,
                has_gyro: true,
            });
        }
    }

    pub fn lost(&mut self, id: i32) {
        self.pads.retain(|pad| pad.id != id);
    }

    /// For the Activity: what the pad shall play and show now (`pack`); 0 is nothing.
    pub fn output(&self, id: i32) -> i64 {
        self.pads
            .iter()
            .find(|pad| pad.id == id)
            .map_or(0, |pad| pad.output)
    }

    /// Once a frame, after the pads' states went to `input`. `ids`: the device behind each pad number.
    pub fn poll(&mut self, input: &mut InputState, ids: &[Option<i32>; MAX_GAMEPADS], dt: f32) {
        for pad in &mut self.pads {
            let motion = pad.mean.take(dt);
            let Some(number) = ids.iter().position(|id| *id == Some(pad.id)) else {
                pad.output = 0;
                continue;
            };
            let kind = input.gamepad_kind_at(number);
            let mut frame = ExtrasFrame {
                features: pad.features,
                motion: motion.and_then(|m| android_motion(kind, m.gyro, m.accel)),
                ..ExtrasFrame::default()
            };
            if android_motion(kind, [0.0; 3], [0.0; 3]).is_none() {
                frame.features &= !FEATURE_MOTION;
            }
            input.pad_extras[number].report(&frame, dt);
            let mut motors = (0.0, 0.0);
            if let Some(request) = input.pad_rumble_mut(number) {
                if request[2] > 0.0 {
                    motors = (request[0], request[1]);
                }
                request[2] = (request[2] - dt).max(0.0);
            }
            pad.output = pack(motors.0, motors.1, input.pad_extras[number].outputs());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{PadFrame, GAMEPAD_KIND_XBOX};
    use crate::pad_extras::TiltFusion;

    const G: f32 = STANDARD_GRAVITY;

    #[test]
    fn a_pad_lying_flat_feels_one_g_upwards() {
        let flat = |kind, accel| android_motion(kind, [0.0; 3], accel).unwrap().accel;
        assert_eq!(
            flat(GAMEPAD_KIND_PLAYSTATION, [0.0, G, 0.0]),
            [0.0, 1.0, 0.0]
        );
        assert_eq!(flat(GAMEPAD_KIND_NINTENDO, [0.0, 0.0, G]), [0.0, 1.0, 0.0]);
        assert!(android_motion(GAMEPAD_KIND_XBOX, [0.0; 3], [0.0, G, 0.0]).is_none());
    }

    /// Raise the top edge by a quarter turn: where the gyro takes the tilt is where gravity then says it is.
    #[test]
    fn a_turn_and_the_gravity_after_it_agree() {
        let quarter = std::f32::consts::FRAC_PI_2;
        for (kind, flat, gyro, raised) in [
            (
                GAMEPAD_KIND_PLAYSTATION,
                [0.0, G, 0.0],
                [quarter, 0.0, 0.0],
                [0.0, 0.0, -G],
            ),
            // Its Y points to the left, so that turn is about -Y; up is then towards the triggers, its X.
            (
                GAMEPAD_KIND_NINTENDO,
                [0.0, 0.0, G],
                [0.0, -quarter, 0.0],
                [G, 0.0, 0.0],
            ),
        ] {
            let mut tilt = TiltFusion::default();
            tilt.update(android_motion(kind, [0.0; 3], flat).as_ref(), 0.01);
            for _ in 0..100 {
                tilt.update(android_motion(kind, gyro, [0.0; 3]).as_ref(), 0.01);
            }
            assert!((tilt.pitch() - quarter).abs() < 0.01, "by the gyro");
            for _ in 0..100 {
                tilt.update(android_motion(kind, [0.0; 3], raised).as_ref(), 0.01);
            }
            assert!((tilt.pitch() - quarter).abs() < 0.01, "by gravity");
        }
    }

    fn connected(kind: u8, features: u32) -> (InputState, AndroidExtras) {
        let mut input = InputState::new();
        input.set_pad(
            0,
            Some(&PadFrame {
                kind,
                ..PadFrame::default()
            }),
        );
        let mut extras = AndroidExtras::new();
        extras.features(7, features);
        extras.poll(&mut input, &[Some(7), None, None, None], 0.016);
        (input, extras)
    }

    #[test]
    fn requests_reach_the_activity() {
        let (mut input, mut extras) = connected(GAMEPAD_KIND_PLAYSTATION, u32::MAX);
        let ids = [Some(7), None, None, None];
        assert_eq!(input.pad_extras[0].features(), POSSIBLE);
        assert_eq!(extras.output(7), 0);
        input.pad_extras[0].set_light(1.0, 2.0, 3.0);
        input.pad_extras[0].set_player_lights(4.0);
        input.pad_extras[0].set_motion_enabled(true);
        input.rumble = [1.0, 0.0, 0.02];
        extras.poll(&mut input, &ids, 0.016);
        let out = extras.output(7);
        assert_eq!((out & 0xff, out >> 8 & 0xff), (255, 0));
        assert_eq!(out >> 16 & 0x1ff_ffff, 0x101_0203);
        assert_eq!(out >> 41 & 0b1_1100 | out >> 41 & 0b11, 0b1_1100);
        // The rumble's time is over, the rest stays.
        extras.poll(&mut input, &ids, 0.016);
        extras.poll(&mut input, &ids, 0.016);
        assert_eq!(extras.output(7), out & !0xffff);
        // Without a number, and once lost, it plays nothing.
        extras.poll(&mut input, &[None; 4], 0.016);
        assert_eq!(extras.output(7), 0);
        extras.lost(7);
        assert_eq!(extras.output(7), 0);
    }

    #[test]
    fn motion_reaches_the_game() {
        let (mut input, mut extras) = connected(GAMEPAD_KIND_NINTENDO, FEATURE_MOTION);
        let ids = [Some(7), None, None, None];
        input.pad_extras[0].set_motion_enabled(true);
        extras.motion(7, [0.0, -2.0, 0.0], [0.0, 0.0, G]);
        extras.motion(7, [0.0, -4.0, 0.0], [0.0, 0.0, G]);
        extras.motion(9, [9.0; 3], [9.0; 3]); // a pad nobody announced
        extras.poll(&mut input, &ids, 0.016);
        assert_eq!(input.pad_extras[0].gyro(0), 3.0);
        assert!((input.pad_extras[0].accel(1) - 1.0).abs() < 1e-6);
        // A pad whose axes nobody knows has no motion.
        let (input, _) = connected(GAMEPAD_KIND_XBOX, FEATURE_MOTION | FEATURE_HAPTICS);
        assert_eq!(input.pad_extras[0].features(), FEATURE_HAPTICS);
    }
}
