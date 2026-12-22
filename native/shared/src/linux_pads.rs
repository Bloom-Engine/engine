//! Linux evdev (/dev/input/eventN) without the I/O: which node is what, and what its events mean. One pad is
//! several nodes: sticks and buttons, and for some drivers a second node for motion and a third for
//! the touchpad. The buttons and axes go by `pad_maps::LinuxPad`, as those of the joystick interface do.

use crate::pad_extras::{MotionSample, PadTouch, PAD_FINGERS};
use crate::pad_maps::LinuxPad;

// linux/input-event-codes.h
pub const EV_SYN: u16 = 0x00;
pub const EV_KEY: u16 = 0x01;
pub const EV_ABS: u16 = 0x03;
pub const EV_FF: u16 = 0x15;
pub const SYN_REPORT: u16 = 0;
pub const SYN_DROPPED: u16 = 3;
pub const FF_RUMBLE: u16 = 0x50;
/// Bytes of a bit set of all keys, axes, properties and force effects.
pub const KEY_BYTES: usize = 96;
pub const ABS_BYTES: usize = 8;
pub const PROP_BYTES: usize = 4;
pub const FF_BYTES: usize = 16;

/// The bus of a USB device in `struct input_id` (linux/input.h).
pub const BUS_USB: u16 = 0x03;

const BTN_LEFT: u16 = 0x110;
/// BTN_MISC up to the last code before BTN_JOYSTICK: drawing tablets, 3D mice, mice.
const POINTER_KEYS: std::ops::RangeInclusive<u16> = 0x100..=0x11f;
/// BTN_DIGI up to the last code before BTN_WHEEL: pens, touchpads, touchscreens.
const TOUCH_KEYS: std::ops::RangeInclusive<u16> = 0x140..=0x14f;
/// BTN_TRIGGER_HAPPY1 to 40: the buttons after the first 16.
const MORE_KEYS: std::ops::RangeInclusive<u16> = 0x2c0..=0x2e7;
/// Left Ctrl, Caps Lock, Num Lock, Insert, Mute, Calculator, File, Mail, Play/Pause, brightness down: with four of
/// them it is a keyboard, whatever else it claims to have (udev's rule, udev-builtin-input_id.c).
const KEYBOARD_KEYS: [u16; 10] = [29, 58, 69, 110, 113, 140, 144, 155, 164, 224];
/// BTN_JOYSTICK up to the last code before BTN_GAMEPAD.
const JOYSTICK_KEYS: std::ops::RangeInclusive<u16> = 0x120..=0x12f;
/// BTN_SOUTH to BTN_THUMBR.
const GAMEPAD_KEYS: std::ops::RangeInclusive<u16> = 0x130..=0x13e;
const DPAD_KEYS: std::ops::RangeInclusive<u16> = 0x220..=0x223;
const BTN_TOOL_PEN: u16 = 0x140;
const BTN_STYLUS: u16 = 0x14b;
const INPUT_PROP_BUTTONPAD: u16 = 0x02;
const INPUT_PROP_ACCELEROMETER: u16 = 0x06;
const ABS_X: u16 = 0x00;
const ABS_Y: u16 = 0x01;
const ABS_Z: u16 = 0x02;
const ABS_RX: u16 = 0x03;
const ABS_RZ: u16 = 0x05;
const ABS_THROTTLE: u16 = 0x06;
const ABS_WHEEL: u16 = 0x08;
const ABS_HAT0X: u16 = 0x10;
pub const ABS_MT_SLOT: u16 = 0x2f;
pub const ABS_MT_POSITION_X: u16 = 0x35;
pub const ABS_MT_POSITION_Y: u16 = 0x36;
pub const ABS_MT_TRACKING_ID: u16 = 0x39;

/// Whether bit `n` is set in one of the kernel's bit sets.
pub fn has_bit(bits: &[u8], n: u16) -> bool {
    bits.get(usize::from(n / 8))
        .is_some_and(|byte| byte & (1 << (n % 8)) != 0)
}

/// Every set bit.
pub fn set_bits(bits: &[u8]) -> Vec<u16> {
    (0..bits.len() as u16 * 8)
        .filter(|n| has_bit(bits, *n))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeRole {
    /// Sticks and buttons, by the kernel's gamepad codes.
    Pad,
    /// Something with joystick codes, whose buttons nobody can place, or a wheel or pedals. It gets a number after
    /// the pads.
    Stick,
    Motion,
    Touchpad,
}

/// What a node is, from its bit sets (EVIOCGBIT of EV_KEY and EV_ABS, EVIOCGPROP) and its bus
/// (EVIOCGID); None for anything else.
pub fn role(keys: &[u8], axes: &[u8], props: &[u8], bus: u16) -> Option<NodeRole> {
    if has_bit(props, INPUT_PROP_ACCELEROMETER) {
        return has_bit(axes, ABS_X).then_some(NodeRole::Motion);
    }
    if has_bit(props, INPUT_PROP_BUTTONPAD) {
        return has_bit(axes, ABS_MT_POSITION_X).then_some(NodeRole::Touchpad);
    }
    // The buttons of a drawing tablet use the same codes.
    if has_bit(keys, BTN_TOOL_PEN) || has_bit(keys, BTN_STYLUS) {
        return None;
    }
    let any = |mut codes: std::ops::RangeInclusive<u16>| codes.any(|code| has_bit(keys, code));
    let moves = (has_bit(axes, ABS_X) && has_bit(axes, ABS_Y)) || has_bit(axes, ABS_HAT0X);
    if any(GAMEPAD_KEYS) && (moves || any(DPAD_KEYS)) {
        Some(NodeRole::Pad)
    } else if any(JOYSTICK_KEYS) && moves || is_wheel_or_pedals(keys, axes, bus) {
        Some(NodeRole::Stick)
    } else {
        None
    }
}

/// Wheels and pedals often have neither X and Y nor a hat, and pedals often no button. The axes are those by which the
/// kernel's joystick interface takes a device (joydev_ids in drivers/input/joydev.c), which is less strict otherwise.
fn is_wheel_or_pedals(keys: &[u8], axes: &[u8], bus: u16) -> bool {
    let any = |mut codes: std::ops::RangeInclusive<u16>| codes.any(|code| has_bit(keys, code));
    let steers = [ABS_X, ABS_Z, ABS_THROTTLE, ABS_WHEEL]
        .iter()
        .any(|code| has_bit(axes, *code));
    if !steers || any(POINTER_KEYS) || any(TOUCH_KEYS) {
        return false;
    }
    if keys.iter().all(|byte| *byte == 0) {
        // A laptop's accelerometer looks the same, and not every driver marks it as one; but it is not on USB.
        return bus == BUS_USB;
    }
    let typing = KEYBOARD_KEYS.iter().filter(|code| has_bit(keys, **code));
    (any(JOYSTICK_KEYS) || any(GAMEPAD_KEYS) || any(MORE_KEYS)) && typing.count() < 4
}

/// Whether `list` names this USB id. The list is Steam's (SDL_GAMECONTROLLER_IGNORE_DEVICES, "0x054c/0x0ce6,..."):
/// the pads it passes on as virtual ones, which a game would otherwise see twice.
pub fn is_ignored(list: &str, vendor: u16, product: u16) -> bool {
    let number = |s: &str| u16::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    list.to_ascii_lowercase().split(',').any(|entry| {
        entry
            .split_once('/')
            .is_some_and(|(v, p)| number(v) == Some(vendor) && number(p) == Some(product))
    })
}

/// An axis as EVIOCGABS describes it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AbsRange {
    pub min: i32,
    pub max: i32,
    pub flat: i32,
    /// Counts for a unit: a g, or a degree a second.
    pub resolution: i32,
}

impl AbsRange {
    /// `value` on the joystick interface's scale, -32767..32767, by the kernel's own formula
    /// (drivers/input/joydev.c), so that a pad reads the same through either interface.
    pub fn scale(&self, value: i32) -> i16 {
        let (min, max) = (i64::from(self.min), i64::from(self.max));
        let (value, flat) = (i64::from(value), i64::from(self.flat));
        let scaled = if min == max {
            value
        } else {
            let middle = (max + min) / 2;
            let (below, above) = (middle - flat, middle + flat);
            let half = (max - min) / 2 - 2 * flat;
            let slope = if half == 0 { 0 } else { (1 << 29) / half };
            if value <= below {
                (slope * (value - below)) >> 14
            } else if value < above {
                0
            } else {
                (slope * (value - above)) >> 14
            }
        };
        scaled.clamp(-32767, 32767) as i16
    }
}

/// A `Pad` or `Stick` node.
pub struct EvdevPad {
    pub pad: LinuxPad,
    axes: Vec<(u16, AbsRange)>,
}

impl EvdevPad {
    /// `keys`, `axes`: the codes it has. `driver`: the kernel driver's name, "" if unknown.
    pub fn new(name: &str, driver: &str, keys: &[u16], axes: &[(u16, AbsRange)]) -> Self {
        let codes: Vec<u8> = axes.iter().map(|(code, _)| *code as u8).collect();
        Self {
            pad: LinuxPad::new(name, driver, keys, &codes),
            axes: axes.to_vec(),
        }
    }

    pub fn axis_codes(&self) -> impl Iterator<Item = u16> + '_ {
        self.axes.iter().map(|(code, _)| *code)
    }

    /// One `input_event`, or a value read when the node was opened.
    pub fn event(&mut self, kind: u16, code: u16, value: i32) {
        match kind {
            // (2 is a repeat)
            EV_KEY => self.pad.set_key(code, value != 0),
            EV_ABS => {
                if let Some((_, range)) = self.axes.iter().find(|(c, _)| *c == code) {
                    self.pad.set_abs(code as u8, range.scale(value));
                }
            }
            _ => {}
        }
    }
}

/// The axes of a `Motion` node, by its driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SensorAxes {
    /// Those of `pad_extras`: hid-playstation and hid-sony pass Sony's own on, hid-steam turns the
    /// Steam Deck's into the same.
    Ours,
    /// hid-nintendo (`joycon_parse_imu_report`): X towards the triggers, Y to the left, Z up out of the buttons.
    Nintendo,
}

/// A `Motion` node: accelerometer on X, Y, Z, gyro on RX, RY, RZ.
pub struct EvdevMotion {
    axes: SensorAxes,
    resolution: [f32; 6],
    raw: [i32; 6],
}

impl EvdevMotion {
    /// None for a driver whose axes are not known, and for a node without a gyro or without units (a
    /// DualShock 3's, whose axes are others).
    pub fn new(name: &str, driver: &str, axes: &[(u16, AbsRange)]) -> Option<Self> {
        let which = match driver {
            "playstation" | "sony" => SensorAxes::Ours,
            "hid-steam" if name.contains("Deck") => SensorAxes::Ours,
            "nintendo" => SensorAxes::Nintendo,
            _ => return None,
        };
        let mut resolution = [0.0; 6];
        for (code, out) in (ABS_X..=ABS_RZ).zip(&mut resolution) {
            let (_, range) = axes.iter().find(|(c, _)| *c == code)?;
            if range.resolution <= 0 {
                return None;
            }
            *out = range.resolution as f32;
        }
        Some(Self {
            axes: which,
            resolution,
            raw: [0; 6],
        })
    }

    pub fn event(&mut self, kind: u16, code: u16, value: i32) {
        if kind == EV_ABS && code <= ABS_RZ {
            self.raw[usize::from(code)] = value;
        }
    }

    /// The reading, in `pad_extras`' axes. One is complete with each SYN_REPORT.
    pub fn sample(&self) -> MotionSample {
        let read = |i: usize| self.raw[i] as f32 / self.resolution[i];
        let turn = |v: [f32; 3]| match self.axes {
            SensorAxes::Ours => v,
            SensorAxes::Nintendo => [-v[1], v[2], -v[0]],
        };
        let gyro = usize::from(ABS_RX);
        MotionSample {
            gyro: turn([read(gyro), read(gyro + 1), read(gyro + 2)]).map(f32::to_radians),
            accel: turn([read(0), read(1), read(2)]),
            has_gyro: true,
        }
    }
}

/// A `Touchpad` node (multitouch protocol B).
#[derive(Clone, Copy, Debug, Default)]
pub struct EvdevTouchpad {
    size: (f32, f32),
    slot: usize,
    fingers: [(i32, i32, bool); PAD_FINGERS],
    /// The touchpad pressed down.
    pub click: bool,
}

impl EvdevTouchpad {
    pub fn new(axes: &[(u16, AbsRange)]) -> Option<Self> {
        let most = |code: u16| {
            let range = axes.iter().find(|(c, _)| *c == code)?.1;
            (range.max > 0).then_some(range.max as f32)
        };
        Some(Self {
            size: (most(ABS_MT_POSITION_X)?, most(ABS_MT_POSITION_Y)?),
            ..Self::default()
        })
    }

    pub fn event(&mut self, kind: u16, code: u16, value: i32) {
        match (kind, code) {
            (EV_KEY, BTN_LEFT) => self.click = value != 0,
            (EV_ABS, ABS_MT_SLOT) => self.slot = usize::try_from(value).unwrap_or(usize::MAX),
            (EV_ABS, _) => {
                let Some(finger) = self.fingers.get_mut(self.slot) else {
                    return;
                };
                match code {
                    ABS_MT_POSITION_X => finger.0 = value,
                    ABS_MT_POSITION_Y => finger.1 = value,
                    ABS_MT_TRACKING_ID => finger.2 = value >= 0,
                    _ => {}
                }
            }
            _ => {}
        }
    }

    pub fn touches(&self) -> [PadTouch; PAD_FINGERS] {
        self.fingers.map(|(x, y, active)| PadTouch {
            x: (x as f32 / self.size.0).clamp(0.0, 1.0),
            y: (y as f32 / self.size.1).clamp(0.0, 1.0),
            active,
        })
    }
}

/// Which of a pad's `lamps` player lights are lit for `player` (0 = none): five are a DualSense's, symmetrical as its
/// console shows them; four count up, as Nintendo's do.
pub fn player_lamps(lamps: usize, player: u8) -> Vec<bool> {
    let bits: u8 = match (lamps, player.min(4)) {
        (5, player) => [0, 0b00100, 0b01010, 0b10101, 0b11011][usize::from(player)],
        (_, player) => (1 << player) - 1,
    };
    (0..lamps).map(|lamp| bits & (1 << lamp) != 0).collect()
}

#[cfg(test)]
#[path = "linux_pads_tests.rs"]
mod tests;
