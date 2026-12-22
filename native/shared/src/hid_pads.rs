//! PlayStation pads read straight from their HID reports, for platforms whose
//! own pad API does not speak to them (Windows: XInput is Xbox-only). Pure
//! byte parsing and report building, no I/O: a platform opens the device,
//! hands every input report to `parse_report` (sticks and buttons) and
//! `parse_extras` (motion and touchpad), and writes what `output_report` builds:
//! one report for rumble, light bar, player lights and trigger effects together.
//!
//! The report layouts are the publicly documented ones the Linux kernel's
//! hid-playstation / hid-sony drivers and SDL use.

use crate::input::{
    PadFrame, BUTTON_BACK, BUTTON_DPAD_DOWN, BUTTON_DPAD_LEFT, BUTTON_DPAD_RIGHT, BUTTON_DPAD_UP,
    BUTTON_EAST, BUTTON_GUIDE, BUTTON_LEFT_BUMPER, BUTTON_LEFT_STICK, BUTTON_MISC, BUTTON_NORTH,
    BUTTON_RIGHT_BUMPER, BUTTON_RIGHT_STICK, BUTTON_SOUTH, BUTTON_START, BUTTON_WEST,
    GAMEPAD_KIND_PLAYSTATION,
};
use crate::pad_extras::{
    MotionSample, PadOutputs, PadTouch, TriggerEffect, TriggerMode, FEATURE_HAPTICS, FEATURE_LIGHT,
    FEATURE_MOTION, FEATURE_PLAYER_LIGHTS, FEATURE_TOUCHPAD, FEATURE_TRIGGER_EFFECTS, PAD_FINGERS,
};

pub const VID_SONY: u16 = 0x054C;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HidPadModel {
    /// PS4 pad (both revisions and the USB wireless adapter).
    DualShock4,
    /// PS5 pad and the DualSense Edge.
    DualSense,
}

/// The model of a USB vendor/product id pair, if it is one we read.
pub fn model_for(vid: u16, pid: u16) -> Option<HidPadModel> {
    match (vid, pid) {
        (VID_SONY, 0x05C4 | 0x09CC | 0x0BA0) => Some(HidPadModel::DualShock4),
        (VID_SONY, 0x0CE6 | 0x0DF2) => Some(HidPadModel::DualSense),
        _ => None,
    }
}

/// One stick byte (0 = left/up, 255 = right/down) as -1..1.
fn stick(v: u8) -> f32 {
    let d = v as f32 - 128.0;
    if d < 0.0 {
        d / 128.0
    } else {
        d / 127.0
    }
}

/// The three button bytes both pads share: `b0` hat (low nibble) + face
/// buttons, `b1` shoulders/sticks/menu, `b2` PS + touchpad click.
fn buttons(frame: &mut PadFrame, b0: u8, b1: u8, b2: u8) {
    let hat = b0 & 0x0F;
    // 0 = N, clockwise in eighths, 8+ = released.
    let (up, right, down, left) = match hat {
        0 => (true, false, false, false),
        1 => (true, true, false, false),
        2 => (false, true, false, false),
        3 => (false, true, true, false),
        4 => (false, false, true, false),
        5 => (false, false, true, true),
        6 => (false, false, false, true),
        7 => (true, false, false, true),
        _ => (false, false, false, false),
    };
    frame.set_button(BUTTON_DPAD_UP, up);
    frame.set_button(BUTTON_DPAD_RIGHT, right);
    frame.set_button(BUTTON_DPAD_DOWN, down);
    frame.set_button(BUTTON_DPAD_LEFT, left);
    frame.set_button(BUTTON_WEST, b0 & 0x10 != 0); // square
    frame.set_button(BUTTON_SOUTH, b0 & 0x20 != 0); // cross
    frame.set_button(BUTTON_EAST, b0 & 0x40 != 0); // circle
    frame.set_button(BUTTON_NORTH, b0 & 0x80 != 0); // triangle
    frame.set_button(BUTTON_LEFT_BUMPER, b1 & 0x01 != 0);
    frame.set_button(BUTTON_RIGHT_BUMPER, b1 & 0x02 != 0);
    // 0x04 / 0x08 are L2 / R2 pressed past a threshold: the triggers are axes.
    frame.set_button(BUTTON_BACK, b1 & 0x10 != 0); // share / create
    frame.set_button(BUTTON_START, b1 & 0x20 != 0); // options
    frame.set_button(BUTTON_LEFT_STICK, b1 & 0x40 != 0);
    frame.set_button(BUTTON_RIGHT_STICK, b1 & 0x80 != 0);
    frame.set_button(BUTTON_GUIDE, b2 & 0x01 != 0);
    frame.set_button(BUTTON_MISC, b2 & 0x02 != 0); // touchpad click
}

/// The DualShock 4 layout (also the DualSense's short Bluetooth report):
/// sticks at `o..o+4`, buttons `o+4..o+7`, triggers `o+7`, `o+8`.
fn parse_ds4_layout(r: &[u8], o: usize) -> Option<PadFrame> {
    if r.len() < o + 9 {
        return None;
    }
    let mut f = PadFrame {
        kind: GAMEPAD_KIND_PLAYSTATION,
        axes: [
            stick(r[o]),
            stick(r[o + 1]),
            stick(r[o + 2]),
            stick(r[o + 3]),
            r[o + 7] as f32 / 255.0,
            r[o + 8] as f32 / 255.0,
        ],
        buttons: 0,
    };
    buttons(&mut f, r[o + 4], r[o + 5], r[o + 6]);
    Some(f)
}

/// The DualSense's full layout: sticks at `o..o+4`, triggers `o+4`, `o+5`,
/// a sequence byte, buttons `o+7..o+10`.
fn parse_dualsense_layout(r: &[u8], o: usize) -> Option<PadFrame> {
    if r.len() < o + 10 {
        return None;
    }
    let mut f = PadFrame {
        kind: GAMEPAD_KIND_PLAYSTATION,
        axes: [
            stick(r[o]),
            stick(r[o + 1]),
            stick(r[o + 2]),
            stick(r[o + 3]),
            r[o + 4] as f32 / 255.0,
            r[o + 5] as f32 / 255.0,
        ],
        buttons: 0,
    };
    buttons(&mut f, r[o + 7], r[o + 8], r[o + 9]);
    Some(f)
}

/// One input report (byte 0 the report id) as a pad state, or None for a
/// report that carries no pad state. `bluetooth`: the pad is connected over
/// Bluetooth (its reports differ from USB).
pub fn parse_report(model: HidPadModel, bluetooth: bool, r: &[u8]) -> Option<PadFrame> {
    let id = *r.first()?;
    match (model, bluetooth, id) {
        (HidPadModel::DualSense, false, 0x01) => parse_dualsense_layout(r, 1),
        (HidPadModel::DualSense, true, 0x31) => parse_dualsense_layout(r, 2),
        // Before the pad is switched to full reports, Bluetooth sends a short
        // one in the DualShock 4 layout.
        (HidPadModel::DualSense, true, 0x01) => parse_ds4_layout(r, 1),
        (HidPadModel::DualShock4, _, 0x01) => parse_ds4_layout(r, 1),
        (HidPadModel::DualShock4, true, 0x11) => parse_ds4_layout(r, 3),
        _ => None,
    }
}

/// CRC-32 (IEEE, reflected, as zlib computes it).
fn crc32<'a>(bytes: impl Iterator<Item = &'a u8>) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// The CRC Bluetooth output reports carry: over the byte 0xA2 (the HID
/// "output" header) followed by the report.
fn bt_crc(report: &[u8]) -> u32 {
    crc32(std::iter::once(&0xA2u8).chain(report.iter()))
}

/// What a model has (`FEATURE_*` bits).
pub fn features(model: HidPadModel) -> u32 {
    let both = FEATURE_LIGHT | FEATURE_MOTION | FEATURE_TOUCHPAD | FEATURE_HAPTICS;
    match model {
        HidPadModel::DualShock4 => both,
        HidPadModel::DualSense => both | FEATURE_PLAYER_LIGHTS | FEATURE_TRIGGER_EFFECTS,
    }
}

// ---- motion and touchpad ------------------------------------------------------

fn le16(r: &[u8], at: usize) -> i16 {
    i16::from_le_bytes([r[at], r[at + 1]])
}

/// The feature report with the sensors' calibration: (report id, bytes to ask for). Reading it over
/// Bluetooth also switches the pad to its full reports, without which it sends neither motion nor touch.
pub fn calibration_request(model: HidPadModel, bluetooth: bool) -> (u8, usize) {
    match (model, bluetooth) {
        (HidPadModel::DualShock4, false) => (0x02, 37),
        (HidPadModel::DualShock4, true) | (HidPadModel::DualSense, _) => (0x05, 41),
    }
}

/// Turns a pad's raw sensor counts into rad/s and g.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibration {
    /// Per axis: rad/s for one count.
    gyro: [f32; 3],
    /// Per axis: the count at 0 g, and g for one count.
    accel: [(f32, f32); 3],
}

impl Default for Calibration {
    /// The nominal scale: 16 counts for a degree a second, 8192 for a g.
    fn default() -> Self {
        Self {
            gyro: [(1.0f32 / 16.0).to_radians(); 3],
            accel: [(0.0, 1.0 / 8192.0); 3],
        }
    }
}

impl Calibration {
    /// From the feature report (byte 0 its id). An axis whose numbers make no sense, as clones send them,
    /// keeps the nominal scale; so does everything for a report that is not the one asked for.
    pub fn parse(model: HidPadModel, bluetooth: bool, r: &[u8]) -> Self {
        let mut out = Self::default();
        if r.len() < 35 || r[0] != calibration_request(model, bluetooth).0 {
            return out;
        }
        let word = |i: usize| i32::from(le16(r, 1 + 2 * i));
        // Words: 0..3 gyro bias, 3..9 gyro at plus and minus `speed`, 9 and 10 the speeds (deg/s),
        // 11..17 the accelerometer at plus and minus 1 g.
        let speeds = (word(9) + word(10)) as f32;
        for axis in 0..3 {
            let (plus, minus) = if model == HidPadModel::DualShock4 && bluetooth {
                (word(3 + axis), word(6 + axis))
            } else {
                (word(3 + 2 * axis), word(4 + 2 * axis))
            };
            // The bias belongs in the span, not in the readings: the pad has taken it off those.
            let span = ((plus - word(axis)).abs() + (minus - word(axis)).abs()) as f32;
            let scale = (speeds / span).to_radians();
            let sane = |scale: f32, nominal: f32| (scale / nominal - 1.0).abs() < 0.5;
            if span > 0.0 && sane(scale, out.gyro[axis]) {
                out.gyro[axis] = scale;
            }
            let (plus, minus) = (word(11 + 2 * axis), word(12 + 2 * axis));
            let span = (plus - minus) as f32;
            let zero = (plus + minus) as f32 / 2.0;
            if span > 0.0 && sane(2.0 / span, out.accel[axis].1) && zero.abs() < 1024.0 {
                out.accel[axis] = (zero, 2.0 / span);
            }
        }
        out
    }

    fn sample(&self, gyro: [i16; 3], accel: [i16; 3]) -> MotionSample {
        let w: [f32; 3] = std::array::from_fn(|i| f32::from(gyro[i]) * self.gyro[i]);
        let a: [f32; 3] =
            std::array::from_fn(|i| (f32::from(accel[i]) - self.accel[i].0) * self.accel[i].1);
        // The pads' own axes are those of `pad_extras`: X right, Y up out of the buttons, Z towards the
        // player, turns by the right-hand rule, and the accelerometer counts what the pad feels.
        MotionSample {
            gyro: w,
            accel: a,
            has_gyro: true,
        }
    }
}

/// The motion and the touchpad of one input report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReportExtras {
    pub motion: MotionSample,
    pub touches: [PadTouch; PAD_FINGERS],
}

/// A finger: bit 7 set = not touching, then 12 bits of x and 12 of y.
fn touch(r: &[u8], at: usize, size: (f32, f32)) -> PadTouch {
    let x = u16::from(r[at + 1]) | (u16::from(r[at + 2] & 0x0F) << 8);
    let y = u16::from(r[at + 2] >> 4) | (u16::from(r[at + 3]) << 4);
    PadTouch {
        x: (f32::from(x) / (size.0 - 1.0)).min(1.0),
        y: (f32::from(y) / (size.1 - 1.0)).min(1.0),
        active: r[at] & 0x80 == 0,
    }
}

/// What `parse_report` leaves out of the same report. None for one without it, such as the short
/// reports a pad sends over Bluetooth before `calibration_request` was read.
pub fn parse_extras(
    model: HidPadModel,
    bluetooth: bool,
    calibration: &Calibration,
    r: &[u8],
) -> Option<ReportExtras> {
    let id = *r.first()?;
    // Where the gyro, the accelerometer and the first finger start.
    let (gyro, fingers, size) = match (model, bluetooth, id) {
        (HidPadModel::DualSense, false, 0x01) => (16, 33, (1920.0, 1080.0)),
        (HidPadModel::DualSense, true, 0x31) => (17, 34, (1920.0, 1080.0)),
        (HidPadModel::DualShock4, false, 0x01) => (13, 35, (1920.0, 942.0)),
        (HidPadModel::DualShock4, true, 0x11) => (15, 37, (1920.0, 942.0)),
        _ => return None,
    };
    // A DualShock 4 report has several touch packets of 9 bytes, the newest last; the byte before the
    // first one's time counts them.
    let fingers = if model == HidPadModel::DualShock4 {
        let most = if bluetooth { 4 } else { 3 };
        let packets = usize::from(*r.get(fingers - 2)?).clamp(1, most);
        fingers + 9 * (packets - 1)
    } else {
        fingers
    };
    if r.len() < fingers + 8 {
        return None;
    }
    let axes = |at: usize| [le16(r, at), le16(r, at + 2), le16(r, at + 4)];
    Some(ReportExtras {
        motion: calibration.sample(axes(gyro), axes(gyro + 6)),
        touches: [touch(r, fingers, size), touch(r, fingers + 4, size)],
    })
}

// ---- output -------------------------------------------------------------------

/// Everything one output report sets. What is None was never asked for, and the report leaves it alone.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HidOutput {
    /// The motors, 0..255: `low` the heavy (left, low-frequency) one, `high` the light (right) one.
    pub low: u8,
    pub high: u8,
    pub light: Option<[u8; 3]>,
    /// 0 = none lit, 1..=4.
    pub player: Option<u8>,
    /// Left, right.
    pub triggers: Option<[TriggerEffect; 2]>,
}

/// The light a pad gets back when nobody asks for one any more: the dim blue of a pad on its own.
const LIGHT_AT_REST: [u8; 3] = [0, 0, 64];

impl HidOutput {
    /// What to write next: the motors and the game's requests (`PadExtras::outputs`; the default to end all
    /// effects), where `self` was written last. Something once set and no longer asked for goes
    /// back to rest. Write a report only when the result differs from `self`: rumble and light share one.
    pub fn next(&self, low: u8, high: u8, asked: &PadOutputs) -> Self {
        let effects = asked.triggers != [TriggerEffect::OFF; 2];
        Self {
            low,
            high,
            light: asked.light.or(self.light.map(|_| LIGHT_AT_REST)),
            player: asked.player.or(self.player.map(|_| 0)),
            triggers: (effects || self.triggers.is_some()).then_some(asked.triggers),
        }
    }
}

/// An adaptive trigger's 11 bytes: the mode, then ten zones along its travel.
fn trigger_bytes(effect: &TriggerEffect) -> [u8; 11] {
    let mut out = [0u8; 11];
    let step = |v: f32, steps: f32| (v.clamp(0.0, 1.0) * steps).round() as u16;
    // 1..=8, sent less one
    let strength = u32::from(step(effect.strength, 8.0).max(1) - 1);
    let first = step(effect.start, 9.0);
    let zones = |out: &mut [u8; 11]| {
        let (mut on, mut strengths) = (0u16, 0u32);
        for zone in first..10 {
            on |= 1 << zone;
            strengths |= strength << (3 * zone);
        }
        out[1..3].copy_from_slice(&on.to_le_bytes());
        out[3..7].copy_from_slice(&strengths.to_le_bytes());
    };
    match effect.mode {
        TriggerMode::Off => out[0] = 0x05,
        TriggerMode::Resistance => {
            out[0] = 0x21;
            zones(&mut out);
        }
        TriggerMode::Weapon => {
            out[0] = 0x25;
            let from = first.clamp(2, 7);
            let to = step(effect.end, 9.0).clamp(from + 1, 8);
            out[1..3].copy_from_slice(&((1u16 << from) | (1 << to)).to_le_bytes());
            out[3] = strength as u8;
        }
        TriggerMode::Vibration => {
            out[0] = 0x26;
            zones(&mut out);
            out[9] = step(effect.frequency, 255.0).max(1) as u8; // Hz
        }
    }
    out
}

/// The DualSense's five player lights, symmetrical as the console shows them.
fn player_bits(player: u8) -> u8 {
    [0x00, 0x04, 0x0A, 0x15, 0x1B][usize::from(player.min(4))]
}

/// A DualSense output report around the 47 bytes that USB and Bluetooth share.
fn dualsense_report(bluetooth: bool, seq: u8, common: &[u8; 47]) -> Vec<u8> {
    if !bluetooth {
        let mut r = vec![0x02];
        r.extend_from_slice(common);
        return r;
    }
    let mut r = vec![0u8; 78];
    r[0] = 0x31;
    r[1] = (seq & 0x0F) << 4;
    r[2] = 0x10; // tag
    r[3..50].copy_from_slice(common);
    let crc = bt_crc(&r[..74]);
    r[74..78].copy_from_slice(&crc.to_le_bytes());
    r
}

/// To write once before the first report with a light, to a DualSense on Bluetooth: it ends the blue
/// animation of connecting, which the pad would go on showing. None for the others.
pub fn light_setup_report(model: HidPadModel, bluetooth: bool, seq: u8) -> Option<Vec<u8>> {
    (model == HidPadModel::DualSense && bluetooth).then(|| {
        let mut c = [0u8; 47];
        c[38] = 0x02; // the next is valid: light bar setup
        c[41] = 0x02; // light out
        dualsense_report(true, seq, &c)
    })
}

/// The output report that sets everything in `out`. `seq` counts Bluetooth DualSense reports (any
/// value, increment per report).
pub fn output_report(model: HidPadModel, bluetooth: bool, seq: u8, out: &HidOutput) -> Vec<u8> {
    build_output(model, bluetooth, seq, out, true)
}

/// `output_report` without a word about the motors, for a pad whose rumble a system driver plays: this
/// report would stop it.
pub fn output_report_beside_driver(
    model: HidPadModel,
    bluetooth: bool,
    seq: u8,
    out: &HidOutput,
) -> Vec<u8> {
    let out = HidOutput {
        low: 0,
        high: 0,
        ..*out
    };
    build_output(model, bluetooth, seq, &out, false)
}

fn build_output(
    model: HidPadModel,
    bluetooth: bool,
    seq: u8,
    out: &HidOutput,
    motors: bool,
) -> Vec<u8> {
    if model == HidPadModel::DualSense {
        let mut c = [0u8; 47];
        c[0] = if motors { 0x03 } else { 0 }; // compatible vibration + haptics select
        c[2] = out.high;
        c[3] = out.low;
        if let Some([left, right]) = &out.triggers {
            c[0] |= 0x04 | 0x08; // right and left trigger effect
            c[10..21].copy_from_slice(&trigger_bytes(right));
            c[21..32].copy_from_slice(&trigger_bytes(left));
        }
        if let Some(light) = out.light {
            c[1] |= 0x04;
            c[44..47].copy_from_slice(&light);
        }
        if let Some(player) = out.player {
            c[1] |= 0x10;
            c[43] = player_bits(player);
        }
        return dualsense_report(bluetooth, seq, &c);
    }
    let (mut r, at) = if bluetooth {
        let mut r = vec![0u8; 78];
        r[0] = 0x11;
        r[1] = 0xC0 | 0x04; // HID + CRC, 4 ms report interval
        (r, 3)
    } else {
        let mut r = vec![0u8; 32];
        r[0] = 0x05;
        (r, 1)
    };
    r[at] = u8::from(motors);
    r[at + 3] = out.high;
    r[at + 4] = out.low;
    if let Some(light) = out.light {
        r[at] |= 0x02;
        r[at + 5..at + 8].copy_from_slice(&light);
    }
    if bluetooth {
        let crc = bt_crc(&r[..74]);
        r[74..78].copy_from_slice(&crc.to_le_bytes());
    }
    r
}

/// `output_report` for the motors alone; leaves the lights and the triggers alone.
pub fn rumble_report(model: HidPadModel, bluetooth: bool, seq: u8, low: u8, high: u8) -> Vec<u8> {
    let out = HidOutput {
        low,
        high,
        ..HidOutput::default()
    };
    output_report(model, bluetooth, seq, &out)
}

#[cfg(test)]
#[path = "hid_pads_extras_tests.rs"]
mod extras_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn down(f: &PadFrame, b: usize) -> bool {
        f.buttons & (1 << b) != 0
    }

    #[test]
    fn models_by_id() {
        assert_eq!(model_for(0x054C, 0x0CE6), Some(HidPadModel::DualSense));
        assert_eq!(model_for(0x054C, 0x09CC), Some(HidPadModel::DualShock4));
        assert_eq!(model_for(0x2DC8, 0x310A), None);
    }

    #[test]
    fn dualsense_usb_report() {
        let mut r = vec![0u8; 64];
        r[0] = 0x01;
        r[1] = 0; // LX full left
        r[2] = 128; // LY centre
        r[3] = 255; // RX full right
        r[4] = 0; // RY full up
        r[5] = 255; // L2
        r[6] = 0; // R2
        r[8] = 0x20 | 2; // cross + d-pad right
        r[9] = 0x01 | 0x20; // L1 + options
        r[10] = 0x01 | 0x02; // PS + touchpad
        let f = parse_report(HidPadModel::DualSense, false, &r).unwrap();
        assert_eq!(f.kind, GAMEPAD_KIND_PLAYSTATION);
        assert_eq!(f.axes, [-1.0, 0.0, 1.0, -1.0, 1.0, 0.0]);
        for b in [
            BUTTON_SOUTH,
            BUTTON_DPAD_RIGHT,
            BUTTON_LEFT_BUMPER,
            BUTTON_START,
            BUTTON_GUIDE,
            BUTTON_MISC,
        ] {
            assert!(down(&f, b), "button {b}");
        }
        assert_eq!(f.buttons.count_ones(), 6);
    }

    #[test]
    fn dualsense_bluetooth_full_and_short_reports() {
        let mut full = vec![0u8; 78];
        full[0] = 0x31;
        full[2] = 255; // LX (one byte later than USB)
        full[9] = 0x80 | 8; // triangle, d-pad released
        let f = parse_report(HidPadModel::DualSense, true, &full).unwrap();
        assert_eq!(f.axes[0], 1.0);
        assert!(down(&f, BUTTON_NORTH));
        assert_eq!(f.buttons.count_ones(), 1);

        let mut short = vec![0u8; 78];
        short[0] = 0x01;
        short[1] = 128;
        short[2] = 128;
        short[3] = 128;
        short[4] = 128;
        short[5] = 0x10 | 7; // square + up-left
        short[9] = 255; // R2
        let f = parse_report(HidPadModel::DualSense, true, &short).unwrap();
        assert!(down(&f, BUTTON_WEST) && down(&f, BUTTON_DPAD_UP) && down(&f, BUTTON_DPAD_LEFT));
        assert_eq!(f.axes[5], 1.0);
    }

    #[test]
    fn dualshock4_usb_and_bluetooth_reports() {
        let mut usb = vec![0u8; 64];
        usb[0] = 0x01;
        usb[5] = 0x40 | 4; // circle + down
        usb[6] = 0x80; // R3
        usb[7] = 0x01; // PS
        usb[8] = 128; // L2 half
        let f = parse_report(HidPadModel::DualShock4, false, &usb).unwrap();
        assert!(
            down(&f, BUTTON_EAST)
                && down(&f, BUTTON_DPAD_DOWN)
                && down(&f, BUTTON_RIGHT_STICK)
                && down(&f, BUTTON_GUIDE)
        );
        assert!((f.axes[4] - 128.0 / 255.0).abs() < 1e-6);

        let mut bt = vec![0u8; 547];
        bt[0] = 0x11;
        bt[7] = 0x20 | 8; // cross (buttons two bytes later than USB)
        let f = parse_report(HidPadModel::DualShock4, true, &bt).unwrap();
        assert!(down(&f, BUTTON_SOUTH));
        assert_eq!(f.buttons.count_ones(), 1);
    }

    #[test]
    fn reports_without_pad_state_are_ignored() {
        assert!(parse_report(HidPadModel::DualSense, false, &[0x05, 1, 2]).is_none());
        assert!(parse_report(HidPadModel::DualSense, false, &[0x01, 1, 2]).is_none());
        assert!(parse_report(HidPadModel::DualShock4, false, &[]).is_none());
    }

    #[test]
    fn rumble_reports() {
        let r = rumble_report(HidPadModel::DualSense, false, 0, 200, 50);
        assert_eq!((r.len(), r[0], r[3], r[4]), (48, 0x02, 50, 200));
        let r = rumble_report(HidPadModel::DualShock4, false, 0, 200, 50);
        assert_eq!((r.len(), r[0], r[4], r[5]), (32, 0x05, 50, 200));
        let r = rumble_report(HidPadModel::DualSense, true, 3, 200, 50);
        assert_eq!((r.len(), r[0], r[1], r[5], r[6]), (78, 0x31, 0x30, 50, 200));
        let crc = u32::from_le_bytes([r[74], r[75], r[76], r[77]]);
        assert_eq!(crc, bt_crc(&r[..74]));
    }

    #[test]
    fn a_report_beside_a_driver_leaves_the_motors_alone() {
        let out = HidOutput {
            low: 200,
            high: 50,
            light: Some([1, 2, 3]),
            ..HidOutput::default()
        };
        let r = output_report_beside_driver(HidPadModel::DualSense, false, 0, &out);
        assert_eq!((r[1], r[2], r[3], r[4]), (0, 0x04, 0, 0));
        assert_eq!(&r[45..48], &[1, 2, 3]);
        let r = output_report_beside_driver(HidPadModel::DualShock4, false, 0, &out);
        assert_eq!((r[1], r[4], r[5]), (0x02, 0, 0));
        assert_eq!(&r[6..9], &[1, 2, 3]);
    }

    #[test]
    fn crc_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789".iter()), 0xCBF4_3926);
        assert_eq!(bt_crc(b"123456789"), crc32(b"\xA2123456789".iter()));
    }
}
