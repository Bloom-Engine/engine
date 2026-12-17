//! PlayStation pads read straight from their HID reports, for platforms whose
//! own pad API does not speak to them (Windows: XInput is Xbox-only). Pure
//! byte parsing and report building, no I/O: a platform opens the device,
//! hands every input report to `parse_report` and writes what
//! `rumble_report` builds.
//!
//! The report layouts are the publicly documented ones the Linux kernel's
//! hid-playstation / hid-sony drivers and SDL use.

use crate::input::{
    PadFrame, BUTTON_BACK, BUTTON_DPAD_DOWN, BUTTON_DPAD_LEFT, BUTTON_DPAD_RIGHT, BUTTON_DPAD_UP,
    BUTTON_EAST, BUTTON_GUIDE, BUTTON_LEFT_BUMPER, BUTTON_LEFT_STICK, BUTTON_MISC, BUTTON_NORTH,
    BUTTON_RIGHT_BUMPER, BUTTON_RIGHT_STICK, BUTTON_SOUTH, BUTTON_START, BUTTON_WEST,
    GAMEPAD_KIND_PLAYSTATION,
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

/// The output report that sets the motors: `low` the heavy (left,
/// low-frequency) motor, `high` the light (right) one, both 0..255. `seq`
/// counts Bluetooth DualSense reports (any value, increment per report).
/// Leaves the light bar and player lights alone.
pub fn rumble_report(model: HidPadModel, bluetooth: bool, seq: u8, low: u8, high: u8) -> Vec<u8> {
    match (model, bluetooth) {
        (HidPadModel::DualSense, false) => {
            let mut r = vec![0u8; 48];
            r[0] = 0x02;
            r[1] = 0x03; // compatible vibration + haptics select
            r[3] = high;
            r[4] = low;
            r
        }
        (HidPadModel::DualSense, true) => {
            let mut r = vec![0u8; 78];
            r[0] = 0x31;
            r[1] = (seq & 0x0F) << 4;
            r[2] = 0x10; // tag
            r[3] = 0x03;
            r[5] = high;
            r[6] = low;
            let crc = bt_crc(&r[..74]);
            r[74..78].copy_from_slice(&crc.to_le_bytes());
            r
        }
        (HidPadModel::DualShock4, false) => {
            let mut r = vec![0u8; 32];
            r[0] = 0x05;
            r[1] = 0x01; // motors only
            r[4] = high;
            r[5] = low;
            r
        }
        (HidPadModel::DualShock4, true) => {
            let mut r = vec![0u8; 78];
            r[0] = 0x11;
            r[1] = 0xC0 | 0x04; // HID + CRC, 4 ms report interval
            r[3] = 0x01; // motors only
            r[6] = high;
            r[7] = low;
            let crc = bt_crc(&r[..74]);
            r[74..78].copy_from_slice(&crc.to_le_bytes());
            r
        }
    }
}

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
    fn crc_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789".iter()), 0xCBF4_3926);
        assert_eq!(bt_crc(b"123456789"), crc32(b"\xA2123456789".iter()));
    }
}
