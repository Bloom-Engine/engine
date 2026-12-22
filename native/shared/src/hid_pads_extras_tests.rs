//! Motion, touchpad and the combined output report, against reports built by hand from the public
//! layouts.

use super::*;
use crate::pad_extras::tests::by_gyro_and_by_gravity;
use HidPadModel::{DualSense, DualShock4};

fn put(r: &mut [u8], at: usize, words: &[i16]) {
    for (i, w) in words.iter().enumerate() {
        r[at + 2 * i..at + 2 * i + 2].copy_from_slice(&w.to_le_bytes());
    }
}

fn near(a: [f32; 3], b: [f32; 3]) {
    for i in 0..3 {
        assert!((a[i] - b[i]).abs() < 2e-3, "{a:?} is not {b:?}");
    }
}

/// A finger at x, y.
fn finger(r: &mut [u8], at: usize, x: u16, y: u16) {
    r[at..at + 4].copy_from_slice(&[
        0x05,
        x as u8,
        (x >> 8) as u8 | ((y & 0x0F) as u8) << 4,
        (y >> 4) as u8,
    ]);
}

#[test]
fn motion_and_touch_where_each_report_has_them() {
    // (model, bluetooth, id, length, gyro at, first finger at, touchpad height)
    for (model, bluetooth, id, length, gyro, touch, height) in [
        (DualSense, false, 0x01u8, 64, 16, 33, 1080u16),
        (DualSense, true, 0x31, 78, 17, 34, 1080),
        (DualShock4, false, 0x01, 64, 13, 35, 942),
        (DualShock4, true, 0x11, 78, 15, 37, 942),
    ] {
        let mut r = vec![0u8; length];
        r[0] = id;
        // 16 counts a degree a second; the pad's X is right and its Z towards the player
        put(&mut r, gyro, &[160, 320, -480, 0, 8192, 4096]);
        finger(&mut r, touch, 1919, height - 1);
        r[touch + 4] = 0x80;
        let e = parse_extras(model, bluetooth, &Calibration::default(), &r).unwrap();
        near(
            e.motion.gyro,
            [10.0, 20.0, -30.0].map(|d: f32| d.to_radians()),
        );
        near(e.motion.accel, [0.0, 1.0, 0.5]);
        assert_eq!(
            e.touches[0],
            PadTouch {
                x: 1.0,
                y: 1.0,
                active: true
            }
        );
        assert!(!e.touches[1].active);
    }
}

#[test]
fn a_reports_turn_and_its_gravity_agree() {
    // half a radian in half a second is 57.3 degrees a second, 917 counts
    const TURN: i16 = 917;
    let (sin, cos) = (
        (0.5f32.sin() * 8192.0) as i16,
        (0.5f32.cos() * 8192.0) as i16,
    );
    for (model, at) in [(DualSense, 16), (DualShock4, 13)] {
        let read = |gyro: [i16; 3], accel: [i16; 3]| {
            let mut r = vec![0u8; 64];
            r[0] = 0x01;
            put(&mut r, at, &gyro);
            put(&mut r, at + 6, &accel);
            let extras = parse_extras(model, false, &Calibration::default(), &r);
            extras.unwrap().motion
        };
        let level = read([0; 3], [0, 8192, 0]);
        // (gyro, what the pad feels afterwards, pitch, roll)
        for (gyro, accel, pitch, roll) in [
            // the top edge goes up: a turn about X (right), and up leans to the top edge, -Z
            ([TURN, 0, 0], [0, cos, -sin], 0.5, 0.0),
            // left side down, right side up: a turn about Z (to the player), and up leans to +X
            ([0, 0, TURN], [sin, cos, 0], 0.0, 0.5),
        ] {
            let turning = read(gyro, [0, 3 * 8192, 0]);
            for tilt in by_gyro_and_by_gravity(level, turning, read([0; 3], accel)) {
                near([tilt.0, tilt.1, 0.0], [pitch, roll, 0.0]);
            }
        }
    }
}

#[test]
fn a_dualshock4_touch_is_the_newest_packets() {
    let mut r = vec![0u8; 64];
    r[0] = 0x01;
    r[33] = 2;
    finger(&mut r, 35, 100, 100);
    finger(&mut r, 44, 0, 0);
    let read = |r: &[u8]| parse_extras(DualShock4, false, &Calibration::default(), r).unwrap();
    assert_eq!(read(&r).touches[0].x, 0.0);
    r[33] = 200; // nonsense is held to what fits
    read(&r);
}

#[test]
fn reports_without_extras() {
    let c = Calibration::default();
    assert!(parse_extras(DualSense, true, &c, &[0x01; 78]).is_none()); // the short one
    assert!(parse_extras(DualSense, false, &c, &[0x01; 40]).is_none()); // cut off
    assert!(parse_extras(DualShock4, true, &c, &[0x11; 20]).is_none());
    assert!(parse_extras(DualShock4, false, &c, &[]).is_none());
}

fn calibration(ds4_bluetooth: bool, id: u8, x_plus: i16) -> Vec<u8> {
    let mut r = vec![0u8; 41];
    r[0] = id;
    put(&mut r, 1, &[10, 0, 0]);
    if ds4_bluetooth {
        put(&mut r, 7, &[x_plus, 8640, 8640, -8630, -8640, -8640]);
    } else {
        put(&mut r, 7, &[x_plus, -8630, 8640, -8640, 8640, -8640]);
    }
    put(&mut r, 19, &[540, 540]);
    put(&mut r, 23, &[8292, -8092, 8192, -8192, 9011, -9011]);
    r
}

#[test]
fn calibration_scales_each_axis() {
    // X turned 8640 counts at 540 deg/s with the bias taken off both ends: the nominal 16 a degree
    let c = Calibration::parse(DualSense, false, &calibration(false, 0x05, 8650));
    let m = c.sample([160, 0, 0], [100, 8192, 9011]);
    near(m.gyro, [10.0f32.to_radians(), 0.0, 0.0]);
    near(m.accel, [0.0, 1.0, 1.0]);
    // a faster count is a slower turn
    let c = Calibration::parse(DualSense, false, &calibration(false, 0x05, 12970));
    let m = c.sample([200, 0, 0], [0; 3]);
    near(m.gyro, [10.0f32.to_radians(), 0.0, 0.0]);
    // the DualShock 4 over Bluetooth has all the plus values first
    let c = Calibration::parse(DualShock4, true, &calibration(true, 0x05, 12970));
    assert_eq!(c.sample([200, 0, 0], [0; 3]).gyro, m.gyro);
}

#[test]
fn a_calibration_that_makes_no_sense_is_not_used() {
    let nominal = Calibration::default();
    for r in [
        vec![],
        vec![0u8; 41],
        calibration(false, 0x02, 8650), // another report's id
        vec![0x05; 20],
    ] {
        assert_eq!(Calibration::parse(DualSense, false, &r), nominal);
    }
    let mut zeros = vec![0u8; 41];
    zeros[0] = 0x05;
    assert_eq!(Calibration::parse(DualSense, false, &zeros), nominal);
    let extreme: Vec<u8> = std::iter::once(0x05)
        .chain([0x00, 0x80].repeat(20))
        .collect();
    assert_eq!(Calibration::parse(DualSense, false, &extreme), nominal);
}

fn asked() -> PadOutputs {
    PadOutputs {
        light: Some([1, 2, 3]),
        player: Some(2),
        triggers: [
            TriggerEffect::new(1.0, 1.0, 1.0, 0.0, 0.0),
            TriggerEffect::new(2.0, 0.3, 0.5, 0.6, 0.0),
        ],
        motion: false,
    }
}

#[test]
fn one_report_carries_everything() {
    let out = HidOutput::default().next(200, 50, &asked());
    let usb = output_report(DualSense, false, 0, &out);
    assert_eq!((usb.len(), usb[0]), (48, 0x02));
    assert_eq!((usb[1], usb[2]), (0x0F, 0x14));
    assert_eq!((usb[3], usb[4]), (50, 200));
    // right: a weapon from zone 3 to zone 5, half strong
    assert_eq!(usb[11..15], [0x25, 0b10_1000, 0, 3]);
    // left: full resistance in the last zone
    assert_eq!(usb[22..29], [0x21, 0x00, 0x02, 0, 0, 0, 0x38]);
    assert_eq!(usb[44], 0x0A);
    assert_eq!(usb[45..48], [1, 2, 3]);

    let bt = output_report(DualSense, true, 5, &out);
    assert_eq!((bt.len(), bt[0], bt[1], bt[2]), (78, 0x31, 0x50, 0x10));
    assert_eq!(bt[3..50], usb[1..48]);
    assert_eq!(bt[74..78], bt_crc(&bt[..74]).to_le_bytes());

    let usb = output_report(DualShock4, false, 0, &out);
    assert_eq!(usb[..9], [0x05, 0x03, 0, 0, 50, 200, 1, 2, 3]);
    let bt = output_report(DualShock4, true, 0, &out);
    assert_eq!(bt[..11], [0x11, 0xC4, 0, 0x03, 0, 0, 50, 200, 1, 2, 3]);
    assert_eq!(bt[74..78], bt_crc(&bt[..74]).to_le_bytes());
}

#[test]
fn what_was_never_asked_for_is_left_alone() {
    let out = HidOutput::default().next(200, 50, &PadOutputs::default());
    assert_eq!((out.light, out.player, out.triggers), (None, None, None));
    for (model, bluetooth) in [(DualSense, false), (DualSense, true), (DualShock4, false)] {
        assert_eq!(
            output_report(model, bluetooth, 3, &out),
            rumble_report(model, bluetooth, 3, 200, 50)
        );
    }
}

#[test]
fn what_was_asked_for_goes_back_to_rest() {
    let on = HidOutput::default().next(9, 9, &asked());
    let rest = on.next(0, 0, &PadOutputs::default());
    assert_eq!((rest.low, rest.high, rest.player), (0, 0, Some(0)));
    assert_eq!(rest.light, Some(LIGHT_AT_REST));
    assert_eq!(rest.triggers, Some([TriggerEffect::OFF; 2]));
    assert_eq!(output_report(DualSense, false, 0, &rest)[11], 0x05);
    // and stays there: no further report
    assert_eq!(rest.next(0, 0, &PadOutputs::default()), rest);
}

#[test]
fn trigger_effects_stay_in_the_bytes_the_pad_takes() {
    for mode in [1.0, 2.0, 3.0] {
        for i in 0..=20 {
            let v = f64::from(i) / 20.0;
            let b = trigger_bytes(&TriggerEffect::new(mode, v, v.max(0.01), 1.0 - v, 1.0));
            let zones = u16::from_le_bytes([b[1], b[2]]);
            assert!(zones != 0 && zones < 1 << 10, "mode {mode} at {v}: {b:?}");
            if mode == 2.0 {
                assert!(zones.count_ones() == 2 && zones & 0b11 == 0 && zones < 1 << 9);
            }
        }
    }
    let shake = trigger_bytes(&TriggerEffect::new(3.0, 0.0, 1.0, 0.0, 0.1));
    assert_eq!((shake[0], shake[9]), (0x26, 26));
    assert_eq!(shake[1..7], [0xFF, 0x03, 0xFF, 0xFF, 0xFF, 0x3F]);
}

#[test]
fn only_a_dualsense_on_bluetooth_needs_the_light_set_up() {
    let r = light_setup_report(DualSense, true, 1).unwrap();
    assert_eq!((r.len(), r[1], r[41], r[44]), (78, 0x10, 0x02, 0x02));
    assert_eq!(r[74..78], bt_crc(&r[..74]).to_le_bytes());
    assert!(light_setup_report(DualSense, false, 1).is_none());
    assert!(light_setup_report(DualShock4, true, 1).is_none());
}
