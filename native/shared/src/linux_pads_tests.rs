use super::*;
use crate::input::*;
use crate::pad_extras::TiltFusion;

fn bits(len: usize, set: &[u16]) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for n in set {
        out[usize::from(n / 8)] |= 1 << (n % 8);
    }
    out
}

fn role_of(keys: &[u16], axes: &[u16], props: &[u16]) -> Option<NodeRole> {
    role(
        &bits(KEY_BYTES, keys),
        &bits(ABS_BYTES, axes),
        &bits(PROP_BYTES, props),
    )
}

#[test]
fn nodes_are_told_apart() {
    let sticks = [0, 1, 2, 3, 4, 5, 0x10, 0x11];
    assert_eq!(role_of(&[0x130, 0x131], &sticks, &[]), Some(NodeRole::Pad));
    // A left Joy-Con: no face buttons.
    assert_eq!(
        role_of(&[0x136, 0x138, 0x220], &[0, 1], &[]),
        Some(NodeRole::Pad)
    );
    assert_eq!(
        role_of(&[0x120, 0x121], &[0, 1, 6], &[]),
        Some(NodeRole::Stick)
    );
    assert_eq!(
        role_of(&[], &[0, 1, 2, 3, 4, 5], &[6]),
        Some(NodeRole::Motion)
    );
    assert_eq!(
        role_of(
            &[0x110, 0x14a, 0x145],
            &[0, 1, 0x2f, 0x35, 0x36, 0x39],
            &[0, 2]
        ),
        Some(NodeRole::Touchpad)
    );
    // Keyboard, mouse, drawing tablet with express keys.
    assert_eq!(role_of(&[1, 2, 30, 57], &[], &[]), None);
    assert_eq!(role_of(&[0x110, 0x111], &[], &[]), None);
    assert_eq!(role_of(&[0x100, 0x130, 0x14b], &[0, 1], &[]), None);
}

#[test]
fn bit_sets() {
    let set = bits(ABS_BYTES, &[0, 7, 8, 0x3f]);
    assert_eq!(set_bits(&set), [0, 7, 8, 0x3f]);
    assert!(!has_bit(&set, 200), "past the end");
}

#[test]
fn pads_steam_passes_on_are_left_out() {
    let list = "0x054c/0x0ce6,0x045E/0x028e";
    assert!(is_ignored(list, 0x054c, 0x0ce6) && is_ignored(list, 0x045e, 0x028e));
    assert!(!is_ignored(list, 0x054c, 0x028e) && !is_ignored("", 0, 0));
}

#[test]
fn axes_scale_as_the_joystick_interface_does() {
    let stick = AbsRange {
        min: 0,
        max: 255,
        ..AbsRange::default()
    };
    assert_eq!((stick.scale(0), stick.scale(255)), (-32767, 32767));
    assert!(stick.scale(128).abs() < 300);
    let hat = AbsRange {
        min: -1,
        max: 1,
        ..AbsRange::default()
    };
    assert_eq!([-1, 0, 1].map(|v| hat.scale(v)), [-32767, 0, 32767]);
    // xpad's sticks: flat 128 of 32767.
    let flat = AbsRange {
        min: -32768,
        max: 32767,
        flat: 128,
        resolution: 0,
    };
    assert_eq!((flat.scale(100), flat.scale(-100)), (0, 0));
    assert_eq!((flat.scale(-32768), flat.scale(32767)), (-32767, 32767));
}

const PLAYSTATION_KEYS: [u16; 13] = [
    0x130, 0x131, 0x133, 0x134, 0x136, 0x137, 0x138, 0x139, 0x13a, 0x13b, 0x13c, 0x13d, 0x13e,
];

fn playstation() -> EvdevPad {
    let byte = AbsRange {
        min: 0,
        max: 255,
        ..AbsRange::default()
    };
    let hat = AbsRange {
        min: -1,
        max: 1,
        ..AbsRange::default()
    };
    let axes: Vec<(u16, AbsRange)> = (0..6)
        .map(|c| (c, byte))
        .chain([(0x10, hat), (0x11, hat)])
        .collect();
    EvdevPad::new(
        "Sony Interactive Entertainment DualSense Wireless Controller",
        "playstation",
        &PLAYSTATION_KEYS,
        &axes,
    )
}

#[test]
fn a_pads_events_go_by_code() {
    let mut p = playstation();
    assert_eq!(p.pad.frame().axes, [0.0; 6], "at rest before any event");
    for (code, button) in [
        (0x130, BUTTON_SOUTH),
        (0x131, BUTTON_EAST),
        (0x133, BUTTON_NORTH),
        (0x134, BUTTON_WEST),
        (0x13c, BUTTON_GUIDE),
        (0x13e, BUTTON_RIGHT_STICK),
    ] {
        p.event(EV_KEY, code, 1);
        assert_eq!(p.pad.frame().buttons, 1 << button, "{code:#x}");
        p.event(EV_KEY, code, 0);
    }
    p.event(EV_ABS, 0, 255); // left stick right
    p.event(EV_ABS, 1, 255); // and down
    p.event(EV_ABS, 5, 255); // right trigger
    p.event(EV_ABS, 0x11, -1); // d-pad up
    p.event(EV_ABS, 0x28, 9); // an axis it doesn't have
    let f = p.pad.frame();
    assert_eq!((f.axes[0], f.axes[1], f.axes[5]), (1.0, 1.0, 1.0));
    assert_eq!((f.axes[4], f.buttons), (0.0, 1 << BUTTON_DPAD_UP));
}

fn motion(driver: &str, accel: i32, gyro: i32) -> EvdevMotion {
    let range = |resolution| AbsRange {
        min: -1,
        max: 1,
        flat: 0,
        resolution,
    };
    let axes: Vec<(u16, AbsRange)> = (0..6)
        .map(|c| (c, range(if c < 3 { accel } else { gyro })))
        .collect();
    EvdevMotion::new("", driver, &axes).expect("a motion node")
}

/// The gravity after a turn must be where the gyro says it went, else the tilt creeps back: `up` is the
/// reading (raw accelerometer counts) lying flat, `raised` with the top edge up, `gyro` the reading while it is raised.
fn check_pitch(mut m: EvdevMotion, up: [i32; 3], gyro: [i32; 3], raised: [i32; 3]) {
    let set = |m: &mut EvdevMotion, accel: [i32; 3], gyro: [i32; 3]| {
        for i in 0..3 {
            m.event(EV_ABS, i as u16, accel[i]);
            m.event(EV_ABS, 3 + i as u16, gyro[i]);
        }
    };
    set(&mut m, up, [0; 3]);
    assert_eq!(m.sample().accel, [0.0, 1.0, 0.0], "flat, face up");
    let mut tilt = TiltFusion::default();
    tilt.update(Some(&m.sample()), 0.01);
    // A quarter turn a second, for a second; free of gravity's correction (0 g is no direction).
    set(&mut m, [0; 3], gyro);
    assert!((m.sample().gyro[0] - 90f32.to_radians()).abs() < 1e-3);
    for _ in 0..100 {
        tilt.update(Some(&m.sample()), 0.01);
    }
    assert!((tilt.pitch() - 90f32.to_radians()).abs() < 0.01);
    set(&mut m, raised, [0; 3]);
    let after = m.sample().accel;
    assert_eq!(
        after,
        [0.0, 0.0, -1.0],
        "top edge up: up is away from the player"
    );
    tilt.update(Some(&m.sample()), 1.0 / 60.0);
    assert!((tilt.pitch() - 90f32.to_radians()).abs() < 0.01);
}

#[test]
fn a_playstation_pads_axes_are_ours() {
    // hid-playstation: 8192 counts a g, 1024 a degree a second.
    let m = motion("playstation", 8192, 1024);
    check_pitch(m, [0, 8192, 0], [90 * 1024, 0, 0], [0, 0, -8192]);
}

#[test]
fn a_nintendo_pads_axes_are_turned_into_ours() {
    // hid-nintendo: X towards the triggers, Y left, Z up. Top edge up is a turn about its -Y.
    let m = motion("nintendo", 4096, 14247);
    check_pitch(m, [0, 0, 4096], [0, -90 * 14247, 0], [4096, 0, 0]);
    // Left side down: up is towards the right, its -Y; a steering wheel's left turn is about our Z, its -X.
    let mut m = motion("nintendo", 4096, 14247);
    m.event(EV_ABS, 1, -4096);
    m.event(EV_ABS, 3, -14247);
    assert_eq!(m.sample().accel, [1.0, 0.0, 0.0]);
    assert!(m.sample().gyro[2] > 0.0);
}

#[test]
fn motion_of_unknown_axes_is_left_out() {
    let range = AbsRange {
        resolution: 113,
        ..AbsRange::default()
    };
    let axes: Vec<(u16, AbsRange)> = (0..6).map(|c| (c, range)).collect();
    assert!(EvdevMotion::new("", "wiimote", &axes).is_none());
    assert!(EvdevMotion::new("Steam Controller Motion Sensors", "hid-steam", &axes).is_none());
    assert!(EvdevMotion::new("Steam Deck Motion Sensors", "hid-steam", &axes).is_some());
    // A DualShock 3: hid-sony too, without a gyro.
    assert!(EvdevMotion::new("", "sony", &axes[..3]).is_none());
}

#[test]
fn touchpad_fingers() {
    let range = |max| AbsRange {
        min: 0,
        max,
        ..AbsRange::default()
    };
    let axes = [
        (ABS_MT_POSITION_X, range(1919)),
        (ABS_MT_POSITION_Y, range(1079)),
    ];
    let mut t = EvdevTouchpad::new(&axes).unwrap();
    assert!(t.touches().iter().all(|f| !f.active));
    for (code, value) in [
        (ABS_MT_TRACKING_ID, 7),
        (ABS_MT_POSITION_X, 1919),
        (ABS_MT_POSITION_Y, 0),
        (ABS_MT_SLOT, 1),
        (ABS_MT_TRACKING_ID, 8),
        (ABS_MT_POSITION_X, 0),
        (ABS_MT_POSITION_Y, 1079),
        (ABS_MT_SLOT, 9), // a finger more than we have
        (ABS_MT_TRACKING_ID, 9),
    ] {
        t.event(EV_ABS, code, value);
    }
    let [a, b] = t.touches();
    assert_eq!((a.x, a.y, a.active), (1.0, 0.0, true));
    assert_eq!((b.x, b.y, b.active), (0.0, 1.0, true));
    t.event(EV_ABS, ABS_MT_SLOT, 0);
    t.event(EV_ABS, ABS_MT_TRACKING_ID, -1);
    assert!(!t.touches()[0].active && t.touches()[1].active);
    t.event(EV_KEY, 0x110, 1);
    assert!(t.click);
}

#[test]
fn player_lights() {
    let lit = |lamps, player| {
        let lamps = player_lamps(lamps, player);
        lamps
            .iter()
            .map(|on| if *on { '1' } else { '0' })
            .collect::<String>()
    };
    assert_eq!(
        [0, 1, 2, 3, 4].map(|p| lit(5, p)),
        ["00000", "00100", "01010", "10101", "11011"]
    );
    assert_eq!(
        [0, 1, 2, 3, 4].map(|p| lit(4, p)),
        ["0000", "1000", "1100", "1110", "1111"]
    );
}
