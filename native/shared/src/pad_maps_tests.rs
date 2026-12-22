use super::*;

const PS: u8 = GAMEPAD_KIND_PLAYSTATION;

/// The buttons held in a frame, lowest number first.
fn held(f: &PadFrame) -> Vec<usize> {
    (0..16).filter(|b| f.buttons & (1 << b) != 0).collect()
}

// --- the names games use -----------------------------------------------------

/// `NAME: 3` pairs of one exported object in src/core/pads.ts.
fn ts_numbers(object: &str) -> Vec<(String, usize)> {
    let source = include_str!("../../../src/core/pads.ts");
    let start = source
        .find(&format!("export const {object} = {{"))
        .expect("the object is in pads.ts");
    let body = &source[start..];
    let body = &body[body.find('{').unwrap() + 1..body.find("} as const").unwrap()];
    let mut out = Vec::new();
    for line in body.lines().map(str::trim) {
        if line.starts_with("/*") || line.starts_with("//") {
            continue;
        }
        for pair in line.split(',').filter(|p| p.contains(':')) {
            let (name, number) = pair.split_once(':').unwrap();
            out.push((name.trim().to_string(), number.trim().parse().unwrap()));
        }
    }
    out
}

#[test]
fn the_typescript_names_are_the_engine_numbers() {
    let expected = [
        ("SOUTH", BUTTON_SOUTH),
        ("EAST", BUTTON_EAST),
        ("WEST", BUTTON_WEST),
        ("NORTH", BUTTON_NORTH),
        ("LEFT_BUMPER", BUTTON_LEFT_BUMPER),
        ("RIGHT_BUMPER", BUTTON_RIGHT_BUMPER),
        ("BACK", BUTTON_BACK),
        ("START", BUTTON_START),
        ("LEFT_STICK", BUTTON_LEFT_STICK),
        ("RIGHT_STICK", BUTTON_RIGHT_STICK),
        ("DPAD_UP", BUTTON_DPAD_UP),
        ("DPAD_DOWN", BUTTON_DPAD_DOWN),
        ("DPAD_LEFT", BUTTON_DPAD_LEFT),
        ("DPAD_RIGHT", BUTTON_DPAD_RIGHT),
        ("GUIDE", BUTTON_GUIDE),
        ("MISC", BUTTON_MISC),
    ]
    .map(|(name, n)| (name.to_string(), n));
    assert_eq!(ts_numbers("GamepadButton"), expected);
    let axes = [
        ("LEFT_X", 0),
        ("LEFT_Y", 1),
        ("RIGHT_X", 2),
        ("RIGHT_Y", 3),
        ("LEFT_TRIGGER", 4),
        ("RIGHT_TRIGGER", 5),
    ]
    .map(|(name, n)| (name.to_string(), n));
    assert_eq!(ts_numbers("GamepadAxis"), axes);
}

// --- Apple ---------------------------------------------------------------------

#[test]
fn apple_every_button_has_its_number() {
    let rest = AppleExtended::default();
    let cases: [(AppleExtended, usize); 14] = [
        (
            AppleExtended {
                button_a: 1.0,
                ..rest
            },
            BUTTON_SOUTH,
        ),
        (
            AppleExtended {
                button_b: 1.0,
                ..rest
            },
            BUTTON_EAST,
        ),
        (
            AppleExtended {
                button_x: 1.0,
                ..rest
            },
            BUTTON_WEST,
        ),
        (
            AppleExtended {
                button_y: 1.0,
                ..rest
            },
            BUTTON_NORTH,
        ),
        (
            AppleExtended {
                left_shoulder: 1.0,
                ..rest
            },
            BUTTON_LEFT_BUMPER,
        ),
        (
            AppleExtended {
                right_shoulder: 1.0,
                ..rest
            },
            BUTTON_RIGHT_BUMPER,
        ),
        (
            AppleExtended {
                button_options: 1.0,
                ..rest
            },
            BUTTON_BACK,
        ),
        (
            AppleExtended {
                button_menu: 1.0,
                ..rest
            },
            BUTTON_START,
        ),
        (
            AppleExtended {
                left_thumbstick_button: 1.0,
                ..rest
            },
            BUTTON_LEFT_STICK,
        ),
        (
            AppleExtended {
                right_thumbstick_button: 1.0,
                ..rest
            },
            BUTTON_RIGHT_STICK,
        ),
        (
            AppleExtended {
                dpad: (0.0, 1.0),
                ..rest
            },
            BUTTON_DPAD_UP,
        ),
        (
            AppleExtended {
                dpad: (0.0, -1.0),
                ..rest
            },
            BUTTON_DPAD_DOWN,
        ),
        (
            AppleExtended {
                dpad: (-1.0, 0.0),
                ..rest
            },
            BUTTON_DPAD_LEFT,
        ),
        (
            AppleExtended {
                dpad: (1.0, 0.0),
                ..rest
            },
            BUTTON_DPAD_RIGHT,
        ),
    ];
    for (raw, button) in cases {
        let f = apple_extended_frame(PS, &raw);
        assert_eq!(held(&f), [button]);
        assert_eq!(f.axes, [0.0; 6]);
        assert_eq!(f.kind, PS);
    }
    assert_eq!(held(&apple_extended_frame(PS, &rest)), [0usize; 0]);
}

#[test]
fn apple_sticks_have_y_down_and_triggers_stay_positive() {
    let raw = AppleExtended {
        left_thumbstick: (0.25, 1.0),
        right_thumbstick: (-0.5, -0.75),
        left_trigger: 0.4,
        right_trigger: 1.0,
        ..Default::default()
    };
    let f = apple_extended_frame(PS, &raw);
    assert_eq!(f.axes, [0.25, -1.0, -0.5, 0.75, 0.4, 1.0]);
    assert_eq!(f.buttons, 0);
}

#[test]
fn apple_remote_is_a_kind_of_its_own() {
    let f = apple_remote_frame((0.5, 0.25), 1.0, 0.0);
    assert_eq!(f.kind, GAMEPAD_KIND_REMOTE);
    assert_eq!(f.axes, [0.5, -0.25, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(held(&f), [BUTTON_SOUTH]);
    let f = apple_remote_frame((0.0, 0.0), 0.0, 1.0);
    assert_eq!(held(&f), [BUTTON_START]);
}

#[test]
fn play_pause_is_start_and_no_key() {
    const PLAY_PAUSE: i64 = 6;
    const MENU: i64 = 5;
    assert_eq!(uikit_press_key(PLAY_PAUSE), None);
    assert_eq!(uikit_press_key(MENU), Some(27));
    assert_eq!(uikit_press_key(2041), Some(27));
    let arrows_and_select = [0, 1, 2, 3, 4].map(uikit_press_key);
    assert_eq!(arrows_and_select, [256, 257, 258, 259, 265].map(Some));
    let keyboard = [2082, 2081, 2080, 2079, 2040, 2044].map(uikit_press_key);
    assert_eq!(keyboard, [256, 257, 258, 259, 265, 32].map(Some));
}

fn pad(id: usize) -> ApplePad {
    ApplePad { id, extended: true }
}

fn remote(id: usize) -> ApplePad {
    ApplePad {
        id,
        extended: false,
    }
}

#[test]
fn apple_pads_keep_their_numbers() {
    let mut n = ApplePadNumbers::new();
    n.update(&[pad(1), pad(2), pad(3)]);
    assert_eq!(n.owners, [Some(pad(1)), Some(pad(2)), Some(pad(3)), None]);
    n.update(&[pad(2), pad(3)]);
    assert_eq!(n.owners, [None, Some(pad(2)), Some(pad(3)), None]);
    n.update(&[pad(2), pad(3), pad(4)]);
    assert_eq!(n.owners, [Some(pad(4)), Some(pad(2)), Some(pad(3)), None]);
    n.update(&[]);
    assert_eq!(n.owners, [None; 4]);
}

#[test]
fn a_remote_is_pad_zero_only_while_there_is_no_full_pad() {
    let mut n = ApplePadNumbers::new();
    n.update(&[remote(9)]);
    assert_eq!(n.owners, [Some(remote(9)), None, None, None]);
    n.update(&[remote(9), pad(1)]);
    assert_eq!(n.owners, [Some(pad(1)), Some(remote(9)), None, None]);
    // The lost pad's number is empty for one poll, then the remote's.
    n.update(&[remote(9)]);
    assert_eq!(n.owners, [None, Some(remote(9)), None, None]);
    n.update(&[remote(9)]);
    assert_eq!(n.owners, [Some(remote(9)), None, None, None]);
    // Full pads come first even when the system lists the remote first.
    let mut n = ApplePadNumbers::new();
    n.update(&[remote(9), pad(1), pad(2)]);
    assert_eq!(
        n.owners,
        [Some(pad(1)), Some(pad(2)), Some(remote(9)), None]
    );
    // And a fourth one takes the remote's number.
    n.update(&[remote(9), pad(1), pad(2), pad(3), pad(4)]);
    assert_eq!(
        n.owners,
        [Some(pad(1)), Some(pad(2)), Some(pad(4)), Some(pad(3))]
    );
}

#[test]
fn a_lost_pads_number_is_empty_for_one_poll() {
    let mut n = ApplePadNumbers::new();
    n.update(&[pad(1)]);
    // Another pad arrives in the very poll that loses the first: it waits for
    // number 0 rather than settling on 1.
    n.update(&[pad(2)]);
    assert_eq!(n.owners, [None; 4]);
    n.update(&[pad(2)]);
    assert_eq!(n.owners, [Some(pad(2)), None, None, None]);
    // Pad 0 stays, pad 1 is replaced.
    n.update(&[pad(2), pad(3)]);
    n.update(&[pad(2), pad(4)]);
    assert_eq!(n.owners, [Some(pad(2)), None, None, None]);
    n.update(&[pad(2), pad(4)]);
    assert_eq!(n.owners, [Some(pad(2)), Some(pad(4)), None, None]);
}

/// One frame with these controllers connected, each holding `buttons`.
fn apple_frame(n: &mut ApplePadNumbers, inp: &mut InputState, on: &[ApplePad], buttons: u16) {
    inp.end_frame();
    n.report(inp, on, |_, pad, _| PadFrame {
        kind: if pad.extended {
            PS
        } else {
            GAMEPAD_KIND_REMOTE
        },
        axes: [0.0; 6],
        buttons,
    });
    inp.begin_frame();
}

#[test]
fn losing_the_pad_is_reported_before_the_remote_takes_over() {
    let (mut n, mut inp) = (ApplePadNumbers::new(), InputState::new());
    let held = 1 << BUTTON_SOUTH;
    apple_frame(&mut n, &mut inp, &[pad(1), remote(9)], held);
    apple_frame(&mut n, &mut inp, &[pad(1), remote(9)], held);
    assert!(inp.gamepad_button_down_at(0, BUTTON_SOUTH));

    apple_frame(&mut n, &mut inp, &[remote(9)], 0);
    assert!(inp.gamepad_disconnected_at(0));
    assert!(inp.gamepad_button_released_at(0, BUTTON_SOUTH));
    assert!(!inp.gamepad_connected_at(0));
    assert!(!inp.is_gamepad_available_at(0));

    apple_frame(&mut n, &mut inp, &[remote(9)], 0);
    assert!(inp.gamepad_connected_at(0));
    assert!(!inp.gamepad_disconnected_at(0));
    assert_eq!(inp.gamepad_kind_at(0), GAMEPAD_KIND_REMOTE);
}

#[test]
fn a_pad_taking_over_from_the_remote_loses_nothing() {
    let (mut n, mut inp) = (ApplePadNumbers::new(), InputState::new());
    apple_frame(&mut n, &mut inp, &[remote(9)], 0);
    apple_frame(&mut n, &mut inp, &[remote(9)], 0);
    apple_frame(&mut n, &mut inp, &[remote(9), pad(1)], 0);
    for p in 0..MAX_GAMEPADS {
        assert!(!inp.gamepad_disconnected_at(p));
    }
    assert!(inp.is_gamepad_available_at(0));
    assert_eq!(inp.gamepad_kind_at(0), PS);
    assert_eq!(inp.gamepad_kind_at(1), GAMEPAD_KIND_REMOTE);
}

// --- Windows -------------------------------------------------------------------

#[test]
fn xinput_every_button_has_its_number() {
    let cases = [
        (0x1000, BUTTON_SOUTH),
        (0x2000, BUTTON_EAST),
        (0x4000, BUTTON_WEST),
        (0x8000, BUTTON_NORTH),
        (0x0100, BUTTON_LEFT_BUMPER),
        (0x0200, BUTTON_RIGHT_BUMPER),
        (0x0020, BUTTON_BACK),
        (0x0010, BUTTON_START),
        (0x0040, BUTTON_LEFT_STICK),
        (0x0080, BUTTON_RIGHT_STICK),
        (0x0001, BUTTON_DPAD_UP),
        (0x0002, BUTTON_DPAD_DOWN),
        (0x0004, BUTTON_DPAD_LEFT),
        (0x0008, BUTTON_DPAD_RIGHT),
    ];
    for (mask, button) in cases {
        assert_eq!(held(&xinput_frame(mask, [0; 4], [0; 2])), [button]);
    }
}

#[test]
fn xinput_sticks_have_y_down() {
    let f = xinput_frame(0, [32767, 32767, -32768, -32768], [255, 0]);
    assert_eq!(f.axes, [1.0, -1.0, -1.0, 1.0, 1.0, 0.0]);
    assert_eq!(f.kind, GAMEPAD_KIND_XBOX);
}

// --- Android -------------------------------------------------------------------

fn android_pad(id: i32, vendor: i32, trigger_axes: bool) -> AndroidPadEvent {
    AndroidPadEvent::Connected {
        id,
        vendor,
        trigger_axes,
    }
}

/// One frame after these events.
fn android_frame(pads: &mut AndroidPads, inp: &mut InputState, events: &[AndroidPadEvent]) {
    for e in events {
        pads.event(*e);
    }
    inp.end_frame();
    pads.report(inp);
    inp.begin_frame();
}

fn held_at(inp: &InputState, pad: usize) -> Vec<usize> {
    (0..16)
        .filter(|b| inp.gamepad_button_down_at(pad, *b))
        .collect()
}

#[test]
fn android_every_key_has_its_number() {
    let (mut pads, mut inp) = (AndroidPads::new(), InputState::new());
    android_frame(&mut pads, &mut inp, &[android_pad(5, 0x054c, true)]);
    assert_eq!(inp.gamepad_kind_at(0), PS);
    for (key, button) in [
        (96, BUTTON_SOUTH),
        (97, BUTTON_EAST),
        (99, BUTTON_WEST),
        (100, BUTTON_NORTH),
        (102, BUTTON_LEFT_BUMPER),
        (103, BUTTON_RIGHT_BUMPER),
        (109, BUTTON_BACK),
        (108, BUTTON_START),
        (106, BUTTON_LEFT_STICK),
        (107, BUTTON_RIGHT_STICK),
        (19, BUTTON_DPAD_UP),
        (20, BUTTON_DPAD_DOWN),
        (21, BUTTON_DPAD_LEFT),
        (22, BUTTON_DPAD_RIGHT),
        (110, BUTTON_GUIDE),
        (188, BUTTON_MISC),
    ] {
        assert!(android_takes_key(key));
        let key = |down| AndroidPadEvent::Key { id: 5, key, down };
        android_frame(&mut pads, &mut inp, &[key(true)]);
        assert_eq!(held_at(&inp, 0), [button]);
        android_frame(&mut pads, &mut inp, &[key(false)]);
        assert_eq!(held_at(&inp, 0), [0usize; 0]);
    }
    // Back and the volume keys stay the Activity's.
    assert!(!android_takes_key(4));
    assert!(!android_takes_key(24));
}

#[test]
fn android_axes_hat_and_both_kinds_of_triggers() {
    let (mut pads, mut inp) = (AndroidPads::new(), InputState::new());
    let axes = AndroidAxes {
        x: 0.5,
        y: 1.0,
        z: -0.5,
        rz: -1.0,
        hat_x: 1.0,
        hat_y: -1.0,
        ltrigger: 0.25,
        gas: 0.75,
        ..Default::default()
    };
    android_frame(
        &mut pads,
        &mut inp,
        &[
            android_pad(1, 0x045e, true),
            android_pad(2, 0x057e, false),
            AndroidPadEvent::Axes { id: 1, axes },
            // With trigger axes the key, sent past some threshold, adds nothing.
            AndroidPadEvent::Key {
                id: 1,
                key: 104,
                down: true,
            },
            AndroidPadEvent::Key {
                id: 2,
                key: 105,
                down: true,
            },
        ],
    );
    let read = |pad| [0, 1, 2, 3, 4, 5].map(|a| inp.gamepad_axis_at(pad, a));
    assert_eq!(read(0), [0.5, 1.0, -0.5, -1.0, 0.25, 0.75]);
    assert_eq!(held_at(&inp, 0), [BUTTON_DPAD_UP, BUTTON_DPAD_RIGHT]);
    assert_eq!(read(1), [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(held_at(&inp, 1), [0usize; 0]);
}

#[test]
fn android_a_tap_within_one_frame_is_seen() {
    let (mut pads, mut inp) = (AndroidPads::new(), InputState::new());
    let key = |down| AndroidPadEvent::Key {
        id: 1,
        key: 96,
        down,
    };
    android_frame(
        &mut pads,
        &mut inp,
        &[android_pad(1, 0, true), key(true), key(false)],
    );
    assert!(inp.gamepad_button_pressed_at(0, BUTTON_SOUTH));
    android_frame(&mut pads, &mut inp, &[]);
    assert!(inp.gamepad_button_released_at(0, BUTTON_SOUTH));
    // Losing the focus lets go of everything.
    android_frame(&mut pads, &mut inp, &[key(true)]);
    android_frame(&mut pads, &mut inp, &[AndroidPadEvent::ReleaseAll]);
    assert!(inp.gamepad_button_released_at(0, BUTTON_SOUTH));
    assert!(inp.is_gamepad_available_at(0));
}

#[test]
fn android_a_lost_pad_is_reported_even_when_another_arrives() {
    let (mut pads, mut inp) = (AndroidPads::new(), InputState::new());
    android_frame(&mut pads, &mut inp, &[android_pad(1, 0, true)]);
    android_frame(
        &mut pads,
        &mut inp,
        &[AndroidPadEvent::Lost { id: 1 }, android_pad(2, 0, true)],
    );
    assert!(inp.gamepad_disconnected_at(0));
    assert!(!inp.is_gamepad_available_at(1));
    android_frame(&mut pads, &mut inp, &[]);
    assert!(inp.gamepad_connected_at(0));
}

// --- Linux ---------------------------------------------------------------------

const BUTTON: u8 = 1;
const AXIS: u8 = 2;
const INIT: u8 = 0x80;

/// The xpad driver: A B X Y, LB RB, Back Start, Guide, stick clicks.
fn xpad() -> LinuxPad {
    LinuxPad::new(
        "Microsoft X-Box 360 pad",
        "xpad",
        &[
            0x130, 0x131, 0x133, 0x134, 0x136, 0x137, 0x13a, 0x13b, 0x13c, 0x13d, 0x13e,
        ],
        &[0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x10, 0x11],
    )
}

fn held_by_number(mut p: LinuxPad, count: u8) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    for n in 0..count {
        p.event(BUTTON, n, 1);
        out.push(held(&p.frame()));
        p.event(BUTTON, n, 0);
        assert_eq!(p.frame().buttons, 0);
    }
    out
}

#[test]
fn linux_xbox_pad_buttons() {
    let expected = [
        BUTTON_SOUTH,
        BUTTON_EAST,
        BUTTON_WEST,
        BUTTON_NORTH,
        BUTTON_LEFT_BUMPER,
        BUTTON_RIGHT_BUMPER,
        BUTTON_BACK,
        BUTTON_START,
        BUTTON_GUIDE,
        BUTTON_LEFT_STICK,
        BUTTON_RIGHT_STICK,
    ];
    assert_eq!(held_by_number(xpad(), 11), expected.map(|b| vec![b]));
}

#[test]
fn linux_xbox_pad_axes_and_hat() {
    let mut p = xpad();
    // Triggers rest at 0 before the first event.
    assert_eq!(p.frame().axes, [0.0; 6]);
    for (n, v) in [(0, 32767), (1, -32767), (3, -32767), (4, 32767)] {
        p.event(AXIS | INIT, n, v);
    }
    p.event(AXIS, 2, 0);
    p.event(AXIS, 5, 32767);
    assert_eq!(p.frame().axes, [1.0, -1.0, -1.0, 1.0, 0.5, 1.0]);
    assert_eq!(p.frame().buttons, 0);
    for (n, v, button) in [
        (7, -32767, BUTTON_DPAD_UP),
        (7, 32767, BUTTON_DPAD_DOWN),
        (6, -32767, BUTTON_DPAD_LEFT),
        (6, 32767, BUTTON_DPAD_RIGHT),
    ] {
        p.event(AXIS, n, v);
        assert_eq!(held(&p.frame()), [button]);
        p.event(AXIS, n, 0);
    }
}

/// The playstation driver: cross circle triangle square, L1 R1, L2 R2 (also
/// axes), create options, PS, stick clicks. The codes name positions.
#[test]
fn linux_playstation_pad() {
    let p = LinuxPad::new(
        "Sony Interactive Entertainment DualSense Wireless Controller",
        "playstation",
        &[
            0x130, 0x131, 0x133, 0x134, 0x136, 0x137, 0x138, 0x139, 0x13a, 0x13b, 0x13c, 0x13d,
            0x13e,
        ],
        &[0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x10, 0x11],
    );
    assert_eq!(p.frame().kind, GAMEPAD_KIND_PLAYSTATION);
    let expected = [
        vec![BUTTON_SOUTH],
        vec![BUTTON_EAST],
        vec![BUTTON_NORTH],
        vec![BUTTON_WEST],
        vec![BUTTON_LEFT_BUMPER],
        vec![BUTTON_RIGHT_BUMPER],
        vec![], // L2 and R2 are the trigger axes
        vec![],
        vec![BUTTON_BACK],
        vec![BUTTON_START],
        vec![BUTTON_GUIDE],
        vec![BUTTON_LEFT_STICK],
        vec![BUTTON_RIGHT_STICK],
    ];
    assert_eq!(held_by_number(p, 13), expected);
}

/// Over Bluetooth an Xbox pad has the right stick on Z/RZ and the triggers on
/// GAS/BRAKE.
#[test]
fn linux_xbox_pad_over_bluetooth() {
    let mut p = LinuxPad::new(
        "Xbox Wireless Controller",
        "hid-generic",
        &[0x130, 0x131, 0x133, 0x134],
        &[0x00, 0x01, 0x02, 0x05, 0x09, 0x0a, 0x10, 0x11],
    );
    assert_eq!(p.frame().axes, [0.0; 6]);
    p.event(AXIS, 2, 32767);
    p.event(AXIS, 3, -32767);
    p.event(AXIS, 4, 32767);
    assert_eq!(p.frame().axes, [0.0, 0.0, 1.0, -1.0, 0.0, 1.0]);
    p.event(BUTTON, 2, 1);
    assert_eq!(held(&p.frame()), [BUTTON_WEST]);
}

#[test]
fn linux_digital_triggers_and_dpad_buttons() {
    let mut p = LinuxPad::new(
        "Nintendo Switch Pro Controller",
        "nintendo",
        &[0x138, 0x139, 0x135, 0x220, 0x221, 0x222, 0x223],
        &[0x00, 0x01, 0x03, 0x04],
    );
    p.event(BUTTON, 1, 1);
    assert_eq!(p.frame().axes, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(p.frame().buttons, 0);
    p.event(BUTTON, 1, 0);
    for (n, button) in [
        (2, BUTTON_MISC),
        (3, BUTTON_DPAD_UP),
        (4, BUTTON_DPAD_DOWN),
        (5, BUTTON_DPAD_LEFT),
        (6, BUTTON_DPAD_RIGHT),
    ] {
        p.event(BUTTON, n, 1);
        assert_eq!(held(&p.frame()), [button]);
        p.event(BUTTON, n, 0);
    }
}

#[test]
fn linux_unknown_numbers_and_codes_do_nothing() {
    let mut p = LinuxPad::new("Some Joystick", "", &[0x120], &[0x06]);
    p.event(BUTTON, 0, 1);
    p.event(BUTTON, 40, 1);
    p.event(AXIS, 0, 32767);
    p.event(AXIS, 40, 32767);
    let f = p.frame();
    assert_eq!((f.buttons, f.axes), (0, [0.0; 6]));
}

// --- Web -----------------------------------------------------------------------

#[test]
fn web_every_button_has_its_number() {
    let expected = [
        Some(BUTTON_SOUTH),
        Some(BUTTON_EAST),
        Some(BUTTON_WEST),
        Some(BUTTON_NORTH),
        Some(BUTTON_LEFT_BUMPER),
        Some(BUTTON_RIGHT_BUMPER),
        None, // the triggers are axes
        None,
        Some(BUTTON_BACK),
        Some(BUTTON_START),
        Some(BUTTON_LEFT_STICK),
        Some(BUTTON_RIGHT_STICK),
        Some(BUTTON_DPAD_UP),
        Some(BUTTON_DPAD_DOWN),
        Some(BUTTON_DPAD_LEFT),
        Some(BUTTON_DPAD_RIGHT),
        Some(BUTTON_GUIDE),
        Some(BUTTON_MISC),
        None,
    ];
    for (index, button) in expected.into_iter().enumerate() {
        let mut buttons = [(false, 0.0); 19];
        buttons[index] = (true, 1.0);
        let f = web_frame(PS, &buttons, &[0.0; 4]);
        assert_eq!(held(&f), button.into_iter().collect::<Vec<_>>());
    }
    let mut buttons = [(false, 0.0); 18];
    buttons[17] = (true, 1.0);
    assert_eq!(web_frame(GAMEPAD_KIND_OTHER, &buttons, &[]).buttons, 0);
}

#[test]
fn web_axes_and_triggers() {
    let mut buttons = [(false, 0.0); 17];
    buttons[6] = (false, 0.25);
    buttons[7] = (true, 1.0);
    let f = web_frame(PS, &buttons, &[0.5, 1.0, -0.5, -1.0]);
    assert_eq!(f.axes, [0.5, 1.0, -0.5, -1.0, 0.25, 1.0]);
    assert_eq!(f.buttons, 0);
    // A pad with fewer controls than the layout.
    assert_eq!(web_frame(PS, &[], &[0.5]).axes[..2], [0.5, 0.0]);
}

#[test]
fn web_pad_kinds() {
    for (id, kind) in [
        (
            "Wireless Controller (STANDARD GAMEPAD Vendor: 054c Product: 09cc)",
            GAMEPAD_KIND_PLAYSTATION,
        ),
        ("054c-0ce6-Wireless Controller", GAMEPAD_KIND_PLAYSTATION),
        ("54c-ce6-Wireless Controller", GAMEPAD_KIND_PLAYSTATION),
        (
            "Pro Controller (STANDARD GAMEPAD Vendor: 057e Product: 2009)",
            GAMEPAD_KIND_NINTENDO,
        ),
        ("045e-0b13-Controller", GAMEPAD_KIND_XBOX),
        (
            "Xbox 360 Controller (XInput STANDARD GAMEPAD)",
            GAMEPAD_KIND_XBOX,
        ),
        ("xinput", GAMEPAD_KIND_XBOX),
        ("810-3-USB Gamepad", GAMEPAD_KIND_OTHER),
        ("", GAMEPAD_KIND_UNKNOWN),
    ] {
        assert_eq!(web_pad_kind(id), kind, "{id}");
    }
}

/// The steps of `frames` frames of a sixtieth of a second.
fn rumble_frames(r: &mut WebRumble, request: &mut [f32; 3], frames: usize) -> Vec<WebRumbleStep> {
    (0..frames)
        .filter_map(|_| r.step(request, 1.0 / 60.0))
        .collect()
}

#[test]
fn web_rumble_is_one_effect_and_ends_by_itself() {
    let play = |low, high, ms| WebRumbleStep::Play { low, high, ms };
    let mut r = WebRumble::default();
    assert_eq!(rumble_frames(&mut r, &mut [0.0; 3], 5), []);
    let mut request = [0.5, 0.25, 0.5];
    let steps = rumble_frames(&mut r, &mut request, 20);
    assert_eq!(steps, [play(0.5, 0.25, 500)]);
    // Other levels while it plays, then the game ends it early.
    request = [1.0, 0.0, 1.0];
    assert_eq!(
        rumble_frames(&mut r, &mut request, 10),
        [play(1.0, 0.0, 1000)]
    );
    request = [0.0; 3];
    assert_eq!(
        rumble_frames(&mut r, &mut request, 10),
        [WebRumbleStep::Stop]
    );
}

#[test]
fn web_rumble_goes_on_past_the_longest_effect() {
    let mut r = WebRumble::default();
    let steps = rumble_frames(&mut r, &mut [1.0, 1.0, 8.0], 8 * 60 + 5);
    let ms: Vec<u32> = steps
        .iter()
        .filter_map(|s| match s {
            WebRumbleStep::Play { ms, .. } => Some(*ms),
            WebRumbleStep::Stop => None,
        })
        .collect();
    assert_eq!((ms.len(), ms[0]), (2, 5000));
    assert!((3000..3200).contains(&ms[1]), "{ms:?}");
    // A game that asks anew every frame gets an effect now and then, not sixty a second.
    let mut r = WebRumble::default();
    let count = (0..60)
        .filter(|_| r.step(&mut [1.0, 1.0, 0.25], 1.0 / 60.0).is_some())
        .count();
    assert!((4..=8).contains(&count), "{count}");
}

#[test]
fn web_a_lost_pad_is_reported_even_when_replaced_at_its_index() {
    let (mut web, mut inp) = (WebPads::new(), InputState::new());
    let mut poll = |web: &mut WebPads, indices: &[u32], buttons: u16| {
        let frame = PadFrame {
            kind: PS,
            axes: [0.0; 6],
            buttons,
        };
        let pads: Vec<_> = indices.iter().map(|i| (*i, frame)).collect();
        inp.end_frame();
        web.report(&mut inp, &pads);
        inp.begin_frame();
        [
            inp.is_gamepad_available_at(0),
            inp.gamepad_connected_at(0),
            inp.gamepad_disconnected_at(0),
            inp.gamepad_button_released_at(0, BUTTON_SOUTH),
        ]
    };
    // Index 2: a lone pad is pad 0 whatever the browser calls it.
    let held = 1 << BUTTON_SOUTH;
    assert_eq!(poll(&mut web, &[2], held), [true, true, false, false]);
    assert_eq!(poll(&mut web, &[2], held), [true, false, false, false]);
    // Another pad is at the same index by the next frame.
    web.disconnected(2);
    assert_eq!(poll(&mut web, &[2], 0), [false, false, true, true]);
    assert_eq!(poll(&mut web, &[2], 0), [true, true, false, false]);
    // Gone from the list, with no event.
    assert_eq!(poll(&mut web, &[], 0), [false, false, true, false]);
    // An event for a pad that never had a number changes nothing.
    web.disconnected(7);
    assert_eq!(poll(&mut web, &[7], 0), [true, true, false, false]);
}

#[test]
fn apple_home_and_touchpad_click() {
    let home = AppleExtended {
        button_home: 1.0,
        ..Default::default()
    };
    let click = AppleExtended {
        touchpad_button: 1.0,
        ..Default::default()
    };
    for (raw, button) in [(home, BUTTON_GUIDE), (click, BUTTON_MISC)] {
        let frame = apple_extended_frame(GAMEPAD_KIND_PLAYSTATION, &raw);
        assert_eq!(frame.buttons, 1 << button);
    }
}

#[test]
fn an_apple_pad_lying_face_up_feels_one_g_upwards() {
    let level = apple_motion(None, [0.0, 0.0, -1.0]);
    assert_eq!((level.accel, level.has_gyro), ([0.0, 1.0, 0.0], false));
    // Turned to the left, counter-clockwise from above: positive about Y.
    let left = apple_motion(Some([0.0, 0.0, 2.0]), [0.0, 0.0, -1.0]);
    assert_eq!((left.gyro, left.has_gyro), ([0.0, 2.0, 0.0], true));
}

#[test]
fn an_apple_pads_turn_and_its_gravity_agree() {
    let (sin, cos) = 0.5f64.sin_cos();
    let level = apple_motion(Some([0.0; 3]), [0.0, 0.0, -1.0]);
    // Half a radian in half a second: (GCRotationRate, where gravity then pulls, pitch, roll)
    for (rotation, gravity, pitch, roll) in [
        // the top edge goes up: a turn about GameController's X; gravity leans to the near edge, -Y
        ([1.0, 0.0, 0.0], [0.0, -sin, -cos], 0.5, 0.0),
        // left side down, right side up: a turn about the axis to the player, -Y; gravity leans left, -X
        ([0.0, -1.0, 0.0], [-sin, 0.0, -cos], 0.0, 0.5),
    ] {
        let turning = apple_motion(Some(rotation), [0.0, 0.0, -3.0]);
        let turned = apple_motion(Some([0.0; 3]), gravity);
        for tilt in crate::pad_extras::tests::by_gyro_and_by_gravity(level, turning, turned) {
            let off = (tilt.0 - pitch).abs() + (tilt.1 - roll).abs();
            assert!(off < 1e-3, "{tilt:?} is not {pitch}, {roll}");
        }
    }
}

/// `src/core/pads.ts` has the numbers of `pad_extras`.
#[test]
fn the_script_names_the_extras_as_the_engine_does() {
    use crate::pad_extras::*;
    let ts = include_str!("../../../src/core/pads.ts");
    for (name, bit) in [
        ("LIGHT", FEATURE_LIGHT),
        ("PLAYER_LIGHTS", FEATURE_PLAYER_LIGHTS),
        ("TRIGGER_EFFECTS", FEATURE_TRIGGER_EFFECTS),
        ("MOTION", FEATURE_MOTION),
        ("TOUCHPAD", FEATURE_TOUCHPAD),
        ("HAPTICS", FEATURE_HAPTICS),
    ] {
        assert!(ts.contains(&format!(" {name}: {bit},")), "{name}: {bit}");
    }
    for (mode, number) in [
        (TriggerMode::Off, 0),
        (TriggerMode::Resistance, 1),
        (TriggerMode::Weapon, 2),
        (TriggerMode::Vibration, 3),
    ] {
        let effect = TriggerEffect::new(f64::from(number), 0.5, 1.0, 1.0, 1.0);
        assert_eq!(effect.mode, mode);
        let name = format!("{mode:?}").to_uppercase();
        assert!(
            ts.contains(&format!(" {name}: {number},")),
            "{name}: {number}"
        );
    }
}
