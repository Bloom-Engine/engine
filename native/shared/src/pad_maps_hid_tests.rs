use super::*;

const DATABASE: &str = include_str!("../assets/gamepads/macos_mappings.txt");

fn held(f: &PadFrame) -> Vec<usize> {
    (0..16).filter(|b| f.buttons & (1 << b) != 0).collect()
}

/// (Typed: `usize` compares with other crates' types too.)
const NOTHING: [usize; 0] = [];

fn element(cookie: u32, page: u16, usage: u16, min: i32, max: i32, bits: u32) -> HidElement {
    HidElement {
        cookie,
        page,
        usage,
        min,
        max,
        bits,
    }
}

/// The input elements of the 8BitDo Ultimate 2C Wired's report descriptor (USB, 2dc8:301d), in its order.
/// The cookies are button n: n, hat 20, X Y Z Rz 21 to 24, accelerator 25, brake 26.
fn ultimate_2c() -> Vec<HidElement> {
    let mut elements: Vec<HidElement> = (1..=15)
        .map(|n| element(n, PAGE_BUTTON, n as u16, 0, 1, 1))
        .collect();
    elements.push(element(20, PAGE_DESKTOP, USAGE_HAT, 0, 7, 4));
    for (cookie, usage) in [(21, USAGE_X), (22, USAGE_Y), (23, USAGE_Z), (24, USAGE_RZ)] {
        elements.push(element(cookie, PAGE_DESKTOP, usage, 0, 255, 8));
    }
    elements.push(element(25, PAGE_SIMULATION, USAGE_ACCELERATOR, 0, 255, 8));
    elements.push(element(26, PAGE_SIMULATION, USAGE_BRAKE, 0, 255, 8));
    elements
}

fn who(vendor: u16, product: u16, name: &str) -> HidIdentity {
    HidIdentity {
        vendor,
        product,
        version: 0x0111,
        name: name.into(),
        joystick: false,
    }
}

/// Every button, stick and trigger of that pad, as its layout has them.
fn check_ultimate_2c(pad: &mut HidPadState) {
    for cookie in 21..=24 {
        pad.value(cookie, 127);
    }
    pad.value(20, 15);
    pad.value(25, 0);
    pad.value(26, 0);
    let rest = pad.frame();
    assert_eq!((rest.axes, rest.buttons), ([0.0; 6], 0));
    for (button, expected) in [
        (1, BUTTON_SOUTH),
        (2, BUTTON_EAST),
        (4, BUTTON_WEST),
        (5, BUTTON_NORTH),
        (7, BUTTON_LEFT_BUMPER),
        (8, BUTTON_RIGHT_BUMPER),
        (11, BUTTON_BACK),
        (12, BUTTON_START),
        (13, BUTTON_GUIDE),
        (14, BUTTON_LEFT_STICK),
        (15, BUTTON_RIGHT_STICK),
    ] {
        pad.value(button, 1);
        assert_eq!(held(&pad.frame()), [expected], "button {button}");
        pad.value(button, 0);
        assert_eq!(held(&pad.frame()), NOTHING, "button {button} let go");
    }
    for (position, expected) in [
        (0, vec![BUTTON_DPAD_UP]),
        (1, vec![BUTTON_DPAD_UP, BUTTON_DPAD_RIGHT]),
        (2, vec![BUTTON_DPAD_RIGHT]),
        (3, vec![BUTTON_DPAD_DOWN, BUTTON_DPAD_RIGHT]),
        (4, vec![BUTTON_DPAD_DOWN]),
        (5, vec![BUTTON_DPAD_DOWN, BUTTON_DPAD_LEFT]),
        (6, vec![BUTTON_DPAD_LEFT]),
        (7, vec![BUTTON_DPAD_UP, BUTTON_DPAD_LEFT]),
        (15, vec![]),
    ] {
        pad.value(20, position);
        assert_eq!(held(&pad.frame()), expected, "hat {position}");
    }
    // x right and y down are positive
    for (cookie, axis) in [(21, 0), (22, 1), (23, 2), (24, 3)] {
        for (value, expected) in [(255, 1.0), (0, -1.0), (127, 0.0), (128, 0.0)] {
            pad.value(cookie, value);
            let mut axes = [0.0; 6];
            axes[axis] = expected;
            assert_eq!(pad.frame().axes, axes, "axis {cookie} at {value}");
        }
    }
    // brake is the left trigger, accelerator the right one
    for (cookie, axis) in [(26, 4), (25, 5)] {
        pad.value(cookie, 255);
        let mut axes = [0.0; 6];
        axes[axis] = 1.0;
        assert_eq!(pad.frame().axes, axes, "trigger {cookie}");
        pad.value(cookie, 0);
    }
}

#[test]
fn the_8bitdo_ultimate_2c_by_the_database() {
    let who = who(0x2DC8, 0x301D, "8BitDo Ultimate 2C Wired Controller");
    let mut pad = HidPadState::new(DATABASE, &who, &ultimate_2c()).unwrap();
    assert!(pad.known());
    assert_eq!(pad.frame().kind, GAMEPAD_KIND_OTHER);
    check_ultimate_2c(&mut pad);
}

#[test]
fn an_unknown_gamepad_gets_the_same_common_layout() {
    let who = who(0x1234, 0x5678, "Some Pad");
    let mut pad = HidPadState::new(DATABASE, &who, &ultimate_2c()).unwrap();
    assert!(!pad.known());
    check_ultimate_2c(&mut pad);
}

#[test]
fn a_pad_with_rx_and_ry_has_its_triggers_on_z_and_rz() {
    let mut elements: Vec<HidElement> = (1..=15)
        .map(|n| element(n, PAGE_BUTTON, n as u16, 0, 1, 1))
        .collect();
    for (cookie, usage) in [
        (21, USAGE_X),
        (22, USAGE_Y),
        (23, USAGE_Z),
        (24, USAGE_RX),
        (25, USAGE_RY),
        (26, USAGE_RZ),
    ] {
        elements.push(element(cookie, PAGE_DESKTOP, usage, 0, 255, 8));
    }
    let mut pad = HidPadState::new("", &who(1, 2, "Pad"), &elements).unwrap();
    pad.value(23, 255);
    pad.value(24, 255);
    assert_eq!(pad.frame().axes, [0.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
}

#[test]
fn what_has_not_reported_is_at_rest_and_a_short_press_is_seen() {
    let who = who(0x2DC8, 0x301D, "8BitDo");
    let mut pad = HidPadState::new(DATABASE, &who, &ultimate_2c()).unwrap();
    let rest = pad.frame();
    assert_eq!((rest.axes, rest.buttons), ([0.0; 6], 0));
    pad.value(1, 1);
    pad.value(1, 0);
    assert_eq!(held(&pad.frame()), [BUTTON_SOUTH], "held for one frame");
    assert_eq!(held(&pad.frame()), NOTHING);
}

#[test]
fn what_is_no_gamepad_is_left_alone() {
    let few = &ultimate_2c()[..3];
    assert!(HidPadState::new(DATABASE, &who(1, 2, "Remote"), few).is_none());
    // a flight stick, unless the database has it
    let mut stick = who(1, 2, "Flight Stick");
    stick.joystick = true;
    assert!(HidPadState::new(DATABASE, &stick, &ultimate_2c()).is_none());
    let mut known = who(0x2DC8, 0x301D, "8BitDo");
    known.joystick = true;
    assert!(HidPadState::new(DATABASE, &known, &ultimate_2c()).is_some());
}

#[test]
fn a_range_declared_unsigned_in_two_bytes_is_read_so() {
    let turned = element(21, PAGE_DESKTOP, USAGE_X, -1, 0, 16);
    let mut elements = ultimate_2c();
    *elements.iter_mut().find(|e| e.cookie == 21).unwrap() = turned;
    let mut pad = HidPadState::new("", &who(1, 2, "Pad"), &elements).unwrap();
    for (value, expected) in [(0, -1.0), (-1, 1.0), (32767, 0.0), (-32768, 0.0)] {
        pad.value(21, value);
        assert_eq!(pad.frame().axes[0], expected, "{value}");
    }
}

#[test]
fn halves_and_turned_axes_of_the_database_are_read() {
    let database = "03000000010000000200000000000000,Odd,a:+a1,b:-a1,leftx:a0~,lefttrigger:b3,\
                    -righty:b0,+righty:b1,rightx:a2";
    let mut pad = HidPadState::new(database, &who(1, 2, "Odd"), &ultimate_2c()).unwrap();
    assert!(pad.known());
    for cookie in 21..=24 {
        pad.value(cookie, 127);
    }
    pad.value(22, 255);
    assert_eq!(held(&pad.frame()), [BUTTON_SOUTH]);
    pad.value(22, 0);
    assert_eq!(held(&pad.frame()), [BUTTON_EAST]);
    pad.value(22, 127);
    pad.value(21, 255);
    pad.value(4, 1);
    pad.value(1, 1);
    assert_eq!(pad.frame().axes, [-1.0, 0.0, 0.0, -1.0, 1.0, 0.0]);
}

#[test]
fn every_line_of_the_database_is_understood() {
    let mut lines = 0;
    for line in DATABASE.lines().filter(|line| !line.starts_with('#')) {
        lines += 1;
        let mut fields = line.split(',');
        let (vendor, product, version) = fields.next().and_then(ids).expect(line);
        for field in fields.skip(1) {
            let (name, from) = field.split_once(':').expect(line);
            assert!(target(name).is_some(), "{name} in {line}");
            assert!(source(from).is_some(), "{from} in {line}");
        }
        let layout = known_layout(DATABASE, vendor, product, version).expect(line);
        assert!(!layout.is_empty(), "{line}");
    }
    assert!(lines > 300, "{lines} lines");
}

#[test]
fn a_pad_that_gamecontroller_lists_is_not_ours() {
    let seen = |name, kind, supported, age| HidSeen {
        name,
        kind,
        supported,
        age,
    };
    let other = GAMEPAD_KIND_OTHER;
    let pad = |name: &str, kind| (name.to_string(), kind);
    let bitdo = seen("8BitDo Ultimate 2C Wired Controller", other, true, 9.0);
    let xbox = seen("Controller", GAMEPAD_KIND_XBOX, true, 9.0);
    let sony = seen(
        "DualSense Wireless Controller",
        GAMEPAD_KIND_PLAYSTATION,
        true,
        9.0,
    );
    // The case this is for: supported, and not listed.
    assert_eq!(not_handed_out(&[bitdo], &[]), [true]);
    // ... but not at once: GameController lists a pad a moment later.
    let young = HidSeen { age: 0.5, ..bitdo };
    assert_eq!(not_handed_out(&[young], &[]), [false]);
    // One GameController doesn't know is ours at once.
    let unknown = seen("Some Pad", other, false, 0.0);
    assert_eq!(not_handed_out(&[unknown], &[]), [true]);
    // It turns up in GameController after all.
    assert_eq!(
        not_handed_out(&[bitdo], &[pad("8BitDo Ultimate 2C", other)]),
        [false]
    );
    // By name, by kind, and whatever is left for a name that says nothing.
    let listed = [pad("Xbox Wireless Controller", GAMEPAD_KIND_XBOX)];
    assert_eq!(
        not_handed_out(&[bitdo, xbox, sony], &listed),
        [true, false, true]
    );
    let listed = [pad("dualsense wireless controller", other)];
    assert_eq!(
        not_handed_out(&[bitdo, xbox, sony], &listed),
        [true, true, false]
    );
    assert_eq!(not_handed_out(&[bitdo], &[pad("Gamepad", other)]), [false]);
    // Two of the same, one listed: one is ours, and none counts twice.
    let listed = [pad("8BitDo Ultimate 2C Wired Controller", other)];
    assert_eq!(not_handed_out(&[bitdo, bitdo], &listed), [false, true]);
}
