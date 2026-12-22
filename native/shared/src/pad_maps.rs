//! What each platform's pad API reports, turned into the one `PadFrame` of
//! docs/gamepads.md. No I/O here, so every mapping is tested without a pad:
//! the platform code reads raw values, calls one of these and hands the
//! result to `InputState::set_pad`. (PlayStation pads over HID: `hid_pads`.)

use crate::input::*;
use crate::pad_extras::MotionSample;

// ---------------------------------------------------------------------------
// Apple: GameController
// ---------------------------------------------------------------------------

/// The values of a `GCExtendedGamepad`, by its property names. Sticks and the
/// d-pad are (x, y) with y UP positive, as GameController reports them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AppleExtended {
    pub left_thumbstick: (f32, f32),
    pub right_thumbstick: (f32, f32),
    pub dpad: (f32, f32),
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub button_a: f32,
    pub button_b: f32,
    pub button_x: f32,
    pub button_y: f32,
    pub left_shoulder: f32,
    pub right_shoulder: f32,
    pub button_options: f32,
    pub button_menu: f32,
    pub left_thumbstick_button: f32,
    pub right_thumbstick_button: f32,
    /// Xbox / PS / Home, on systems that pass it on.
    pub button_home: f32,
    /// The click of a DualShock 4's or DualSense's touchpad.
    pub touchpad_button: f32,
}

/// A full pad (Xbox, PlayStation, Nintendo, MFi) as GameController reports it.
pub fn apple_extended_frame(kind: u8, r: &AppleExtended) -> PadFrame {
    let mut f = PadFrame {
        kind,
        axes: [
            r.left_thumbstick.0,
            -r.left_thumbstick.1,
            r.right_thumbstick.0,
            -r.right_thumbstick.1,
            r.left_trigger,
            r.right_trigger,
        ],
        buttons: 0,
    };
    for (button, value) in [
        (BUTTON_SOUTH, r.button_a),
        (BUTTON_EAST, r.button_b),
        (BUTTON_WEST, r.button_x),
        (BUTTON_NORTH, r.button_y),
        (BUTTON_LEFT_BUMPER, r.left_shoulder),
        (BUTTON_RIGHT_BUMPER, r.right_shoulder),
        (BUTTON_BACK, r.button_options),
        (BUTTON_START, r.button_menu),
        (BUTTON_LEFT_STICK, r.left_thumbstick_button),
        (BUTTON_RIGHT_STICK, r.right_thumbstick_button),
        (BUTTON_GUIDE, r.button_home),
        (BUTTON_MISC, r.touchpad_button),
        (BUTTON_DPAD_UP, r.dpad.1),
        (BUTTON_DPAD_DOWN, -r.dpad.1),
        (BUTTON_DPAD_LEFT, -r.dpad.0),
        (BUTTON_DPAD_RIGHT, r.dpad.0),
    ] {
        f.set_button(button, value > 0.5);
    }
    f
}

/// The Apple TV remote: its touch surface is the left stick, its click SOUTH
/// and play/pause START.
pub fn apple_remote_frame(surface: (f32, f32), click: f32, play_pause: f32) -> PadFrame {
    let mut f = PadFrame {
        kind: GAMEPAD_KIND_REMOTE,
        axes: [surface.0, -surface.1, 0.0, 0.0, 0.0, 0.0],
        buttons: 0,
    };
    f.set_button(BUTTON_SOUTH, click > 0.5);
    f.set_button(BUTTON_START, play_pause > 0.5);
    f
}

/// A `GCRotationRate` in the axes of `pad_extras`. GameController's, as Apple documents them for the DualSense: X
/// right, Y out through the top edge (where the cable goes in), Z up out of the touchpad. Both sets are
/// right-handed, so turns keep their sign.
fn apple_gyro_axes([x, y, z]: [f64; 3]) -> [f64; 3] {
    [x, z, -y]
}

/// A `GCAcceleration`, likewise. It counts gravity downwards (GCMotion.h: with Z up, a pad at rest reads
/// 0, 0, -1), and what the pad feels is the opposite, so every sign is turned round.
/// Apart from `apple_gyro_axes` because it has not been seen on a real pad: SDL takes GameController's
/// acceleration as `[-x, -y, -z]`, that is with Y up. If a pad lying face up does not read 0, 1, 0, change
/// it here.
fn apple_accel_axes([x, y, z]: [f64; 3]) -> [f64; 3] {
    [-x, -z, y]
}

/// A `GCMotion`'s rotation rate (None without a gyro) and whole acceleration.
pub fn apple_motion(rotation: Option<[f64; 3]>, acceleration: [f64; 3]) -> MotionSample {
    MotionSample {
        gyro: rotation.map_or([0.0; 3], |r| apple_gyro_axes(r).map(|v| v as f32)),
        accel: apple_accel_axes(acceleration).map(|v| v as f32),
        has_gyro: rotation.is_some(),
    }
}

/// The Bloom key of a UIKit press (`UIPressType`), on tvOS and visionOS: the
/// remote's buttons and, at 2000 + HID usage, a keyboard's. Play/pause has
/// none: it is the pad's START, and as Escape too it would open a game's pause
/// menu whatever the game uses START for.
pub fn uikit_press_key(press_type: i64) -> Option<usize> {
    match press_type {
        0 | 2082 => Some(256), // up
        1 | 2081 => Some(257), // down
        2 | 2080 => Some(258), // left
        3 | 2079 => Some(259), // right
        4 | 2040 => Some(265), // select, Enter
        5 | 2041 => Some(27),  // Menu, Escape
        2044 => Some(32),      // Space
        _ => None,
    }
}

/// One connected controller, as `ApplePadNumbers` tells them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApplePad {
    pub id: usize,
    /// A full pad; false = a remote.
    pub extended: bool,
}

/// Pad numbers on Apple platforms. A pad takes the lowest free number and
/// keeps it until it disconnects, with one exception, for tvOS: a remote
/// gives pad 0 up to a full pad, and takes it back when no full pad is left.
///
/// The number of a pad that disconnected stays empty for that one poll, and
/// whoever is next in line for it waits. Otherwise the number would never read
/// as unavailable and the game would not hear that the pad was lost.
pub struct ApplePadNumbers {
    pub owners: [Option<ApplePad>; MAX_GAMEPADS],
}

impl ApplePadNumbers {
    pub const fn new() -> Self {
        Self {
            owners: [None; MAX_GAMEPADS],
        }
    }

    /// `connected`: every controller the platform reads, in the system's order.
    /// Call once per poll.
    pub fn update(&mut self, connected: &[ApplePad]) {
        let mut lost = [false; MAX_GAMEPADS];
        for (o, lost) in self.owners.iter_mut().zip(lost.iter_mut()) {
            if o.is_some_and(|pad| !connected.contains(&pad)) {
                *o = None;
                *lost = true;
            }
        }
        for &pad in connected.iter().filter(|p| p.extended) {
            if self.owners.contains(&Some(pad)) {
                continue;
            }
            let is_remote = |o: &Option<ApplePad>| o.is_some_and(|p| !p.extended);
            let free = self.owners.iter().position(|o| o.is_none());
            if is_remote(&self.owners[0]) {
                // The remote is still there, so this is not a lost pad.
                let remote = self.owners[0].replace(pad);
                if let Some(i) = free.filter(|i| !lost[*i]) {
                    self.owners[i] = remote;
                }
            } else if let Some(i) = free.or_else(|| self.owners.iter().position(is_remote)) {
                if !lost[i] {
                    self.owners[i] = Some(pad);
                }
            }
        }
        for &pad in connected.iter().filter(|p| !p.extended) {
            if self.owners.contains(&Some(pad)) {
                continue;
            }
            if let Some(i) = self.owners.iter().position(|o| o.is_none()) {
                if !lost[i] {
                    self.owners[i] = Some(pad);
                }
            }
        }
        if self.owners[0].is_none() && !lost[0] && !connected.iter().any(|p| p.extended) {
            if let Some(i) = self.owners.iter().position(|o| o.is_some()) {
                self.owners.swap(0, i);
            }
        }
    }

    /// One poll: numbers the connected pads and hands each one's frame to
    /// `input`. `read(number, pad, new)` reads a pad; `new`: the number has
    /// just become this pad's.
    pub fn report(
        &mut self,
        input: &mut InputState,
        connected: &[ApplePad],
        mut read: impl FnMut(usize, ApplePad, bool) -> PadFrame,
    ) {
        let before = self.owners;
        self.update(connected);
        for (number, owner) in self.owners.iter().enumerate() {
            let changed = *owner != before[number];
            if changed {
                // Only when a number changes hands, never every frame: this
                // also drops the rumble request, and an iPhone without a pad
                // plays pad 0's as taps of its own.
                input.set_pad(number, None);
            }
            if let Some(pad) = *owner {
                input.set_pad(number, Some(&read(number, pad, changed)));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Windows: XInput
// ---------------------------------------------------------------------------

/// An `XINPUT_GAMEPAD`: the button mask, the sticks (lx, ly, rx, ry; y UP
/// positive) and the triggers.
pub fn xinput_frame(mask: u16, sticks: [i16; 4], triggers: [u8; 2]) -> PadFrame {
    let stick = |v: i16| -> f32 {
        if v > 0 {
            v as f32 / 32767.0
        } else {
            v as f32 / 32768.0
        }
    };
    let mut f = PadFrame {
        // XInput only speaks to Xbox-layout pads.
        kind: GAMEPAD_KIND_XBOX,
        axes: [
            stick(sticks[0]),
            -stick(sticks[1]),
            stick(sticks[2]),
            -stick(sticks[3]),
            triggers[0] as f32 / 255.0,
            triggers[1] as f32 / 255.0,
        ],
        buttons: 0,
    };
    for (bit, button) in [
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
    ] {
        f.set_button(button, mask & bit != 0);
    }
    f
}

// ---------------------------------------------------------------------------
// Android: KeyEvent and MotionEvent
// ---------------------------------------------------------------------------

/// What the Activity passes on about its pads. `id` is the `InputDevice`'s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AndroidPadEvent {
    /// `trigger_axes`: the pad reports its triggers as axes. Pads without
    /// them (Switch) have only the L2 and R2 keys.
    Connected {
        id: i32,
        vendor: i32,
        trigger_axes: bool,
    },
    Lost {
        id: i32,
    },
    /// `key`: a `KeyEvent.KEYCODE_*`.
    Key {
        id: i32,
        key: i32,
        down: bool,
    },
    Axes {
        id: i32,
        axes: AndroidAxes,
    },
    /// The app lost the focus, and may never hear of keys let go meanwhile.
    ReleaseAll,
}

/// A `MotionEvent`'s axes, by their names there. Y is down positive.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AndroidAxes {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub rz: f32,
    pub hat_x: f32,
    pub hat_y: f32,
    /// A pad has these or `brake` and `gas`; some report both.
    pub ltrigger: f32,
    pub rtrigger: f32,
    pub brake: f32,
    pub gas: f32,
}

const KEYCODE_BUTTON_L2: i32 = 104;
const KEYCODE_BUTTON_R2: i32 = 105;

/// The button of a `KEYCODE_*`. Android's layouts name the face buttons by
/// position, on PlayStation and Nintendo pads too.
fn android_button(key: i32) -> Option<usize> {
    Some(match key {
        96 => BUTTON_SOUTH,        // BUTTON_A
        97 => BUTTON_EAST,         // BUTTON_B
        99 => BUTTON_WEST,         // BUTTON_X
        100 => BUTTON_NORTH,       // BUTTON_Y
        102 => BUTTON_LEFT_BUMPER, // BUTTON_L1
        103 => BUTTON_RIGHT_BUMPER,
        109 => BUTTON_BACK, // BUTTON_SELECT
        108 => BUTTON_START,
        106 => BUTTON_LEFT_STICK, // BUTTON_THUMBL
        107 => BUTTON_RIGHT_STICK,
        19 => BUTTON_DPAD_UP,
        20 => BUTTON_DPAD_DOWN,
        21 => BUTTON_DPAD_LEFT,
        22 => BUTTON_DPAD_RIGHT,
        110 => BUTTON_GUIDE, // BUTTON_MODE
        188 => BUTTON_MISC,  // BUTTON_1: the DualShock 4's touchpad click
        _ => return None,
    })
}

/// Whether the engine takes this key from a pad. The Activity must then not
/// pass it on: Android turns an unhandled B into Back, A into a click.
pub fn android_takes_key(key: i32) -> bool {
    // C and Z have no place in the contract, but fall back to a click too.
    matches!(key, 98 | 101 | KEYCODE_BUTTON_L2 | KEYCODE_BUTTON_R2) || android_button(key).is_some()
}

struct AndroidPad {
    id: i32,
    kind: u8,
    trigger_axes: bool,
    held: u16,
    /// Pressed since the last poll, if only briefly: shown held for one frame.
    tapped: u16,
    left_trigger_key: bool,
    right_trigger_key: bool,
    axes: AndroidAxes,
}

impl AndroidPad {
    fn frame(&self) -> PadFrame {
        let a = &self.axes;
        let trigger = |axis: f32, pedal: f32, key: bool| {
            if self.trigger_axes {
                axis.max(pedal).clamp(0.0, 1.0)
            } else if key {
                1.0
            } else {
                0.0
            }
        };
        let mut f = PadFrame {
            kind: self.kind,
            axes: [
                a.x,
                a.y,
                a.z,
                a.rz,
                trigger(a.ltrigger, a.brake, self.left_trigger_key),
                trigger(a.rtrigger, a.gas, self.right_trigger_key),
            ],
            buttons: self.held,
        };
        // The d-pad comes as a hat, as keys, or as both.
        f.set_button(BUTTON_DPAD_UP, a.hat_y < -0.5);
        f.set_button(BUTTON_DPAD_DOWN, a.hat_y > 0.5);
        f.set_button(BUTTON_DPAD_LEFT, a.hat_x < -0.5);
        f.set_button(BUTTON_DPAD_RIGHT, a.hat_x > 0.5);
        f
    }
}

/// Android's pads. It sends changes, not states, so the state is kept here.
pub struct AndroidPads {
    slots: PadSlots<i32>,
    pads: Vec<AndroidPad>,
    lost: Vec<i32>,
}

impl AndroidPads {
    pub const fn new() -> Self {
        Self {
            slots: PadSlots::new(),
            pads: Vec::new(),
            lost: Vec::new(),
        }
    }

    fn pad(&mut self, id: i32) -> Option<&mut AndroidPad> {
        self.pads.iter_mut().find(|p| p.id == id)
    }

    pub fn event(&mut self, event: AndroidPadEvent) {
        match event {
            AndroidPadEvent::Connected {
                id,
                vendor,
                trigger_axes,
            } => {
                let kind = match vendor {
                    0x054c => GAMEPAD_KIND_PLAYSTATION,
                    0x045e => GAMEPAD_KIND_XBOX,
                    0x057e => GAMEPAD_KIND_NINTENDO,
                    _ => GAMEPAD_KIND_OTHER,
                };
                if let Some(p) = self.pad(id) {
                    // Reported again after a change: what is held stays held.
                    p.kind = kind;
                    p.trigger_axes = trigger_axes;
                } else {
                    self.pads.push(AndroidPad {
                        id,
                        kind,
                        trigger_axes,
                        held: 0,
                        tapped: 0,
                        left_trigger_key: false,
                        right_trigger_key: false,
                        axes: AndroidAxes::default(),
                    });
                }
            }
            AndroidPadEvent::Lost { id } => {
                self.pads.retain(|p| p.id != id);
                self.lost.push(id);
            }
            AndroidPadEvent::Key { id, key, down } => {
                let Some(p) = self.pad(id) else { return };
                match key {
                    KEYCODE_BUTTON_L2 => p.left_trigger_key = down,
                    KEYCODE_BUTTON_R2 => p.right_trigger_key = down,
                    _ => {
                        let bit = android_button(key).map_or(0, |b| 1u16 << b);
                        if down {
                            p.held |= bit;
                            p.tapped |= bit;
                        } else {
                            p.held &= !bit;
                        }
                    }
                }
            }
            AndroidPadEvent::Axes { id, axes } => {
                if let Some(p) = self.pad(id) {
                    p.axes = axes;
                }
            }
            AndroidPadEvent::ReleaseAll => {
                for p in self.pads.iter_mut() {
                    p.held = 0;
                    p.tapped = 0;
                    p.left_trigger_key = false;
                    p.right_trigger_key = false;
                    p.axes = AndroidAxes::default();
                }
            }
        }
    }

    /// The device id behind each pad number.
    pub fn ids(&self) -> [Option<i32>; MAX_GAMEPADS] {
        *self.slots.owners()
    }

    /// Android can deliver multiple transitions between polls. Sample
    /// each change before applying the legacy one-frame tap extension.
    pub fn poll_events(
        &mut self,
        input: &mut InputState,
        events: &[crate::input_events::Record<AndroidPadEvent>],
    ) {
        self.slots.begin_poll();
        for r in events {
            self.event(r.event);
            match r.event {
                AndroidPadEvent::Key { id, .. } | AndroidPadEvent::Axes { id, .. } => {
                    // Preserve connection order for numbering even when
                    // a later pad produces the first transition.
                    for p in &self.pads {
                        let number = self.slots.claim(p.id);
                        if p.id == id {
                            if let Some(number) = number {
                                input.set_pad(number, Some(&p.frame()));
                            }
                            break;
                        }
                    }
                }
                AndroidPadEvent::ReleaseAll => {
                    input.events.push(crate::input_events::Event::FocusLost)
                }
                _ => {}
            }
        }
        self.report(input);
    }

    /// One poll: hands every pad's state to `input`.
    pub fn report(&mut self, input: &mut InputState) {
        self.slots.begin_poll();
        for id in self.lost.drain(..) {
            if let Some(number) = self.slots.release(&id) {
                input.set_pad(number, None);
            }
        }
        for p in self.pads.iter_mut() {
            if let Some(number) = self.slots.claim(p.id) {
                input.set_pad(number, Some(&p.frame()));
                input.latch_pad_taps(number, p.tapped);
                p.tapped = 0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Linux: evdev (`linux_pads`), or the joystick interface (/dev/input/jsN)
// ---------------------------------------------------------------------------

// linux/input-event-codes.h
const BTN_SOUTH: u16 = 0x130;
const BTN_EAST: u16 = 0x131;
/// Also BTN_X.
const BTN_NORTH: u16 = 0x133;
/// Also BTN_Y.
const BTN_WEST: u16 = 0x134;
const BTN_Z: u16 = 0x135;
const BTN_TL: u16 = 0x136;
const BTN_TR: u16 = 0x137;
const BTN_TL2: u16 = 0x138;
const BTN_TR2: u16 = 0x139;
const BTN_SELECT: u16 = 0x13a;
const BTN_START: u16 = 0x13b;
const BTN_MODE: u16 = 0x13c;
const BTN_THUMBL: u16 = 0x13d;
const BTN_THUMBR: u16 = 0x13e;
const BTN_DPAD_UP: u16 = 0x220;
const BTN_DPAD_DOWN: u16 = 0x221;
const BTN_DPAD_LEFT: u16 = 0x222;
const BTN_DPAD_RIGHT: u16 = 0x223;
const ABS_X: u8 = 0x00;
const ABS_Y: u8 = 0x01;
const ABS_Z: u8 = 0x02;
const ABS_RX: u8 = 0x03;
const ABS_RY: u8 = 0x04;
const ABS_RZ: u8 = 0x05;
const ABS_GAS: u8 = 0x09;
const ABS_BRAKE: u8 = 0x0a;
const ABS_HAT0X: u8 = 0x10;
const ABS_HAT0Y: u8 = 0x11;

/// One joystick device. Its events carry plain numbers whose meaning depends
/// on the driver; the kernel's maps (JSIOCGBTNMAP, JSIOCGAXMAP) give the
/// button or axis code behind each number, and the mapping goes by those.
/// Codes without a place in the contract are ignored.
pub struct LinuxPad {
    kind: u8,
    /// The face button codes 0x133 / 0x134 are the letters X and Y (X is
    /// WEST on an Xbox pad), not the positions north and west.
    xy_by_letter: bool,
    button_codes: Vec<u16>,
    axis_codes: Vec<u8>,
    held: Vec<bool>,
    values: Vec<i16>,
}

impl LinuxPad {
    /// `name`: JSIOCGNAME. `driver`: the kernel driver's name, "" if unknown.
    /// The code lists are indexed by the number in the events.
    pub fn new(name: &str, driver: &str, button_codes: &[u16], axis_codes: &[u8]) -> Self {
        let kind = classify_gamepad(name);
        Self {
            kind,
            xy_by_letter: driver == "xpad" || kind == GAMEPAD_KIND_XBOX,
            button_codes: button_codes.to_vec(),
            axis_codes: axis_codes.to_vec(),
            held: vec![false; button_codes.len()],
            values: vec![0; axis_codes.len()],
        }
        .at_rest()
    }

    /// Triggers rest at the low end, not in the middle.
    fn at_rest(mut self) -> Self {
        let (left, right) = self.trigger_codes();
        for (code, value) in self.axis_codes.iter().zip(self.values.iter_mut()) {
            if Some(*code) == left || Some(*code) == right {
                *value = -32767;
            }
        }
        self
    }

    fn has_axis(&self, code: u8) -> bool {
        self.axis_codes.contains(&code)
    }

    /// Most drivers put the right stick on RX/RY and the triggers on Z/RZ.
    /// Xbox pads over Bluetooth have the stick on Z/RZ instead and the
    /// triggers on BRAKE/GAS.
    fn right_stick_on_rx(&self) -> bool {
        self.has_axis(ABS_RX) && self.has_axis(ABS_RY)
    }

    fn trigger_codes(&self) -> (Option<u8>, Option<u8>) {
        let pick = |pedal: u8, z: u8| {
            if self.has_axis(pedal) {
                Some(pedal)
            } else if self.right_stick_on_rx() && self.has_axis(z) {
                Some(z)
            } else {
                None
            }
        };
        (pick(ABS_BRAKE, ABS_Z), pick(ABS_GAS, ABS_RZ))
    }

    /// One `js_event`: the type without its INIT bit is 1 for a button, 2 for
    /// an axis.
    pub fn event(&mut self, event_type: u8, number: u8, value: i16) {
        let n = number as usize;
        match event_type & 0x7f {
            1 if n < self.held.len() => self.held[n] = value != 0,
            2 if n < self.values.len() => self.values[n] = value,
            _ => {}
        }
    }

    /// A key by its code, for evdev, which has no numbers.
    pub fn set_key(&mut self, code: u16, down: bool) {
        if let Some(i) = self.button_codes.iter().position(|c| *c == code) {
            self.held[i] = down;
        }
    }

    /// An axis by its code, already on the joystick interface's scale (`linux_pads::AbsRange::scale`).
    pub fn set_abs(&mut self, code: u8, value: i16) {
        if let Some(i) = self.axis_codes.iter().position(|c| *c == code) {
            self.values[i] = value;
        }
    }

    /// -1..1; the kernel scales every axis to -32767..32767, y DOWN positive.
    fn axis(&self, code: u8) -> f32 {
        match self.axis_codes.iter().position(|c| *c == code) {
            Some(i) => (self.values[i] as f32 / 32767.0).clamp(-1.0, 1.0),
            None => 0.0,
        }
    }

    fn is_held(&self, code: u16) -> bool {
        let mut codes = self.button_codes.iter().zip(self.held.iter());
        codes.any(|(c, held)| *c == code && *held)
    }

    /// An analog trigger, or the digital one of pads that have no other.
    fn trigger(&self, axis: Option<u8>, button: u16) -> f32 {
        match axis {
            Some(code) => (self.axis(code) + 1.0) * 0.5,
            None if self.is_held(button) => 1.0,
            None => 0.0,
        }
    }

    pub fn frame(&self) -> PadFrame {
        let (right_x, right_y) = if self.right_stick_on_rx() {
            (ABS_RX, ABS_RY)
        } else {
            (ABS_Z, ABS_RZ)
        };
        let (left_trigger, right_trigger) = self.trigger_codes();
        let mut f = PadFrame {
            kind: self.kind,
            axes: [
                self.axis(ABS_X),
                self.axis(ABS_Y),
                self.axis(right_x),
                self.axis(right_y),
                self.trigger(left_trigger, BTN_TL2),
                self.trigger(right_trigger, BTN_TR2),
            ],
            buttons: 0,
        };
        let (west, north) = if self.xy_by_letter {
            (BTN_NORTH, BTN_WEST)
        } else {
            (BTN_WEST, BTN_NORTH)
        };
        for (code, button) in [
            (BTN_SOUTH, BUTTON_SOUTH),
            (BTN_EAST, BUTTON_EAST),
            (west, BUTTON_WEST),
            (north, BUTTON_NORTH),
            (BTN_TL, BUTTON_LEFT_BUMPER),
            (BTN_TR, BUTTON_RIGHT_BUMPER),
            (BTN_SELECT, BUTTON_BACK),
            (BTN_START, BUTTON_START),
            (BTN_THUMBL, BUTTON_LEFT_STICK),
            (BTN_THUMBR, BUTTON_RIGHT_STICK),
            (BTN_DPAD_UP, BUTTON_DPAD_UP),
            (BTN_DPAD_DOWN, BUTTON_DPAD_DOWN),
            (BTN_DPAD_LEFT, BUTTON_DPAD_LEFT),
            (BTN_DPAD_RIGHT, BUTTON_DPAD_RIGHT),
            (BTN_MODE, BUTTON_GUIDE),
        ] {
            f.set_button(button, self.is_held(code));
        }
        // The Switch pads' Capture button.
        f.set_button(
            BUTTON_MISC,
            self.kind == GAMEPAD_KIND_NINTENDO && self.is_held(BTN_Z),
        );
        // Most pads report the d-pad as a hat, some as buttons.
        let (hat_x, hat_y) = (self.axis(ABS_HAT0X), self.axis(ABS_HAT0Y));
        f.set_button(BUTTON_DPAD_UP, hat_y < -0.5);
        f.set_button(BUTTON_DPAD_DOWN, hat_y > 0.5);
        f.set_button(BUTTON_DPAD_LEFT, hat_x < -0.5);
        f.set_button(BUTTON_DPAD_RIGHT, hat_x > 0.5);
        f
    }
}

// ---------------------------------------------------------------------------
// Web: the Gamepad API's "standard" layout
// ---------------------------------------------------------------------------

/// The family of a pad from `Gamepad.id`, whose format is the browser's own:
/// Chrome "Name (STANDARD GAMEPAD Vendor: 054c Product: 0ce6)", Firefox
/// "054c-0ce6-Name". The USB vendor decides where there is one: a DualShock 4
/// calls itself just "Wireless Controller".
pub fn web_pad_kind(id: &str) -> u8 {
    let lower = id.to_ascii_lowercase();
    let vendor = match lower.split_once("vendor: ") {
        Some((_, rest)) => rest.split([' ', ')']).next(),
        None => lower.split_once('-').map(|(first, _)| first),
    };
    match vendor.map(|v| v.trim_start_matches('0')) {
        Some("54c") => GAMEPAD_KIND_PLAYSTATION,
        Some("45e") => GAMEPAD_KIND_XBOX,
        Some("57e") => GAMEPAD_KIND_NINTENDO,
        _ => classify_gamepad(id),
    }
}

/// A pad whose `mapping` is "standard": (pressed, value) of each button and
/// the axes, as the browser lists them. Its axes are ours already, y down.
pub fn web_frame(kind: u8, buttons: &[(bool, f32)], axes: &[f32]) -> PadFrame {
    let axis = |i: usize| axes.get(i).copied().unwrap_or(0.0);
    let trigger = |i: usize| buttons.get(i).map_or(0.0, |b| b.1);
    let mut f = PadFrame {
        kind,
        axes: [axis(0), axis(1), axis(2), axis(3), trigger(6), trigger(7)],
        buttons: 0,
    };
    for (index, button) in [
        (0, BUTTON_SOUTH),
        (1, BUTTON_EAST),
        (2, BUTTON_WEST),
        (3, BUTTON_NORTH),
        (4, BUTTON_LEFT_BUMPER),
        (5, BUTTON_RIGHT_BUMPER),
        (8, BUTTON_BACK),
        (9, BUTTON_START),
        (10, BUTTON_LEFT_STICK),
        (11, BUTTON_RIGHT_STICK),
        (12, BUTTON_DPAD_UP),
        (13, BUTTON_DPAD_DOWN),
        (14, BUTTON_DPAD_LEFT),
        (15, BUTTON_DPAD_RIGHT),
        (16, BUTTON_GUIDE),
        (17, BUTTON_MISC),
    ] {
        // 17 is past the standard layout. Chromium puts the touchpad, Capture
        // and Share there on these three families, and other things on others.
        let known = index < 17
            || matches!(
                kind,
                GAMEPAD_KIND_PLAYSTATION | GAMEPAD_KIND_NINTENDO | GAMEPAD_KIND_XBOX
            );
        f.set_button(button, known && buttons.get(index).is_some_and(|b| b.0));
    }
    f
}

/// The browser's pads by `Gamepad.index`. A browser gives a freed index to the
/// next pad, so between two frames one pad can replace another at the same
/// index; the page's `gamepaddisconnected` event tells the two apart.
pub struct WebPads {
    slots: PadSlots<u32>,
    lost: Vec<u32>,
}

impl WebPads {
    pub const fn new() -> Self {
        Self {
            slots: PadSlots::new(),
            lost: Vec::new(),
        }
    }

    /// From `gamepaddisconnected`: reported in the next poll.
    pub fn disconnected(&mut self, index: u32) {
        self.lost.push(index);
    }

    /// One poll: every standard pad the browser lists, by index.
    pub fn report(&mut self, input: &mut InputState, pads: &[(u32, PadFrame)]) {
        self.slots.begin_poll();
        let mut gone = Vec::new();
        for index in self.slots.owners().iter().flatten() {
            if self.lost.contains(index) || !pads.iter().any(|(i, _)| i == index) {
                gone.push(*index);
            }
        }
        self.lost.clear();
        for index in gone {
            if let Some(number) = self.slots.release(&index) {
                input.set_pad(number, None);
            }
        }
        for (index, frame) in pads {
            if let Some(number) = self.slots.claim(*index) {
                input.set_pad(number, Some(frame));
            }
        }
    }

    /// The `Gamepad.index` behind each pad number.
    pub fn indices(&self) -> [Option<u32>; MAX_GAMEPADS] {
        *self.slots.owners()
    }
}

/// What `WebRumble` wants of a pad's `GamepadHapticActuator`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WebRumbleStep {
    /// `playEffect("dual-rumble")`: strong and weak magnitude, and the milliseconds.
    Play { low: f32, high: f32, ms: u32 },
    /// `reset()`.
    Stop,
}

/// Turns a rumble request that lasts into the browser's effects, which are played once and are at most five seconds long
/// (the most the specification recommends to browsers).
#[derive(Clone, Copy, Debug, Default)]
pub struct WebRumble {
    playing: (f32, f32),
    /// Seconds until the effect ends by itself.
    left: f32,
}

impl WebRumble {
    /// Each frame, `dt` seconds after the last: the request of `InputState::pad_rumble_mut`, whose seconds are counted
    /// down here.
    pub fn step(&mut self, request: &mut [f32; 3], dt: f32) -> Option<WebRumbleStep> {
        const LONGEST: f32 = 5.0;
        const RENEW: f32 = 0.1;
        self.left -= dt;
        if self.left <= 0.0 {
            *self = Self::default();
        }
        let [low, high, seconds] = *request;
        request[2] = (seconds - dt).max(0.0);
        let want = if seconds > 0.0 {
            (low, high)
        } else {
            (0.0, 0.0)
        };
        if want == (0.0, 0.0) {
            let playing = std::mem::take(self).playing;
            return (playing != want).then_some(WebRumbleStep::Stop);
        }
        // The request outlasts the effect: it was longer than an effect can be, or was made anew.
        let outlasts = self.left < RENEW && seconds > self.left + RENEW;
        if want == self.playing && !outlasts {
            return None;
        }
        self.playing = want;
        self.left = seconds.min(LONGEST);
        Some(WebRumbleStep::Play {
            low,
            high,
            ms: (self.left * 1000.0).ceil() as u32,
        })
    }
}

#[cfg(test)]
#[path = "pad_maps_tests.rs"]
mod tests;
