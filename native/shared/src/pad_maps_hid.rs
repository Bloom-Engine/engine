//! A gamepad read element by element over HID, for pads the platform's own API doesn't hand out (macOS:
//! `native/macos/src/hid_pads.rs` does the I/O). No I/O here.
//!
//! HID says what an element is (button 4, axis Z, a hat), not what it means on a pad. That comes from a
//! database of known pads, SDL's (assets/gamepads/macos_mappings.txt, which carries its licence), by vendor
//! and product id. An unknown gamepad gets the layout most of them have: the buttons in the order of Linux's
//! and Android's gamepad codes (A, B, C, X, Y, Z, L1, R1, L2, R2, Select, Start, Mode, left and right stick).

use crate::input::*;

const PAGE_DESKTOP: u16 = 0x01;
const PAGE_SIMULATION: u16 = 0x02;
const PAGE_BUTTON: u16 = 0x09;
const PAGE_CONSUMER: u16 = 0x0C;
const USAGE_X: u16 = 0x30;
const USAGE_Y: u16 = 0x31;
const USAGE_Z: u16 = 0x32;
const USAGE_RX: u16 = 0x33;
const USAGE_RY: u16 = 0x34;
const USAGE_RZ: u16 = 0x35;
const USAGE_WHEEL: u16 = 0x38;
const USAGE_HAT: u16 = 0x39;
const USAGE_ACCELERATOR: u16 = 0xC4;
const USAGE_BRAKE: u16 = 0xC5;

/// An input element of a device's report descriptor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HidElement {
    /// What the platform names it by in its events.
    pub cookie: u32,
    pub page: u16,
    pub usage: u16,
    pub min: i32,
    pub max: i32,
    /// Bits of the element in the report.
    pub bits: u32,
}

/// Who a device says it is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HidIdentity {
    pub vendor: u16,
    pub product: u16,
    pub version: u16,
    pub name: String,
    /// Its usage is "joystick" and not "gamepad": flight sticks and wheels are too, so it counts as a pad only
    /// when the database knows it.
    pub joystick: bool,
}

/// Where a value of the pad comes from. The numbers count the device's buttons, axes and hats, each in the
/// order of their usages, as SDL on macOS counts them.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Source {
    Button(usize),
    /// `half`: 0 the whole axis, 1 or -1 the half above or below its middle.
    Axis {
        axis: usize,
        half: i8,
        inverted: bool,
    },
    /// `direction`: 1 up, 2 right, 4 down, 8 left.
    Hat {
        hat: usize,
        direction: u8,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Target {
    Button(usize),
    /// An axis of the `PadFrame`, whole, or the half a source pushes it to.
    Stick {
        axis: usize,
        half: i8,
    },
    Trigger(usize),
}

fn target(name: &str) -> Option<Target> {
    let (half, name) = match name.as_bytes().first()? {
        b'+' => (1, &name[1..]),
        b'-' => (-1, &name[1..]),
        _ => (0, name),
    };
    let stick = |axis| Some(Target::Stick { axis, half });
    Some(match name {
        "leftx" => return stick(0),
        "lefty" => return stick(1),
        "rightx" => return stick(2),
        "righty" => return stick(3),
        "lefttrigger" => Target::Trigger(4),
        "righttrigger" => Target::Trigger(5),
        "a" => Target::Button(BUTTON_SOUTH),
        "b" => Target::Button(BUTTON_EAST),
        "x" => Target::Button(BUTTON_WEST),
        "y" => Target::Button(BUTTON_NORTH),
        "leftshoulder" => Target::Button(BUTTON_LEFT_BUMPER),
        "rightshoulder" => Target::Button(BUTTON_RIGHT_BUMPER),
        "back" => Target::Button(BUTTON_BACK),
        "start" => Target::Button(BUTTON_START),
        "leftstick" => Target::Button(BUTTON_LEFT_STICK),
        "rightstick" => Target::Button(BUTTON_RIGHT_STICK),
        "dpup" => Target::Button(BUTTON_DPAD_UP),
        "dpdown" => Target::Button(BUTTON_DPAD_DOWN),
        "dpleft" => Target::Button(BUTTON_DPAD_LEFT),
        "dpright" => Target::Button(BUTTON_DPAD_RIGHT),
        "guide" => Target::Button(BUTTON_GUIDE),
        "touchpad" | "misc1" => Target::Button(BUTTON_MISC),
        _ => return None,
    })
}

/// `b3`, `a2`, `+a2`, `-a2`, `a2~`, `h0.4`.
fn source(text: &str) -> Option<Source> {
    let (text, inverted) = match text.strip_suffix('~') {
        Some(text) => (text, true),
        None => (text, false),
    };
    let (half, text) = match text.as_bytes().first()? {
        b'+' => (1, &text[1..]),
        b'-' => (-1, &text[1..]),
        _ => (0, text),
    };
    if let Some(number) = text.strip_prefix('b') {
        return number.parse().ok().map(Source::Button);
    }
    if let Some(number) = text.strip_prefix('a') {
        return number.parse().ok().map(|axis| Source::Axis {
            axis,
            half,
            inverted,
        });
    }
    let (hat, direction) = text.strip_prefix('h')?.split_once('.')?;
    Some(Source::Hat {
        hat: hat.parse().ok()?,
        direction: direction.parse().ok()?,
    })
}

type Layout = Vec<(Target, Source)>;

/// Vendor, product and version of a database line's 32-digit id (each two bytes, the low one first).
fn ids(guid: &str) -> Option<(u16, u16, u16)> {
    let word = |at: usize| {
        u16::from_str_radix(guid.get(at..at + 4)?, 16)
            .ok()
            .map(u16::swap_bytes)
    };
    Some((word(8)?, word(16)?, word(24)?))
}

/// The database's layout of a pad: the line of its version, or else of any version of it.
fn known_layout(database: &str, vendor: u16, product: u16, version: u16) -> Option<Layout> {
    let mut found = None;
    for line in database.lines().filter(|line| !line.starts_with('#')) {
        let mut fields = line.split(',');
        let Some((v, p, its_version)) = fields.next().and_then(ids) else {
            continue;
        };
        if (v, p) != (vendor, product) || (found.is_some() && its_version != version) {
            continue;
        }
        let pairs = fields.skip(1).filter_map(|field| field.split_once(':'));
        found = Some(
            pairs
                .filter_map(|(name, from)| Some((target(name)?, source(from)?)))
                .collect(),
        );
        if its_version == version {
            break;
        }
    }
    found
}

/// A pad's elements, in the order their layouts count them, and their last values.
pub struct HidPadState {
    kind: u8,
    layout: Layout,
    known: bool,
    buttons: Vec<HidElement>,
    axes: Vec<HidElement>,
    hats: Vec<HidElement>,
    values: Vec<(u32, i32)>,
    /// Buttons pressed since the last frame was taken, if only briefly: shown held for one.
    tapped: Vec<u32>,
}

impl HidPadState {
    /// `None` for a device that is no pad we could read.
    pub fn new(database: &str, who: &HidIdentity, elements: &[HidElement]) -> Option<Self> {
        let is_axis = |e: &HidElement| match e.page {
            PAGE_DESKTOP => (USAGE_X..=USAGE_WHEEL).contains(&e.usage),
            // rudder, throttle, accelerator, brake
            PAGE_SIMULATION => matches!(e.usage, 0xBA | 0xBB | USAGE_ACCELERATOR | USAGE_BRAKE),
            _ => false,
        };
        let is_button = |e: &HidElement| match e.page {
            PAGE_BUTTON | PAGE_CONSUMER => true,
            // start, select, system menu, and a d-pad of four buttons
            PAGE_DESKTOP => matches!(e.usage, 0x3D | 0x3E | 0x85 | 0x90..=0x93),
            _ => false,
        };
        let sorted = |wanted: &dyn Fn(&HidElement) -> bool| {
            let mut out: Vec<HidElement> = Vec::new();
            for e in elements.iter().filter(|e| wanted(e)) {
                if !out.iter().any(|known| known.cookie == e.cookie) {
                    out.push(with_its_range(*e));
                }
            }
            out.sort_by_key(|e| e.usage); // stable: equal usages keep the descriptor's order
            out
        };
        let buttons = sorted(&is_button);
        let axes = sorted(&is_axis);
        let hats = sorted(&|e| e.page == PAGE_DESKTOP && e.usage == USAGE_HAT);
        let found = known_layout(database, who.vendor, who.product, who.version);
        let known = found.is_some();
        if !known && (who.joystick || axes.len() < 2 || buttons.len() < 4) {
            return None;
        }
        let layout = found.unwrap_or_else(|| common_layout(&buttons, &axes, &hats));
        let kind = match who.vendor {
            0x054C => GAMEPAD_KIND_PLAYSTATION,
            0x045E => GAMEPAD_KIND_XBOX,
            0x057E => GAMEPAD_KIND_NINTENDO,
            _ => classify_gamepad(&who.name),
        };
        Some(Self {
            kind,
            layout,
            known,
            buttons,
            axes,
            hats,
            values: Vec::new(),
            tapped: Vec::new(),
        })
    }

    /// Whether the layout is the database's, and not the common one.
    pub fn known(&self) -> bool {
        self.known
    }

    pub fn kind(&self) -> u8 {
        self.kind
    }

    /// An element has a new value.
    pub fn value(&mut self, cookie: u32, value: i32) {
        match self.values.iter_mut().find(|v| v.0 == cookie) {
            Some(v) => v.1 = value,
            None => self.values.push((cookie, value)),
        }
        let pressed = value != 0 && self.buttons.iter().any(|b| b.cookie == cookie);
        if pressed && !self.tapped.contains(&cookie) {
            self.tapped.push(cookie);
        }
    }

    /// The pad as it is now. An element that hasn't reported yet is at rest.
    pub fn frame(&mut self) -> PadFrame {
        let mut frame = PadFrame {
            kind: self.kind,
            ..PadFrame::default()
        };
        for &(target, source) in &self.layout {
            match target {
                Target::Button(button) => frame.set_button(button, self.share(source) > 0.5),
                Target::Trigger(axis) => {
                    frame.axes[axis] = frame.axes[axis].max(self.share(source));
                }
                Target::Stick { axis, half: 0 } => {
                    let tilt = self.tilt(source);
                    if tilt != 0.0 {
                        frame.axes[axis] = tilt;
                    }
                }
                Target::Stick { axis, half } => {
                    let push = self.share(source) * f32::from(half);
                    if push != 0.0 {
                        frame.axes[axis] = push;
                    }
                }
            }
        }
        self.tapped.clear();
        frame
    }

    fn raw(&self, element: &HidElement) -> Option<i32> {
        let value = self.values.iter().find(|v| v.0 == element.cookie)?.1;
        // See `with_its_range`.
        let unsigned = element.min == 0 && value < 0 && element.bits < 32;
        Some(if unsigned {
            value & ((1 << element.bits) - 1)
        } else {
            value
        })
    }

    /// An axis from its low end (0) to its high end (1).
    fn along(&self, axis: usize) -> Option<f32> {
        let element = self.axes.get(axis)?;
        let range = element.max as f32 - element.min as f32;
        let value = self.raw(element)? as f32 - element.min as f32;
        (range > 0.0).then(|| (value / range).clamp(0.0, 1.0))
    }

    /// A source as -1..1, 0 at rest.
    fn tilt(&self, source: Source) -> f32 {
        let Source::Axis {
            axis,
            half: 0,
            inverted,
        } = source
        else {
            return self.share(source);
        };
        let Some(along) = self.along(axis) else {
            return 0.0;
        };
        // The middle of 0..255 lies between two values, and a pad rests on either.
        let element = &self.axes[axis];
        let step = 1.01 / (element.max as f32 - element.min as f32);
        let tilt = along * 2.0 - 1.0;
        if tilt.abs() <= step {
            0.0
        } else if inverted {
            -tilt
        } else {
            tilt
        }
    }

    /// A source as 0..1, 0 at rest.
    fn share(&self, source: Source) -> f32 {
        match source {
            Source::Button(button) => {
                let held = self.buttons.get(button).is_some_and(|b| {
                    self.tapped.contains(&b.cookie) || self.raw(b).is_some_and(|v| v != 0)
                });
                f32::from(held)
            }
            Source::Axis {
                axis,
                half: 0,
                inverted,
            } => match self.along(axis) {
                Some(along) if inverted => 1.0 - along,
                Some(along) => along,
                None => 0.0,
            },
            Source::Axis {
                axis,
                half,
                inverted,
            } => {
                let whole = Source::Axis {
                    axis,
                    half: 0,
                    inverted,
                };
                (self.tilt(whole) * f32::from(half)).max(0.0)
            }
            Source::Hat { hat, direction } => {
                let Some(element) = self.hats.get(hat) else {
                    return 0.0;
                };
                let Some(value) = self.raw(element) else {
                    return 0.0;
                };
                f32::from(hat_directions(element, value) & direction != 0)
            }
        }
    }
}

/// Some pads declare 0..65535 in two bytes, which reads as 0..-1, and macOS hands the range on as -1..0 with
/// values below zero. It is meant unsigned (as SDL takes it).
fn with_its_range(mut element: HidElement) -> HidElement {
    let backwards = element.max < element.min && element.min >= 0;
    let turned = element.min == -1 && element.max == 0;
    if (backwards || turned) && (2..32).contains(&element.bits) {
        element.min = 0;
        element.max = i32::try_from((1u32 << element.bits) - 1).unwrap_or(i32::MAX);
    }
    element
}

/// Up 1, right 2, down 4, left 8, from a hat of eight or four positions, clockwise from the top. Any other
/// value is its rest.
fn hat_directions(element: &HidElement, value: i32) -> u8 {
    let position = value.wrapping_sub(element.min);
    let eighth = match element.max - element.min {
        7 => position,
        3 if (0..4).contains(&position) => position * 2,
        _ => return 0,
    };
    match eighth {
        0 => 1,
        1 => 3,
        2 => 2,
        3 => 6,
        4 => 4,
        5 => 12,
        6 => 8,
        7 => 9,
        _ => 0,
    }
}

/// The layout of a gamepad the database doesn't know (see the header).
fn common_layout(buttons: &[HidElement], axes: &[HidElement], hats: &[HidElement]) -> Layout {
    let mut layout = Vec::new();
    let button = |usage: u16| {
        let at = |b: &HidElement| b.page == PAGE_BUTTON && b.usage == usage;
        buttons.iter().position(at).map(Source::Button)
    };
    let axis = |page: u16, usage: u16| {
        let at = |a: &HidElement| a.page == page && a.usage == usage;
        let axis = axes.iter().position(at)?;
        Some(Source::Axis {
            axis,
            half: 0,
            inverted: false,
        })
    };
    let mut put = |target: Target, source: Option<Source>| {
        layout.extend(source.map(|source| (target, source)));
    };
    for (usage, number) in [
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
        put(Target::Button(number), button(usage));
    }
    let desktop = |usage| axis(PAGE_DESKTOP, usage);
    // The right stick is on Z and Rz, or on Rx and Ry with the triggers on Z and Rz.
    let on_rx = desktop(USAGE_RX).is_some() && desktop(USAGE_RY).is_some();
    let (right, spare) = if on_rx {
        ((USAGE_RX, USAGE_RY), Some((USAGE_Z, USAGE_RZ)))
    } else {
        ((USAGE_Z, USAGE_RZ), None)
    };
    for (axis, usage) in [(0, USAGE_X), (1, USAGE_Y), (2, right.0), (3, right.1)] {
        put(Target::Stick { axis, half: 0 }, desktop(usage));
    }
    let left = axis(PAGE_SIMULATION, USAGE_BRAKE).or_else(|| desktop(spare?.0));
    put(Target::Trigger(4), left.or_else(|| button(9)));
    let right = axis(PAGE_SIMULATION, USAGE_ACCELERATOR).or_else(|| desktop(spare?.1));
    put(Target::Trigger(5), right.or_else(|| button(10)));
    if !hats.is_empty() {
        for (direction, number) in [
            (1, BUTTON_DPAD_UP),
            (2, BUTTON_DPAD_RIGHT),
            (4, BUTTON_DPAD_DOWN),
            (8, BUTTON_DPAD_LEFT),
        ] {
            let source = Source::Hat { hat: 0, direction };
            put(Target::Button(number), Some(source));
        }
    }
    layout
}

// ---------------------------------------------------------------------------
// Which pads the platform's own API hands out already
// ---------------------------------------------------------------------------

/// Seconds a device is given to turn up in GameController when that says it supports it. It lists a pad a
/// moment after HID does.
const PATIENCE: f32 = 2.0;

/// A HID pad, to be told from GameController's.
#[derive(Clone, Copy, Debug)]
pub struct HidSeen<'a> {
    pub name: &'a str,
    pub kind: u8,
    /// `GCController.supportsHIDDevice`.
    pub supported: bool,
    /// Seconds since it was first seen.
    pub age: f32,
}

/// For each HID pad, whether it is ours to read: GameController doesn't hand it out, so no pad counts twice.
///
/// A GCController doesn't say which device it stands for. So each one (`listed`: name and kind) takes one
/// supported device away: of its very name, else of a name like it, else of its kind, else any.
pub fn not_handed_out(seen: &[HidSeen<'_>], listed: &[(String, u8)]) -> Vec<bool> {
    let mut left: Vec<usize> = (0..seen.len()).filter(|&i| seen[i].supported).collect();
    let plain = |name: &str| name.trim().to_ascii_lowercase();
    let exact_name = |device: &HidSeen<'_>, pad: &(String, u8)| {
        let name = plain(device.name);
        !name.is_empty() && name == plain(&pad.0)
    };
    let same_name = |device: &HidSeen<'_>, pad: &(String, u8)| {
        let (a, b) = (plain(device.name), plain(&pad.0));
        !a.is_empty() && !b.is_empty() && (a.contains(&b) || b.contains(&a))
    };
    let same_kind = |device: &HidSeen<'_>, pad: &(String, u8)| {
        device.kind == pad.1 && !matches!(pad.1, GAMEPAD_KIND_UNKNOWN | GAMEPAD_KIND_OTHER)
    };
    let any = |_: &HidSeen<'_>, _: &(String, u8)| true;
    let mut open: Vec<&(String, u8)> = listed.iter().collect();
    let rules: [&dyn Fn(&HidSeen<'_>, &(String, u8)) -> bool; 4] =
        [&exact_name, &same_name, &same_kind, &any];
    for rule in rules {
        open.retain(|pad| {
            let taken = left.iter().position(|&i| rule(&seen[i], pad));
            taken.map(|at| left.remove(at)).is_none()
        });
    }
    (0..seen.len())
        .map(|i| !seen[i].supported || (left.contains(&i) && seen[i].age >= PATIENCE))
        .collect()
}

#[cfg(test)]
#[path = "pad_maps_hid_tests.rs"]
mod tests;
