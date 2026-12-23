//! Every pad on Apple platforms, from GameController's
//! `GCController.controllers()`: raw values in, `InputState::set_pad` out.
//! The numbering, the axes and the buttons are docs/gamepads.md's; the mapping
//! and the pad numbers are `pad_maps`' (tested there, without a pad).
//!
//! Resolved at run time through the ObjC runtime (no framework binding);
//! a no-op where GameController is absent.

use crate::input::{classify_gamepad, InputState, PadFrame, MAX_GAMEPADS};
use crate::pad_extras::ExtrasFrame;
use crate::pad_hid_match::{model_named, Listed};
use crate::pad_maps::{
    apple_extended_frame, apple_remote_frame, AppleExtended, ApplePad, ApplePadNumbers,
};
use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, Bool, Sel};
use objc2::sel;
use std::time::Instant;

/// Which controller is pad 0 (docs/gamepads.md: the lowest free number, kept
/// until the pad disconnects).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Pad0Rule {
    /// macOS, iOS: the first full pad. Remotes are not read.
    FirstExtended,
    /// tvOS, visionOS: the first full pad, else the remote.
    FirstExtendedElseMicro,
}

static mut NUMBERS: ApplePadNumbers = ApplePadNumbers::new();
static mut LAST_POLL: Option<Instant> = None;
static mut KINDS: [u8; MAX_GAMEPADS] = [0; MAX_GAMEPADS];
static mut REMOTE_GATE: crate::accessibility::RemoteGate = crate::accessibility::RemoteGate::Free;

// GameController's `value`s are ObjC floats: read as f64 they come back as
// garbage.
pub(crate) unsafe fn axis2(pad: *const AnyObject) -> (f32, f32) {
    if pad.is_null() {
        return (0.0, 0.0);
    }
    (value(msg_send![pad, xAxis]), value(msg_send![pad, yAxis]))
}

/// An axis or a button; 0 for one the pad does not have.
unsafe fn value(input: *const AnyObject) -> f32 {
    if input.is_null() {
        return 0.0;
    }
    msg_send![input, value]
}

pub(crate) unsafe fn product_category(controller: *const AnyObject) -> String {
    text(msg_send![controller, productCategory])
}

unsafe fn product_kind(controller: *const AnyObject) -> u8 {
    classify_gamepad(&product_category(controller))
}

/// An NSString's text; "" for none.
pub(crate) unsafe fn text(string: *const AnyObject) -> String {
    if string.is_null() {
        return String::new();
    }
    let utf8: *const std::ffi::c_char = msg_send![string, UTF8String];
    if utf8.is_null() {
        return String::new();
    }
    std::ffi::CStr::from_ptr(utf8)
        .to_string_lossy()
        .into_owned()
}

unsafe fn extended(controller: *const AnyObject) -> *const AnyObject {
    msg_send![controller, extendedGamepad]
}

unsafe fn micro(controller: *const AnyObject) -> *const AnyObject {
    msg_send![controller, microGamepad]
}

/// The value of a button that only some pads or systems have; 0 without it.
unsafe fn optional(profile: *const AnyObject, button: Sel) -> f32 {
    let has: Bool = msg_send![profile, respondsToSelector: button];
    if !has.as_bool() {
        return 0.0;
    }
    let button: *const AnyObject = msg_send![profile, performSelector: button];
    value(button)
}

unsafe fn read_extended(e: *const AnyObject) -> AppleExtended {
    AppleExtended {
        left_thumbstick: axis2(msg_send![e, leftThumbstick]),
        right_thumbstick: axis2(msg_send![e, rightThumbstick]),
        dpad: axis2(msg_send![e, dpad]),
        left_trigger: value(msg_send![e, leftTrigger]),
        right_trigger: value(msg_send![e, rightTrigger]),
        button_a: value(msg_send![e, buttonA]),
        button_b: value(msg_send![e, buttonB]),
        button_x: value(msg_send![e, buttonX]),
        button_y: value(msg_send![e, buttonY]),
        left_shoulder: value(msg_send![e, leftShoulder]),
        right_shoulder: value(msg_send![e, rightShoulder]),
        button_options: value(msg_send![e, buttonOptions]),
        button_menu: value(msg_send![e, buttonMenu]),
        left_thumbstick_button: value(msg_send![e, leftThumbstickButton]),
        right_thumbstick_button: value(msg_send![e, rightThumbstickButton]),
        button_home: optional(e, sel!(buttonHome)),
        touchpad_button: optional(e, sel!(touchpadButton)),
    }
}

unsafe fn read_frame(pad: ApplePad, kind: u8) -> PadFrame {
    let controller = pad.id as *const AnyObject;
    if pad.extended {
        return apple_extended_frame(kind, &read_extended(extended(controller)));
    }
    let m = micro(controller);
    // While VoiceOver owns the remote (tvOS) its directions and Select are
    // VoiceOver's, until the remote is neutral again.
    let (dpad, select) = REMOTE_GATE.filter(
        crate::accessibility::owns_remote(),
        axis2(msg_send![m, dpad]),
        value(msg_send![m, buttonA]),
    );
    apple_remote_frame(dpad, select, value(msg_send![m, buttonX]))
}

/// Read every pad into `input`. Call once a frame, before `begin_frame` (the
/// edges are taken there).
pub fn poll_pads(input: &mut InputState, rule: Pad0Rule) {
    poll_pads_and(input, rule, |_| Vec::new());
}

/// A pad that GameController doesn't hand out, read by the platform crate.
pub struct OtherPad {
    /// Its own for as long as the pad is connected.
    pub id: u32,
    pub frame: PadFrame,
    pub extras: ExtrasFrame,
}

/// `poll_pads` with pads of another source, which share the numbers. `others` gets the name and the kind of
/// each full pad GameController lists. Returns each other pad's id and the number it has this frame (for its
/// rumble and other outputs, `InputState::pad_rumble_mut` and `pad_extras`).
pub fn poll_pads_and(
    input: &mut InputState,
    rule: Pad0Rule,
    others: impl FnOnce(&[(String, u8)]) -> Vec<OtherPad>,
) -> Vec<(u32, usize)> {
    // A game thread has no pool of its own, and GameController's getters may leave objects to one.
    objc2::rc::autoreleasepool(|_| unsafe {
        let now = Instant::now();
        let dt = LAST_POLL.map_or(0.0, |last| now.duration_since(last).as_secs_f32());
        LAST_POLL = Some(now);
        let controllers: Option<Retained<AnyObject>> = match AnyClass::get(c"GCController") {
            Some(gc_cls) => msg_send![gc_cls, controllers],
            None => None,
        };
        let count: usize = match &controllers {
            Some(controllers) => msg_send![&**controllers, count],
            None => 0,
        };
        let mut connected: Vec<ApplePad> = Vec::new();
        let mut listed: Vec<(String, u8)> = Vec::new();
        // The PlayStation pads among them, for a rumble that has to go over HID.
        let mut sony: Vec<Listed<usize>> = Vec::new();
        for i in 0..count {
            let Some(controllers) = &controllers else {
                break;
            };
            let c: *const AnyObject = msg_send![&**controllers, objectAtIndex: i];
            if c.is_null() {
                continue;
            }
            // A full pad has the remote's profile too, so this one is asked first.
            let is_extended = !extended(c).is_null();
            if is_extended {
                let name = text(msg_send![c, vendorName]);
                let category = product_category(c);
                let kind = classify_gamepad(&category);
                if let Some(model) = model_named(&category) {
                    sony.push(Listed {
                        id: c as usize,
                        model,
                        name: name.clone(),
                    });
                }
                listed.push((name, kind));
            }
            if is_extended || (rule == Pad0Rule::FirstExtendedElseMicro && !micro(c).is_null()) {
                connected.push(ApplePad {
                    id: c as usize,
                    extended: is_extended,
                });
            }
        }

        // A controller's id is its address, which is even; another pad's is odd.
        let others = others(&listed);
        let id_of = |other: &OtherPad| other.id as usize * 2 + 1;
        connected.extend(others.iter().map(|other| ApplePad {
            id: id_of(other),
            extended: true,
        }));

        // GameController's pads by number, for their rumble (apple_pad_haptics.rs).
        let mut gc_pads: Vec<(usize, usize)> = Vec::new();
        let mut numbered = Vec::new();
        NUMBERS.report(input, &connected, |number, pad, new| {
            if let Some(other) = others.iter().find(|other| id_of(other) == pad.id) {
                numbered.push((other.id, number));
                return other.frame;
            }
            if new {
                KINDS[number] = product_kind(pad.id as *const AnyObject);
            }
            gc_pads.push((number, pad.id));
            read_frame(pad, KINDS[number])
        });
        crate::apple_pad_haptics::frame(input, &gc_pads, sony);
        let gc_pads: Vec<(usize, usize, u8)> = gc_pads
            .iter()
            .map(|&(number, controller)| (number, controller, KINDS[number]))
            .collect();
        crate::apple_pad_extras::frame(input, &gc_pads, dt);
        for &(id, number) in &numbered {
            if let Some(other) = others.iter().find(|other| other.id == id) {
                input.pad_extras[number].report(&other.extras, dt);
            }
        }
        numbered
    })
}
