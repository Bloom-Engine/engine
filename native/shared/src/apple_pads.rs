//! Pads 1..=3 on Apple platforms (local multiplayer), from GameController's
//! `GCController.controllers()`.
//!
//! Pad 0 is NOT touched here: each platform crate keeps polling it exactly as
//! before into the legacy single-pad state, so every existing id-less call
//! means what it did. This only fills `InputState::extra_pads` with the other
//! controllers, in the list's order, skipping the one the platform uses as
//! pad 0 (`Pad0Rule` says which that is).
//!
//! Numbering is the platforms' standard map (as tvOS reports pad 0): axes
//! 0/1 left stick (y down = +1), 2/3 right stick, 4/5 triggers; buttons A B X Y
//! = 0..3, LB RB = 4/5, Options/Menu = 6/7, L3/R3 = 8/9, d-pad 12..15. A Siri
//! Remote (tvOS, when it is not pad 0) reports its touch surface on axes 0/1,
//! its click as 0 and play/pause as 7, kind `GAMEPAD_KIND_REMOTE`.
//!
//! Resolved at run time through the ObjC runtime (no framework binding);
//! a no-op where GameController is absent.

use crate::input::{classify_gamepad, InputState, GAMEPAD_KIND_REMOTE, MAX_EXTRA_GAMEPADS};
use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject};

/// Which controller the platform crate reads as pad 0.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Pad0Rule {
    /// macOS, iOS: the first controller in the list, when it is an extended gamepad.
    FirstIfExtended,
    /// tvOS: the first extended gamepad anywhere in the list, else the first micro gamepad (the remote).
    FirstExtendedElseMicro,
}

static mut SLOT_IDS: [usize; MAX_EXTRA_GAMEPADS] = [0; MAX_EXTRA_GAMEPADS];
static mut SLOT_KINDS: [u8; MAX_EXTRA_GAMEPADS] = [0; MAX_EXTRA_GAMEPADS];

unsafe fn axis2(pad: *const AnyObject) -> (f32, f32) {
    if pad.is_null() {
        return (0.0, 0.0);
    }
    let x_axis: *const AnyObject = msg_send![pad, xAxis];
    let y_axis: *const AnyObject = msg_send![pad, yAxis];
    if x_axis.is_null() || y_axis.is_null() {
        return (0.0, 0.0);
    }
    let x: f32 = msg_send![x_axis, value];
    let y: f32 = msg_send![y_axis, value];
    (x, y)
}

unsafe fn value(input: *const AnyObject) -> f32 {
    if input.is_null() {
        return 0.0;
    }
    msg_send![input, value]
}

unsafe fn product_kind(controller: *const AnyObject) -> u8 {
    let category: *const AnyObject = msg_send![controller, productCategory];
    if category.is_null() {
        return classify_gamepad("");
    }
    let utf8: *const std::ffi::c_char = msg_send![category, UTF8String];
    if utf8.is_null() {
        return classify_gamepad("");
    }
    classify_gamepad(&std::ffi::CStr::from_ptr(utf8).to_string_lossy())
}

/// Poll every controller but pad 0 into `input.extra_pads`. Call once a
/// frame, before `begin_frame` (the edges are taken there).
pub fn poll_extra_pads(input: &mut InputState, rule: Pad0Rule) {
    unsafe {
        let Some(gc_cls) = AnyClass::get(c"GCController") else {
            return;
        };
        let controllers: Option<Retained<AnyObject>> = msg_send![gc_cls, controllers];
        let Some(controllers) = controllers else {
            return;
        };
        let count: usize = msg_send![&*controllers, count];
        let at = |i: usize| -> *const AnyObject { msg_send![&*controllers, objectAtIndex: i] };
        let ext = |c: *const AnyObject| -> *const AnyObject { msg_send![c, extendedGamepad] };
        let micro = |c: *const AnyObject| -> *const AnyObject { msg_send![c, microGamepad] };

        // the controller the platform's own poll already reads as pad 0
        let mut pad0: Option<usize> = None;
        match rule {
            Pad0Rule::FirstIfExtended => {
                if count > 0 && !ext(at(0)).is_null() {
                    pad0 = Some(0);
                }
            }
            Pad0Rule::FirstExtendedElseMicro => {
                pad0 = (0..count).find(|&i| !ext(at(i)).is_null());
                if pad0.is_none() {
                    pad0 = (0..count).find(|&i| !micro(at(i)).is_null());
                }
            }
        }
        let allow_micro = rule == Pad0Rule::FirstExtendedElseMicro;

        let mut slot = 0usize;
        for i in 0..count {
            if slot >= MAX_EXTRA_GAMEPADS {
                break;
            }
            if Some(i) == pad0 {
                continue;
            }
            let c = at(i);
            if c.is_null() {
                continue;
            }
            let e = ext(c);
            let m = if e.is_null() && allow_micro {
                micro(c)
            } else {
                std::ptr::null()
            };
            if e.is_null() && m.is_null() {
                continue;
            }
            let id = c as usize;
            if SLOT_IDS[slot] != id {
                SLOT_IDS[slot] = id;
                SLOT_KINDS[slot] = if e.is_null() {
                    GAMEPAD_KIND_REMOTE
                } else {
                    product_kind(c)
                };
            }
            let pad = &mut input.extra_pads[slot];
            pad.reset();
            pad.available = true;
            pad.kind = SLOT_KINDS[slot];
            if !e.is_null() {
                let (lx, ly) = axis2(msg_send![e, leftThumbstick]);
                let (rx, ry) = axis2(msg_send![e, rightThumbstick]);
                pad.set_axis(0, lx);
                pad.set_axis(1, -ly);
                pad.set_axis(2, rx);
                pad.set_axis(3, -ry);
                pad.set_axis(4, value(msg_send![e, leftTrigger]));
                pad.set_axis(5, value(msg_send![e, rightTrigger]));
                let b: [*const AnyObject; 10] = [
                    msg_send![e, buttonA],
                    msg_send![e, buttonB],
                    msg_send![e, buttonX],
                    msg_send![e, buttonY],
                    msg_send![e, leftShoulder],
                    msg_send![e, rightShoulder],
                    msg_send![e, buttonOptions],
                    msg_send![e, buttonMenu],
                    msg_send![e, leftThumbstickButton],
                    msg_send![e, rightThumbstickButton],
                ];
                for (k, btn) in b.iter().enumerate() {
                    if value(*btn) > 0.5 {
                        pad.set_button_down(k);
                    }
                }
                let (dx, dy) = axis2(msg_send![e, dpad]);
                if dy > 0.5 {
                    pad.set_button_down(12);
                }
                if dy < -0.5 {
                    pad.set_button_down(13);
                }
                if dx < -0.5 {
                    pad.set_button_down(14);
                }
                if dx > 0.5 {
                    pad.set_button_down(15);
                }
            } else {
                let (x, y) = axis2(msg_send![m, dpad]);
                pad.set_axis(0, x);
                pad.set_axis(1, -y);
                if value(msg_send![m, buttonA]) > 0.5 {
                    pad.set_button_down(0);
                }
                if value(msg_send![m, buttonX]) > 0.5 {
                    pad.set_button_down(7);
                }
            }
            slot += 1;
        }
        for s in slot..MAX_EXTRA_GAMEPADS {
            SLOT_IDS[s] = 0;
            input.extra_pads[s].disconnect();
        }
    }
}
