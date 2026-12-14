//! A hardware keyboard and a mouse on UIKit platforms (Mac Catalyst, iPads with a keyboard or a
//! trackpad, and later visionOS), from GameController's `GCKeyboard` and `GCMouse`.
//!
//! UIKit itself gives a touch for the primary click (the platform crates already read it as
//! mouse button 0) and nothing for keys unless a responder takes `pressesBegan`. Polling
//! GameController once a frame needs no responder and no block, as `apple_pads` does for pads:
//!
//! - keys: every key of `KEYS` (HID usage, as `GCKeyCode` is, to Bloom's key code, the same codes
//!   the macOS crate's `map_keycode` gives), with edges from the last frame's state;
//! - the mouse's secondary and middle buttons, as Bloom's buttons 1 and 2.
//!
//! The pointer's position without a click comes from the platform crate (a hover gesture on its
//! view). Not here yet: the wheel and the pointer's movement while it is locked (`GCMouseInput`'s
//! handlers need blocks).
//!
//! Resolved at run time through the ObjC runtime. GameController is loaded with `dlopen` once,
//! so it works whether or not the app links it; where it is absent this does nothing.

use crate::input::InputState;
use objc2::msg_send;
use objc2::runtime::{AnyClass, AnyObject, Bool};

/// HID usage (`GCKeyCode`) to Bloom's key code.
#[rustfmt::skip]
const KEYS: &[(isize, usize)] = &[
    // a..z: HID 4..29, Bloom 'A'..'Z'
    (4, 65), (5, 66), (6, 67), (7, 68), (8, 69), (9, 70), (10, 71), (11, 72), (12, 73),
    (13, 74), (14, 75), (15, 76), (16, 77), (17, 78), (18, 79), (19, 80), (20, 81), (21, 82),
    (22, 83), (23, 84), (24, 85), (25, 86), (26, 87), (27, 88), (28, 89), (29, 90),
    // 1..9, 0: HID 30..39
    (30, 49), (31, 50), (32, 51), (33, 52), (34, 53), (35, 54), (36, 55), (37, 56), (38, 57),
    (39, 48),
    (40, 265), // Return: Bloom's ENTER
    (41, 27),  // Escape
    (42, 8),   // Backspace
    (43, 9),   // Tab
    (44, 32),  // Space
    (45, 45),  // -
    (46, 61),  // =
    (47, 91),  // [
    (48, 93),  // ]
    (49, 92),  // backslash
    (51, 59),  // ;
    (52, 39),  // '
    (53, 96),  // `
    (54, 44),  // ,
    (55, 46),  // .
    (56, 47),  // /
    // F1..F12: HID 58..69, Bloom 112..123
    (58, 112), (59, 113), (60, 114), (61, 115), (62, 116), (63, 117), (64, 118), (65, 119),
    (66, 120), (67, 121), (68, 122), (69, 123),
    (79, 259), // Right
    (80, 258), // Left
    (81, 257), // Down
    (82, 256), // Up
    (224, 282), // Left Control
    (225, 280), // Left Shift
    (226, 284), // Left Option
    (227, 286), // Left Command
    (228, 283), // Right Control
    (229, 281), // Right Shift
    (230, 285), // Right Option
    (231, 287), // Right Command
];

static mut KEY_DOWN: [bool; KEYS.len()] = [false; KEYS.len()];
static mut BUTTON_DOWN: [bool; 2] = [false; 2];

fn load_game_controller() -> bool {
    static LOADED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LOADED.get_or_init(|| {
        extern "C" {
            fn dlopen(path: *const std::ffi::c_char, mode: i32) -> *mut std::ffi::c_void;
        }
        const RTLD_LAZY: i32 = 1;
        let path = c"/System/Library/Frameworks/GameController.framework/GameController";
        let opened = unsafe { !dlopen(path.as_ptr(), RTLD_LAZY).is_null() };
        opened || AnyClass::get(c"GCKeyboard").is_some()
    })
}

unsafe fn pressed(button: *const AnyObject) -> bool {
    if button.is_null() {
        return false;
    }
    let down: Bool = msg_send![button, isPressed];
    down.as_bool()
}

/// Poll the keyboard and the mouse's buttons into `input`. Call once a frame, before
/// `begin_frame` (the edges are taken there).
pub fn poll(input: &mut InputState) {
    if !load_game_controller() {
        return;
    }
    unsafe {
        poll_keyboard(input);
        poll_mouse(input);
    }
}

unsafe fn poll_keyboard(input: &mut InputState) {
    let Some(class) = AnyClass::get(c"GCKeyboard") else {
        return;
    };
    let keyboard: *const AnyObject = msg_send![class, coalescedKeyboard];
    let keys: *const AnyObject = if keyboard.is_null() {
        std::ptr::null()
    } else {
        msg_send![keyboard, keyboardInput]
    };
    let state = &mut *std::ptr::addr_of_mut!(KEY_DOWN);
    for (index, &(code, key)) in KEYS.iter().enumerate() {
        // No keyboard any more: every key it held comes up.
        let down = !keys.is_null() && {
            let button: *const AnyObject = msg_send![keys, buttonForKeyCode: code];
            pressed(button)
        };
        if down != state[index] {
            state[index] = down;
            if down {
                input.set_key_down(key);
            } else {
                input.set_key_up(key);
            }
        }
    }
}

unsafe fn poll_mouse(input: &mut InputState) {
    let Some(class) = AnyClass::get(c"GCMouse") else {
        return;
    };
    let mouse: *const AnyObject = msg_send![class, current];
    let buttons: *const AnyObject = if mouse.is_null() {
        std::ptr::null()
    } else {
        msg_send![mouse, mouseInput]
    };
    let state = &mut *std::ptr::addr_of_mut!(BUTTON_DOWN);
    for (index, bloom_button) in [1usize, 2].into_iter().enumerate() {
        let down = !buttons.is_null() && {
            let button: *const AnyObject = if bloom_button == 1 {
                msg_send![buttons, rightButton]
            } else {
                msg_send![buttons, middleButton]
            };
            pressed(button)
        };
        if down != state[index] {
            state[index] = down;
            if down {
                input.set_mouse_button_down(bloom_button);
            } else {
                input.set_mouse_button_up(bloom_button);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::KEYS;

    #[test]
    fn every_key_is_mapped_once_each_way() {
        for (i, (code, key)) in KEYS.iter().enumerate() {
            for (other_code, other_key) in &KEYS[i + 1..] {
                assert_ne!(code, other_code, "HID usage {code} twice");
                assert_ne!(key, other_key, "Bloom key {key} twice");
            }
        }
    }
}
