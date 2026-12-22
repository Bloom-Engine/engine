//! Input FFI surface for web: keyboard/mouse/gamepad/touch getters plus
//! the injection entry points the JS glue calls from DOM event
//! listeners. Split from lib.rs (2000-line file policy).

use crate::engine;
use bloom_shared::pad_extras::{index, TriggerEffect};
use bloom_shared::pad_maps::{web_frame, web_pad_kind, WebPads};
use std::cell::RefCell;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

// ============================================================
// Input - Keyboard
// ============================================================

#[wasm_bindgen]
pub fn bloom_is_key_pressed(key: f64) -> f64 {
    if engine().input.is_key_pressed(key as usize) {
        1.0
    } else {
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_is_key_repeated(key: f64) -> f64 {
    if engine().input.is_key_repeated(key as usize) {
        1.0
    } else {
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_is_key_down(key: f64) -> f64 {
    if engine().input.is_key_down(key as usize) {
        1.0
    } else {
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_is_key_released(key: f64) -> f64 {
    if engine().input.is_key_released(key as usize) {
        1.0
    } else {
        0.0
    }
}

// ============================================================
// Input - Mouse
// ============================================================

#[wasm_bindgen]
pub fn bloom_get_mouse_x() -> f64 {
    engine().input.mouse_x
}

#[wasm_bindgen]
pub fn bloom_get_mouse_y() -> f64 {
    engine().input.mouse_y
}

#[wasm_bindgen]
pub fn bloom_is_mouse_button_pressed(btn: f64) -> f64 {
    if engine().input.is_mouse_button_pressed(btn as usize) {
        1.0
    } else {
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_is_mouse_button_down(btn: f64) -> f64 {
    if engine().input.is_mouse_button_down(btn as usize) {
        1.0
    } else {
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_is_mouse_button_released(btn: f64) -> f64 {
    if engine().input.is_mouse_button_released(btn as usize) {
        1.0
    } else {
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_get_mouse_delta_x() -> f64 {
    engine().input.mouse_delta_x
}

#[wasm_bindgen]
pub fn bloom_get_mouse_delta_y() -> f64 {
    engine().input.mouse_delta_y
}

// Accumulated scroll wheel delta since the last call. Reading consumes the
// value. Used by the editor's orbit camera and any scrollable UI panel.
#[wasm_bindgen]
pub fn bloom_get_mouse_wheel() -> f64 {
    engine().input.consume_mouse_wheel()
}

#[wasm_bindgen]
pub fn bloom_get_char_pressed() -> f64 {
    engine().input.pop_char() as f64
}

// Model bounds accessors. Return the axis-aligned bounding box of a loaded
// model in model-local coordinates.
#[wasm_bindgen]
pub fn bloom_get_model_bounds_min_x(model_handle: f64) -> f64 {
    engine().models.get_bounds(model_handle).0[0] as f64
}
#[wasm_bindgen]
pub fn bloom_get_model_bounds_min_y(model_handle: f64) -> f64 {
    engine().models.get_bounds(model_handle).0[1] as f64
}
#[wasm_bindgen]
pub fn bloom_get_model_bounds_min_z(model_handle: f64) -> f64 {
    engine().models.get_bounds(model_handle).0[2] as f64
}
#[wasm_bindgen]
pub fn bloom_get_model_bounds_max_x(model_handle: f64) -> f64 {
    engine().models.get_bounds(model_handle).1[0] as f64
}
#[wasm_bindgen]
pub fn bloom_get_model_bounds_max_y(model_handle: f64) -> f64 {
    engine().models.get_bounds(model_handle).1[1] as f64
}
#[wasm_bindgen]
pub fn bloom_get_model_bounds_max_z(model_handle: f64) -> f64 {
    engine().models.get_bounds(model_handle).1[2] as f64
}

// ============================================================
// Input - Gamepad
// ============================================================

// EN-063 — arity MUST match the manifest (and the shared macro): these
// carried a leading `gamepad` param the manifest never declared, so the
// game's single argument landed in it and the real one arrived undefined
// -> NaN -> `as usize` = 0. Every axis read axis 0 and every button read
// button 0 — silently, on the platform with no debugger. This is verbatim
// the argument-shift class ffi_core/mod.rs says the shared macro exists to
// prevent; the web crate hand-mirrors it and drifted.
#[wasm_bindgen]
pub fn bloom_get_gamepad_kind() -> f64 {
    let input = &engine().input;
    if input.is_gamepad_available() {
        input.gamepad_kind as f64
    } else {
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_is_gamepad_available() -> f64 {
    if engine().input.is_gamepad_available() {
        1.0
    } else {
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_get_gamepad_axis(axis: f64) -> f64 {
    engine().input.get_gamepad_axis(axis as usize) as f64
}

#[wasm_bindgen]
pub fn bloom_is_gamepad_button_pressed(button: f64) -> f64 {
    if engine().input.is_gamepad_button_pressed(button as usize) {
        1.0
    } else {
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_is_gamepad_button_down(button: f64) -> f64 {
    if engine().input.is_gamepad_button_down(button as usize) {
        1.0
    } else {
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_is_gamepad_button_released(button: f64) -> f64 {
    if engine().input.is_gamepad_button_released(button as usize) {
        1.0
    } else {
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_get_gamepad_axis_count() -> f64 {
    engine().input.get_gamepad_axis_count() as f64
}

// Pad extras (pad_extras.rs). The Gamepad API has none of them, so a real pad has no features here and
// requests do nothing; injected motion and touches read as on every platform.

#[wasm_bindgen]
pub fn bloom_get_gamepad_features(pad: f64) -> f64 {
    engine().input.pad_extras_at(index(pad)).features() as f64
}

#[wasm_bindgen]
pub fn bloom_set_gamepad_light(pad: f64, r: f64, g: f64, b: f64) {
    if let Some(extras) = engine().input.pad_extras.get_mut(index(pad)) {
        extras.set_light(r, g, b);
    }
}

#[wasm_bindgen]
pub fn bloom_set_gamepad_player_lights(pad: f64, player: f64) {
    if let Some(extras) = engine().input.pad_extras.get_mut(index(pad)) {
        extras.set_player_lights(player);
    }
}

#[wasm_bindgen]
pub fn bloom_set_gamepad_trigger_effect(
    pad: f64,
    trigger: f64,
    mode: f64,
    start: f64,
    strength: f64,
    end: f64,
    frequency: f64,
) {
    let effect = TriggerEffect::new(mode, start, strength, end, frequency);
    if let Some(extras) = engine().input.pad_extras.get_mut(index(pad)) {
        extras.set_trigger_effect(index(trigger), effect);
    }
}

#[wasm_bindgen]
pub fn bloom_set_gamepad_motion_enabled(pad: f64, on: f64) {
    if let Some(extras) = engine().input.pad_extras.get_mut(index(pad)) {
        extras.set_motion_enabled(on != 0.0);
    }
}

#[wasm_bindgen]
pub fn bloom_get_gamepad_gyro(pad: f64, axis: f64) -> f64 {
    engine().input.pad_extras_at(index(pad)).gyro(index(axis)) as f64
}

#[wasm_bindgen]
pub fn bloom_get_gamepad_accel(pad: f64, axis: f64) -> f64 {
    engine().input.pad_extras_at(index(pad)).accel(index(axis)) as f64
}

#[wasm_bindgen]
pub fn bloom_get_gamepad_tilt(pad: f64, axis: f64) -> f64 {
    engine().input.pad_extras_at(index(pad)).tilt(index(axis)) as f64
}

#[wasm_bindgen]
pub fn bloom_get_gamepad_touch_count(pad: f64) -> f64 {
    engine().input.pad_extras_at(index(pad)).touch_count() as f64
}

#[wasm_bindgen]
pub fn bloom_get_gamepad_touch(pad: f64, finger: f64, part: f64) -> f64 {
    engine()
        .input
        .pad_extras_at(index(pad))
        .touch(index(finger), index(part)) as f64
}

#[wasm_bindgen]
pub fn bloom_inject_gamepad_motion(pad: f64, gx: f64, gy: f64, gz: f64, ax: f64, ay: f64, az: f64) {
    if let Some(extras) = engine().input.pad_extras.get_mut(index(pad)) {
        let (gyro, accel) = ([gx, gy, gz], [ax, ay, az]);
        extras.inject_motion(gyro.map(|v| v as f32), accel.map(|v| v as f32));
    }
}

#[wasm_bindgen]
pub fn bloom_inject_gamepad_touch(pad: f64, finger: f64, x: f64, y: f64, active: f64) {
    if let Some(extras) = engine().input.pad_extras.get_mut(index(pad)) {
        extras.inject_touch(index(finger), x, y, active != 0.0);
    }
}

// ============================================================
// Input - Touch
// ============================================================

// EN-063 — take the slot index, like the manifest and the shared macro.
// Hardcoding slot 0 meant every finger reported the FIRST finger's
// coordinates while `is_touch_active(i)` honoured the index: on a phone
// both thumbsticks tracked one thumb.
#[wasm_bindgen]
pub fn bloom_get_touch_x(index: f64) -> f64 {
    engine().input.get_touch_x(index as usize)
}

#[wasm_bindgen]
pub fn bloom_get_touch_y(index: f64) -> f64 {
    engine().input.get_touch_y(index as usize)
}

#[wasm_bindgen]
pub fn bloom_get_touch_count() -> f64 {
    engine().input.get_touch_count() as f64
}

#[wasm_bindgen]
pub fn bloom_is_touch_active(index: f64) -> f64 {
    if engine().input.is_touch_active(index as usize) {
        1.0
    } else {
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_get_max_touch_points() -> f64 {
    engine().input.max_touch_points() as f64
}

// ============================================================
// Input injection (called from JS event listeners)
// ============================================================

// Injection goes through inject_key_* (staged, applied at the top of
// begin_frame), NOT set_key_* (which writes keys_down directly). A direct
// write made outside the poll phase is folded into `prev` before the edge
// is computed, so `isKeyPressed` never fires — the exact bug input.rs's
// pending_key_down staging was added to cure. Mirrors the shared macro.
#[wasm_bindgen]
pub fn bloom_inject_key_down(key: f64) {
    engine().input.inject_key_down(key as usize);
}

#[wasm_bindgen]
pub fn bloom_inject_key_up(key: f64) {
    engine().input.inject_key_up(key as usize);
}

// EN-063: mouse / touch / wheel / char injection. DOM event handlers run in
// their own tasks, which on a single-threaded wasm host always land BETWEEN
// frames — i.e. before the next begin_frame(), exactly where a native
// message pump writes. So the immediate setters are correct here (edges are
// computed at begin_frame from prev-frame state); only same-gap taps need
// care, which the JS glue handles by deferring the matching -up one frame.

#[wasm_bindgen]
pub fn bloom_inject_mouse_move(x: f64, y: f64) {
    engine().input.set_mouse_position(x, y);
}

/// Relative movement (pointer-lock `movementX/Y`). Feeds the raw-delta
/// accumulator that `begin_frame` prefers while the cursor is disabled —
/// the camera-orbit path.
#[wasm_bindgen]
pub fn bloom_inject_mouse_delta(dx: f64, dy: f64) {
    engine().input.accumulate_mouse_delta(dx, dy);
}

#[wasm_bindgen]
pub fn bloom_inject_mouse_button_down(button: f64) {
    engine().input.set_mouse_button_down(button as usize);
}

#[wasm_bindgen]
pub fn bloom_inject_mouse_button_up(button: f64) {
    engine().input.set_mouse_button_up(button as usize);
}

#[wasm_bindgen]
pub fn bloom_inject_mouse_wheel(dy: f64) {
    engine().input.accumulate_mouse_wheel(dy);
}

#[wasm_bindgen]
pub fn bloom_inject_touch(index: f64, x: f64, y: f64, active: f64) {
    engine()
        .input
        .set_touch(index as usize, x, y, active != 0.0);
}

/// Deferred release: keeps the slot active for the current frame and clears
/// it at end_frame, so a touch that begins and ends inside one frame is
/// still seen by the game.
#[wasm_bindgen]
pub fn bloom_inject_touch_release(index: f64, x: f64, y: f64) {
    engine().input.release_touch(index as usize, x, y);
}

#[wasm_bindgen]
pub fn bloom_inject_char(codepoint: f64) {
    engine().input.push_char(codepoint as u32);
}

#[wasm_bindgen]
pub fn bloom_inject_gamepad_axis(axis: f64, value: f64) {
    engine().input.set_gamepad_axis(axis as usize, value as f32);
}

#[wasm_bindgen]
pub fn bloom_inject_gamepad_button_down(button: f64) {
    engine().input.set_gamepad_button_down(button as usize);
}

#[wasm_bindgen]
pub fn bloom_inject_gamepad_button_up(button: f64) {
    engine().input.set_gamepad_button_up(button as usize);
}

/// EN-031 â€” gamepad rumble. The Gamepad API exposes vibrationActuator, but
/// only behind a user-gesture requirement and with patchy support, so the web
/// port records the request (keeping the symbol and the state consistent with
/// native) without driving a motor. Wire `playEffect` here when the browser
/// story settles.
#[wasm_bindgen]
pub fn bloom_gamepad_rumble(low: f64, high: f64, seconds: f64) {
    let inp = &mut engine().input;
    inp.rumble = [
        (low as f32).clamp(0.0, 1.0),
        (high as f32).clamp(0.0, 1.0),
        (seconds as f32).clamp(0.0, 10.0),
    ];
}

thread_local! {
    static PADS: RefCell<WebPads> = const { RefCell::new(WebPads::new()) };
}

/// From the page's `gamepaddisconnected` event (bloom_glue.js).
#[wasm_bindgen]
pub fn bloom_web_pad_disconnected(index: f64) {
    PADS.with(|pads| pads.borrow_mut().disconnected(index as u32));
}

/// Reads the browser's pads, before `begin_frame`. Only those with the
/// "standard" mapping: the others' buttons have no known place. The browser
/// lists none until the player has pressed a button, and refuses with an
/// exception where a frame's permissions policy forbids gamepads.
pub(crate) fn poll_pads() {
    let Some(window) = web_sys::window() else {
        return;
    };
    let mut frames = Vec::new();
    if let Ok(list) = window.navigator().get_gamepads() {
        for entry in list.iter() {
            if entry.is_null() || entry.is_undefined() {
                continue;
            }
            let pad: web_sys::Gamepad = entry.unchecked_into();
            if !pad.connected() || pad.mapping() != web_sys::GamepadMappingType::Standard {
                continue;
            }
            let mut buttons = Vec::new();
            for button in pad.buttons().iter() {
                let button: web_sys::GamepadButton = button.unchecked_into();
                buttons.push((button.pressed(), button.value() as f32));
            }
            let mut axes = Vec::new();
            for axis in pad.axes().iter() {
                axes.push(axis.as_f64().unwrap_or(0.0) as f32);
            }
            let frame = web_frame(web_pad_kind(&pad.id()), &buttons, &axes);
            frames.push((pad.index(), frame));
        }
    }
    PADS.with(|pads| pads.borrow_mut().report(&mut engine().input, &frames));
}

// Several pads: pad 0 is the id-less state above.
#[wasm_bindgen]
pub fn bloom_get_gamepad_count() -> f64 {
    engine().input.gamepad_count() as f64
}
#[wasm_bindgen]
pub fn bloom_is_gamepad_available_at(pad: f64) -> f64 {
    engine().input.is_gamepad_available_at(pad as usize) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_get_gamepad_kind_at(pad: f64) -> f64 {
    engine().input.gamepad_kind_at(pad as usize) as f64
}
#[wasm_bindgen]
pub fn bloom_get_gamepad_axis_at(pad: f64, axis: f64) -> f64 {
    engine().input.gamepad_axis_at(pad as usize, axis as usize) as f64
}
#[wasm_bindgen]
pub fn bloom_is_gamepad_button_down_at(pad: f64, button: f64) -> f64 {
    engine()
        .input
        .gamepad_button_down_at(pad as usize, button as usize) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_is_gamepad_button_pressed_at(pad: f64, button: f64) -> f64 {
    engine()
        .input
        .gamepad_button_pressed_at(pad as usize, button as usize) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_is_gamepad_button_released_at(pad: f64, button: f64) -> f64 {
    engine()
        .input
        .gamepad_button_released_at(pad as usize, button as usize) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_gamepad_rumble_at(pad: f64, low: f64, high: f64, seconds: f64) {
    if pad as usize == 0 {
        bloom_gamepad_rumble(low, high, seconds);
    }
}

// Mirrors the shared macro (ffi_core/input.rs).
#[wasm_bindgen]
pub fn bloom_set_gamepad_deadzone(dz: f64) {
    engine().input.gamepad_deadzone = (dz as f32).clamp(0.0, 0.95);
}
#[wasm_bindgen]
pub fn bloom_gamepad_connected_at(pad: f64) -> f64 {
    engine().input.gamepad_connected_at(pad as usize) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_gamepad_disconnected_at(pad: f64) -> f64 {
    engine().input.gamepad_disconnected_at(pad as usize) as u8 as f64
}

// DOM callbacks run before flushInput stretches same-frame taps for polling.
#[wasm_bindgen]
pub fn bloom_web_transition(code: usize, state: u8, x: f64, y: f64) {
    use bloom_shared::input_events::{Event, Phase, MOUSE};
    let i = &mut engine().input;
    if code >= 512 {
        i.pointer(
            MOUSE + code - 512,
            if state == 0 { Phase::Up } else { Phase::Down },
            x,
            y,
        );
    } else {
        i.events.push(if state == 2 {
            Event::Repeat(code)
        } else {
            Event::Key(code, state != 0)
        });
    }
}
#[wasm_bindgen]
pub fn bloom_web_polled(code: usize, down: u8) {
    engine().input.polled_only(|i| match (code, down != 0) {
        (0..512, true) => i.inject_key_down(code),
        (0..512, false) => i.inject_key_up(code),
        (_, true) => i.set_mouse_button_down(code - 512),
        (_, false) => i.set_mouse_button_up(code - 512),
    });
}
#[wasm_bindgen]
pub fn bloom_web_cancel(slot: i32, x: f64, y: f64) {
    if slot < 0 {
        engine()
            .input
            .events
            .push(bloom_shared::input_events::Event::FocusLost);
    } else {
        engine().input.cancel_touch(slot as usize, x, y, true);
    }
}

#[wasm_bindgen]
pub fn bloom_web_wheel(x: f64, y: f64, delta: f64) {
    engine().input.wheel_at(x, y, delta);
}
