//! Gamepads. The Activity gets the key and motion events and passes on those of
//! pads (`docs/android/BloomGamepads.kt` is the reference for that side); they
//! are queued here and applied by the game thread before each frame. The
//! mapping is `bloom_shared::pad_maps`'s.

use bloom_shared::input::InputState;
use bloom_shared::pad_maps::{android_takes_key, AndroidAxes, AndroidPadEvent, AndroidPads};
use std::ffi::c_void;
use std::sync::Mutex;

/// From the UI thread, in order.
static EVENTS: Mutex<Vec<AndroidPadEvent>> = Mutex::new(Vec::new());
static PADS: Mutex<AndroidPads> = Mutex::new(AndroidPads::new());

fn queue(event: AndroidPadEvent) {
    if let Ok(mut events) = EVENTS.lock() {
        events.push(event);
    }
}

/// Game thread, before `begin_frame`.
pub fn poll(input: &mut InputState) {
    let events = EVENTS
        .lock()
        .map(|mut events| std::mem::take(&mut *events))
        .unwrap_or_default();
    if let Ok(mut pads) = PADS.lock() {
        for event in events {
            pads.event(event);
        }
        pads.report(input);
    }
}

/// `nativeOnPadConnected(deviceId: Int, vendorId: Int, triggerAxes: Boolean)`.
/// May be called again for a pad already known.
#[no_mangle]
pub extern "C" fn Java_com_bloomengine_game_BloomGameBridge_nativeOnPadConnected(
    _env: *mut c_void,
    _class: *mut c_void,
    id: i32,
    vendor: i32,
    trigger_axes: u8,
) {
    queue(AndroidPadEvent::Connected {
        id,
        vendor,
        trigger_axes: trigger_axes != 0,
    });
}

/// `nativeOnPadLost(deviceId: Int)`.
#[no_mangle]
pub extern "C" fn Java_com_bloomengine_game_BloomGameBridge_nativeOnPadLost(
    _env: *mut c_void,
    _class: *mut c_void,
    id: i32,
) {
    queue(AndroidPadEvent::Lost { id });
}

/// `nativeOnPadKey(deviceId: Int, keyCode: Int, down: Boolean): Boolean`: true
/// when the engine takes the key, and the Activity must not pass it on.
#[no_mangle]
pub extern "C" fn Java_com_bloomengine_game_BloomGameBridge_nativeOnPadKey(
    _env: *mut c_void,
    _class: *mut c_void,
    id: i32,
    key: i32,
    down: u8,
) -> u8 {
    if !android_takes_key(key) {
        return 0;
    }
    queue(AndroidPadEvent::Key {
        id,
        key,
        down: down != 0,
    });
    1
}

/// `nativeOnPadAxes(deviceId: Int, x, y, z, rz, hatX, hatY, lTrigger, rTrigger,
/// brake, gas: Float)`.
#[no_mangle]
pub extern "C" fn Java_com_bloomengine_game_BloomGameBridge_nativeOnPadAxes(
    _env: *mut c_void,
    _class: *mut c_void,
    id: i32,
    x: f32,
    y: f32,
    z: f32,
    rz: f32,
    hat_x: f32,
    hat_y: f32,
    ltrigger: f32,
    rtrigger: f32,
    brake: f32,
    gas: f32,
) {
    let axes = AndroidAxes {
        x,
        y,
        z,
        rz,
        hat_x,
        hat_y,
        ltrigger,
        rtrigger,
        brake,
        gas,
    };
    queue(AndroidPadEvent::Axes { id, axes });
}

/// `nativeOnPadsReleased()`: the app lost the focus.
#[no_mangle]
pub extern "C" fn Java_com_bloomengine_game_BloomGameBridge_nativeOnPadsReleased(
    _env: *mut c_void,
    _class: *mut c_void,
) {
    queue(AndroidPadEvent::ReleaseAll);
}
