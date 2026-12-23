//! Gamepads. The Activity gets the key and motion events and passes on those of
//! pads (`docs/android/BloomGamepads.kt` is the reference for that side); they
//! are queued here and applied by the game thread before each frame. The
//! mapping is `bloom_shared::pad_maps`'s. Rumble, lights and motion
//! (`bloom_shared::android_pad_extras`) go through the same Activity, which asks for each pad's
//! output on a thread of its own.

use bloom_shared::android_pad_extras::AndroidExtras;
use bloom_shared::input::InputState;
use bloom_shared::input_events::EventQueue;
use bloom_shared::pad_maps::{android_takes_key, AndroidAxes, AndroidPadEvent, AndroidPads};
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

/// From the UI thread, in order.
static EVENTS: LazyLock<Mutex<EventQueue<AndroidPadEvent>>> = LazyLock::new(Default::default);
static PADS: Mutex<AndroidPads> = Mutex::new(AndroidPads::new());
static EXTRAS: Mutex<AndroidExtras> = Mutex::new(AndroidExtras::new());

fn queue(event: AndroidPadEvent) {
    if let Ok(mut events) = EVENTS.lock() {
        events.push(event);
    }
}

/// Game thread, before `begin_frame`.
pub fn poll(input: &mut InputState) {
    if let (Ok(mut events), Ok(mut pads)) = (EVENTS.lock(), PADS.lock()) {
        let records = input.events.receive(&mut *events);
        pads.poll_events(input, records);
        let now = Instant::now();
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        let last = LAST.lock().ok().and_then(|mut last| last.replace(now));
        let dt = last.map_or(0.0, |last| now.duration_since(last).as_secs_f32());
        if let Ok(mut extras) = EXTRAS.lock() {
            extras.poll(input, &pads.ids(), dt);
        }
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
    if let Ok(mut extras) = EXTRAS.lock() {
        extras.lost(id);
    }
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

/// `nativeOnPadFeatures(deviceId: Int, features: Int)`: what the Activity can drive of the pad's extras,
/// `FEATURE_*` bits of `bloom_shared::pad_extras`. After `nativeOnPadConnected`; may be called again.
#[no_mangle]
pub extern "C" fn Java_com_bloomengine_game_BloomGameBridge_nativeOnPadFeatures(
    _env: *mut c_void,
    _class: *mut c_void,
    id: i32,
    features: i32,
) {
    if let Ok(mut extras) = EXTRAS.lock() {
        extras.features(id, features as u32);
    }
}

/// `nativeOnPadMotion(deviceId: Int, gyroX, gyroY, gyroZ, accelX, accelY, accelZ: Float)`: rad/s and m/s2, as
/// the pad's `SensorManager` gives them.
#[no_mangle]
pub extern "C" fn Java_com_bloomengine_game_BloomGameBridge_nativeOnPadMotion(
    _env: *mut c_void,
    _class: *mut c_void,
    id: i32,
    gyro_x: f32,
    gyro_y: f32,
    gyro_z: f32,
    accel_x: f32,
    accel_y: f32,
    accel_z: f32,
) {
    if let Ok(mut extras) = EXTRAS.lock() {
        let gyro = [gyro_x, gyro_y, gyro_z];
        extras.motion(id, gyro, [accel_x, accel_y, accel_z]);
    }
}

/// `nativePadOutput(deviceId: Int): Long`: what the pad shall play and show now; the bits are those of
/// `bloom_shared::android_pad_extras::pack`.
#[no_mangle]
pub extern "C" fn Java_com_bloomengine_game_BloomGameBridge_nativePadOutput(
    _env: *mut c_void,
    _class: *mut c_void,
    id: i32,
) -> i64 {
    EXTRAS.lock().map_or(0, |extras| extras.output(id))
}
