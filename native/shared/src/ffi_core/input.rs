//! Keyboard, mouse, touch, and gamepad state (single-pad InputState model).
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_input {
    () => {
        // bloom_is_key_pressed  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_is_key_pressed(key: f64) -> f64 {
            $crate::ffi::guard("bloom_is_key_pressed", move || {
                if engine().input.is_key_pressed(key as usize) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_is_key_down  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_is_key_down(key: f64) -> f64 {
            $crate::ffi::guard("bloom_is_key_down", move || {
                if engine().input.is_key_down(key as usize) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_is_key_released  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_is_key_released(key: f64) -> f64 {
            $crate::ffi::guard("bloom_is_key_released", move || {
                if engine().input.is_key_released(key as usize) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_is_key_repeated — OS auto-repeat as its own edge. isKeyPressed
        // stays initial-press-only (a held jump key must not machine-gun);
        // caret navigation in text fields is the consumer.
        #[no_mangle]
        pub extern "C" fn bloom_is_key_repeated(key: f64) -> f64 {
            $crate::ffi::guard("bloom_is_key_repeated", move || {
                if engine().input.is_key_repeated(key as usize) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_get_mouse_x  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_mouse_x() -> f64 {
            $crate::ffi::guard("bloom_get_mouse_x", move || engine().input.mouse_x)
        }

        // bloom_get_mouse_y  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_mouse_y() -> f64 {
            $crate::ffi::guard("bloom_get_mouse_y", move || engine().input.mouse_y)
        }

        // bloom_is_mouse_button_pressed  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_is_mouse_button_pressed(btn: f64) -> f64 {
            $crate::ffi::guard("bloom_is_mouse_button_pressed", move || {
                if engine().input.is_mouse_button_pressed(btn as usize) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_is_mouse_button_down  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_is_mouse_button_down(btn: f64) -> f64 {
            $crate::ffi::guard("bloom_is_mouse_button_down", move || {
                if engine().input.is_mouse_button_down(btn as usize) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_is_mouse_button_released  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_is_mouse_button_released(btn: f64) -> f64 {
            $crate::ffi::guard("bloom_is_mouse_button_released", move || {
                if engine().input.is_mouse_button_released(btn as usize) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_get_crown_rotation  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_crown_rotation() -> f64 {
            $crate::ffi::guard("bloom_get_crown_rotation", move || {
                engine().input.consume_crown_rotation()
            })
        }

        // bloom_is_gamepad_available  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_is_gamepad_available() -> f64 {
            $crate::ffi::guard("bloom_is_gamepad_available", move || {
                if engine().input.is_gamepad_available() {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_get_gamepad_kind — the connected pad's family, for button
        // glyphs: 0 unknown, 1 Xbox, 2 PlayStation, 3 Nintendo, 4 other.
        #[no_mangle]
        pub extern "C" fn bloom_get_gamepad_kind() -> f64 {
            $crate::ffi::guard("bloom_get_gamepad_kind", move || {
                let input = &engine().input;
                if input.is_gamepad_available() {
                    input.gamepad_kind as f64
                } else {
                    0.0
                }
            })
        }

        // bloom_get_gamepad_axis  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_gamepad_axis(axis: f64) -> f64 {
            $crate::ffi::guard("bloom_get_gamepad_axis", move || {
                engine().input.get_gamepad_axis(axis as usize) as f64
            })
        }

        // bloom_gamepad_rumble  [EN-031]
        // low/high motor 0..1, duration in seconds. The platform's input poll
        // consumes this and drives its own vibration API; on platforms with no
        // vibration it is simply ignored (the state is written, nobody reads
        // it) — which is why the symbol exists everywhere and the behaviour
        // does not have to.
        #[no_mangle]
        pub extern "C" fn bloom_gamepad_rumble(low: f64, high: f64, seconds: f64) {
            $crate::ffi::guard("bloom_gamepad_rumble", move || {
                let inp = &mut engine().input;
                inp.rumble = [
                    (low as f32).clamp(0.0, 1.0),
                    (high as f32).clamp(0.0, 1.0),
                    (seconds as f32).clamp(0.0, 10.0),
                ];
            })
        }

        // bloom_is_gamepad_button_pressed  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_is_gamepad_button_pressed(btn: f64) -> f64 {
            $crate::ffi::guard("bloom_is_gamepad_button_pressed", move || {
                if engine().input.is_gamepad_button_pressed(btn as usize) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_is_gamepad_button_down  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_is_gamepad_button_down(btn: f64) -> f64 {
            $crate::ffi::guard("bloom_is_gamepad_button_down", move || {
                if engine().input.is_gamepad_button_down(btn as usize) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_is_gamepad_button_released  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_is_gamepad_button_released(btn: f64) -> f64 {
            $crate::ffi::guard("bloom_is_gamepad_button_released", move || {
                if engine().input.is_gamepad_button_released(btn as usize) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // ---- several pads (local multiplayer). Pad 0 is the id-less state
        // above (the calls below with pad 0 return exactly what those do);
        // pads 1..=3 are filled where the platform polls more than one
        // controller (macOS, iOS, tvOS, Windows; elsewhere they stay unavailable).

        // bloom_get_gamepad_count — connected pads, 0..=4.
        #[no_mangle]
        pub extern "C" fn bloom_get_gamepad_count() -> f64 {
            $crate::ffi::guard("bloom_get_gamepad_count", move || {
                engine().input.gamepad_count() as f64
            })
        }

        // bloom_is_gamepad_available_at(pad)
        #[no_mangle]
        pub extern "C" fn bloom_is_gamepad_available_at(pad: f64) -> f64 {
            $crate::ffi::guard("bloom_is_gamepad_available_at", move || {
                engine().input.is_gamepad_available_at(pad as usize) as u8 as f64
            })
        }

        // bloom_get_gamepad_kind_at(pad) — GAMEPAD_KIND_*.
        #[no_mangle]
        pub extern "C" fn bloom_get_gamepad_kind_at(pad: f64) -> f64 {
            $crate::ffi::guard("bloom_get_gamepad_kind_at", move || {
                engine().input.gamepad_kind_at(pad as usize) as f64
            })
        }

        // bloom_get_gamepad_axis_at(pad, axis)
        #[no_mangle]
        pub extern "C" fn bloom_get_gamepad_axis_at(pad: f64, axis: f64) -> f64 {
            $crate::ffi::guard("bloom_get_gamepad_axis_at", move || {
                engine().input.gamepad_axis_at(pad as usize, axis as usize) as f64
            })
        }

        // bloom_is_gamepad_button_down_at(pad, button)
        #[no_mangle]
        pub extern "C" fn bloom_is_gamepad_button_down_at(pad: f64, btn: f64) -> f64 {
            $crate::ffi::guard("bloom_is_gamepad_button_down_at", move || {
                engine()
                    .input
                    .gamepad_button_down_at(pad as usize, btn as usize) as u8 as f64
            })
        }

        // bloom_is_gamepad_button_pressed_at(pad, button)
        #[no_mangle]
        pub extern "C" fn bloom_is_gamepad_button_pressed_at(pad: f64, btn: f64) -> f64 {
            $crate::ffi::guard("bloom_is_gamepad_button_pressed_at", move || {
                engine()
                    .input
                    .gamepad_button_pressed_at(pad as usize, btn as usize) as u8 as f64
            })
        }

        // bloom_is_gamepad_button_released_at(pad, button)
        #[no_mangle]
        pub extern "C" fn bloom_is_gamepad_button_released_at(pad: f64, btn: f64) -> f64 {
            $crate::ffi::guard("bloom_is_gamepad_button_released_at", move || {
                engine()
                    .input
                    .gamepad_button_released_at(pad as usize, btn as usize) as u8 as f64
            })
        }

        // bloom_gamepad_rumble_at(pad, low, high, seconds) — pad 0 is
        // bloom_gamepad_rumble; for pads 1..=3 the request is stored per pad
        // (Windows drives them through XInput; other platforms store them only).
        #[no_mangle]
        pub extern "C" fn bloom_gamepad_rumble_at(pad: f64, low: f64, high: f64, seconds: f64) {
            $crate::ffi::guard("bloom_gamepad_rumble_at", move || {
                let r = [
                    (low as f32).clamp(0.0, 1.0),
                    (high as f32).clamp(0.0, 1.0),
                    (seconds as f32).clamp(0.0, 10.0),
                ];
                let inp = &mut engine().input;
                let p = pad as usize;
                if p == 0 {
                    inp.rumble = r;
                } else if p <= $crate::input::MAX_EXTRA_GAMEPADS {
                    inp.extra_pads[p - 1].rumble = r;
                }
            })
        }

        // bloom_set_gamepad_deadzone(dz) — radial stick dead zone applied
        // to every read of axes 0..=3 on every pad, rescaled so its edge is 0.
        // 0 (the default) reads the sticks raw.
        #[no_mangle]
        pub extern "C" fn bloom_set_gamepad_deadzone(dz: f64) {
            $crate::ffi::guard("bloom_set_gamepad_deadzone", move || {
                engine().input.gamepad_deadzone = (dz as f32).clamp(0.0, 0.95);
            })
        }

        // bloom_gamepad_connected_at(pad) — 1 on the frame pad `pad` connected.
        #[no_mangle]
        pub extern "C" fn bloom_gamepad_connected_at(pad: f64) -> f64 {
            $crate::ffi::guard("bloom_gamepad_connected_at", move || {
                engine().input.gamepad_connected_at(pad as usize) as u8 as f64
            })
        }

        // bloom_gamepad_disconnected_at(pad) — 1 on the frame pad `pad` went away.
        #[no_mangle]
        pub extern "C" fn bloom_gamepad_disconnected_at(pad: f64) -> f64 {
            $crate::ffi::guard("bloom_gamepad_disconnected_at", move || {
                engine().input.gamepad_disconnected_at(pad as usize) as u8 as f64
            })
        }

        // Pad extras (pad_extras.rs, docs/gamepads.md): lights, trigger effects, motion, touchpad. On a pad
        // without one a request does nothing and a reading is 0.

        // bloom_get_gamepad_features(pad): the pad's FEATURE_* bits (0: no pad, or none known).
        #[no_mangle]
        pub extern "C" fn bloom_get_gamepad_features(pad: f64) -> f64 {
            $crate::ffi::guard("bloom_get_gamepad_features", move || {
                engine()
                    .input
                    .pad_extras_at($crate::pad_extras::index(pad))
                    .features() as f64
            })
        }

        // bloom_set_gamepad_light(pad, r, g, b): the light bar, 0..255 a channel.
        #[no_mangle]
        pub extern "C" fn bloom_set_gamepad_light(pad: f64, r: f64, g: f64, b: f64) {
            $crate::ffi::guard("bloom_set_gamepad_light", move || {
                if let Some(extras) = engine()
                    .input
                    .pad_extras
                    .get_mut($crate::pad_extras::index(pad))
                {
                    extras.set_light(r, g, b);
                }
            })
        }

        // bloom_set_gamepad_player_lights(pad, player): 0 = none lit, 1..=4.
        #[no_mangle]
        pub extern "C" fn bloom_set_gamepad_player_lights(pad: f64, player: f64) {
            $crate::ffi::guard("bloom_set_gamepad_player_lights", move || {
                if let Some(extras) = engine()
                    .input
                    .pad_extras
                    .get_mut($crate::pad_extras::index(pad))
                {
                    extras.set_player_lights(player);
                }
            })
        }

        // bloom_set_gamepad_trigger_effect(pad, trigger, mode, start, strength, end, frequency): trigger 0 left, 1 right; mode 0 off,
        // 1 resistance, 2 weapon, 3 vibration; the rest 0..1.
        #[no_mangle]
        pub extern "C" fn bloom_set_gamepad_trigger_effect(
            pad: f64,
            trigger: f64,
            mode: f64,
            start: f64,
            strength: f64,
            end: f64,
            frequency: f64,
        ) {
            $crate::ffi::guard("bloom_set_gamepad_trigger_effect", move || {
                let effect =
                    $crate::pad_extras::TriggerEffect::new(mode, start, strength, end, frequency);
                if let Some(extras) = engine()
                    .input
                    .pad_extras
                    .get_mut($crate::pad_extras::index(pad))
                {
                    extras.set_trigger_effect($crate::pad_extras::index(trigger), effect);
                }
            })
        }

        // bloom_set_gamepad_motion_enabled(pad, on): the sensors are off until then.
        #[no_mangle]
        pub extern "C" fn bloom_set_gamepad_motion_enabled(pad: f64, on: f64) {
            $crate::ffi::guard("bloom_set_gamepad_motion_enabled", move || {
                if let Some(extras) = engine()
                    .input
                    .pad_extras
                    .get_mut($crate::pad_extras::index(pad))
                {
                    extras.set_motion_enabled(on != 0.0);
                }
            })
        }

        // bloom_get_gamepad_gyro(pad, axis): rad/s (axes: pad_extras.rs).
        #[no_mangle]
        pub extern "C" fn bloom_get_gamepad_gyro(pad: f64, axis: f64) -> f64 {
            $crate::ffi::guard("bloom_get_gamepad_gyro", move || {
                engine()
                    .input
                    .pad_extras_at($crate::pad_extras::index(pad))
                    .gyro($crate::pad_extras::index(axis)) as f64
            })
        }

        // bloom_get_gamepad_accel(pad, axis): g, gravity included.
        #[no_mangle]
        pub extern "C" fn bloom_get_gamepad_accel(pad: f64, axis: f64) -> f64 {
            $crate::ffi::guard("bloom_get_gamepad_accel", move || {
                engine()
                    .input
                    .pad_extras_at($crate::pad_extras::index(pad))
                    .accel($crate::pad_extras::index(axis)) as f64
            })
        }

        // bloom_get_gamepad_tilt(pad, axis): radians; axis 0 pitch, 1 roll.
        #[no_mangle]
        pub extern "C" fn bloom_get_gamepad_tilt(pad: f64, axis: f64) -> f64 {
            $crate::ffi::guard("bloom_get_gamepad_tilt", move || {
                engine()
                    .input
                    .pad_extras_at($crate::pad_extras::index(pad))
                    .tilt($crate::pad_extras::index(axis)) as f64
            })
        }

        // bloom_get_gamepad_touch_count(pad): fingers on the touchpad.
        #[no_mangle]
        pub extern "C" fn bloom_get_gamepad_touch_count(pad: f64) -> f64 {
            $crate::ffi::guard("bloom_get_gamepad_touch_count", move || {
                engine()
                    .input
                    .pad_extras_at($crate::pad_extras::index(pad))
                    .touch_count() as f64
            })
        }

        // bloom_get_gamepad_touch(pad, finger, part): part 0 x, 1 y (0..1), 2 touching.
        #[no_mangle]
        pub extern "C" fn bloom_get_gamepad_touch(pad: f64, finger: f64, part: f64) -> f64 {
            $crate::ffi::guard("bloom_get_gamepad_touch", move || {
                engine()
                    .input
                    .pad_extras_at($crate::pad_extras::index(pad))
                    .touch(
                        $crate::pad_extras::index(finger),
                        $crate::pad_extras::index(part),
                    ) as f64
            })
        }

        // bloom_inject_gamepad_motion(pad, gx, gy, gz, ax, ay, az): one sample, 1/60 s for the tilt.
        #[no_mangle]
        pub extern "C" fn bloom_inject_gamepad_motion(
            pad: f64,
            gx: f64,
            gy: f64,
            gz: f64,
            ax: f64,
            ay: f64,
            az: f64,
        ) {
            $crate::ffi::guard("bloom_inject_gamepad_motion", move || {
                if let Some(extras) = engine()
                    .input
                    .pad_extras
                    .get_mut($crate::pad_extras::index(pad))
                {
                    let (gyro, accel) = ([gx, gy, gz], [ax, ay, az]);
                    extras.inject_motion(gyro.map(|v| v as f32), accel.map(|v| v as f32));
                }
            })
        }

        // bloom_inject_gamepad_touch(pad, finger, x, y, active): a finger, x and y 0..1.
        #[no_mangle]
        pub extern "C" fn bloom_inject_gamepad_touch(
            pad: f64,
            finger: f64,
            x: f64,
            y: f64,
            active: f64,
        ) {
            $crate::ffi::guard("bloom_inject_gamepad_touch", move || {
                if let Some(extras) = engine()
                    .input
                    .pad_extras
                    .get_mut($crate::pad_extras::index(pad))
                {
                    extras.inject_touch($crate::pad_extras::index(finger), x, y, active != 0.0);
                }
            })
        }

        // bloom_get_gamepad_axis_count  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_gamepad_axis_count() -> f64 {
            $crate::ffi::guard("bloom_get_gamepad_axis_count", move || {
                engine().input.get_gamepad_axis_count() as f64
            })
        }

        // bloom_get_mouse_delta_x  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_mouse_delta_x() -> f64 {
            $crate::ffi::guard("bloom_get_mouse_delta_x", move || {
                engine().input.mouse_delta_x
            })
        }

        // bloom_get_mouse_delta_y  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_mouse_delta_y() -> f64 {
            $crate::ffi::guard("bloom_get_mouse_delta_y", move || {
                engine().input.mouse_delta_y
            })
        }

        // bloom_get_mouse_wheel  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_mouse_wheel() -> f64 {
            $crate::ffi::guard("bloom_get_mouse_wheel", move || {
                engine().input.consume_mouse_wheel()
            })
        }

        // bloom_get_char_pressed  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_char_pressed() -> f64 {
            $crate::ffi::guard("bloom_get_char_pressed", move || {
                engine().input.pop_char() as f64
            })
        }

        // bloom_get_touch_x  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_touch_x(index: f64) -> f64 {
            $crate::ffi::guard("bloom_get_touch_x", move || {
                engine().input.get_touch_x(index as usize)
            })
        }

        // bloom_get_touch_y  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_touch_y(index: f64) -> f64 {
            $crate::ffi::guard("bloom_get_touch_y", move || {
                engine().input.get_touch_y(index as usize)
            })
        }

        // bloom_get_touch_count  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_touch_count() -> f64 {
            $crate::ffi::guard("bloom_get_touch_count", move || {
                engine().input.get_touch_count() as f64
            })
        }

        // bloom_is_touch_active  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_is_touch_active(index: f64) -> f64 {
            $crate::ffi::guard("bloom_is_touch_active", move || {
                if engine().input.is_touch_active(index as usize) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_get_max_touch_points  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_get_max_touch_points() -> f64 {
            $crate::ffi::guard("bloom_get_max_touch_points", move || {
                engine().input.max_touch_points() as f64
            })
        }
    };
}
