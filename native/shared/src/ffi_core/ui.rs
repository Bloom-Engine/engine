//! Runtime UI declarations carry only numbers and standard Perry strings.
#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_ui {
    () => {
        #[no_mangle]
        pub extern "C" fn bloom_ui_create(capacity: f64, tv: f64) -> f64 {
            $crate::ffi::guard("bloom_ui_create", move || engine().ui_create(capacity, tv))
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_destroy(h: f64) {
            $crate::ffi::guard("bloom_ui_destroy", move || engine().ui_destroy(h))
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_begin(h: f64, dt: f64) {
            $crate::ffi::guard("bloom_ui_begin", move || engine().ui_begin(h, dt))
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_end(h: f64) {
            $crate::ffi::guard("bloom_ui_end", move || engine().ui_end(h))
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_draw(h: f64) {
            $crate::ffi::guard("bloom_ui_draw", move || engine().ui_draw(h))
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_pop(h: f64) {
            $crate::ffi::guard("bloom_ui_pop", move || engine().ui_pop(h))
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_focus(h: f64, id: f64) {
            $crate::ffi::guard("bloom_ui_focus", move || engine().ui_focus(h, id))
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_style(h: f64, index: f64, field: f64, v: f64) -> f64 {
            $crate::ffi::guard("bloom_ui_style", move || {
                engine().ui_style(h, index, field, v)
            })
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_neighbours(h: f64, up: f64, down: f64, left: f64, right: f64) {
            $crate::ffi::guard("bloom_ui_neighbours", move || {
                engine().ui_neighbours(h, up, down, left, right)
            })
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_widget(
            h: f64,
            id: f64,
            role: f64,
            label: *const u8,
            style: f64,
            flags: f64,
            value: f64,
            min: f64,
            max: f64,
            step: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_ui_widget", move || {
                engine().ui_widget(
                    h,
                    id,
                    role,
                    $crate::string_header::str_from_header(label),
                    style,
                    flags,
                    value,
                    min,
                    max,
                    step,
                )
            })
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_command(h: f64, op: f64, id: f64, arg: f64) {
            $crate::ffi::guard("bloom_ui_command", move || {
                engine().ui_command(h, op, id, arg)
            })
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_query(h: f64, field: f64, index: f64, button: f64) -> f64 {
            $crate::ffi::guard("bloom_ui_query", move || {
                engine().ui_query(h, field, index, button)
            })
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_accessibility(
            h: f64,
            id: f64,
            label: *const u8,
            value: *const u8,
            hint: *const u8,
            flags: f64,
        ) {
            $crate::ffi::guard("bloom_ui_accessibility", move || {
                engine().ui_accessibility(
                    h,
                    id,
                    $crate::string_header::str_from_header(label),
                    $crate::string_header::str_from_header(value),
                    $crate::string_header::str_from_header(hint),
                    flags,
                )
            })
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_announce(h: f64, message: *const u8) {
            $crate::ffi::guard("bloom_ui_announce", move || {
                engine().ui_announce(h, $crate::string_header::str_from_header(message))
            })
        }
        #[no_mangle]
        pub extern "C" fn bloom_get_accessibility_preference(field: f64) -> f64 {
            $crate::accessibility::preference(field as u32)
        }
        #[no_mangle]
        pub extern "C" fn bloom_ui_label(h: f64, index: f64) -> *const u8 {
            $crate::ffi::guard("bloom_ui_label", move || {
                $crate::string_header::alloc_perry_string(engine().ui_label(h, index))
            })
        }
    };
}
