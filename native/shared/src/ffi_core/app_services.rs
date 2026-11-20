//! App lifecycle and the durable key-value store (see `crate::app_services`).
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_app_services {
    () => {
        // bloom_get_app_state — 0 active, 1 inactive, 2 background.
        #[no_mangle]
        pub extern "C" fn bloom_get_app_state() -> f64 {
            $crate::ffi::guard("bloom_get_app_state", move || {
                $crate::app_services::app_state::app_state() as f64
            })
        }

        // bloom_get_app_state_changes — goes up on every state change.
        #[no_mangle]
        pub extern "C" fn bloom_get_app_state_changes() -> f64 {
            $crate::ffi::guard("bloom_get_app_state_changes", move || {
                $crate::app_services::app_state::app_state_changes() as f64
            })
        }

        // bloom_get_background_seconds — length of the last background period.
        #[no_mangle]
        pub extern "C" fn bloom_get_background_seconds() -> f64 {
            $crate::ffi::guard("bloom_get_background_seconds", move || {
                $crate::app_services::app_state::background_seconds()
            })
        }

        // bloom_kv_set — 1 when stored. A value string that failed ABI
        // validation is refused, never stored as "".
        #[no_mangle]
        pub extern "C" fn bloom_kv_set(key_ptr: *const u8, value_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_kv_set", move || {
                let key = $crate::string_header::str_from_header(key_ptr);
                let value = match $crate::string_header::try_str_from_header(value_ptr) {
                    Some(v) => v,
                    None => return 0.0,
                };
                if $crate::app_services::kv::kv_set(key, value) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_kv_get — "" when missing.
        #[no_mangle]
        pub extern "C" fn bloom_kv_get(key_ptr: *const u8) -> *const u8 {
            $crate::ffi::guard("bloom_kv_get", move || {
                let key = $crate::string_header::str_from_header(key_ptr);
                let v = $crate::app_services::kv::kv_get(key);
                $crate::string_header::alloc_perry_string(&v)
            })
        }

        // bloom_kv_remove
        #[no_mangle]
        pub extern "C" fn bloom_kv_remove(key_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_kv_remove", move || {
                let key = $crate::string_header::str_from_header(key_ptr);
                if $crate::app_services::kv::kv_remove(key) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_kv_sync — write pending values out now (and to iCloud when mirrored).
        #[no_mangle]
        pub extern "C" fn bloom_kv_sync() -> f64 {
            $crate::ffi::guard("bloom_kv_sync", move || {
                if $crate::app_services::kv::kv_sync() {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_kv_set_cloud — mirror into iCloud; returns 1 when the cloud store is usable.
        #[no_mangle]
        pub extern "C" fn bloom_kv_set_cloud(on: f64) -> f64 {
            $crate::ffi::guard("bloom_kv_set_cloud", move || {
                if $crate::app_services::kv::kv_set_cloud(on != 0.0) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_kv_cloud_available
        #[no_mangle]
        pub extern "C" fn bloom_kv_cloud_available() -> f64 {
            $crate::ffi::guard("bloom_kv_cloud_available", move || {
                if $crate::app_services::kv::kv_cloud_available() {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_kv_cloud_changes — goes up when values from iCloud were copied in.
        #[no_mangle]
        pub extern "C" fn bloom_kv_cloud_changes() -> f64 {
            $crate::ffi::guard("bloom_kv_cloud_changes", move || {
                $crate::app_services::kv::kv_cloud_changes() as f64
            })
        }
    };
}
