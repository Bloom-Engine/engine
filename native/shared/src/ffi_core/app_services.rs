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

        // bloom_get_device_metric — 0 thermal state (0..3), 1 Low Power Mode, 2 memory GiB, 3 cores; -1 unknown.
        #[no_mangle]
        pub extern "C" fn bloom_get_device_metric(what: f64) -> f64 {
            $crate::ffi::guard("bloom_get_device_metric", move || {
                $crate::app_services::device_info::device_metric(what.max(0.0) as u32)
            })
        }

        // bloom_get_device_model — the hardware model identifier ("" when unknown).
        #[no_mangle]
        pub extern "C" fn bloom_get_device_model() -> *const u8 {
            $crate::ffi::guard("bloom_get_device_model", move || {
                $crate::string_header::alloc_perry_string(&$crate::app_services::device_info::device_model())
            })
        }

        // bloom_set_gpu_frame_sampling — time one frame in n on the GPU (0 off).
        #[no_mangle]
        pub extern "C" fn bloom_set_gpu_frame_sampling(n: f64) {
            $crate::ffi::guard("bloom_set_gpu_frame_sampling", move || {
                $crate::app_services::device_info::set_gpu_frame_sampling(n.max(0.0) as u32)
            })
        }

        // bloom_get_gpu_frame_ms — what: 0 the last sampled GPU frame in ms, 1 how many samples so far.
        #[no_mangle]
        pub extern "C" fn bloom_get_gpu_frame_ms(what: f64) -> f64 {
            $crate::ffi::guard("bloom_get_gpu_frame_ms", move || {
                if what < 0.5 {
                    $crate::app_services::device_info::gpu_frame_ms()
                } else {
                    $crate::app_services::device_info::gpu_frame_samples() as f64
                }
            })
        }

        // bloom_set_surface_scale — the drawable's linear share of the display's pixels (iOS, iPadOS; 1 the default).
        #[no_mangle]
        pub extern "C" fn bloom_set_surface_scale(scale: f64) {
            $crate::ffi::guard("bloom_set_surface_scale", move || {
                $crate::display::set_surface_scale(scale);
            })
        }

        // bloom_set_frame_pacing — under vsync, hold each frame to at least 1/fps (0 off: the display's rate).
        #[no_mangle]
        pub extern "C" fn bloom_set_frame_pacing(fps: f64) {
            $crate::ffi::guard("bloom_set_frame_pacing", move || {
                engine().pace_fps = fps.max(0.0);
            })
        }
    };
}
