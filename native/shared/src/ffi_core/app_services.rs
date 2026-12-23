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

        // bloom_get_device_metric — 0 thermal state (0..3), 1 Low Power Mode, 2 memory GiB, 3 cores; -1 unknown. Others: device_info.rs.
        #[no_mangle]
        pub extern "C" fn bloom_get_device_metric(what: f64) -> f64 {
            $crate::ffi::guard("bloom_get_device_metric", move || {
                // 32: MiB of model and node geometry held on the CPU; 34: of static vertices in
                // the large layout
                if what == 32.0 || what == 34.0 {
                    use $crate::app_services::memory_figures as figures;
                    let eng = engine();
                    let bytes = if what == 32.0 {
                        figures::cpu_geometry_bytes(&eng.models, &eng.scene)
                            + eng.renderer.cached_skin_geometry_bytes()
                    } else {
                        figures::wide_static_bytes(&eng.models, &eng.scene)
                    };
                    return bytes as f64 / 1048576.0;
                }
                if (35.0..39.0).contains(&what) {
                    use $crate::app_services::memory_figures as figures;
                    return figures::static_blas_metric(&engine().scene, what as u32 - 20);
                }
                $crate::app_services::device_info::device_metric(what.max(0.0) as u32)
            })
        }

        // bloom_get_device_model — the hardware model identifier ("" when unknown).
        #[no_mangle]
        pub extern "C" fn bloom_get_device_model() -> *const u8 {
            $crate::ffi::guard("bloom_get_device_model", move || {
                $crate::string_header::alloc_perry_string(
                    &$crate::app_services::device_info::device_model(),
                )
            })
        }

        // bloom_set_gpu_frame_sampling — time one frame in n on the GPU (0 off).
        #[no_mangle]
        pub extern "C" fn bloom_set_gpu_frame_sampling(n: f64) {
            $crate::ffi::guard("bloom_set_gpu_frame_sampling", move || {
                $crate::app_services::device_info::set_gpu_frame_sampling(n as i32)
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

        // bloom_set_surface_scale — the drawable's linear share of the display's pixels (iOS, iPadOS, tvOS; 1 the default).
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
                // the game chose it: the quality governor leaves the pace alone (issue 769)
                $crate::quality_pins::pin($crate::quality_pins::Knob::FramePacing);
                engine().pace_fps = fps.max(0.0);
            })
        }

        // ---- download packs (app_services::asset_packs; opt-in) ----

        // bloom_asset_pack_declare — a pack: id, comma-separated asset-path prefixes, size in bytes. Returns its state
        // (0 absent, 1 downloading, 2 ready, 3 failed).
        #[no_mangle]
        pub extern "C" fn bloom_asset_pack_declare(
            id_ptr: *const u8,
            prefixes_ptr: *const u8,
            bytes: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_asset_pack_declare", move || {
                let id = $crate::string_header::str_from_header(id_ptr);
                let prefixes = $crate::string_header::str_from_header(prefixes_ptr);
                $crate::app_services::asset_packs::declare(id, prefixes, bytes.max(0.0) as u64)
                    as f64
            })
        }

        // bloom_asset_pack_request — start or resume a pack's download. Returns its state.
        #[no_mangle]
        pub extern "C" fn bloom_asset_pack_request(id_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_asset_pack_request", move || {
                let id = $crate::string_header::str_from_header(id_ptr);
                $crate::app_services::asset_packs::request(id) as f64
            })
        }

        // bloom_asset_pack_status — what: 0 state, 1 progress 0..1, 2 error (0 none, 1 network, 2 space, 3 not
        // found, 4 other, 5 unsupported), 3 size in bytes.
        #[no_mangle]
        pub extern "C" fn bloom_asset_pack_status(id_ptr: *const u8, what: f64) -> f64 {
            $crate::ffi::guard("bloom_asset_pack_status", move || {
                let id = $crate::string_header::str_from_header(id_ptr);
                let w = what as i64;
                match w {
                    0 => $crate::app_services::asset_packs::state(id) as f64,
                    1 => $crate::app_services::asset_packs::progress(id),
                    2 => $crate::app_services::asset_packs::error(id) as f64,
                    _ => $crate::app_services::asset_packs::bytes(id) as f64,
                }
            })
        }

        // bloom_asset_pack_simulate — simulate download packs on any platform (tests, desktop runs):
        // "rate=<MB/s>,fail=net@<f>|space,state=<file>,reset". Call before declaring.
        #[no_mangle]
        pub extern "C" fn bloom_asset_pack_simulate(spec_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_asset_pack_simulate", move || {
                let spec = $crate::string_header::str_from_header(spec_ptr);
                if $crate::app_services::asset_packs::simulate(spec) {
                    1.0
                } else {
                    0.0
                }
            })
        }
    };
}
