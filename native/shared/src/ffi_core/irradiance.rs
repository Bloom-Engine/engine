//! Baked irradiance boxes (`renderer/irradiance_boxes.rs`).
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_irradiance {
    () => {
        /// A box of baked probes from text; an empty string removes it. 1 when it was taken.
        #[no_mangle]
        pub extern "C" fn bloom_set_irradiance_box(
            which: f64,
            data: *const u8,
            contact: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_irradiance_box", move || {
                engine().renderer.set_irradiance_box(
                    which,
                    $crate::string_header::str_from_header(data),
                    contact != 0.,
                ) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_irradiance_box_intensity(which: f64, value: f64) -> f64 {
            $crate::ffi::guard("bloom_set_irradiance_box_intensity", move || {
                engine().renderer.set_irradiance_box_intensity(which, value) as u8 as f64
            })
        }
    };
}
