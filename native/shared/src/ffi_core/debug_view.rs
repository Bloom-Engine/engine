//! Debug views that replace the finished picture (`renderer/debug_view.rs`,
//! issue #874).
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_debug_view {
    () => {
        // bloom_set_debug_view — 0 off, 1 the lamps' shadow terms (index < 0 all of
        // them, else one lamp), 2 the cube face of one lamp, 3 the contact occlusion. 1 when the view is drawn,
        // 0 for a mode that does not exist or this device cannot draw.
        #[no_mangle]
        pub extern "C" fn bloom_set_debug_view(mode: f64, index: f64) -> f64 {
            $crate::ffi::guard("bloom_set_debug_view", move || {
                let mode = if mode >= 0.0 { mode as u32 } else { u32::MAX };
                f64::from(u8::from(
                    engine().renderer.set_debug_view(mode, index as i32),
                ))
            })
        }
    };
}
