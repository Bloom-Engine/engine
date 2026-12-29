//! Hair lit along its strands (`renderer/strand_light.rs`).
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_strand {
    () => {
        #[no_mangle]
        pub extern "C" fn bloom_set_strand_light_steps(steps: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_strand_light_steps", move || {
                engine().renderer.set_strand_light_steps(steps as f32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_strand_light_ready() -> f64 {
            $crate::ffi::guard("bloom_strand_light_ready", move || {
                engine().strand_light_ready() as u8 as f64
            })
        }
    };
}
