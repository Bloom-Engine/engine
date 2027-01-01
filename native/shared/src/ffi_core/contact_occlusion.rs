//! Short-range contact occlusion (`renderer/contact_occlusion_pass.rs`, docs/contact-occlusion.md).
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_contact_occlusion {
    () => {
        // bloom_set_contact_occlusion
        #[no_mangle]
        pub extern "C" fn bloom_set_contact_occlusion(strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_contact_occlusion", move || {
                engine().renderer.set_contact_occlusion(strength as f32);
            })
        }

        // bloom_set_contact_occlusion_radius
        #[no_mangle]
        pub extern "C" fn bloom_set_contact_occlusion_radius(metres: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_contact_occlusion_radius", move || {
                engine()
                    .renderer
                    .set_contact_occlusion_radius(metres as f32);
            })
        }

        // bloom_set_contact_occlusion_downscale
        #[no_mangle]
        pub extern "C" fn bloom_set_contact_occlusion_downscale(divisor: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_contact_occlusion_downscale", move || {
                engine()
                    .renderer
                    .set_contact_occlusion_downscale(divisor as u32);
            })
        }

        // bloom_set_ambient_occlusion_in_light
        #[no_mangle]
        pub extern "C" fn bloom_set_ambient_occlusion_in_light(share: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ambient_occlusion_in_light", move || {
                engine()
                    .renderer
                    .set_ambient_occlusion_in_light(share as f32);
            })
        }
    };
}
