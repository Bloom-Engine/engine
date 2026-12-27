//! The sky's air and clouds: how far the haze reaches, what it lies on, what reflects the sky.
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_sky {
    () => {
        // bloom_set_taa_far_match  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_taa_far_match(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_taa_far_match", move || {
                engine().renderer.set_taa_far_match(on != 0.0);
            })
        }

        // bloom_set_material_env_procedural  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_env_procedural(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_material_env_procedural", move || {
                engine().renderer.set_material_env_procedural(on != 0.0);
            })
        }

        // bloom_set_env_cloud_blend  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_env_cloud_blend(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_env_cloud_blend", move || {
                engine().renderer.set_env_cloud_blend(on != 0.0);
            })
        }

        // bloom_set_aerial_far  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_aerial_far(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_aerial_far", move || {
                engine().renderer.set_aerial_far(on != 0.0);
            })
        }

        // bloom_set_cloud_aerial_perspective  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_aerial_perspective(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cloud_aerial_perspective", move || {
                engine().renderer.set_cloud_aerial_perspective(on != 0.0);
            })
        }

        // bloom_set_volumetric_cloud_ambient_tint  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_cloud_ambient_tint(r: f64, g: f64, b: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_cloud_ambient_tint", move || {
                engine()
                    .renderer
                    .set_volumetric_cloud_ambient_tint(r as f32, g as f32, b as f32);
            })
        }

        // bloom_set_volumetric_cloud_depth_history  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_cloud_depth_history(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_cloud_depth_history", move || {
                engine()
                    .renderer
                    .set_volumetric_cloud_depth_history(on != 0.0);
            })
        }
    };
}
