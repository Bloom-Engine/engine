//! Interactive foliage: live interactors, the bush spring and the trample memory of the
//! impulse field (docs/impulse-field.md).
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_foliage {
    () => {
        #[no_mangle]
        pub extern "C" fn bloom_set_foliage_interactor(
            index: f64,
            ax: f64,
            ay: f64,
            az: f64,
            bx: f64,
            by: f64,
            bz: f64,
            radius: f64,
            trample: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_foliage_interactor", move || {
                (index >= 0.0
                    && index.fract() == 0.0
                    && engine().renderer.set_foliage_interactor(
                        index as usize,
                        [ax as f32, ay as f32, az as f32],
                        [bx as f32, by as f32, bz as f32],
                        radius as f32,
                        trample as f32,
                    )) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_foliage_interactor_count(count: f64) -> f64 {
            $crate::ffi::guard("bloom_set_foliage_interactor_count", move || {
                (count >= 0.0
                    && count.fract() == 0.0
                    && engine()
                        .renderer
                        .set_foliage_interactor_count(count as usize)) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_get_foliage_interactor_limit() -> f64 {
            $crate::ffi::guard("bloom_get_foliage_interactor_limit", move || {
                engine().renderer.foliage_interactor_limit() as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_model_impulse_bend(
            model: f64,
            amount: f64,
            height: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_model_impulse_bend", move || {
                engine().renderer.set_model_impulse_bend(
                    model.to_bits(),
                    amount as f32,
                    height as f32,
                ) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_impulse_spring(hz: f64, damping: f64) -> f64 {
            $crate::ffi::guard("bloom_set_impulse_spring", move || {
                engine()
                    .renderer
                    .set_impulse_spring(hz as f32, damping as f32) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_impulse_memory_seconds(seconds: f64) -> f64 {
            $crate::ffi::guard("bloom_set_impulse_memory_seconds", move || {
                engine().renderer.set_impulse_memory_seconds(seconds as f32) as u8 as f64
            })
        }
    };
}
