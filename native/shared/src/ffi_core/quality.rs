//! Render resolution, upscaling and the quality preset: the settings the
//! device class and the quality governor also set (issue 769).
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_quality {
    () => {
        // bloom_set_planar_reflection_distance  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_planar_reflection_distance(probe: f64, metres: f64) -> f64 {
            $crate::ffi::guard("bloom_set_planar_reflection_distance", move || {
                engine()
                    .renderer
                    .set_planar_reflection_distance(probe as u32, metres as f32) as u8
                    as f64
            })
        }

        // bloom_set_taa_outline_history  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_taa_outline_history(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_taa_outline_history", move || {
                engine().renderer.set_taa_outline_history(on != 0.0);
            })
        }

        // bloom_set_taa_near_match  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_taa_near_match(distance: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_taa_near_match", move || {
                engine().renderer.set_taa_near_match(distance);
            })
        }

        // bloom_set_taa_soft_current  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_taa_soft_current(radius: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_taa_soft_current", move || {
                engine().renderer.set_taa_soft_current(radius);
            })
        }

        // bloom_set_temporal_mip_bias  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_temporal_mip_bias(offset: f64) -> f64 {
            $crate::ffi::guard("bloom_set_temporal_mip_bias", move || {
                engine().renderer.set_temporal_mip_bias(offset) as u8 as f64
            })
        }

        // bloom_set_scene_edge_filter  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_scene_edge_filter(mode: f64) -> f64 {
            $crate::ffi::guard("bloom_set_scene_edge_filter", move || {
                engine().renderer.set_scene_edge_filter(mode) as u8 as f64
            })
        }

        // bloom_set_sun_shaft_reach  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_sun_shaft_reach(metres: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_sun_shaft_reach", move || {
                engine().renderer.set_sun_shaft_reach(metres as f32);
            })
        }

        // bloom_set_taa_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_taa_enabled(on: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::Taa);
            $crate::ffi::guard_applied("bloom_set_taa_enabled", move || {
                engine().renderer.set_taa_enabled(on != 0.0);
            })
        }

        // bloom_set_platform_upscaler — the platform upscaler (MetalFX on Apple) in place of TAA
        // and the upscale pass: 1 when the request holds, 0 where there is none (RFC 0003).
        #[no_mangle]
        pub extern "C" fn bloom_set_platform_upscaler(on: f64) -> f64 {
            $crate::ffi::guard("bloom_set_platform_upscaler", move || {
                f64::from(u8::from(engine().renderer.set_platform_upscaler(on != 0.0)))
            })
        }

        // bloom_set_render_scale  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_render_scale(scale: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::RenderScale);
            $crate::ffi::guard_applied("bloom_set_render_scale", move || {
                engine().renderer.set_render_scale(scale as f32);
            })
        }

        // bloom_set_upscale_mode  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_upscale_mode(mode: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_upscale_mode", move || {
                engine().renderer.set_upscale_mode(mode as u32);
            })
        }

        // bloom_set_cas_strength  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_cas_strength(strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cas_strength", move || {
                engine().renderer.set_cas_strength(strength as f32);
            })
        }

        // bloom_set_auto_resolution  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_auto_resolution(target_hz: f64, enabled: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::AutoResolution);
            $crate::ffi::guard_applied("bloom_set_auto_resolution", move || {
                let eng = engine();
                if enabled != 0.0 {
                    let current = eng.renderer.render_scale();
                    eng.drs.enable(target_hz as f32, current);
                } else {
                    eng.drs.disable();
                }
            })
        }

        // bloom_set_quality_preset  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_quality_preset(preset: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::QualityPreset);
            $crate::ffi::guard_applied("bloom_set_quality_preset", move || {
                engine().renderer.apply_quality_preset(preset as u32);
            })
        }

        // bloom_set_shadows_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_shadows_enabled(on: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::Shadows);
            $crate::ffi::guard_applied("bloom_set_shadows_enabled", move || {
                engine().renderer.set_shadows_enabled(on != 0.0);
            })
        }

        // bloom_set_output_scale  [EN-046]
        //
        // Shrink the SWAPCHAIN, not the G-buffer. This is the only knob that touches
        // the fixed cost of the TSR upscale + final composite, which is what actually
        // dominates a 4K frame — render_scale does not.
        #[no_mangle]
        pub extern "C" fn bloom_set_output_scale(scale: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::OutputScale);
            $crate::ffi::guard_applied("bloom_set_output_scale", move || {
                engine().renderer.set_output_scale(scale as f32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_get_output_scale() -> f64 {
            $crate::ffi::guard("bloom_get_output_scale", move || {
                engine().renderer.output_scale() as f64
            })
        }

        // Temporal-reactive coverage per material (docs/temporal-reactive-coverage.md).
        #[no_mangle]
        pub extern "C" fn bloom_set_material_reactive(material: f64, mode: f64) -> f64 {
            $crate::ffi::guard("bloom_set_material_reactive", move || {
                let applied = mode >= 0.0
                    && mode.fract() == 0.0
                    && engine()
                        .renderer
                        .set_material_reactive(material as u32, mode as u32);
                f64::from(u8::from(applied))
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_material_reactive_profile(name: *const u8, scale: f64) -> f64 {
            $crate::ffi::guard("bloom_set_material_reactive_profile", move || {
                let applied = engine().renderer.set_material_reactive_profile(
                    $crate::string_header::str_from_header(name),
                    scale as f32,
                );
                f64::from(u8::from(applied))
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_material_reactive_value(name: *const u8, value: f64) -> f64 {
            $crate::ffi::guard("bloom_set_material_reactive_value", move || {
                let applied = engine().renderer.set_material_reactive_value(
                    $crate::string_header::str_from_header(name),
                    value as f32,
                );
                f64::from(u8::from(applied))
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_materials_ready() -> f64 {
            $crate::ffi::guard("bloom_materials_ready", move || {
                engine().renderer.materials_ready() as u8 as f64
            })
        }

        // Micro-shadowing: a material's AO also occludes direct light (renderer/micro_shadow.rs).
        #[no_mangle]
        pub extern "C" fn bloom_set_material_micro_shadow(name: *const u8, strength: f64) -> f64 {
            $crate::ffi::guard("bloom_set_material_micro_shadow", move || {
                let applied = engine().renderer.set_material_micro_shadow(
                    $crate::string_header::str_from_header(name),
                    strength as f32,
                );
                f64::from(u8::from(applied))
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_micro_shadow_default(strength: f64) -> f64 {
            $crate::ffi::guard("bloom_set_micro_shadow_default", move || {
                let applied = engine().renderer.set_micro_shadow_default(strength as f32);
                f64::from(u8::from(applied))
            })
        }

        // bloom_set_blas_loading_limit  [scene/blas_compaction.rs]: MiB of built static BLASes still
        // at full size past which builds wait (0: never).
        #[no_mangle]
        pub extern "C" fn bloom_set_blas_loading_limit(mib: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_blas_loading_limit", move || {
                let bytes = (mib.max(0.0) * 1048576.0) as u64;
                engine().scene.set_blas_loading_limit(bytes);
            })
        }
    };
}
