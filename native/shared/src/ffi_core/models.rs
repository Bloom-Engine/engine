//! 3D model + mesh surface (gated on the `models3d` cargo feature).
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_models {
    () => {

        #[no_mangle]
        pub extern "C" fn bloom_set_imposter_atmosphere(source_ptr: *const u8) -> f64 {
            // guard returns zero on panic. Invert its success bit at the boundary.
            1.0 - $crate::ffi::guard("bloom_set_imposter_atmosphere", move || {
                let source = $crate::string_header::str_from_header(source_ptr);
                (engine().renderer.set_imposter_atmosphere(source) == 0) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_get_imposter_atmosphere_error() -> *const u8 {
            $crate::ffi::guard("bloom_get_imposter_atmosphere_error", || {
                $crate::string_header::alloc_perry_string(engine().renderer.imposter_atmosphere_error())
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_load_imposter(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_load_imposter", move || {
                let path = bloom_resolve_asset_path($crate::string_header::str_from_header(path_ptr));
                let resolved = std::path::Path::new(path.as_ref());
                match std::fs::read(resolved) {
                    Ok(bytes) => engine().renderer.load_imposter(&bytes) as f64,
                    Err(_) => 0.0,
                }
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_unload_imposter(id: f64) {
            $crate::ffi::guard("bloom_unload_imposter", move || {
                engine().renderer.unload_imposter(id as u32);
            });
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_model_imposter(model: f64, id: f64) {
            $crate::ffi::guard("bloom_set_model_imposter", move || {
                engine().renderer.set_model_imposter(model.to_bits(), id as u32);
            });
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_imposter_lod_bias(bias: f64) {
            $crate::ffi::guard("bloom_set_imposter_lod_bias", move || {
                engine().renderer.set_imposter_lod_bias(bias as f32);
            });
        }

        #[no_mangle]
        pub extern "C" fn bloom_draw_imposter(
            id: f64, key: f64, x: f64, y: f64, z: f64, yaw: f64, scale: f64,
        ) {
            $crate::ffi::guard("bloom_draw_imposter", move || {
                engine().renderer.draw_imposter(
                    id as u32, key as u64, [x as f32, y as f32, z as f32],
                    yaw as f32, scale as f32,
                );
            });
        }

        #[no_mangle]
        pub extern "C" fn bloom_draw_imposter_lod(
            model: f64, id: f64, key: f64, x: f64, y: f64, z: f64, yaw: f64, scale: f64,
        ) {
            $crate::ffi::guard("bloom_draw_imposter_lod", move || {
                #[cfg(feature = "models3d")]
                {
                    let eng = engine();
                    if let Some(m) = eng.models.get(model) {
                        if eng.renderer.cache_model_data(model.to_bits(), m) {
                            eng.renderer.draw_imposter_lod(
                                model.to_bits(), id as u32, key as u64,
                                [x as f32, y as f32, z as f32], yaw as f32, scale as f32, 6.24,
                            );
                        }
                    }
                }
            });
        }

        // bloom_load_model  [source: curated; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_load_model(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_load_model", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let resolved =bloom_resolve_asset_path(path);
                let resolved_path = std::path::Path::new(resolved.as_ref());
                // mapped, not read: only the pages the load touches come in from disk
                // SAFETY: an asset file, not rewritten while one model loads from it.
                match unsafe { $crate::file_map::read(resolved_path) } {
                    Ok(data) => {
                        let eng = engine();
                        let $crate::engine::EngineState { ref mut models, ref mut renderer, .. } = *eng;
                        // Unstreamed, every byte is read: in large reads ahead, not page by page.
                        if !renderer.texture_streaming_on() {
                            data.will_need_all();
                        }
                        // Passing the source directory is harmless for GLB
                        // and required for loose glTF buffers/images. The old
                        // FFI path always passed None, so valid external
                        // scenes such as Bistro silently loaded zero meshes.
                        models.load_model_with_textures_from_source_path(
                            &data,
                            resolved_path,
                            renderer,
                        )
                    }
                    Err(_) => 0.0,
                }
        })
        }
        // bloom_prefetch_model  [models3d]: the file into the system's cache, on a thread.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_prefetch_model(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_prefetch_model", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let resolved = bloom_resolve_asset_path(path);
                $crate::file_map::prefetch(std::path::Path::new(resolved.as_ref())) as u8 as f64
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_prefetch_model(_path_ptr: *const u8) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_prefetch_model", "models3d");
            0.0
        }

        // bloom_set_model_cpu_geometry  [models3d]: whether models loaded from now on keep their
        // static geometry on the CPU (crate::models, models_gpu_only.rs)
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_set_model_cpu_geometry(keep: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_model_cpu_geometry", move || {
                $crate::models::set_cpu_geometry_kept(keep != 0.0);
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_set_model_cpu_geometry(_keep: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_set_model_cpu_geometry", "models3d");
            0.0
        }

        // bloom_set_emissive_strength_honoured: whether models loaded from now on multiply their
        // glow by KHR_materials_emissive_strength (crate::models, models_emissive_strength.rs)
        #[no_mangle]
        pub extern "C" fn bloom_set_emissive_strength_honoured(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_emissive_strength_honoured", move || {
                $crate::models::set_emissive_strength_honoured(on != 0.0);
            })
        }

        // bloom_raise_model_textures  [models3d]: a model's streamed textures ahead of a cut
        // (renderer/texture_raise.rs). 1 when the model is known.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_raise_model_textures(handle: f64, max_dim: f64) -> f64 {
            $crate::ffi::guard("bloom_raise_model_textures", move || {
                let eng = engine();
                let Some(model) = eng.models.get(handle) else {
                    return 0.0;
                };
                let slots = $crate::renderer::texture_raise::streamed_slots_of(model);
                let dim = max_dim.max(0.0).min(65536.0) as u32;
                eng.renderer.raise_model_textures(handle.to_bits(), slots, dim);
                1.0
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_raise_model_textures(_handle: f64, _max_dim: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_raise_model_textures", "models3d");
            0.0
        }

        // bloom_model_textures_ready  [models3d]
        #[no_mangle]
        pub extern "C" fn bloom_model_textures_ready(handle: f64) -> f64 {
            $crate::ffi::guard("bloom_model_textures_ready", move || {
                engine().renderer.model_textures_ready(handle.to_bits()) as u8 as f64
            })
        }

        // bloom_release_model_textures  [models3d]
        #[no_mangle]
        pub extern "C" fn bloom_release_model_textures(handle: f64) {
            $crate::ffi::guard("bloom_release_model_textures", move || {
                engine().renderer.release_model_textures(handle.to_bits());
            })
        }

        // bloom_load_model_async  [models3d]: a handle at once; the model is read on threads
        // and made over frames (crate::models_async).
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_load_model_async(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_load_model_async", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let resolved = bloom_resolve_asset_path(path);
                let eng = engine();
                let $crate::engine::EngineState { ref mut async_models, ref mut models, ref mut renderer, .. } = *eng;
                async_models.request(std::path::Path::new(resolved.as_ref()), models, renderer)
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_load_model_async(_path_ptr: *const u8) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_load_model_async", "models3d");
            0.0
        }

        // bloom_is_model_ready  [models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_is_model_ready(handle: f64) -> f64 {
            $crate::ffi::guard("bloom_is_model_ready", move || {
                let eng = engine();
                eng.async_models.is_ready(&eng.models, handle) as u8 as f64
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_is_model_ready(_handle: f64) -> f64 {
            0.0
        }

        // bloom_model_load_progress  [models3d]: 0..1 loading, 1 in, -1 failed or unknown
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_model_load_progress(handle: f64) -> f64 {
            $crate::ffi::guard("bloom_model_load_progress", move || {
                let eng = engine();
                eng.async_models.progress(&eng.models, handle)
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_model_load_progress(_handle: f64) -> f64 {
            -1.0
        }

        // bloom_set_model_upload_budget  [models3d]: megabytes of textures a frame
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_set_model_upload_budget(megabytes: f64) -> f64 {
            $crate::ffi::guard("bloom_set_model_upload_budget", move || {
                if !(megabytes >= 0.0) {
                    return 0.0;
                }
                engine()
                    .async_models
                    .set_upload_budget((megabytes * 1048576.0).min(usize::MAX as f64) as usize);
                1.0
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_set_model_upload_budget(_megabytes: f64) -> f64 {
            0.0
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_load_model(_path_ptr: *const u8) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_load_model", "models3d");
            0.0
        }

        // bloom_draw_model  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_draw_model(handle: f64, x: f64, y: f64, z: f64, scale: f64, r: f64, g: f64, b: f64, a: f64) {
            $crate::ffi::guard("bloom_draw_model", move || {
                let eng = engine();
                if let Some(model) = eng.models.get(handle) {
                    let tint = [(r / 255.0) as f32, (g / 255.0) as f32, (b / 255.0) as f32, (a / 255.0) as f32];
                    let position = [x as f32, y as f32, z as f32];
                    let handle_bits = handle.to_bits();
                    if eng.renderer.cache_model_data(handle_bits, model) {
                        // Skinned models cache too now (bind-pose VB with raw
                        // joint indices, skinned in the scene VS) — routed to
                        // the skinned cached draw, which pops the staged pose
                        // ONCE for the whole model and shares the offset
                        // across every primitive (per-primitive pops starved
                        // multi-primitive models onto joint offset 0 —
                        // another model's matrices).
                        if eng.renderer.is_model_skinned(handle_bits) {
                            eng.renderer.draw_model_cached_skinned(handle_bits, position, scale as f32, tint);
                        } else {
                            eng.renderer.draw_model_cached(handle_bits, position, scale as f32, tint);
                        }
                    }
                }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_draw_model(_handle: f64, _x: f64, _y: f64, _z: f64, _scale: f64, _r: f64, _g: f64, _b: f64, _a: f64) {
            $crate::ffi::feature_off_warn_once("bloom_draw_model", "models3d");
        }

        // bloom_draw_model_rotated  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_draw_model_rotated(
            handle: f64, x: f64, y: f64, z: f64,
            scale: f64, rot_y: f64,
            color_packed_argb: f64,
        ) {
            $crate::ffi::guard("bloom_draw_model_rotated", move || {
                let bits = color_packed_argb as u32;
                let a = ((bits >> 24) & 0xff) as f32 / 255.0;
                let r = ((bits >> 16) & 0xff) as f32 / 255.0;
                let g = ((bits >>  8) & 0xff) as f32 / 255.0;
                let b = ( bits        & 0xff) as f32 / 255.0;
                let eng = engine();
                if let Some(model) = eng.models.get(handle) {
                    let position = [x as f32, y as f32, z as f32];
                    let scale = scale as f32;
                    let tint = [r, g, b, a];
                    let handle_bits = handle.to_bits();
                    // Static models go through the cached scene pipeline
                    // (alpha cutout, normal/MR maps, foliage wind +
                    // transmission, cutout shadows, planar reflections) —
                    // the old immediate path had none of that and used
                    // to render cutout foliage as opaque cards. Skinned
                    // models take the skinned cached draw and IGNORE the
                    // rotation — their joint matrices bake orientation,
                    // exactly as the old immediate fallback behaved.
                    if eng.renderer.cache_model_data(handle_bits, model) {
                        if eng.renderer.is_model_skinned(handle_bits) {
                            eng.renderer.draw_model_cached_skinned(
                                handle_bits, position, scale, tint,
                            );
                        } else {
                            eng.renderer.draw_model_cached_rotated(
                                handle_bits, position, scale, rot_y as f32, tint,
                            );
                        }
                    }
                }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_draw_model_rotated(_handle: f64, _x: f64, _y: f64, _z: f64, _scale: f64, _rot_y: f64, _color_packed_argb: f64) {
            $crate::ffi::feature_off_warn_once("bloom_draw_model_rotated", "models3d");
        }

        // bloom_draw_model_transform16 — EN-039. [gated: models3d]
        //
        // The immediate-mode twin of bloom_scene_set_transform16: a full
        // column-major 4x4, so an immediate draw can finally pitch and roll.
        // bloom_draw_model_rotated only takes a Y rotation, which is why the
        // shooter's gun cannot tilt with the aim.
        //
        // The ticket proposed routing this through the mesh scratch on the
        // grounds that "Perry can't pass 16 f64 args". It can:
        // bloom_scene_set_transform16 already passes 17 and works. Spelling the
        // matrix out keeps this STATELESS — no scratch to reset, no ordering
        // hazard between a reset and a draw — which is the same reasoning
        // recorded on the scene twin.
        //
        // SKINNED models are rejected rather than silently mis-drawn: their
        // joint matrices already bake world orientation, so a caller-supplied
        // model matrix would double-transform them. bloom_draw_model_rotated
        // has the same carve-out (it ignores rot_y for skinned).
        #[cfg(feature = "models3d")]
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn bloom_draw_model_transform16(
            handle: f64,
            m0: f64, m1: f64, m2: f64, m3: f64,
            m4: f64, m5: f64, m6: f64, m7: f64,
            m8: f64, m9: f64, m10: f64, m11: f64,
            m12: f64, m13: f64, m14: f64, m15: f64,
            color_packed_argb: f64,
        ) {
            $crate::ffi::guard("bloom_draw_model_transform16", move || {
                let bits = color_packed_argb as u32;
                let a = ((bits >> 24) & 0xff) as f32 / 255.0;
                let r = ((bits >> 16) & 0xff) as f32 / 255.0;
                let g = ((bits >>  8) & 0xff) as f32 / 255.0;
                let b = ( bits        & 0xff) as f32 / 255.0;
                let s = [
                    m0, m1, m2, m3,
                    m4, m5, m6, m7,
                    m8, m9, m10, m11,
                    m12, m13, m14, m15,
                ];
                let mut mat = [[0.0f32; 4]; 4];
                for col in 0..4 {
                    for row in 0..4 {
                        mat[col][row] = s[col * 4 + row] as f32;
                    }
                }
                let eng = engine();
                if let Some(model) = eng.models.get(handle) {
                    let handle_bits = handle.to_bits();
                    if eng.renderer.cache_model_data(handle_bits, model) {
                        if eng.renderer.is_model_skinned(handle_bits) {
                            return;   // see the note above
                        }
                        eng.renderer.draw_model_cached_transform(
                            handle_bits, mat, [r, g, b, a],
                        );
                    }
                }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn bloom_draw_model_transform16(
            _handle: f64,
            _m0: f64, _m1: f64, _m2: f64, _m3: f64,
            _m4: f64, _m5: f64, _m6: f64, _m7: f64,
            _m8: f64, _m9: f64, _m10: f64, _m11: f64,
            _m12: f64, _m13: f64, _m14: f64, _m15: f64,
            _color_packed_argb: f64,
        ) {
            $crate::ffi::feature_off_warn_once("bloom_draw_model_transform16", "models3d");
        }

        // bloom_unload_model  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_unload_model(handle: f64) {
            $crate::ffi::guard("bloom_unload_model", move || {
                let eng = engine();
                // a model still loading: its load stops, and what it made goes
                {
                    let $crate::engine::EngineState { ref mut async_models, ref mut models, ref mut renderer, .. } = *eng;
                    if async_models.cancel(handle, models, renderer) {
                        return;
                    }
                }
                // Evict cached GPU meshes (keyed by handle bits) before the
                // handle dies — without this the buffers leak and a slot-
                // reusing future model would render the stale geometry.
                eng.renderer.detach_model_virtual_geometry(handle.to_bits());
                eng.renderer.evict_model_cache(handle.to_bits());
                eng.renderer.release_model_textures(handle.to_bits());
                // The model's own textures go with it. They are most of a
                // model's memory, and unloading used to keep every one of
                // them. A scene node still showing one renders white, as
                // after `unloadTexture`: destroy a model's nodes first.
                let textures = eng.models.exclusive_texture_indices(handle);
                eng.models.unload_model(handle);
                for idx in textures {
                    // a texture other models share by content stays for them
                    eng.renderer.release_model_texture(idx);
                }
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_unload_model(_handle: f64) {
            $crate::ffi::feature_off_warn_once("bloom_unload_model", "models3d");
        }

        // Virtual geometry for games: request the mode before the window,
        // enable the page pool after it, attach a cooked .bgeo to a loaded
        // model, then draw placements. Every call returns 0 when it did
        // nothing, so a game can fall back to the ordinary draw.
        //
        // bloom_request_virtual_geometry  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_request_virtual_geometry() -> f64 {
            $crate::ffi::guard("bloom_request_virtual_geometry", move || {
                if $crate::renderer::Renderer::request_virtual_geometry() { 1.0 } else { 0.0 }
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_request_virtual_geometry() -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_request_virtual_geometry", "models3d");
            0.0
        }

        // bloom_enable_virtual_geometry  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_enable_virtual_geometry(pool_megabytes: f64) -> f64 {
            $crate::ffi::guard("bloom_enable_virtual_geometry", move || {
                // a size is the game's own and wins over the device class's; 0 takes the class's
                let megabytes = pool_megabytes.max(0.0) as u32;
                if megabytes > 0 {
                    $crate::quality_pins::pin($crate::quality_pins::Knob::VirtualGeometryPool);
                }
                match engine().renderer.enable_virtual_models(megabytes) {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("bloom: virtual geometry stays off: {error}");
                        0.0
                    }
                }
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_enable_virtual_geometry(_pool_megabytes: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_enable_virtual_geometry", "models3d");
            0.0
        }

        // bloom_model_attach_virtual_geometry  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_model_attach_virtual_geometry(handle: f64, path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_model_attach_virtual_geometry", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let resolved = bloom_resolve_asset_path(path);
                let eng = engine();
                if !eng.renderer.virtual_models_enabled() {
                    return 0.0;
                }
                let bytes = match std::fs::read(std::path::Path::new(resolved.as_ref())) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        eprintln!("bloom: virtual geometry archive '{path}': {error}");
                        return 0.0;
                    }
                };
                if eng.async_models.is_pending(handle) {
                    eprintln!(
                        "bloom: attachVirtualGeometry on a model still loading (loadModelAsync): \
                         refused; call it once isModelReady"
                    );
                    return 0.0;
                }
                let $crate::engine::EngineState { ref models, ref mut renderer, .. } = *eng;
                let Some(model) = models.get(handle) else {
                    return 0.0;
                };
                match renderer.attach_model_virtual_geometry(handle.to_bits(), model, bytes) {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("bloom: virtual geometry archive '{path}' not attached: {error}");
                        0.0
                    }
                }
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_model_attach_virtual_geometry(_handle: f64, _path_ptr: *const u8) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_model_attach_virtual_geometry", "models3d");
            0.0
        }

        // bloom_draw_model_virtual_transform16  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn bloom_draw_model_virtual_transform16(
            handle: f64,
            m0: f64, m1: f64, m2: f64, m3: f64,
            m4: f64, m5: f64, m6: f64, m7: f64,
            m8: f64, m9: f64, m10: f64, m11: f64,
            m12: f64, m13: f64, m14: f64, m15: f64,
            color_packed_argb: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_draw_model_virtual_transform16", move || {
                let bits = color_packed_argb as u32;
                let a = ((bits >> 24) & 0xff) as f32 / 255.0;
                let r = ((bits >> 16) & 0xff) as f32 / 255.0;
                let g = ((bits >>  8) & 0xff) as f32 / 255.0;
                let b = ( bits        & 0xff) as f32 / 255.0;
                let s = [
                    m0, m1, m2, m3,
                    m4, m5, m6, m7,
                    m8, m9, m10, m11,
                    m12, m13, m14, m15,
                ];
                let mut mat = [[0.0f32; 4]; 4];
                for col in 0..4 {
                    for row in 0..4 {
                        mat[col][row] = s[col * 4 + row] as f32;
                    }
                }
                if engine().renderer.draw_model_virtual(handle.to_bits(), mat, [r, g, b, a]) {
                    1.0
                } else {
                    0.0
                }
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn bloom_draw_model_virtual_transform16(
            _handle: f64,
            _m0: f64, _m1: f64, _m2: f64, _m3: f64,
            _m4: f64, _m5: f64, _m6: f64, _m7: f64,
            _m8: f64, _m9: f64, _m10: f64, _m11: f64,
            _m12: f64, _m13: f64, _m14: f64, _m15: f64,
            _color_packed_argb: f64,
        ) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_draw_model_virtual_transform16", "models3d");
            0.0
        }

        // bloom_set_virtual_geometry_error_pixels  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_set_virtual_geometry_error_pixels(pixels: f64) -> f64 {
            $crate::ffi::guard("bloom_set_virtual_geometry_error_pixels", move || {
                $crate::quality_pins::pin($crate::quality_pins::Knob::VirtualGeometryError);
                let renderer = &mut engine().renderer;
                renderer.set_virtual_model_error_pixels(pixels as f32);
                if renderer.virtual_models_enabled() { 1.0 } else { 0.0 }
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_set_virtual_geometry_error_pixels(_pixels: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_set_virtual_geometry_error_pixels", "models3d");
            0.0
        }

        // bloom_set_virtual_geometry_proxy_error  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_set_virtual_geometry_proxy_error(relative_error: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_virtual_geometry_proxy_error", move || {
                engine().renderer.set_virtual_model_proxy_error(relative_error as f32);
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_set_virtual_geometry_proxy_error(_relative_error: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_set_virtual_geometry_proxy_error", "models3d");
            0.0
        }

        // bloom_virtual_geometry_stat  [gated: models3d]
        // 0 resident bytes, 1 pool bytes, 2 resident pages, 3 placements last frame.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_virtual_geometry_stat(which: f64) -> f64 {
            $crate::ffi::guard("bloom_virtual_geometry_stat", move || {
                let stats = engine().renderer.virtual_model_stats();
                stats.get(which as usize).copied().unwrap_or(0.0)
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_virtual_geometry_stat(_which: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_virtual_geometry_stat", "models3d");
            0.0
        }

        // bloom_gen_mesh_cube  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_gen_mesh_cube(w: f64, h: f64, d: f64) -> f64 {
            $crate::ffi::guard("bloom_gen_mesh_cube", move || {
                engine().models.gen_mesh_cube(w as f32, h as f32, d as f32)
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_gen_mesh_cube(_w: f64, _h: f64, _d: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_gen_mesh_cube", "models3d");
            0.0
        }

        // bloom_gen_mesh_heightmap  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_gen_mesh_heightmap(image_handle: f64, size_x: f64, size_y: f64, size_z: f64) -> f64 {
            $crate::ffi::guard("bloom_gen_mesh_heightmap", move || {
                let eng = engine();
                if let Some(img) = eng.textures.images.get(image_handle) {
                    let data = img.data.clone();
                    let w = img.width;
                    let h = img.height;
                    eng.models.gen_mesh_heightmap(&data, w, h, size_x as f32, size_y as f32, size_z as f32)
                } else {
                    0.0
                }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_gen_mesh_heightmap(_image_handle: f64, _size_x: f64, _size_y: f64, _size_z: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_gen_mesh_heightmap", "models3d");
            0.0
        }

        // bloom_compile_material  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_compile_material(source_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_compile_material", move || {
                let source = $crate::string_header::str_from_header(source_ptr);
                match engine().renderer.compile_material(source) {
                    Ok(handle) => handle as f64,
                    Err(e) => {
                        eprintln!("[material] compile failed: {:?}", e);
                        0.0
                    }
                }
        })
        }

        // bloom_compile_material_refractive  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_compile_material_refractive(source_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_compile_material_refractive", move || {
                use $crate::renderer::material_pipeline::{FragmentProfile, Bucket};
                let source = $crate::string_header::str_from_header(source_ptr);
                match engine().renderer.compile_material_with_options(
                    source, FragmentProfile::Translucent, Bucket::Refractive, true, false,
                ) {
                    Ok(handle) => handle as f64,
                    Err(e) => { eprintln!("[refractive] compile failed: {:?}", e); 0.0 }
                }
        })
        }

        // bloom_compile_material_transparent  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_compile_material_transparent(source_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_compile_material_transparent", move || {
                use $crate::renderer::material_pipeline::{FragmentProfile, Bucket};
                let source = $crate::string_header::str_from_header(source_ptr);
                match engine().renderer.compile_material_with_options(
                    source, FragmentProfile::Translucent, Bucket::Transparent, false, false,
                ) {
                    Ok(handle) => handle as f64,
                    Err(e) => { eprintln!("[material] compile failed: {:?}", e); 0.0 }
                }
        })
        }

        // bloom_compile_material_additive  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_compile_material_additive(source_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_compile_material_additive", move || {
                use $crate::renderer::material_pipeline::{FragmentProfile, Bucket};
                let source = $crate::string_header::str_from_header(source_ptr);
                match engine().renderer.compile_material_with_options(
                    source, FragmentProfile::Translucent, Bucket::Additive, false, false,
                ) {
                    Ok(handle) => handle as f64,
                    Err(e) => { eprintln!("[material] compile failed: {:?}", e); 0.0 }
                }
        })
        }

        // bloom_compile_material_cutout  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_compile_material_cutout(source_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_compile_material_cutout", move || {
                use $crate::renderer::material_pipeline::{FragmentProfile, Bucket};
                let source = $crate::string_header::str_from_header(source_ptr);
                match engine().renderer.compile_material_with_options(
                    source, FragmentProfile::Opaque, Bucket::Cutout, false, false,
                ) {
                    Ok(handle) => handle as f64,
                    Err(e) => { eprintln!("[material] compile failed: {:?}", e); 0.0 }
                }
        })
        }

        // bloom_compile_material_instanced  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_compile_material_instanced(source_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_compile_material_instanced", move || {
                let source = $crate::string_header::str_from_header(source_ptr);
                match engine().renderer.compile_material_instanced(source) {
                    Ok(handle) => handle as f64,
                    Err(e) => { eprintln!("[material] instanced compile failed: {:?}", e); 0.0 }
                }
        })
        }

        // bloom_compile_material_instanced_bucket  [EN-026/027]
        // bucket: 0 = opaque, 1 = cutout, 2 = additive, 3 = transparent.
        // reads_scene: bind the scene colour/depth snapshot (soft particles).
        // The plain instanced compile above is hardcoded to opaque, which is
        // right for grass and wrong for the two things that most want
        // instancing: particles (additive) and decals (cutout).
        #[no_mangle]
        pub extern "C" fn bloom_compile_material_instanced_bucket(
            source_ptr: *const u8, bucket: f64, reads_scene: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_compile_material_instanced_bucket", move || {
                let source = $crate::string_header::str_from_header(source_ptr);
                match engine().renderer.compile_material_instanced_bucket(
                    source, bucket as u32, reads_scene != 0.0)
                {
                    Ok(handle) => handle as f64,
                    Err(e) => { eprintln!("[material] instanced compile failed: {:?}", e); 0.0 }
                }
        })
        }

        // bloom_submit_material_draw_instanced  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_submit_material_draw_instanced(
            material: f64, mesh_handle: f64, mesh_idx: f64,
            instance_buffer: f64, instance_count: f64,
        ) {
            $crate::ffi::guard("bloom_submit_material_draw_instanced", move || {
                let eng = engine();
                let handle_bits = mesh_handle.to_bits();
                if let Some(model) = eng.models.get(mesh_handle) {
                    eng.renderer.cache_model_data(handle_bits, model);
                }
                eng.renderer.submit_material_draw_instanced(
                    material as u32,
                    handle_bits,
                    mesh_idx as usize,
                    instance_buffer as u32,
                    instance_count as u32,
                );
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_submit_material_draw_instanced(_material: f64, _mesh_handle: f64, _mesh_idx: f64, _instance_buffer: f64, _instance_count: f64) {
            $crate::ffi::feature_off_warn_once("bloom_submit_material_draw_instanced", "models3d");
        }

        // bloom_submit_material_draw_instanced_at  [#767; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn bloom_submit_material_draw_instanced_at(
            material: f64, mesh_handle: f64, mesh_idx: f64,
            instance_buffer: f64, instance_count: f64,
            origin_x: f64, origin_y: f64, origin_z: f64, margin: f64,
        ) {
            $crate::ffi::guard("bloom_submit_material_draw_instanced_at", move || {
                let eng = engine();
                let handle_bits = mesh_handle.to_bits();
                if let Some(model) = eng.models.get(mesh_handle) {
                    eng.renderer.cache_model_data(handle_bits, model);
                }
                eng.renderer.submit_material_draw_instanced_at(
                    material as u32,
                    handle_bits,
                    mesh_idx as usize,
                    (instance_buffer as u32, instance_count as u32),
                    [origin_x as f32, origin_y as f32, origin_z as f32],
                    margin as f32,
                );
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn bloom_submit_material_draw_instanced_at(_material: f64, _mesh_handle: f64, _mesh_idx: f64, _instance_buffer: f64, _instance_count: f64, _origin_x: f64, _origin_y: f64, _origin_z: f64, _margin: f64) {
            $crate::ffi::feature_off_warn_once("bloom_submit_material_draw_instanced_at", "models3d");
        }

        #[no_mangle]
        pub extern "C" fn bloom_material_figure(handle: f64, begin: f64) {
            #[cfg(feature = "models3d")]
            $crate::ffi::guard("bloom_material_figure", move || {
                let eng = engine();
                if begin != 0.0 {
                    if let Some(model) = eng.models.get(handle) {
                        eng.renderer.cache_model_data(handle.to_bits(), model);
                    }
                    eng.renderer.begin_material_figure(handle.to_bits());
                } else {
                    eng.renderer.end_material_figure(handle.to_bits());
                }
            })
        }

        // bloom_draw_material  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_draw_material(
            material: f64,
            mesh_handle: f64,
            mesh_idx: f64,
            x: f64, y: f64, z: f64, scale: f64,
            r: f64, g: f64, b: f64, a: f64,
        ) {
            $crate::ffi::guard("bloom_draw_material", move || {
                let eng = engine();
                let handle_bits = mesh_handle.to_bits();
                if let Some(model) = eng.models.get(mesh_handle) {
                    eng.renderer.cache_model_data(handle_bits, model);
                }
                eng.renderer.submit_material_draw(
                    material as u32,
                    handle_bits,
                    mesh_idx as usize,
                    [x as f32, y as f32, z as f32],
                    scale as f32,
                    [(r / 255.0) as f32, (g / 255.0) as f32, (b / 255.0) as f32, (a / 255.0) as f32],
                );
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_draw_material(_material: f64, _mesh_handle: f64, _mesh_idx: f64, _x: f64, _y: f64, _z: f64, _scale: f64, _r: f64, _g: f64, _b: f64, _a: f64) {
            $crate::ffi::feature_off_warn_once("bloom_draw_material", "models3d");
        }

        // bloom_load_model_animation  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_load_model_animation(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_load_model_animation", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                engine().models.load_model_animation_file(std::path::Path::new(path))
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_load_model_animation(_path_ptr: *const u8) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_load_model_animation", "models3d");
            0.0
        }

        // bloom_instantiate_animation  [source: EN-055; gated: models3d]
        // A fresh animation INSTANCE (own mixer/joint state) over an
        // already-loaded clip set — clip data is Arc-shared, so N characters
        // no longer cost N GLB re-parses at load.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_instantiate_animation(src: f64) -> f64 {
            $crate::ffi::guard("bloom_instantiate_animation", move || {
                engine().models.instantiate_animation(src)
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_instantiate_animation(_src: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_instantiate_animation", "models3d");
            0.0
        }

        // bloom_free_animation — let an animation instance or a loaded clip
        // set go, with what the renderer keeps for it. 1 when it was live.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_free_animation(handle: f64) -> f64 {
            $crate::ffi::guard("bloom_free_animation", move || {
                let eng = engine();
                eng.renderer.forget_animation(handle.to_bits());
                if eng.models.free_animation(handle) { 1.0 } else { 0.0 }
            })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_free_animation(_handle: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_free_animation", "models3d");
            0.0
        }

        // bloom_update_model_animation  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_update_model_animation(handle: f64, anim_index: f64, time: f64, scale: f64, px: f64, py: f64, pz: f64, rot_y: f64) {
            $crate::ffi::guard("bloom_update_model_animation", move || {
                // Take a single Y-axis angle (radians) instead of sin/cos, so the
                // engine reconstructs both with full precision + correct signs.
                // Older callers that passed (rot_sin, rot_cos) hit a Perry-ARM64
                // 9th-arg garbling bug AND a sqrt(1-sin²) workaround that lost
                // the sign of cos — model rotation was correct only on half the
                // circle. 8-arg signature dodges both issues. Matches macOS.
                let eng = engine();
                $crate::anim_morph::sample_and_stage(
                    &mut eng.models, &mut eng.renderer, handle, anim_index as usize,
                    time as f32, scale as f32, [px as f32, py as f32, pz as f32], rot_y as f32,
                );
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_update_model_animation(_handle: f64, _anim_index: f64, _time: f64, _scale: f64, _px: f64, _py: f64, _pz: f64, _rot_y: f64) {
            $crate::ffi::feature_off_warn_once("bloom_update_model_animation", "models3d");
        }

        // bloom_create_mesh  [source: curated; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_create_mesh(vertex_ptr: *const f64, vertex_count: f64, index_ptr: *const f64, index_count: f64) -> f64 {
            $crate::ffi::guard("bloom_create_mesh", move || {
                // Perry arrays are pointers to inline f64 data (8-byte ArrayHeader
                // skipped by the compiler before the call) — see perry-codegen
                // lower_call/extern_func.rs. Reading f32/u32 here was a latent
                // misread on windows/android/ios/tvos before the FFI unification.
                if vertex_ptr.is_null() || index_ptr.is_null() { return 0.0; }
                let vcount = vertex_count as usize;
                let icount = index_count as usize;
                let vertex_f64 = unsafe { std::slice::from_raw_parts(vertex_ptr, vcount * 12) };
                let index_f64 = unsafe { std::slice::from_raw_parts(index_ptr, icount) };
                let vertices: Vec<f32> = vertex_f64.iter().map(|&v| v as f32).collect();
                let indices: Vec<u32> = index_f64.iter().map(|&v| v as u32).collect();
                engine().models.create_mesh(&vertices, &indices)
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_create_mesh(_vertex_ptr: *const f64, _vertex_count: f64, _index_ptr: *const f64, _index_count: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_create_mesh", "models3d");
            0.0
        }

        // Array-free mesh upload (Perry 0.5.1171 rejects number[] -> i64 pointer
        // params; see ModelManager::scratch_f32). Push the 12-float vertex
        // records + u32 indices one scalar at a time (all-f64 ABI), then build.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_mesh_scratch_reset() {
            $crate::ffi::guard("bloom_mesh_scratch_reset", move || {
                engine().models.mesh_scratch_reset();
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_mesh_scratch_reset() {
            $crate::ffi::feature_off_warn_once("bloom_mesh_scratch_reset", "models3d");
        }

        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_mesh_scratch_push_f32(v: f64) {
            $crate::ffi::guard("bloom_mesh_scratch_push_f32", move || {
                engine().models.mesh_scratch_push_f32(v as f32);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_mesh_scratch_push_f32(_v: f64) {
            $crate::ffi::feature_off_warn_once("bloom_mesh_scratch_push_f32", "models3d");
        }

        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_mesh_scratch_push_u32(v: f64) {
            $crate::ffi::guard("bloom_mesh_scratch_push_u32", move || {
                engine().models.mesh_scratch_push_u32(v as u32);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_mesh_scratch_push_u32(_v: f64) {
            $crate::ffi::feature_off_warn_once("bloom_mesh_scratch_push_u32", "models3d");
        }

        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_create_mesh_scratch(vertex_count: f64, index_count: f64) -> f64 {
            $crate::ffi::guard("bloom_create_mesh_scratch", move || {
                engine().models.create_mesh_from_scratch(vertex_count as u32, index_count as u32)
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_create_mesh_scratch(_vertex_count: f64, _index_count: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_create_mesh_scratch", "models3d");
            0.0
        }

        // Array-free scene-geometry upload. Same motivation as the mesh scratch
        // above: `bloom_scene_update_geometry` takes `i64` pointers, which
        // Perry cannot produce from a `number[]`. Push the vertex floats and
        // u32 indices through the mesh scratch, then re-upload them into an
        // existing scene node (the editor's terrain re-meshes every brush
        // stroke this way).
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_scene_update_geometry_scratch(
            handle: f64,
            vertex_count: f64,
            index_count: f64,
        ) {
            $crate::ffi::guard("bloom_scene_update_geometry_scratch", move || {
                let taken = engine()
                    .models
                    .take_scratch_geometry(vertex_count as u32, index_count as u32);
                let (vert_floats, indices) = match taken {
                    Some(v) => v,
                    None => return,
                };
                let nv = vertex_count as usize;
                let mut vertices = Vec::with_capacity(nv);
                for i in 0..nv {
                    let base = i * 12;
                    vertices.push($crate::renderer::Vertex3D {
                        position: [vert_floats[base], vert_floats[base + 1], vert_floats[base + 2]],
                        normal: [vert_floats[base + 3], vert_floats[base + 4], vert_floats[base + 5]],
                        color: [
                            vert_floats[base + 6],
                            vert_floats[base + 7],
                            vert_floats[base + 8],
                            vert_floats[base + 9],
                        ],
                        uv: [vert_floats[base + 10], vert_floats[base + 11]],
                        joints: [0.0; 4],
                        weights: [0.0; 4],
                        tangent: [0.0; 4],
                    });
                }
                engine().scene.update_geometry(handle, vertices, indices);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_scene_update_geometry_scratch(
            _handle: f64,
            _vertex_count: f64,
            _index_count: f64,
        ) {
            $crate::ffi::feature_off_warn_once("bloom_scene_update_geometry_scratch", "models3d");
        }

        // bloom_get_model_mesh_count  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_mesh_count(handle: f64) -> f64 {
            $crate::ffi::guard("bloom_get_model_mesh_count", move || {
                engine().async_models.read_while_loading(handle, "getModelMeshCount");
                match engine().models.get(handle) {
                    Some(model) => model.meshes.len() as f64,
                    None => 0.0,
                }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_mesh_count(_handle: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_get_model_mesh_count", "models3d");
            0.0
        }

        // bloom_get_model_material_count  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_material_count(handle: f64) -> f64 {
            $crate::ffi::guard("bloom_get_model_material_count", move || {
                engine().async_models.read_while_loading(handle, "getModelMaterialCount");
                match engine().models.get(handle) {
                    Some(model) => model.meshes.len() as f64,
                    None => 0.0,
                }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_material_count(_handle: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_get_model_material_count", "models3d");
            0.0
        }

        // bloom_get_model_bounds_min_x  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_bounds_min_x(model_handle: f64) -> f64 {
            $crate::ffi::guard("bloom_get_model_bounds_min_x", move || {
                engine().async_models.read_while_loading(model_handle, "getModelBounds");
                engine().models.get_bounds(model_handle).0[0] as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_bounds_min_x(_model_handle: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_get_model_bounds_min_x", "models3d");
            0.0
        }

        // bloom_get_model_bounds_min_y  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_bounds_min_y(model_handle: f64) -> f64 {
            $crate::ffi::guard("bloom_get_model_bounds_min_y", move || {
                engine().async_models.read_while_loading(model_handle, "getModelBounds");
                engine().models.get_bounds(model_handle).0[1] as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_bounds_min_y(_model_handle: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_get_model_bounds_min_y", "models3d");
            0.0
        }

        // bloom_get_model_bounds_min_z  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_bounds_min_z(model_handle: f64) -> f64 {
            $crate::ffi::guard("bloom_get_model_bounds_min_z", move || {
                engine().async_models.read_while_loading(model_handle, "getModelBounds");
                engine().models.get_bounds(model_handle).0[2] as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_bounds_min_z(_model_handle: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_get_model_bounds_min_z", "models3d");
            0.0
        }

        // bloom_get_model_bounds_max_x  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_bounds_max_x(model_handle: f64) -> f64 {
            $crate::ffi::guard("bloom_get_model_bounds_max_x", move || {
                engine().async_models.read_while_loading(model_handle, "getModelBounds");
                engine().models.get_bounds(model_handle).1[0] as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_bounds_max_x(_model_handle: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_get_model_bounds_max_x", "models3d");
            0.0
        }

        // bloom_get_model_bounds_max_y  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_bounds_max_y(model_handle: f64) -> f64 {
            $crate::ffi::guard("bloom_get_model_bounds_max_y", move || {
                engine().async_models.read_while_loading(model_handle, "getModelBounds");
                engine().models.get_bounds(model_handle).1[1] as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_bounds_max_y(_model_handle: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_get_model_bounds_max_y", "models3d");
            0.0
        }

        // bloom_get_model_bounds_max_z  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_bounds_max_z(model_handle: f64) -> f64 {
            $crate::ffi::guard("bloom_get_model_bounds_max_z", move || {
                engine().async_models.read_while_loading(model_handle, "getModelBounds");
                engine().models.get_bounds(model_handle).1[2] as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_get_model_bounds_max_z(_model_handle: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_get_model_bounds_max_z", "models3d");
            0.0
        }

        // bloom_gen_mesh_spline_ribbon  [source: curated; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_gen_mesh_spline_ribbon(points_ptr: *const f64, point_count: f64, widths_ptr: *const f64, width_count: f64) -> f64 {
            $crate::ffi::guard("bloom_gen_mesh_spline_ribbon", move || {
                // Perry arrays are f64 buffers (see bloom_create_mesh note).
                if points_ptr.is_null() || widths_ptr.is_null() { return 0.0; }
                let n = point_count as usize;
                let wn = width_count as usize;
                let points_f64 = unsafe { std::slice::from_raw_parts(points_ptr, n * 3) };
                let widths_f64 = unsafe { std::slice::from_raw_parts(widths_ptr, wn) };
                let points: Vec<f32> = points_f64.iter().map(|&v| v as f32).collect();
                let widths: Vec<f32> = widths_f64.iter().map(|&v| v as f32).collect();
                engine().models.gen_mesh_spline_ribbon(&points, &widths)
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_gen_mesh_spline_ribbon(_points_ptr: *const f64, _point_count: f64, _widths_ptr: *const f64, _width_count: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_gen_mesh_spline_ribbon", "models3d");
            0.0
        }

        // Array-free spline ribbon. Same reason as the mesh scratch above: the
        // pointer form is unreachable from TypeScript (Perry won't pass a
        // `number[]` into an i64 param). Push `point_count * 3` position floats
        // followed by `width_count` width floats into the mesh scratch, then
        // call this.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_gen_mesh_spline_ribbon_scratch(point_count: f64, width_count: f64) -> f64 {
            $crate::ffi::guard("bloom_gen_mesh_spline_ribbon_scratch", move || {
                let n = point_count as usize;
                let wn = width_count as usize;
                let scratch = engine().models.scratch_floats();
                if n < 2 || wn == 0 || scratch.len() < n * 3 + wn {
                    return 0.0;
                }
                let points: Vec<f32> = scratch[..n * 3].to_vec();
                let widths: Vec<f32> = scratch[n * 3..n * 3 + wn].to_vec();
                engine().models.gen_mesh_spline_ribbon(&points, &widths)
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_gen_mesh_spline_ribbon_scratch(_point_count: f64, _width_count: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_gen_mesh_spline_ribbon_scratch", "models3d");
            0.0
        }

        // bloom_stage_model  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_stage_model(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_stage_model", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                let data = match std::fs::read(path) {
                    Ok(d) => d,
                    Err(_) => return 0.0,
                };
                match $crate::models::load_gltf_staged(&data) {
                    Some(mut staged) => {
                        let path = std::path::Path::new(path);
                        staged.file = $crate::renderer::model_cost::model_file_to_keep(path);
                        $crate::staging::stage_model(staged)
                    }
                    None => 0.0,
                }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_stage_model(_path_ptr: *const u8) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_stage_model", "models3d");
            0.0
        }

        // bloom_commit_model  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_commit_model(staging_handle: f64) -> f64 {
            $crate::ffi::guard("bloom_commit_model", move || {
                let staged = match $crate::staging::take_model(staging_handle) {
                    Some(s) => s,
                    None => return 0.0,
                };
                let eng = engine();
                // Normal maps must go through the kind-aware registration
                // (linear space + LEADR mips) or the committed model shades
                // visibly flatter than the same GLB through loadModel.
                let mut tex_map: Vec<u32> = Vec::with_capacity(staged.textures.len());
                for tex in &staged.textures {
                    tex_map.push(tex.register(&mut eng.renderer));
                    $crate::upload_gate::relieve(&eng.renderer.device, &eng.renderer.queue);
                }
                eng.renderer.note_model_textures(&tex_map);
                let (mut model, file) = (staged.model, staged.file);
                // Remap EVERY texture slot, not just the base colour — this
                // used to drop normal/MR/emissive/occlusion references on the
                // floor (the round-5 "stale aux-texture remap" bug), which
                // silently stripped the SH-046 character maps on any model
                // loaded through the staged path.
                let remap = |idx: &mut Option<u32>| {
                    if let Some(i) = *idx {
                        let s = i as usize;
                        *idx = if s > 0 && s <= tex_map.len() {
                            Some(tex_map[s - 1])
                        } else {
                            None
                        };
                    }
                };
                // (the layered-material ones too: clearcoat, sheen, ... kept
                // their staged index and drew some other texture)
                // (a primitive placed many times stays one shared mesh)
                model.map_texture_indices(remap);
                model.release_cpu_geometry(&eng.renderer);
                let handle = eng.models.models.alloc(model);
                eng.renderer.note_model_file_name(handle, file);
                handle
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_commit_model(_staging_handle: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_commit_model", "models3d");
            0.0
        }

        // bloom_compile_material_from_file  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_compile_material_from_file(
            path_ptr: *const u8,
            bucket_kind: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_compile_material_from_file", move || {
                use $crate::renderer::material_pipeline::{FragmentProfile, Bucket};
                let path = $crate::string_header::str_from_header(path_ptr);
                // Every other asset loader routes through the platform's
                // resolve hook; this one read the raw relative path straight
                // off the working directory, which is only the asset root on
                // the desktop hosts. On iOS the CWD is not the app bundle, so
                // every from-file material failed to canonicalize and the whole
                // scene lost its shaders.
                let path: &str = &bloom_resolve_asset_path(path);
                let (profile, bucket, reads_scene) = match bucket_kind as u32 {
                    0 => (FragmentProfile::Opaque,      Bucket::Opaque,      false),
                    1 => (FragmentProfile::Translucent, Bucket::Transparent, false),
                    2 => (FragmentProfile::Translucent, Bucket::Refractive,  true),
                    3 => (FragmentProfile::Translucent, Bucket::Additive,    false),
                    4 => (FragmentProfile::Opaque,      Bucket::Cutout,      false),
                    _ => {
                        eprintln!("[material] from_file: unknown bucket_kind {bucket_kind}");
                        return 0.0;
                    }
                };
                match engine().renderer.compile_material_from_file(
                    std::path::Path::new(path), profile, bucket, reads_scene,
                ) {
                    Ok(handle) => handle as f64,
                    Err(e) => { eprintln!("[material] from_file failed: {e}"); 0.0 }
                }
        })
        }

        // bloom_set_material_params_scratch — params arrive via the mesh
        // scratch (bloom_mesh_scratch_reset + push_f32 × N) instead of the
        // pointer param below, which Perry 0.5.x rejects for JS arrays.
        // Same idiom as bloom_create_instance_buffer_scratch. ≤ 64 floats.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_params_scratch(handle: f64, param_count: f64) -> f64 {
            $crate::ffi::guard("bloom_set_material_params_scratch", move || {
                let eng = engine();
                let count = param_count as usize;
                if count > 64 {
                    eprintln!("[material] set_material_params_scratch: param_count {} > 64 (256-byte UBO cap)", count);
                    return 0.0;
                }
                if eng.models.scratch_f32.len() < count { return 0.0; }
                let mut bytes = vec![0u8; count * 4];
                for i in 0..count {
                    bytes[i*4..i*4+4].copy_from_slice(&eng.models.scratch_f32[i].to_le_bytes());
                }
                eng.models.mesh_scratch_reset();
                if let Err(e) = eng.renderer.material_system.set_user_params(
                    &eng.renderer.device, &eng.renderer.queue,
                    handle as u32, &bytes,
                ) {
                    eprintln!("[material] set_material_params_scratch failed: {}", e);
                    return 0.0;
                }
                1.0
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_params_scratch(_handle: f64, _param_count: f64) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_set_material_params_scratch", "models3d");
            0.0
        }

        // bloom_set_material_params  [source: linux; gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_params(
            handle: f64,
            params_ptr: *const f64,
            param_count: f64,
        ) {
            $crate::ffi::guard("bloom_set_material_params", move || {
                let count = param_count as usize;
                if count > 64 {
                    eprintln!("[material] set_material_params: param_count {} > 64 (256-byte UBO cap)", count);
                    return;
                }
                let mut bytes = vec![0u8; count * 4];
                if !params_ptr.is_null() && count > 0 {
                    let slots = unsafe { std::slice::from_raw_parts(params_ptr, count) };
                    for (i, &v) in slots.iter().enumerate() {
                        let f = v as f32;
                        bytes[i*4..i*4+4].copy_from_slice(&f.to_le_bytes());
                    }
                }
                let eng = engine();
                if let Err(e) = eng.renderer.material_system.set_user_params(
                    &eng.renderer.device, &eng.renderer.queue,
                    handle as u32, &bytes,
                ) {
                    eprintln!("[material] set_material_params failed: {}", e);
                }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_params(_handle: f64, _params_ptr: *const f64, _param_count: f64) {
            $crate::ffi::feature_off_warn_once("bloom_set_material_params", "models3d");
        }

        // ==================================================================
        // EN-028 — animation mixer (crossfade + masked layer + root motion)
        // EN-033 — bone sockets
        //
        // All numeric ABI, <= 8 f64 args per call (the 9th arg garbles on
        // Perry/ARM64 — see bloom_update_model_animation's note).
        // ==================================================================

        // bloom_anim_play  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_play(handle: f64, clip: f64, fade: f64, speed: f64, looping: f64) {
            $crate::ffi::guard("bloom_anim_play", move || {
                engine().models.anim_play(
                    handle, clip as usize, fade as f32, speed as f32, looping != 0.0);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_play(_h: f64, _c: f64, _f: f64, _s: f64, _l: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_play", "models3d");
        }

        // bloom_anim_set_layer  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_layer(handle: f64, clip: f64, weight: f64, mask_root: f64, speed: f64, looping: f64) {
            $crate::ffi::guard("bloom_anim_set_layer", move || {
                engine().models.anim_set_layer(
                    handle, clip as i32, weight as f32, mask_root as i32,
                    speed as f32, looping != 0.0);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_layer(_h: f64, _c: f64, _w: f64, _m: f64, _s: f64, _l: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_layer", "models3d");
        }

        // bloom_anim_set_root_motion  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_root_motion(handle: f64, on: f64) {
            $crate::ffi::guard("bloom_anim_set_root_motion", move || {
                engine().models.anim_set_root_motion(handle, on != 0.0);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_root_motion(_h: f64, _o: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_root_motion", "models3d");
        }

        // bloom_anim_update  [gated: models3d]
        // Advances every clock on the model by dt, rebuilds the blended pose,
        // and uploads the joint matrices — the mixer-driven replacement for
        // bloom_update_model_animation (which stays for single-clip callers).
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_update(handle: f64, dt: f64, scale: f64, px: f64, py: f64, pz: f64, rot_y: f64) {
            $crate::ffi::guard("bloom_anim_update", move || {
                let rot_y_f = rot_y as f32;
                let rot_sin = rot_y_f.sin();
                let rot_cos = rot_y_f.cos();
                let anim_clock = $crate::app_services::device_info::anim_clock();
                let eng = engine();
                eng.models.advance_and_update(handle, dt as f32);
                if let Some(anim) = eng.models.get_animation(handle) {
                    if !anim.joint_matrices.is_empty() {
                        // PT-7: anim handle = prev-palette pairing key.
                        eng.renderer.set_joint_matrices_scaled(
                            handle.to_bits(), &anim.joint_matrices, scale as f32,
                            [px as f32, py as f32, pz as f32], rot_sin, rot_cos);
                        $crate::anim_morph::stage_weights(&mut eng.models, &mut eng.renderer, handle);
                    }
                }
                $crate::app_services::device_info::anim_done(anim_clock);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_update(_h: f64, _d: f64, _s: f64, _x: f64, _y: f64, _z: f64, _r: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_update", "models3d");
        }

        // bloom_anim_update_matrix  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_update_matrix(
            handle: f64, dt: f64,
            m0: f64, m1: f64, m2: f64, m3: f64, m4: f64, m5: f64, m6: f64, m7: f64,
            m8: f64, m9: f64, m10: f64, m11: f64, m12: f64, m13: f64, m14: f64, m15: f64,
        ) {
            $crate::ffi::guard("bloom_anim_update_matrix", move || {
                let model = [
                    [m0 as f32, m1 as f32, m2 as f32, m3 as f32],
                    [m4 as f32, m5 as f32, m6 as f32, m7 as f32],
                    [m8 as f32, m9 as f32, m10 as f32, m11 as f32],
                    [m12 as f32, m13 as f32, m14 as f32, m15 as f32],
                ];
                let anim_clock = $crate::app_services::device_info::anim_clock();
                let eng = engine();
                eng.models.advance_and_update(handle, dt as f32);
                if let Some(anim) = eng.models.get_animation(handle) {
                    if !anim.joint_matrices.is_empty() {
                        eng.renderer.set_joint_matrices_transformed(
                            handle.to_bits(), &anim.joint_matrices, model);
                        $crate::anim_morph::stage_weights(&mut eng.models, &mut eng.renderer, handle);
                    }
                }
                $crate::app_services::device_info::anim_done(anim_clock);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_update_matrix(
            _h: f64, _d: f64,
            _m0: f64, _m1: f64, _m2: f64, _m3: f64, _m4: f64, _m5: f64, _m6: f64, _m7: f64,
            _m8: f64, _m9: f64, _m10: f64, _m11: f64, _m12: f64, _m13: f64, _m14: f64, _m15: f64,
        ) {
            $crate::ffi::feature_off_warn_once("bloom_anim_update_matrix", "models3d");
        }

        // bloom_anim_finished  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_finished(handle: f64) -> f64 {
            $crate::ffi::guard("bloom_anim_finished", move || {
                if engine().models.anim_finished(handle) { 1.0 } else { 0.0 }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_finished(_h: f64) -> f64 { 1.0 }

        // bloom_anim_clip_duration  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_clip_duration(handle: f64, clip: f64) -> f64 {
            $crate::ffi::guard("bloom_anim_clip_duration", move || {
                engine().models.anim_clip_duration(handle, clip as usize) as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_clip_duration(_h: f64, _c: f64) -> f64 { 0.0 }

        // bloom_anim_root_delta  [gated: models3d]  axis: 0=x 1=y 2=z
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_root_delta(handle: f64, axis: f64) -> f64 {
            $crate::ffi::guard("bloom_anim_root_delta", move || {
                let d = engine().models.anim_root_delta(handle);
                let i = axis as usize;
                if i < 3 { d[i] as f64 } else { 0.0 }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_root_delta(_h: f64, _a: f64) -> f64 { 0.0 }

        // bloom_anim_set_blend  [gated: models3d]  EN-064
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_blend(handle: f64, slot: f64, clip: f64, weight: f64) {
            $crate::ffi::guard("bloom_anim_set_blend", move || {
                engine().models.anim_set_blend(handle, slot as usize, clip as i32, weight as f32);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_blend(_handle: f64, _slot: f64, _clip: f64, _weight: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_blend", "models3d");
        }

        // bloom_anim_set_joint_rotation  [gated: models3d]  EN-064
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_joint_rotation(handle: f64, slot: f64, joint: f64, ax: f64, ay: f64, az: f64, angle: f64) {
            $crate::ffi::guard("bloom_anim_set_joint_rotation", move || {
                engine().models.anim_set_joint_rotation(
                    handle, slot as usize, joint as i32,
                    [ax as f32, ay as f32, az as f32], angle as f32);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_joint_rotation(_handle: f64, _slot: f64, _joint: f64, _ax: f64, _ay: f64, _az: f64, _angle: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_joint_rotation", "models3d");
        }

        // bloom_anim_set_ik  [gated: models3d]  EN-064
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_ik(handle: f64, slot: f64, end_joint: f64, tx: f64, ty: f64, tz: f64, weight: f64, keep_rot: f64) {
            $crate::ffi::guard("bloom_anim_set_ik", move || {
                engine().models.anim_set_ik(
                    handle, slot as usize, end_joint as i32,
                    [tx as f32, ty as f32, tz as f32], weight as f32, keep_rot != 0.0);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_ik(_handle: f64, _slot: f64, _end_joint: f64, _tx: f64, _ty: f64, _tz: f64, _weight: f64, _keep_rot: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_ik", "models3d");
        }

        // bloom_anim_set_ik_pole  [gated: models3d]  EN-064
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_ik_pole(handle: f64, slot: f64, px: f64, py: f64, pz: f64, on: f64) {
            $crate::ffi::guard("bloom_anim_set_ik_pole", move || {
                engine().models.anim_set_ik_pole(
                    handle, slot as usize, [px as f32, py as f32, pz as f32], on != 0.0);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_ik_pole(_handle: f64, _slot: f64, _px: f64, _py: f64, _pz: f64, _on: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_ik_pole", "models3d");
        }

        // bloom_anim_set_blend_sync  [gated: models3d]  gait: phase-bound blends, clip rates, foot locks
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_blend_sync(handle: f64, slot: f64, of: f64, phase: f64, cycles: f64) {
            $crate::ffi::guard("bloom_anim_set_blend_sync", move || {
                engine().models.anim_set_blend_sync(handle, slot as usize, of as i32, phase as f32, cycles as f32);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_blend_sync(_handle: f64, _slot: f64, _of: f64, _phase: f64, _cycles: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_blend_sync", "models3d");
        }

        // bloom_anim_set_clip_rate  [gated: models3d]  gait: phase-bound blends, clip rates, foot locks
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_clip_rate(handle: f64, slot: f64, clip: f64, rate: f64) {
            $crate::ffi::guard("bloom_anim_set_clip_rate", move || {
                engine().models.anim_set_clip_rate(handle, slot as usize, clip as i32, rate as f32);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_clip_rate(_handle: f64, _slot: f64, _clip: f64, _rate: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_clip_rate", "models3d");
        }

        // bloom_anim_set_foot_place  [gated: models3d]  gait: phase-bound blends, clip rates, foot locks
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_foot_place(handle: f64, dt: f64, scale: f64, px: f64, py: f64, pz: f64, rot_y: f64) {
            $crate::ffi::guard("bloom_anim_set_foot_place", move || {
                engine().models.anim_set_foot_place(handle, dt as f32, scale as f32, [px as f32, py as f32, pz as f32], rot_y as f32);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_foot_place(_handle: f64, _dt: f64, _scale: f64, _px: f64, _py: f64, _pz: f64, _rot_y: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_foot_place", "models3d");
        }

        // bloom_anim_set_foot_lock  [gated: models3d]  gait: phase-bound blends, clip rates, foot locks
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_foot_lock(handle: f64, slot: f64, end_joint: f64, planted: f64, max_dist: f64, blend: f64, lift: f64) {
            $crate::ffi::guard("bloom_anim_set_foot_lock", move || {
                engine().models.anim_set_foot_lock(handle, slot as usize, end_joint as i32, planted != 0.0, max_dist as f32, blend as f32, lift as f32);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_foot_lock(_handle: f64, _slot: f64, _end_joint: f64, _planted: f64, _max_dist: f64, _blend: f64, _lift: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_foot_lock", "models3d");
        }

        // bloom_anim_set_foot_pivot  [gated: models3d]  gait: a planted foot turned on its spot
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_foot_pivot(handle: f64, slot: f64, twist: f64) {
            $crate::ffi::guard("bloom_anim_set_foot_pivot", move || {
                engine().models.anim_set_foot_pivot(handle, slot as usize, twist as f32);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_foot_pivot(_handle: f64, _slot: f64, _twist: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_foot_pivot", "models3d");
        }

        // bloom_anim_joint_info  [gated: models3d]  gait: phase-bound blends, clip rates, foot locks
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_joint_info(handle: f64, joint: f64, which: f64) -> f64 {
            $crate::ffi::guard("bloom_anim_joint_info", move || {
                engine().models.anim_joint_info(handle, joint as i32, which as u32) as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_joint_info(_handle: f64, _joint: f64, _which: f64) -> f64 {
            -1.0
        }

        // bloom_anim_time  [gated: models3d]  EN-064
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_time(handle: f64, which: f64) -> f64 {
            $crate::ffi::guard("bloom_anim_time", move || {
                engine().models.anim_time(handle, which as u32) as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_time(_handle: f64, _which: f64) -> f64 { 0.0 }

        // bloom_anim_seek  [gated: models3d]
        // which: 0 base clip seconds, 1 layer seconds, 2 base phase 0..1.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_seek(handle: f64, which: f64, t: f64) {
            $crate::ffi::guard("bloom_anim_seek", move || {
                engine().models.anim_seek(handle, which as u32, t as f32);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_seek(_handle: f64, _which: f64, _t: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_seek", "models3d");
        }

        // bloom_anim_restart  [gated: models3d]
        // The base clip again from 0, crossfading over `fade` seconds.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_restart(handle: f64, fade: f64) {
            $crate::ffi::guard("bloom_anim_restart", move || {
                engine().models.anim_restart(handle, fade as f32);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_restart(_handle: f64, _fade: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_restart", "models3d");
        }

        // bloom_model_find_joint  [gated: models3d]
        // Load-time only (it parses a string) — cache the index, per
        // perry-quirks #5.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_model_find_joint(handle: f64, name_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_model_find_joint", move || {
                engine().async_models.read_while_loading(handle, "findJoint");
                let name = $crate::string_header::str_from_header(name_ptr);
                engine().models.find_joint(handle, &name) as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_model_find_joint(_h: f64, _n: *const u8) -> f64 { -1.0 }

        // ---- Morph targets (docs/morph-targets.md) -----------------------
        // Slots are model-level, by target name across all meshes; the
        // weights are per animation instance and staged with its pose by
        // bloom_anim_update (and the other posing calls).

        // bloom_model_morph_count  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_model_morph_count(model: f64) -> f64 {
            $crate::ffi::guard("bloom_model_morph_count", move || {
                engine().async_models.read_while_loading(model, "modelMorphCount");
                engine().models.model_morph_count(model) as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_model_morph_count(_m: f64) -> f64 { 0.0 }

        // bloom_model_morph_index  [gated: models3d]
        // Load-time only (it compares strings): cache the index.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_model_morph_index(model: f64, name_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_model_morph_index", move || {
                engine().async_models.read_while_loading(model, "modelMorphIndex");
                let name = $crate::string_header::str_from_header(name_ptr);
                engine().models.model_morph_index(model, &name) as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_model_morph_index(_m: f64, _n: *const u8) -> f64 { -1.0 }

        // bloom_anim_set_morph_weight  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_morph_weight(handle: f64, index: f64, weight: f64) {
            $crate::ffi::guard("bloom_anim_set_morph_weight", move || {
                if index >= 0.0 {
                    engine().models.anim_set_morph_weight(handle, index as usize, weight as f32);
                }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_morph_weight(_h: f64, _i: f64, _w: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_morph_weight", "models3d");
        }

        // bloom_anim_set_morph_weights  [gated: models3d]
        // Up to five consecutive slots from `first` in one call (8 scalar
        // arguments: the most Perry passes safely on ARM64).
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_morph_weights(handle: f64, first: f64, count: f64, w0: f64, w1: f64, w2: f64, w3: f64, w4: f64) {
            $crate::ffi::guard("bloom_anim_set_morph_weights", move || {
                if first >= 0.0 {
                    let all = [w0 as f32, w1 as f32, w2 as f32, w3 as f32, w4 as f32];
                    let n = (count.max(0.0) as usize).min(5);
                    engine().models.anim_set_morph_weights(handle, first as usize, &all[..n]);
                }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_set_morph_weights(_h: f64, _f: f64, _c: f64, _w0: f64, _w1: f64, _w2: f64, _w3: f64, _w4: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_set_morph_weights", "models3d");
        }

        // bloom_anim_clear_morphs  [gated: models3d]
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_clear_morphs(handle: f64) {
            $crate::ffi::guard("bloom_anim_clear_morphs", move || {
                engine().models.anim_clear_morphs(handle);
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_clear_morphs(_h: f64) {
            $crate::ffi::feature_off_warn_once("bloom_anim_clear_morphs", "models3d");
        }

        // bloom_anim_morph_weight  [gated: models3d]
        // The weight a slot is drawn with: clips plus the game's, clamped.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_anim_morph_weight(handle: f64, index: f64) -> f64 {
            $crate::ffi::guard("bloom_anim_morph_weight", move || {
                if index < 0.0 { return 0.0; }
                engine().models.anim_morph_weight(handle, index as usize) as f64
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_anim_morph_weight(_h: f64, _i: f64) -> f64 { 0.0 }

        // bloom_model_joint_world  [gated: models3d]
        // Model-space 4x4 of a joint, column-major, component 0..15.
        // Translation is components 12/13/14. The caller applies the same
        // (scale, position, yaw) it passed to bloom_anim_update to lift this
        // into world space — the engine deliberately does not, so a socket
        // costs no extra state.
        #[cfg(feature = "models3d")]
        #[no_mangle]
        pub extern "C" fn bloom_model_joint_world(handle: f64, joint: f64, comp: f64) -> f64 {
            $crate::ffi::guard("bloom_model_joint_world", move || {
                engine().async_models.read_while_loading(handle, "jointWorld");
                let j = joint as i64;
                let c = comp as usize;
                if j < 0 || c > 15 { return 0.0; }
                match engine().models.joint_world(handle, j as usize) {
                    Some(m) => m[c / 4][c % 4] as f64,
                    None => 0.0,
                }
        })
        }
        #[cfg(not(feature = "models3d"))]
        #[no_mangle]
        pub extern "C" fn bloom_model_joint_world(_h: f64, _j: f64, _c: f64) -> f64 { 0.0 }

    };
}
