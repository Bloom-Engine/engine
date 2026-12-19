//! Lighting, shadows, post-FX, environment, and render-quality settings.
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_visual {
    () => {
        // bloom_set_env_clear_from_hdr  [source: curated; gated: image-extras]
        #[cfg(feature = "image-extras")]
        #[no_mangle]
        pub extern "C" fn bloom_set_env_clear_from_hdr(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard_applied("bloom_set_env_clear_from_hdr", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                engine().renderer.set_env_clear_from_hdr_file(path);
            })
        }
        #[cfg(not(feature = "image-extras"))]
        #[no_mangle]
        pub extern "C" fn bloom_set_env_clear_from_hdr(_path_ptr: *const u8) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_set_env_clear_from_hdr", "image-extras");
            0.0
        }

        // bloom_set_target_fps  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_target_fps(fps: f64) {
            $crate::ffi::guard("bloom_set_target_fps", move || {
                engine().target_fps = fps;
            })
        }

        // bloom_set_direct_2d_mode  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_direct_2d_mode(on: f64) {
            $crate::ffi::guard("bloom_set_direct_2d_mode", move || {
                engine().direct_2d_mode = on > 0.5;
            })
        }

        // bloom_set_sound_volume  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_sound_volume(handle: f64, volume: f64) {
            $crate::ffi::guard("bloom_set_sound_volume", move || {
                engine().audio.set_sound_volume(handle, volume as f32);
            })
        }

        // bloom_set_master_volume  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_master_volume(volume: f64) {
            $crate::ffi::guard("bloom_set_master_volume", move || {
                engine().audio.set_master_volume(volume as f32);
            })
        }

        // bloom_set_listener_position  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_listener_position(
            x: f64,
            y: f64,
            z: f64,
            fx: f64,
            fy: f64,
            fz: f64,
        ) {
            $crate::ffi::guard("bloom_set_listener_position", move || {
                engine().audio.set_listener_position(
                    x as f32, y as f32, z as f32, fx as f32, fy as f32, fz as f32,
                );
            })
        }

        // bloom_set_texture_filter  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_texture_filter(handle: f64, mode: f64) {
            $crate::ffi::guard("bloom_set_texture_filter", move || {
                let eng = engine();
                if let Some(tex) = eng.textures.get(handle) {
                    let bind_group_idx = tex.bind_group_idx;
                    eng.renderer.set_texture_filter(bind_group_idx, mode > 0.5);
                }
            })
        }

        // bloom_set_material_reflection_probe  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_reflection_probe(material: f64, probe: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_material_reflection_probe", move || {
                engine()
                    .renderer
                    .set_material_reflection_probe(material as u32, probe as u32);
            })
        }

        // bloom_set_material_texture_array  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_texture_array(
            material: f64,
            slot: f64,
            array: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_material_texture_array", move || {
                engine().renderer.set_material_texture_array(
                    material as u32,
                    slot as u32,
                    array as u32,
                );
            })
        }

        // bloom_set_material_shading_model  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_shading_model(material: f64, model: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_material_shading_model", move || {
                engine()
                    .renderer
                    .set_material_shading_model(material as u32, model as u32);
            })
        }

        // bloom_set_material_probe_visible  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_probe_visible(material: f64, visible: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_material_probe_visible", move || {
                engine()
                    .renderer
                    .set_material_probe_visible(material as u32, visible != 0.0);
            })
        }

        // bloom_set_material_casts_shadow  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_casts_shadow(
            material: f64,
            cascades: f64,
            share: f64,
            moves: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_material_casts_shadow", move || {
                let applied = engine().renderer.set_material_casts_shadow(
                    material as u32,
                    cascades as u32,
                    share as f32,
                    moves != 0.0,
                );
                f64::from(u8::from(applied))
            })
        }

        // bloom_set_material_foliage  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_foliage(
            material: f64,
            trans_r: f64,
            trans_g: f64,
            trans_b: f64,
            trans_amount: f64,
            wrap_factor: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_material_foliage", move || {
                engine().renderer.set_material_foliage(
                    material as u32,
                    [trans_r as f32, trans_g as f32, trans_b as f32],
                    trans_amount as f32,
                    wrap_factor as f32,
                );
            })
        }

        // bloom_set_post_pass  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_post_pass(source_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_set_post_pass", move || {
                let source = $crate::string_header::str_from_header(source_ptr);
                match engine().renderer.set_post_pass(source) {
                    Ok(()) => 1.0,
                    Err(e) => {
                        eprintln!("[post_pass] compile failed: {:?}", e);
                        0.0
                    }
                }
            })
        }

        // bloom_set_joint_test  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_joint_test(joint_index: f64, angle: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_joint_test", move || {
                engine()
                    .renderer
                    .set_joint_test(joint_index as usize, angle as f32);
            })
        }

        // bloom_set_ambient_light  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ambient_light(r: f64, g: f64, b: f64, intensity: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ambient_light", move || {
                engine().renderer.set_ambient_light(r, g, b, intensity);
            })
        }

        // bloom_set_directional_light  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_directional_light(
            dx: f64,
            dy: f64,
            dz: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_directional_light", move || {
                engine()
                    .renderer
                    .set_directional_light(dx, dy, dz, r, g, b, intensity);
            })
        }

        // bloom_set_procedural_sky  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_procedural_sky(
            enabled: f64,
            rayleigh_density: f64,
            mie_density: f64,
            ground_albedo: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_procedural_sky", move || {
                engine().renderer.set_procedural_sky(
                    enabled != 0.0,
                    rayleigh_density as f32,
                    mie_density as f32,
                    ground_albedo as f32,
                );
            })
        }

        // bloom_set_sun_direction  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_sun_direction(
            dx: f64,
            dy: f64,
            dz: f64,
            intensity: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_sun_direction", move || {
                engine().renderer.set_sun_direction(
                    dx as f32,
                    dy as f32,
                    dz as f32,
                    intensity as f32,
                );
            })
        }

        // bloom_set_fog  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_fog(
            r: f64,
            g: f64,
            b: f64,
            density: f64,
            height_ref: f64,
            height_falloff: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_fog", move || {
                let r_ = engine();
                r_.renderer.set_fog_color(r as f32, g as f32, b as f32);
                r_.renderer.set_fog_density(density as f32);
                r_.renderer
                    .set_fog_height_falloff(height_ref as f32, height_falloff as f32);
            })
        }

        // bloom_set_volumetric_fog: the lit fog (renderer/volumetric_fog.rs).
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_fog(
            enabled: f64,
            density: f64,
            height_ref: f64,
            height_falloff: f64,
            range: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_fog", move || {
                engine().renderer.set_volumetric_fog(
                    enabled != 0.0,
                    density as f32,
                    height_ref as f32,
                    height_falloff as f32,
                    range as f32,
                );
            })
        }

        // bloom_set_volumetric_fog_light
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_fog_light(
            r: f64,
            g: f64,
            b: f64,
            sun_strength: f64,
            light_strength: f64,
            anisotropy: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_fog_light", move || {
                engine().renderer.set_volumetric_fog_light(
                    [r as f32, g as f32, b as f32],
                    sun_strength as f32,
                    light_strength as f32,
                    anisotropy as f32,
                );
            })
        }

        // bloom_set_volumetric_clouds: the cloud layer (renderer/volumetric_clouds.rs).
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_clouds(
            enabled: f64,
            base: f64,
            top: f64,
            coverage: f64,
            density: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_clouds", move || {
                engine().renderer.set_volumetric_clouds(
                    enabled != 0.0,
                    base as f32,
                    top as f32,
                    coverage as f32,
                    density as f32,
                );
            })
        }

        // bloom_set_volumetric_cloud_quality: 0 low, 1 high, else the device's own.
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_cloud_quality(quality: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_cloud_quality", move || {
                engine()
                    .renderer
                    .set_volumetric_cloud_quality(quality.max(0.0) as u32);
            })
        }

        // bloom_set_volumetric_cloud_light
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_cloud_light(
            ambient: f64,
            sun: f64,
            range: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_cloud_light", move || {
                engine().renderer.set_volumetric_cloud_light(
                    ambient as f32,
                    sun as f32,
                    range as f32,
                );
            })
        }

        // bloom_set_chromatic_aberration  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_chromatic_aberration(strength: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::ChromaticAberration);
            $crate::ffi::guard_applied("bloom_set_chromatic_aberration", move || {
                engine().renderer.set_chromatic_aberration(strength as f32);
            })
        }

        // bloom_set_vignette  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_vignette(strength: f64, softness: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_vignette", move || {
                engine()
                    .renderer
                    .set_vignette(strength as f32, softness as f32);
            })
        }

        // bloom_set_film_grain  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_film_grain(strength: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::FilmGrain);
            $crate::ffi::guard_applied("bloom_set_film_grain", move || {
                engine().renderer.set_film_grain(strength as f32);
            })
        }

        // bloom_set_sharpen_strength  [round-2 audit F8]
        #[no_mangle]
        pub extern "C" fn bloom_set_sharpen_strength(strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_sharpen_strength", move || {
                engine().renderer.set_sharpen_strength(strength as f32);
            })
        }

        // bloom_set_ssgi_probe_spacing
        #[no_mangle]
        pub extern "C" fn bloom_set_ssgi_probe_spacing(pixels: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssgi_probe_spacing", move || {
                engine()
                    .renderer
                    .set_ssgi_probe_spacing(pixels.max(0.0) as u32);
            })
        }

        // bloom_set_shadow_map_size — before initWindow only; needs no engine.
        #[no_mangle]
        pub extern "C" fn bloom_set_shadow_map_size(texels: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::ShadowMapSize);
            if $crate::shadows::store_cascade_map_size(texels.max(0.0) as u32) {
                1.0
            } else {
                0.0
            }
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_irradiance_volume(data: *const u8, contact: f64) -> f64 {
            $crate::ffi::guard("bloom_set_irradiance_volume", move || {
                engine().renderer.set_irradiance_volume(
                    $crate::string_header::str_from_header(data),
                    contact != 0.,
                ) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_bounce_light(r: f64, g: f64, b: f64, intensity: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_bounce_light", move || {
                engine().renderer.set_bounce_light(r, g, b, intensity);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_ray_scene_skin_pool(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ray_scene_skin_pool", move || {
                engine().renderer.set_ray_scene_skin_pool(on != 0.0);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_ray_scene_skin_pool_idle_frames(frames: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ray_scene_skin_pool_idle_frames", move || {
                engine()
                    .renderer
                    .set_ray_scene_skin_pool_idle_frames(frames.max(0.0) as u32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_bounce_terms(ground: f64, wall: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_bounce_terms", move || {
                engine().renderer.set_bounce_terms(ground, wall);
            })
        }

        // bloom_set_ray_scene  [source: shared]: whether every mesh's BLAS and the TLAS may be
        // kept (renderer/ray_scene_switch.rs). 1 on a ray-query device, 0 elsewhere.
        #[no_mangle]
        pub extern "C" fn bloom_set_ray_scene(on: f64) -> f64 {
            $crate::ffi::guard("bloom_set_ray_scene", move || {
                f64::from(u8::from(engine().renderer.set_ray_scene(on != 0.0)))
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_traced_gi(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_traced_gi", move || {
                engine().renderer.set_traced_gi(on != 0.0);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_get_traced_gi_active() -> f64 {
            $crate::ffi::guard("bloom_get_traced_gi_active", move || {
                engine().renderer.traced_gi_active() as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_room_box(
            index: f64,
            cx: f64,
            cy: f64,
            cz: f64,
            yaw: f64,
            hx: f64,
            hy: f64,
            hz: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_room_box", move || {
                if !(index >= 0.0) {
                    return 0.0;
                }
                engine()
                    .renderer
                    .set_room_box(index as usize, [cx, cy, cz], yaw, [hx, hy, hz]) as u8
                    as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_room_patch(
            index: f64,
            px: f64,
            py: f64,
            pz: f64,
            radius: f64,
            nx: f64,
            ny: f64,
            nz: f64,
            r: f64,
            g: f64,
            b: f64,
            fill: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_room_patch", move || {
                if !(index >= 0.0) {
                    return 0.0;
                }
                engine().renderer.set_room_patch(
                    index as usize,
                    [px, py, pz],
                    radius,
                    [nx, ny, nz],
                    [r, g, b],
                    fill,
                ) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_room_occluder(
            index: f64,
            slot: f64,
            ax: f64,
            ay: f64,
            az: f64,
            bx: f64,
            by: f64,
            bz: f64,
            radius: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_room_occluder", move || {
                if !(index >= 0.0) || !(slot >= 0.0) {
                    return 0.0;
                }
                engine().renderer.set_room_occluder(
                    index as usize,
                    slot as usize,
                    [ax, ay, az],
                    [bx, by, bz],
                    radius,
                ) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_vertex_occlusion(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_vertex_occlusion", move || {
                engine().renderer.set_vertex_occlusion(on != 0.0);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_bounce_grid(data: *const u8) -> f64 {
            $crate::ffi::guard("bloom_set_bounce_grid", move || {
                engine()
                    .renderer
                    .set_bounce_grid($crate::string_header::str_from_header(data)) as u8
                    as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_irradiance_intensity(value: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_irradiance_intensity", move || {
                engine().renderer.set_irradiance_intensity(value as f32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_fiber_material_profile(name: *const u8, value: f64) -> f64 {
            $crate::ffi::guard("bloom_set_fiber_material_profile", move || {
                engine().renderer.set_fiber_material_profile(
                    $crate::string_header::str_from_header(name),
                    value as f32,
                ) as u8 as f64
            })
        }

        // bloom_set_leaf_material_profile: leaf transmission by material name suffix, a share of the
        // base colour per channel; a negative red brings back the engine's default
        #[no_mangle]
        pub extern "C" fn bloom_set_leaf_material_profile(
            name: *const u8,
            red: f64,
            green: f64,
            blue: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_leaf_material_profile", move || {
                let share = (red >= 0.0).then(|| [red as f32, green as f32, blue as f32]);
                engine()
                    .renderer
                    .set_leaf_material_profile($crate::string_header::str_from_header(name), share)
                    as u8 as f64
            })
        }

        // bloom_set_model_leaf_transmission: the same for one loaded model's meshes
        #[no_mangle]
        pub extern "C" fn bloom_set_model_leaf_transmission(
            handle: f64,
            red: f64,
            green: f64,
            blue: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_model_leaf_transmission", move || {
                let share = (red >= 0.0).then(|| [red as f32, green as f32, blue as f32]);
                engine()
                    .renderer
                    .set_model_leaf_transmission(handle.to_bits(), share) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_strand_light(pixels: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_strand_light", move || {
                engine().renderer.set_strand_light(pixels as f32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_cutout_reconstruction(value: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cutout_reconstruction", move || {
                engine().renderer.set_cutout_reconstruction(value != 0.);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_eye_material_profile(name: *const u8, value: f64) -> f64 {
            $crate::ffi::guard("bloom_set_eye_material_profile", move || {
                engine().renderer.set_eye_material_profile(
                    $crate::string_header::str_from_header(name),
                    value as f32,
                ) as u8 as f64
            })
        }

        // bloom_set_character_shadow_capacity — before initWindow only; needs no engine.
        #[no_mangle]
        pub extern "C" fn bloom_set_character_shadow_capacity(tiles: f64) -> f64 {
            if $crate::character_shadows::store_capacity(tiles.max(0.0) as u32) {
                1.0
            } else {
                0.0
            }
        }

        // bloom_set_skin_scattering_capacity — before initWindow only; needs no engine.
        #[no_mangle]
        pub extern "C" fn bloom_set_skin_scattering_capacity(on: f64) -> f64 {
            if $crate::renderer::skin_scattering::store_requested(on != 0.0) {
                1.0
            } else {
                0.0
            }
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_skin_scattering(
            radius_r: f64,
            radius_g: f64,
            radius_b: f64,
            albedo_r: f64,
            albedo_g: f64,
            albedo_b: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_skin_scattering", move || {
                engine().renderer.set_skin_scattering(
                    [radius_r as f32, radius_g as f32, radius_b as f32],
                    [albedo_r as f32, albedo_g as f32, albedo_b as f32],
                ) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_character_shadows(count: f64, range: f64) -> f64 {
            $crate::ffi::guard("bloom_set_character_shadows", move || {
                engine()
                    .renderer
                    .set_character_shadows(count.max(0.0) as u32, range as f32) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_portrait_shadow_range(value: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_portrait_shadow_range", move || {
                engine().renderer.set_portrait_shadow_range(value as f32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_skin_material_profile(
            name: *const u8,
            r: f64,
            g: f64,
            b: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_skin_material_profile", move || {
                let suffix = $crate::string_header::str_from_header(name);
                engine()
                    .renderer
                    .set_skin_material_profile(suffix, [r as f32, g as f32, b as f32]) as u8
                    as f64
            })
        }

        /// A fabric for the tiling fabric layer, from `<prefix>_albedo.png` and its five
        /// companions (renderer/fabric_files.rs). 1 when registered.
        #[no_mangle]
        pub extern "C" fn bloom_register_fabric(
            name: *const u8,
            prefix: *const u8,
            tile_m: f64,
            yarns_u: f64,
            yarns_v: f64,
            repeat_u: f64,
            repeat_v: f64,
            sheen_r: f64,
            sheen_g: f64,
            sheen_b: f64,
            sheen_roughness: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_register_fabric", move || {
                let name = $crate::string_header::str_from_header(name);
                let prefix = $crate::string_header::str_from_header(prefix);
                let prefix: &str = &bloom_resolve_asset_path(prefix);
                let desc = $crate::renderer::fabric_layer::FabricDesc::from_numbers(
                    tile_m,
                    [yarns_u, yarns_v],
                    [repeat_u, repeat_v],
                    [sheen_r, sheen_g, sheen_b],
                    sheen_roughness,
                );
                match engine()
                    .renderer
                    .register_fabric_prefix(name, &desc, prefix)
                {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("[bloom] fabric {name:?} not registered: {error:?}");
                        0.0
                    }
                }
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_fabric_material_shift(name: *const u8, moved: f64) -> f64 {
            $crate::ffi::guard("bloom_set_fabric_material_shift", move || {
                let suffix = $crate::string_header::str_from_header(name);
                engine()
                    .renderer
                    .set_fabric_material_shift(suffix, moved != 0.0) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_fabric_detail(level: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_fabric_detail", move || {
                engine()
                    .renderer
                    .set_fabric_detail(level.clamp(0.0, 2.0) as u32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_fabrics_ready() -> f64 {
            $crate::ffi::guard("bloom_fabrics_ready", move || {
                engine().renderer.fabrics_ready() as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_texture_array_anisotropy(samples: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_texture_array_anisotropy", move || {
                engine()
                    .renderer
                    .set_texture_array_anisotropy(samples.clamp(1.0, 16.0) as u32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_fabric_facet_shading(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_fabric_facet_shading", move || {
                engine().renderer.set_fabric_facet_shading(on != 0.0);
            })
        }

        // bloom_set_shadow_filter_4tap
        #[no_mangle]
        pub extern "C" fn bloom_set_shadow_filter_4tap(on: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::ShadowFilter);
            $crate::ffi::guard_applied("bloom_set_shadow_filter_4tap", move || {
                engine().renderer.set_shadow_filter_4tap(on != 0.0);
            })
        }

        // bloom_set_far_shadow
        #[no_mangle]
        pub extern "C" fn bloom_set_far_shadow(
            center_x: f64,
            center_z: f64,
            half_x: f64,
            half_z: f64,
            y_min: f64,
            y_max: f64,
            refresh_frames: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_far_shadow", move || {
                engine().renderer.set_far_shadow(
                    center_x as f32,
                    center_z as f32,
                    half_x as f32,
                    half_z as f32,
                    y_min as f32,
                    y_max as f32,
                    refresh_frames.max(1.0) as u32,
                );
            })
        }

        // bloom_far_shadow_stat
        #[no_mangle]
        pub extern "C" fn bloom_far_shadow_stat(which: f64) -> f64 {
            engine().renderer.far_shadow_stat(which as u32)
        }

        // bloom_set_shadow_cascade_stagger
        #[no_mangle]
        pub extern "C" fn bloom_set_shadow_cascade_stagger(on: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::ShadowStagger);
            $crate::ffi::guard_applied("bloom_set_shadow_cascade_stagger", move || {
                // (a value of 2 or more is also the period: each far cascade redrawn once in that many frames)
                engine()
                    .renderer
                    .set_shadow_cascade_stagger_period(if on >= 2.0 { on as u32 } else { 2 });
                engine().renderer.set_shadow_cascade_stagger(on != 0.0);
            })
        }

        // bloom_light_config  [renderer/quality_preset.rs light_config]
        #[no_mangle]
        pub extern "C" fn bloom_light_config(key: f64, value: f64) -> f64 {
            $crate::ffi::guard("bloom_light_config", move || {
                f64::from(engine().renderer.light_config(key as u32, value as f32))
            })
        }

        // bloom_set_draw_shadow_casting
        #[no_mangle]
        pub extern "C" fn bloom_set_draw_shadow_casting(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_draw_shadow_casting", move || {
                engine().renderer.set_immediate_cast_shadows(on != 0.0);
            })
        }

        // bloom_set_draw_dissolve: the cross-fade amount of the immediate model
        // draws that follow (0 solid; reset every frame)
        #[no_mangle]
        pub extern "C" fn bloom_set_draw_dissolve(d: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_draw_dissolve", move || {
                engine().renderer.set_immediate_dissolve(d);
            })
        }

        // bloom_set_draw_local_shadow_casting: immediate draws that follow cast
        // into the local lights' shadow cubes (1) or only the sun's (0)
        #[no_mangle]
        pub extern "C" fn bloom_set_draw_local_shadow_casting(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_draw_local_shadow_casting", move || {
                engine().renderer.set_immediate_local_cast(on != 0.0);
            })
        }

        // bloom_set_max_texture_size
        #[no_mangle]
        pub extern "C" fn bloom_set_max_texture_size(px: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::MaxTextureSize);
            $crate::ffi::guard_applied("bloom_set_max_texture_size", move || {
                $crate::models::set_max_model_texture_size(if px > 0.0 { px as u32 } else { 0 });
            })
        }

        // bloom_set_texture_streaming
        #[no_mangle]
        pub extern "C" fn bloom_set_texture_streaming(budget_mb: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_texture_streaming", move || {
                engine().renderer.set_texture_streaming(budget_mb as f32);
            })
        }

        // bloom_set_shadow_distance
        #[no_mangle]
        pub extern "C" fn bloom_set_shadow_distance(metres: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::ShadowDistance);
            $crate::ffi::guard_applied("bloom_set_shadow_distance", move || {
                engine().renderer.set_shadow_distance(metres as f32);
            })
        }

        // bloom_set_ssao_downscale
        #[no_mangle]
        pub extern "C" fn bloom_set_ssao_downscale(divisor: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssao_downscale", move || {
                engine()
                    .renderer
                    .set_ssao_downscale(divisor.max(0.0) as u32);
            })
        }

        // bloom_set_present_mode  [round-2 audit F6]
        #[no_mangle]
        pub extern "C" fn bloom_set_present_mode(mode: f64) -> f64 {
            $crate::ffi::guard("bloom_set_present_mode", move || {
                if engine().renderer.set_present_mode(mode as u32) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_get_present_mode  [quality qualification]
        #[no_mangle]
        pub extern "C" fn bloom_get_present_mode() -> f64 {
            $crate::ffi::guard("bloom_get_present_mode", move || {
                engine().renderer.present_mode_code() as f64
            })
        }

        // GH #130 — capability-tiered material/texture indirection report.
        #[no_mangle]
        pub extern "C" fn bloom_get_material_binding_capabilities() -> *const u8 {
            $crate::ffi::guard("bloom_get_material_binding_capabilities", move || {
                let report = engine().renderer.material_binding_report_json();
                $crate::string_header::alloc_perry_string(&report)
            })
        }

        // GH #138 — complete public renderer capability report.
        #[no_mangle]
        pub extern "C" fn bloom_get_renderer_capabilities() -> *const u8 {
            $crate::ffi::guard("bloom_get_renderer_capabilities", move || {
                let report = engine().renderer.renderer_capability_report_json();
                $crate::string_header::alloc_perry_string(&report)
            })
        }

        // GH #133 — selected imported glTF transmission/refraction route.
        // 0=legacy opt-out, 1=scene snapshot, 2=environment fallback.
        #[no_mangle]
        pub extern "C" fn bloom_get_imported_refraction_mode() -> f64 {
            $crate::ffi::guard("bloom_get_imported_refraction_mode", move || {
                engine().renderer.imported_refraction_mode_code() as f64
            })
        }

        // GH #133 — conventional imported-transparency composition.
        // preference: 0=sorted, 1=auto, 2=weighted; active: 0=sorted, 1=weighted.
        #[no_mangle]
        pub extern "C" fn bloom_set_transparency_composition_mode(mode: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_transparency_composition_mode", move || {
                engine()
                    .renderer
                    .set_transparency_composition_mode(mode as u32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_get_transparency_composition_mode() -> f64 {
            $crate::ffi::guard("bloom_get_transparency_composition_mode", move || {
                engine().renderer.transparency_composition_mode_code() as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_get_active_transparency_composition_mode() -> f64 {
            $crate::ffi::guard(
                "bloom_get_active_transparency_composition_mode",
                move || {
                    engine()
                        .renderer
                        .active_transparency_composition_mode_code() as f64
                },
            )
        }

        // Debug qualification override: 0=auto, 1=C, 2=B, 3=A.
        #[no_mangle]
        pub extern "C" fn bloom_set_material_binding_tier_override(tier: f64) -> f64 {
            $crate::ffi::guard("bloom_set_material_binding_tier_override", move || {
                engine()
                    .renderer
                    .set_material_binding_tier_override(tier as u32) as u8 as f64
            })
        }

        // bloom_set_sun_shafts  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_sun_shafts(
            strength: f64,
            decay: f64,
            r: f64,
            g: f64,
            b: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_sun_shafts", move || {
                let eng = engine();
                eng.renderer.set_sun_shaft_strength(strength as f32);
                eng.renderer.set_sun_shaft_decay(decay as f32);
                eng.renderer
                    .set_sun_shaft_color(r as f32, g as f32, b as f32);
            })
        }

        // bloom_set_auto_exposure  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_auto_exposure(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_auto_exposure", move || {
                engine().renderer.set_auto_exposure(on != 0.0);
            })
        }

        // bloom_set_hardware_rays — before initWindow: 0 keeps the renderer off
        // hardware ray queries (no BLAS or TLAS; the software paths instead).
        #[no_mangle]
        pub extern "C" fn bloom_set_hardware_rays(on: f64) -> f64 {
            $crate::renderer::capabilities::set_hardware_rays_allowed(on != 0.0);
            1.0
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_occlusion_culling(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_occlusion_culling", move || {
                engine().renderer.occlusion.set_enabled(on != 0.0);
            })
        }

        // bloom_set_camera_clip_planes  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_camera_clip_planes(near: f64, far: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_camera_clip_planes", move || {
                engine()
                    .renderer
                    .set_camera_clip_planes(near as f32, far as f32);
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

        // bloom_set_manual_exposure  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_manual_exposure(value: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_manual_exposure", move || {
                engine().renderer.set_manual_exposure(value as f32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_white_balance(kelvin: f64, strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_white_balance", move || {
                engine()
                    .renderer
                    .set_white_balance(kelvin as f32, strength as f32);
            })
        }

        // bloom_set_aerial_perspective  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_aerial_perspective(strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_aerial_perspective", move || {
                engine()
                    .renderer
                    .set_aerial_perspective_strength(strength as f32);
            })
        }

        // bloom_set_env_intensity  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_env_intensity(intensity: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_env_intensity", move || {
                engine().renderer.set_env_intensity(intensity as f32);
            })
        }

        // bloom_set_ssgi_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssgi_enabled(enabled: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssgi_enabled", move || {
                engine().renderer.set_ssgi_enabled(enabled != 0.0);
            })
        }

        // bloom_set_path_tracing — 0 off / 1 progressive / 2 realtime
        // (docs/pt/pt-roadmap.md). Needs hardware ray query; without it
        // the request is rejected with a false status.
        #[no_mangle]
        pub extern "C" fn bloom_set_path_tracing(mode: f64) -> f64 {
            $crate::ffi::guard("bloom_set_path_tracing", move || {
                let renderer = &mut engine().renderer;
                let mode = mode as u32;
                if mode == 0 || renderer.pt_supported() {
                    renderer.set_path_tracing(mode);
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_set_temporal_upscale — the temporal path: 0 the TAA at the render resolution and the
        // spatial upscale, 1 the mobile TSR, 2 the full TSR, 3 the device's own (the default).
        #[no_mangle]
        pub extern "C" fn bloom_set_temporal_upscale(mode: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_temporal_upscale", move || {
                engine()
                    .renderer
                    .set_temporal_upscale_mode(mode.max(0.0) as u32);
            })
        }

        // bloom_reset_temporal_history — call before the next 3D camera
        // after a cut, teleport, FOV discontinuity, or world load.
        #[no_mangle]
        pub extern "C" fn bloom_reset_temporal_history() -> f64 {
            $crate::ffi::guard_applied("bloom_reset_temporal_history", move || {
                engine().renderer.reset_temporal_history();
            })
        }

        // bloom_set_auto_camera_cut — a camera jump beyond `metres` or `degrees` from one frame to
        // the next is a cut by itself (both 0: off, the default).
        #[no_mangle]
        pub extern "C" fn bloom_set_auto_camera_cut(metres: f64, degrees: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_auto_camera_cut", move || {
                engine()
                    .renderer
                    .set_auto_camera_cut(metres as f32, degrees as f32);
            })
        }

        // bloom_set_scene_covered — an opaque full-screen card is up (1) or
        // down (0): covered frames skip the 3D frame and draw the 2D layer
        // (renderer/scene_cover.rs). Off unless called.
        #[no_mangle]
        pub extern "C" fn bloom_set_scene_covered(covered: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_scene_covered", move || {
                engine().renderer.set_scene_covered(covered > 0.5);
            })
        }

        // bloom_scene_ready — 1.0 when the 3D frame is fit to show: uncovered
        // and warmed up. Always 1.0 for a game that never covers.
        #[no_mangle]
        pub extern "C" fn bloom_scene_ready() -> f64 {
            $crate::ffi::guard("bloom_scene_ready", move || {
                if engine().renderer.scene_ready() {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_set_cover_warmup_frames — full frames behind the card before
        // ready: camera and lighting unchanged, changed (defaults 8, 24).
        #[no_mangle]
        pub extern "C" fn bloom_set_cover_warmup_frames(unchanged: f64, changed: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cover_warmup_frames", move || {
                engine().renderer.set_cover_warmup_frames(
                    unchanged.clamp(0.0, 600.0) as u32,
                    changed.clamp(0.0, 600.0) as u32,
                );
            })
        }

        // bloom_set_cover_budgets — while covered: BLAS triangles a frame,
        // streamed texture chains a frame, streamed texture bytes a frame
        // (0 keeps that budget as it is).
        #[no_mangle]
        pub extern "C" fn bloom_set_cover_budgets(
            blas_triangles: f64,
            texture_chains: f64,
            texture_bytes: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cover_budgets", move || {
                engine().renderer.set_cover_budgets(
                    blas_triangles.clamp(0.0, u32::MAX as f64) as u32,
                    texture_chains.clamp(0.0, 1024.0) as usize,
                    texture_bytes.clamp(0.0, (1u64 << 32) as f64) as usize,
                );
            })
        }

        // bloom_path_tracing_supported — 1.0 when the device can trace
        // (same ray-query requirement as Lumen's HW backend), else 0.0.
        #[no_mangle]
        pub extern "C" fn bloom_path_tracing_supported() -> f64 {
            $crate::ffi::guard("bloom_path_tracing_supported", move || {
                if engine().renderer.pt_supported() {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_set_ssgi_intensity  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssgi_intensity(intensity: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssgi_intensity", move || {
                engine().renderer.set_ssgi_intensity(intensity as f32);
            })
        }

        // bloom_set_ray_skin_cut  [renderer/pt_dyn_still.rs]: past `far` metres from the camera,
        // or behind it past `behind`, a skinned mesh keeps its last pose in the ray scene, moved
        // with its body (0 turns either off; both 0, the default: no cut).
        #[no_mangle]
        pub extern "C" fn bloom_set_ray_skin_cut(far: f64, behind: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ray_skin_cut", move || {
                engine()
                    .renderer
                    .set_ray_skin_cut(far as f32, behind as f32);
            })
        }

        // bloom_set_ray_skin_turns  [renderer/pt_dyn_still.rs]: past `from` metres a skinned mesh
        // is posed in the ray scene one frame in `every`, held in between (0 / under 2: off).
        #[no_mangle]
        pub extern "C" fn bloom_set_ray_skin_turns(from: f64, every: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ray_skin_turns", move || {
                engine()
                    .renderer
                    .set_ray_skin_turns(from as f32, every.max(0.0) as u32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_skin_cor_min_pixels_per_metre(value: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_skin_cor_min_pixels_per_metre", move || {
                engine()
                    .renderer
                    .set_skin_cor_min_pixels_per_metre(value as f32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_skin_lod_bias(bias: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::SkinLodBias);
            $crate::ffi::guard_applied("bloom_set_skin_lod_bias", move || {
                engine().renderer.set_skin_lod_bias(bias as f32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_skin_lod_force(force: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_skin_lod_force", move || {
                engine().renderer.set_skin_lod_force(force as i32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_skin_lod_first(first: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_skin_lod_first", move || {
                engine().renderer.set_skin_lod_first(first as u32);
            })
        }

        // bloom_set_blas_build_triangle_budget  [renderer/ray_scene_budget.rs]: triangles of new
        // BLAS admitted to the ray scene a frame (0, the default: one BLAS a frame). An open
        // streamed world's own budget holds until it closes.
        #[no_mangle]
        pub extern "C" fn bloom_set_blas_build_triangle_budget(triangles: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_blas_build_triangle_budget", move || {
                let eng = engine();
                let stream = &eng.world_stream;
                let open = stream.open.then_some(stream.config.blas_triangles);
                let triangles = triangles.clamp(0.0, u32::MAX as f64) as u32;
                eng.renderer.set_blas_build_triangle_budget(triangles, open);
            })
        }

        // bloom_blas_pending  [renderer/ray_scene_budget.rs]: BLAS builds still waiting to join the
        // ray scene, as of the last frame that built some (0: the ray scene is whole).
        #[no_mangle]
        pub extern "C" fn bloom_blas_pending() -> f64 {
            $crate::ffi::guard("bloom_blas_pending", move || {
                $crate::renderer::blas_pending() as f64
            })
        }

        // bloom_set_ssgi_radius  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssgi_radius(radius: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssgi_radius", move || {
                engine().renderer.set_ssgi_radius(radius as f32);
            })
        }

        // bloom_set_dof  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_dof(enabled: f64, focus_distance: f64, aperture: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_dof", move || {
                let r = &mut engine().renderer;
                r.set_dof_enabled(enabled != 0.0);
                r.set_dof_focus_distance(focus_distance as f32);
                r.set_dof_aperture(aperture as f32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_dof_bokeh(enabled: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_dof_bokeh", move || {
                engine().renderer.set_dof_bokeh(enabled != 0.0);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_dof_lens(
            focal_mm: f64,
            f_number: f64,
            sensor_height_mm: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_dof_lens", move || {
                engine().renderer.set_dof_lens(
                    focal_mm as f32,
                    f_number as f32,
                    sensor_height_mm as f32,
                );
            })
        }

        // bloom_set_dof_range — the band around the focus distance that
        // stays sharp, and the largest blur radius.
        #[no_mangle]
        pub extern "C" fn bloom_set_dof_range(
            near_sharp: f64,
            far_sharp: f64,
            max_blur: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_dof_range", move || {
                engine().renderer.set_dof_range(
                    near_sharp as f32,
                    far_sharp as f32,
                    max_blur as f32,
                );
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

        // bloom_set_shadows_always_fresh  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_shadows_always_fresh(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_shadows_always_fresh", move || {
                engine().renderer.set_shadows_always_fresh(on != 0.0);
            })
        }

        // bloom_set_bloom_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_bloom_enabled(on: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::Bloom);
            $crate::ffi::guard_applied("bloom_set_bloom_enabled", move || {
                engine().renderer.set_bloom_enabled(on != 0.0);
            })
        }

        // bloom_set_bloom_intensity  [source: art-direction]
        // Scales the bloom contribution added to the HDR scene before tonemap
        // (0 = none, ~0.04 subtle default, higher = stronger glow).
        #[no_mangle]
        pub extern "C" fn bloom_set_bloom_intensity(value: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_bloom_intensity", move || {
                engine().renderer.set_bloom_intensity(value as f32);
            })
        }

        // bloom_set_tonemap  [source: art-direction]
        // Selects the tonemap operator: 0 = compact ACES, 1 = AgX, 2 = full
        // ACES RRT+ODT fit with a 6.0 white point.
        #[no_mangle]
        pub extern "C" fn bloom_set_tonemap(kind: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_tonemap", move || {
                engine().renderer.set_tonemap_kind(kind as u32);
            })
        }

        // bloom_set_color_saturation  [source: art-direction]
        // Post-tonemap output saturation (1 = neutral, 0 = grayscale).
        #[no_mangle]
        pub extern "C" fn bloom_set_color_saturation(value: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_color_saturation", move || {
                engine().renderer.set_color_saturation(value as f32);
            })
        }

        // bloom_set_auto_exposure_key  [source: art-direction]
        // Target scene-average luma for auto-exposure. Lower = the auto-
        // exposure aims for a darker, more saturated midpoint (less wash-out);
        // higher = brighter.
        #[no_mangle]
        pub extern "C" fn bloom_set_auto_exposure_key(key: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_auto_exposure_key", move || {
                engine().renderer.set_auto_exposure_key(key as f32);
            })
        }

        // bloom_set_auto_exposure_rate  [source: art-direction]
        // Per-frame adaptation rate for auto-exposure (0 = frozen, ~0.05 = a
        // smooth eye-adaptation feel, 1 = instant).
        #[no_mangle]
        pub extern "C" fn bloom_set_auto_exposure_rate(rate: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_auto_exposure_rate", move || {
                engine().renderer.set_auto_exposure_rate(rate as f32);
            })
        }

        // bloom_set_ssao_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssao_enabled(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssao_enabled", move || {
                engine().renderer.set_ssao_enabled(on != 0.0);
            })
        }

        // bloom_set_ssao_intensity  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssao_intensity(value: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssao_intensity", move || {
                engine().renderer.set_ssao_strength(value as f32);
            })
        }

        // bloom_set_ssao_radius  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssao_radius(world_radius: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssao_radius", move || {
                engine().renderer.set_ssao_radius(world_radius as f32);
            })
        }

        // bloom_set_wind  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_wind(
            dir_x: f64,
            dir_z: f64,
            amplitude: f64,
            frequency: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_wind", move || {
                engine().renderer.set_wind(
                    dir_x as f32,
                    dir_z as f32,
                    amplitude as f32,
                    frequency as f32,
                );
            })
        }

        // bloom_set_model_foliage_wind  [EN-041]
        //
        // Mark a cached model as a plant so the wind bends it. amount ~1.0 for a
        // tree. The engine used to sway alpha-cut materials only, so leaf cards
        // fluttered and every trunk stood rigid.
        #[no_mangle]
        pub extern "C" fn bloom_set_model_sheet_transmission(model: f64, amount: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_model_sheet_transmission", move || {
                engine()
                    .renderer
                    .set_model_sheet_transmission(model.to_bits(), amount as f32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_model_foliage_wind(model: f64, amount: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_model_foliage_wind", move || {
                engine()
                    .renderer
                    .set_model_foliage_wind(model.to_bits(), amount as f32);
            })
        }

        // bloom_set_foliage_shadow_motion  [EN-041]
        //
        // Let foliage sway in the shadow pass too, so the canopy dapple moves.
        // NOT free: a moving caster cannot reuse the cached static shadow depth.
        #[no_mangle]
        pub extern "C" fn bloom_set_foliage_shadow_motion(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_foliage_shadow_motion", move || {
                engine().renderer.set_foliage_shadow_motion(on > 0.5);
            })
        }

        // bloom_set_cutout_edge_fade  [EN-071]
        //
        // Thin out leaf cards as they turn edge on to the view (0 / 0 = off).
        #[no_mangle]
        pub extern "C" fn bloom_set_cutout_edge_fade(full: f64, none: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cutout_edge_fade", move || {
                engine()
                    .renderer
                    .set_cutout_edge_fade(full as f32, none as f32);
            })
        }

        // bloom_set_cutout_env_specular  [EN-071]
        //
        // Share of the environment's specular reflection that cut-out materials keep (1 = all).
        #[no_mangle]
        pub extern "C" fn bloom_set_cutout_env_specular(keep: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cutout_env_specular", move || {
                engine().renderer.set_cutout_env_specular(keep as f32);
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

        // bloom_set_cloud_shadows  [EN-040]
        //
        // Opt the world into the deck the sky is already drawing. strength 0
        // (the default) = sky-only clouds, which is what every game that never
        // calls this keeps.
        #[no_mangle]
        pub extern "C" fn bloom_set_weather(cloud_cover: f64, wetness: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_weather", move || {
                engine()
                    .renderer
                    .set_weather(cloud_cover as f32, wetness as f32);
            })
        }

        // bloom_set_cloud_shadows
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_shadows(
            strength: f64,
            deck_height: f64,
            feature_scale: f64,
            drift_speed: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cloud_shadows", move || {
                engine().renderer.set_cloud_shadows(
                    strength as f32,
                    deck_height as f32,
                    feature_scale as f32,
                    drift_speed as f32,
                );
            })
        }

        // bloom_set_ssr_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssr_enabled(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssr_enabled", move || {
                engine().renderer.set_ssr_enabled(on != 0.0);
            })
        }

        // bloom_set_ssr_view_fix  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssr_view_fix(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssr_view_fix", move || {
                engine().renderer.set_ssr_view_fix(on != 0.0);
            })
        }

        // bloom_set_ssr_range  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssr_range(max_distance: f64, steps: f64, curve: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssr_range", move || {
                engine()
                    .renderer
                    .set_ssr_range(max_distance as f32, steps as f32, curve as f32);
            })
        }

        // bloom_set_ssr_strength  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssr_strength(strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssr_strength", move || {
                engine().renderer.set_ssr_strength(strength as f32);
            })
        }

        // bloom_set_motion_blur_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_motion_blur_enabled(on: f64) -> f64 {
            // the game chose it: the device class and the governor leave it (issue 769)
            $crate::quality_pins::pin($crate::quality_pins::Knob::MotionBlur);
            $crate::ffi::guard_applied("bloom_set_motion_blur_enabled", move || {
                engine().renderer.set_motion_blur_enabled(on != 0.0);
            })
        }

        // bloom_set_sss_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_sss_enabled(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_sss_enabled", move || {
                engine().renderer.set_sss_enabled(on != 0.0);
            })
        }

        // bloom_set_profiler_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_profiler_enabled(on: f64) {
            $crate::ffi::guard("bloom_set_profiler_enabled", move || {
                // 2: on, with GPU time attributed in order of completion (a tile-based GPU)
                if on != 0.0 {
                    $crate::profiler::set_completion_shares(on == 2.0);
                }
                engine().profiler.set_enabled(on != 0.0);
            })
        }

        // bloom_set_music_volume  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_music_volume(handle: f64, volume: f64) {
            $crate::ffi::guard("bloom_set_music_volume", move || {
                engine().audio.set_music_volume(handle, volume as f32);
            })
        }

        // bloom_add_directional_light  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_add_directional_light(
            dx: f64,
            dy: f64,
            dz: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
        ) {
            $crate::ffi::guard("bloom_add_directional_light", move || {
                engine().renderer.add_directional_light(
                    dx as f32,
                    dy as f32,
                    dz as f32,
                    r as f32,
                    g as f32,
                    b as f32,
                    intensity as f32,
                );
            })
        }

        // bloom_add_point_light  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_add_point_light(
            x: f64,
            y: f64,
            z: f64,
            range: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
        ) {
            $crate::ffi::guard("bloom_add_point_light", move || {
                engine().renderer.add_point_light(
                    x as f32,
                    y as f32,
                    z as f32,
                    range as f32,
                    r as f32,
                    g as f32,
                    b as f32,
                    intensity as f32,
                );
            })
        }

        // bloom_add_spot_light  [unshadowed cone; headlights]
        #[no_mangle]
        pub extern "C" fn bloom_add_spot_light(
            x: f64,
            y: f64,
            z: f64,
            direction_x: f64,
            direction_y: f64,
            direction_z: f64,
            range: f64,
            inner_cone_degrees: f64,
            outer_cone_degrees: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
            near_fade: f64,
            upper_cutoff_degrees: f64,
        ) {
            $crate::ffi::guard("bloom_add_spot_light", move || {
                engine().renderer.add_spot_light(
                    x as f32,
                    y as f32,
                    z as f32,
                    direction_x as f32,
                    direction_y as f32,
                    direction_z as f32,
                    range as f32,
                    inner_cone_degrees as f32,
                    outer_cone_degrees as f32,
                    r as f32,
                    g as f32,
                    b as f32,
                    intensity as f32,
                    near_fade as f32,
                    upper_cutoff_degrees as f32,
                );
            })
        }

        // bloom_add_shadowed_point_light  [issue #132 local VSM]
        #[no_mangle]
        pub extern "C" fn bloom_add_shadowed_point_light(
            x: f64,
            y: f64,
            z: f64,
            range: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_add_shadowed_point_light", move || {
                f64::from(engine().renderer.add_shadowed_point_light(
                    x as f32,
                    y as f32,
                    z as f32,
                    range as f32,
                    r as f32,
                    g as f32,
                    b as f32,
                    intensity as f32,
                ))
            })
        }

        // bloom_set_local_light_shadows  [renderer/local_light_shadows.rs]
        #[no_mangle]
        pub extern "C" fn bloom_set_local_light_shadows(max_lights: f64, resolution: f64) -> f64 {
            $crate::ffi::guard("bloom_set_local_light_shadows", move || {
                f64::from(engine().renderer.set_local_light_shadows(
                    max_lights.clamp(0.0, 16.0) as u32,
                    resolution.clamp(0.0, 4096.0) as u32,
                ))
            })
        }

        // bloom_add_point_light_with_shadow  [renderer/local_light_shadows.rs]
        #[no_mangle]
        pub extern "C" fn bloom_add_point_light_with_shadow(
            x: f64,
            y: f64,
            z: f64,
            range: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_add_point_light_with_shadow", move || {
                f64::from(engine().renderer.add_point_light_with_shadow(
                    x as f32,
                    y as f32,
                    z as f32,
                    range as f32,
                    r as f32,
                    g as f32,
                    b as f32,
                    intensity as f32,
                ))
            })
        }

        // bloom_add_shadowed_spot_light  [issue #132 local VSM]
        #[no_mangle]
        pub extern "C" fn bloom_add_shadowed_spot_light(
            x: f64,
            y: f64,
            z: f64,
            direction_x: f64,
            direction_y: f64,
            direction_z: f64,
            range: f64,
            inner_cone_degrees: f64,
            outer_cone_degrees: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_add_shadowed_spot_light", move || {
                f64::from(engine().renderer.add_shadowed_spot_light(
                    x as f32,
                    y as f32,
                    z as f32,
                    direction_x as f32,
                    direction_y as f32,
                    direction_z as f32,
                    range as f32,
                    inner_cone_degrees as f32,
                    outer_cone_degrees as f32,
                    r as f32,
                    g as f32,
                    b as f32,
                    intensity as f32,
                ))
            })
        }

        // bloom_set_cursor_shape  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_cursor_shape(shape: f64) {
            $crate::ffi::guard("bloom_set_cursor_shape", move || {
                engine().input.cursor_shape = shape as u32;
            })
        }

        // bloom_enable_shadows  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_enable_shadows() -> f64 {
            $crate::ffi::guard_applied("bloom_enable_shadows", move || {
                engine().renderer.shadow_map.enable();
            })
        }

        // bloom_disable_shadows  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_disable_shadows() -> f64 {
            $crate::ffi::guard_applied("bloom_disable_shadows", move || {
                engine().renderer.shadow_map.disable();
            })
        }

        // bloom_dump_shadow_map  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_dump_shadow_map(path_ptr: *const u8) {
            $crate::ffi::guard("bloom_dump_shadow_map", move || {
                let path = $crate::string_header::str_from_header(path_ptr).to_string();
                engine().renderer.dump_shadow_map(&path);
            })
        }

        // bloom_enable_postfx  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_enable_postfx() {
            $crate::ffi::guard("bloom_enable_postfx", move || {
                let eng = engine();
                let w = eng.renderer.width();
                let h = eng.renderer.height();
                let fmt = eng.renderer.surface_format();
                eng.postfx = Some($crate::postfx::PostFxPipeline::new(
                    &eng.renderer.device,
                    w,
                    h,
                    fmt,
                ));
            })
        }

        // bloom_disable_postfx  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_disable_postfx() {
            $crate::ffi::guard("bloom_disable_postfx", move || {
                engine().postfx = None;
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_impulse_field(extent: f64, texels: f64, follow: f64) -> f64 {
            $crate::ffi::guard("bloom_set_impulse_field", move || {
                engine()
                    .renderer
                    .set_impulse_field(extent as f32, texels, follow != 0.0) as u8 as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_impulse_decay_seconds(seconds: f64) -> f64 {
            $crate::ffi::guard("bloom_set_impulse_decay_seconds", move || {
                engine().renderer.set_impulse_decay_seconds(seconds as f32) as u8 as f64
            })
        }

        // bloom_splat_impulse  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_splat_impulse(x: f64, z: f64, radius: f64, strength: f64) {
            $crate::ffi::guard("bloom_splat_impulse", move || {
                engine().renderer.impulse_field.submit_splat(
                    x as f32,
                    z as f32,
                    radius as f32,
                    strength as f32,
                );
            })
        }
    };
}
