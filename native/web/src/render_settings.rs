//! Renderer-settings FFI surface for web — wasm_bindgen wrappers over
//! the same shared engine methods native's define_core_ffi! generates
//! wrappers for. Split from lib.rs (2000-line file policy).

use crate::engine;
use wasm_bindgen::prelude::*;

// ---------------------------------------------------------------------------
// Renderer settings — parity with the native define_core_ffi! surface.
// (Added when tools/validate-ffi.js gained web coverage; these were the
// silent gaps that made web games' graphics settings no-ops.)
// ---------------------------------------------------------------------------

#[wasm_bindgen]
pub fn bloom_set_fog(
    r: f64,
    g: f64,
    b: f64,
    density: f64,
    height_ref: f64,
    height_falloff: f64,
) -> f64 {
    let r_ = engine();
    r_.renderer.set_fog_color(r as f32, g as f32, b as f32);
    r_.renderer.set_fog_density(density as f32);
    r_.renderer
        .set_fog_height_falloff(height_ref as f32, height_falloff as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_fog_start(d0: f64, ramp: f64) -> f64 {
    engine().renderer.set_fog_start(d0 as f32, ramp as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_fog(
    enabled: f64,
    density: f64,
    height_ref: f64,
    height_falloff: f64,
    range: f64,
) -> f64 {
    // Stored; the pass itself is desktop only (renderer/volumetric_fog.rs).
    engine().renderer.set_volumetric_fog(
        enabled != 0.0,
        density as f32,
        height_ref as f32,
        height_falloff as f32,
        range as f32,
    );
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_clouds(
    enabled: f64,
    base: f64,
    top: f64,
    coverage: f64,
    density: f64,
) -> f64 {
    // Stored; the pass itself is desktop only (renderer/volumetric_clouds.rs).
    engine().renderer.set_volumetric_clouds(
        enabled != 0.0,
        base as f32,
        top as f32,
        coverage as f32,
        density as f32,
    );
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_cloud_quality(quality: f64) -> f64 {
    engine()
        .renderer
        .set_volumetric_cloud_quality(quality.max(0.0) as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_cloud_shape(
    size: f64,
    detail_size: f64,
    detail_strength: f64,
    softness: f64,
) -> f64 {
    engine().renderer.set_volumetric_cloud_shape(
        size as f32,
        detail_size as f32,
        detail_strength as f32,
        softness as f32,
    );
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_cloud_base(flatness: f64, softness: f64) -> f64 {
    engine()
        .renderer
        .set_volumetric_cloud_base(flatness as f32, softness as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_cloud_reflections(on: f64) -> f64 {
    engine()
        .renderer
        .set_volumetric_cloud_reflections(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_cloud_light(ambient: f64, sun: f64, range: f64) -> f64 {
    engine()
        .renderer
        .set_volumetric_cloud_light(ambient as f32, sun as f32, range as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_fog_light(
    r: f64,
    g: f64,
    b: f64,
    sun_strength: f64,
    light_strength: f64,
    anisotropy: f64,
) -> f64 {
    engine().renderer.set_volumetric_fog_light(
        [r as f32, g as f32, b as f32],
        sun_strength as f32,
        light_strength as f32,
        anisotropy as f32,
    );
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_chromatic_aberration(strength: f64) -> f64 {
    engine().renderer.set_chromatic_aberration(strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_vignette(strength: f64, softness: f64) -> f64 {
    engine()
        .renderer
        .set_vignette(strength as f32, softness as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_film_grain(strength: f64) -> f64 {
    engine().renderer.set_film_grain(strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_sharpen_strength(strength: f64) -> f64 {
    engine().renderer.set_sharpen_strength(strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ssgi_probe_spacing(pixels: f64) -> f64 {
    engine()
        .renderer
        .set_ssgi_probe_spacing(pixels.max(0.0) as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_shadow_map_size(texels: f64) -> f64 {
    if bloom_shared::shadows::store_cascade_map_size(texels.max(0.0) as u32) {
        1.0
    } else {
        0.0
    }
}
#[wasm_bindgen]
pub fn bloom_set_irradiance_volume(data: String, contact: f64) -> f64 {
    engine()
        .renderer
        .set_irradiance_volume(&data, contact != 0.) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_irradiance_box(which: f64, data: String, contact: f64) -> f64 {
    engine()
        .renderer
        .set_irradiance_box(which, &data, contact != 0.) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_irradiance_box_intensity(which: f64, value: f64) -> f64 {
    engine().renderer.set_irradiance_box_intensity(which, value) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_bounce_light(r: f64, g: f64, b: f64, intensity: f64) -> f64 {
    engine().renderer.set_bounce_light(r, g, b, intensity);
    1.0
}
#[wasm_bindgen]
pub fn bloom_scene_set_hidden_residency(frames: f64) -> f64 {
    engine()
        .scene
        .set_hidden_residency(frames.max(0.0).min(u32::MAX as f64) as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_scene_set_warm_budget(triangles: f64) -> f64 {
    engine().scene.set_warm_budget(triangles.max(0.0) as u64);
    1.0
}
#[wasm_bindgen]
pub fn bloom_scene_warm_pending() -> f64 {
    engine().scene.warm_pending() as f64
}
#[wasm_bindgen]
pub fn bloom_scene_set_warm(handle: f64, warm: f64) -> f64 {
    engine().scene.set_warm(handle, warm != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ray_scene_skin_pool(on: f64) -> f64 {
    engine().renderer.set_ray_scene_skin_pool(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ray_scene_skin_pool_idle_frames(frames: f64) -> f64 {
    engine()
        .renderer
        .set_ray_scene_skin_pool_idle_frames(frames.max(0.0) as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_bounce_terms(ground: f64, wall: f64) -> f64 {
    engine().renderer.set_bounce_terms(ground, wall);
    1.0
}
/// No ray queries in a browser: there is no ray scene to keep.
#[wasm_bindgen]
pub fn bloom_set_ray_scene(_on: f64) -> f64 {
    0.0
}

#[wasm_bindgen]
pub fn bloom_set_traced_gi(on: f64) -> f64 {
    engine().renderer.set_traced_gi(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_get_traced_gi_active() -> f64 {
    engine().renderer.traced_gi_active() as u8 as f64
}
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_set_room_box(
    index: f64,
    cx: f64,
    cy: f64,
    cz: f64,
    yaw: f64,
    hx: f64,
    hy: f64,
    hz: f64,
) -> f64 {
    if !(index >= 0.0) {
        return 0.0;
    }
    engine()
        .renderer
        .set_room_box(index as usize, [cx, cy, cz], yaw, [hx, hy, hz]) as u8 as f64
}
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_set_room_patch(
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
}
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_set_room_occluder(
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
}
#[wasm_bindgen]
pub fn bloom_set_model_sheet_transmission(model: f64, amount: f64) -> f64 {
    engine()
        .renderer
        .set_model_sheet_transmission(model.to_bits(), amount as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_vertex_occlusion(on: f64) -> f64 {
    engine().renderer.set_vertex_occlusion(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_bounce_grid(data: String) -> f64 {
    engine().renderer.set_bounce_grid(&data) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_irradiance_intensity(value: f64) -> f64 {
    engine().renderer.set_irradiance_intensity(value as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_fiber_material_profile(name: String, value: f64) -> f64 {
    engine()
        .renderer
        .set_fiber_material_profile(&name, value as f32) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_leaf_material_profile(name: String, red: f64, green: f64, blue: f64) -> f64 {
    let share = (red >= 0.0).then(|| [red as f32, green as f32, blue as f32]);
    engine().renderer.set_leaf_material_profile(&name, share) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_model_leaf_transmission(handle: f64, red: f64, green: f64, blue: f64) -> f64 {
    let share = (red >= 0.0).then(|| [red as f32, green as f32, blue as f32]);
    engine()
        .renderer
        .set_model_leaf_transmission(handle.to_bits(), share) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_strand_light(pixels: f64) -> f64 {
    engine().renderer.set_strand_light(pixels as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_strand_light_steps(steps: f64) -> f64 {
    engine().renderer.set_strand_light_steps(steps as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_strand_light_ready() -> f64 {
    engine().renderer.strand_light_ready() as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_cutout_reconstruction(value: f64) -> f64 {
    engine().renderer.set_cutout_reconstruction(value != 0.);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_eye_material_profile(name: String, value: f64) -> f64 {
    engine()
        .renderer
        .set_eye_material_profile(&name, value as f32) as u8 as f64
}
/// Temporal-reactive coverage of a custom material: 0 off, 1 the default.
#[wasm_bindgen]
pub fn bloom_set_material_reactive(material: f64, mode: f64) -> f64 {
    let applied = mode >= 0.0
        && mode.fract() == 0.0
        && engine()
            .renderer
            .set_material_reactive(material as u32, mode as u32);
    f64::from(u8::from(applied))
}
/// Temporal-reactive coverage scale of imported materials by name suffix.
#[wasm_bindgen]
pub fn bloom_set_material_reactive_profile(name: String, scale: f64) -> f64 {
    engine()
        .renderer
        .set_material_reactive_profile(&name, scale as f32) as u8 as f64
}
/// Platform-upscaler reactive mask value of opaque and cut-out materials by name suffix.
#[wasm_bindgen]
pub fn bloom_set_material_reactive_value(name: String, value: f64) -> f64 {
    engine()
        .renderer
        .set_material_reactive_value(&name, value as f32) as u8 as f64
}
/// Always 1: on the web nothing compiles ahead of its first use.
#[wasm_bindgen]
pub fn bloom_materials_ready() -> f64 {
    engine().renderer.materials_ready() as u8 as f64
}
/// Micro-shadowing strength of imported materials by name suffix (a negative strength removes the rule).
#[wasm_bindgen]
pub fn bloom_set_material_micro_shadow(name: String, strength: f64) -> f64 {
    engine()
        .renderer
        .set_material_micro_shadow(&name, strength as f32) as u8 as f64
}
/// Micro-shadowing strength of every material no rule names.
#[wasm_bindgen]
pub fn bloom_set_micro_shadow_default(strength: f64) -> f64 {
    engine().renderer.set_micro_shadow_default(strength as f32) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_portrait_shadow_range(value: f64) -> f64 {
    engine().renderer.set_portrait_shadow_range(value as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_character_shadow_capacity(tiles: f64) -> f64 {
    bloom_shared::character_shadows::store_capacity(tiles.max(0.0) as u32) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_skin_scattering_capacity(on: f64) -> f64 {
    bloom_shared::renderer::skin_scattering::store_requested(on != 0.0) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_skin_scattering(rr: f64, rg: f64, rb: f64, ar: f64, ag: f64, ab: f64) -> f64 {
    engine().renderer.set_skin_scattering(
        [rr as f32, rg as f32, rb as f32],
        [ar as f32, ag as f32, ab as f32],
    ) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_character_shadows(count: f64, range: f64) -> f64 {
    engine()
        .renderer
        .set_character_shadows(count.max(0.0) as u32, range as f32) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_skin_material_profile(name: String, r: f64, g: f64, b: f64) -> f64 {
    engine()
        .renderer
        .set_skin_material_profile(&name, [r as f32, g as f32, b as f32]) as u8 as f64
}
/// No files on the web: the page's glue fetches the fabric's six images and calls
/// `bloom_register_fabric_bytes`; this form exists for the FFI manifest and returns 0.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_register_fabric(
    _name: String,
    _prefix: String,
    _tile_m: f64,
    _yarns_u: f64,
    _yarns_v: f64,
    _repeat_u: f64,
    _repeat_v: f64,
    _sheen_r: f64,
    _sheen_g: f64,
    _sheen_b: f64,
    _sheen_roughness: f64,
) -> f64 {
    0.0
}
/// `bloom_register_fabric` with the six images as whole files' bytes (the glue fetches
/// `<prefix>_albedo.png`, `_ao.png`, `_rough.png`, `_height.png`, `_sheen.png` and
/// `_normal.png`). 1 when registered.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_register_fabric_bytes(
    name: String,
    albedo: &[u8],
    occlusion: &[u8],
    roughness: &[u8],
    height: &[u8],
    sheen: &[u8],
    normal: &[u8],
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
    use bloom_shared::renderer::fabric_layer::{FabricDesc, FabricFiles};
    let desc = FabricDesc::from_numbers(
        tile_m,
        [yarns_u, yarns_v],
        [repeat_u, repeat_v],
        [sheen_r, sheen_g, sheen_b],
        sheen_roughness,
    );
    let files = FabricFiles {
        albedo,
        occlusion,
        roughness,
        height,
        sheen,
        normal,
    };
    match engine()
        .renderer
        .register_fabric_files(&name, &desc, &files)
    {
        Ok(()) => 1.0,
        Err(error) => {
            web_sys::console::warn_1(
                &format!("[bloom] fabric {name:?} not registered: {error:?}").into(),
            );
            0.0
        }
    }
}
/// No files on the web: the page's glue asks `bloom_cooked_fabric_files_wanted` and calls
/// `bloom_register_cooked_fabric_bytes`; this form exists for the FFI manifest and returns 0.
#[wasm_bindgen]
pub fn bloom_register_cooked_fabric(_name: String, _prefix: String) -> f64 {
    0.0
}
/// The files of a cooked fabric, comma between, in the order this device wants them.
#[wasm_bindgen]
pub fn bloom_cooked_fabric_files_wanted(prefix: &str) -> String {
    engine().renderer.cooked_fabric_files(prefix).join(",")
}
/// `bloom_register_cooked_fabric` with the file's bytes. 1 when registered.
#[wasm_bindgen]
pub fn bloom_register_cooked_fabric_bytes(name: String, file: &[u8]) -> f64 {
    let (registered, line) = match engine().renderer.register_cooked_fabric(&name, file) {
        Ok(note) => (1.0, note),
        Err(error) => (
            0.0,
            Some(format!("fabric {name:?} not registered: {error:?}")),
        ),
    };
    if let Some(line) = line {
        web_sys::console::warn_1(&format!("[bloom] {line}").into());
    }
    registered
}
#[wasm_bindgen]
pub fn bloom_set_fabric_material_shift(name: String, moved: f64) -> f64 {
    engine()
        .renderer
        .set_fabric_material_shift(&name, moved != 0.0) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_fabric_detail(level: f64) -> f64 {
    engine()
        .renderer
        .set_fabric_detail(level.clamp(0.0, 2.0) as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_fabrics_ready() -> f64 {
    engine().renderer.fabrics_ready() as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_texture_array_anisotropy(samples: f64) -> f64 {
    engine()
        .renderer
        .set_texture_array_anisotropy(samples.clamp(1.0, 16.0) as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_fabric_facet_shading(on: f64) -> f64 {
    engine().renderer.set_fabric_facet_shading(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_shadow_filter_4tap(on: f64) -> f64 {
    engine().renderer.set_shadow_filter_4tap(on != 0.0);
    1.0
}
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_set_far_shadow(
    cx: f64,
    cz: f64,
    half_x: f64,
    half_z: f64,
    y_min: f64,
    y_max: f64,
    refresh: f64,
) -> f64 {
    engine().renderer.set_far_shadow(
        cx as f32,
        cz as f32,
        half_x as f32,
        half_z as f32,
        y_min as f32,
        y_max as f32,
        refresh.max(1.0) as u32,
    );
    1.0
}
#[wasm_bindgen]
pub fn bloom_far_shadow_stat(which: f64) -> f64 {
    engine().renderer.far_shadow_stat(which as u32)
}
#[wasm_bindgen]
pub fn bloom_set_shadow_cascade_stagger(on: f64) -> f64 {
    engine().renderer.set_shadow_cascade_stagger(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_light_config(key: f64, value: f64) -> f64 {
    f64::from(engine().renderer.light_config(key as u32, value as f32))
}
#[wasm_bindgen]
pub fn bloom_set_draw_shadow_casting(on: f64) -> f64 {
    engine().renderer.set_immediate_cast_shadows(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_draw_dissolve(d: f64) -> f64 {
    engine().renderer.set_immediate_dissolve(d);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_draw_local_shadow_casting(on: f64) -> f64 {
    engine().renderer.set_immediate_local_cast(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_max_texture_size(px: f64) -> f64 {
    bloom_shared::models::set_max_model_texture_size(if px > 0.0 { px as u32 } else { 0 });
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_texture_array_detail(drop_levels: f64, max_size: f64) -> f64 {
    bloom_shared::texture_array_detail::set_game_detail(
        bloom_shared::texture_array_detail::ArrayDetail {
            drop_levels: drop_levels.clamp(0.0, 16.0) as u32,
            max_size: max_size.max(0.0) as u32,
        },
    );
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_texture_streaming(_budget_mb: f64) -> f64 {
    // Not on the web: models arrive as bytes with no file to read levels
    // from later. 0 tells the game nothing was turned on.
    0.0
}
#[wasm_bindgen]
pub fn bloom_set_shadow_distance(metres: f64) -> f64 {
    engine().renderer.set_shadow_distance(metres as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ssao_downscale(divisor: f64) -> f64 {
    engine()
        .renderer
        .set_ssao_downscale(divisor.max(0.0) as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_sun_shafts(strength: f64, decay: f64, r: f64, g: f64, b: f64) -> f64 {
    let eng = engine();
    eng.renderer.set_sun_shaft_strength(strength as f32);
    eng.renderer.set_sun_shaft_decay(decay as f32);
    eng.renderer
        .set_sun_shaft_color(r as f32, g as f32, b as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_taa_outline_history(on: f64) -> f64 {
    engine().renderer.set_taa_outline_history(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_temporal_mip_bias(offset: f64) -> f64 {
    engine().renderer.set_temporal_mip_bias(offset) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_scene_edge_filter(mode: f64) -> f64 {
    engine().renderer.set_scene_edge_filter(mode) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_set_taa_far_match(on: f64) -> f64 {
    engine().renderer.set_taa_far_match(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_taa_near_match(distance: f64) -> f64 {
    engine().renderer.set_taa_near_match(distance);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_taa_soft_current(radius: f64) -> f64 {
    engine().renderer.set_taa_soft_current(radius);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_material_env_procedural(on: f64) -> f64 {
    engine().renderer.set_material_env_procedural(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_env_cloud_blend(on: f64) -> f64 {
    engine().renderer.set_env_cloud_blend(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_aerial_far(on: f64) -> f64 {
    engine().renderer.set_aerial_far(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_cloud_aerial_perspective(on: f64) -> f64 {
    engine().renderer.set_cloud_aerial_perspective(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_cloud_ambient_tint(r: f64, g: f64, b: f64) -> f64 {
    engine()
        .renderer
        .set_volumetric_cloud_ambient_tint(r as f32, g as f32, b as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_cloud_depth_history(on: f64) -> f64 {
    engine()
        .renderer
        .set_volumetric_cloud_depth_history(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_cloud_sun(
    dx: f64,
    dy: f64,
    dz: f64,
    r: f64,
    g: f64,
    b: f64,
    intensity: f64,
) -> f64 {
    engine().renderer.set_volumetric_cloud_sun(
        [dx as f32, dy as f32, dz as f32],
        [r as f32, g as f32, b as f32],
        intensity as f32,
    ) as u8 as f64
}
#[wasm_bindgen]
pub fn bloom_clear_volumetric_cloud_sun() -> f64 {
    engine().renderer.clear_volumetric_cloud_sun();
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_sun_shaft_reach(metres: f64) -> f64 {
    engine().renderer.set_sun_shaft_reach(metres as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_auto_exposure(on: f64) -> f64 {
    engine().renderer.set_auto_exposure(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_manual_exposure(value: f64) -> f64 {
    engine().renderer.set_manual_exposure(value as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_white_balance(kelvin: f64, strength: f64) -> f64 {
    engine()
        .renderer
        .set_white_balance(kelvin as f32, strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_camera_clip_planes(near: f64, far: f64) -> f64 {
    engine()
        .renderer
        .set_camera_clip_planes(near as f32, far as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_taa_enabled(on: f64) -> f64 {
    engine().renderer.set_taa_enabled(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_temporal_upscale(mode: f64) -> f64 {
    engine()
        .renderer
        .set_temporal_upscale_mode(mode.max(0.0) as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_reset_temporal_history() -> f64 {
    engine().renderer.reset_temporal_history();
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_auto_camera_cut(metres: f64, degrees: f64) -> f64 {
    engine()
        .renderer
        .set_auto_camera_cut(metres as f32, degrees as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_scene_covered(covered: f64) -> f64 {
    engine().renderer.set_scene_covered(covered > 0.5);
    1.0
}
#[wasm_bindgen]
pub fn bloom_scene_ready() -> f64 {
    if engine().renderer.scene_ready() {
        1.0
    } else {
        0.0
    }
}
#[wasm_bindgen]
pub fn bloom_set_cover_warmup_frames(unchanged: f64, changed: f64) -> f64 {
    engine().renderer.set_cover_warmup_frames(
        unchanged.clamp(0.0, 600.0) as u32,
        changed.clamp(0.0, 600.0) as u32,
    );
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_cover_budgets(
    blas_triangles: f64,
    texture_chains: f64,
    texture_bytes: f64,
) -> f64 {
    engine().renderer.set_cover_budgets(
        blas_triangles.clamp(0.0, u32::MAX as f64) as u32,
        texture_chains.clamp(0.0, 1024.0) as usize,
        texture_bytes.clamp(0.0, (1u64 << 32) as f64) as usize,
    );
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_hardware_rays(_on: f64) -> f64 {
    0.0
}
/// No platform upscaler on the web (RFC 0003): never applied.
#[wasm_bindgen]
pub fn bloom_set_platform_upscaler(_on: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_set_occlusion_culling(on: f64) -> f64 {
    engine().renderer.occlusion.enabled = on != 0.0;
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_render_scale(scale: f64) -> f64 {
    engine().renderer.set_render_scale(scale as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_get_render_scale() -> f64 {
    engine().renderer.render_scale() as f64
}
#[wasm_bindgen]
pub fn bloom_set_upscale_mode(mode: f64) -> f64 {
    engine().renderer.set_upscale_mode(mode as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_cas_strength(strength: f64) -> f64 {
    engine().renderer.set_cas_strength(strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_get_physical_width() -> f64 {
    engine().renderer.physical_width() as f64
}
#[wasm_bindgen]
pub fn bloom_get_physical_height() -> f64 {
    engine().renderer.physical_height() as f64
}
#[wasm_bindgen]
pub fn bloom_set_auto_resolution(target_hz: f64, enabled: f64) -> f64 {
    let eng = engine();
    if enabled != 0.0 {
        let current = eng.renderer.render_scale();
        eng.drs.enable(target_hz as f32, current);
    } else {
        eng.drs.disable();
    }
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_aerial_perspective(strength: f64) -> f64 {
    engine()
        .renderer
        .set_aerial_perspective_strength(strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_env_intensity(intensity: f64) -> f64 {
    engine().renderer.set_env_intensity(intensity as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ssgi_enabled(enabled: f64) -> f64 {
    engine().renderer.set_ssgi_enabled(enabled != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ssgi_intensity(intensity: f64) -> f64 {
    engine().renderer.set_ssgi_intensity(intensity as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ray_skin_cut(far: f64, behind: f64) -> f64 {
    engine()
        .renderer
        .set_ray_skin_cut(far as f32, behind as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ray_skin_turns(from: f64, every: f64) -> f64 {
    engine()
        .renderer
        .set_ray_skin_turns(from as f32, every.max(0.0) as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_skin_cor_min_pixels_per_metre(value: f64) -> f64 {
    engine()
        .renderer
        .set_skin_cor_min_pixels_per_metre(value as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_skin_lod_bias(bias: f64) -> f64 {
    engine().renderer.set_skin_lod_bias(bias as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_skin_lod_force(force: f64) -> f64 {
    engine().renderer.set_skin_lod_force(force as i32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_skin_lod_first(first: f64) -> f64 {
    engine().renderer.set_skin_lod_first(first as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_blas_build_triangle_budget(triangles: f64) -> f64 {
    let eng = engine();
    let stream = &eng.world_stream;
    let open = stream.open.then_some(stream.config.blas_triangles);
    let triangles = triangles.clamp(0.0, u32::MAX as f64) as u32;
    eng.renderer.set_blas_build_triangle_budget(triangles, open);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_blas_compaction_budget(mib: f64) -> f64 {
    let bytes = (mib.max(0.0) * 1048576.0) as u64;
    engine().scene.set_blas_compaction_budget(bytes);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_blas_loading_limit(mib: f64) -> f64 {
    let bytes = (mib.max(0.0) * 1048576.0) as u64;
    engine().scene.set_blas_loading_limit(bytes);
    1.0
}
#[wasm_bindgen]
pub fn bloom_blas_pending() -> f64 {
    bloom_shared::renderer::blas_pending() as f64
}
#[wasm_bindgen]
pub fn bloom_set_ssgi_radius(radius: f64) -> f64 {
    engine().renderer.set_ssgi_radius(radius as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_dof(enabled: f64, focus_distance: f64, aperture: f64) -> f64 {
    let r = &mut engine().renderer;
    r.set_dof_enabled(enabled != 0.0);
    r.set_dof_focus_distance(focus_distance as f32);
    r.set_dof_aperture(aperture as f32);
    1.0
}
// Colour grading reads a file; the web build has no synchronous file read, so
// the table is not loadable there yet. Strength still applies (to nothing).
#[wasm_bindgen]
pub fn bloom_set_color_grade(_path: f64, _strength: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_set_color_grade_strength(strength: f64) -> f64 {
    engine().renderer.set_color_grade_strength(strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_write_color_grade_neutral(_path: f64, _size: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_set_dof_bokeh(enabled: f64) -> f64 {
    engine().renderer.set_dof_bokeh(enabled != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_dof_lens(focal_mm: f64, f_number: f64, sensor_height_mm: f64) -> f64 {
    engine()
        .renderer
        .set_dof_lens(focal_mm as f32, f_number as f32, sensor_height_mm as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_dof_range(near_sharp: f64, far_sharp: f64, max_blur: f64) -> f64 {
    engine()
        .renderer
        .set_dof_range(near_sharp as f32, far_sharp as f32, max_blur as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_bloom_intensity(value: f64) -> f64 {
    engine().renderer.set_bloom_intensity(value as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_tonemap(kind: f64) -> f64 {
    engine().renderer.set_tonemap_kind(kind as u32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_color_saturation(value: f64) -> f64 {
    engine().renderer.set_color_saturation(value as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_auto_exposure_key(key: f64) -> f64 {
    engine().renderer.set_auto_exposure_key(key as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_auto_exposure_rate(rate: f64) -> f64 {
    engine().renderer.set_auto_exposure_rate(rate as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_get_scene_luminance(percentile: f64) -> f64 {
    engine()
        .renderer
        .scene_luminance(percentile)
        .unwrap_or(-1.0)
}

#[wasm_bindgen]
pub fn bloom_get_scene_luminance_age() -> f64 {
    engine()
        .renderer
        .scene_luminance_age()
        .map_or(-1.0, |age| age as f64)
}

// Render quality toggles (individual + preset) — ticket 011.
// These mirror native's settings surface so browser games never discover
// missing controls only after deployment.
#[wasm_bindgen]
pub fn bloom_set_quality_preset(preset: f64) -> f64 {
    engine().renderer.apply_quality_preset(preset as u32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_shadows_enabled(on: f64) -> f64 {
    engine().renderer.set_shadows_enabled(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_shadows_always_fresh(on: f64) -> f64 {
    engine().renderer.set_shadows_always_fresh(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_bloom_enabled(on: f64) -> f64 {
    engine().renderer.set_bloom_enabled(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssao_enabled(on: f64) -> f64 {
    engine().renderer.set_ssao_enabled(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssao_intensity(value: f64) -> f64 {
    engine().renderer.set_ssao_strength(value as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssao_radius(world_radius: f64) -> f64 {
    engine().renderer.set_ssao_radius(world_radius as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_contact_occlusion(strength: f64) -> f64 {
    engine().renderer.set_contact_occlusion(strength as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_contact_occlusion_radius(metres: f64) -> f64 {
    engine()
        .renderer
        .set_contact_occlusion_radius(metres as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_contact_occlusion_downscale(divisor: f64) -> f64 {
    engine()
        .renderer
        .set_contact_occlusion_downscale(divisor as u32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_contact_occlusion_in_light(share: f64) -> f64 {
    engine()
        .renderer
        .set_contact_occlusion_in_light(share as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_wind(dir_x: f64, dir_z: f64, amplitude: f64, frequency: f64) -> f64 {
    engine().renderer.set_wind(
        dir_x as f32,
        dir_z as f32,
        amplitude as f32,
        frequency as f32,
    );
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_output_scale(scale: f64) -> f64 {
    engine().renderer.set_output_scale(scale as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_get_output_scale() -> f64 {
    engine().renderer.output_scale() as f64
}

#[wasm_bindgen]
pub fn bloom_set_model_foliage_wind(model: f64, amount: f64) -> f64 {
    engine()
        .renderer
        .set_model_foliage_wind(model.to_bits(), amount as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_foliage_shadow_motion(on: f64) -> f64 {
    engine().renderer.set_foliage_shadow_motion(on > 0.5);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_weather(cloud_cover: f64, wetness: f64) -> f64 {
    engine()
        .renderer
        .set_weather(cloud_cover as f32, wetness as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_cutout_env_specular(keep: f64) -> f64 {
    engine().renderer.set_cutout_env_specular(keep as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_cutout_edge_fade(full: f64, none: f64) -> f64 {
    engine()
        .renderer
        .set_cutout_edge_fade(full as f32, none as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_cloud_shadows(
    strength: f64,
    deck_height: f64,
    feature_scale: f64,
    drift_speed: f64,
) -> f64 {
    engine().renderer.set_cloud_shadows(
        strength as f32,
        deck_height as f32,
        feature_scale as f32,
        drift_speed as f32,
    );
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssr_enabled(on: f64) -> f64 {
    engine().renderer.set_ssr_enabled(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssr_view_fix(on: f64) -> f64 {
    engine().renderer.set_ssr_view_fix(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssr_range(max_distance: f64, steps: f64, curve: f64) -> f64 {
    engine()
        .renderer
        .set_ssr_range(max_distance as f32, steps as f32, curve as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssr_strength(strength: f64) -> f64 {
    engine().renderer.set_ssr_strength(strength as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_motion_blur_enabled(on: f64) -> f64 {
    engine().renderer.set_motion_blur_enabled(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_sss_enabled(on: f64) -> f64 {
    engine().renderer.set_sss_enabled(on != 0.0);
    1.0
}

// LOD: pointer-taking variants share the cross-module WASM memory TODO
// with bloom_scene_update_geometry above; the model-based variant works.
#[wasm_bindgen]
pub fn bloom_scene_set_lod(
    _handle: f64,
    _lod_index: f64,
    _vert_ptr: f64,
    _vert_count: f64,
    _idx_ptr: f64,
    _idx_count: f64,
    _max_coverage: f64,
) -> f64 {
    // TODO: Phase 4 — pointer/buffer passing from Perry WASM linear memory.
    0.0
}
#[wasm_bindgen]
pub fn bloom_scene_attach_model_lod(
    node: f64,
    model: f64,
    mesh_index: f64,
    lod_index: f64,
    max_coverage: f64,
) -> f64 {
    let eng = engine();
    let mi = mesh_index as usize;
    let Some(md) = eng.models.models.get(model) else {
        return 0.0;
    };
    if mi >= md.meshes.len() {
        return 0.0;
    }
    let mesh = &md.meshes[mi];
    let (v, i) = (mesh.vertices.to_vertices(), mesh.indices.clone());
    eng.scene
        .set_lod_geometry(node, lod_index as usize, v, i, max_coverage as f32);
    1.0
}

// Shadows from local lights on material-path receivers
// (shared renderer/local_light_shadows.rs). The browser build does not carry
// the two extra material bindings, so the shared renderer reports 0 here and
// submits the light unshadowed: the same calls are safe on every platform.
#[wasm_bindgen]
pub fn bloom_set_local_light_shadows(max_lights: f64, resolution: f64) -> f64 {
    f64::from(engine().renderer.set_local_light_shadows(
        max_lights.clamp(0.0, 16.0) as u32,
        resolution.clamp(0.0, 4096.0) as u32,
    ))
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_add_point_light_with_shadow(
    x: f64,
    y: f64,
    z: f64,
    range: f64,
    r: f64,
    g: f64,
    b: f64,
    intensity: f64,
) -> f64 {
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
}
/// Debug views (renderer/debug_view.rs): the local-light ones need local-light
/// shadows, which web does not carry, so this answers 0 for them.
#[wasm_bindgen]
pub fn bloom_set_debug_view(mode: f64, index: f64) -> f64 {
    let mode = if mode >= 0.0 { mode as u32 } else { u32::MAX };
    f64::from(u8::from(
        engine().renderer.set_debug_view(mode, index as i32),
    ))
}
