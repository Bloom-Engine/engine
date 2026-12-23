//! Loading models by path and over frames: none of it on the web, where models arrive as fetched
//! bytes (`bloom_load_model_bytes`, `bloom_stage_model_bytes`). Virtual geometry: its archive too.

use crate::engine;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn bloom_load_model(_path: f64) -> f64 {
    0.0
}

/// No file system to warm on the web: models come as bytes.
#[wasm_bindgen]
pub fn bloom_prefetch_model(_path: f64) -> f64 {
    0.0
}

/// The web keeps its CPU geometry: a node there copies a model's vertices when it is attached.
#[wasm_bindgen]
pub fn bloom_set_model_cpu_geometry(_keep: f64) -> f64 {
    0.0
}

/// The web keeps it for skinned and morphed models too: without compute (WebGL2) it morphs from it.
#[wasm_bindgen]
pub fn bloom_set_model_skinned_cpu_geometry(_keep: f64) -> f64 {
    0.0
}

/// Whether models loaded from now on multiply their glow by KHR_materials_emissive_strength.
#[wasm_bindgen]
pub fn bloom_set_emissive_strength_honoured(on: f64) -> f64 {
    bloom_shared::models::set_emissive_strength_honoured(on != 0.0);
    1.0
}

/// Nothing streams on the web: a model's textures are whole from the start.
#[wasm_bindgen]
pub fn bloom_raise_model_textures(_handle: f64, _max_dim: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_model_textures_ready(_handle: f64) -> f64 {
    1.0
}
#[wasm_bindgen]
pub fn bloom_release_model_textures(_handle: f64) {}

/// Models come as bytes on the web (as `bloom_load_model`): nothing loads by path.
#[wasm_bindgen]
pub fn bloom_load_model_async(_path: f64) -> f64 {
    0.0
}

/// A model made from bytes is ready at once.
#[wasm_bindgen]
pub fn bloom_is_model_ready(handle: f64) -> f64 {
    engine().models.get(handle).is_some() as u8 as f64
}

#[wasm_bindgen]
pub fn bloom_model_load_progress(handle: f64) -> f64 {
    if engine().models.get(handle).is_some() {
        1.0
    } else {
        -1.0
    }
}

/// Nothing loads over frames on the web.
#[wasm_bindgen]
pub fn bloom_set_model_upload_budget(_megabytes: f64) -> f64 {
    0.0
}

/// Nothing loads over frames on the web.
#[wasm_bindgen]
pub fn bloom_set_model_build_budget(_ms: f64) -> f64 {
    0.0
}

/// Nothing loads over frames on the web.
#[wasm_bindgen]
pub fn bloom_set_model_load_priority(_handle: f64, _priority: f64) -> f64 {
    0.0
}

/// The web keeps no streaming budget.
#[wasm_bindgen]
pub fn bloom_set_streaming_budget(_megabytes: f64) -> f64 {
    0.0
}

#[wasm_bindgen]
pub fn bloom_streaming_resident_mb() -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_texture_streaming_resident_mb() -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_texture_streaming_whole_mb() -> f64 {
    0.0
}
/// Nothing streams on the web, so there is nothing to keep within a budget; the textures are counted.
#[wasm_bindgen]
pub fn bloom_set_texture_budget(_megabytes: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_hint_texture_view(_x: f64, _y: f64, _z: f64, _fov_y: f64, _frames: f64) {}
#[wasm_bindgen]
pub fn bloom_textures_settled() -> f64 {
    1.0
}
#[wasm_bindgen]
pub fn bloom_texture_memory(what: f64) -> f64 {
    engine().renderer.texture_memory_figure(what as u32)
}

// Virtual geometry in the browser: shade mode for virtual geometry alone (the
// browser has no primitive index; the virtual raster takes the triangle from
// the vertex index), the archive fetched as bytes by the glue
// (`bloom_model_attach_virtual_geometry_bytes`).
#[wasm_bindgen]
pub fn bloom_request_virtual_geometry() -> f64 {
    #[cfg(feature = "models3d")]
    {
        if bloom_shared::renderer::Renderer::request_virtual_geometry() {
            1.0
        } else {
            0.0
        }
    }
    #[cfg(not(feature = "models3d"))]
    0.0
}

#[wasm_bindgen]
pub fn bloom_enable_virtual_geometry(pool_megabytes: f64) -> f64 {
    #[cfg(feature = "models3d")]
    {
        let megabytes = pool_megabytes.max(0.0) as u32;
        if megabytes > 0 {
            bloom_shared::quality_pins::pin(bloom_shared::quality_pins::Knob::VirtualGeometryPool);
        }
        match engine().renderer.enable_virtual_models(megabytes) {
            Ok(()) => 1.0,
            Err(error) => {
                web_sys_log(&format!("bloom: virtual geometry stays off: {error}"));
                0.0
            }
        }
    }
    #[cfg(not(feature = "models3d"))]
    {
        let _ = pool_megabytes;
        0.0
    }
}

/// The path form is the glue's: it fetches the archive and calls
/// `bloom_model_attach_virtual_geometry_bytes`.
#[wasm_bindgen]
pub fn bloom_model_attach_virtual_geometry(_p0: f64, _p1: f64) -> f64 {
    0.0
}

/// Attach a cooked archive to a loaded model, from its bytes.
#[wasm_bindgen]
pub fn bloom_model_attach_virtual_geometry_bytes(handle: f64, data: &[u8]) -> f64 {
    #[cfg(feature = "models3d")]
    {
        let eng = engine();
        if !eng.renderer.virtual_models_enabled() {
            return 0.0;
        }
        let bloom_shared::engine::EngineState {
            ref models,
            ref mut renderer,
            ..
        } = *eng;
        let Some(model) = models.get(handle) else {
            return 0.0;
        };
        match renderer.attach_model_virtual_geometry(handle.to_bits(), model, data.to_vec()) {
            Ok(()) => 1.0,
            Err(error) => {
                web_sys_log(&format!(
                    "bloom: virtual geometry archive not attached: {error}"
                ));
                0.0
            }
        }
    }
    #[cfg(not(feature = "models3d"))]
    {
        let _ = (handle, data);
        0.0
    }
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_draw_model_virtual_transform16(
    handle: f64,
    m0: f64,
    m1: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    m5: f64,
    m6: f64,
    m7: f64,
    m8: f64,
    m9: f64,
    m10: f64,
    m11: f64,
    m12: f64,
    m13: f64,
    m14: f64,
    m15: f64,
    color_packed_argb: f64,
) -> f64 {
    #[cfg(feature = "models3d")]
    {
        let bits = color_packed_argb as u32;
        let a = ((bits >> 24) & 0xff) as f32 / 255.0;
        let r = ((bits >> 16) & 0xff) as f32 / 255.0;
        let g = ((bits >> 8) & 0xff) as f32 / 255.0;
        let b = (bits & 0xff) as f32 / 255.0;
        let s = [
            m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15,
        ];
        let mut mat = [[0.0f32; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                mat[col][row] = s[col * 4 + row] as f32;
            }
        }
        if engine()
            .renderer
            .draw_model_virtual(handle.to_bits(), mat, [r, g, b, a])
        {
            1.0
        } else {
            0.0
        }
    }
    #[cfg(not(feature = "models3d"))]
    {
        let _ = (
            handle,
            m0,
            m1,
            m2,
            m3,
            m4,
            m5,
            m6,
            m7,
            m8,
            m9,
            m10,
            m11,
            m12,
            m13,
            m14,
            m15,
            color_packed_argb,
        );
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_set_virtual_geometry_error_pixels(pixels: f64) -> f64 {
    #[cfg(feature = "models3d")]
    {
        bloom_shared::quality_pins::pin(bloom_shared::quality_pins::Knob::VirtualGeometryError);
        let renderer = &mut engine().renderer;
        renderer.set_virtual_model_error_pixels(pixels as f32);
        if renderer.virtual_models_enabled() {
            1.0
        } else {
            0.0
        }
    }
    #[cfg(not(feature = "models3d"))]
    {
        let _ = pixels;
        0.0
    }
}

/// 0 resident bytes, 1 pool bytes, 2 resident pages, 3 placements last frame.
#[wasm_bindgen]
pub fn bloom_virtual_geometry_stat(which: f64) -> f64 {
    #[cfg(feature = "models3d")]
    {
        let stats = engine().renderer.virtual_model_stats();
        stats.get(which as usize).copied().unwrap_or(0.0)
    }
    #[cfg(not(feature = "models3d"))]
    {
        let _ = which;
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_scene_attach_virtual_model(
    node_handle: f64,
    model_handle: f64,
    mesh_index: f64,
) -> f64 {
    #[cfg(feature = "models3d")]
    {
        let eng = engine();
        let mi = mesh_index as usize;
        let Some(model_data) = eng.models.models.get(model_handle) else {
            return 0.0;
        };
        if mi >= model_data.meshes.len() {
            return 0.0;
        }
        let source_transform = model_data.mesh_transform(mi);
        let source_cast_shadow = model_data.mesh_cast_shadow(mi);
        match eng.renderer.virtual_node_role(model_handle.to_bits(), mi) {
            Some(bloom_shared::renderer::VirtualNodeRole::Virtual { proxy, link }) => {
                eng.scene.attach_virtual_proxy(
                    node_handle,
                    proxy,
                    source_transform,
                    source_cast_shadow,
                    link,
                );
                1.0
            }
            Some(bloom_shared::renderer::VirtualNodeRole::Compatibility) => {
                eng.scene.attach_model_mesh(
                    node_handle,
                    std::sync::Arc::clone(&model_data.meshes[mi]),
                    source_transform,
                    source_cast_shadow,
                );
                eng.scene
                    .set_node_joint(node_handle, model_data.mesh_joint(mi));
                2.0
            }
            None => 0.0,
        }
    }
    #[cfg(not(feature = "models3d"))]
    {
        let _ = (node_handle, model_handle, mesh_index);
        0.0
    }
}

#[wasm_bindgen]
pub fn bloom_set_virtual_geometry_proxy_error(relative_error: f64) -> f64 {
    #[cfg(feature = "models3d")]
    {
        engine()
            .renderer
            .set_virtual_model_proxy_error(relative_error as f32);
        1.0
    }
    #[cfg(not(feature = "models3d"))]
    {
        let _ = relative_error;
        0.0
    }
}

#[cfg(feature = "models3d")]
fn web_sys_log(message: &str) {
    crate::console_warn(message);
}

// A WebGPU error scope resolves in a later microtask. Pop all three
// immediately, before the next engine call can issue unrelated commands.
#[wasm_bindgen(inline_js = r#"
export function beginAtmosphereCheck() {
    const device = globalThis.__bloomGpu.device;
    for (const kind of ['out-of-memory', 'internal', 'validation']) device.pushErrorScope(kind);
}
export async function endAtmosphereCheck() {
    const device = globalThis.__bloomGpu.device;
    const errors = await Promise.all([device.popErrorScope(), device.popErrorScope(), device.popErrorScope()]);
    const error = errors.find(Boolean);
    if (error) throw error.message;
}
"#)]
extern "C" {
    fn beginAtmosphereCheck();
    fn endAtmosphereCheck() -> js_sys::Promise;
}

#[wasm_bindgen]
pub fn bloom_set_imposter_atmosphere(source: &str) -> f64 {
    use std::sync::atomic::{AtomicU32, Ordering};
    // A clear or a newer setter supersedes an outstanding check.
    static REVISION: AtomicU32 = AtomicU32::new(0);
    let revision = REVISION.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    if source.is_empty() {
        return engine().renderer.set_imposter_atmosphere(source) as f64;
    }
    beginAtmosphereCheck();
    let candidate = engine().renderer.prepare_web_imposter_atmosphere(source);
    let check = wasm_bindgen_futures::JsFuture::from(endAtmosphereCheck());
    let Ok(finish) = candidate else { return 1.0 };
    wasm_bindgen_futures::spawn_local(async move {
        let result = check
            .await
            .map(|_| ())
            .map_err(|err| err.as_string().unwrap_or_else(|| format!("{err:?}")));
        if REVISION.load(Ordering::Relaxed) == revision {
            finish(&mut engine().renderer, result);
        }
    });
    0.0
}

#[wasm_bindgen]
pub fn bloom_get_imposter_atmosphere_error() -> String {
    engine().renderer.imposter_atmosphere_error().to_owned()
}

#[wasm_bindgen]
pub fn bloom_load_imposter(_path: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_load_imposter_bytes(bytes: &[u8]) -> f64 {
    engine().renderer.load_imposter(bytes) as f64
}
#[wasm_bindgen]
pub fn bloom_unload_imposter(id: f64) {
    engine().renderer.unload_imposter(id as u32)
}
#[wasm_bindgen]
pub fn bloom_set_model_imposter(model: f64, id: f64) {
    engine()
        .renderer
        .set_model_imposter(model.to_bits(), id as u32)
}

#[wasm_bindgen]
pub fn bloom_set_imposter_lod_bias(bias: f64) {
    engine().renderer.set_imposter_lod_bias(bias as f32)
}
#[wasm_bindgen]
pub fn bloom_draw_imposter(id: f64, key: f64, x: f64, y: f64, z: f64, yaw: f64, scale: f64) {
    engine().renderer.draw_imposter(
        id as u32,
        key as u64,
        [x as f32, y as f32, z as f32],
        yaw as f32,
        scale as f32,
    );
}
#[wasm_bindgen]
pub fn bloom_draw_imposter_lod(
    model: f64,
    id: f64,
    key: f64,
    x: f64,
    y: f64,
    z: f64,
    yaw: f64,
    scale: f64,
) {
    let eng = engine();
    if let Some(m) = eng.models.get(model) {
        if eng.renderer.cache_model_data(model.to_bits(), m) {
            eng.renderer.draw_imposter_lod(
                model.to_bits(),
                id as u32,
                key as u64,
                [x as f32, y as f32, z as f32],
                yaw as f32,
                scale as f32,
                6.24,
            );
        }
    }
}
