//! Loading models by path, over frames, and as virtual geometry: none of it on the web, where models
//! arrive as fetched bytes (`bloom_load_model_bytes`, `bloom_stage_model_bytes`).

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

// Virtual geometry needs the visibility-shading path, which the web
// renderer does not start: every call reports that nothing was done.
#[wasm_bindgen]
pub fn bloom_request_virtual_geometry() -> f64 {
    0.0
}

#[wasm_bindgen]
pub fn bloom_enable_virtual_geometry(_p0: f64) -> f64 {
    0.0
}

#[wasm_bindgen]
pub fn bloom_model_attach_virtual_geometry(_p0: f64, _p1: f64) -> f64 {
    0.0
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_draw_model_virtual_transform16(
    _p0: f64,
    _p1: f64,
    _p2: f64,
    _p3: f64,
    _p4: f64,
    _p5: f64,
    _p6: f64,
    _p7: f64,
    _p8: f64,
    _p9: f64,
    _p10: f64,
    _p11: f64,
    _p12: f64,
    _p13: f64,
    _p14: f64,
    _p15: f64,
    _p16: f64,
    _p17: f64,
) -> f64 {
    0.0
}

#[wasm_bindgen]
pub fn bloom_set_virtual_geometry_error_pixels(_p0: f64) -> f64 {
    0.0
}

#[wasm_bindgen]
pub fn bloom_virtual_geometry_stat(_p0: f64) -> f64 {
    0.0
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
