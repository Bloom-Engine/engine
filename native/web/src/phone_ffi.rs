//! The phone-era calls on the web: app lifecycle and the key-value store (placeholders: the JS
//! glue handles them), device gravity (none in a browser) and split-screen views.

use crate::engine;
use wasm_bindgen::prelude::*;

// App lifecycle and the key-value store: handled by the JS glue (bloom_glue.js:
// document visibility / focus, localStorage). These are the wasm-side placeholders.
#[wasm_bindgen]
pub fn bloom_get_app_state() -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_get_app_state_changes() -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_get_background_seconds() -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_kv_set(_key: f64, _value: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_kv_get(_key: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_kv_remove(_key: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_kv_sync() -> f64 {
    1.0
}
#[wasm_bindgen]
pub fn bloom_kv_set_cloud(_on: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_kv_cloud_available() -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_kv_cloud_changes() -> f64 {
    0.0
}

/// The device (thermal state, Low Power Mode, memory, cores, model): a browser does not say.
#[wasm_bindgen]
pub fn bloom_get_device_metric(_what: f64) -> f64 {
    -1.0
}
#[wasm_bindgen]
pub fn bloom_get_device_model() -> String {
    String::new()
}
/// Sampled GPU frame time and frame pacing: requestAnimationFrame paces a browser; no GPU timing here.
#[wasm_bindgen]
pub fn bloom_set_gpu_frame_sampling(_n: f64) {}
#[wasm_bindgen]
pub fn bloom_get_gpu_frame_ms(_what: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_set_frame_pacing(_fps: f64) {}
/// Download packs: a page has every asset it was given; a declared pack is ready at once.
#[wasm_bindgen]
pub fn bloom_asset_pack_declare(_id: f64, _prefixes: f64, _bytes: f64) -> f64 {
    2.0
}
#[wasm_bindgen]
pub fn bloom_asset_pack_request(_id: f64) -> f64 {
    2.0
}
#[wasm_bindgen]
pub fn bloom_asset_pack_status(_id: f64, what: f64) -> f64 {
    if what < 0.5 {
        2.0
    } else if what < 1.5 {
        1.0
    } else {
        0.0
    }
}
#[wasm_bindgen]
pub fn bloom_asset_pack_simulate(_spec: f64) -> f64 {
    0.0
}
/// A smaller drawable than the display (iOS): the canvas has its own size in a browser.
#[wasm_bindgen]
pub fn bloom_set_surface_scale(_scale: f64) {}

/// Device gravity (iOS accelerometer): none in a browser.
#[wasm_bindgen]
pub fn bloom_get_device_gravity(_axis: f64) -> f64 {
    0.0
}

// Split screen: the shared renderer's views (renderer/split_views.rs).
#[wasm_bindgen]
pub fn bloom_set_split_view_count(n: f64) -> f64 {
    let r = &mut engine().renderer;
    r.set_split_view_count(n.max(0.0) as u32);
    r.split_view_count() as f64
}

#[wasm_bindgen]
pub fn bloom_get_split_view_count() -> f64 {
    engine().renderer.split_view_count() as f64
}

#[wasm_bindgen]
pub fn bloom_set_split_view_camera(
    view: f64,
    pos_x: f64,
    pos_y: f64,
    pos_z: f64,
    target_x: f64,
    target_y: f64,
    target_z: f64,
    up_x: f64,
    up_y: f64,
    up_z: f64,
    fovy: f64,
    projection: f64,
) {
    engine().renderer.set_split_view_camera(
        view.max(0.0) as u32,
        bloom_shared::renderer::split_views::SplitCamera {
            pos: [pos_x as f32, pos_y as f32, pos_z as f32],
            target: [target_x as f32, target_y as f32, target_z as f32],
            up: [up_x as f32, up_y as f32, up_z as f32],
            fovy: fovy as f32,
            projection: projection as f32,
            set: true,
        },
    );
}

#[wasm_bindgen]
pub fn bloom_get_split_view_rect(view: f64, part: f64) -> f64 {
    let r = engine()
        .renderer
        .split_view_rect_logical(view.max(0.0) as u32);
    r[(part.max(0.0) as usize).min(3)] as f64
}
