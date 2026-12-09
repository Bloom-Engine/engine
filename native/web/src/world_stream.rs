//! The world streamer on the web: not there yet. A web build has no files
//! to read tiles from on a worker (models arrive as fetched bytes), so every
//! call answers 0 ("nothing was done") and a game falls back to loading its
//! level whole. Collision, entities and the save live in the shared crate
//! and can be wired here when a web game needs them.

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn bloom_ws_open(_p0: f64, _p1: f64, _p2: f64, _p3: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_close() -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_config(_p0: f64, _p1: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_add_tile(_p0: f64, _p1: f64, _p2: f64, _p3: f64, _p4: f64, _p5: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_tile_part(_p0: f64, _p1: f64, _p2: f64, _p3: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_tile_collision(_p0: f64, _p1: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_coarse_ground(_p0: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_update(_p0: f64, _p1: f64, _p2: f64, _p3: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_draw_class(_p0: f64, _p1: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_draw_class_fade(_p0: f64, _p1: f64, _p2: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_tile_instances(_p0: f64, _p1: f64, _p2: f64, _p3: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_class_lod(_p0: f64, _p1: f64, _p2: f64, _p3: f64, _p4: f64, _p5: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_draw_instances(_p0: f64, _p1: f64, _p2: f64, _p3: f64, _p4: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_stat(_p0: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_tile_shown(_p0: f64) -> f64 {
    -1.0
}
#[wasm_bindgen]
pub fn bloom_ws_ground(_p0: f64, _p1: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_ground_fine(_p0: f64, _p1: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_blocked(_p0: f64, _p1: f64, _p2: f64, _p3: f64, _p4: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_slide(_p0: f64, _p1: f64, _p2: f64, _p3: f64, _p4: f64, _p5: f64, _p6: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_slide_x() -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_slide_z() -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_entity_create(_p0: f64, _p1: f64, _p2: f64, _p3: f64, _p4: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_entity_remove(_p0: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_entity_set(_p0: f64, _p1: f64, _p2: f64, _p3: f64, _p4: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_entity_get(_p0: f64, _p1: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_entity_slot(_p0: f64, _p1: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_entity_set_slot(_p0: f64, _p1: f64, _p2: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_entity_course(_p0: f64, _p1: f64, _p2: f64, _p3: f64, _p4: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_entity_next(_p0: f64, _p1: f64, _p2: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_poll_event() -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_event_entity() -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_time() -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_set_time(_p0: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_set_fact(_p0: f64, _p1: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_fact(_p0: f64, _p1: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_save(_p0: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_ws_load(_p0: f64) -> f64 {
    -1.0
}
