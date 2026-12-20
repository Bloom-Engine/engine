use crate::engine;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn bloom_ui_create(capacity: f64, tv: f64) -> f64 {
    engine().ui_create(capacity, tv)
}

#[wasm_bindgen]
pub fn bloom_ui_destroy(h: f64) {
    engine().ui_destroy(h)
}

#[wasm_bindgen]
pub fn bloom_ui_begin(h: f64, dt: f64) {
    engine().ui_begin(h, dt)
}

#[wasm_bindgen]
pub fn bloom_ui_end(h: f64) {
    engine().ui_end(h)
}

#[wasm_bindgen]
pub fn bloom_ui_draw(h: f64) {
    engine().ui_draw(h)
}

#[wasm_bindgen]
pub fn bloom_ui_pop(h: f64) {
    engine().ui_pop(h)
}

#[wasm_bindgen]
pub fn bloom_ui_focus(h: f64, id: f64) {
    engine().ui_focus(h, id)
}

#[wasm_bindgen]
pub fn bloom_ui_style(h: f64, index: f64, field: f64, v: f64) -> f64 {
    engine().ui_style(h, index, field, v)
}

#[wasm_bindgen]
pub fn bloom_ui_neighbours(h: f64, up: f64, down: f64, left: f64, right: f64) {
    engine().ui_neighbours(h, up, down, left, right)
}

#[wasm_bindgen]
pub fn bloom_ui_widget(
    h: f64,
    id: f64,
    role: f64,
    label: &str,
    style: f64,
    flags: f64,
    value: f64,
    min: f64,
    max: f64,
    step: f64,
) -> f64 {
    engine().ui_widget(h, id, role, label, style, flags, value, min, max, step)
}

#[wasm_bindgen]
pub fn bloom_ui_query(h: f64, field: f64, index: f64, button: f64) -> f64 {
    engine().ui_query(h, field, index, button)
}

#[wasm_bindgen]
pub fn bloom_ui_label(h: f64, index: f64) -> String {
    engine().ui_label(h, index).to_owned()
}

#[wasm_bindgen]
pub fn bloom_ui_command(h: f64, op: f64, id: f64, arg: f64) {
    engine().ui_command(h, op, id, arg)
}

#[wasm_bindgen]
pub fn bloom_ui_accessibility(h: f64, id: f64, label: &str, value: &str, hint: &str, flags: f64) {
    engine().ui_accessibility(h, id, label, value, hint, flags)
}

#[wasm_bindgen]
pub fn bloom_ui_announce(h: f64, message: &str) {
    engine().ui_announce(h, message)
}

/// No screen-reader bridge on the web yet: defaults, capability clear.
#[wasm_bindgen]
pub fn bloom_get_accessibility_preference(field: f64) -> f64 {
    bloom_shared::accessibility::preference(field as u32)
}
