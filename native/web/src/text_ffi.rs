//! Where a line of text may end, on the web (text_breaks.rs). The glue routes the string to the
//! `_str` variant; the positions are read one at a time, as on native.

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn bloom_text_line_breaks(_text: f64) -> f64 {
    0.0 // (the glue calls bloom_text_line_breaks_str)
}

#[wasm_bindgen]
pub fn bloom_text_line_breaks_str(text: &str) -> f64 {
    bloom_shared::text_breaks::ask(text) as f64
}

#[wasm_bindgen]
pub fn bloom_text_line_break_at(index: f64) -> f64 {
    bloom_shared::text_breaks::at(index.max(0.0) as usize).map_or(-1.0, |b| f64::from(b.at))
}

#[wasm_bindgen]
pub fn bloom_text_line_break_mandatory(index: f64) -> f64 {
    let found = bloom_shared::text_breaks::at(index.max(0.0) as usize);
    f64::from(u8::from(found.is_some_and(|b| b.mandatory)))
}
