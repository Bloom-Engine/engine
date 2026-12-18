//! Where a line of text may end (text_breaks.rs) and text wrapped to a width (text_wrap.rs), on
//! the web. The glue routes the strings to the `_str` variants; the break positions are read one
//! at a time, as on native.

use crate::engine;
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

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_draw_text_wrapped(
    _font_handle: f64,
    _text: f64,
    _x: f64,
    _y: f64,
    _size: f64,
    _spacing: f64,
    _max_width: f64,
    _line_height: f64,
    _r: f64,
    _g: f64,
    _b: f64,
    _a: f64,
) -> f64 {
    0.0 // (the glue calls bloom_draw_text_wrapped_str)
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_draw_text_wrapped_str(
    font_handle: f64,
    text: &str,
    x: f64,
    y: f64,
    size: f64,
    spacing: f64,
    max_width: f64,
    line_height: f64,
    r: f64,
    g: f64,
    b: f64,
    a: f64,
) -> f64 {
    let eng = engine();
    let mut text_renderer = std::mem::replace(
        &mut eng.text,
        bloom_shared::text_renderer::TextRenderer::empty(),
    );
    let lines = text_renderer.draw_text_wrapped(
        &mut eng.renderer,
        font_handle as usize,
        text,
        (x, y),
        size as u32,
        spacing as f32,
        (max_width as f32, line_height),
        (r, g, b, a),
    );
    eng.text = text_renderer;
    lines as f64
}

#[wasm_bindgen]
pub fn bloom_measure_text_wrapped(
    _font_handle: f64,
    _text: f64,
    _size: f64,
    _spacing: f64,
    _max_width: f64,
) -> f64 {
    0.0 // (the glue calls bloom_measure_text_wrapped_str)
}

#[wasm_bindgen]
pub fn bloom_measure_text_wrapped_str(
    font_handle: f64,
    text: &str,
    size: f64,
    spacing: f64,
    max_width: f64,
) -> f64 {
    let lines = engine().text.wrap_text(
        font_handle as usize,
        text,
        size as u32,
        spacing as f32,
        max_width as f32,
    );
    lines.len() as f64
}
