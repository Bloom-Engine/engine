//! Shaping for the scripts that can't be drawn one character at a time: Arabic (letters join and
//! change form), Hebrew (right to left, marks) and the Indic scripts (conjuncts, vowel signs drawn
//! before their consonant). A run of text with any of their characters goes through rustybuzz,
//! which picks glyphs by the font's own GSUB/GPOS rules; the result is glyph ids with positions,
//! in visual order (left to right on screen, also for right-to-left text). Everything else keeps
//! the per-character path in `text_renderer.rs`, so Latin, CJK and Thai measure and draw exactly
//! as before.
//!
//! A run is shaped in one direction, guessed from its text (rustybuzz's
//! `guess_segment_properties`: the first strong character). Mixed-direction text has to be split
//! into runs of one direction and put in visual order by the caller (the bidi algorithm,
//! @bloomengine/web does it per line).

use std::collections::HashMap;
use std::sync::Arc;

/// One shaped glyph, in font units (scale by size / units_per_em).
#[derive(Clone, Copy, Debug)]
pub struct ShapedGlyph {
    pub id: u16,
    pub x_advance: f32,
    pub x_offset: f32,
    /// Up is positive (font coordinates), as in the font.
    pub y_offset: f32,
}

/// A shaped run: glyphs in visual order and the font's units per em.
pub struct Shaped {
    pub glyphs: Vec<ShapedGlyph>,
    pub units_per_em: f32,
}

/// Hebrew, Arabic (with Syriac, Thaana, NKo and the Arabic supplements), the Indic scripts
/// (Devanagari to Sinhala), and the Hebrew and Arabic presentation forms.
pub fn needs_shaping(text: &str) -> bool {
    text.chars().any(|c| {
        matches!(c as u32,
            0x0590..=0x08FF | 0x0900..=0x0DFF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF)
    })
}

/// Shaped runs by font and text (shaping doesn't depend on the size). Bounded: a page's labels
/// are a few hundred runs, redrawn every frame.
#[derive(Default)]
pub struct ShapeCache {
    runs: HashMap<(usize, String), Arc<Shaped>>,
}

impl ShapeCache {
    pub fn get(&mut self, font_idx: usize, data: &[u8], text: &str) -> Arc<Shaped> {
        if let Some(s) = self.runs.get(&(font_idx, text.to_string())) {
            return s.clone();
        }
        if self.runs.len() > 4096 {
            self.runs.clear();
        }
        let s = Arc::new(shape(data, text));
        self.runs.insert((font_idx, text.to_string()), s.clone());
        s
    }

    pub fn forget_font(&mut self, font_idx: usize) {
        self.runs.retain(|k, _| k.0 != font_idx);
    }
}

/// Shape `text` with the font in `data` (first face of a collection). A font rustybuzz can't
/// parse gives no glyphs.
pub fn shape(data: &[u8], text: &str) -> Shaped {
    let Some(face) = rustybuzz::Face::from_slice(data, 0) else {
        return Shaped {
            glyphs: Vec::new(),
            units_per_em: 1000.0,
        };
    };
    let mut buf = rustybuzz::UnicodeBuffer::new();
    buf.push_str(text);
    buf.guess_segment_properties();
    let out = rustybuzz::shape(&face, &[], buf);
    let glyphs = out
        .glyph_infos()
        .iter()
        .zip(out.glyph_positions())
        .map(|(info, pos)| ShapedGlyph {
            id: info.glyph_id as u16,
            x_advance: pos.x_advance as f32,
            x_offset: pos.x_offset as f32,
            y_offset: pos.y_offset as f32,
        })
        .collect();
    Shaped {
        glyphs,
        units_per_em: face.units_per_em() as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_complex_scripts_are_shaped() {
        assert!(!needs_shaping("Hello, Wörld! Tiếng Việt ไทย 日本語"));
        assert!(needs_shaping("שלום"));
        assert!(needs_shaping("مرحبا"));
        assert!(needs_shaping("नमस्ते"));
        assert!(needs_shaping("abc ﻻ"));
    }

    #[test]
    fn unparseable_font_shapes_to_nothing() {
        let s = shape(&[0u8; 16], "שלום");
        assert!(s.glyphs.is_empty());
    }
}
