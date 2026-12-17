//! Shaping, for text that can't be drawn one character after another:
//!
//! - Arabic and its neighbours: the letters join and change form, and run right to left;
//! - Hebrew: right to left, with points;
//! - the Indic scripts, Khmer, Myanmar, Tibetan: conjuncts, and vowel signs drawn before or around
//!   their consonant;
//! - Thai and Lao: vowels and tone marks stack above and below by the font's GPOS, and collide
//!   without it;
//! - combining accents in any script: Vietnamese text in the decomposed form (NFD).
//!
//! Such a text goes through rustybuzz, which picks and places glyphs by the font's own rules. All
//! other text keeps the per-character path in `text_renderer.rs` and measures and draws as before.
//!
//! The text is a line. It is first cut into runs of one direction, in the order they stand on the
//! screen (the Unicode bidi algorithm), so a number in a Hebrew line reads as a number; then each
//! run into runs of one script, as a font keeps its rules by script. A caller that has done the
//! first step itself and hands over one direction at a time gets the same result.

use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};
use std::ops::Range;
use std::sync::Arc;

use unicode_script::{Script, UnicodeScript};

/// One shaped glyph, in font units (scale by size / units_per_em).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapedGlyph {
    pub id: u16,
    pub x_advance: f32,
    pub x_offset: f32,
    /// Up is positive (font coordinates), as in the font.
    pub y_offset: f32,
    /// Letter spacing goes before this glyph: it begins a new letter (not a mark on the one before,
    /// and not a letter joined to it).
    pub spaced: bool,
}

/// A shaped line: glyphs from left to right, and the font's units per em.
#[derive(Debug, Default)]
pub struct Shaped {
    pub glyphs: Vec<ShapedGlyph>,
    pub units_per_em: f32,
}

impl Shaped {
    /// The width at a size, with letter spacing.
    pub fn width(&self, size: f32, spacing: f32) -> f32 {
        let scale = size / self.units_per_em;
        self.glyphs
            .iter()
            .map(|g| g.x_advance * scale + if g.spaced { spacing } else { 0.0 })
            .sum()
    }
}

/// Whether a text has a character of the scripts above. Called for every text in every frame, so the
/// common case (nothing at or above U+0300) is one comparison a character.
pub fn needs_shaping(text: &str) -> bool {
    text.chars().any(|c| {
        c >= '\u{300}'
            && matches!(c as u32,
                0x0300..=0x036F            // combining accents
                | 0x0590..=0x08FF          // Hebrew, Arabic, Syriac, Thaana, NKo
                | 0x0900..=0x0DFF          // Devanagari to Sinhala
                | 0x0E00..=0x0EFF          // Thai, Lao
                | 0x0F00..=0x109F          // Tibetan, Myanmar
                | 0x1780..=0x17FF          // Khmer
                | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF // more accents
                | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFC) // Hebrew and Arabic presentation forms
    })
}

/// Runs a letter spacing would tear apart.
fn joins(script: Script) -> bool {
    matches!(
        script,
        Script::Arabic
            | Script::Syriac
            | Script::Nko
            | Script::Mandaic
            | Script::Devanagari
            | Script::Bengali
            | Script::Gurmukhi
    )
}

/// The runs of one script in `range`, in the text's order. Characters without a script of their own
/// (spaces, digits, marks) belong to the run they follow, at the start to the one that follows.
fn script_runs(text: &str, range: Range<usize>) -> Vec<(Range<usize>, Script)> {
    let mut runs: Vec<(Range<usize>, Script)> = Vec::new();
    for (at, c) in text[range.clone()].char_indices() {
        let script = c.script();
        let neutral = matches!(script, Script::Common | Script::Inherited | Script::Unknown);
        let end = range.start + at + c.len_utf8();
        match runs.last_mut() {
            Some((run, own)) if neutral || *own == script || *own == Script::Common => {
                run.end = end;
                if !neutral {
                    *own = script;
                }
            }
            _ => {
                let own = if neutral { Script::Common } else { script };
                runs.push((range.start + at..end, own));
            }
        }
    }
    runs
}

/// Runs of one direction (true: right to left) in the order they stand on the screen.
fn direction_runs(text: &str) -> Vec<(Range<usize>, bool)> {
    let bidi = unicode_bidi::BidiInfo::new(text, None);
    let mut out = Vec::new();
    for paragraph in &bidi.paragraphs {
        // Without its line break, which is nothing to draw.
        let line = text[paragraph.range.clone()].trim_end_matches(['\n', '\r']);
        let line = paragraph.range.start..paragraph.range.start + line.len();
        if line.is_empty() {
            continue;
        }
        let (levels, runs) = bidi.visual_runs(paragraph, line);
        out.extend(runs.into_iter().map(|run| {
            let rtl = levels[run.start].is_rtl();
            (run, rtl)
        }));
    }
    out
}

/// Shape a line with the font in `data` (first face of a collection). A font rustybuzz can't
/// parse gives no glyphs.
pub fn shape(data: &[u8], text: &str) -> Shaped {
    let Some(face) = rustybuzz::Face::from_slice(data, 0) else {
        return Shaped {
            glyphs: Vec::new(),
            units_per_em: 1000.0,
        };
    };
    let mut glyphs = Vec::with_capacity(text.len());
    for (run, rtl) in direction_runs(text) {
        let mut scripts = script_runs(text, run);
        if rtl {
            scripts.reverse();
        }
        for (range, script) in scripts {
            shape_run(&face, text, range, script, rtl, &mut glyphs);
        }
    }
    Shaped {
        glyphs,
        units_per_em: face.units_per_em() as f32,
    }
}

fn shape_run(
    face: &rustybuzz::Face,
    text: &str,
    range: Range<usize>,
    script: Script,
    rtl: bool,
    glyphs: &mut Vec<ShapedGlyph>,
) {
    let mut buffer = rustybuzz::UnicodeBuffer::new();
    buffer.push_str(&text[range.clone()]);
    // A letter joins by what stands beside it, also across the end of a run.
    buffer.set_pre_context(&text[..range.start]);
    buffer.set_post_context(&text[range.end..]);
    buffer.set_direction(if rtl {
        rustybuzz::Direction::RightToLeft
    } else {
        rustybuzz::Direction::LeftToRight
    });
    let tag: Option<[u8; 4]> = script.short_name().as_bytes().try_into().ok();
    if let Some(script) = tag.and_then(|tag| {
        rustybuzz::Script::from_iso15924_tag(rustybuzz::ttf_parser::Tag::from_bytes(&tag))
    }) {
        buffer.set_script(script);
    }
    let out = rustybuzz::shape(face, &[], buffer);
    let joined = joins(script);
    let mut before = None;
    for (info, position) in out.glyph_infos().iter().zip(out.glyph_positions()) {
        let new_letter = before != Some(info.cluster);
        // Between two runs a joined script takes spacing too; at the start of the line nothing does.
        let spaced = !glyphs.is_empty() && new_letter && (!joined || before.is_none());
        before = Some(info.cluster);
        glyphs.push(ShapedGlyph {
            id: info.glyph_id as u16,
            x_advance: position.x_advance as f32,
            x_offset: position.x_offset as f32,
            y_offset: position.y_offset as f32,
            spaced,
        });
    }
}

struct Entry {
    font: usize,
    text: Box<str>,
    shaped: Arc<Shaped>,
    /// The frame it was last asked for.
    used: u32,
}

/// Shaped lines by font and text; the size doesn't matter to shaping. A line stays as long as it is
/// drawn or measured and a few seconds longer, so a counter that changes in every frame leaves at
/// most `KEPT_FRAMES + SWEEP_FRAMES` of its old values here. Looking one up copies nothing.
#[derive(Default)]
pub struct ShapeCache {
    lines: HashMap<u64, Entry>,
    hasher: RandomState,
    frame: u32,
}

/// Frames without use until a line is forgotten, and how often that is looked at.
const KEPT_FRAMES: u32 = 240;
const SWEEP_FRAMES: u32 = 60;
/// Lines at most, for callers that measure a lot within one frame.
const MOST_LINES: usize = 4096;

impl ShapeCache {
    pub fn get(&mut self, font: usize, data: &[u8], text: &str) -> Arc<Shaped> {
        let key = self.hasher.hash_one((font, text));
        if let Some(entry) = self.lines.get_mut(&key) {
            if entry.font == font && *entry.text == *text {
                entry.used = self.frame;
                return entry.shaped.clone();
            }
        }
        if self.lines.len() >= MOST_LINES {
            self.lines.clear();
        }
        let shaped = Arc::new(shape(data, text));
        self.lines.insert(
            key,
            Entry {
                font,
                text: text.into(),
                shaped: shaped.clone(),
                used: self.frame,
            },
        );
        shaped
    }

    pub fn end_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        if self.frame % SWEEP_FRAMES == 0 {
            let now = self.frame;
            self.lines
                .retain(|_, entry| now.wrapping_sub(entry.used) <= KEPT_FRAMES);
        }
    }

    pub fn forget_font(&mut self, font: usize) {
        self.lines.retain(|_, entry| entry.font != font);
    }
}

/// The font with a character map of one entry, U+E000 for the glyph `id`: fontdue then loads that
/// glyph and can draw it. It loads only glyphs it finds in the character map and the GSUB table, and
/// misses two kinds: the last of each range in a GSUB table of one format (fontdue 0.9.3,
/// `load_gsub`: the end of the range is taken as exclusive), and everything that only an Apple
/// font's `morx` table names. Such a glyph would be drawn as nothing.
pub fn font_of_one_glyph(data: &[u8], id: u16) -> Option<Vec<u8>> {
    let u16_at =
        |at: usize| Some(u16::from_be_bytes(data.get(at..at + 2)?.try_into().ok()?) as usize);
    let u32_at =
        |at: usize| Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?) as usize);
    let face = if data.get(0..4)? == b"ttcf" {
        u32_at(12)?
    } else {
        0
    };
    let record = (0..u16_at(face + 4)?)
        .map(|table| face + 12 + table * 16)
        .find(|&record| data.get(record..record + 4) == Some(b"cmap"))?;
    let mut cmap: Vec<u8> = Vec::with_capacity(40);
    // version 0, one table: platform 3, encoding 10 (all of Unicode), 12 bytes in
    for value in [0u16, 1, 3, 10, 0, 12] {
        cmap.extend_from_slice(&value.to_be_bytes());
    }
    // format 12, reserved, length 28, language 0, one group: U+E000 to U+E000 from the glyph on
    for value in [12u32 << 16, 28, 0, 1, 0xE000, 0xE000, u32::from(id)] {
        cmap.extend_from_slice(&value.to_be_bytes());
    }
    let mut out = data.to_vec();
    out.resize(out.len().next_multiple_of(4), 0);
    let at = u32::try_from(out.len()).ok()?;
    out[record + 8..record + 12].copy_from_slice(&at.to_be_bytes());
    out[record + 12..record + 16].copy_from_slice(&(cmap.len() as u32).to_be_bytes());
    out.extend_from_slice(&cmap);
    Some(out)
}

/// Whether the font has an outline for the glyph, so that drawing nothing for it is a mistake.
pub fn has_ink(data: &[u8], id: u16) -> bool {
    rustybuzz::ttf_parser::Face::parse(data, 0).is_ok_and(|face| {
        face.glyph_bounding_box(rustybuzz::ttf_parser::GlyphId(id))
            .is_some()
    })
}

#[cfg(test)]
#[path = "text_shaping_tests.rs"]
mod tests;
