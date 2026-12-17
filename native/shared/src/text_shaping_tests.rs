use super::*;

const BUILT_IN: &[u8] = include_bytes!("../assets/default_font.ttf");
const DEVANAGARI: &[u8] = include_bytes!("../tests/fonts/NotoSansDevanagari-Regular.ttf");
const THAI: &[u8] = include_bytes!("../tests/fonts/NotoSansThai-Regular.ttf");

fn font(name: &str) -> &'static [u8] {
    match name {
        "Thai" => THAI,
        "Lao" => include_bytes!("../tests/fonts/NotoSansLao-Regular.ttf"),
        "Khmer" => include_bytes!("../tests/fonts/NotoSansKhmer-Regular.ttf"),
        "Devanagari" => DEVANAGARI,
        "Hebrew" => include_bytes!("../tests/fonts/NotoSansHebrew-Regular.ttf"),
        "Arabic" => include_bytes!("../tests/fonts/NotoSansArabic-Regular.ttf"),
        "built-in" => BUILT_IN,
        other => panic!("no font for {other}"),
    }
}

fn written(shaped: &Shaped) -> String {
    let glyphs: Vec<String> = shaped
        .glyphs
        .iter()
        .map(|g| format!("{}+{}@{},{}", g.id, g.x_advance, g.x_offset, g.y_offset))
        .collect();
    glyphs.join(" ")
}

#[test]
fn only_text_that_needs_it_is_shaped() {
    for plain in [
        "",
        "Hello, Wörld! 120",
        "Tiếng Việt",
        "Привет",
        "日本語 한국어",
    ] {
        assert!(!needs_shaping(plain), "{plain}");
    }
    for shaped in [
        "שלום",
        "مرحبا",
        "नमस्ते",
        "ไทย",
        "ລາວ",
        "ខ្មែរ",
        "မြန်မာ",
        "abc ﻻ",
        "Vie\u{302}\u{323}t",
    ] {
        assert!(needs_shaping(shaped), "{shaped}");
    }
}

/// Every line as HarfBuzz itself shapes it (tools/text_shaping_expected.py writes the list, and
/// says where one line differs).
#[test]
fn lines_are_shaped_as_harfbuzz_shapes_them() {
    let list = include_str!("../tests/fonts/shaping_expected.txt");
    let mut wrong = Vec::new();
    let mut lines = 0;
    for row in list.lines().filter(|row| !row.starts_with('#')) {
        let mut parts = row.split('|');
        let (name, text, expected) = (
            parts.next().unwrap(),
            parts.next().unwrap(),
            parts.next().unwrap(),
        );
        lines += 1;
        let got = written(&shape(font(name), text));
        if got != expected {
            wrong.push(format!(
                "{name}: {text}\n  here     {got}\n  HarfBuzz {expected}"
            ));
        }
    }
    assert!(lines > 8, "the list has only {lines} lines");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn unparseable_font_shapes_to_nothing() {
    let shaped = shape(&[0u8; 16], "שלום");
    assert!(shaped.glyphs.is_empty());
    assert_eq!(shaped.width(20.0, 1.0), 0.0);
}

#[test]
fn line_breaks_draw_nothing() {
    assert!(shape(THAI, "\n").glyphs.is_empty());
    assert_eq!(
        written(&shape(THAI, "ไทย\r\n")),
        written(&shape(THAI, "ไทย"))
    );
}

/// Letter spacing stands between letters, not between a letter and the marks on it.
#[test]
fn spacing_keeps_marks_on_their_letter() {
    let shaped = shape(THAI, "ที่นี่");
    assert_eq!(shaped.glyphs.len(), 6);
    let spaced: Vec<bool> = shaped.glyphs.iter().map(|g| g.spaced).collect();
    assert_eq!(spaced, [false, false, false, true, false, false]);
    let apart = shaped.width(20.0, 3.0) - shaped.width(20.0, 0.0);
    assert!((apart - 3.0).abs() < 1e-3, "{apart}");
    // and joined letters stay joined
    let arabic = shape(font("Arabic"), "مرحبا");
    assert!(arabic.glyphs.iter().all(|g| !g.spaced));
}

/// A vowel sign with a dot that fontdue doesn't load, though the font's rules ask for it.
#[test]
fn a_glyph_fontdue_skips_is_drawn() {
    let shaped = shape(DEVANAGARI, "क्भिं");
    let id = shaped.glyphs[0].id;
    assert!(has_ink(DEVANAGARI, id));
    let alone = font_of_one_glyph(DEVANAGARI, id).unwrap();
    let alone = fontdue::Font::from_bytes(alone, fontdue::FontSettings::default()).unwrap();
    let (metrics, bitmap) = alone.rasterize_indexed(id, 40.0);
    assert!(metrics.width > 5 && metrics.height > 20, "{metrics:?}");
    assert!(bitmap.iter().any(|&alpha| alpha > 200));
}

#[test]
fn a_line_is_shaped_once_while_it_is_in_use() {
    let mut cache = ShapeCache::default();
    let first = cache.get(0, THAI, "ไทย");
    for _ in 0..3 * KEPT_FRAMES {
        cache.end_frame();
        assert!(Arc::ptr_eq(&first, &cache.get(0, THAI, "ไทย")));
    }
    // another font has its own
    assert!(!Arc::ptr_eq(&first, &cache.get(1, THAI, "ไทย")));
    cache.forget_font(1);
    assert_eq!(cache.lines.len(), 1);
}

#[test]
fn a_counter_does_not_fill_the_cache() {
    let mut cache = ShapeCache::default();
    let mut most = 0;
    for frame in 0..2000 {
        cache.get(0, THAI, &format!("เหรียญ {frame}"));
        cache.end_frame();
        most = most.max(cache.lines.len());
    }
    assert!(most <= (KEPT_FRAMES + SWEEP_FRAMES) as usize, "{most}");
}
