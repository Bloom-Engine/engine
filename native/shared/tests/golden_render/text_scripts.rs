//! A line each of Arabic, Hebrew, Hindi and Thai (`text_shaping.rs`), drawn with Noto Sans
//! (`tests/fonts`, SIL Open Font License) as a game draws text: large, with letter spacing, and
//! small. The bar below a line is as long as the line measures, so the two must end together.
//!
//! That the right glyphs stand in the right places is checked against HarfBuzz without a GPU
//! (`text_shaping_tests.rs`); the pictures check what comes after it.
use super::*;
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

const LEFT: f64 = 8.0;

fn check(golden: &str, font: &[u8], lines: [&str; 2]) {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let font = eng.text.load_font(font);
    let (w, h, rgba) = render(&mut eng, 2, |eng| {
        eng.renderer.set_clear_color(24.0, 26.0, 32.0, 255.0);
        let rows = [
            (lines[0], 20.0, 24, 0.0),
            (lines[1], 80.0, 24, 2.0),
            (lines[0], 150.0, 14, 0.0),
            (lines[1], 200.0, 14, 0.0),
        ];
        for (line, y, size, spacing) in rows {
            let width = eng.text.measure_text_ex(font, line, size, spacing);
            assert!(width > 20.0, "{line} measures {width}");
            eng.text.draw_text_ex(
                &mut eng.renderer,
                font,
                line,
                LEFT,
                y,
                size,
                spacing,
                255.0,
                240.0,
                210.0,
                255.0,
            );
            let below = y + f64::from(size) * 1.5;
            eng.renderer
                .draw_rect(LEFT, below, width, 2.0, 90.0, 160.0, 255.0, 255.0);
        }
    });
    compare_or_update(golden, w, h, &rgba);
}

#[test]
fn golden_text_arabic() {
    check(
        "text_arabic",
        include_bytes!("../fonts/NotoSansArabic-Regular.ttf"),
        ["مرحبا بالعالم", "العملات: 120 من 350"],
    );
}

#[test]
fn golden_text_hebrew() {
    check(
        "text_hebrew",
        include_bytes!("../fonts/NotoSansHebrew-Regular.ttf"),
        ["שָׁלוֹם עוֹלָם", "ברוכים הבאים"],
    );
}

#[test]
fn golden_text_hindi() {
    check(
        "text_hindi",
        include_bytes!("../fonts/NotoSansDevanagari-Regular.ttf"),
        ["क्षत्रिय हिन्दी में", "क्भिं र्कि स्वागत है"],
    );
}

#[test]
fn golden_text_thai() {
    check(
        "text_thai",
        include_bytes!("../fonts/NotoSansThai-Regular.ttf"),
        ["ซื้อชุดเกราะ ป้องกัน", "ที่นี่น้ำใส ปู่กับปี่"],
    );
}
