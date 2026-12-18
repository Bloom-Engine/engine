//! Where a line of text may end (issue #680), by the Unicode line breaking rules (UAX #14,
//! `unicode-linebreak`): after a space, between two Chinese or Japanese characters, after a hyphen,
//! and so on; a line must end after a line feed.
//!
//! Thai, Lao and Khmer write no space between words, and the rules leave a line no place to end
//! inside such a run. Thai breaks between its words, found in a word list (text_thai.rs, the
//! `thai-words` feature, on by default). Without it, and for Lao and Khmer, a run breaks only at a
//! zero-width space (U+200B) put between the words when the texts are prepared (the same rules
//! break after it).
//!
//! Positions are counted in UTF-16 code units, as a string's `length` and `slice` count in a game's
//! TypeScript. They cross to the game as numbers, one call each (EN-020): `lineBreaks` in
//! src/text/index.ts asks `bloom_text_line_breaks` once for a text and then each position.

use std::sync::Mutex;
use unicode_linebreak::BreakOpportunity;

/// One place where a line may end: before the UTF-16 code unit `at`; `mandatory` after a line feed.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LineBreak {
    pub at: u32,
    pub mandatory: bool,
}

/// Every place inside `text` where a line may end, in order. The end of the text is not listed.
pub fn line_breaks(text: &str) -> Vec<LineBreak> {
    let mut out = Vec::new();
    let (mut byte, mut utf16) = (0usize, 0u32);
    for (at, opportunity) in unicode_linebreak::linebreaks(text) {
        if at >= text.len() {
            break;
        }
        utf16 += text[byte..at].encode_utf16().count() as u32;
        byte = at;
        out.push(LineBreak {
            at: utf16,
            mandatory: opportunity == BreakOpportunity::Mandatory,
        });
    }
    #[cfg(feature = "thai-words")]
    thai_words(text, &mut out);
    out
}

/// Adds the breaks between the words of each run of Thai (text_thai.rs).
#[cfg(feature = "thai-words")]
fn thai_words(text: &str, out: &mut Vec<LineBreak>) {
    let mut added = false;
    let (mut run, mut run_at, mut utf16) = (Vec::new(), 0u32, 0u32);
    for c in text.chars().chain(std::iter::once('\0')) {
        if crate::text_thai::is_thai(c) {
            if run.is_empty() {
                run_at = utf16;
            }
            run.push(c);
        } else if !run.is_empty() {
            for at in crate::text_thai::word_breaks(&run) {
                out.push(LineBreak {
                    at: run_at + at as u32,
                    mandatory: false,
                });
                added = true;
            }
            run.clear();
        }
        utf16 += c.len_utf16() as u32;
    }
    if added {
        out.sort_by_key(|b| (b.at, !b.mandatory));
        out.dedup_by_key(|b| b.at);
    }
}

/// The breaks of the text last asked for (`ask`), read one at a time by the FFI.
static ASKED: Mutex<Vec<LineBreak>> = Mutex::new(Vec::new());

/// Finds the breaks of `text` for `at` to read; returns how many there are.
pub fn ask(text: &str) -> usize {
    let breaks = line_breaks(text);
    let count = breaks.len();
    *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = breaks;
    count
}

/// Break `index` of the text last asked for; None past the last.
pub fn at(index: usize) -> Option<LineBreak> {
    ASKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(index)
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn positions(text: &str) -> Vec<(u32, bool)> {
        line_breaks(text)
            .into_iter()
            .map(|b| (b.at, b.mandatory))
            .collect()
    }

    #[test]
    fn latin_breaks_after_spaces_and_must_after_a_line_feed() {
        assert_eq!(positions("one two\nthree"), [(4, false), (8, true)]);
    }

    #[test]
    fn chinese_and_japanese_break_between_characters_but_not_before_closing_punctuation() {
        // 你好世界 : between every two ideographs
        assert_eq!(positions("你好世界"), [(1, false), (2, false), (3, false)]);
        // 「本」です。: not after the opening bracket, not before the closing one or the full stop
        let japanese = positions("「本」です。");
        assert!(!japanese
            .iter()
            .any(|&(at, _)| at == 1 || at == 2 || at == 5));
    }

    #[test]
    fn korean_breaks_between_syllables_as_the_rules_say() {
        // (UAX #14 lets a line end between two Hangul syllables, as browsers do by default)
        assert_eq!(positions("안녕 세계"), [(1, false), (3, false), (4, false)]);
    }

    #[cfg(not(feature = "thai-words"))]
    #[test]
    fn thai_breaks_only_at_a_zero_width_space() {
        assert!(
            positions("สวัสดีครับ").is_empty(),
            "no place inside the word run"
        );
        // สวัสดี + U+200B + ครับ: after the mark, at code unit 7
        assert_eq!(positions("สวัสดี\u{200B}ครับ"), [(7, false)]);
    }

    #[cfg(feature = "thai-words")]
    #[test]
    fn thai_breaks_between_its_words_inside_other_text() {
        // "Thai: ภาษาไทย ok": after the colon's space (6), between ภาษา|ไทย (10), after its space (14)
        assert_eq!(
            positions("Thai: ภาษาไทย ok"),
            [(6, false), (10, false), (14, false)]
        );
        // a zero-width space where the words part anyway: one break, after it
        assert_eq!(positions("สวัสดี\u{200B}ครับ"), [(7, false)]);
    }

    #[test]
    fn positions_count_utf16_code_units() {
        // the emoji is two code units
        assert_eq!(positions("a 😀 b"), [(2, false), (5, false)]);
    }

    #[test]
    fn the_ffi_reads_what_was_asked() {
        assert_eq!(ask("a b c"), 2);
        assert_eq!(
            at(1),
            Some(LineBreak {
                at: 4,
                mandatory: false
            })
        );
        assert_eq!(at(2), None);
        assert_eq!(ask(""), 0);
        assert_eq!(at(0), None);
    }
}
