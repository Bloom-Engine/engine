//! Text wrapped to a width (issue #680): lines end at the places `text_breaks.rs` gives (the
//! Unicode rules, and Thai between its words), as late as still fits, and always after a line
//! feed. A piece too wide for a line on its own is cut between characters.
//!
//! Each piece between two breaks is measured once, and a line's width is the sum of its pieces
//! (plus the letter spacing between them), so shaped text is shaped by the piece. A line's
//! trailing spaces and line feed are left out of it, and do not count towards the width.

use std::ops::Range;

/// The byte ranges of `text`'s lines, wrapped to `max_width` (not above 0: no limit, so lines end
/// only after line feeds). `measure` gives a piece's width; `spacing` is added between pieces, as
/// letter spacing is between letters. No lines for an empty text.
pub fn wrap(
    text: &str,
    max_width: f32,
    spacing: f32,
    mut measure: impl FnMut(&str) -> f32,
) -> Vec<Range<usize>> {
    let mut lines = Vec::new();
    if text.is_empty() {
        return lines;
    }
    let max_width = if max_width > 0.0 {
        max_width
    } else {
        f32::INFINITY
    };
    let mut cuts = byte_breaks(text);
    cuts.push((text.len(), false));
    // the line being filled: from `start` to `end` (its last whole piece), `width` wide
    let (mut start, mut end, mut width) = (0usize, 0usize, 0.0f32);
    let mut piece_start = 0usize;
    for (cut, mandatory) in cuts {
        let piece = &text[piece_start..cut];
        let shown = piece.trim_end();
        let full_width = measure(piece);
        let shown_width = if shown.len() == piece.len() {
            full_width
        } else {
            measure(shown)
        };
        if end > start && width + spacing + shown_width > max_width {
            lines.push(start..trimmed_end(text, start, end));
            (start, end, width) = (piece_start, piece_start, 0.0);
        }
        if end == start && shown_width > max_width {
            // too wide on its own: whole lines of it, by characters, and the rest goes on
            let rest = cut_by_characters(
                text,
                piece_start,
                piece_start + shown.len(),
                max_width,
                &mut lines,
                &mut measure,
            );
            (start, end, width) = (rest, cut, measure(&text[rest..cut]));
        } else {
            width += if end > start { spacing } else { 0.0 } + full_width;
            end = cut;
        }
        if mandatory {
            lines.push(start..trimmed_end(text, start, end));
            (start, end, width) = (cut, cut, 0.0);
        }
        piece_start = cut;
    }
    if end > start {
        lines.push(start..trimmed_end(text, start, end));
    }
    lines
}

/// The breaks of `text` as byte offsets, and whether each is mandatory.
fn byte_breaks(text: &str) -> Vec<(usize, bool)> {
    let breaks = crate::text_breaks::line_breaks(text);
    let mut out = Vec::with_capacity(breaks.len());
    let mut next = breaks.iter().peekable();
    let mut utf16 = 0u32;
    for (byte, c) in text.char_indices() {
        while let Some(b) = next.next_if(|b| b.at <= utf16) {
            if b.at == utf16 {
                out.push((byte, b.mandatory));
            }
        }
        utf16 += c.len_utf16() as u32;
    }
    out
}

/// Where the line from `start` to `end` ends once its trailing spaces and line feed are left out.
fn trimmed_end(text: &str, start: usize, end: usize) -> usize {
    start + text[start..end].trim_end().len()
}

/// Pushes the whole lines of `text[from..to]` cut between characters, each as long as fits (at
/// least one character); returns where the last, not full, part starts.
fn cut_by_characters(
    text: &str,
    from: usize,
    to: usize,
    max_width: f32,
    lines: &mut Vec<Range<usize>>,
    measure: &mut impl FnMut(&str) -> f32,
) -> usize {
    let mut line_start = from;
    let mut fits = from;
    for (offset, c) in text[from..to].char_indices() {
        let next = from + offset + c.len_utf8();
        if fits > line_start && measure(&text[line_start..next]) > max_width {
            lines.push(line_start..fits);
            line_start = fits;
        }
        fits = next;
    }
    line_start
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every character 10 wide.
    fn lines(text: &str, max_width: f32) -> Vec<&str> {
        wrap(text, max_width, 0.0, |s| s.chars().count() as f32 * 10.0)
            .into_iter()
            .map(|r| &text[r])
            .collect()
    }

    #[test]
    fn words_fill_a_line_as_far_as_they_fit() {
        assert_eq!(lines("one two three", 75.0), ["one two", "three"]);
        assert_eq!(lines("one two three", 130.0), ["one two three"]);
        // the space after "two" does not count: "one two" is 70 wide
        assert_eq!(lines("one two three", 70.0), ["one two", "three"]);
    }

    #[test]
    fn a_line_feed_ends_a_line_and_empty_lines_stay() {
        assert_eq!(lines("a\n\nb", 1000.0), ["a", "", "b"]);
        assert_eq!(lines("a\r\nb", 1000.0), ["a", "b"]);
        assert_eq!(lines("one two\nthree", 0.0), ["one two", "three"]);
    }

    #[test]
    fn a_word_too_wide_is_cut_between_characters() {
        assert_eq!(lines("abcdefghij", 35.0), ["abc", "def", "ghi", "j"]);
        assert_eq!(
            lines("ab abcdefgh cd", 35.0),
            ["ab", "abc", "def", "gh", "cd"]
        );
        // narrower than one character: one a line
        assert_eq!(lines("abc", 5.0), ["a", "b", "c"]);
    }

    #[test]
    fn chinese_wraps_between_characters() {
        assert_eq!(lines("你好世界", 25.0), ["你好", "世界"]);
    }

    #[test]
    fn spacing_counts_between_pieces() {
        let text = "ab cd";
        // "ab " 30 + 5 + "cd" 20 = 55
        let wrapped = |max| wrap(text, max, 5.0, |s| s.chars().count() as f32 * 10.0).len();
        assert_eq!(wrapped(55.0), 1);
        assert_eq!(wrapped(54.0), 2);
    }

    #[test]
    fn the_default_font_wraps_where_its_widths_say() {
        let mut text = crate::text_renderer::TextRenderer::new();
        let sentence = "one two three four";
        let fits = text.measure_text("one two", 20) as f32;
        let wrapped = text.wrap_text(0, sentence, 20, 0.0, fits + 0.5);
        let lines: Vec<&str> = wrapped.into_iter().map(|r| &sentence[r]).collect();
        assert_eq!(lines.first().copied(), Some("one two"));
        assert!(lines.len() >= 2, "{lines:?}");
        assert_eq!(text.wrap_text(0, sentence, 20, 0.0, 0.0).len(), 1);
    }

    #[test]
    fn an_empty_text_has_no_lines() {
        assert!(lines("", 100.0).is_empty());
        assert_eq!(lines("   ", 100.0), [""]);
    }
}
