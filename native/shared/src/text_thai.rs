//! Where a run of Thai may break into lines: between its words (issue #680). Thai writes no
//! space between words, and the Unicode line breaking rules leave such a run whole
//! (text_breaks.rs); this finds the words in a word list, ICU's Thai dictionary
//! (assets/thai_words.bin, made by tools/thai_words.py; Unicode License v3,
//! THIRD_PARTY_NOTICES.md).
//!
//! The run is split into as few words as the list allows, with as few letters as possible left
//! outside a word: letters no word covers make one piece with their unknown neighbours, so a name
//! the list lacks stays whole. A piece never ends before a vowel or tone mark that follows its
//! letter, nor after a vowel written before its consonant (เ แ โ ใ ไ).
//!
//! The same everywhere: no system word breaker is asked. Behind the `thai-words` feature (on by
//! default); without it, Thai breaks only at U+200B.

use std::sync::OnceLock;

/// The words, a character a byte (its code point minus U+0E00, plus 1), sorted by their bytes,
/// end to end in one buffer (about 260 KB with its index, unpacked on the first Thai text).
struct Words {
    bytes: Vec<u8>,
    /// Where each word starts in `bytes`, and one more entry: the end.
    starts: Vec<u32>,
    longest: usize,
}

impl Words {
    fn len(&self) -> usize {
        self.starts.len() - 1
    }

    fn get(&self, index: usize) -> &[u8] {
        &self.bytes[self.starts[index] as usize..self.starts[index + 1] as usize]
    }

    /// The first word not before `part`.
    fn first_from(&self, part: &[u8]) -> Option<&[u8]> {
        let mut low_high = (0, self.len());
        while low_high.0 < low_high.1 {
            let middle = (low_high.0 + low_high.1) / 2;
            if self.get(middle) < part {
                low_high.0 = middle + 1;
            } else {
                low_high.1 = middle;
            }
        }
        (low_high.0 < self.len()).then(|| self.get(low_high.0))
    }
}

fn words() -> &'static Words {
    static WORDS: OnceLock<Words> = OnceLock::new();
    WORDS.get_or_init(|| unpack(include_bytes!("../assets/thai_words.bin")))
}

/// The words of tools/thai_words.py's file.
fn unpack(data: &[u8]) -> Words {
    assert_eq!(&data[..4], b"BTW1", "thai_words.bin");
    let count = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let mut words = Words {
        bytes: Vec::new(),
        starts: Vec::with_capacity(count + 1),
        longest: 0,
    };
    let (mut before, mut at) = (0usize, 8usize);
    for _ in 0..count {
        let (shared, rest) = (data[at] as usize, data[at + 1] as usize);
        let start = words.bytes.len();
        words.starts.push(start as u32);
        words.bytes.extend_from_within(before..before + shared);
        words.bytes.extend_from_slice(&data[at + 2..at + 2 + rest]);
        words.longest = words.longest.max(shared + rest);
        (before, at) = (start, at + 2 + rest);
    }
    words.starts.push(words.bytes.len() as u32);
    words
}

/// Whether `c` is in the Thai block.
pub fn is_thai(c: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&c)
}

/// Signs that belong to the letter before them: vowels above and below, sara am, lakkhangyao,
/// mai yamok, tone marks and the other marks.
fn follows(c: char) -> bool {
    matches!(c as u32, 0x0E31 | 0x0E33..=0x0E3A | 0x0E45..=0x0E4E)
}

/// Vowels written before their consonant.
fn leads(c: char) -> bool {
    matches!(c as u32, 0x0E40..=0x0E44)
}

/// The places inside `run` (all Thai, see `is_thai`) where a line may end, as character counts
/// from its start (one UTF-16 code unit each), in order.
pub fn word_breaks(run: &[char]) -> Vec<usize> {
    let n = run.len();
    if n < 2 {
        return Vec::new();
    }
    let list = words();
    let text: Vec<u8> = run.iter().map(|&c| (c as u32 - 0x0E00 + 1) as u8).collect();
    let can_end = |k: usize| k == 0 || k == n || !(follows(run[k]) || leads(run[k - 1]));
    // best[i]: (letters outside a word, pieces) to reach i; from[i]: where its last piece began
    // and whether that piece is unknown
    let mut best = vec![(usize::MAX, usize::MAX); n + 1];
    let mut from = vec![(0usize, false); n + 1];
    best[0] = (0, 0);
    for i in 0..n {
        if best[i].0 == usize::MAX || !can_end(i) {
            continue;
        }
        let (unknown, pieces) = best[i];
        for length in 1..=list.longest.min(n - i) {
            let part = &text[i..i + length];
            let Some(word) = list.first_from(part).filter(|word| word.starts_with(part)) else {
                break; // no word goes on like this
            };
            let end = i + length;
            if word == part && can_end(end) && (unknown, pieces + 1) < best[end] {
                best[end] = (unknown, pieces + 1);
                from[end] = (i, false);
            }
        }
        let mut end = i + 1;
        while !can_end(end) {
            end += 1;
        }
        let candidate = (unknown + end - i, pieces + 1);
        if candidate < best[end] {
            best[end] = candidate;
            from[end] = (i, true);
        }
    }
    let mut pieces = Vec::new();
    let mut end = n;
    while end > 0 {
        let (start, unknown) = from[end];
        pieces.push((end, unknown));
        end = start;
    }
    pieces.reverse();
    pieces
        .windows(2)
        .filter(|pair| !(pair[0].1 && pair[1].1))
        .map(|pair| pair[0].0)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn breaks(text: &str) -> Vec<usize> {
        word_breaks(&text.chars().collect::<Vec<_>>())
    }

    #[test]
    fn the_list_is_whole_and_sorted() {
        let list = words();
        assert_eq!(list.len(), 26_383);
        assert!((1..list.len()).all(|i| list.get(i - 1) < list.get(i)));
        assert_eq!(list.first_from(&[]), Some(list.get(0)));
        assert!(list.longest > 10);
    }

    #[test]
    fn sentences_break_between_their_words() {
        assert_eq!(breaks("สวัสดีครับ"), [6]); // สวัสดี|ครับ
        assert_eq!(breaks("ภาษาไทย"), [4]); // ภาษา|ไทย
        assert_eq!(breaks("ฉันรักเธอ"), [3, 6]); // ฉัน|รัก|เธอ
        assert_eq!(breaks("ผมไปโรงเรียนทุกวัน"), [2, 4, 12, 15]); // ผม|ไป|โรงเรียน|ทุก|วัน
    }

    #[test]
    fn a_piece_never_parts_a_mark_from_its_letter_nor_a_leading_vowel_from_its_consonant() {
        for text in ["สวัสดีครับ", "ผมไปโรงเรียนทุกวัน", "เกเกเกเก", "ก่ก่ก่", "ฬฬฬฬ"]
        {
            let run: Vec<char> = text.chars().collect();
            for at in breaks(text) {
                assert!(!follows(run[at]) && !leads(run[at - 1]), "{text} at {at}");
            }
        }
    }

    #[test]
    fn letters_no_word_covers_stay_one_piece() {
        // (no word of the list is made of these alone)
        let run: Vec<char> = "ฬฬฬฬ".chars().collect();
        assert!(word_breaks(&run).is_empty());
    }
}
