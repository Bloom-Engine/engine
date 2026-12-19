//! Text from files, and names in URIs (issue 145: UTF-8 end to end).
//!
//! A file's text is UTF-8: a leading byte-order mark is dropped, and bytes that are not UTF-8 are
//! replaced by U+FFFD (once logged, naming the file), the same on every platform and as the web's
//! `TextDecoder` does. Before this, native gave a file that was not entirely valid UTF-8 back as
//! `""`, the same as a missing file, without a word.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

static INVALID_LOGGED: AtomicBool = AtomicBool::new(false);

/// `bytes` read from `path` as text: UTF-8, a leading BOM dropped, invalid bytes as U+FFFD.
pub fn decode_text(bytes: Vec<u8>, path: &str) -> String {
    let bytes = match bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        Some(rest) => rest.to_vec(),
        None => bytes,
    };
    match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => {
            if !INVALID_LOGGED.swap(true, Ordering::Relaxed) {
                crate::ffi::log_error(&format!(
                    "bloom: {path} is not valid UTF-8 (first bad byte at {}); \
                     its bad bytes read as U+FFFD (logged once)",
                    error.utf8_error().valid_up_to()
                ));
            }
            String::from_utf8_lossy(error.as_bytes()).into_owned()
        }
    }
}

/// `s` with its `%XX` escapes decoded (a URI's path, RFC 3986), as UTF-8 (U+FFFD for bad bytes).
/// Unchanged without a `%`; a `%` not followed by two hex digits stays as it is.
pub fn percent_decode(s: &str) -> Cow<'_, str> {
    if !s.contains('%') {
        return Cow::Borrowed(s);
    }
    let hex = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push(h * 16 + l);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    Cow::Owned(String::from_utf8_lossy(&out).into_owned())
}

/// Where a glTF file's relative URI `uri` points, beside the file in `dir`: its percent-decoded
/// name (glTF URIs are percent-encoded: `t%C3%A9.png` is `té.png`), or the name as written where
/// only that exists (some exporters write names unencoded).
pub fn gltf_uri_path(dir: &Path, uri: &str) -> PathBuf {
    let decoded = percent_decode(uri);
    if let Cow::Owned(name) = &decoded {
        let path = dir.join(name);
        if path.exists() {
            return path;
        }
    }
    dir.join(uri)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLES: [&str; 4] = [
        "ภาษาไทย",
        "日本語のテキスト",
        "العربية",
        "mixed: héllo 🌸 ✓",
    ];

    #[test]
    fn text_from_a_file_is_utf8_without_its_bom() {
        for s in SAMPLES {
            assert_eq!(decode_text(s.as_bytes().to_vec(), "t"), s);
            let mut with_bom = vec![0xEF, 0xBB, 0xBF];
            with_bom.extend_from_slice(s.as_bytes());
            assert_eq!(decode_text(with_bom, "t"), s, "the BOM stays");
        }
    }

    #[test]
    fn bad_bytes_read_as_the_replacement_character_not_as_nothing() {
        let mut bytes = "ok ".as_bytes().to_vec();
        bytes.extend_from_slice(&[0xFF, 0xFE]);
        bytes.extend_from_slice(" ไทย".as_bytes());
        assert_eq!(decode_text(bytes, "t"), "ok \u{FFFD}\u{FFFD} ไทย");
        // a code point cut off at the end
        let cut = &"日本".as_bytes()[..4];
        assert_eq!(decode_text(cut.to_vec(), "t"), "日\u{FFFD}");
        // NUL is kept
        assert_eq!(decode_text(b"a\0b".to_vec(), "t"), "a\0b");
    }

    #[test]
    fn uri_escapes_decode_to_utf8() {
        assert_eq!(percent_decode("t%C3%A9.png"), "té.png");
        assert_eq!(
            percent_decode("%E0%B8%A0%E0%B8%B2%E0%B8%A9%E0%B8%B2.png"),
            "ภาษา.png"
        );
        assert_eq!(percent_decode("a%20b%2Fc"), "a b/c");
        assert_eq!(percent_decode("plain.png"), "plain.png");
        // not an escape: left as it is
        assert_eq!(percent_decode("50%.png"), "50%.png");
        assert_eq!(percent_decode("a%zzb"), "a%zzb");
        assert_eq!(percent_decode("%"), "%");
    }

    #[test]
    fn a_gltf_uri_finds_its_file_by_the_decoded_name_or_as_written() {
        let dir = std::env::temp_dir().join(format!("bloom-uri-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("ภาพ é.png"), b"x").unwrap();
        std::fs::write(dir.join("100%.png"), b"y").unwrap();
        assert_eq!(
            gltf_uri_path(&dir, "%E0%B8%A0%E0%B8%B2%E0%B8%9E%20%C3%A9.png"),
            dir.join("ภาพ é.png")
        );
        assert_eq!(gltf_uri_path(&dir, "ภาพ é.png"), dir.join("ภาพ é.png"));
        assert_eq!(gltf_uri_path(&dir, "100%.png"), dir.join("100%.png"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_with_a_non_latin_name_round_trips_its_text() {
        let dir = std::env::temp_dir().join(format!("bloom-text-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (i, s) in SAMPLES.iter().enumerate() {
            let path = dir.join(format!("{s}-{i}.txt"));
            std::fs::write(&path, s.as_bytes()).unwrap();
            let read = decode_text(std::fs::read(&path).unwrap(), &path.to_string_lossy());
            assert_eq!(read, *s);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
