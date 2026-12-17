//! Where the `log` crate's warnings and errors go: to what a player or developer can see (stderr, a
//! browser's console), like [`crate::ffi::log_error`]. Without a logger they go nowhere. The engine,
//! bgpu and the crates under them all log through it. Android installs its own logger first
//! (native/android, `JNI_OnLoad`), which stays.
//!
//! Nothing here may flood a game's output: a message is said once, however often it comes back, and
//! one place in the code says at most [`PER_PLACE`] different ones.

use std::collections::BTreeMap;
use std::sync::Mutex;

use log::{Level, LevelFilter, Log, Metadata, Record};

/// The target of the lines about model files: one a model, so without the limit for a place. Their
/// own code says each once (`models_gltf_report.rs`).
pub const MODELS: &str = "bloom::models";

const PER_PLACE: usize = 8;

/// What each place (file and line) has said.
type Told = BTreeMap<(&'static str, u32), Vec<String>>;

struct Visible {
    told: Mutex<Told>,
}

static VISIBLE: Visible = Visible {
    told: Mutex::new(BTreeMap::new()),
};

/// Makes warnings and errors visible. Called again, or with another logger in place, it does nothing.
pub fn install() {
    if log::set_logger(&VISIBLE).is_ok() {
        log::set_max_level(LevelFilter::Warn);
    }
}

/// What to print for `text` said at `place`; `None` when it was said before or the place has said
/// its share.
fn to_say(told: &mut Told, place: (&'static str, u32), text: &str) -> Option<String> {
    let said = told.entry(place).or_default();
    if said.len() >= PER_PLACE || said.iter().any(|earlier| earlier == text) {
        return None;
    }
    said.push(text.to_owned());
    Some(if said.len() == PER_PLACE {
        format!("{text} (more messages like this one are not shown)")
    } else {
        text.to_owned()
    })
}

/// `text` with who says it in front: the engine, or the crate.
fn with_source(target: &str, text: String) -> String {
    if text.starts_with("bloom") {
        return text;
    }
    let from = target.split("::").next().unwrap_or(target);
    if from.starts_with("bloom") {
        format!("bloom: {text}")
    } else {
        format!("{from}: {text}")
    }
}

fn write(level: Level, line: &str) {
    #[cfg(target_arch = "wasm32")]
    if level == Level::Warn {
        web_sys::console::warn_1(&line.into());
        return;
    }
    let _ = level;
    crate::ffi::log_error(line);
}

impl Log for Visible {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.level() <= Level::Warn
    }

    fn log(&self, record: &Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let text = record.args().to_string();
        let text = if record.target() == MODELS {
            Some(text)
        } else {
            let place = (
                record.file_static().unwrap_or(""),
                record.line().unwrap_or(0),
            );
            let mut told = self.told.lock().unwrap_or_else(|bad| bad.into_inner());
            to_say(&mut told, place, &text)
        };
        if let Some(text) = text {
            write(record.level(), &with_source(record.target(), text));
        }
    }

    fn flush(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_message_of_every_frame_is_said_once() {
        let mut told = Told::new();
        let said = (0..1000)
            .filter(|_| to_say(&mut told, ("a.rs", 1), "raster suppressed").is_some())
            .count();
        assert_eq!(said, 1);
        // The same words from another place are another message.
        assert!(to_say(&mut told, ("a.rs", 2), "raster suppressed").is_some());
    }

    #[test]
    fn a_place_with_ever_new_words_stops_and_says_so() {
        let mut told = Told::new();
        let said: Vec<String> = (0..1000)
            .filter_map(|i| to_say(&mut told, ("a.rs", 1), &format!("page {i} failed")))
            .collect();
        assert_eq!(said.len(), PER_PLACE);
        assert_eq!(said[0], "page 0 failed");
        assert!(said[PER_PLACE - 1].ends_with("are not shown)"));
        assert_eq!(told[&("a.rs", 1)].len(), PER_PLACE);
    }

    #[test]
    fn a_line_names_who_says_it() {
        let line = |target, text: &str| with_source(target, text.to_owned());
        assert_eq!(line("bloom_shared::morph", "bloom: x"), "bloom: x");
        assert_eq!(line("bloom_shared::morph", "x"), "bloom: x");
        assert_eq!(line("naga::front", "x"), "naga: x");
    }
}
