//! Where an installed game reads and writes when its own folder is read-only.
//!
//! Games name their files relative to the working directory: `assets/...` to read,
//! `settings.json` to save. A platform whose install folder may be read-only calls
//! [`set_save_dir`] once, before the first file is touched; from then on
//!
//! * a write always goes to the save folder ([`for_writing`]), also when the install folder
//!   ships a file of that name, and
//! * a read takes the saved copy when there is one, else the shipped file ([`for_reading`]).
//!
//! Without a save folder, which is every other platform and every writable folder, both leave
//! the path as the platform resolved it. Which folder it is, and whether one is needed, is the
//! platform's to find out (`native/windows/src/install_paths.rs`).

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

static SAVE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Send this process's writes to `dir`. The first call counts.
pub fn set_save_dir(dir: PathBuf) {
    let _ = SAVE_DIR.set(dir);
}

/// The file to read for a whole file name (not a prefix: whether the saved copy exists decides).
/// Makes no folders.
pub fn for_reading(path: &str) -> Cow<'_, str> {
    match SAVE_DIR.get().and_then(|dir| saved_copy(dir, path)) {
        Some(saved) => Cow::Owned(saved.to_string_lossy().into_owned()),
        None => Cow::Borrowed(path),
    }
}

/// The file to write for `path`, its folder made; `otherwise`, the platform's own answer, when
/// writes are not redirected. A temporary file beside the result can be renamed onto it.
pub fn for_writing<'a>(path: &str, otherwise: Cow<'a, str>) -> Cow<'a, str> {
    let Some(target) = SAVE_DIR.get().and_then(|dir| write_target(dir, path)) else {
        return otherwise;
    };
    if let Some(parent) = target.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    Cow::Owned(target.to_string_lossy().into_owned())
}

/// `path` in the save folder; None for one that is empty or names its own place.
fn write_target(dir: &Path, path: &str) -> Option<PathBuf> {
    let relative = Path::new(path);
    (!path.is_empty() && !relative.is_absolute() && !relative.has_root())
        .then(|| dir.join(relative))
}

fn saved_copy(dir: &Path, path: &str) -> Option<PathBuf> {
    write_target(dir, path).filter(|saved| saved.exists())
}

#[cfg(test)]
mod tests {
    use super::*;

    // The working directory of `cargo test` is the crate's, so Cargo.toml stands for a file the
    // install folder ships. The functions under test take the folder: SAVE_DIR stays unset, as
    // it is for the whole process.
    const SHIPPED: &str = "Cargo.toml";

    fn save_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bloom-paths-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_shipped_file_is_written_to_the_save_folder_and_then_read_from_there() {
        let dir = save_dir("shipped");
        assert!(Path::new(SHIPPED).exists());
        assert_eq!(saved_copy(&dir, SHIPPED), None, "the shipped file is read");
        let target = write_target(&dir, SHIPPED).unwrap();
        assert_eq!(target, dir.join(SHIPPED), "but never written");
        std::fs::write(&target, "saved").unwrap();
        assert_eq!(saved_copy(&dir, SHIPPED), Some(target));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reading_makes_no_folders_and_a_prefix_is_not_a_file() {
        let dir = save_dir("reading");
        assert_eq!(saved_copy(&dir, "sub/settings.json"), None);
        assert!(!dir.join("sub").exists());
        std::fs::write(dir.join("linen_albedo.png"), "x").unwrap();
        assert_eq!(saved_copy(&dir, "linen"), None);
        assert!(saved_copy(&dir, "linen_albedo.png").is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn absolute_and_empty_paths_are_left_alone() {
        let dir = std::env::temp_dir();
        let absolute = dir.join("x.txt");
        assert_eq!(write_target(&dir, absolute.to_str().unwrap()), None);
        assert_eq!(write_target(&dir, "/x.txt"), None);
        assert_eq!(write_target(&dir, ""), None);
    }

    #[test]
    fn without_a_save_folder_the_platforms_answer_stands() {
        assert_eq!(for_reading("no/such.json"), "no/such.json");
        assert_eq!(
            for_writing("a.json", Cow::Borrowed("/app/a.json")),
            "/app/a.json"
        );
    }
}
