//! The key-value store where there is no NSUserDefaults: one file per key in
//! the platform's app-data folder, written whole to a temporary file and
//! renamed over the old one (a crash mid-save never leaves half a value).
//!
//! Folder: `<app data>/<executable name>/bloom_kv/`, where app data is
//! %APPDATA% on Windows, $XDG_DATA_HOME or ~/.local/share on Linux, and the
//! app's private files folder on Android. A platform crate that knows better
//! calls [`set_dir`].
use std::path::PathBuf;
use std::sync::Mutex;

static DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Use this folder for the store (created on the first write).
pub fn set_dir(dir: &str) {
    if let Ok(mut d) = DIR.lock() {
        *d = if dir.is_empty() {
            None
        } else {
            Some(PathBuf::from(dir))
        };
    }
}

fn app_name() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "bloom-game".to_string())
}

fn default_dir() -> PathBuf {
    #[cfg(target_os = "android")]
    {
        // The package name is the process name; its private files folder is writable.
        if let Ok(cmd) = std::fs::read("/proc/self/cmdline") {
            let pkg: String = String::from_utf8_lossy(&cmd)
                .split('\0')
                .next()
                .unwrap_or("")
                .split(':')
                .next()
                .unwrap_or("")
                .to_string();
            if !pkg.is_empty() {
                return PathBuf::from(format!("/data/data/{pkg}/files/bloom_kv"));
            }
        }
    }
    #[cfg(target_os = "windows")]
    let base = std::env::var_os("APPDATA").map(PathBuf::from);
    #[cfg(not(target_os = "windows"))]
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")));
    base.unwrap_or_else(|| PathBuf::from("."))
        .join(app_name())
        .join("bloom_kv")
}

fn dir() -> PathBuf {
    DIR.lock()
        .ok()
        .and_then(|d| d.clone())
        .unwrap_or_else(default_dir)
}

/// A key as a file name: hex of its bytes, so any key is a safe name.
fn file_for(key: &str) -> PathBuf {
    let mut name = String::with_capacity(key.len() * 2 + 3);
    for b in key.bytes() {
        name.push_str(&format!("{b:02x}"));
    }
    name.push_str(".kv");
    dir().join(name)
}

pub fn set(key: &str, value: &str) -> bool {
    let f = file_for(key);
    if let Some(parent) = f.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            return false;
        }
    }
    let tmp = f.with_extension("kv.tmp");
    std::fs::write(&tmp, value.as_bytes()).is_ok() && std::fs::rename(&tmp, &f).is_ok()
}

pub fn get(key: &str) -> String {
    std::fs::read_to_string(file_for(key)).unwrap_or_default()
}

pub fn remove(key: &str) -> bool {
    let f = file_for(key);
    !f.exists() || std::fs::remove_file(f).is_ok()
}

pub fn sync() -> bool {
    true // every write is already on disk
}

pub fn set_cloud(_on: bool) -> bool {
    false
}

pub fn cloud_available() -> bool {
    false
}

pub fn cloud_changes() -> u32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_get_remove_in_a_folder() {
        let d = std::env::temp_dir().join(format!("bloom_kv_test_{}", std::process::id()));
        set_dir(d.to_str().unwrap());
        assert_eq!(get("settings.txt"), "");
        let long = "x".repeat(5000);
        assert!(set("settings.txt", "v2\nlevel=1\n"));
        assert!(set("best/ü", &long));
        assert_eq!(get("settings.txt"), "v2\nlevel=1\n");
        assert_eq!(get("best/ü"), long);
        assert!(set("settings.txt", "v2\nlevel=2\n"));
        assert_eq!(get("settings.txt"), "v2\nlevel=2\n");
        assert!(remove("settings.txt"));
        assert!(remove("settings.txt"), "removing a missing key is fine");
        assert_eq!(get("settings.txt"), "");
        let _ = std::fs::remove_dir_all(&d);
        set_dir("");
    }
}
