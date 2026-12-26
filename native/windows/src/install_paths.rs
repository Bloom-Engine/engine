//! Where a shipped game finds its files and where it may write them.
//!
//! Games address everything with paths relative to the working directory:
//! `assets/...` to read, `settings.json` to save. That holds in a checkout and
//! in an unpacked zip started from Explorer, but not for an installed game:
//!
//! * A shortcut, the Start menu or an MSIX launch may start the process in
//!   another directory. When the working directory has no `assets` folder and
//!   the executable's folder does, we change to the executable's folder.
//! * An MSIX package (Microsoft Store) installs read-only under
//!   `C:\Program Files\WindowsApps`, and a zip unpacked under Program Files is
//!   read-only too. Then the files the game WRITES go to
//!   `%LOCALAPPDATA%\<exe name>` (inside a package Windows redirects that
//!   folder to the package's own storage, which uninstall removes).
//!
//! This file finds out whether that is so; `bloom_shared::install_paths` has the rule itself:
//! writes always go to the save folder, reads take the saved copy, else the shipped file.
//! Nothing changes in a writable folder, so development runs and portable copies keep their
//! files next to the executable.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Once;

use bloom_shared::install_paths::{for_reading, for_writing, set_save_dir};

static FOUND: Once = Once::new();

/// The folder writes are redirected to, or None when files stay next to the
/// executable. Also fixes the working directory.
fn find_save_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let exe_dir = exe.parent()?;
    if !Path::new("assets").is_dir() && exe_dir.join("assets").is_dir() {
        let _ = std::env::set_current_dir(exe_dir);
    }
    let cwd = std::env::current_dir().ok()?;
    if !is_packaged() && is_writable(&cwd) {
        return None;
    }
    let dir = PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join(exe.file_stem()?);
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// Called at window creation, so the working directory is fixed even if the
/// game touched no file before it, and before every path.
pub fn init() {
    FOUND.call_once(|| {
        if let Some(dir) = find_save_dir() {
            set_save_dir(dir);
        }
    });
}

/// The core-FFI path hook (see `bloom_resolve_asset_path` in lib.rs).
pub fn resolve(path: &str) -> Cow<'_, str> {
    init();
    for_reading(path)
}

/// The same for a file this crate writes itself.
pub fn resolve_write(path: &str) -> Cow<'_, str> {
    init();
    for_writing(path, Cow::Borrowed(path))
}

fn is_writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".bloom-write-test-{}", std::process::id()));
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// True inside an MSIX/AppX package (a Store install or a sideloaded package).
#[cfg(windows)]
fn is_packaged() -> bool {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentPackageFullName(len: *mut u32, name: *mut u16) -> i32;
    }
    const APPMODEL_ERROR_NO_PACKAGE: i32 = 15700;
    let mut len: u32 = 0;
    let rc = unsafe { GetCurrentPackageFullName(&mut len, std::ptr::null_mut()) };
    rc != APPMODEL_ERROR_NO_PACKAGE
}

#[cfg(not(windows))]
fn is_packaged() -> bool {
    false
}
