//! Where the renderer's quality capture writes its files (`renderer/quality_capture.rs`).
//!
//! On every build but one these are `std::fs`'s own functions, under another path. The one is
//! the golden tests in a browser (`web_goldens`): a page has no folders, so there the files
//! are kept in memory, for the test that asked for the capture to read back.

#[cfg(not(all(target_arch = "wasm32", feature = "web-goldens")))]
pub use std::fs::{create_dir_all, read, remove_dir_all, write};

#[cfg(all(target_arch = "wasm32", feature = "web-goldens"))]
pub use in_memory::{create_dir_all, read, remove_dir_all, write};

#[cfg(all(target_arch = "wasm32", feature = "web-goldens"))]
mod in_memory {
    use std::collections::BTreeMap;
    use std::io::{Error, ErrorKind, Result};
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    static FILES: Mutex<BTreeMap<PathBuf, Vec<u8>>> = Mutex::new(BTreeMap::new());

    /// Folders are not kept: a file's path is all there is.
    pub fn create_dir_all(_: impl AsRef<Path>) -> Result<()> {
        Ok(())
    }

    pub fn write(path: impl AsRef<Path>, contents: impl AsRef<[u8]>) -> Result<()> {
        let mut files = FILES.lock().unwrap();
        files.insert(path.as_ref().to_owned(), contents.as_ref().to_owned());
        Ok(())
    }

    pub fn read(path: impl AsRef<Path>) -> Result<Vec<u8>> {
        let files = FILES.lock().unwrap();
        let found = files.get(path.as_ref()).cloned();
        found.ok_or_else(|| Error::new(ErrorKind::NotFound, "no such captured file"))
    }

    /// Forgets every file under the folder.
    pub fn remove_dir_all(path: impl AsRef<Path>) -> Result<()> {
        let mut files = FILES.lock().unwrap();
        files.retain(|file, _| !file.starts_with(path.as_ref()));
        Ok(())
    }
}
