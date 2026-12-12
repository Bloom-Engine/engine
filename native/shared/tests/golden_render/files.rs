//! Reading a file of the crate's folder: a golden, a fixture.

use std::path::Path;

/// The file's bytes, if it is there. A page has no folders: there the runner
/// (`tools/web_goldens.py`) is asked, by the path from the crate's folder.
pub fn read_file(path: &Path) -> Option<Vec<u8>> {
    #[cfg(target_arch = "wasm32")]
    {
        let path = path
            .strip_prefix(env!("CARGO_MANIFEST_DIR"))
            .unwrap_or(path);
        bloom_shared::web_goldens::read_file(&path.to_string_lossy())
    }
    #[cfg(not(target_arch = "wasm32"))]
    std::fs::read(path).ok()
}
