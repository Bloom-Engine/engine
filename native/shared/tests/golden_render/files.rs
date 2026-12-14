//! The files of the golden tests: goldens and fixtures of the crate's folder, and what a test
//! has the renderer capture into a folder of its own and then reads back.
//!
//! Natively all of it is `std::fs`, `std::env` and `image`. A page has no folders
//! (`tools/web_goldens.py`): there the crate's files are asked of the runner, and captures
//! are kept in memory by `bloom_shared::capture_files`.
#![allow(dead_code, unused_imports)]

pub use bloom_shared::capture_files::{create_dir_all, remove_dir_all, write};
use std::path::{Path, PathBuf};

/// A file of the crate's folder, if it is there.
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

/// `std::fs::read`. In a page: a captured file, or else a file of the crate's folder.
pub fn read(path: impl AsRef<Path>) -> std::io::Result<Vec<u8>> {
    let found = bloom_shared::capture_files::read(&path);
    #[cfg(target_arch = "wasm32")]
    let found = found.or_else(|error| read_file(path.as_ref()).ok_or(error));
    found
}

/// `std::env::temp_dir`. In a page it is only the start of a name.
pub fn temp_dir() -> PathBuf {
    #[cfg(target_arch = "wasm32")]
    return PathBuf::from("/tmp");
    #[cfg(not(target_arch = "wasm32"))]
    std::env::temp_dir()
}

/// `std::process::id`. A page has none, and runs one test at a time.
pub fn process_id() -> u32 {
    #[cfg(target_arch = "wasm32")]
    return 0;
    #[cfg(not(target_arch = "wasm32"))]
    std::process::id()
}

/// `image::open`.
pub fn open_image(path: impl AsRef<Path>) -> image::ImageResult<image::DynamicImage> {
    #[cfg(target_arch = "wasm32")]
    return image::load_from_memory(&read(path).map_err(image::ImageError::IoError)?);
    #[cfg(not(target_arch = "wasm32"))]
    image::open(path)
}

/// `image::save_buffer`. In a page always a PNG.
pub fn save_buffer(
    path: impl AsRef<Path>,
    pixels: &[u8],
    width: u32,
    height: u32,
    color: impl Into<image::ExtendedColorType>,
) -> image::ImageResult<()> {
    #[cfg(target_arch = "wasm32")]
    {
        let mut png = std::io::Cursor::new(Vec::new());
        image::write_buffer_with_format(
            &mut png,
            pixels,
            width,
            height,
            color,
            image::ImageFormat::Png,
        )?;
        return write(path, png.into_inner()).map_err(image::ImageError::IoError);
    }
    #[cfg(not(target_arch = "wasm32"))]
    image::save_buffer(path, pixels, width, height, color)
}

/// `std::fs::remove_file`. In a page a captured file is forgotten.
pub fn remove_file(path: impl AsRef<Path>) -> std::io::Result<()> {
    #[cfg(target_arch = "wasm32")]
    return remove_dir_all(path);
    #[cfg(not(target_arch = "wasm32"))]
    std::fs::remove_file(path)
}

/// With `BLOOM_FRAME_DUMP_DIR` set, every frame a golden test captures is also
/// written there as `<test>-<n>.png`, so two builds can be compared byte for
/// byte (`tools/compare_frames.py`); the goldens themselves have a tolerance.
#[cfg(target_arch = "wasm32")]
pub fn dump_frame(width: u32, height: u32, rgba: &[u8]) {
    // A page has no folder: the runner takes the frame and names it as a native run would.
    bloom_shared::web_goldens::send_frame(width, height, rgba);
}

#[cfg(not(target_arch = "wasm32"))]
pub fn dump_frame(width: u32, height: u32, rgba: &[u8]) {
    thread_local!(static NEXT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
    let Some(dir) = std::env::var_os("BLOOM_FRAME_DUMP_DIR") else {
        return;
    };
    // An app learns only at run time where it may write.
    let home = if cfg!(target_os = "ios") {
        std::env::var_os("HOME")
    } else {
        None
    };
    let dir = Path::new(&home.unwrap_or_default()).join(dir);
    let index = NEXT.replace(NEXT.get() + 1);
    let thread = std::thread::current();
    let test = thread.name().unwrap_or("unnamed").replace("::", "-");
    create_dir_all(&dir).expect("create frame dump directory");
    save_buffer(
        Path::new(&dir).join(format!("{test}-{index:03}.png")),
        rgba,
        width,
        height,
        image::ColorType::Rgba8,
    )
    .expect("write frame dump");
}
