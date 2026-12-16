//! A file's bytes for loading, memory-mapped where the platform allows.
//!
//! A model file is mostly texture levels, and with texture streaming on most
//! of those are never uploaded (only the small levels are, the rest is read
//! later and only when needed). Reading the whole file brought every byte in
//! from disk and held it in memory for the load. A read-only mapping brings
//! in only the pages the loader touches, and those are clean file pages:
//! iOS does not count them against the app's memory limit.
//!
//! The mapping lives as long as the `FileBytes` (the load), so a file must not
//! be truncated while it is being loaded (reading past its new end would
//! fault). Elsewhere (Windows, the web) the file is read whole as before.

use std::ops::Deref;
use std::path::Path;

/// The bytes of a file (see [`read`]). The mapping is private to this module.
pub struct FileBytes(Inner);

enum Inner {
    #[cfg(unix)]
    Mapped {
        ptr: *const u8,
        len: usize,
    },
    Owned(Vec<u8>),
}

// SAFETY: a read-only mapping (or an owned Vec) is plain memory, readable from
// any thread; nothing writes through it, and it is unmapped once, on drop.
unsafe impl Send for FileBytes {}

impl Deref for FileBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match &self.0 {
            #[cfg(unix)]
            Inner::Mapped { ptr, len } => {
                // SAFETY: ptr/len describe a live read-only mapping owned by self.
                unsafe { std::slice::from_raw_parts(*ptr, *len) }
            }
            Inner::Owned(bytes) => bytes,
        }
    }
}

impl FileBytes {
    /// The whole file will be read (a load without texture streaming): ask the system to bring
    /// it in ahead of the reads (`MADV_WILLNEED`), in large reads rather than one fault per page.
    /// It does not wait. Nothing where the file was read whole already.
    pub fn will_need_all(&self) {
        #[cfg(unix)]
        if let Inner::Mapped { ptr, len } = self.0 {
            // SAFETY: advice on the live mapping this value owns; it changes no contents.
            unsafe {
                libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_WILLNEED);
            }
        }
    }
}

impl Drop for FileBytes {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Inner::Mapped { ptr, len } = self.0 {
            // SAFETY: the mapping was made by `read` with this address and length.
            unsafe {
                libc::munmap(ptr as *mut libc::c_void, len);
            }
        }
    }
}

/// The bytes of the file at `path`: mapped on Unix-like systems (falling back
/// to a read when the mapping fails), read whole elsewhere.
///
/// # Safety
///
/// While the returned `FileBytes` lives, the file must not be truncated or
/// rewritten by anyone: a mapping is not a snapshot, and reading a page past
/// a new end of file faults. Engine loads hold it only for the load of one
/// model from the game's own assets.
pub unsafe fn read(path: &Path) -> std::io::Result<FileBytes> {
    // SAFETY: the caller's promise, passed on.
    unsafe { read_with_metadata(path) }.map(|(bytes, _)| bytes)
}

/// As [`read`], with the metadata of the very file read (the path may name
/// another one by the time it is asked again).
///
/// # Safety
///
/// As [`read`].
pub(crate) unsafe fn read_with_metadata(
    path: &Path,
) -> std::io::Result<(FileBytes, std::fs::Metadata)> {
    let mut file = std::fs::File::open(path)?;
    let metadata = file.metadata()?;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let len = metadata.len() as usize;
        if len > 0 {
            // SAFETY: a private read-only mapping of an open file; the fd may be
            // closed afterwards, the mapping keeps the file.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr != libc::MAP_FAILED {
                let mapped = Inner::Mapped {
                    ptr: ptr as *const u8,
                    len,
                };
                return Ok((FileBytes(mapped), metadata));
            }
        }
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    std::io::Read::read_to_end(&mut file, &mut bytes)?;
    Ok((FileBytes(Inner::Owned(bytes)), metadata))
}

/// Bring the file at `path` into the system's file cache on a background thread, so a later
/// load maps pages that are already in memory instead of waiting on the disk (a scene switch in
/// a game: 1.8 s of a 5.5 s frame was page-ins). The file is read in 4 MB pieces and the bytes
/// dropped: nothing is kept by the engine, and the cache gives the pages back under memory
/// pressure (so a prefetch made long before the load may be in vain). For a loose `.gltf`, the
/// buffers and images it names beside it are read too. Requests go to one thread, in order;
/// a missing file is skipped. Returns false where there is no thread to read on.
pub fn prefetch(path: &Path) -> bool {
    use std::sync::mpsc::{channel, Sender};
    use std::sync::{Mutex, OnceLock};
    static QUEUE: OnceLock<Option<Mutex<Sender<std::path::PathBuf>>>> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let (send, receive) = channel::<std::path::PathBuf>();
        std::thread::Builder::new()
            .name("bloom-prefetch".into())
            .spawn(move || {
                let mut piece = vec![0u8; 4 << 20];
                for path in receive {
                    for file in files_of(&path) {
                        warm(&file, &mut piece);
                    }
                }
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    queue.as_ref().is_some_and(|send| {
        send.lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(path.to_path_buf())
            .is_ok()
    })
}

/// The file, and for a loose `.gltf` the relative files its buffers and images name.
fn files_of(path: &Path) -> Vec<std::path::PathBuf> {
    let mut files = vec![path.to_path_buf()];
    #[cfg(feature = "models3d")]
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gltf"))
    {
        if let Ok(gltf) = std::fs::read(path)
            .map_err(|_| ())
            .and_then(|bytes| gltf::json::Root::from_slice(&bytes).map_err(|_| ()))
        {
            let dir = path.parent().unwrap_or(Path::new(""));
            let uris = gltf.buffers.iter().filter_map(|b| b.uri.as_deref());
            let uris = uris.chain(gltf.images.iter().filter_map(|i| i.uri.as_deref()));
            for uri in uris.filter(|u| !u.starts_with("data:")) {
                files.push(dir.join(uri));
            }
        }
    }
    files
}

fn warm(path: &Path, piece: &mut [u8]) {
    use std::io::Read;
    if let Ok(mut file) = std::fs::File::open(path) {
        while matches!(file.read(piece), Ok(n) if n > 0) {}
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_mapped_file_reads_as_its_bytes() {
        let dir = std::env::temp_dir().join(format!("bloom-file-map-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bytes.bin");
        let bytes: Vec<u8> = (0..100_000u32).map(|i| (i * 31 % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        // SAFETY (all three): the test's own files, not changed while mapped.
        assert_eq!(&*unsafe { super::read(&path) }.unwrap(), &bytes[..]);
        std::fs::write(&path, b"").unwrap();
        assert!(unsafe { super::read(&path) }.unwrap().is_empty());
        assert!(unsafe { super::read(&dir.join("missing")) }.is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_loose_gltf_prefetches_what_it_names() {
        let dir = std::env::temp_dir().join(format!("bloom-prefetch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("scene.gltf");
        std::fs::write(
            &path,
            r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":4},{"uri":"data:application/octet-stream;base64,AAAA","byteLength":3}],"images":[{"uri":"tex/a.ktx2"}]}"#,
        )
        .unwrap();
        let files = super::files_of(&path);
        #[cfg(feature = "models3d")]
        assert_eq!(
            files,
            vec![path.clone(), dir.join("mesh.bin"), dir.join("tex/a.ktx2")]
        );
        #[cfg(not(feature = "models3d"))]
        assert_eq!(files, vec![path.clone()]);
        assert_eq!(
            super::files_of(&dir.join("model.glb")),
            vec![dir.join("model.glb")]
        );
        // a missing file is skipped, and the thread goes on
        assert!(super::prefetch(&dir.join("missing.glb")));
        assert!(super::prefetch(&path));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
