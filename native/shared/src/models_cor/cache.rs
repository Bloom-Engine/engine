//! A bad or unwritable cache must never prevent loading a model.

use super::{solve_cancel, AtomicBool, Centers, Mesh, SIGMA};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

type Key = [u8; 32];
const REVISION: &[u8] = b"Bloom CoR v2";
const MAGIC: &[u8; 8] = b"BLCOR001";
const HEADER: usize = 8 + 8 + 32 + 32;

#[cfg(test)]
fn key(mesh: &Mesh) -> Key {
    cache_key(mesh, &AtomicBool::new(false)).unwrap()
}

fn cache_key(mesh: &Mesh, cancel: &AtomicBool) -> Option<Key> {
    let mut hash = Sha256::new();
    hash.update(REVISION);
    hash.update(SIGMA.to_le_bytes());
    hash.update((mesh.vertices.len() as u64).to_le_bytes());
    for v in &mesh.vertices {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        for x in v.position {
            hash.update(x.to_le_bytes());
        }
        for (j, w) in v.influences {
            hash.update(j.to_le_bytes());
            hash.update(w.to_le_bytes());
        }
    }
    hash.update((mesh.triangles.len() as u64).to_le_bytes());
    for tri in &mesh.triangles {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        for i in tri {
            hash.update(i.to_le_bytes());
        }
    }
    Some(hash.finalize().into())
}

fn read(path: &Path, key: &Key, count: usize) -> Option<Centers> {
    let size = HEADER.checked_add(count.checked_mul(13)?)?;
    if fs::metadata(path).ok()?.len() != size as u64 {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    if bytes.len() != size
        || &bytes[..8] != MAGIC
        || bytes[8..16] != (count as u64).to_le_bytes()
        || &bytes[16..48] != key
        || bytes[48..HEADER] != Sha256::digest(&bytes[HEADER..])[..]
    {
        return None;
    }
    let mut result = Centers::default();
    for row in bytes[HEADER..].chunks_exact(13) {
        let p: [f32; 3] =
            std::array::from_fn(|i| f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap()));
        if !p.iter().all(|x| x.is_finite()) || row[12] > 1 {
            return None;
        }
        result.positions.push(p);
        result.linear.push(row[12] == 1);
    }
    Some(result)
}

fn write(path: &Path, key: &Key, centers: &Centers) -> io::Result<()> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(path.parent().unwrap())?;
    let mut payload = Vec::with_capacity(centers.positions.len() * 13);
    for (p, &linear) in centers.positions.iter().zip(&centers.linear) {
        for x in p {
            payload.extend(x.to_le_bytes());
        }
        payload.push(linear as u8);
    }
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let mut f = fs::File::create_new(&tmp)?;
    let result = (|| {
        f.write_all(MAGIC)?;
        f.write_all(&(centers.positions.len() as u64).to_le_bytes())?;
        f.write_all(key)?;
        f.write_all(&Sha256::digest(&payload))?;
        f.write_all(&payload)?;
        drop(f);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

#[derive(Default)]
struct Memory(VecDeque<(Key, Arc<Centers>)>);

impl Memory {
    #[cfg(test)]
    fn get(&mut self, mesh: &Mesh, dir: Option<&Path>) -> Arc<Centers> {
        self.lookup(mesh, dir, &AtomicBool::new(false)).unwrap()
    }
    fn lookup(
        &mut self,
        mesh: &Mesh,
        dir: Option<&Path>,
        cancel: &AtomicBool,
    ) -> Option<Arc<Centers>> {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let id = cache_key(mesh, cancel)?;
        if let Some((_, hit)) = self.0.iter().find(|(k, _)| *k == id) {
            return Some(Arc::clone(hit));
        }
        let path = dir.map(|dir| {
            let name: String = id.iter().map(|b| format!("{b:02x}")).collect();
            dir.join(format!("{name}.bcor"))
        });
        if let Some(hit) = path
            .as_ref()
            .and_then(|p| read(p, &id, mesh.vertices.len()))
        {
            return Some(Arc::new(hit));
        }
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let centers = Arc::new(solve_cancel(mesh, threads, cancel)?);
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        if !path.is_some_and(|p| write(&p, &id, &centers).is_ok()) {
            // Keep a small working set on devices without writable storage.
            self.0.truncate(3);
            self.0.push_front((id, Arc::clone(&centers)));
        }
        Some(centers)
    }
}

pub(crate) fn load(mesh: &Mesh, cancel: &AtomicBool) -> Option<Arc<Centers>> {
    // Each cold solve uses all cores. Queue concurrent misses before building another index.
    static CACHE: Mutex<Memory> = Mutex::new(Memory(VecDeque::new()));
    let dir = crate::sdf_cache::cache_dir().map(|p| p.with_file_name("cor").join("v2"));
    admit(&CACHE, cancel)?.lookup(mesh, dir.as_deref(), cancel)
}

fn admit<'a>(
    cache: &'a Mutex<Memory>,
    cancel: &AtomicBool,
) -> Option<std::sync::MutexGuard<'a, Memory>> {
    use std::sync::TryLockError;
    while !cancel.load(Ordering::Relaxed) {
        match cache.try_lock() {
            Ok(guard) => return Some(guard),
            Err(TryLockError::Poisoned(err)) => return Some(err.into_inner()),
            Err(TryLockError::WouldBlock) => {
                std::thread::sleep(std::time::Duration::from_millis(5))
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models_cor::Vertex;

    #[test]
    fn cancelled_waiter_leaves_while_solver_is_busy() {
        let cache = Mutex::new(Memory::default());
        let busy = cache.lock().unwrap();
        let cancel = AtomicBool::new(false);
        let (send, recv) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(|| send.send(admit(&cache, &cancel).is_none()).unwrap());
            std::thread::sleep(std::time::Duration::from_millis(15));
            cancel.store(true, Ordering::Relaxed);
            let result = recv.recv_timeout(std::time::Duration::from_secs(2));
            drop(busy);
            assert_eq!(result, Ok(true));
        });
    }

    #[test]
    fn validates_inputs_and_payload_and_handles_unwritable_cache() {
        let dir = std::env::temp_dir().join(format!("bloom-cor-test-{}", std::process::id()));
        let mut mesh = Mesh {
            vertices: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]
                .map(|position| Vertex {
                    position,
                    influences: [(0, 0.5), (1, 0.5), (0, 0.), (0, 0.)],
                })
                .into(),
            triangles: vec![[0, 1, 2]],
        };
        let mut cache = Memory::default();
        let original = cache.get(&mesh, Some(&dir));
        let path = fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path();
        let id = key(&mesh);
        assert_eq!(read(&path, &id, 3).as_ref(), Some(&*original));
        mesh.vertices[1].position[0] = 2.0;
        assert!(read(&path, &key(&mesh), 3).is_none());
        assert_ne!(original, cache.get(&mesh, Some(&dir)));
        mesh.vertices[1].position[0] = 1.0;
        mesh.triangles[0].swap(1, 2);
        assert_ne!(id, key(&mesh));
        mesh.triangles[0].swap(1, 2);
        mesh.vertices[0].influences[0].1 = 0.3;
        assert_ne!(id, key(&mesh));
        mesh.vertices[0].influences[0].1 = 0.5;
        let mut corrupt = fs::read(&path).unwrap();
        corrupt[HEADER] ^= 1;
        for data in [&corrupt[..], &corrupt[..7]] {
            fs::write(&path, data).unwrap();
            assert!(read(&path, &id, 3).is_none());
            assert_eq!(cache.get(&mesh, Some(&dir)), original);
            assert!(read(&path, &id, 3).is_some());
        }
        // A regular file cannot hold a cache directory, even when running as root.
        let first = cache.get(&mesh, Some(&path));
        assert!(Arc::ptr_eq(&first, &cache.get(&mesh, Some(&path))));
        fs::remove_dir_all(dir).unwrap();
    }
}
