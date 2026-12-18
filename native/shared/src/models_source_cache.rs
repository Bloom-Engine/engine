//! Loading the same model file twice shares one import.
//!
//! `loadModel(path)` used to parse the file, decode every image and register
//! a second set of GPU textures on each call, so a game that loads one
//! character for two actors paid for its textures twice (66 MB for a model
//! with three 2048x2048 maps). A repeated load of an unchanged file now
//! returns a new model handle over the first import's meshes: the geometry
//! is `Arc`-shared and the materials point at the textures already
//! registered.
//!
//! The cache holds the meshes weakly. Once every handle of a file has been
//! unloaded, the next load imports it again.

use super::{MeshData, ModelData, ModelPrimitiveSource};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Weak};

struct Entry {
    id: SourceId,
    meshes: Vec<Weak<MeshData>>,
    mesh_transforms: Vec<[[f32; 4]; 4]>,
    mesh_cast_shadows: Vec<bool>,
    mesh_sources: Vec<Option<ModelPrimitiveSource>>,
    mesh_joints: Vec<Option<u32>>,
    skin_lod: super::SkinLod,
    source_geometry_sha256: Option<[u8; 32]>,
    bbox_min: [f32; 3],
    bbox_max: [f32; 3],
}

#[derive(Default)]
pub struct SourceModelCache {
    entries: HashMap<String, Entry>,
}

/// A fast fingerprint of the file's bytes (four independent 64-bit lanes,
/// several GB/s). It only has to notice a file that changed on disk, not
/// resist an adversary. SipHash (`DefaultHasher`) ran at about 1.5 GB/s, so
/// it cost about 60 ms per 100 MB model, on every load and every repeat.
pub(super) fn fingerprint(file_data: &[u8]) -> u64 {
    const K: [u64; 4] = [
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
        0x1656_67b1_9e37_79f9,
        0x85eb_ca77_c2b2_ae63,
    ];
    let mut lane = [K[1], K[2], K[3], K[0]];
    let mut chunks = file_data.chunks_exact(32);
    for c in &mut chunks {
        for (i, l) in lane.iter_mut().enumerate() {
            let mut w = [0u8; 8];
            w.copy_from_slice(&c[i * 8..i * 8 + 8]);
            *l = (*l ^ u64::from_le_bytes(w))
                .wrapping_mul(K[i])
                .rotate_left(31);
        }
    }
    let mut h = file_data.len() as u64 ^ K[0];
    for (i, b) in chunks.remainder().iter().enumerate() {
        h = (h ^ (u64::from(*b) << ((i % 8) * 8)))
            .wrapping_mul(K[1])
            .rotate_left(27);
    }
    for (i, l) in lane.iter().enumerate() {
        h = (h ^ *l).wrapping_mul(K[i]).rotate_left(29);
    }
    h ^ (h >> 32)
}

/// What tells a changed file from the one loaded before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SourceId {
    byte_len: u64,
    fingerprint: u64,
}

impl SourceId {
    /// A file's size, time of change and (on Unix) inode and device. Hashing
    /// the bytes would read every page of a mapped file, most of them texture
    /// levels the load would otherwise never touch.
    pub(crate) fn of_file(meta: &std::fs::Metadata) -> Self {
        // nanoseconds from the epoch, before it (the high bit set) or after
        let changed = match meta.modified() {
            Ok(t) => match t.duration_since(std::time::UNIX_EPOCH) {
                Ok(after) => after.as_nanos() as u64,
                Err(before) => (before.duration().as_nanos() as u64) | 1 << 63,
            },
            Err(_) => 0,
        };
        #[cfg(unix)]
        let (ino, dev) = {
            use std::os::unix::fs::MetadataExt;
            (meta.ino(), meta.dev())
        };
        #[cfg(not(unix))]
        let (ino, dev) = (0u64, 0u64);
        let mut id = Vec::with_capacity(32);
        for v in [meta.len(), changed, ino, dev] {
            id.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            byte_len: meta.len(),
            fingerprint: fingerprint(&id),
        }
    }

    /// The file at `source_path` when it can be asked and is as long as the
    /// bytes read from it, else the bytes.
    fn of(source_path: &Path, file_data: &[u8]) -> Self {
        match std::fs::metadata(source_path) {
            Ok(meta) if meta.len() == file_data.len() as u64 => Self::of_file(&meta),
            _ => Self {
                byte_len: file_data.len() as u64,
                fingerprint: fingerprint(file_data),
            },
        }
    }
}

pub(crate) type Dependencies = Arc<Vec<(String, u64)>>;

pub(crate) fn dependencies(model: &ModelData) -> Option<Dependencies> {
    model.meshes.first()?.vertices.external_buffers.clone()
}

pub(crate) fn unchanged(path: &Path, inputs: &Dependencies) -> bool {
    path.parent().is_some_and(|base| {
        inputs.iter().all(|(name, expected)| {
            std::fs::read(base.join(name)).is_ok_and(|bytes| fingerprint(&bytes) == *expected)
        })
    })
}

impl SourceModelCache {
    /// A model sharing the earlier import of `source_path`, if that file was
    /// loaded before with the same bytes and its meshes are still alive.
    pub fn share(&mut self, source_path: &Path, file_data: &[u8]) -> Option<ModelData> {
        let model = self.candidate(source_path, SourceId::of(source_path, file_data))?;
        dependencies(&model)
            .is_none_or(|inputs| unchanged(source_path, &inputs))
            .then_some(model)
    }

    /// The caller still needs to check any external buffers.
    pub(crate) fn candidate(&mut self, source_path: &Path, id: SourceId) -> Option<ModelData> {
        let key = source_path.display().to_string();
        let entry = self.entries.get(&key)?;
        if entry.id != id {
            return None;
        }
        let meshes: Option<Vec<Arc<MeshData>>> = entry.meshes.iter().map(Weak::upgrade).collect();
        let Some(meshes) = meshes else {
            self.entries.remove(&key);
            return None;
        };
        Some(ModelData {
            meshes,
            mesh_transforms: entry.mesh_transforms.clone(),
            mesh_cast_shadows: entry.mesh_cast_shadows.clone(),
            mesh_sources: entry.mesh_sources.clone(),
            mesh_joints: entry.mesh_joints.clone(),
            skin_lod: entry.skin_lod.clone(),
            source_geometry_sha256: entry.source_geometry_sha256,
            bbox_min: entry.bbox_min,
            bbox_max: entry.bbox_max,
        })
    }

    pub fn remember(&mut self, source_path: &Path, file_data: &[u8], model: &ModelData) {
        self.remember_id(source_path, SourceId::of(source_path, file_data), model);
    }

    /// As [`remember`](Self::remember), of a file identified already.
    pub(crate) fn remember_id(&mut self, source_path: &Path, id: SourceId, model: &ModelData) {
        self.entries.insert(
            source_path.display().to_string(),
            Entry {
                id,
                meshes: model.meshes.iter().map(Arc::downgrade).collect(),
                mesh_transforms: model.mesh_transforms.clone(),
                mesh_cast_shadows: model.mesh_cast_shadows.clone(),
                mesh_sources: model.mesh_sources.clone(),
                mesh_joints: model.mesh_joints.clone(),
                skin_lod: model.skin_lod.clone(),
                source_geometry_sha256: model.source_geometry_sha256,
                bbox_min: model.bbox_min,
                bbox_max: model.bbox_max,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ModelManager;

    #[test]
    fn a_models_textures_are_its_own_only_while_no_other_model_shares_its_primitives() {
        let mut models = ModelManager::new();
        let handle = models.gen_mesh_cube(1.0, 1.0, 1.0);
        let mut mesh = (*models.get(handle).unwrap().meshes[0]).clone();
        mesh.texture_idx = Some(7);
        mesh.normal_texture_idx = Some(8);
        mesh.occlusion_texture_idx = Some(8);
        mesh.emissive_texture_idx = Some(0);
        let mesh = Arc::new(mesh);
        // the same primitive placed twice, as repeated glTF nodes do
        let meshes = vec![mesh.clone(), mesh];
        assert_eq!(
            crate::models::exclusive_texture_indices(&meshes),
            vec![7, 8]
        );
        // a second load of the file shares the primitive: nothing may be freed
        let other_model = meshes[0].clone();
        assert!(crate::models::exclusive_texture_indices(&meshes).is_empty());
        drop(other_model);
        assert_eq!(
            crate::models::exclusive_texture_indices(&meshes),
            vec![7, 8]
        );
    }

    #[test]
    fn the_fingerprint_notices_any_changed_byte() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 % 251) as u8).collect();
        let base = fingerprint(&data);
        assert_eq!(base, fingerprint(&data.clone()));
        for i in [0, 31, 32, 500, 991, 999] {
            let mut d = data.clone();
            d[i] ^= 1;
            assert_ne!(base, fingerprint(&d), "byte {i}");
        }
        assert_ne!(fingerprint(&data[..999]), fingerprint(&data[..998]));
        assert_ne!(fingerprint(&[0u8; 64]), fingerprint(&[0u8; 65]));
    }

    #[test]
    fn a_file_on_disk_is_known_by_its_size_and_time_of_change() {
        let mut models = ModelManager::new();
        let handle = models.gen_mesh_cube(1.0, 1.0, 1.0);
        let dir = std::env::temp_dir().join(format!("bloom-source-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("actor.glb");
        std::fs::write(&path, b"file bytes").unwrap();
        let mut cache = SourceModelCache::default();
        cache.remember(&path, b"file bytes", models.get(handle).unwrap());
        assert!(
            cache.share(&path, b"file bytes").is_some(),
            "same file shares"
        );
        // the same length, rewritten later: a new import
        std::fs::write(&path, b"edited byt").unwrap();
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(later)
            .unwrap();
        assert!(
            cache.share(&path, b"edited byt").is_none(),
            "changed file reimports"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn repeated_load_shares_meshes_until_the_file_changes_or_is_unloaded() {
        let mut models = ModelManager::new();
        let handle = models.gen_mesh_cube(1.0, 1.0, 1.0);
        let path = Path::new("assets/actor.glb");
        let mut cache = SourceModelCache::default();
        cache.remember(path, b"file bytes", models.get(handle).unwrap());

        let shared = cache.share(path, b"file bytes").expect("same file shares");
        let original = models.get(handle).unwrap();
        assert_eq!(shared.meshes.len(), original.meshes.len());
        assert!(Arc::ptr_eq(&shared.meshes[0], &original.meshes[0]));
        assert_eq!(shared.bbox_max, original.bbox_max);

        assert!(
            cache.share(path, b"edited byt").is_none(),
            "changed bytes reimport"
        );
        assert!(cache
            .share(Path::new("assets/other.glb"), b"file bytes")
            .is_none());

        drop(shared);
        models.unload_model(handle);
        assert!(
            cache.share(path, b"file bytes").is_none(),
            "unloaded model reimports"
        );
    }
}
