//! Select placements before allocating geometry, materials and morph buffers.

use super::Renderer;
#[cfg(feature = "models3d")]
use super::{skin_lod::CachedLod, MaterialAlphaMode};

pub(super) type Box3 = ([f32; 3], [f32; 3]);

/// Culling uses the same rest pose even if a level is omitted from the cache.
#[cfg(feature = "models3d")]
pub(super) fn rest_bounds(
    mesh: &crate::models::MeshData,
    skinned: bool,
) -> (Box3, Vec<Box3>, Box3, Vec<super::bounds::CenterBox>) {
    let empty = ([1.0; 3], [-1.0; 3]);
    let mut rest = if mesh.vertices.is_empty() {
        empty
    } else {
        mesh.vertices.bounds()
    };
    if !skinned {
        return (rest, Vec::new(), empty, Vec::new());
    }
    // Only rigid meshes can release their positions.
    if mesh.gpu_only().is_some() {
        return (rest, Vec::new(), rest, Vec::new());
    }
    let (mut joints, mut rigid) = super::bounds::skinned_joint_bounds(&mesh.vertices);
    if let Some(targets) = mesh
        .morph
        .as_ref()
        .filter(|t| t.vertex_count as usize == mesh.vertices.len())
    {
        targets.grow_bounds(&mut rest.0, &mut rest.1);
        for (lo, hi) in &mut joints {
            targets.grow_bounds(lo, hi);
        }
        targets.grow_bounds(&mut rigid.0, &mut rigid.1);
    }
    (rest, joints, rigid, super::bounds::center_bounds(mesh))
}

impl Renderer {
    /// Check if a model's GPU buffers are cached (or marked uncacheable).
    pub fn is_model_in_cache(&self, handle_bits: u64) -> bool {
        self.model_gpu_cache.contains_key(&handle_bits)
    }

    /// Remember the draw path so callers need no per-frame vertex scan.
    pub fn is_model_skinned(&self, handle_bits: u64) -> bool {
        self.model_skinned.contains(&handle_bits)
    }

    /// Cache raw meshes. Use `cache_model_data` for imported placement metadata.
    #[cfg(feature = "models3d")]
    pub fn cache_model_if_static<M>(&mut self, handle_bits: u64, meshes: &[M]) -> bool
    where
        M: std::borrow::Borrow<crate::models::MeshData>,
    {
        self.cache_model_if_static_with_transforms(handle_bits, meshes, &[])
    }

    #[cfg(feature = "models3d")]
    pub fn cache_model_if_static_with_transforms<M>(
        &mut self,
        handle_bits: u64,
        meshes: &[M],
        mesh_transforms: &[[[f32; 4]; 4]],
    ) -> bool
    where
        M: std::borrow::Borrow<crate::models::MeshData>,
    {
        if let Some(entry) = self.model_gpu_cache.get(&handle_bits) {
            return entry.is_some();
        }
        let meshes: Vec<&crate::models::MeshData> =
            meshes.iter().map(std::borrow::Borrow::borrow).collect();

        let is_skinned = meshes.iter().any(|m| m.vertices.any_skin());
        self.upload_model_meshes(handle_bits, &meshes, mesh_transforms, is_skinned);
        true
    }

    #[cfg(feature = "models3d")]
    fn upload_model_meshes(
        &mut self,
        handle_bits: u64,
        meshes: &[&crate::models::MeshData],
        mesh_transforms: &[[[f32; 4]; 4]],
        is_skinned: bool,
    ) {
        if is_skinned {
            self.model_skinned.insert(handle_bits);
        }
        if meshes
            .iter()
            .any(|mesh| mesh.alpha_mode == MaterialAlphaMode::Blend)
        {
            self.model_blended.insert(handle_bits);
        }
        if meshes
            .iter()
            .any(|mesh| mesh.alpha_mode == MaterialAlphaMode::Blend && mesh.layered_pbr.is_active())
        {
            self.model_layered_blended.insert(handle_bits);
        }
        if meshes.iter().any(|mesh| mesh.transmission.is_active()) {
            self.model_refractive.insert(handle_bits);
        }

        let gpu_meshes = self.upload_placements(handle_bits, meshes, mesh_transforms, is_skinned);
        self.model_gpu_cache.insert(handle_bits, Some(gpu_meshes));
        self.register_model_morphs(handle_bits, meshes);
    }

    /// Cache an imported model with its placement and level metadata.
    #[cfg(feature = "models3d")]
    pub fn cache_model_data(&mut self, handle: u64, model: &crate::models::ModelData) -> bool {
        if let Some(entry) = self.model_gpu_cache.get(&handle) {
            return entry.is_some();
        }
        if model.meshes.is_empty() {
            return false;
        }
        let cached = if model.skin_lod.thresholds.is_empty() {
            // Web's existing draw path supplies no placement transforms.
            let transforms = if cfg!(target_arch = "wasm32") {
                &[][..]
            } else {
                &model.mesh_transforms
            };
            self.cache_model_if_static_with_transforms(handle, &model.meshes, transforms)
        } else {
            self.cache_lod_placements(handle, model, 0..model.meshes.len())
        };
        if cached {
            self.note_model_joints(handle, &model.mesh_joints);
        }
        cached
    }

    #[cfg(feature = "models3d")]
    pub(super) fn cache_lod_placements(
        &mut self,
        handle: u64,
        model: &crate::models::ModelData,
        indices: impl Iterator<Item = usize>,
    ) -> bool {
        if model.skin_lod.placements.len() != model.meshes.len() {
            return false;
        }
        let mut lod = CachedLod::new(&model.skin_lod, self.skin_lod.first);
        let mut meshes = Vec::new();
        let mut transforms = Vec::new();
        let mut skipped_centers = false;
        for index in indices {
            let mesh = model.meshes[index].as_ref();
            if lod.include(index, model.skin_lod.placements[index], mesh) {
                meshes.push(mesh);
                transforms.push(model.mesh_transform(index));
            } else {
                skipped_centers |= mesh.vertices.cor.is_some();
            }
        }
        if meshes.is_empty() {
            return false;
        }
        // Keep one pose per figure even when only linear levels are resident.
        if skipped_centers {
            self.cor
                .get_or_insert_with(Default::default)
                .models
                .insert(handle);
        }
        self.upload_model_meshes(handle, &meshes, &transforms, true);
        self.skin_lod
            .models
            .insert(handle, std::sync::Arc::new(lod));
        true
    }

    /// The ray scene owns expanded copies in addition to the model's compact vertices.
    pub fn cached_skin_geometry_bytes(&self) -> u64 {
        self.model_gpu_cache
            .values()
            .flatten()
            .flatten()
            .map(|mesh| {
                std::mem::size_of_val(mesh.cpu_vertices.as_deref().unwrap_or_default())
                    + std::mem::size_of_val(mesh.cpu_indices.as_deref().unwrap_or_default())
                    + std::mem::size_of_val(mesh.cpu_secondary_uvs.as_deref().unwrap_or_default())
            })
            .sum::<usize>() as u64
    }
}
