//! Shared imported-model material translation for ordinary and virtual caches.

use super::{material_indirection, Renderer};

impl Renderer {
    pub(crate) fn model_gpu_material_record(
        &self,
        mesh: &crate::models::MeshData,
    ) -> material_indirection::GpuMaterialRecord {
        let texture_id = |index: u32| {
            self.global_texture_ids
                .get(index as usize)
                .copied()
                .unwrap_or(material_indirection::TextureId::FALLBACK)
        };
        let mut record = material_indirection::GpuMaterialRecord::default();
        record.metal_rough = [
            mesh.metallic_factor,
            mesh.roughness_factor,
            if mesh.specular_glossiness_factor.is_some() {
                2.0
            } else {
                mesh.metallic_roughness_texture_idx.is_some() as u8 as f32
            },
            mesh.alpha_mode.shader_alpha_value(mesh.alpha_cutoff),
        ];
        record.emissive = [
            mesh.emissive_factor[0],
            mesh.emissive_factor[1],
            mesh.emissive_factor[2],
            if mesh.alpha_coverage_mips { 1.0 } else { 0.0 },
        ];
        record.spec_gloss = mesh.specular_glossiness_factor.unwrap_or([1.0; 4]);
        record.texture_ids_0 = [
            texture_id(mesh.texture_idx.unwrap_or(0)).raw(),
            texture_id(mesh.normal_texture_idx.unwrap_or(0)).raw(),
            texture_id(mesh.metallic_roughness_texture_idx.unwrap_or(0)).raw(),
            texture_id(mesh.emissive_texture_idx.unwrap_or(0)).raw(),
        ];
        record.texture_ids_1[0] = texture_id(mesh.occlusion_texture_idx.unwrap_or(0)).raw();
        record.sampler_ids_0 = [self.global_linear_sampler_id.raw(); 4];
        record.sampler_ids_1[0] = self.global_linear_sampler_id.raw();
        // As a scene node's record has them (`gpu_driven.rs`).
        let params = &mesh.texture_params;
        let leaf_through = self.leaf_share(mesh);
        for (slot, transform) in params.transforms.iter().enumerate() {
            record.uv_transforms[slot * 2] = transform.row_0;
            record.uv_transforms[slot * 2 + 1] = transform.row_1;
        }
        record.uv_transforms[2][3] = params.normal_scale;
        record.uv_transforms[3][3] = params.normal_scale;
        record.uv_transforms[8][3] = params.occlusion_strength;
        let leaf = crate::models::MaterialTextureParams::leaf_lanes(leaf_through);
        (
            record.uv_transforms[4][3],
            record.uv_transforms[5][3],
            record.uv_transforms[6][3],
        ) = (leaf[0], leaf[1], leaf[2]);
        record.micro_shadow = self.micro_shadow.lane(mesh.material_name.as_deref());
        record
    }

    pub(crate) fn allocate_model_gpu_material(
        &mut self,
        mesh: &crate::models::MeshData,
    ) -> material_indirection::MaterialId {
        if (self.imported_refraction_enabled && mesh.transmission.is_active())
            || mesh.layered_pbr.is_active()
        {
            return material_indirection::MaterialId::FALLBACK;
        }
        let record = self.model_gpu_material_record(mesh);
        self.material_system
            .indirection
            .allocate_material(&self.device, record)
    }

    /// A mesh's leaf share: the game's setting by material name, else the file's, else none (the
    /// scene shader's default for a cut-out non-metal).
    pub(super) fn leaf_share(&self, mesh: &crate::models::MeshData) -> Option<[f32; 3]> {
        let name = mesh.material_name.as_deref().unwrap_or_default();
        self.leaf_profiles
            .iter()
            .rev()
            .find(|(suffix, _)| name.ends_with(suffix.as_str()))
            .map_or(mesh.texture_params.leaf_through, |(_, share)| *share)
    }

    /// How much light passes through the leaves of materials whose name ends with `suffix`: a share
    /// of the base colour per linear RGB channel (0 for a net or a fence, none for the default).
    /// It holds for meshes loaded before and after, over what a file says. False for an empty suffix.
    pub fn set_leaf_material_profile(&mut self, suffix: &str, share: Option<[f32; 3]>) -> bool {
        if suffix.is_empty() {
            return false;
        }
        let share = share.map(|s| s.map(|c| if c.is_finite() { c.max(0.0) } else { 0.0 }));
        self.leaf_profiles.retain(|(s, _)| s != suffix);
        self.leaf_profiles.push((suffix.to_owned(), share));
        let handles: Vec<u64> = self.model_gpu_cache.keys().copied().collect();
        for handle in handles {
            self.write_leaf(handle, |name| name.ends_with(suffix), share);
        }
        true
    }

    /// The same for every mesh of one loaded model, over its materials' settings.
    pub fn set_model_leaf_transmission(&mut self, handle: u64, share: Option<[f32; 3]>) -> bool {
        if !self.model_gpu_cache.contains_key(&handle) {
            return false;
        }
        let share = share.map(|s| s.map(|c| if c.is_finite() { c.max(0.0) } else { 0.0 }));
        self.write_leaf(handle, |_| true, share);
        true
    }

    /// Put a leaf share into the uniform and the GPU record of a model's meshes that `chosen` names.
    fn write_leaf(&mut self, handle: u64, chosen: impl Fn(&str) -> bool, share: Option<[f32; 3]>) {
        let lanes = crate::models::MaterialTextureParams::leaf_lanes(share);
        let Some(Some(meshes)) = self.model_gpu_cache.get(&handle) else {
            return;
        };
        let offset = std::mem::offset_of!(super::SceneMaterialUniforms, uv_transforms);
        let mut records = Vec::new();
        for mesh in meshes {
            if !chosen(mesh.profile_name.as_deref().unwrap_or_default()) {
                continue;
            }
            for (k, lane) in lanes.iter().enumerate() {
                let at = offset + 16 * (4 + k) + 12;
                self.queue.write_buffer(
                    &mesh._material_uniform,
                    at as u64,
                    bytemuck::bytes_of(lane),
                );
            }
            records.push(mesh.material_id);
        }
        for id in records {
            if let Some(mut record) = self.material_system.indirection.material(id) {
                (
                    record.uv_transforms[4][3],
                    record.uv_transforms[5][3],
                    record.uv_transforms[6][3],
                ) = (lanes[0], lanes[1], lanes[2]);
                self.material_system.indirection.update_material(id, record);
            }
        }
    }
}
