//! What a game sets on a node's material, a property at a time.

use super::*;

impl SceneGraph {
    pub fn set_material_color(&mut self, handle: f64, r: f32, g: f32, b: f32, a: f32) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.color = [r, g, b];
            node.material.opacity = a;
        }
    }

    pub fn set_material_pbr(&mut self, handle: f64, roughness: f32, metalness: f32) {
        self.set_watch.note(handle, late_attach::PBR);
        let mut changed_visible_transmission = false;
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.roughness == roughness && node.material.metalness == metalness {
                return;
            }
            changed_visible_transmission = node.visible
                && node.material.transmission.is_active()
                && node.material.metalness != metalness;
            node.material.roughness = roughness;
            node.material.metalness = metalness;
            // Factors live in the material uniform, which is only rebuilt
            // together with the bind group — without dirtying, factor
            // changes after the first render never applied.
            node.mat_dirty = true;
        }
        if changed_visible_transmission {
            // Metallic suppression changes transparent-GI transport and can
            // move the instance between the glass and opaque TLAS/SDF masks.
            self.tlas_version = self.tlas_version.wrapping_add(1);
        }
    }

    /// glTF MASK alpha cutoff for the node's material (0 = opaque).
    /// Routes the node through the scene shader's alpha-cutout path.
    pub fn set_material_alpha_cutoff(&mut self, handle: f64, cutoff: f32) {
        self.set_watch.note(handle, late_attach::ALPHA);
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.alpha_cutoff = cutoff;
            node.material.alpha_mode = if cutoff > 0.0 {
                MaterialAlphaMode::Mask
            } else {
                MaterialAlphaMode::Opaque
            };
            node.mat_dirty = true;
        }
    }

    pub fn set_material_gltf_alpha(
        &mut self,
        handle: f64,
        alpha_mode: MaterialAlphaMode,
        cutoff: f32,
        double_sided: bool,
    ) {
        self.set_watch
            .note(handle, late_attach::ALPHA | late_attach::DOUBLE_SIDED);
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.alpha_mode = alpha_mode;
            node.material.alpha_cutoff = cutoff;
            node.material.double_sided = double_sided;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_alpha_coverage_mips(&mut self, handle: f64, enabled: bool) {
        self.set_watch.note(handle, late_attach::COVERAGE_MIPS);
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.alpha_coverage_mips == enabled {
                return;
            }
            node.material.alpha_coverage_mips = enabled;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_transmission(&mut self, handle: f64, transmission: MaterialTransmission) {
        self.set_watch.note(handle, late_attach::TRANSMISSION);
        let mut changed_visible = false;
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.transmission == transmission {
                return;
            }
            node.material.transmission = transmission;
            node.mat_dirty = true;
            changed_visible = node.visible;
        }
        if changed_visible {
            // Transmission changes the TLAS instance mask/transport metadata
            // and whether this mesh belongs in the opaque SDF clipmap.
            self.tlas_version = self.tlas_version.wrapping_add(1);
        }
    }

    pub fn set_material_layered_pbr(&mut self, handle: f64, layered_pbr: MaterialLayeredPbr) {
        self.set_watch.note(handle, late_attach::LAYERED);
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.layered_pbr == layered_pbr {
                return;
            }
            node.material.layered_pbr = layered_pbr;
            node.mat_dirty = true;
        }
    }

    /// Q8: Set a water-like material on a scene node. The actual animated
    /// wave shader requires a dedicated WGSL pipeline pass (deferred).
    /// For now, this sets a translucent tinted material that approximates water.
    pub fn set_material_water(
        &mut self,
        handle: f64,
        _wave_amp: f32,
        _wave_speed: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) {
        self.set_watch.note(handle, late_attach::PBR);
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.color = [r, g, b];
            node.material.opacity = a;
            node.material.roughness = 0.1;
            node.material.metalness = 0.3;
        }
    }

    pub fn set_material_texture(&mut self, handle: f64, texture_idx: u32) {
        self.set_watch.note(handle, late_attach::BASE_COLOR_TEX);
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.texture_idx == texture_idx {
                return;
            }
            node.material.texture_idx = texture_idx;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_normal_texture(&mut self, handle: f64, texture_idx: u32) {
        self.set_watch.note(handle, late_attach::NORMAL_TEX);
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.normal_texture_idx = texture_idx;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_metallic_roughness_texture(&mut self, handle: f64, texture_idx: u32) {
        self.set_watch.note(handle, late_attach::METAL_ROUGH_TEX);
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.metallic_roughness_texture_idx = texture_idx;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_specular_glossiness_factor(
        &mut self,
        handle: f64,
        factor: Option<[f32; 4]>,
    ) {
        self.set_watch.note(handle, late_attach::SPEC_GLOSS);
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.specular_glossiness_factor == factor {
                return;
            }
            node.material.specular_glossiness_factor = factor;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_emissive_texture(&mut self, handle: f64, texture_idx: u32) {
        self.set_watch.note(handle, late_attach::EMISSIVE_TEX);
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.emissive_texture_idx = texture_idx;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_occlusion_texture(&mut self, handle: f64, texture_idx: u32) {
        self.set_watch.note(handle, late_attach::OCCLUSION_TEX);
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.occlusion_texture_idx = texture_idx;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_texture_transform(
        &mut self,
        handle: f64,
        slot: StandardMaterialTextureSlot,
        transform: MaterialTextureAffineTransform,
    ) {
        if let Some(node) = self.nodes.get_mut(handle) {
            let target = &mut node.material.texture_transforms[slot.index()];
            if *target == transform {
                return;
            }
            *target = transform;
            node.mat_dirty = true;
        }
    }

    /// A loaded model's standard-slot transforms, normal scale and occlusion strength.
    pub fn set_material_texture_params(
        &mut self,
        handle: f64,
        params: crate::models::MaterialTextureParams,
    ) {
        for (slot, transform) in params.transforms.into_iter().enumerate() {
            if let Some(slot) = StandardMaterialTextureSlot::from_u32(slot as u32) {
                self.set_material_texture_transform(handle, slot, transform);
            }
        }
        self.set_material_texture_strengths(
            handle,
            [params.normal_scale; 2],
            params.occlusion_strength,
        );
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.leaf_through != params.leaf_through {
                node.material.leaf_through = params.leaf_through;
                node.mat_dirty = true;
            }
        }
    }

    pub fn set_material_texture_strengths(
        &mut self,
        handle: f64,
        normal_scale: [f32; 2],
        occlusion_strength: f32,
    ) {
        if let Some(node) = self.nodes.get_mut(handle) {
            let finite_or = |value: f32, fallback: f32| {
                if value.is_finite() {
                    value
                } else {
                    fallback
                }
            };
            let normal_scale = [
                finite_or(normal_scale[0], 1.0),
                finite_or(normal_scale[1], 1.0),
            ];
            let occlusion_strength = finite_or(occlusion_strength, 1.0).max(0.0);
            if node.material.normal_scale == normal_scale
                && node.material.occlusion_strength == occlusion_strength
            {
                return;
            }
            node.material.normal_scale = normal_scale;
            node.material.occlusion_strength = occlusion_strength;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_emissive_factor(&mut self, handle: f64, r: f32, g: f32, b: f32) {
        self.set_watch.note(handle, late_attach::EMISSIVE);
        if let Some(node) = self.nodes.get_mut(handle) {
            let emissive = [r, g, b];
            if node.material.emissive == emissive {
                return;
            }
            node.material.emissive = emissive;
            node.mat_dirty = true;
        }
    }
}
