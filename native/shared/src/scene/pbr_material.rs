//! A scene node's material: factors, texture slots, and the glTF extensions it carries.

use crate::models::{
    MaterialAlphaMode, MaterialLayeredPbr, MaterialTextureAffineTransform, MaterialTransmission,
    StandardMaterialTextureSlot,
};

#[derive(Clone, Debug)]
pub struct PbrMaterial {
    pub color: [f32; 3],
    pub roughness: f32,
    pub metalness: f32,
    pub opacity: f32,
    pub emissive: [f32; 3],
    pub double_sided: bool,
    pub alpha_mode: MaterialAlphaMode,
    pub transmission: MaterialTransmission,
    pub layered_pbr: MaterialLayeredPbr,
    /// glTF MASK alpha cutoff. 0.0 = OPAQUE. Non-zero routes the node
    /// through the scene shader's alpha-cutout path (discard below the
    /// cutoff, two-sided foliage shading, wind sway).
    pub alpha_cutoff: f32,
    /// Lower base-color mips store MASK survival coverage rather than raw
    /// opacity. The shader uses this only during minification.
    pub alpha_coverage_mips: bool,
    pub texture_idx: u32,
    /// Normal-map texture. 0 means "no normal map" — scene shader falls
    /// back to the geometric normal. Stored as a texture index rather
    /// than bind group so the renderer can build per-material bind
    /// groups lazily without SceneGraph holding GPU references.
    pub normal_texture_idx: u32,
    pub metallic_roughness_texture_idx: u32,
    /// Some means the texture in `metallic_roughness_texture_idx` uses the
    /// KHR specular-glossiness RGBA encoding rather than glTF metal-rough GB.
    pub specular_glossiness_factor: Option<[f32; 4]>,
    pub emissive_texture_idx: u32,
    pub occlusion_texture_idx: u32,
    /// Independent affine UV transforms for base-color, normal,
    /// metallic-roughness, emissive, and occlusion textures, in that order.
    pub texture_transforms: [MaterialTextureAffineTransform; StandardMaterialTextureSlot::COUNT],
    /// Tangent-space normal intensity, matching Three.js `normalScale`.
    pub normal_scale: [f32; 2],
    /// Strength mixed onto the sampled occlusion channel.
    pub occlusion_strength: f32,
    /// A leaf's diffuse transmission share (`MaterialTextureParams::leaf_through`).
    pub leaf_through: Option<[f32; 3]>,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0],
            roughness: 0.8,
            metalness: 0.0,
            opacity: 1.0,
            emissive: [0.0, 0.0, 0.0],
            double_sided: false,
            alpha_mode: MaterialAlphaMode::Opaque,
            transmission: MaterialTransmission::default(),
            layered_pbr: MaterialLayeredPbr::default(),
            alpha_cutoff: 0.0,
            alpha_coverage_mips: false,
            texture_idx: 0,
            normal_texture_idx: 0,
            metallic_roughness_texture_idx: 0,
            specular_glossiness_factor: None,
            emissive_texture_idx: 0,
            occlusion_texture_idx: 0,
            texture_transforms: [MaterialTextureAffineTransform::default();
                StandardMaterialTextureSlot::COUNT],
            normal_scale: [1.0, 1.0],
            occlusion_strength: 1.0,
            leaf_through: None,
        }
    }
}

impl PbrMaterial {
    /// Whether the material shows one of the texture slots in `slots`.
    pub(crate) fn shows_any_texture(&self, slots: &[u32]) -> bool {
        [
            self.texture_idx,
            self.normal_texture_idx,
            self.metallic_roughness_texture_idx,
            self.emissive_texture_idx,
            self.occlusion_texture_idx,
        ]
        .iter()
        .any(|slot| *slot != 0 && slots.contains(slot))
    }

    /// True only when the dielectric transmission lobe retains non-zero
    /// energy after metallic suppression. Camera refraction still keeps an
    /// authored all-metal material in its established material bucket, but GI
    /// must treat it as opaque so an opaque-only continuation cannot skip it.
    pub(crate) fn has_gi_transmission(&self) -> bool {
        if !self.transmission.is_active() {
            return false;
        }
        let dielectric_weight = 1.0 - self.metalness.clamp(0.0, 1.0);
        dielectric_weight.is_finite() && dielectric_weight > 0.0
    }
}
