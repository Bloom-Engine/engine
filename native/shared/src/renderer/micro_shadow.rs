//! Micro-shadowing: a material's ambient-occlusion map also occludes direct light.
//!
//! The glTF occlusion map dims only indirect light. A crease that is dark in the AO
//! map (the inside of a mouth, a nostril, an ear fold, a cloth fold) is then still
//! lit by the full sun. Micro-shadowing treats the AO value as the opening of a
//! visibility cone around the normal and darkens direct light that comes in from
//! outside it (Chan 2018, "Material Advances in Call of Duty: WWII", the form used
//! by Filament): aperture = 1 / sqrt(1 - ao), shadow = saturate(N.L * aperture)^2.
//! Open surfaces (ao 1) are unchanged; a dark crease keeps only light from straight
//! above it. The shader side is `shaders/common/micro_shadow.wgsl`.
//!
//! The strength (0..1, mixing the term in) is per material: imported glTF materials
//! by name suffix, as the other suffix APIs, and a global default for every other
//! material. It sits in the material uniform's `micro_shadow` lane (x = strength,
//! y = 1 when a rule set it) and the global default in the lighting uniform's
//! `spot_light_count.z`. Strength 0 everywhere, the default, is the old picture
//! exactly: the shader returns 1 without evaluating the term.

use super::*;

/// Suffix rules: (suffix, strength). The longest matching suffix decides.
#[derive(Default)]
pub(super) struct MicroShadowRules {
    rules: Vec<(String, f32)>,
    /// Strength of every material no rule names.
    pub(super) default: f32,
}

impl MicroShadowRules {
    /// The rule's strength for a material name, if a rule names it.
    pub(super) fn rule(&self, name: &str) -> Option<f32> {
        self.rules
            .iter()
            .filter(|(suffix, _)| name.ends_with(suffix.as_str()))
            .max_by_key(|(suffix, _)| suffix.len())
            .map(|(_, strength)| *strength)
    }

    /// The material lane for a material name: x the strength, y 1 when a rule set it.
    pub(super) fn lane(&self, name: Option<&str>) -> [f32; 4] {
        match name.and_then(|n| self.rule(n)) {
            Some(strength) => [strength, 1.0, 0.0, 0.0],
            None => [0.0; 4],
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Write a mesh's lane into its material uniform.
    pub(super) fn write(&self, queue: &gpu::Queue, uniform: &gpu::Buffer, name: Option<&str>) {
        let lane = self.lane(name);
        let offset = std::mem::offset_of!(SceneMaterialUniforms, micro_shadow);
        queue.write_buffer(uniform, offset as u64, bytemuck::bytes_of(&lane));
    }
}

impl Renderer {
    /// Micro-shadowing strength of imported glTF materials whose name ends with
    /// `suffix` (case-sensitive; the longest matching suffix wins), for models
    /// loaded before and after, skinned included: their AO map also occludes the
    /// sun and local lights, by `strength` (0 none, 1 full). A rule overrides the
    /// global default (`set_micro_shadow_default`), so 0 also exempts a material
    /// from it. A negative `strength` removes the rule. False for an empty suffix
    /// or a strength above 1 or not finite.
    pub fn set_material_micro_shadow(&mut self, suffix: &str, strength: f32) -> bool {
        if suffix.is_empty() || !strength.is_finite() || strength > 1.0 {
            return false;
        }
        let rules = &mut self.micro_shadow.rules;
        rules.retain(|(s, _)| s != suffix);
        if strength >= 0.0 {
            rules.push((suffix.to_owned(), strength));
        }
        let rules = &self.micro_shadow;
        let mut records = Vec::new();
        for mesh in self.model_gpu_cache.values().flatten().flatten() {
            let Some(name) = mesh
                .material_name
                .as_deref()
                .filter(|n| n.ends_with(suffix))
            else {
                continue;
            };
            rules.write(&self.queue, &mesh._material_uniform, Some(name));
            records.push((mesh.material_id, rules.lane(Some(name))));
        }
        for (id, lane) in records {
            if let Some(mut record) = self.material_system.indirection.material(id) {
                record.micro_shadow = lane;
                self.material_system.indirection.update_material(id, record);
            }
        }
        true
    }

    /// The micro-shadowing strength of every material that no
    /// `set_material_micro_shadow` rule names (scene nodes, procedural meshes,
    /// imported materials without a rule, virtual geometry). 0, the default, is
    /// off. False for a strength outside [0, 1].
    pub fn set_micro_shadow_default(&mut self, strength: f32) -> bool {
        if !(0.0..=1.0).contains(&strength) {
            return false;
        }
        self.micro_shadow.default = strength;
        self.lighting_uniforms.spot_light_count[2] = strength;
        true
    }

    /// The micro-shadowing strength a material of this name gets.
    pub fn material_micro_shadow(&self, name: &str) -> f32 {
        self.micro_shadow
            .rule(name)
            .unwrap_or(self.micro_shadow.default)
    }
}

#[cfg(test)]
mod tests {
    use super::MicroShadowRules;

    #[test]
    fn longest_suffix_wins_and_unnamed_take_the_default() {
        let mut rules = MicroShadowRules::default();
        rules.rules.push(("_cloth".into(), 0.5));
        rules.rules.push(("_wool_cloth".into(), 1.0));
        assert_eq!(rules.lane(Some("a_wool_cloth")), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(rules.lane(Some("a_cloth")), [0.5, 1.0, 0.0, 0.0]);
        assert_eq!(rules.lane(Some("skin")), [0.0; 4]);
        assert_eq!(rules.lane(None), [0.0; 4]);
    }
}
