//! Per-material temporal-reactive coverage (docs/temporal-reactive-coverage.md).
//!
//! A blended material marks every pixel it covers as reactive, by its alpha, and
//! TAA/TSR then takes at least that share of the current frame. That is right for
//! glass in front of moving things, and wrong for a thin shell that sits on a
//! surface and moves with it (an eye occlusion or tear film over the eye): its
//! colour does not change from frame to frame, the opaque velocity under it is its
//! own, and dropping history there only brings back the render-pixel stair of the
//! edges under it. The game says which materials those are.
//!
//! Imported glTF materials are chosen by name suffix and get a scale on their
//! coverage; it is kept in the padding lane of the material uniform's emissive
//! transform row (`REACTIVE_CUT_ROW`), as the cut `1 - scale`, so the default 0
//! is the old coverage exactly. Only the reactive sorted-blend shader reads it.
//! Custom compiled materials with an authored `fs_reactive` are turned off or on
//! by handle.

use super::*;

/// The `uv_transforms` row whose `w` holds the reactive cut (the emissive
/// texture's second transform row; its `w` was unused padding).
pub(super) const REACTIVE_CUT_ROW: usize = 7;

/// Suffix rules: (suffix, cut). The longest matching suffix decides.
#[derive(Default)]
pub(super) struct ReactiveProfiles(Vec<(String, f32)>);

impl ReactiveProfiles {
    /// The cut (`1 - scale`) for a material name; 0 (full coverage) when no
    /// suffix matches.
    pub(super) fn cut(&self, name: &str) -> f32 {
        self.0
            .iter()
            .filter(|(suffix, _)| name.ends_with(suffix.as_str()))
            .max_by_key(|(suffix, _)| suffix.len())
            .map_or(0.0, |(_, cut)| *cut)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Write a mesh's cut into its material uniform.
    pub(super) fn write(&self, queue: &gpu::Queue, uniform: &gpu::Buffer, name: &str) {
        let cut = self.cut(name);
        let offset =
            std::mem::offset_of!(SceneMaterialUniforms, uv_transforms) + 16 * REACTIVE_CUT_ROW + 12;
        queue.write_buffer(uniform, offset as u64, bytemuck::bytes_of(&cut));
    }
}

impl Renderer {
    /// Scale the temporal-reactive coverage of imported glTF materials whose name
    /// ends with `suffix` (case-sensitive): `scale` 1 is the default (coverage =
    /// alpha), 0 writes none, between scales it. It holds for models loaded
    /// before and after. False for an empty suffix or a scale outside [0, 1].
    ///
    /// Applies to ordinary sorted BLEND draws. Weighted OIT (one resolved mask),
    /// physical transmission, layered PBR and strand-lit hair keep their own
    /// coverage.
    pub fn set_material_reactive_profile(&mut self, suffix: &str, scale: f32) -> bool {
        if suffix.is_empty() || !(0.0..=1.0).contains(&scale) {
            return false;
        }
        let profiles = &mut self.reactive_profiles.0;
        profiles.retain(|(s, _)| s != suffix);
        if scale < 1.0 {
            profiles.push((suffix.to_owned(), 1.0 - scale));
        }
        for mesh in self.model_gpu_cache.values().flatten().flatten() {
            if let Some(name) = mesh
                .material_name
                .as_deref()
                .filter(|n| n.ends_with(suffix))
            {
                self.reactive_profiles
                    .write(&self.queue, &mesh._material_uniform, name);
            }
        }
        true
    }

    /// The reactive cut a mesh of this material name gets (`1 - scale`).
    pub fn material_reactive_cut(&self, name: &str) -> f32 {
        self.reactive_profiles.cut(name)
    }

    /// Whether a custom compiled material writes its authored `fs_reactive`
    /// coverage: `mode` 0 turns it off (the material then draws as one without
    /// `fs_reactive`, and alone it no longer makes TAA allocate the mask), 1 is
    /// the default. False for an unknown handle or another mode.
    pub fn set_material_reactive(&mut self, material: u32, mode: u32) -> bool {
        if mode > 1 {
            return false;
        }
        let Some(Some(pipeline)) = (material as usize)
            .checked_sub(1)
            .and_then(|index| self.material_system.pipelines.get_mut(index))
        else {
            return false;
        };
        pipeline.set_reactive_muted(mode == 0);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_longest_suffix_decides_and_no_rule_is_full_coverage() {
        let profiles = ReactiveProfiles(vec![("_wet".into(), 1.0), ("eye_wet".into(), 0.25)]);
        assert_eq!(profiles.cut("head"), 0.0);
        assert_eq!(profiles.cut("lid_wet"), 1.0);
        assert_eq!(profiles.cut("left_eye_wet"), 0.25);
    }

    #[test]
    fn the_reactive_shader_reads_the_lane_the_profile_writes() {
        let source = temporal_reactive::scene_transparent_reactive_shader_source("");
        assert!(source.contains(&format!("material.uv_transforms[{REACTIVE_CUT_ROW}].w")));
        // The lane is padding the opaque and ordinary blended shading never read.
        assert!(!SCENE_SHADER.contains(&format!("uv_transforms[{REACTIVE_CUT_ROW}].w")));
        let defaults = SceneMaterialUniforms::new(
            0.0,
            1.0,
            [0.0; 3],
            false,
            None,
            0.0,
            false,
            Default::default(),
            [1.0; 2],
            1.0,
            None,
        );
        assert_eq!(defaults.uv_transforms[REACTIVE_CUT_ROW][3], 0.0);
    }
}
