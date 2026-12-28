//! What a node's shadow is drawn from beside its place, for the caches that hold it.

use super::*;

impl SceneNode {
    /// All that decides the node's depth in a shadow map apart from its world transform: which
    /// geometry is on the GPU for `level` (-1: the base geometry, as `active_lod`), and how its
    /// alpha cuts it. A cache drawn with other words is stale.
    ///
    /// Not in it: the texels of the base texture (`Renderer::shadow_cut` counts their changes),
    /// and what makes a node no caster at all (hidden, blended, ...), which takes it off the
    /// caster list. Facing is not either: the shadow pipelines cull no side.
    pub(crate) fn shadow_content(&self, level: i32) -> [u32; 13] {
        let serial = usize::try_from(level)
            .ok()
            .and_then(|level| self.lods.get(level))
            .map_or(self.geometry_serial, |lod| lod.geometry_serial);
        let mut words = [0; 13];
        words[0] = serial as u32;
        words[1] = (serial >> 32) as u32;
        if self.gpu_shadow_cutout_bg.is_some() {
            let material = &self.material;
            let uv = &material.texture_transforms[StandardMaterialTextureSlot::BaseColor.index()];
            words[2] = material.texture_idx;
            words[3] = material.alpha_cutoff.to_bits();
            words[4] = u32::from(material.alpha_coverage_mips);
            for (word, value) in words[5..].iter_mut().zip(uv.row_0.iter().chain(&uv.row_1)) {
                *word = value.to_bits();
            }
        }
        words
    }
}
