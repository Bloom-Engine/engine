//! A game's own 2D textures in a custom material's five slots (`base_color_tex` to `occ_tex`,
//! bindings 0, 2, 4, 6 and 8 of the material group). A slot without one has the engine's white.

use super::{MaterialHandle, MaterialSystem};
use crate::gpu;

/// Base colour, normal, metallic-roughness, emissive, occlusion.
const SLOTS: usize = 5;

struct Bound {
    /// The renderer's index of the texture, to find it again when that changes.
    texture: u32,
    view: gpu::TextureView,
}

/// What each material has bound, by `MaterialHandle - 1`.
#[derive(Default)]
pub(super) struct MaterialTextures {
    links: Vec<[Option<Bound>; SLOTS]>,
}

impl MaterialTextures {
    pub(super) fn any(&self, idx: usize) -> bool {
        self.links
            .get(idx)
            .is_some_and(|slots| slots.iter().any(Option::is_some))
    }

    /// The view of each slot for the material's bind group.
    pub(super) fn views<'a>(
        &'a self,
        idx: usize,
        white: &'a gpu::TextureView,
    ) -> [&'a gpu::TextureView; SLOTS] {
        let slots = self.links.get(idx);
        std::array::from_fn(|slot| match slots.map(|slots| &slots[slot]) {
            Some(Some(bound)) => &bound.view,
            _ => white,
        })
    }
}

impl MaterialSystem {
    /// Bind a texture (the renderer's index and a view of it) to a slot, or white again with
    /// `None`. False for an unknown material or slot.
    pub(in crate::renderer) fn set_material_texture(
        &mut self,
        device: &gpu::Device,
        material: MaterialHandle,
        slot: u32,
        texture: Option<(u32, gpu::TextureView)>,
        probe_view: &gpu::TextureView,
    ) -> bool {
        let idx = (material as usize).wrapping_sub(1);
        let slot = slot as usize;
        if slot >= SLOTS || !self.pipelines.get(idx).is_some_and(Option::is_some) {
            return false;
        }
        if texture.is_none() && !self.material_textures.any(idx) {
            return true;
        }
        let links = &mut self.material_textures.links;
        if links.len() <= idx {
            links.resize_with(idx + 1, Default::default);
        }
        links[idx][slot] = texture.map(|(texture, view)| Bound { texture, view });
        self.rebuild_per_material_bg(device, idx, probe_view);
        true
    }

    /// The materials and slots that have `texture` bound.
    pub(in crate::renderer) fn material_texture_links(&self, texture: u32) -> Vec<(u32, u32)> {
        let mut found = Vec::new();
        for (idx, slots) in self.material_textures.links.iter().enumerate() {
            for (slot, bound) in slots.iter().enumerate() {
                if matches!(bound, Some(bound) if bound.texture == texture) {
                    found.push((idx as u32 + 1, slot as u32));
                }
            }
        }
        found
    }
}
