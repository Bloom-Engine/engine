//! What virtual geometry's material buckets read from the tables: the slot a
//! shader resolves a texture or sampler id to, and what tier A's global
//! binding array would hold at a slot. Mirrors `bloom_texture_slot`,
//! `bloom_sampler_slot` (material_indirection.wgsl) and
//! `rebuild_global_bind_group`, so a bucket binds exactly what the binding
//! array binds for the same pixel.

use super::{MaterialIndirection, ResidencySlot, ID_GENERATION_MASK, ID_SLOT_BITS, ID_SLOT_MASK};
use crate::gpu;

/// The generation the resource-generation table holds for a slot (written by
/// `flush_resource_generations`): a live slot's own, a free slot's next one.
fn table_generation<T>(slots: &[ResidencySlot<T>], slot: usize) -> u32 {
    slots.get(slot - 1).map_or(0, |entry| {
        if entry.live {
            entry.generation
        } else {
            (entry.generation + 1) & ID_GENERATION_MASK
        }
    })
}

impl MaterialIndirection {
    pub(crate) fn binding_generation(&self) -> u64 {
        self.binding_generation
    }

    pub(crate) fn resource_generation_buffer(&self) -> &gpu::Buffer {
        &self.resource_generations
    }

    /// The slot `bloom_texture_slot` returns for a raw texture id: 0 for the
    /// fallback, an out-of-range slot or a stale generation.
    pub(crate) fn resolved_texture_slot(&self, raw: u32) -> u32 {
        let slot = (raw & ID_SLOT_MASK) as usize;
        if slot == 0 || slot >= self.resource_generation_capacity {
            return 0;
        }
        if table_generation(self.textures.slots(), slot) != raw >> ID_SLOT_BITS {
            return 0;
        }
        slot as u32
    }

    /// The slot `bloom_sampler_slot` returns for a raw sampler id.
    pub(crate) fn resolved_sampler_slot(&self, raw: u32) -> u32 {
        let slot = (raw & ID_SLOT_MASK) as usize;
        if slot == 0 || slot >= self.resource_generation_capacity {
            return 0;
        }
        if table_generation(self.samplers.slots(), slot) != raw >> ID_SLOT_BITS {
            return 0;
        }
        slot as u32
    }

    /// The view tier A's binding array holds at a texture slot: the live
    /// global 2D texture there, else the fallback. None before the
    /// fallbacks exist.
    pub(crate) fn texture_view_at(&self, slot: u32) -> Option<&gpu::TextureView> {
        let resident = (slot as usize)
            .checked_sub(1)
            .and_then(|index| self.textures.slots().get(index))
            .filter(|entry| entry.live)
            .and_then(|entry| entry.value.as_ref())
            .filter(|texture| texture.global_2d)
            .map(|texture| &texture.view);
        resident.or(self.fallback_texture.as_ref())
    }

    /// The sampler tier A's binding array holds at a sampler slot.
    pub(crate) fn sampler_at(&self, slot: u32) -> Option<&gpu::Sampler> {
        let resident = (slot as usize)
            .checked_sub(1)
            .and_then(|index| self.samplers.slots().get(index))
            .filter(|entry| entry.live)
            .and_then(|entry| entry.value.as_ref())
            .map(|sampler| &sampler.sampler);
        resident.or(self.fallback_sampler.as_ref())
    }
}
