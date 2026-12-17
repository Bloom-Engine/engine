//! A game's word that a model's streamed textures are needed soon (`raiseModelTextures`): the next
//! shot is a close one, and the camera that would ask for them isn't there yet.
//!
//! A raise holds from the call until it is released, shown or not, and goes ahead of everything the
//! screen asks for. It stays within the streaming budget: it makes room as any raise does
//! (texture_streaming_plan.rs), and takes the sharpest levels that fit.

use super::texture_streaming::{ceiling_level, StreamedTexture};
use super::Renderer;
use std::collections::HashMap;

struct Raise {
    slots: Vec<u32>,
    /// The larger side asked for, in texels; 0: the textures' own.
    dim: u32,
}

/// The raises in force, by the model's handle.
#[derive(Default)]
pub(super) struct Raises {
    models: HashMap<u64, Raise>,
    /// The last tick had nothing left to do, so what is short stays short.
    settled: bool,
    short_said: bool,
}

impl Raises {
    /// Note on each texture the sharpest level any raise asks of it.
    pub(super) fn ask(&self, entries: &mut HashMap<u32, StreamedTexture>) {
        for entry in entries.values_mut() {
            entry.asked = None;
        }
        for raise in self.models.values() {
            for slot in &raise.slots {
                if let Some(entry) = entries.get_mut(slot) {
                    let level = ceiling_level(entry.full_dim, raise.dim).min(entry.floor_level);
                    entry.asked = Some(entry.asked.map_or(level, |other| other.min(level)));
                }
            }
        }
    }

    pub(super) fn settle(&mut self, settled: bool, entries: &HashMap<u32, StreamedTexture>) {
        self.settled = settled;
        let short = |entry: &StreamedTexture| entry.asked.is_some_and(|l| l < entry.resident_level);
        if settled && !self.short_said && entries.values().any(short) {
            self.short_said = true;
            crate::ffi::log_error(
                "bloom: raiseModelTextures: the textures asked for don't all fit in the \
                 setTextureStreaming budget at the size asked for; they have the sharpest that does",
            );
        }
    }
}

/// The textures of a model that can stream: the five plain maps of each mesh. Those of the layered
/// materials and of transmission are always whole.
/// (`pub`: `define_core_ffi` expands a call to it in the platform crates.)
pub fn streamed_slots_of(model: &crate::models::ModelData) -> Vec<u32> {
    let mut slots: Vec<u32> = (model.meshes.iter())
        .flat_map(|mesh| {
            [
                mesh.texture_idx,
                mesh.normal_texture_idx,
                mesh.metallic_roughness_texture_idx,
                mesh.emissive_texture_idx,
                mesh.occlusion_texture_idx,
            ]
        })
        .flatten()
        .filter(|&slot| slot != 0)
        .collect();
    slots.sort_unstable();
    slots.dedup();
    slots
}

impl Renderer {
    /// Keep the streamed textures in `slots` at up to `dim` texels a side (0: their own size) from now
    /// on, for the model `handle`. Asked again for the same model, the new size counts.
    pub fn raise_model_textures(&mut self, handle: u64, slots: Vec<u32>, dim: u32) {
        let ceiling = self.texture_streaming.ceiling_dim;
        let dim = match (dim, ceiling) {
            (0, _) => ceiling,
            (_, 0) => dim,
            _ => dim.min(ceiling),
        };
        let raises = &mut self.texture_streaming.raises;
        raises.settled = false;
        raises.models.insert(handle, Raise { slots, dim });
    }

    /// Whether the textures raised for the model are in place, or as sharp as the budget allows. True
    /// for a model with no raise, and where nothing is streamed.
    pub fn model_textures_ready(&self, handle: u64) -> bool {
        let streaming = &self.texture_streaming;
        let Some(raise) = streaming.raises.models.get(&handle) else {
            return true;
        };
        let there = |slot: &u32| {
            streaming.entries.get(slot).is_none_or(|entry| {
                entry.resident_level
                    <= ceiling_level(entry.full_dim, raise.dim).min(entry.floor_level)
            })
        };
        streaming.raises.settled || raise.slots.iter().all(there)
    }

    /// The raise ends: from here on the model's textures follow the screen again.
    pub fn release_model_textures(&mut self, handle: u64) {
        self.texture_streaming.raises.models.remove(&handle);
    }
}
