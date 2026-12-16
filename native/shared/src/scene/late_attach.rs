//! An attach of a model mesh done late: the model was still loading when the game
//! asked for it (`models_async`). What the game set on the node in between is
//! kept over what the attach sets, as if the attach had been done when asked.

use super::*;
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::Weak;

// What `attach_model_mesh` sets on a node that the game may also set itself.
pub(super) const CAST_SHADOW: u16 = 1 << 0;
pub(super) const PBR: u16 = 1 << 1;
pub(super) const ALPHA: u16 = 1 << 2;
pub(super) const DOUBLE_SIDED: u16 = 1 << 3;
pub(super) const COVERAGE_MIPS: u16 = 1 << 4;
pub(super) const TRANSMISSION: u16 = 1 << 5;
pub(super) const LAYERED: u16 = 1 << 6;
pub(super) const BASE_COLOR_TEX: u16 = 1 << 7;
pub(super) const NORMAL_TEX: u16 = 1 << 8;
pub(super) const METAL_ROUGH_TEX: u16 = 1 << 9;
pub(super) const SPEC_GLOSS: u16 = 1 << 10;
pub(super) const EMISSIVE_TEX: u16 = 1 << 11;
pub(super) const OCCLUSION_TEX: u16 = 1 << 12;
pub(super) const EMISSIVE: u16 = 1 << 13;

/// The waiting attaches' records of what was set, by node. A record is held by
/// its attach; one that is gone is dropped here when the node is next touched.
#[derive(Default)]
pub(super) struct SetWatch {
    nodes: HashMap<u64, Vec<Weak<AtomicU16>>>,
}

impl SetWatch {
    /// `node` had `what` set, to whatever value (the value it had counts too).
    #[inline]
    pub(super) fn note(&mut self, node: f64, what: u16) {
        if !self.nodes.is_empty() {
            self.note_watched(node, what);
        }
    }

    #[cold]
    fn note_watched(&mut self, node: f64, what: u16) {
        let Some(records) = self.nodes.get_mut(&node.to_bits()) else {
            return;
        };
        records.retain(|record| match record.upgrade() {
            Some(record) => {
                record.fetch_or(what, Ordering::Relaxed);
                true
            }
            None => false,
        });
        if records.is_empty() {
            self.nodes.remove(&node.to_bits());
        }
    }
}

impl SceneGraph {
    /// Record what is set on `node` from now on, for as long as the record is held.
    pub(crate) fn watch_sets(&mut self, node: f64) -> Arc<AtomicU16> {
        let record = Arc::new(AtomicU16::new(0));
        let records = self.set_watch.nodes.entry(node.to_bits()).or_default();
        records.retain(|r| r.strong_count() > 0);
        records.push(Arc::downgrade(&record));
        record
    }

    /// No attach waits: the records left are of none.
    pub(crate) fn no_attach_waits(&mut self) {
        self.set_watch.nodes.clear();
    }

    /// [`attach_model_mesh`](Self::attach_model_mesh), with what the game set
    /// since asking (`set`, from [`watch_sets`](Self::watch_sets)) kept.
    pub(crate) fn attach_model_mesh_late(
        &mut self,
        node: f64,
        mesh: Arc<MeshData>,
        source_transform: [[f32; 4]; 4],
        source_cast_shadow: bool,
        set: u16,
    ) {
        let Some((was, cast_shadow)) = self
            .nodes
            .get(node)
            .map(|n| (n.material.clone(), n.cast_shadow))
        else {
            return;
        };
        // the setters below are the engine's, not the game's
        let watch = std::mem::take(&mut self.set_watch);
        self.attach_model_mesh(node, mesh, source_transform, source_cast_shadow);
        let kept = |what: u16| set & what != 0;
        if kept(CAST_SHADOW) {
            self.set_cast_shadow(node, cast_shadow);
        }
        if kept(PBR) {
            self.set_material_pbr(node, was.roughness, was.metalness);
        }
        if kept(ALPHA | DOUBLE_SIDED) {
            let now = &self.nodes.get(node).unwrap().material;
            let (mode, cutoff) = match kept(ALPHA) {
                true => (was.alpha_mode, was.alpha_cutoff),
                false => (now.alpha_mode, now.alpha_cutoff),
            };
            let double_sided = match kept(DOUBLE_SIDED) {
                true => was.double_sided,
                false => now.double_sided,
            };
            self.set_material_gltf_alpha(node, mode, cutoff, double_sided);
        }
        if kept(COVERAGE_MIPS) {
            self.set_material_alpha_coverage_mips(node, was.alpha_coverage_mips);
        }
        if kept(TRANSMISSION) {
            self.set_material_transmission(node, was.transmission);
        }
        if kept(LAYERED) {
            self.set_material_layered_pbr(node, was.layered_pbr);
        }
        if kept(BASE_COLOR_TEX) {
            self.set_material_texture(node, was.texture_idx);
        }
        if kept(NORMAL_TEX) {
            self.set_material_normal_texture(node, was.normal_texture_idx);
        }
        if kept(METAL_ROUGH_TEX) {
            self.set_material_metallic_roughness_texture(node, was.metallic_roughness_texture_idx);
        }
        if kept(SPEC_GLOSS) {
            self.set_material_specular_glossiness_factor(node, was.specular_glossiness_factor);
        }
        if kept(EMISSIVE_TEX) {
            self.set_material_emissive_texture(node, was.emissive_texture_idx);
        }
        if kept(OCCLUSION_TEX) {
            self.set_material_occlusion_texture(node, was.occlusion_texture_idx);
        }
        if kept(EMISSIVE) {
            let [r, g, b] = was.emissive;
            self.set_material_emissive_factor(node, r, g, b);
        }
        self.set_watch = watch;
    }
}
