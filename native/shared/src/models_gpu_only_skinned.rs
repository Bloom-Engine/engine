//! Skinned and morphed models whose geometry lives on the GPU alone
//! (`setModelSkinnedCpuGeometry(false)`).
//!
//! A figure's vertices are on the CPU twice: the model's compact store (some 80 bytes a skinned
//! vertex, and its indices) and, once it is drawn, the renderer's whole copy (96 bytes a vertex, and
//! the indices again); a morphed mesh's deltas are there too, 24 bytes each. After the load only the
//! GPU works on them: the vertex shader or the pre-skin poses, a compute pass morphs. What else was
//! read is worked out once here: the boxes per joint, a hair mesh's ribbons, a skin profile's
//! weights, the texture density (`GpuOnlyGeometry`, renderer/figure_geometry.rs). The ray scene copies
//! the bind pose from the mesh's buffers.
//!
//! Centres of rotation stay (13 bytes a vertex, meshes that have them), and so does a second set of
//! texture coordinates (8 bytes a vertex). A mesh keeps all of its copy where
//! - the device has no compute, or `BLOOM_MORPH_CPU` is set, and the mesh is morphed: the CPU morphs it;
//! - it belongs only to skin levels left out by `set_skin_lod_first`: it has no buffers.
//!
//! `BLOOM_MEM_STATS` says how much of the models' CPU geometry belongs to such figures.

use super::{MeshData, ModelData, PreparedRigid, SkinLodPlacement};
use crate::renderer::Renderer;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;

static KEPT: AtomicBool = AtomicBool::new(true);

/// Whether models loaded from now on keep their skinned and morphed geometry on the CPU (the default).
pub fn set_skinned_cpu_geometry_kept(kept: bool) {
    KEPT.store(kept, Relaxed);
}

/// Whether models loaded now keep their skinned and morphed geometry on the CPU.
pub fn skinned_cpu_geometry_kept() -> bool {
    KEPT.load(Relaxed)
}

impl MeshData {
    /// Whether `setModelSkinnedCpuGeometry(false)` takes the mesh's CPU geometry, as part of a model
    /// that is a `figure` or not (`ModelData::is_figure`).
    pub(crate) fn skinned_releasable(&self, figure: bool) -> bool {
        !KEPT.load(Relaxed) && self.can_move(figure)
    }

    fn can_move(&self, figure: bool) -> bool {
        self.gpu_only().is_none()
            && !self.vertices.is_empty()
            && !self.indices.is_empty()
            // (a model without a skin is never morphed: its deltas are dead weight)
            && (figure || (self.morph.is_some() && self.vertices.cor.is_none()))
    }

    /// Whether `prepared`, made of this mesh a while ago, may still take its place.
    pub(crate) fn takes(&self, prepared: &PreparedRigid, renderer: &Renderer) -> bool {
        if !prepared.skinned_switch {
            return self.releasable();
        }
        let figure = prepared.figure.is_some();
        self.skinned_releasable(figure) && self.morphs_without_cpu(figure, renderer)
    }

    fn morphs_without_cpu(&self, figure: bool, renderer: &Renderer) -> bool {
        let fine = !figure || self.morph.is_none() || renderer.morphs_on_gpu();
        if !fine {
            super::gpu_only::say_once(
                "bloom: morphed meshes keep their CPU geometry in spite of \
                 setModelSkinnedCpuGeometry(false): morphs run on the CPU here",
            );
        }
        fine
    }

    /// The CPU half of the release, for a mesh of a `figure` or a morphed mesh of another model.
    pub(crate) fn prepare_skinned(&self, figure: bool) -> PreparedRigid {
        let mut prepared = self.prepare(figure);
        prepared.skinned_switch = true;
        prepared
    }
}

impl ModelData {
    /// Whether the renderer draws the model as a skinned one (`cache_model_data`).
    pub(crate) fn is_figure(&self) -> bool {
        !self.skin_lod.thresholds.is_empty() || self.meshes.iter().any(|m| m.vertices.any_skin())
    }

    /// Whether every placement of `mesh` is in a skin level finer than `first`, the first uploaded.
    pub(crate) fn left_out(&self, mesh: &Arc<MeshData>, first: u32) -> bool {
        let first = (first as usize).min(self.skin_lod.thresholds.len());
        first > 0
            && self
                .meshes
                .iter()
                .zip(&self.skin_lod.placements)
                .filter(|(placed, _)| Arc::ptr_eq(placed, mesh))
                .all(|(_, placement)| {
                    matches!(placement, SkinLodPlacement::Only(level) if *level < first)
                })
    }

    /// With `setModelSkinnedCpuGeometry(false)`, move the geometry of a model whose import is
    /// complete to the GPU.
    pub(crate) fn release_skinned(&mut self, renderer: &Renderer) {
        if !skinned_cpu_geometry_kept() {
            self.move_skinned_to_gpu(renderer);
        }
    }

    /// The same whatever the switch says.
    pub(crate) fn move_skinned_to_gpu(&mut self, renderer: &Renderer) {
        let figure = self.is_figure();
        let first = renderer.skin_lod_first();
        let mut seen = HashSet::new();
        // in the order `map_meshes` goes through them
        let left_out: Vec<bool> = self
            .meshes
            .iter()
            .filter(|mesh| seen.insert(Arc::as_ptr(mesh)))
            .map(|mesh| self.left_out(mesh, first))
            .collect();
        let mut left_out = left_out.into_iter();
        self.map_meshes(|mesh| {
            let left_out = left_out.next().unwrap_or(false);
            if !left_out && mesh.can_move(figure) && mesh.morphs_without_cpu(figure, renderer) {
                let prepared = mesh.prepare_skinned(figure);
                mesh.upload_prepared(renderer, prepared);
            }
        });
    }
}
