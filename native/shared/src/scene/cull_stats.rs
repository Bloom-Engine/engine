//! Per-frame cull counts of the world layer, for `BLOOM_CULL_STATS`
//! (`renderer/cull_frame_stats.rs`, issue 375).

use super::SceneGraph;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SceneCullCounts {
    /// Visible, drawable world-layer nodes (not `gi_only`).
    pub candidates: u32,
    /// Of those, inside the frame's view frustum.
    pub in_frustum: u32,
    /// Of those in the frustum, hidden by the Hi-Z occlusion grid.
    pub occluded: u32,
    /// Scene nodes the depth prepass draws one by one on the CPU (the rest
    /// are in the GPU-driven indirect call, or culled).
    pub cpu_draws: u32,
}

impl SceneGraph {
    /// The counts after `prepare` culled this frame. `gpu_driven_submitting`
    /// and `imported_refraction_enabled` as the depth prepass was given them.
    pub(crate) fn cull_counts(
        &self,
        gpu_driven_submitting: bool,
        imported_refraction_enabled: bool,
    ) -> SceneCullCounts {
        let mut counts = SceneCullCounts::default();
        for (_, node) in self.nodes.iter() {
            if !node.visible || node.gi_only || node.render_layer != 0 {
                continue;
            }
            counts.candidates += 1;
            if node.in_view_frustum {
                counts.in_frustum += 1;
                if node.occluded {
                    counts.occluded += 1;
                }
            }
        }
        counts.cpu_draws = self
            .opaque_node_draws(gpu_driven_submitting, imported_refraction_enabled, 0)
            .filter(|draw| draw.0.depth_prepassed())
            .count() as u32;
        counts
    }
}
