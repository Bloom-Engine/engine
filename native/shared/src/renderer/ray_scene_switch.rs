//! Whether the ray scene (every mesh's BLAS, and the TLAS) is kept: only while something traces it,
//! and the game allows it (`set_ray_scene`). See `scene/ray_scene.rs`.

use super::Renderer;

impl Renderer {
    /// Whether the game allows the ray scene (true, the default). False keeps every mesh's BLAS and
    /// the TLAS out of memory even where SSGI or the path tracer would trace them: SSGI takes its
    /// screen-space (Hi-Z) trace, traced GI does nothing and the path tracer does not run. Returns
    /// false where the device has no ray queries.
    pub fn set_ray_scene(&mut self, allowed: bool) -> bool {
        self.ray_scene_allowed = allowed;
        self.hw_rt_enabled
    }

    /// Whether the ray scene is kept this frame: a ray-query device, the game allows it, and SSGI
    /// (whose traced GI and probes read it) or the path tracer is on. The frame plan rebuilds the
    /// acceleration structures under the same condition (graph/frame_plan.rs, `accel_rebuild`).
    pub fn ray_scene_wanted(&self) -> bool {
        self.hw_rt_enabled && self.ray_scene_allowed && (self.ssgi_enabled || self.pt_active())
    }

    /// Before the scene is prepared: tell it, and free the TLAS when the ray scene goes.
    pub(super) fn sync_ray_scene(&mut self, scene: &mut crate::scene::SceneGraph) {
        let wanted = self.ray_scene_wanted();
        if !scene.set_ray_scene(&self.device, wanted) || wanted {
            return;
        }
        super::ray_scene_budget::note_pending(0);
        self.tlas = None;
        self.tlas_created_cap = 0;
        self.probe_trace_hw_bg_cache = [None, None];
        self.wsrc_bake_hw_bg_cache = None;
        self.card_light_hw_bg_cache = None;
        self.card_light_coherent = false;
        self.pt_bg = [None, None];
        // the skinned meshes' BLASes and their pool windows
        self.pt_dyn_pool.clear();
        self.pt_dyn_uploaded_layout = Vec::new();
        self.pt_dyn_blas.clear();
    }
}
