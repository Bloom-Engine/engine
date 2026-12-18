//! Whether the ray scene (every mesh's BLAS, and the TLAS) is kept. See `scene/ray_scene.rs`.
//!
//! - Nothing is built until something traces it (SSGI or the path tracer on a ray-query device):
//!   a level loaded with SSGI off makes no BLAS.
//! - Once built, it stays when they go off (night, indoors): the static meshes' BLASes cost memory
//!   but nothing a frame. What does cost a frame stops: the skinned meshes leave it (their pool is
//!   freed) and the TLAS is not rebuilt. Coming back is one TLAS build.
//! - `setRayScene(false)` frees all of it, for a game that knows memory is short; nothing is built
//!   again until it is allowed and traced again. The BLAS and TLAS bytes are in `BLOOM_MEM_STATS`.

use super::Renderer;

impl Renderer {
    /// Whether the game allows the ray scene (true, the default). False keeps every mesh's BLAS and
    /// the TLAS out of memory even where SSGI or the path tracer would trace them: SSGI takes its
    /// screen-space (Hi-Z) trace, traced GI does nothing and the path tracer does not run. Returns
    /// false where the device has no ray queries.
    pub fn set_ray_scene(&mut self, allowed: bool) -> bool {
        self.ray_scene_allowed = allowed;
        if !allowed {
            self.ray_scene_traced = false;
        }
        self.hw_rt_enabled
    }

    /// The skinned meshes in this frame's ray scene (its dynamic windows), this renderer's own: a
    /// count no other engine in the process and no frame timing can move (tests).
    pub fn ray_scene_skinned_meshes(&self) -> usize {
        self.pt_dyn_windows.len()
    }

    /// Whether the ray scene is traced this frame: a ray-query device, the game allows it, and SSGI
    /// (whose traced GI and probes read it) or the path tracer is on. The frame plan rebuilds the
    /// acceleration structures under the same condition (graph/frame_plan.rs, `accel_rebuild`).
    pub fn ray_scene_wanted(&self) -> bool {
        self.hw_rt_enabled && self.ray_scene_allowed && (self.ssgi_enabled || self.pt_active())
    }

    /// Whether this frame's skinned draws join the ray scene (re-skinned, their BLASes refitted).
    /// One place for a narrower rule about skinned meshes alone.
    pub(super) fn ray_scene_wants_skins(&self) -> bool {
        self.ray_scene_wanted()
    }

    /// Before the scene is prepared: tell it whether meshes get BLASes, and free what is not kept.
    pub(super) fn sync_ray_scene(&mut self, scene: &mut crate::scene::SceneGraph) {
        let wanted = self.ray_scene_wanted();
        self.ray_scene_traced |= wanted;
        if !wanted && !self.pt_dyn_blas.is_empty() {
            // the skinned meshes cost a frame: re-skinned and refitted
            self.pt_dyn_pool.clear();
            self.pt_dyn_uploaded_layout = Vec::new();
            self.pt_dyn_blas.clear();
        }
        let kept = self.ray_scene_traced && self.ray_scene_allowed;
        if !scene.set_ray_scene(&self.device, kept) || kept {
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
    }
}
