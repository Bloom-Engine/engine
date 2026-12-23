//! Whether the scene's meshes get BLASes, the ray scene's part of each mesh's memory.
//!
//! A BLAS takes its memory when it is made, in the frame that builds it (blas_builds.rs), and only
//! the hardware traces read it (SSGI on a ray-query device, traced GI, the path tracer). The
//! renderer decides (`renderer/ray_scene_switch.rs`): none until something traces the scene, kept
//! from then on, all freed when the game says no. When they come back, every mesh is queued again
//! and they are built a few a frame, as after a load; the traces take their fallback until the TLAS
//! is there.

use super::{SceneGraph, SceneNode, SharedSceneGpuResources};

impl SceneNode {
    /// Whether it is of the kind that belongs in the ray scene, if it has geometry.
    pub(super) fn in_ray_scene(&self) -> bool {
        self.render_layer == 0 && !self.no_ray_scene
    }
}

impl SharedSceneGpuResources {
    /// Queues the geometry's BLAS unless it is there or queued: true when the caller must put its
    /// node in `pending_blas_builds`.
    pub(super) fn wants_blas(&mut self) -> bool {
        let wants = self.blas.is_none() && !self.blas_queued;
        self.blas_queued |= wants;
        wants
    }
}

impl SceneGraph {
    /// Builds the ray scene or frees it, as `wanted`. True when that changed it.
    pub(crate) fn set_ray_scene(&mut self, wanted: bool) -> bool {
        let wanted = wanted && self.hw_rt_enabled;
        if wanted == self.ray_scene {
            return false;
        }
        self.ray_scene = wanted;
        self.tlas_version = self.tlas_version.wrapping_add(1);
        if !wanted {
            self.pending_blas_builds.clear();
            self.blas_compaction.clear();
            for resources in self.shared_gpu_resources.values_mut() {
                resources.blas = None;
                resources.blas_queued = false;
            }
            for (_, node) in self.nodes.iter_mut() {
                node.blas = None;
            }
            return true;
        }
        // Every uploaded mesh, as `prepare` would have queued it: a shared geometry once.
        let shared = &mut self.shared_gpu_resources;
        for (handle, node) in self.nodes.iter() {
            if !node.in_ray_scene() || node.gpu_vb.is_none() || node.gpu_ib.is_none() {
                continue;
            }
            if let Some(resources) = node.gpu_resource_key.and_then(|key| shared.get_mut(&key)) {
                if resources.wants_blas() {
                    self.pending_blas_builds.push(handle);
                }
            }
        }
        true
    }
}
