//! Cached model draws of a model with moving glTF nodes: their meshes are drawn by the joint's
//! posed matrix (`ModelData::mesh_joints`, models_gltf_skeleton.rs), the rest as before.
//!
//! The pose is the one staged by the model's animation update (`updateModelAnimation`,
//! `animUpdate`), as a skinned model's: the joint palette already carries the placement given
//! there (a rigid joint's inverse bind is the identity), and its previous palette gives the motion
//! vectors. The draw takes it from the queue like a skinned draw does, so the same rule holds:
//! update the animation right before drawing the model. Nothing staged: drawn at rest.

use super::Renderer;
use std::sync::Arc;

type Mat4 = [[f32; 4]; 4];

/// One draw's pose for its moving meshes.
pub(super) struct RigidPose {
    joints: Arc<[Option<u32>]>,
    now: Vec<Mat4>,
    previous: Vec<Mat4>,
}

impl RigidPose {
    /// Mesh `index`'s model matrix now and last frame, when it moves with a joint.
    pub(super) fn mesh(&self, index: usize) -> Option<(Mat4, Mat4)> {
        let joint = (*self.joints.get(index)?)? as usize;
        Some((*self.now.get(joint)?, *self.previous.get(joint)?))
    }
}

impl Renderer {
    /// Which placements of a model move with a joint (`ModelData::mesh_joints`). Called before its
    /// cached draws; kept from the first call. Nothing for a model whose meshes do not move.
    pub fn note_model_joints(&mut self, handle_bits: u64, joints: &[Option<u32>]) {
        if joints.iter().any(Option::is_some) && !self.model_joints.contains_key(&handle_bits) {
            self.model_joints.insert(handle_bits, Arc::from(joints));
        }
    }

    /// For a static cached draw: the staged pose, when the model has moving meshes and a pose is
    /// staged. Takes it from the queue (and the morph state staged with it).
    pub(super) fn take_rigid_pose(&mut self, handle_bits: u64) -> Option<RigidPose> {
        let joints = Arc::clone(self.model_joints.get(&handle_bits)?);
        if self.pending_skin_groups.is_empty() {
            return None;
        }
        self.morph.pop_group();
        let now = self.pending_skin_groups.remove(0);
        let previous = if self.pending_skin_groups_prev.is_empty() {
            now.clone()
        } else {
            let previous = self.pending_skin_groups_prev.remove(0);
            if previous.len() == now.len() {
                previous
            } else {
                now.clone()
            }
        };
        Some(RigidPose {
            joints,
            now,
            previous,
        })
    }
}
