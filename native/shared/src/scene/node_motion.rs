//! Scene nodes moved by a joint: a mesh on a glTF node that moves in the model's animation
//! (models_gltf_skeleton.rs, `ModelData::mesh_joints`).
//!
//! The node keeps its static geometry and its BLAS. Each frame, before the scene is prepared, its
//! `source_transform` becomes the joint's posed matrix in model space (`follow_joints`); the node
//! transform still places the model. That moves the draw, the TLAS instance (one instance, whatever
//! the mesh's triangles) and the motion vectors (the previous source is kept). It does not touch
//! `shadow_version`: the shadow pass sees a caster that moved and draws it on top of the cached
//! depth, near cascades only (EN-043), instead of redrawing every cached cascade.
//!
//! Attaching a moving placement (`sceneAttachModel`) records its joint; the game names the
//! animation that poses it (`sceneSetNodeAnimation`). A node without an animation stays at rest.

use super::{SceneGraph, SceneNode};

pub(crate) struct Motion {
    joint: u32,
    /// The animation handle; 0 while none is named.
    animation: f64,
    previous_source: [[f32; 4]; 4],
}

impl SceneNode {
    /// The source transform last frame: for the motion vectors.
    pub(super) fn previous_source(&self) -> [[f32; 4]; 4] {
        self.motion
            .as_ref()
            .map_or(self.source_transform, |motion| motion.previous_source)
    }
}

impl SceneGraph {
    /// The joint the node's mesh moves with (`ModelData::mesh_joint`), set when a placement is
    /// attached; None for one that does not move.
    pub fn set_node_joint(&mut self, handle: f64, joint: Option<u32>) {
        let Some(node) = self.nodes.get_mut(handle) else {
            return;
        };
        node.motion = joint.map(|joint| {
            Box::new(Motion {
                joint,
                animation: 0.0,
                previous_source: node.source_transform,
            })
        });
        self.moving_nodes.retain(|&moving| moving != handle);
        if node.motion.is_some() {
            self.moving_nodes.push(handle);
        }
    }

    /// The animation whose pose moves the node. False when the node has no moving mesh.
    pub fn set_node_animation(&mut self, handle: f64, animation: f64) -> bool {
        match self
            .nodes
            .get_mut(handle)
            .and_then(|node| node.motion.as_mut())
        {
            Some(motion) => {
                motion.animation = animation;
                true
            }
            None => false,
        }
    }

    /// Each frame before the scene is prepared: every moving node takes its joint's matrix
    /// (`joint_world(animation, joint)`, model space).
    pub fn follow_joints(&mut self, joint_world: impl Fn(f64, usize) -> Option<[[f32; 4]; 4]>) {
        if self.moving_nodes.is_empty() {
            return;
        }
        let mut moved = false;
        let nodes = &mut self.nodes;
        self.moving_nodes.retain(|&handle| {
            let Some(node) = nodes.get_mut(handle) else {
                return false; // destroyed
            };
            let source = node.source_transform;
            let Some(motion) = node.motion.as_mut() else {
                return false;
            };
            motion.previous_source = source;
            if motion.animation == 0.0 {
                return true;
            }
            if let Some(world) = joint_world(motion.animation, motion.joint as usize) {
                if world != source {
                    node.source_transform = world;
                    moved |= node.visible;
                }
            }
            true
        });
        if moved {
            self.tlas_version = self.tlas_version.wrapping_add(1);
        }
    }
}
