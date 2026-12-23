//! Nodes held back while a model loaded with `loadModelAsync` puts its
//! geometry on the GPU.
//!
//! A node shows a mesh for the first time in `SceneGraph::prepare`, which makes
//! its vertex and index buffers then (and its GPU-driven arena slice). For a
//! large model that is every mesh in one frame: 400 meshes, 130 MB, 200 ms of
//! one frame on an M1 Max. So the nodes a loading model is attached to are held
//! when it comes in: hidden and warm (prepared, not drawn), with at most the
//! hold budget of their uploads a frame (`setModelBuildBudget`, milliseconds;
//! the first is always made). When every held node of the model is prepared the
//! holds end in one frame, at its start, and the model is ready
//! (`isModelReady`): it appears whole, never half.
//!
//! What the game sets of a held node's `visible` and `warm` meanwhile is kept
//! and put back when the hold ends.

use super::{SceneGraph, SceneNode};

/// Held nodes' uploads a frame by default, in milliseconds.
pub const DEFAULT_BUDGET_MS: f64 = 4.0;

/// A held node: what the game wants of it once the hold ends.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Held {
    pub(crate) visible: bool,
    pub(crate) warm: bool,
}

/// The frame's share of the held nodes' uploads.
#[derive(Debug)]
pub(crate) struct Budget {
    ms: f64,
    started: Option<crate::Instant>,
    /// What the loads took of this frame's budget before the scene's prepare
    /// (textures, mesh buffers: `AsyncModels::pump`), and what that left.
    spent_before: f64,
    spent: f64,
}

impl Default for Budget {
    fn default() -> Self {
        Budget {
            ms: DEFAULT_BUDGET_MS,
            started: None,
            spent_before: 0.0,
            spent: 0.0,
        }
    }
}

impl Budget {
    pub(super) fn begin_prepare(&mut self) {
        self.started = None;
        self.spent = std::mem::take(&mut self.spent_before);
    }

    /// Whether `node` may be prepared now. True for every node that is not held
    /// or has nothing to upload; a held one with buffers to make goes while the
    /// frame's held uploads have taken less than the budget (the first always).
    pub(super) fn admit(&mut self, node: &SceneNode) -> bool {
        if node.load_hold.is_none()
            || node.index_count() == 0
            || !(node.gpu_vb.is_none() || node.geo_dirty)
            || node.gpu_only().is_some()
        {
            return true;
        }
        match self.started {
            None => {
                self.started = Some(crate::Instant::now());
                true
            }
            Some(started) => self.spent + started.elapsed().as_secs_f64() * 1000.0 < self.ms,
        }
    }
}

impl SceneGraph {
    /// Milliseconds a frame of held nodes' geometry uploads (`load_hold.rs`).
    pub fn set_load_hold_budget_ms(&mut self, ms: f64) {
        self.load_hold.ms = ms.max(0.0);
    }

    pub fn load_hold_budget_ms(&self) -> f64 {
        self.load_hold.ms
    }

    /// Milliseconds the loads spent this frame before the scene's prepare: the
    /// held nodes' uploads get what is left of the budget (one node always).
    pub(crate) fn load_hold_spent(&mut self, ms: f64) {
        self.load_hold.spent_before = ms;
    }

    /// Hold `handle` hidden and warm until `release_hold`. False for an unknown
    /// node, one already held, and one with nothing to upload (it shows now).
    pub fn hold_node(&mut self, handle: f64) -> bool {
        let Some(node) = self.nodes.get_mut(handle) else {
            return false;
        };
        if node.load_hold.is_some() || node_ready(node) {
            return false;
        }
        node.load_hold = Some(Held {
            visible: node.visible,
            warm: node.warm,
        });
        // the node drew nothing before its mesh came: no shadow or TLAS change
        node.visible = false;
        node.warm = true;
        true
    }

    /// Whether a held node is prepared (or gone): its hold can end.
    pub fn hold_ready(&self, handle: f64) -> bool {
        self.nodes.get(handle).is_none_or(node_ready)
    }

    /// End a hold: the node takes what the game set meanwhile.
    pub fn release_hold(&mut self, handle: f64) {
        let Some(held) = self
            .nodes
            .get_mut(handle)
            .and_then(|node| node.load_hold.take())
        else {
            return;
        };
        if let Some(node) = self.nodes.get_mut(handle) {
            node.warm = held.warm;
        }
        self.set_visible(handle, held.visible);
    }
}

/// `set_visible` / `set_warm` of a held node: kept for when the hold ends (true).
pub(super) fn keep(
    node: Option<&mut SceneNode>,
    visible: Option<bool>,
    warm: Option<bool>,
) -> bool {
    let Some(held) = node.and_then(|node| node.load_hold.as_mut()) else {
        return false;
    };
    held.visible = visible.unwrap_or(held.visible);
    held.warm = warm.unwrap_or(held.warm);
    true
}

fn node_ready(node: &SceneNode) -> bool {
    node.index_count() == 0 || (node.gpu_vb.is_some() && node.gpu_ib.is_some() && !node.geo_dirty)
}
