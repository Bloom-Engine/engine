//! Which static meshes' BLASes are built this frame, and the one place where a BLAS is made.
//!
//! `prepare` only queues an uploaded mesh. Its BLAS is made in the frame that records its build, so
//! a mesh that waits for its turn takes no memory for it: `SceneNode::blas` is `Some` only when it
//! is in the ray scene, and a geometry that waits is `blas_queued` (one flag for all its nodes).
//!
//! - The queue holds node handles. An entry whose node is gone, or whose geometry is built or
//!   replaced, costs nothing and is dropped; if other nodes hold the geometry it stood for, one of
//!   them is queued in its place.
//! - A frame's builds go whole or not at all, `Renderer::blas_build_triangle_budget` triangles or
//!   one mesh. They wait while too much built memory waits to be compacted (`State::holds`,
//!   blas_compaction.rs); meshes that must show this frame never wait. So the scene grows in as
//!   many steps as without the wait, and temporal histories start again no more often.

use super::blas_compaction::Compaction;
use super::{IndexBuffer, SceneGeometryKey, SceneGraph, SceneNode, SharedSceneGpuResources};
use crate::gpu;
use std::collections::{HashMap, HashSet};

/// The builds of one frame.
#[derive(Default)]
pub(crate) struct BlasBatch {
    /// One node for each geometry, with its new, unbuilt BLAS.
    pub(crate) handles: Vec<f64>,
    pub(crate) keys: HashSet<SceneGeometryKey>,
}

/// A new, unbuilt BLAS for `node`'s uploaded geometry, to be compacted once built or not.
fn node_blas(device: &gpu::Device, node: &SceneNode, compaction: Compaction) -> gpu::Blas {
    let size = gpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: gpu::VertexFormat::Float32x3,
        vertex_count: node.gpu_vertex_count,
        index_format: node.gpu_ib.as_ref().map(IndexBuffer::format),
        index_count: Some(node.gpu_index_count),
        flags: gpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    let mut flags = gpu::AccelerationStructureFlags::PREFER_FAST_TRACE;
    if compaction == Compaction::Asked {
        flags |= gpu::AccelerationStructureFlags::ALLOW_COMPACTION;
    }
    device.create_blas(
        &gpu::CreateBlasDescriptor {
            label: Some("scene_node_blas"),
            flags,
            update_mode: gpu::AccelerationStructureUpdateMode::Build,
        },
        gpu::BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![size],
        },
    )
}

/// The geometry `node` waits to have built, if it does.
fn queued_key(
    node: Option<&SceneNode>,
    shared: &HashMap<SceneGeometryKey, SharedSceneGpuResources>,
) -> Option<SceneGeometryKey> {
    let node = node.filter(|n| n.gpu_vb.is_some() && n.gpu_ib.is_some())?;
    let key = node.gpu_resource_key?;
    shared.get(&key).filter(|r| r.blas_queued).map(|_| key)
}

/// What a frame takes off the front of the queue.
#[derive(Debug, Default, PartialEq)]
struct Taken<K> {
    /// The place in the queue and the geometry of each build.
    builds: Vec<(usize, K)>,
    /// Entries taken off, builds and dead ones.
    entries: usize,
    /// There were dead ones among them.
    dead: bool,
}

/// `queue` gives each entry's geometry and triangles, `None` for a dead one. The first `urgent`
/// entries go whatever they cost; past them, builds go until `budget` triangles (0: one build), and
/// none when `held`. Dead entries never stand in the way.
fn take<K: Copy + Eq + std::hash::Hash>(
    queue: impl Iterator<Item = Option<(K, u32)>>,
    urgent: usize,
    budget: u32,
    held: bool,
) -> Taken<K> {
    let mut taken = Taken {
        builds: Vec::new(),
        entries: 0,
        dead: false,
    };
    let mut seen = HashSet::new();
    let mut triangles = 0u32;
    for (at, entry) in queue.enumerate() {
        match entry.filter(|(key, _)| !seen.contains(key)) {
            Some((key, cost)) => {
                let full = !taken.builds.is_empty()
                    && (budget == 0 || triangles.saturating_add(cost) > budget);
                if at >= urgent && (held || full) {
                    break;
                }
                triangles = triangles.saturating_add(cost);
                seen.insert(key);
                taken.builds.push((at, key));
            }
            None => taken.dead = true,
        }
        taken.entries += 1;
    }
    taken
}

impl SceneGraph {
    /// Takes this frame's builds off the queue and makes their BLASes, which every node of the
    /// geometry gets at once: the caller must record the builds, and the TLAS after them, in the
    /// encoder it has open.
    pub(crate) fn take_blas_builds(&mut self, device: &gpu::Device, budget: u32) -> BlasBatch {
        let urgent = self.take_urgent_blas();
        if self.pending_blas_builds.is_empty() {
            return BlasBatch::default();
        }
        let held = self.blas_compaction.holds(&self.shared_gpu_resources);
        let (nodes, shared) = (&self.nodes, &self.shared_gpu_resources);
        let queue = self.pending_blas_builds.iter().map(|handle| {
            let node = nodes.get(*handle);
            queued_key(node, shared).zip(node.map(|n| n.gpu_index_count / 3))
        });
        let taken = take(queue, urgent, budget, held);
        let entries: Vec<f64> = self.pending_blas_builds.drain(..taken.entries).collect();
        let compaction = self.blas_compaction.of_new();
        let mut made = HashMap::new();
        let mut batch = BlasBatch::default();
        for (at, key) in taken.builds {
            let handle = entries[at];
            let node = self.nodes.get(handle);
            let (Some(node), Some(resources)) = (node, self.shared_gpu_resources.get_mut(&key))
            else {
                continue;
            };
            let blas = node_blas(device, node, compaction);
            resources.blas = Some(blas.clone());
            resources.blas_queued = false;
            resources.compaction = compaction;
            made.insert(key, blas);
            batch.handles.push(handle);
            batch.keys.insert(key);
        }
        if !made.is_empty() {
            for (_, node) in self.nodes.iter_mut() {
                if let Some(blas) = node.gpu_resource_key.and_then(|key| made.get(&key)) {
                    node.blas = Some(blas.clone());
                }
            }
        }
        if taken.dead {
            self.requeue_blas_orphans();
        }
        batch
    }

    /// A geometry whose queue entry died with the node that queued it, while other nodes hold it:
    /// one of these is queued. If none belongs in the ray scene, the next that does queues itself.
    fn requeue_blas_orphans(&mut self) {
        let (nodes, shared) = (&self.nodes, &mut self.shared_gpu_resources);
        let pending = self.pending_blas_builds.iter();
        let queued: HashSet<_> = pending
            .filter_map(|handle| queued_key(nodes.get(*handle), shared))
            .collect();
        let mut orphans: HashSet<_> = shared
            .iter()
            .filter(|(key, r)| r.blas_queued && !queued.contains(key))
            .map(|(key, _)| *key)
            .collect();
        if orphans.is_empty() {
            return;
        }
        for (handle, node) in nodes.iter() {
            if !node.in_ray_scene() {
                continue;
            }
            if let Some(key) = queued_key(Some(node), shared) {
                if orphans.remove(&key) {
                    self.pending_blas_builds.push(handle);
                }
            }
        }
        for key in orphans {
            if let Some(resources) = shared.get_mut(&key) {
                resources.blas_queued = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Entries as (key, triangles); key 0 is a dead one.
    fn run(queue: &[(u32, u32)], urgent: usize, budget: u32, held: bool) -> (Vec<u32>, usize) {
        let entries = queue.iter().map(|e| (e.0 != 0).then_some(*e));
        let taken = take(entries, urgent, budget, held);
        (taken.builds.iter().map(|b| b.1).collect(), taken.entries)
    }

    #[test]
    fn a_frame_takes_its_triangles_or_one_mesh() {
        let queue = [(1, 50), (2, 50), (3, 50), (4, 500)];
        assert_eq!(run(&queue, 0, 0, false), (vec![1], 1));
        assert_eq!(run(&queue, 0, 100, false), (vec![1, 2], 2));
        assert_eq!(run(&queue[3..], 0, 100, false), (vec![4], 1));
        assert_eq!(run(&queue, 0, u32::MAX, false), (vec![1, 2, 3, 4], 4));
        assert_eq!(run(&[], 0, 100, false), (vec![], 0));
    }

    #[test]
    fn dead_entries_and_doubles_cost_nothing_and_are_cleared_to_the_next_build() {
        let queue = [(0, 0), (1, 50), (0, 0), (1, 50), (0, 0), (2, 50)];
        assert_eq!(run(&queue, 0, 0, false), (vec![1], 5));
        assert_eq!(run(&queue[..5], 0, 0, false), (vec![1], 5));
        assert_eq!(run(&queue, 0, 0, true), (vec![], 1));
        assert_eq!(run(&[(0, 0), (0, 0)], 0, 0, true), (vec![], 2));
    }

    #[test]
    fn urgent_builds_go_even_when_held() {
        let queue = [(1, 50), (2, 50), (3, 50)];
        assert_eq!(run(&queue, 2, 0, true), (vec![1, 2], 2));
        assert_eq!(run(&queue, 2, 0, false), (vec![1, 2], 2));
        assert_eq!(run(&queue, 1, 100, false), (vec![1, 2], 2));
    }
}
