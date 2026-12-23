//! Opt-in (`SceneGraph::set_hidden_residency`): a node hidden for a while
//! gives its GPU geometry back.
//!
//! "Hidden" is `!visible && !warm`: every consumer (the camera passes, the
//! shadow casters, the TLAS) skips such a node, so its vertex and index
//! buffers and its BLAS serve nothing until it shows again. After the set
//! number of hidden frames in a row the node drops its hold on them; the
//! shared resources go when their last holder has let go (a geometry shown
//! by another node stays). The node keeps everything else: its CPU copy
//! (the scene always has it), uniform slot, material bind groups, card slot
//! and its slice of the GPU-driven arena (which does not shrink, so freeing
//! the slice would give nothing back).
//!
//! Shown again (or warmed), the node is uploaded from its CPU copy by the
//! ordinary path, before that frame's passes, so it draws the frame it
//! shows. Its BLAS goes to the front of the build queue and is built that
//! frame whatever the per-frame budget (`pending_blas_urgent`), so it is in
//! the TLAS of the same submission: no frame without it in traced light.
//! That build is the cost of a re-show (a 650k-triangle piece: about 12 ms
//! of upload and 48 ms of GPU build on an M1 Max, measured on a loaded
//! machine); a game avoids it by warming the node (`set_warm`) before
//! showing it, which uploads it and builds its BLAS while it is still
//! hidden. A warm node that gave its geometry back is uploaded again, and
//! warm nodes' builds go ahead of the queue, each up to a triangle budget a
//! frame (`set_warm_budget`): low while a scene is watched, high behind a
//! fade, so a whole level coming back costs a bounded share of each frame. `warm_pending` counts the warm nodes not ready yet, so a
//! game can hold its fade until a level is wholly back.
//!
//! Not given back yet: the reduced-detail levels' buffers, which the shared
//! mesh cache keeps for as long as the mesh lives.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Bytes given back so far, bytes uploaded again so far, nodes uploaded
/// again in the last frame, and in this one so far.
static COUNTERS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// The counters for `getGpuMemoryMb(9..=11)`: 0 MiB of geometry given back
/// so far, 1 MiB uploaded again so far, 2 nodes uploaded again last frame.
pub fn residency_metric(what: u32) -> f64 {
    const MIB: f64 = 1024.0 * 1024.0;
    match what {
        0 => COUNTERS[0].load(Relaxed) as f64 / MIB,
        1 => COUNTERS[1].load(Relaxed) as f64 / MIB,
        2 => COUNTERS[2].load(Relaxed) as f64,
        _ => -1.0,
    }
}

/// Warm nodes' triangles a frame, uploaded again and built into BLAS, unless
/// set (about 9 ms of BLAS build a frame on an M1 Max, measured on a loaded
/// machine).
const DEFAULT_WARM_TRIANGLES: u64 = 120_000;

pub(super) struct State {
    /// Hidden frames before a node gives its geometry back; 0 = never.
    pub(super) hidden_frames: u32,
    warm_triangles: u64,
    /// The first this many `pending_blas_builds` are built this frame,
    /// whatever the renderer's own budget.
    urgent: usize,
    /// Warm nodes whose buffers or BLAS were not ready at the last prepare.
    warm_pending: u32,
    /// `set_streaming_budget`: bytes of node geometry kept on the GPU at most; 0 = no budget.
    pub(super) budget: u64,
    /// Node geometry on the GPU at the last prepare, counted once per shared buffer.
    resident: u64,
}

impl Default for State {
    fn default() -> Self {
        State {
            hidden_frames: 0,
            warm_triangles: DEFAULT_WARM_TRIANGLES,
            urgent: 0,
            warm_pending: 0,
            budget: 0,
            resident: 0,
        }
    }
}

impl SceneGraph {
    /// After how many frames hidden (not visible, not warm) in a row a node
    /// gives its GPU geometry back; 0 (the default) never.
    pub fn set_hidden_residency(&mut self, frames: u32) {
        self.residency.hidden_frames = frames;
        if frames == 0 {
            for (_, node) in self.nodes.iter_mut() {
                node.hidden_frames = 0;
            }
        }
    }

    /// How many of the queued BLAS builds must be built this frame, whatever
    /// the budget (re-shown nodes, at the front of the queue).
    pub(crate) fn take_urgent_blas(&mut self) -> usize {
        std::mem::take(&mut self.residency.urgent).min(self.pending_blas_builds.len())
    }

    /// Triangles a frame of warm nodes brought back: uploaded again from
    /// their CPU copy, and built into BLAS ahead of the ordinary one build a
    /// frame. The first of each a frame goes whatever its size.
    pub fn set_warm_budget(&mut self, triangles: u64) {
        self.residency.warm_triangles = triangles;
    }

    /// Warm nodes not ready to show at the last prepare: buffers not made or
    /// BLAS not built. 0 = everything warm can show with nothing to build.
    pub fn warm_pending(&self) -> u32 {
        self.residency.warm_pending
    }

    /// Bytes of node geometry (vertex and index buffers) the scene keeps on the
    /// GPU at most; 0 (the default) no limit. Over it, at the start of a
    /// prepare, hidden nodes (not visible, not warm, not held by a load) give
    /// their geometry back, the longest hidden first, until it fits: as with
    /// `set_hidden_residency`, a node shown again is uploaded from its CPU
    /// copy before the frame draws it. A visible or warm node is never
    /// evicted, so a budget smaller than what shows is exceeded, not obeyed.
    pub fn set_streaming_budget(&mut self, bytes: u64) {
        self.residency.budget = bytes;
    }

    /// Node geometry on the GPU at the last prepare, in bytes (a shared buffer once).
    pub fn streaming_resident_bytes(&self) -> u64 {
        self.residency.resident
    }

    /// Over the streaming budget: let go of hidden nodes' geometry, the longest
    /// hidden first, until it fits. Runs before the prepare's node pass.
    pub(super) fn evict_over_budget(&mut self) {
        let budget = self.residency.budget;
        if budget == 0 {
            return;
        }
        let mut counted = HashSet::new();
        let mut resident = 0u64;
        let mut hidden: Vec<(u32, f64)> = Vec::new();
        for (handle, node) in self.nodes.iter() {
            if node.gpu_vb.is_none() {
                continue;
            }
            if node.gpu_resource_key.is_none_or(|key| counted.insert(key)) {
                resident += geometry_bytes(node);
            }
            if !node.visible && !node.warm && node.load_hold.is_none() {
                hidden.push((node.hidden_frames, handle));
            }
        }
        if resident > budget {
            hidden.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.total_cmp(&b.1)));
            for (_, handle) in hidden {
                if resident <= budget {
                    break;
                }
                let Some(node) = self.nodes.get_mut(handle) else {
                    continue;
                };
                let bytes = geometry_bytes(node);
                if release(node, &mut self.shared_gpu_resources) {
                    resident = resident.saturating_sub(bytes);
                }
            }
        }
        self.residency.resident = resident;
    }
}

fn due(hidden_frames: u32, limit: u32) -> bool {
    limit != 0 && hidden_frames >= limit
}

/// Count the node's hidden frames; true when it should give its geometry
/// back now.
/// `counting`: a streaming budget is set, so hidden frames are counted (the
/// longest hidden go first) even without a residency limit.
pub(super) fn hidden_and_due(node: &mut SceneNode, limit: u32, counting: bool) -> bool {
    if node.visible || node.warm || (limit == 0 && !counting) {
        node.hidden_frames = 0;
        return false;
    }
    if node.gpu_vb.is_none() {
        return false;
    }
    node.hidden_frames = node.hidden_frames.saturating_add(1);
    due(node.hidden_frames, limit)
}

/// (0 for a model mesh that is on the GPU alone: the model holds its buffers, not the node)
fn geometry_bytes(node: &SceneNode) -> u64 {
    if node.gpu_only().is_some() {
        return 0;
    }
    u64::from(node.gpu_vertex_count) * node.gpu_vb_layout.stride()
        + u64::from(node.gpu_index_count) * node.gpu_ib.as_ref().map_or(4, IndexBuffer::width)
}

/// Let go of the node's buffers and BLAS (the shared ones go with their
/// last holder).
/// True when the buffers went (no other node holds them).
pub(super) fn release(
    node: &mut SceneNode,
    shared: &mut HashMap<SceneGeometryKey, SharedSceneGpuResources>,
) -> bool {
    let bytes = geometry_bytes(node);
    let mut freed = node.gpu_resource_key.is_none();
    if let Some(key) = node.gpu_resource_key.take() {
        if release_scene_gpu_resources(shared, key) {
            COUNTERS[0].fetch_add(bytes, Relaxed);
            freed = true;
        }
    }
    node.gpu_vb = None;
    node.gpu_ib = None;
    node.gpu_secondary_uv_vb = None;
    node.blas = None;
    node.mesh_sdf = None;
    node.mesh_sdf_view = None;
    node.mesh_hash = None;
    node.hidden_frames = 0;
    node.reshown = true;
    freed
}

/// The node was just given buffers again (`reused`: from another holder,
/// nothing uploaded).
pub(super) fn note_reupload(node: &SceneNode, reused: bool) {
    if !node.reshown {
        return;
    }
    COUNTERS[3].fetch_add(1, Relaxed);
    if !reused {
        COUNTERS[1].fetch_add(geometry_bytes(node), Relaxed);
    }
}

/// This frame's nodes whose BLAS must go ahead of the queue: re-shown
/// visible ones (built this frame) and warm ones (built under the budget),
/// and how many warm nodes are not ready. Each node is noted once a frame.
#[derive(Default)]
pub(super) struct Reshow {
    urgent: Vec<(f64, Option<SceneGeometryKey>)>,
    warm: Vec<(f64, u64, Option<SceneGeometryKey>)>,
    warm_pending: u32,
    budget: u64,
    uploaded: u64,
    /// A warm node was uploaded for the first time this frame.
    warmed: bool,
}

impl Reshow {
    pub(super) fn for_frame(state: &State) -> Self {
        Reshow {
            budget: state.warm_triangles,
            ..Reshow::default()
        }
    }

    /// Before a node's geometry goes up. A shown node goes up now, after a wait for the GPU when
    /// too much is staged (`upload_gate`). False when a warm one must wait for a later frame: as
    /// too much is staged already, or past the budget of what comes back. It counts as pending.
    pub(super) fn admit_upload(
        &mut self,
        node: &SceneNode,
        device: &gpu::Device,
        queue: &gpu::Queue,
    ) -> bool {
        let uploads = (node.gpu_vb.is_none() || node.geo_dirty) && node.gpu_only().is_none();
        if uploads && node.visible {
            crate::upload_gate::relieve(device, queue);
        }
        self.admit(node, uploads && crate::upload_gate::full())
    }

    fn admit(&mut self, node: &SceneNode, full: bool) -> bool {
        if !node.visible && full {
            // the first of a frame goes whatever is staged, so that each frame brings one in
            if self.warmed {
                self.warm_pending += 1;
                return false;
            }
            self.warmed = true;
        }
        if node.visible || !node.reshown || node.gpu_vb.is_some() {
            return true;
        }
        let t = (node.index_count() / 3) as u64;
        if self.uploaded > 0 && self.uploaded + t > self.budget {
            self.warm_pending += 1;
            return false;
        }
        self.uploaded += t.max(1);
        true
    }

    pub(super) fn note(
        &mut self,
        handle: f64,
        node: &mut SceneNode,
        shared: &HashMap<SceneGeometryKey, SharedSceneGpuResources>,
    ) {
        if !node.reshown && (node.visible || !node.warm) {
            return;
        }
        let blas_waiting = node
            .gpu_resource_key
            .and_then(|key| shared.get(&key))
            .is_some_and(|r| r.blas_queued);
        if node.visible {
            if !node.reshown {
                return;
            }
            if node.gpu_vb.is_some() && !blas_waiting {
                node.reshown = false;
            } else if blas_waiting {
                self.urgent.push((handle, node.gpu_resource_key));
            }
        } else if node.warm {
            if node.gpu_vb.is_none() {
                self.warm_pending += 1;
            } else if blas_waiting {
                self.warm_pending += 1;
                self.warm.push((
                    handle,
                    u64::from(node.gpu_index_count / 3),
                    node.gpu_resource_key,
                ));
            }
        }
    }
}

/// Bring `h`'s BLAS build to position `n` of the queue. A node sharing its
/// geometry with others shares one BLAS, queued under whichever holder made
/// it: that entry is moved instead. When no holder's entry is queued (the
/// one that made it gave its geometry back before its build came round),
/// `h` itself is queued, so the shared BLAS is built and every holder gets
/// it. False when the build already leads the queue.
fn promote_one<K: Copy + PartialEq>(
    pending: &mut Vec<f64>,
    h: f64,
    key: Option<K>,
    n: usize,
    key_of: &impl Fn(f64) -> Option<K>,
) -> bool {
    let at = pending
        .iter()
        .position(|&p| p == h)
        .or_else(|| key.and_then(|k| pending.iter().position(|&p| key_of(p) == Some(k))));
    match at {
        Some(i) if i >= n => {
            let h = pending.remove(i);
            pending.insert(n, h);
            true
        }
        Some(_) => false,
        None => {
            pending.insert(n, h);
            true
        }
    }
}

/// The urgent builds to the front of the queue, then warm ones up to the
/// triangle budget; returns how many lead the queue.
fn promote<K: Copy + PartialEq>(
    pending: &mut Vec<f64>,
    urgent: &[(f64, Option<K>)],
    warm: &[(f64, u64, Option<K>)],
    budget: u64,
    key_of: impl Fn(f64) -> Option<K>,
) -> usize {
    let mut n = 0;
    for &(h, k) in urgent {
        if promote_one(pending, h, k, n, &key_of) {
            n += 1;
        }
    }
    let mut tris = 0u64;
    for &(h, t, k) in warm {
        if tris > 0 && tris + t > budget {
            break;
        }
        if promote_one(pending, h, k, n, &key_of) {
            n += 1;
            tris += t;
        }
    }
    n
}

static PREPARES: AtomicU64 = AtomicU64::new(0);

pub(super) fn finish_frame(
    pending: &mut Vec<f64>,
    state: &mut State,
    reshow: Reshow,
    key_of: impl Fn(f64) -> Option<SceneGeometryKey>,
) {
    PREPARES.fetch_add(1, Relaxed);
    // (diagnostic, with BLOOM_RESHOW_PROBE: what each frame builds ahead; "visible unbuilt": a visible
    // re-shown node whose BLAS is not among this frame's builds, which must never happen)
    let unqueued = reshow
        .urgent
        .iter()
        .filter(|(h, _)| !pending.contains(h))
        .count();
    state.urgent = promote(
        pending,
        &reshow.urgent,
        &reshow.warm,
        reshow.budget,
        &key_of,
    );
    if (!reshow.urgent.is_empty() || reshow.warm_pending > 0)
        && std::env::var_os("BLOOM_RESHOW_PROBE").is_some()
    {
        let front = &pending[..state.urgent.min(pending.len())];
        let unbuilt = reshow
            .urgent
            .iter()
            .filter(|(h, k)| {
                !front
                    .iter()
                    .any(|&p| p == *h || (k.is_some() && key_of(p) == *k))
            })
            .count();
        eprintln!(
            "RESHOW frame {}: visible waiting {} (not queued by themselves {unqueued}, visible unbuilt {unbuilt}), warm pending {} (BLAS {}), built ahead {}, uploaded {}",
            PREPARES.load(Relaxed),
            reshow.urgent.len(),
            reshow.warm_pending,
            reshow.warm.len(),
            state.urgent,
            COUNTERS[3].load(Relaxed)
        );
    }
    state.warm_pending = reshow.warm_pending;
    COUNTERS[2].store(COUNTERS[3].swap(0, Relaxed), Relaxed);
}

#[cfg(test)]
mod tests {
    use super::{due, promote, HashMap, Reshow, SceneNode};

    #[test]
    fn off_or_short_is_never_due() {
        assert!(!due(10_000, 0));
        assert!(!due(599, 600));
        assert!(due(600, 600));
    }

    /// Promote with keys: handle h's geometry is key h / 10 (so 11.0 and
    /// 12.0 share one), and the queue's entries are their own holders.
    fn run(pending: &mut Vec<f64>, urgent: &[f64], warm: &[(f64, u64)], budget: u64) -> usize {
        let key = |h: f64| Some((h / 10.0) as u32);
        let urgent: Vec<_> = urgent.iter().map(|&h| (h, key(h))).collect();
        let warm: Vec<_> = warm.iter().map(|&(h, t)| (h, t, key(h))).collect();
        promote(pending, &urgent, &warm, budget, key)
    }

    #[test]
    fn urgent_builds_move_to_the_front_in_order() {
        let mut pending = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(run(&mut pending, &[4.0, 2.0, 4.0], &[], 0), 2);
        assert_eq!(pending, [4.0, 2.0, 1.0, 3.0]);
    }

    #[test]
    fn a_shared_build_moves_its_holder_or_is_queued_once() {
        // 12 shares 11's queued build: 11 moves to the front
        let mut pending = vec![1.0, 2.0, 11.0];
        assert_eq!(run(&mut pending, &[12.0], &[], 0), 1);
        assert_eq!(pending, [11.0, 1.0, 2.0]);
        // nobody holding 31's geometry is queued (the maker gave it back):
        // 31 builds it itself, and 32, sharing it, is not queued twice
        let mut pending = vec![1.0, 2.0];
        assert_eq!(run(&mut pending, &[31.0, 32.0], &[], 0), 1);
        assert_eq!(pending, [31.0, 1.0, 2.0]);
    }

    #[test]
    fn warm_builds_follow_up_to_the_budget() {
        let mut pending = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        // the first warm build always goes; the next only while they fit
        assert_eq!(
            run(
                &mut pending,
                &[5.0],
                &[(2.0, 600), (3.0, 300), (4.0, 300)],
                800
            ),
            2
        );
        assert_eq!(pending, [5.0, 2.0, 1.0, 3.0, 4.0]);
        let mut pending = vec![1.0, 2.0, 3.0];
        assert_eq!(run(&mut pending, &[], &[(2.0, 300), (3.0, 300)], 800), 2);
        assert_eq!(pending, [2.0, 3.0, 1.0]);
    }

    #[test]
    fn a_warm_node_not_uploaded_is_pending_and_a_hidden_one_is_not() {
        let mut r = Reshow::default();
        let mut node = SceneNode::new();
        node.visible = false;
        node.warm = true;
        r.note(1.0, &mut node, &HashMap::new());
        assert_eq!(r.warm_pending, 1);
        node.warm = false;
        r.note(2.0, &mut node, &HashMap::new());
        assert_eq!(r.warm_pending, 1);
        assert!(r.urgent.is_empty() && r.warm.is_empty());
    }

    #[test]
    fn warm_uploads_wait_past_the_budget() {
        // (an empty node counts as one triangle: past a budget of 0 after the first)
        let mut r = Reshow {
            budget: 0,
            ..Reshow::default()
        };
        let mut node = SceneNode::new();
        node.visible = false;
        node.warm = true;
        node.reshown = true;
        assert!(r.admit(&node, false));
        assert!(!r.admit(&node, false));
        assert_eq!(r.warm_pending, 1);
        node.visible = true;
        assert!(r.admit(&node, false));
    }

    #[test]
    fn new_warm_nodes_wait_while_too_much_is_staged() {
        let mut r = Reshow::default();
        let mut node = SceneNode::new();
        node.visible = false;
        node.warm = true;
        assert!(r.admit(&node, false));
        assert!(r.admit(&node, true), "one a frame always goes");
        assert!(!r.admit(&node, true));
        assert_eq!(r.warm_pending, 1);
        node.visible = true;
        assert!(r.admit(&node, true), "a shown node never waits");
    }
}
