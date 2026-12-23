//! Compacts the static meshes' BLASes once they are built: about half their memory comes back.
//!
//! A driver sizes a BLAS for the worst case and knows what it really takes only after the build.
//! `node_blas` (blas_builds.rs) asks for that size; when the GPU has given it, the BLAS is copied
//! into one that fits (`gpu::CommandEncoder::compact_blas`), every node of the geometry gets the
//! copy, the TLAS is built with it in the same encoder, and the old one is freed by its last
//! handle once the GPU is done with it. Nothing waits for the GPU at any point.
//!
//! - The triangles are the same and rays hit them alike, so this is no change of the scene:
//!   `tlas_version` stays, or every temporal history over the ray scene would start again.
//! - A queue entry is the geometry's key, not a handle, so it keeps nothing alive: a mesh removed,
//!   replaced or unloaded with its streamed tile while it waits is dropped when it is looked at.
//! - The frame's cost is bounded: at most `LOOKS` sizes asked for, `COPIES` copies and `budget`
//!   bytes of new structures (one mesh at least, whatever its size). Copies also wait for each other,
//!   as they cost a TLAS build where there would be none: until they save `BATCH` together, for
//!   `PATIENCE` frames, or until a frame builds the TLAS anyway.
//! - For a moment both structures exist: up to `budget` more bytes for each frame in flight.
//! - While a level loads, builds would run frames ahead of their copies and hold most of it at full
//!   size. So they wait (`State::holds`) while `limit` bytes of built structures are not compacted
//!   or not yet freed, and copies do not: with builds waiting, a frame copies all that is ready,
//!   which is no more than a frame or two built. Builds never wait for what does not come: not
//!   `HELD_MOST` frames in a row, and not on a device whose structures get no smaller.
//! - Skinned meshes' BLASes (renderer/pt_dynamic_skin.rs) are refitted and never come here.

use super::{SceneGeometryKey, SceneGraph, SharedSceneGpuResources};
use crate::gpu;
use std::collections::{HashMap, HashSet, VecDeque};

const MIB: u64 = 1 << 20;
/// Bytes of compacted structures made a frame unless the game says otherwise; 0 is off. On with
/// Bloom's Metal, where it was measured (tests/blas_compaction.rs). Off elsewhere: Vulkan and
/// Direct3D 12 have only run it on software devices, whose structures do not get smaller.
const DEFAULT_BUDGET: u64 = if cfg!(bloom_metal) { 32 * MIB } else { 0 };
/// Bytes of built structures at full size past which builds wait, unless the game says otherwise.
/// Measured with 2.2 GiB of them, 0.9 compacted, on an M1 Max (tests/blas_loading_peak.rs): a level
/// built 400,000 triangles a frame is whole as soon as without a limit, one built 2,000,000 a frame
/// a fifteenth later. Half of this costs a tenth to a quarter.
const DEFAULT_LIMIT: u64 = 512 * MIB;
/// Frames in a row that builds wait at most. A size comes two or three frames after its build.
const HELD_MOST: u32 = 8;
/// Frames until a structure that was copied is freed: those in flight.
const LEAVING: usize = 3;
const LOOKS: usize = 1024;
const COPIES: usize = 8;
const BATCH: u64 = 8 * MIB;
const PATIENCE: u32 = 30;
/// The least a copy must save: a memory page, or on Direct3D 12 the step structures are placed in.
const LEAST_SAVING: u64 = if cfg!(bloom_d3d12) {
    64 << 10
} else {
    16 << 10
};

/// Where a shared geometry's BLAS stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Compaction {
    /// Made without asking for its compacted size: stays as it is.
    #[default]
    No,
    /// Made asking for it.
    Asked,
    /// It is a compacted copy, of one that took `before` bytes.
    Done { before: u64 },
}

/// What a waiting entry turned out to be.
enum Look {
    /// Its mesh is gone, compacted already, or not worth a copy.
    Drop,
    /// The GPU has not given its size yet.
    Unknown,
    Known {
        now: u64,
        compacted: u64,
    },
}

struct Ready<K> {
    key: K,
    saving: u64,
    compacted: u64,
}

struct Queue<K> {
    waiting: VecDeque<K>,
    ready: VecDeque<Ready<K>>,
    /// Frames since something was ready with nothing copied.
    patience: u32,
    /// Bytes of all structures whose size came, and what copying them saves.
    known: u64,
    saves: u64,
}

impl<K> Default for Queue<K> {
    fn default() -> Self {
        Self {
            waiting: VecDeque::new(),
            ready: VecDeque::new(),
            patience: 0,
            known: 0,
            saves: 0,
        }
    }
}

impl<K> Queue<K> {
    /// Looks at the next `LOOKS` waiting entries.
    fn collect(&mut self, mut look: impl FnMut(&K) -> Look) {
        for _ in 0..self.waiting.len().min(LOOKS) {
            let Some(key) = self.waiting.pop_front() else {
                return;
            };
            match look(&key) {
                Look::Drop => {}
                Look::Unknown => self.waiting.push_back(key),
                Look::Known { now, compacted } => {
                    let saving = now.saturating_sub(compacted);
                    self.known += now;
                    if worth(now, saving) {
                        self.saves += saving;
                        self.ready.push_back(Ready {
                            key,
                            saving,
                            compacted,
                        });
                    }
                }
            }
        }
    }

    /// Whether copies give memory back on this device, as far as is known.
    fn pays(&self) -> bool {
        self.saves * 10 >= self.known
    }

    /// What to copy this frame. `due`: the TLAS is built this frame whatever this gives. `all`:
    /// builds wait, so everything that is ready.
    fn take(&mut self, budget: u64, due: bool, all: bool) -> Vec<K> {
        if all {
            self.patience = 0;
            return self.ready.drain(..).map(|r| r.key).collect();
        }
        if self.ready.is_empty() {
            return Vec::new();
        }
        self.patience += 1;
        let saving: u64 = self.ready.iter().map(|r| r.saving).sum();
        if !due && saving < BATCH && self.patience < PATIENCE {
            return Vec::new();
        }
        self.patience = 0;
        let mut bytes = 0;
        let mut taken = Vec::new();
        while let Some(next) = self.ready.front() {
            if taken.len() == COPIES || (!taken.is_empty() && bytes + next.compacted > budget) {
                break;
            }
            bytes += next.compacted;
            taken.extend(self.ready.pop_front().map(|r| r.key));
        }
        taken
    }

    fn len(&self) -> usize {
        self.waiting.len() + self.ready.len()
    }
}

fn worth(now: u64, saving: u64) -> bool {
    saving >= LEAST_SAVING && saving * 10 >= now
}

pub(super) struct State {
    budget: u64,
    limit: u64,
    queue: Queue<SceneGeometryKey>,
    /// Bytes copied from in the last frames, this one's first: perhaps not freed yet.
    leaving: [u64; LEAVING],
    /// Frames in a row that builds have waited.
    held: u32,
}

impl Default for State {
    fn default() -> Self {
        Self {
            budget: DEFAULT_BUDGET,
            limit: DEFAULT_LIMIT,
            queue: Queue::default(),
            leaving: [0; LEAVING],
            held: 0,
        }
    }
}

impl State {
    /// What a BLAS made now is.
    pub(super) fn of_new(&self) -> Compaction {
        if self.budget == 0 {
            Compaction::No
        } else {
            Compaction::Asked
        }
    }

    /// The builds of `keys` are recorded.
    pub(super) fn built(
        &mut self,
        keys: &HashSet<SceneGeometryKey>,
        shared: &HashMap<SceneGeometryKey, SharedSceneGpuResources>,
    ) {
        let asked = |key: &&SceneGeometryKey| {
            shared
                .get(key)
                .is_some_and(|r| r.compaction == Compaction::Asked)
        };
        self.queue.waiting.extend(keys.iter().filter(asked));
    }

    pub(super) fn clear(&mut self) {
        self.queue = Queue::default();
        self.held = 0;
    }

    /// Whether this frame's builds wait for memory to come back. Asked once a frame with builds.
    pub(super) fn holds(
        &mut self,
        shared: &HashMap<SceneGeometryKey, SharedSceneGpuResources>,
    ) -> bool {
        let on = self.budget != 0 && self.limit != 0 && self.queue.pays();
        let full = || {
            let ready = self.queue.ready.iter().map(|r| &r.key);
            let built = self.queue.waiting.iter().chain(ready);
            built
                .filter_map(|key| shared.get(key))
                .filter(|r| r.compaction == Compaction::Asked)
                .filter_map(|r| r.blas.as_ref())
                .map(gpu::Blas::size)
                .chain(self.leaving)
                .sum::<u64>()
        };
        let over = on && full() >= self.limit;
        self.hold(over)
    }

    fn hold(&mut self, over: bool) -> bool {
        self.held = if over { self.held.saturating_add(1) } else { 0 };
        over && self.held <= HELD_MOST
    }
}

fn look(resources: Option<&SharedSceneGpuResources>) -> Look {
    let Some(resources) = resources.filter(|r| r.compaction == Compaction::Asked) else {
        return Look::Drop;
    };
    let Some(blas) = resources.blas.as_ref() else {
        return Look::Drop;
    };
    blas.compacted_size()
        .map_or(Look::Unknown, |compacted| Look::Known {
            now: blas.size(),
            compacted,
        })
}

/// The static meshes' built BLASes now (a shared one once), in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StaticBlasMemory {
    pub count: usize,
    pub bytes: u64,
    /// Of those, the compacted ones, and what they took before.
    pub compacted: usize,
    pub compacted_bytes: u64,
    pub compacted_before: u64,
    /// Built ones that wait for their size or their turn.
    pub waiting: usize,
}

impl SceneGraph {
    /// Bytes of compacted BLASes made a frame at most (and at least one BLAS); 0 turns compaction
    /// off. A BLAS made while it is off is never compacted, so set it before a level loads.
    pub fn set_blas_compaction_budget(&mut self, bytes: u64) {
        self.blas_compaction.budget = bytes;
    }

    /// While a level loads, builds wait when this many bytes of built BLASes are still at full size
    /// (one frame's builds go past it at most); 0: they never wait. Nothing without compaction.
    pub fn set_blas_loading_limit(&mut self, bytes: u64) {
        self.blas_compaction.limit = bytes;
    }

    /// It asks every structure for its size: for a readout, not for every frame.
    pub fn static_blas_memory(&self) -> StaticBlasMemory {
        let mut sum = StaticBlasMemory {
            waiting: self.blas_compaction.queue.len(),
            ..Default::default()
        };
        for resources in self.shared_gpu_resources.values() {
            let Some(blas) = resources.blas.as_ref() else {
                continue;
            };
            let bytes = blas.size();
            sum.count += 1;
            sum.bytes += bytes;
            if let Compaction::Done { before } = resources.compaction {
                sum.compacted += 1;
                sum.compacted_bytes += bytes;
                sum.compacted_before += before;
            }
        }
        sum
    }

    /// Copies what is ready, within the frame's budget, and gives the copies to their nodes. True
    /// when it did: the TLAS must then be built in this encoder, with every instance set again
    /// (the old structures live as long as it names them). `due`: it is built in any case.
    pub(crate) fn compact_blases(&mut self, encoder: &mut gpu::CommandEncoder, due: bool) -> bool {
        let State {
            budget,
            limit,
            queue,
            leaving,
            ..
        } = &mut self.blas_compaction;
        leaving.rotate_right(1);
        leaving[0] = 0;
        let all = *limit != 0 && !self.pending_blas_builds.is_empty();
        if *budget == 0 || queue.len() == 0 {
            return false;
        }
        let shared = &mut self.shared_gpu_resources;
        queue.collect(|key| look(shared.get(key)));
        let mut copies = HashMap::new();
        for key in queue.take(*budget, due, all) {
            // (looked at again: it may have gone, or come back unbuilt, since its size was read)
            let Some(resources) = shared
                .get_mut(&key)
                .filter(|r| r.compaction == Compaction::Asked)
            else {
                continue;
            };
            let Some(old) = resources.blas.as_ref() else {
                continue;
            };
            match encoder.compact_blas(old) {
                Ok(copy) => {
                    let before = old.size();
                    leaving[0] += before;
                    resources.compaction = Compaction::Done { before };
                    resources.blas = Some(copy.clone());
                    copies.insert(key, copy);
                }
                Err(gpu::CompactBlasError::NotReady) => queue.waiting.push_back(key),
                Err(_) => {}
            }
        }
        if copies.is_empty() {
            return false;
        }
        for (_, node) in self.nodes.iter_mut() {
            let copy = node.gpu_resource_key.and_then(|key| copies.get(&key));
            if let (Some(blas), Some(copy)) = (node.blas.as_mut(), copy) {
                *blas = copy.clone();
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn halves(now: u64) -> Look {
        Look::Known {
            now,
            compacted: now / 2,
        }
    }

    fn queue(sizes: &[u64]) -> Queue<u64> {
        let mut queue = Queue::default();
        queue.waiting.extend(sizes);
        queue
    }

    #[test]
    fn a_frame_copies_its_budget_and_at_least_one() {
        let mut q = queue(&[100 * MIB, 20 * MIB, 20 * MIB, 20 * MIB]);
        q.collect(|&size| halves(size));
        // 50 MiB, over the budget, goes alone; then as many as fit in 25.
        assert_eq!(q.take(25 * MIB, false, false), [100 * MIB]);
        assert_eq!(q.take(25 * MIB, false, false), [20 * MIB, 20 * MIB]);
        assert_eq!(q.take(25 * MIB, false, false), [20 * MIB]);
        assert!(q.take(25 * MIB, false, false).is_empty());
        let mut many = queue(&[MIB; 40]);
        many.collect(|&size| halves(size));
        assert_eq!(many.take(1 << 40, true, false).len(), COPIES);
    }

    #[test]
    fn a_small_saving_waits_for_company_or_for_a_tlas_build() {
        let mut q = queue(&[MIB]);
        q.collect(|&size| halves(size));
        for _ in 1..PATIENCE {
            assert!(q.take(32 * MIB, false, false).is_empty());
        }
        assert_eq!(q.take(32 * MIB, false, false), [MIB]);
        let mut q = queue(&[MIB]);
        q.collect(|&size| halves(size));
        assert_eq!(q.take(32 * MIB, true, false), [MIB]);
    }

    #[test]
    fn unknown_sizes_wait_and_what_is_gone_or_saves_little_is_dropped() {
        let mut q = queue(&[1, 2, 3, 4]);
        q.collect(|&key| match key {
            1 => Look::Drop,
            2 => Look::Unknown,
            // under a tenth
            3 => Look::Known {
                now: 100 * MIB,
                compacted: 91 * MIB,
            },
            // under a page
            _ => Look::Known {
                now: 20 << 10,
                compacted: 5 << 10,
            },
        });
        assert_eq!((q.waiting.len(), q.ready.len()), (1, 0));
        assert_eq!(q.waiting[0], 2);
    }

    #[test]
    fn a_frame_looks_at_a_bounded_number_and_comes_round_to_all() {
        let mut q = queue(&(0..LOOKS as u64 * 2).collect::<Vec<_>>());
        let mut seen = HashSet::new();
        for _ in 0..2 {
            let mut looks = 0;
            q.collect(|&key| {
                looks += 1;
                seen.insert(key);
                Look::Unknown
            });
            assert_eq!(looks, LOOKS);
        }
        assert_eq!(seen.len(), LOOKS * 2);
    }

    #[test]
    fn with_builds_waiting_a_frame_copies_all_that_is_ready() {
        let mut q = queue(&[100 * MIB; 20]);
        q.collect(|&size| halves(size));
        assert_eq!(q.take(MIB, false, true).len(), 20);
        assert!(q.take(MIB, false, true).is_empty());
    }

    #[test]
    fn copies_pay_until_the_sizes_say_otherwise() {
        let mut q = queue(&[MIB]);
        assert!(q.pays());
        q.collect(|&now| Look::Known {
            now,
            compacted: now,
        });
        assert!(!q.pays());
        q.waiting.push_back(MIB);
        q.collect(|&size| halves(size));
        assert!(q.pays());
    }

    #[test]
    fn builds_wait_a_bounded_time() {
        let mut state = State::default();
        for _ in 0..HELD_MOST {
            assert!(state.hold(true));
        }
        // No size came: builds go on as if there were no limit, until the bytes have fallen.
        for _ in 0..100 {
            assert!(!state.hold(true));
        }
        assert!(!state.hold(false));
        assert!(state.hold(true));
    }
}
