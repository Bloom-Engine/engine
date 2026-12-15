//! A skinned mesh that did not move keeps last frame's ray-scene geometry (issue 375).
//!
//! Every skinned mesh drawn is skinned into its megabuffer window by a compute pass (`cs_skin`,
//! `pt_dynamic_skin.rs`) and its BLAS refitted, every frame. What `cs_skin` writes depends on
//! exactly these, and nothing else:
//!
//! - the joint matrices the mesh's vertices point at: the model's palette, which a skinned draw
//!   copies into `Still::pose` when it is drawn (the frame's joint data is gone by the time the
//!   rays are built);
//! - the model matrix (the rare vertices with no weight);
//! - the source vertices: the cached mesh's buffer, or an instance's own morphed copy when its
//!   morph weights are not all zero (`morph.rs`). A morphed copy changes with the weights, which
//!   this does not follow, so **a morphed mesh is never kept**;
//! - the window it writes to: the megabuffer, where in it, and whether anything else wrote there
//!   since (a re-upload of the dynamic geometry, a new layout of the ray-scene skin pool, a new
//!   occupant of a pool window).
//!
//! Cloth and wind sway (`setModelClothWind*`) move vertices only in the raster vertex shader:
//! `cs_skin` never sees them, so the ray scene has the skinned pose without them either way.
//!
//! When all of these are what they were the last time the window was skinned, the window holds
//! the same vertices and its BLAS was built or refitted from them: the pre-skin and the refit are
//! skipped and the BLAS is used as it is. The first frame of a window, a BLAS made afresh (a new
//! mesh in the slot, a new pool occupant, an idle window's BLAS dropped by the pool, and the
//! staggered full rebuild every `DYN_BLAS_REBUILD_INTERVAL` frames) always skin and build.
//! `BLOOM_PT_SKIN_STILL=0` turns this off.

use crate::gpu;
use std::sync::atomic::{AtomicU64, Ordering};

/// What a window was last skinned from.
pub(super) struct StillKey {
    pose: Vec<[[f32; 4]; 4]>,
    model: [[f32; 4]; 4],
    source: gpu::Buffer,
    geometry: gpu::Buffer,
    v_base: u32,
    v_count: u32,
    /// The megabuffers' write generation then (`Still::written` and the pool's layouts).
    written: (u64, u64),
}

/// What a window is to be skinned from this frame (`pose`: start and length in `pose_frame`).
pub(super) struct Inputs<'a> {
    pub(super) pose: (u32, u32),
    pub(super) model: &'a [[f32; 4]; 4],
    pub(super) source: &'a gpu::Buffer,
    pub(super) geometry: &'a gpu::Buffer,
    pub(super) v_base: u32,
    pub(super) v_count: u32,
    pub(super) written: (u64, u64),
}

/// Per window, what it was last skinned from, and this frame's choices.
#[derive(Default)]
pub(super) struct Still {
    /// By slot, for windows laid out each frame.
    own: Vec<Option<StillKey>>,
    /// By pool window, with the ray-scene skin pool.
    pooled: Vec<Option<StillKey>>,
    /// This frame, by slot: the window is kept as it is (no pre-skin, no BLAS build).
    pub(super) kept: Vec<bool>,
    /// Re-uploads of the dynamic geometry: every window laid out from scratch.
    pub(super) written: u64,
    /// Off for the tests that compare with and without.
    pub(super) off: bool,
    /// The palettes of this frame's skinned draws, copied when drawn: the frame's joint data is
    /// gone by the time the ray scene is built. Moved to `pose_frame` with the draws.
    pub(super) pose: Vec<[[f32; 4]; 4]>,
    pose_frame: Vec<[[f32; 4]; 4]>,
    /// Why each decision of the tests went as it did, for their failure messages.
    #[cfg(test)]
    pub(super) why: Vec<&'static str>,
}

/// The first input that differs from the key, or "same".
#[cfg(test)]
fn differs(last: &StillKey, now: &Inputs<'_>, pose: &[[[f32; 4]; 4]]) -> &'static str {
    if last.written != now.written {
        "written"
    } else if last.v_base != now.v_base || last.v_count != now.v_count {
        "window"
    } else if last.model != *now.model {
        "model"
    } else if last.pose.as_slice() != pose {
        "pose"
    } else if last.source != *now.source {
        "source"
    } else if last.geometry != *now.geometry {
        "geometry"
    } else {
        "same"
    }
}

/// Whether nothing that feeds `cs_skin` changed: the same pose, model, source, window and
/// megabuffer contents as when the window was last skinned.
pub(super) fn unchanged(last: &StillKey, now: &Inputs<'_>, pose: &[[[f32; 4]; 4]]) -> bool {
    last.written == now.written
        && last.v_base == now.v_base
        && last.v_count == now.v_count
        && last.model == *now.model
        && last.pose.as_slice() == pose
        && last.source == *now.source
        && last.geometry == *now.geometry
}

/// The rule, apart from the comparison: a window is kept only when it was skinned before into
/// the BLAS it has, that BLAS is not made afresh this frame, the mesh is not morphed, and nothing
/// that feeds the pre-skin changed.
pub(super) fn keep(need_new: bool, morphed: bool, same: Option<bool>) -> bool {
    !need_new && !morphed && same == Some(true)
}

/// Windows kept since the last `take_skins_kept`: the renderer's own count, printed on
/// `BLOOM_PASS_STATS`' rays line (`app_services::device_info`). Here, not in `gpu::`, so that
/// nothing in the GPU layer is fed by the renderer (issue 416).
static SKINS_KEPT: AtomicU64 = AtomicU64::new(0);

/// The windows kept since the last call, and starts counting again.
pub fn take_skins_kept() -> u64 {
    SKINS_KEPT.swap(0, Ordering::Relaxed)
}

fn off_by_env() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("BLOOM_PT_SKIN_STILL").is_ok_and(|v| v.trim() == "0"))
}

impl Still {
    /// A draw's palette: where it is in this frame's list.
    pub(super) fn add_pose(&mut self, pose: &[[[f32; 4]; 4]]) -> (u32, u32) {
        let start = self.pose.len();
        self.pose.extend_from_slice(pose);
        (start as u32, pose.len() as u32)
    }

    /// With the frame's draws: their palettes move along, and the next frame's start empty.
    pub(super) fn take_poses(&mut self) {
        std::mem::swap(&mut self.pose, &mut self.pose_frame);
        self.pose.clear();
    }

    /// Whether slot `i` is kept as it was this frame.
    pub(super) fn kept(&self, i: usize) -> bool {
        self.kept.get(i).copied().unwrap_or(false)
    }

    /// At the start of a frame's windows.
    pub(super) fn begin(&mut self, windows: usize) {
        self.kept.clear();
        self.kept.resize(windows, false);
    }

    fn keys(&mut self, pooled: bool) -> &mut Vec<Option<StillKey>> {
        if pooled {
            &mut self.pooled
        } else {
            &mut self.own
        }
    }

    /// Decides slot `i` (its key at `at`, by slot or pool window), and remembers what it will
    /// be skinned from if it is not kept.
    pub(super) fn decide(
        &mut self,
        i: usize,
        pooled: bool,
        at: usize,
        need_new: bool,
        morphed: bool,
        now: Inputs<'_>,
    ) -> bool {
        let off = self.off || off_by_env();
        let (from, len) = (now.pose.0 as usize, now.pose.1 as usize);
        let pose_frame = std::mem::take(&mut self.pose_frame);
        let pose = pose_frame.get(from..from + len).unwrap_or(&[]);
        let keys = self.keys(pooled);
        if keys.len() <= at {
            keys.resize_with(at + 1, || None);
        }
        let same = keys[at].as_ref().map(|last| unchanged(last, &now, pose));
        let kept = !off && keep(need_new, morphed, same);
        #[cfg(test)]
        let why = match (&keys[at], off, need_new, morphed) {
            (_, true, _, _) => "off",
            (_, _, true, _) => "need-new",
            (_, _, _, true) => "morphed",
            (None, ..) => "no-key",
            (Some(last), ..) => differs(last, &now, pose),
        };
        if !kept {
            if morphed {
                // Its source changes with weights this does not see: never a key to match.
                keys[at] = None;
            } else {
                let key = keys[at].get_or_insert_with(|| StillKey {
                    pose: Vec::new(),
                    model: *now.model,
                    source: now.source.clone(),
                    geometry: now.geometry.clone(),
                    v_base: now.v_base,
                    v_count: now.v_count,
                    written: now.written,
                });
                key.pose.clear();
                key.pose.extend_from_slice(pose);
                key.model = *now.model;
                key.source = now.source.clone();
                key.geometry = now.geometry.clone();
                key.v_base = now.v_base;
                key.v_count = now.v_count;
                key.written = now.written;
            }
        }
        self.pose_frame = pose_frame;
        #[cfg(test)]
        self.why.push(why);
        self.kept[i] = kept;
        if kept {
            SKINS_KEPT.fetch_add(1, Ordering::Relaxed);
        }
        kept
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rule_keeps_only_an_unchanged_window_with_its_blas() {
        // Unchanged, with its BLAS: kept.
        assert!(keep(false, false, Some(true)));
        // A joint moved (or anything else that feeds the pre-skin): skinned and refitted.
        assert!(!keep(false, false, Some(false)));
        // The first frame of a window: no key yet.
        assert!(!keep(false, false, None));
        // A BLAS made afresh (new mesh or occupant, an idle drop, the periodic rebuild).
        assert!(!keep(true, false, Some(true)));
        // Morphed: never kept.
        assert!(!keep(false, true, Some(true)));
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "pt_dyn_still_tests.rs"]
mod gpu_tests;
