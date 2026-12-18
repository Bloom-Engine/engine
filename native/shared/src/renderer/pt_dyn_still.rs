//! A skinned mesh that did not move keeps last frame's ray-scene geometry (issue 375).
//!
//! Every skinned mesh drawn is skinned into its megabuffer window by a compute pass (`cs_skin`,
//! `pt_dynamic_skin.rs`) and its BLAS refitted, every frame. What `cs_skin` writes depends on
//! exactly these, and nothing else:
//!
//! - the joint matrices the mesh's vertices point at: the model's palette, which a skinned draw
//!   copies into `Still::pose` when it is drawn (the frame's joint data is gone by the time the
//!   rays are built);
//! - the skinning method, which can change when only the camera moves,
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

/// The material name of a skinned model's ray-scene proxy: a coarse copy of the figure, on the
/// same skeleton, that only the ray scene draws (`draw_model_cached_skinned`). With one in a
/// model, the model's other meshes stay out of the ray scene; without, every mesh is in it.
pub const RAY_PROXY_MATERIAL: &str = "_ray_proxy";
use std::sync::atomic::{AtomicU64, Ordering};

/// What a window was last skinned from.
pub(super) struct StillKey {
    cor: bool,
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
    pub(super) cor: bool,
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
    /// The ray-scene cut (`set_ray_skin_cut`): past `cut_far` metres from the camera, or behind it
    /// past `cut_behind`, a window keeps its last pose and moves with its body. 0: off.
    pub(super) cut_far: f32,
    pub(super) cut_behind: f32,
    /// Posing in turns (`set_ray_skin_turns`): past `turn_from` metres a window is posed one frame
    /// in `turn_every`, its turn staggered by window, and held as past the cut in between. 0: off.
    pub(super) turn_from: f32,
    pub(super) turn_every: u32,
    /// Frames since the start, for the turns.
    frame: u32,
    /// This frame's camera: where it is and where it looks.
    eye: ([f32; 3], [f32; 3]),
    /// This frame, by slot: the TLAS instance transform, rows of 3×4 (identity unless cut).
    transforms: Vec<[f32; 12]>,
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
    } else if last.cor != now.cor {
        "skinning"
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

/// An instance transform that moves nothing.
pub(super) const IDENTITY_ROWS: [f32; 12] =
    [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

/// Whether nothing that feeds `cs_skin` changed: the same pose, model, source, window and
/// megabuffer contents as when the window was last skinned.
pub(super) fn unchanged(last: &StillKey, now: &Inputs<'_>, pose: &[[[f32; 4]; 4]]) -> bool {
    same_window(last, now) && last.model == *now.model && last.pose.as_slice() == pose
}

/// The window still holds what it was skinned into: same source, megabuffer, place and size, and
/// no rewrite of the megabuffers since. What a cut window needs to be kept at its last pose.
fn same_window(last: &StillKey, now: &Inputs<'_>) -> bool {
    last.cor == now.cor
        && last.written == now.written
        && last.v_base == now.v_base
        && last.v_count == now.v_count
        && last.source == *now.source
        && last.geometry == *now.geometry
}

/// Whether a body at `centre` is past the cut: farther than `far` from the eye, or behind it
/// (`look` its direction) farther than `behind`. 0 turns either off.
pub(super) fn is_cut(far: f32, behind: f32, eye: ([f32; 3], [f32; 3]), centre: [f32; 3]) -> bool {
    let d = [
        centre[0] - eye.0[0],
        centre[1] - eye.0[1],
        centre[2] - eye.0[2],
    ];
    let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let ahead = d[0] * eye.1[0] + d[1] * eye.1[1] + d[2] * eye.1[2];
    (far > 0.0 && distance > far) || (behind > 0.0 && ahead < 0.0 && distance > behind)
}

/// Whether it is window `turn`'s frame to be posed, one in `every`: neighbouring windows take
/// neighbouring frames, so the work is spread evenly.
pub(super) fn is_turn(frame: u32, turn: usize, every: u32) -> bool {
    every <= 1 || frame.wrapping_add(turn as u32) % every == 0
}

/// Where a palette puts the body: the mean translation of its matrices. The whole skeleton moved
/// by t moves every skinning matrix's translation by t.
fn palette_centre(pose: &[[[f32; 4]; 4]]) -> [f32; 3] {
    if pose.is_empty() {
        return [0.0; 3];
    }
    let mut c = [0.0f32; 3];
    for m in pose {
        for (k, c) in c.iter_mut().enumerate() {
            *c += m[3][k];
        }
    }
    c.map(|v| v / pose.len() as f32)
}

/// Column-major, as the model matrices: `a * b`.
fn mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for (c, column) in out.iter_mut().enumerate() {
        for (r, v) in column.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[k][r] * b[c][k]).sum();
        }
    }
    out
}

fn point(m: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for (r, v) in out.iter_mut().enumerate() {
        *v = m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r];
    }
    out
}

/// The inverse of an affine matrix (a model matrix), or None when its 3×3 part is singular.
fn inverse_affine(m: &[[f32; 4]; 4]) -> Option<[[f32; 4]; 4]> {
    let a = |c: usize, r: usize| m[c][r];
    let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(2, 1) * a(1, 2))
        - a(1, 0) * (a(0, 1) * a(2, 2) - a(2, 1) * a(0, 2))
        + a(2, 0) * (a(0, 1) * a(1, 2) - a(1, 1) * a(0, 2));
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let mut out = [[0.0f32; 4]; 4];
    // The 3×3 inverse by cofactors, out[c][r] = cofactor(r, c) / det.
    for c in 0..3 {
        for r in 0..3 {
            let (c1, c2) = ((r + 1) % 3, (r + 2) % 3);
            let (r1, r2) = ((c + 1) % 3, (c + 2) % 3);
            out[c][r] = (a(c1, r1) * a(c2, r2) - a(c2, r1) * a(c1, r2)) * inv;
        }
    }
    let t = [m[3][0], m[3][1], m[3][2]];
    for r in 0..3 {
        out[3][r] = -(out[0][r] * t[0] + out[1][r] * t[1] + out[2][r] * t[2]);
    }
    out[3][3] = 1.0;
    Some(out)
}

/// Where the body is in the world. A skinned draw's palette already holds its placement
/// (`set_joint_matrices_scaled` bakes position, turn and scale into it), and `cs_skin` places
/// every weighted vertex by the palette alone: the model matrix only places vertices without a
/// weight. So the centre is the palette's own, and the model's only for a mesh without one.
fn body_centre(model: &[[f32; 4]; 4], pose: &[[[f32; 4]; 4]]) -> [f32; 3] {
    if pose.is_empty() {
        point(model, [0.0; 3])
    } else {
        palette_centre(pose)
    }
}

/// The instance transform of a window kept at the pose it was skinned in: the shift of the body's
/// centre. Its vertices are where the skin put them, in the world of then. (Applying the model
/// matrix's change as well moved a walking body twice as far as it went: its palette carries the
/// same move.) A mesh without a palette follows its model matrix.
pub(super) fn cut_transform(
    then: (&[[f32; 4]; 4], &[[[f32; 4]; 4]]),
    now: (&[[f32; 4]; 4], &[[[f32; 4]; 4]]),
) -> [[f32; 4]; 4] {
    if !now.1.is_empty() {
        let was = body_centre(then.0, then.1);
        let is = body_centre(now.0, now.1);
        let mut out = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        for k in 0..3 {
            out[3][k] = is[k] - was[k];
        }
        return out;
    }
    let Some(undo) = inverse_affine(then.0) else {
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
    };
    mul(now.0, &undo)
}

/// Rows of 3×4, as a TLAS instance takes them.
fn rows(m: &[[f32; 4]; 4]) -> [f32; 12] {
    let mut out = [0.0f32; 12];
    for r in 0..3 {
        for c in 0..4 {
            out[r * 4 + c] = m[c][r];
        }
    }
    out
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

/// Windows kept at their last pose by the cut (`set_ray_skin_cut`) since the last
/// `take_skins_cut`, apart from those kept because nothing changed.
static SKINS_CUT: AtomicU64 = AtomicU64::new(0);

/// The windows cut since the last call, and starts counting again.
pub fn take_skins_cut() -> u64 {
    SKINS_CUT.swap(0, Ordering::Relaxed)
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
    pub(super) fn begin(&mut self, windows: usize, eye: ([f32; 3], [f32; 3])) {
        self.kept.clear();
        self.kept.resize(windows, false);
        self.transforms.clear();
        self.transforms.resize(windows, IDENTITY_ROWS);
        self.eye = eye;
        self.frame = self.frame.wrapping_add(1);
    }

    /// Whether a window drawn with `model` and its palette at `pose` is held this frame: past the
    /// cut, or past the turns' distance and not its turn (`turn`: the window's place, staggering
    /// the turns).
    pub(super) fn cuts(&self, model: &[[f32; 4]; 4], pose: (u32, u32), turn: usize) -> bool {
        let turns = self.turn_from > 0.0 && self.turn_every > 1;
        if self.cut_far <= 0.0 && self.cut_behind <= 0.0 && !turns {
            return false;
        }
        let (from, len) = (pose.0 as usize, pose.1 as usize);
        let palette = self.pose_frame.get(from..from + len).unwrap_or(&[]);
        let centre = body_centre(model, palette);
        is_cut(self.cut_far, self.cut_behind, self.eye, centre)
            || (turns
                && !is_turn(self.frame, turn, self.turn_every)
                && is_cut(self.turn_from, 0.0, self.eye, centre))
    }

    /// Slot `i`'s TLAS instance transform this frame.
    pub(super) fn transform(&self, i: usize) -> [f32; 12] {
        self.transforms.get(i).copied().unwrap_or(IDENTITY_ROWS)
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
        cut: bool,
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
        let still = !off && keep(need_new, morphed, same);
        // Past the cut: kept at the pose it was skinned in, moved with its body, as long as the
        // window still holds that pose (`cut` comes without the periodic rebuild).
        let held = keys[at].as_ref().filter(|last| same_window(last, &now));
        let cut_kept = !off && !still && cut && !need_new && !morphed && held.is_some();
        let moved = held
            .filter(|_| cut_kept)
            .map(|last| rows(&cut_transform((&last.model, &last.pose), (now.model, pose))));
        let kept = still || cut_kept;
        #[cfg(test)]
        let why = match (&keys[at], off, need_new, morphed) {
            (_, true, _, _) => "off",
            (_, _, true, _) => "need-new",
            (_, _, _, true) => "morphed",
            (None, ..) => "no-key",
            _ if cut_kept => "cut",
            (Some(last), ..) => differs(last, &now, pose),
        };
        if !kept {
            if morphed {
                // Its source changes with weights this does not see: never a key to match.
                keys[at] = None;
            } else {
                let key = keys[at].get_or_insert_with(|| StillKey {
                    cor: now.cor,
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
                key.cor = now.cor;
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
        if let Some(rows) = moved {
            self.transforms[i] = rows;
            SKINS_CUT.fetch_add(1, Ordering::Relaxed);
        } else if kept {
            SKINS_KEPT.fetch_add(1, Ordering::Relaxed);
        }
        kept
    }
}

impl super::Renderer {
    /// The ray-scene cut for skinned meshes (opt-in): past `far` metres from the camera, or behind
    /// it past `behind`, a skinned mesh is not skinned again nor its BLAS refitted. It stays in the
    /// ray scene at the pose it was last skinned in, moved with its body each frame, so it still
    /// casts its traced shadow and bounce, from a pose up to that old. 0 turns either off (both 0,
    /// the default: no cut). A morphed mesh, a mesh's first frame and a new BLAS are never cut.
    pub fn set_ray_skin_cut(&mut self, far: f32, behind: f32) {
        self.pt_dyn_still.cut_far = far.max(0.0);
        self.pt_dyn_still.cut_behind = behind.max(0.0);
    }

    /// Posing skinned meshes in the ray scene in turns: past `from` metres from the camera (and
    /// short of the cut, past which nothing is posed), a skinned mesh is skinned and its BLAS
    /// refitted one frame in `every`, neighbours on different frames; in between it is held as
    /// past the cut, at its last pose moved with its body, a pose at most `every - 1` frames old.
    /// `from` 0 or `every` under 2 turns it off (the default). Morphed meshes, a mesh's first
    /// frame and a new BLAS are never held.
    pub fn set_ray_skin_turns(&mut self, from: f32, every: u32) {
        self.pt_dyn_still.turn_from = from.max(0.0);
        self.pt_dyn_still.turn_every = every.max(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cut_takes_bodies_far_off_or_behind_past_their_distances() {
        let eye = ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0]);
        // Off.
        assert!(!is_cut(0.0, 0.0, eye, [0.0, 0.0, 500.0]));
        // Far: past 30 m whichever way.
        assert!(is_cut(30.0, 0.0, eye, [0.0, 0.0, -31.0]));
        assert!(!is_cut(30.0, 0.0, eye, [0.0, 0.0, -29.0]));
        // Behind: past 8 m, only behind.
        assert!(is_cut(0.0, 8.0, eye, [0.0, 0.0, 9.0]));
        assert!(!is_cut(0.0, 8.0, eye, [0.0, 0.0, -9.0]));
        assert!(!is_cut(0.0, 8.0, eye, [0.0, 0.0, 7.0]));
    }

    #[test]
    fn a_cut_window_moves_with_its_body() {
        let id = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let at = |x: f32, z: f32| {
            let mut m = id;
            m[3] = [x, 0.0, z, 1.0];
            m
        };
        // Nothing moved: identity.
        assert_eq!(
            rows(&cut_transform((&id, &[id]), (&id, &[id]))),
            IDENTITY_ROWS
        );
        // A walking body: its model matrix and its palette (which holds its placement) carry the
        // same move, and it is moved once.
        let t = rows(&cut_transform(
            (&at(1.0, 2.0), &[at(1.0, 2.0)]),
            (&at(4.0, -1.0), &[at(4.0, -1.0)]),
        ));
        assert_eq!((t[3], t[7], t[11]), (3.0, 0.0, -3.0));
        // The model matrix alone moved: the skin places weighted vertices by the palette, so the
        // body did not move.
        let t = rows(&cut_transform(
            (&at(1.0, 2.0), &[id]),
            (&at(4.0, -1.0), &[id]),
        ));
        assert_eq!((t[3], t[7], t[11]), (0.0, 0.0, 0.0));
        // No palette: the model matrix's move.
        let t = rows(&cut_transform((&at(1.0, 2.0), &[]), (&at(4.0, -1.0), &[])));
        assert_eq!((t[3], t[7], t[11]), (3.0, 0.0, -3.0));
        // Moved by its joints, the model matrix the same: the joints' move.
        let t = rows(&cut_transform(
            (&id, &[at(0.0, 0.0), at(0.0, 1.0)]),
            (&id, &[at(2.0, 0.0), at(2.0, 1.0)]),
        ));
        assert_eq!((t[3], t[7], t[11]), (2.0, 0.0, 0.0));
        // A turned and scaled model matrix undoes and redoes exactly.
        let turned = [
            [0.0, 0.0, -2.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [5.0, 1.0, 3.0, 1.0],
        ];
        let undo = inverse_affine(&turned).expect("invertible");
        let back = mul(&turned, &undo);
        for (c, column) in back.iter().enumerate() {
            for (r, v) in column.iter().enumerate() {
                assert!((v - id[c][r]).abs() < 1e-5, "{c},{r}: {v}");
            }
        }
    }

    /// A body is where its palette puts it. Taking its model matrix's placement on top counted
    /// it twice: in a town 250 m from the origin every body, even one at the camera's feet, was
    /// some 500 m off and past any cut.
    #[test]
    fn a_body_near_the_eye_far_from_the_origin_is_not_cut() {
        let mut here = [[0.0f32; 4]; 4];
        for (k, column) in here.iter_mut().enumerate() {
            column[k] = 1.0;
        }
        here[3] = [-250.0, 20.0, -40.0, 1.0];
        let eye = ([-251.0, 21.5, -38.0], [0.0, 0.0, -1.0]);
        let centre = body_centre(&here, &[here, here]);
        assert!(!is_cut(12.0, 3.0, eye, centre), "centre {centre:?}");
        assert!(is_cut(1.0, 0.0, eye, centre));
    }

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
