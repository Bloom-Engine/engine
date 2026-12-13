//! EN-064 — the procedural half of a character rig, applied on top of the
//! EN-028 mixer's sampled pose:
//!
//! 1. **Blend partners**: up to `BLEND_SLOTS` extra clips mixed into the base
//!    clip by weight, phase-locked to it (a strafe blend space: forward as
//!    the base, left/right/back as partners).
//! 2. **Joint rotations**: up to `ROT_SLOTS` joints turned about a
//!    model-space axis after sampling (an aim offset spread over the spine).
//! 3. **Two-bone IK**: up to `IK_SLOTS` chains (hand, forearm, upper arm)
//!    pulled to a model-space target, with an optional pole for the elbow.
//!
//! All of it is per-instance state the game restates when it changes; the
//! solve runs inside `advance_and_update`, after the masked layer and before
//! the skinning matrices are built. Everything here is model space: the
//! space `jointWorld` reports, before the scale / position / yaw handed to
//! `animUpdate`.
//!
//! The maths is plain `f32` arrays so this module compiles with or without
//! `models3d` and can be unit-tested without a GLB.

pub const BLEND_SLOTS: usize = 3;
// (24 for a hand closing on what it holds: two joints of four fingers, on top of spine and limb
// offsets; 32 since the face work: neck, head and look-at on top of that.)
pub const ROT_SLOTS: usize = 32;
// (2 for a pair of hands; 4 since a climber's feet are set against the wall as well: slots 2 and 3 are
// free for whoever asks, and an instance that sets none of them is posed as before.)
pub const IK_SLOTS: usize = 4;
/// Foot locks (`FootSlot`): two for a biped, four for a quadruped.
pub const FOOT_SLOTS: usize = 4;
/// Clips whose clock the game drives by a rate of its own (`ClipRate`).
pub const RATE_SLOTS: usize = 2;

#[derive(Clone, Copy)]
pub struct BlendSlot {
    /// `< 0` = unused.
    pub clip: i32,
    pub weight: f32,
    /// `>= 0`: this partner belongs to that base clip and to nothing else
    /// (a walk and its run). It is mixed into that clip's own pose wherever
    /// the clip is on the base track, current or fading out, and at that
    /// track's phase: the pair crossfades to an idle as one gait. `< 0`
    /// (the default): mixed over the whole base track at the current
    /// clip's phase, as before.
    pub of: i32,
    /// Added to the base clip's phase before this partner is sampled (0..1):
    /// a run whose cycle starts on the other foot, or a few frames later,
    /// than the walk it is mixed with.
    pub phase: f32,
    /// The partner's cycles for one of the base clip's (1 by default): a
    /// walk clip of four strides mixed with a run clip of two strides is 2.
    /// Sampled at `base_phase * cycles + phase`.
    pub cycles: f32,
}

/// A foot kept where it stands. While `planted`, the end joint is held at the
/// WORLD point (x, z) it had when the plant began; the height stays the
/// clip's. The world comes from `FootPlace`, restated each frame.
#[derive(Clone, Copy)]
pub struct FootSlot {
    /// The END joint (ankle, fetlock); parent and grandparent bend. `< 0` = unused.
    pub end: i32,
    pub planted: bool,
    /// World metres the clip's foot may be from the held point before the
    /// hold gives way (the foot then steps to where the clip has it).
    pub max_dist: f32,
    /// Seconds a released foot takes to rejoin the clip.
    pub blend: f32,
    /// World metres a foot that gave way lifts at the middle of its step
    /// (0 for a release at the end of a contact, which is already a lift).
    pub lift: f32,
    // ---- state
    pub locked: bool,
    pub lock: [f32; 2],
    pub lock_yaw: f32,
    /// The held point less the clip's, at the release (world x, z), and the
    /// turn; eased out over `blend`.
    pub off: [f32; 2],
    pub off_yaw: f32,
    pub off_lift: f32,
    pub rel_t: f32,
    pub off_on: bool,
    /// The release under way is a give-way (the foot is stepping to catch
    /// up): it runs to its end before the foot can be planted again. A foot
    /// let go by the game and planted again while it eases comes down where
    /// it is.
    pub gave: bool,
    /// Radians (0: off, the default). A planted foot set to pivot does not give
    /// way when the body turns past it: it turns on the spot where it stands,
    /// never more than this far from the body's heading (a start or a turn on
    /// the spot, the heel round on the ball of the foot). Its reach still lets
    /// it go.
    pub pivot: f32,
}

impl FootSlot {
    pub const OFF: FootSlot = FootSlot {
        end: -1,
        planted: false,
        max_dist: 0.2,
        blend: 0.15,
        lift: 0.0,
        locked: false,
        lock: [0.0; 2],
        lock_yaw: 0.0,
        off: [0.0; 2],
        off_yaw: 0.0,
        off_lift: 0.0,
        rel_t: 0.0,
        off_on: false,
        gave: false,
        pivot: 0.0,
    };
}

/// Where the model stands this frame: what the game hands `animUpdate`, said
/// once more for the foot locks (which hold WORLD points), and the frame's
/// real dt (the dt of `animUpdate` is often scaled by a play rate).
#[derive(Clone, Copy)]
pub struct FootPlace {
    /// Set by the game since the last update. An update without it lets
    /// every foot go at once (no place, no world).
    pub fresh: bool,
    pub dt: f32,
    pub scale: f32,
    pub pos: [f32; 3],
    pub yaw: f32,
}

/// A base clip whose clock runs at `rate` (seconds of clip per second of
/// the `dt` handed to the update) wherever it is on the base track, in
/// place of the speed given to `anim_play`: the gait's clock stops with the
/// character while an idle fades in over it at its own speed.
#[derive(Clone, Copy)]
pub struct ClipRate {
    /// `< 0` = unused.
    pub clip: i32,
    pub rate: f32,
}

#[derive(Clone, Copy)]
pub struct RotSlot {
    /// `< 0` = unused.
    pub joint: i32,
    pub axis: [f32; 3],
    pub angle: f32,
}

#[derive(Clone, Copy)]
pub struct IkSlot {
    /// The END joint (hand / foot); its parent and grandparent are the chain.
    /// `< 0` = unused.
    pub end: i32,
    pub target: [f32; 3],
    pub weight: f32,
    /// Restore the end joint's pre-solve model-space rotation afterwards, so
    /// a hand keeps the grip the clip gave it instead of turning with the arm.
    pub keep_end_rotation: bool,
    pub pole: [f32; 3],
    pub pole_on: bool,
}

#[derive(Clone)]
pub struct AnimRig {
    pub blends: [BlendSlot; BLEND_SLOTS],
    pub rots: [RotSlot; ROT_SLOTS],
    pub iks: [IkSlot; IK_SLOTS],
    pub feet: [FootSlot; FOOT_SLOTS],
    pub place: FootPlace,
    pub rates: [ClipRate; RATE_SLOTS],
    /// How far the foot locks have let the hips down (model units), eased.
    pub drop: f32,
}

impl Default for AnimRig {
    fn default() -> Self {
        Self {
            blends: [BlendSlot {
                clip: -1,
                weight: 0.0,
                of: -1,
                phase: 0.0,
                cycles: 1.0,
            }; BLEND_SLOTS],
            rots: [RotSlot {
                joint: -1,
                axis: [0.0, 1.0, 0.0],
                angle: 0.0,
            }; ROT_SLOTS],
            iks: [IkSlot {
                end: -1,
                target: [0.0; 3],
                weight: 0.0,
                keep_end_rotation: false,
                pole: [0.0; 3],
                pole_on: false,
            }; IK_SLOTS],
            feet: [FootSlot::OFF; FOOT_SLOTS],
            place: FootPlace {
                fresh: false,
                dt: 0.0,
                scale: 1.0,
                pos: [0.0; 3],
                yaw: 0.0,
            },
            rates: [ClipRate {
                clip: -1,
                rate: 1.0,
            }; RATE_SLOTS],
            drop: 0.0,
        }
    }
}

impl AnimRig {
    /// True when nothing after the blend stage is active (the common case for
    /// every enemy): lets the caller skip the FK passes entirely.
    pub fn has_post(&self) -> bool {
        self.rots.iter().any(|r| r.joint >= 0 && r.angle != 0.0)
            || self.iks.iter().any(|k| k.end >= 0 && k.weight > 0.0)
    }

    /// True when a foot lock is set (they run after `apply_post`).
    pub fn has_feet(&self) -> bool {
        self.feet.iter().any(|f| f.end >= 0)
    }

    /// The rate the game set for `clip`'s clock, if any.
    pub fn rate_of(&self, clip: usize) -> Option<f32> {
        self.rates
            .iter()
            .find(|r| r.clip >= 0 && r.clip as usize == clip)
            .map(|r| r.rate)
    }
}

// ---- small vector / quaternion kit (xyzw quaternions) ------------------------

type V3 = [f32; 3];
type Q = [f32; 4];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
fn norm(a: V3) -> V3 {
    let l = len(a);
    if l > 1e-8 {
        mul(a, 1.0 / l)
    } else {
        [0.0; 3]
    }
}
fn qmul(a: Q, b: Q) -> Q {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}
fn qconj(a: Q) -> Q {
    [-a[0], -a[1], -a[2], a[3]]
}
fn qnorm(a: Q) -> Q {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]).sqrt();
    if l > 1e-8 {
        [a[0] / l, a[1] / l, a[2] / l, a[3] / l]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}
fn qrot(q: Q, v: V3) -> V3 {
    let u = [q[0], q[1], q[2]];
    let t = mul(cross(u, v), 2.0);
    add(add(v, mul(t, q[3])), cross(u, t))
}
fn axis_angle(axis: V3, angle: f32) -> Q {
    let a = norm(axis);
    if a == [0.0; 3] {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let (s, c) = (angle * 0.5).sin_cos();
    [a[0] * s, a[1] * s, a[2] * s, c]
}

// ---- forward kinematics ----------------------------------------------------------

/// Parent of every joint (`usize::MAX` for a root) and a parents-first visit
/// order, both derived from the children lists.
pub struct Topology {
    pub parent: Vec<usize>,
    pub order: Vec<usize>,
}

pub fn topology(children: &[&[usize]], roots: &[usize]) -> Topology {
    let n = children.len();
    let mut parent = vec![usize::MAX; n];
    let mut order = Vec::with_capacity(n);
    let mut stack: Vec<usize> = roots.iter().rev().copied().filter(|&r| r < n).collect();
    let mut seen = vec![false; n];
    while let Some(j) = stack.pop() {
        if seen[j] {
            continue;
        }
        seen[j] = true;
        order.push(j);
        for &c in children[j].iter().rev() {
            if c < n && !seen[c] {
                parent[c] = j;
                stack.push(c);
            }
        }
    }
    Topology { parent, order }
}

/// Model-space position and rotation of every joint. Scale is carried into
/// the positions (uniform scale assumed for the rotations, which is what a
/// character skeleton has).
fn fk(topo: &Topology, t: &[V3], r: &[Q], s: &[V3], pos: &mut [V3], rot: &mut [Q], scl: &mut [V3]) {
    for &j in &topo.order {
        let p = topo.parent[j];
        if p == usize::MAX {
            pos[j] = t[j];
            rot[j] = qnorm(r[j]);
            scl[j] = s[j];
        } else {
            let lt = [
                t[j][0] * scl[p][0],
                t[j][1] * scl[p][1],
                t[j][2] * scl[p][2],
            ];
            pos[j] = add(pos[p], qrot(rot[p], lt));
            rot[j] = qnorm(qmul(rot[p], r[j]));
            scl[j] = [
                scl[p][0] * s[j][0],
                scl[p][1] * s[j][1],
                scl[p][2] * s[j][2],
            ];
        }
    }
}

/// Turn joint `j` (and so its whole subtree) by the model-space rotation
/// `delta`, by rewriting its LOCAL rotation.
fn rotate_model_space(topo: &Topology, r: &mut [Q], rot: &[Q], j: usize, delta: Q) {
    let p = topo.parent[j];
    r[j] = if p == usize::MAX {
        qnorm(qmul(delta, r[j]))
    } else {
        // local' = P^-1 * delta * P * local
        qnorm(qmul(qmul(qconj(rot[p]), qmul(delta, rot[p])), r[j]))
    };
}

/// Apply the joint rotations and the IK chains to a local pose, in that order
/// (an arm is solved against the torso the aim offset has already turned).
pub fn apply_post(rig: &AnimRig, topo: &Topology, t: &[V3], r: &mut [Q], s: &[V3]) {
    let n = r.len().min(t.len()).min(s.len()).min(topo.parent.len());
    if n == 0 {
        return;
    }
    let mut pos = vec![[0.0f32; 3]; n];
    let mut rot = vec![[0.0f32, 0.0, 0.0, 1.0]; n];
    let mut scl = vec![[1.0f32; 3]; n];
    fk(topo, t, r, s, &mut pos, &mut rot, &mut scl);

    for slot in &rig.rots {
        if slot.joint < 0 || (slot.joint as usize) >= n || slot.angle == 0.0 {
            continue;
        }
        let j = slot.joint as usize;
        rotate_model_space(topo, r, &rot, j, axis_angle(slot.axis, slot.angle));
        fk(topo, t, r, s, &mut pos, &mut rot, &mut scl);
    }

    for ik in &rig.iks {
        if ik.end < 0 || (ik.end as usize) >= n || ik.weight <= 0.0 {
            continue;
        }
        let c_j = ik.end as usize;
        let b_j = topo.parent[c_j];
        if b_j == usize::MAX {
            continue;
        }
        let a_j = topo.parent[b_j];
        if a_j == usize::MAX {
            continue;
        }
        solve_two_bone(
            topo,
            t,
            r,
            s,
            &mut pos,
            &mut rot,
            &mut scl,
            c_j,
            b_j,
            a_j,
            ik.target,
            ik.weight,
            ik.pole_on.then_some(ik.pole),
            ik.keep_end_rotation.then_some([0.0, 0.0, 0.0, 1.0]),
        );
    }
}

/// One two-bone solve: bend `c_j`'s parent and grandparent so it lands on
/// `target` (model space), `weight` of the way. `keep_end`: give the end
/// joint back the model-space rotation it had, turned by that much more.
#[allow(clippy::too_many_arguments)]
fn solve_two_bone(
    topo: &Topology,
    t: &[V3],
    r: &mut [Q],
    s: &[V3],
    pos: &mut [V3],
    rot: &mut [Q],
    scl: &mut [V3],
    c_j: usize,
    b_j: usize,
    a_j: usize,
    target: V3,
    weight: f32,
    pole: Option<V3>,
    keep_end: Option<Q>,
) {
    let end_rot_before = rot[c_j];
    let (a, b, c) = (pos[a_j], pos[b_j], pos[c_j]);
    let w = weight.min(1.0);
    let target = add(c, mul(sub(target, c), w));

    let lab = len(sub(b, a));
    let lcb = len(sub(c, b));
    if lab < 1e-5 || lcb < 1e-5 {
        return;
    }
    let lat = len(sub(target, a)).clamp(0.01, lab + lcb - 0.001);
    let acos = |x: f32| x.clamp(-1.0, 1.0).acos();
    let ac_ab_0 = acos(dot(norm(sub(c, a)), norm(sub(b, a))));
    let ba_bc_0 = acos(dot(norm(sub(a, b)), norm(sub(c, b))));
    let ac_at_0 = acos(dot(norm(sub(c, a)), norm(sub(target, a))));
    let ac_ab_1 = acos((lcb * lcb - lab * lab - lat * lat) / (-2.0 * lab * lat));
    let ba_bc_1 = acos((lat * lat - lab * lab - lcb * lcb) / (-2.0 * lab * lcb));

    // Bend axis: the chain's own plane. A dead-straight arm has none, so
    // fall back to the pole, then to anything perpendicular to the arm.
    let mut axis0 = norm(cross(sub(c, a), sub(b, a)));
    if axis0 == [0.0; 3] && pole.is_some() {
        axis0 = norm(cross(sub(c, a), sub(pole.unwrap_or([0.0; 3]), a)));
    }
    if axis0 == [0.0; 3] {
        let d = norm(sub(c, a));
        let helper = if d[1].abs() < 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        axis0 = norm(cross(d, helper));
    }
    let axis1 = norm(cross(sub(c, a), sub(target, a)));

    // Lengthen / shorten the chain in its plane (root and middle), then
    // swing the root so the end lands on the target.
    let bend_root = axis_angle(axis0, ac_ab_1 - ac_ab_0);
    let bend_mid = axis_angle(axis0, ba_bc_1 - ba_bc_0);
    rotate_model_space(topo, r, rot, a_j, bend_root);
    fk(topo, t, r, s, pos, rot, scl);
    rotate_model_space(
        topo,
        r,
        rot,
        b_j,
        qmul(bend_root, qmul(bend_mid, qconj(bend_root))),
    );
    fk(topo, t, r, s, pos, rot, scl);
    if axis1 != [0.0; 3] {
        rotate_model_space(topo, r, rot, a_j, axis_angle(axis1, ac_at_0));
        fk(topo, t, r, s, pos, rot, scl);
    }

    // Pole: spin the chain about the root->target line until the middle
    // joint is on the pole's side.
    if pole.is_some() {
        let a2 = pos[a_j];
        let line = norm(sub(pos[c_j], a2));
        if line != [0.0; 3] {
            let u0 = sub(pos[b_j], a2);
            let v0 = sub(pole.unwrap_or([0.0; 3]), a2);
            let u = sub(u0, mul(line, dot(u0, line)));
            let v = sub(v0, mul(line, dot(v0, line)));
            if len(u) > 1e-4 && len(v) > 1e-4 {
                let (un, vn) = (norm(u), norm(v));
                let ang = dot(cross(un, vn), line).atan2(dot(un, vn)) * w;
                rotate_model_space(topo, r, rot, a_j, axis_angle(line, ang));
                fk(topo, t, r, s, pos, rot, scl);
            }
        }
    }

    if let Some(turn) = keep_end {
        r[c_j] = qnorm(qmul(qconj(rot[b_j]), qmul(turn, end_rot_before)));
        fk(topo, t, r, s, pos, rot, scl);
    }
}

/// How far a planted foot may be turned from the way it was set down before
/// it gives way and steps round (radians).
const FOOT_MAX_TURN: f32 = 0.75;

fn wrap_pi(a: f32) -> f32 {
    let mut a = a % std::f32::consts::TAU;
    if a > std::f32::consts::PI {
        a -= std::f32::consts::TAU;
    }
    if a < -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}

/// The foot locks, after `apply_post`: each planted foot is held at the world
/// point where its plant began, each released one eased back to the clip;
/// the hips come down a little when a held foot would be out of the leg's reach.
/// Needs this frame's `FootPlace`; without it every foot is let go.
///
/// `advanced`: this update moved the clocks (dt != 0). An update that did not
/// (the pose staged again for a second draw: a fur shell, a groom) and has no
/// new place keeps the feet exactly as the last one left them.
pub fn apply_feet(
    rig: &mut AnimRig,
    topo: &Topology,
    t: &mut [V3],
    r: &mut [Q],
    s: &[V3],
    advanced: bool,
) {
    let mut place = rig.place;
    rig.place.fresh = false;
    let again = !place.fresh && !advanced;
    if again {
        place.dt = 0.0;
    }
    let n = r.len().min(t.len()).min(s.len()).min(topo.parent.len());
    if !(place.fresh || again) || place.scale.abs() < 1e-6 || n == 0 {
        for f in rig.feet.iter_mut() {
            f.locked = false;
            f.off_on = false;
        }
        rig.drop = 0.0;
        return;
    }
    let mut pos = vec![[0.0f32; 3]; n];
    let mut rot = vec![[0.0f32, 0.0, 0.0, 1.0]; n];
    let mut scl = vec![[1.0f32; 3]; n];
    fk(topo, t, r, s, &mut pos, &mut rot, &mut scl);
    let (sy, cy) = place.yaw.sin_cos();
    let k = place.scale;

    // Pass 1: each foot's state, and where it should be (model space).
    // (joint chain, target, turn) of every foot to solve.
    let mut todo: [Option<(usize, usize, usize, V3, f32)>; FOOT_SLOTS] = [None; FOOT_SLOTS];
    let mut want_drop = 0.0f32;
    for (i, f) in rig.feet.iter_mut().enumerate() {
        if f.end < 0 || (f.end as usize) >= n {
            f.locked = false;
            f.off_on = false;
            continue;
        }
        let c_j = f.end as usize;
        let b_j = topo.parent[c_j];
        if b_j == usize::MAX {
            continue;
        }
        let a_j = topo.parent[b_j];
        if a_j == usize::MAX {
            continue;
        }
        // the clip's foot, in the world (x, z)
        let c = pos[c_j];
        let wx = place.pos[0] + k * (c[0] * cy + c[2] * sy);
        let wz = place.pos[2] + k * (-c[0] * sy + c[2] * cy);

        if f.locked {
            let d = [f.lock[0] - wx, f.lock[1] - wz];
            let dist = (d[0] * d[0] + d[1] * d[1]).sqrt();
            let mut turn = wrap_pi(f.lock_yaw - place.yaw);
            if f.pivot > 0.0 && f.planted && dist <= f.max_dist && turn.abs() > f.pivot {
                // a pivot: the foot keeps its place and turns on it, the body's heading at most `pivot` away
                turn = f.pivot.min(FOOT_MAX_TURN).copysign(turn);
                f.lock_yaw = place.yaw + turn;
            }
            let gave_way = dist > f.max_dist || turn.abs() > FOOT_MAX_TURN;
            if !f.planted || gave_way {
                f.locked = false;
                f.off = d;
                f.off_yaw = turn;
                f.off_lift = if f.planted { f.lift } else { 0.0 };
                f.gave = f.planted;
                f.rel_t = 0.0;
                // carried off (a new place altogether): nothing to ease from
                f.off_on = dist <= f.max_dist * 4.0 + 0.5;
            }
        }
        if !f.locked && f.planted && !(f.off_on && f.gave) {
            // (still easing out of its last plant: it comes down where it is)
            let e = if f.off_on {
                let u = (f.rel_t / f.blend.max(1e-3)).min(1.0);
                1.0 - u * u * (3.0 - 2.0 * u)
            } else {
                0.0
            };
            f.locked = true;
            f.lock = [wx + f.off[0] * e, wz + f.off[1] * e];
            f.lock_yaw = place.yaw + f.off_yaw * e;
            f.off_on = false;
        }

        let (tx, tz, turn, lift) = if f.locked {
            (f.lock[0], f.lock[1], wrap_pi(f.lock_yaw - place.yaw), 0.0)
        } else if f.off_on {
            f.rel_t += place.dt.max(0.0);
            let u = f.rel_t / f.blend.max(1e-3);
            if u >= 1.0 {
                f.off_on = false;
                f.gave = false;
                (wx, wz, 0.0, 0.0)
            } else {
                let e = 1.0 - u * u * (3.0 - 2.0 * u);
                (
                    wx + f.off[0] * e,
                    wz + f.off[1] * e,
                    f.off_yaw * e,
                    f.off_lift * (u * std::f32::consts::PI).sin(),
                )
            }
        } else {
            (wx, wz, 0.0, 0.0)
        };
        let (dx, dz) = ((tx - place.pos[0]) / k, (tz - place.pos[2]) / k);
        let target = [dx * cy - dz * sy, c[1] + lift / k, dx * sy + dz * cy];
        todo[i] = Some((c_j, b_j, a_j, target, turn));
        // how far the hips must come down for a held foot to stay in reach
        if f.locked {
            let a = pos[a_j];
            let leg = (len(sub(pos[b_j], a)) + len(sub(c, pos[b_j]))) * 0.995;
            let h2 = (target[0] - a[0]).powi(2) + (target[2] - a[2]).powi(2);
            let need = (a[1] - target[1]) - (leg * leg - h2).max(0.0).sqrt();
            want_drop = want_drop.max(need.clamp(0.0, leg * 0.12));
        }
    }

    // The hips: let down (quickly) as far as the held feet need, back up slowly.
    let rate = if want_drop > rig.drop { 45.0 } else { 9.0 };
    rig.drop += (want_drop - rig.drop) * (1.0 - (-place.dt.max(0.0) * rate).exp());
    if rig.drop < 1e-5 {
        rig.drop = 0.0;
    }
    if rig.drop > 0.0 {
        for j in 0..n {
            if topo.parent[j] == usize::MAX {
                t[j][1] -= rig.drop;
            }
        }
        fk(topo, t, r, s, &mut pos, &mut rot, &mut scl);
    }

    // Pass 2: every foot to its place (a swinging foot too once the hips are down: it keeps the clip's height).
    for item in todo.iter().flatten() {
        let (c_j, b_j, a_j, target, turn) = *item;
        if len(sub(target, pos[c_j])) < 1e-5 && turn.abs() < 1e-4 {
            continue;
        }
        solve_two_bone(
            topo,
            t,
            r,
            s,
            &mut pos,
            &mut rot,
            &mut scl,
            c_j,
            b_j,
            a_j,
            target,
            1.0,
            None,
            Some(axis_angle([0.0, 1.0, 0.0], turn)),
        );
    }
}

// ---- setters (the state lives in each instance's mixer) -------------------------

impl crate::models::ModelManager {
    pub fn anim_set_blend(&mut self, handle: f64, slot: usize, clip: i32, weight: f32) {
        if let Some(ma) = self.animations.get_mut(handle) {
            if slot < BLEND_SLOTS {
                let ok = clip >= 0 && (clip as usize) < ma.animations.len() && weight > 0.0;
                let b = &mut ma.mixer.rig.blends[slot];
                b.clip = if ok { clip } else { -1 };
                b.weight = if ok { weight.min(1.0) } else { 0.0 };
            }
        }
    }

    pub fn anim_set_joint_rotation(
        &mut self,
        handle: f64,
        slot: usize,
        joint: i32,
        axis: [f32; 3],
        angle: f32,
    ) {
        if let Some(ma) = self.animations.get_mut(handle) {
            if slot < ROT_SLOTS {
                ma.mixer.rig.rots[slot] = RotSlot { joint, axis, angle };
            }
        }
    }

    pub fn anim_set_ik(
        &mut self,
        handle: f64,
        slot: usize,
        end: i32,
        target: [f32; 3],
        weight: f32,
        keep_end_rotation: bool,
    ) {
        if let Some(ma) = self.animations.get_mut(handle) {
            if slot < IK_SLOTS {
                let k = &mut ma.mixer.rig.iks[slot];
                k.end = end;
                k.target = target;
                k.weight = weight.clamp(0.0, 1.0);
                k.keep_end_rotation = keep_end_rotation;
            }
        }
    }

    pub fn anim_set_ik_pole(&mut self, handle: f64, slot: usize, pole: [f32; 3], on: bool) {
        if let Some(ma) = self.animations.get_mut(handle) {
            if slot < IK_SLOTS {
                ma.mixer.rig.iks[slot].pole = pole;
                ma.mixer.rig.iks[slot].pole_on = on;
            }
        }
    }

    /// Bind blend partner `slot` to the base clip `of` (see `BlendSlot::of`)
    /// and set its phase offset and its cycles per base cycle. `of < 0` unbinds it. Kept across `anim_set_blend`.
    pub fn anim_set_blend_sync(
        &mut self,
        handle: f64,
        slot: usize,
        of: i32,
        phase: f32,
        cycles: f32,
    ) {
        if let Some(ma) = self.animations.get_mut(handle) {
            if slot < BLEND_SLOTS {
                let b = &mut ma.mixer.rig.blends[slot];
                b.of = if of >= 0 && (of as usize) < ma.animations.len() {
                    of
                } else {
                    -1
                };
                b.phase = if phase.is_finite() { phase } else { 0.0 };
                b.cycles = if cycles.is_finite() && cycles > 0.0 {
                    cycles
                } else {
                    1.0
                };
            }
        }
    }

    /// Drive `clip`'s clock at `rate` wherever it is on the base track (see
    /// `ClipRate`). `clip < 0` frees the slot.
    pub fn anim_set_clip_rate(&mut self, handle: f64, slot: usize, clip: i32, rate: f32) {
        if let Some(ma) = self.animations.get_mut(handle) {
            if slot < RATE_SLOTS {
                ma.mixer.rig.rates[slot] = ClipRate {
                    clip,
                    rate: if rate.is_finite() { rate } else { 1.0 },
                };
            }
        }
    }

    /// Where the model stands this frame, for the foot locks: what the next
    /// `animUpdate` is handed, and the frame's real dt. Restate every frame
    /// the locks should hold.
    pub fn anim_set_foot_place(
        &mut self,
        handle: f64,
        dt: f32,
        scale: f32,
        pos: [f32; 3],
        yaw: f32,
    ) {
        if let Some(ma) = self.animations.get_mut(handle) {
            ma.mixer.rig.place = FootPlace {
                fresh: true,
                dt,
                scale,
                pos,
                yaw,
            };
        }
    }

    /// Foot lock `slot` (see `FootSlot`). `end < 0` frees it. The lock's own
    /// state is kept while the end joint stays the same.
    #[allow(clippy::too_many_arguments)]
    pub fn anim_set_foot_lock(
        &mut self,
        handle: f64,
        slot: usize,
        end: i32,
        planted: bool,
        max_dist: f32,
        blend: f32,
        lift: f32,
    ) {
        if let Some(ma) = self.animations.get_mut(handle) {
            if slot < FOOT_SLOTS {
                let f = &mut ma.mixer.rig.feet[slot];
                if f.end != end {
                    *f = FootSlot::OFF;
                    f.end = end;
                }
                f.planted = planted;
                f.max_dist = max_dist.max(0.0);
                f.blend = blend.max(0.0);
                f.lift = lift;
            }
        }
    }

    /// Foot lock `slot` pivots (see `FootSlot::pivot`) by at most `twist`
    /// radians from the body's heading; 0 (the default) gives way at a turn.
    pub fn anim_set_foot_pivot(&mut self, handle: f64, slot: usize, twist: f32) {
        if let Some(ma) = self.animations.get_mut(handle) {
            if slot < FOOT_SLOTS {
                ma.mixer.rig.feet[slot].pivot = twist.max(0.0);
            }
        }
    }

    /// Skeleton facts for code that finds a rig's feet by itself: `which` 0
    /// the number of joints, 1 the parent of `joint` (-1 for a root), 2
    /// whether foot lock `joint` (a slot here) holds its foot now.
    pub fn anim_joint_info(&self, handle: f64, joint: i32, which: u32) -> f32 {
        let Some(ma) = self.animations.get(handle) else {
            return if which == 0 { 0.0 } else { -1.0 };
        };
        match which {
            0 => ma.skeleton.as_ref().map(|s| s.joints.len()).unwrap_or(0) as f32,
            1 => {
                let Some(sk) = &ma.skeleton else {
                    return -1.0;
                };
                if joint < 0 {
                    return -1.0;
                }
                let j = joint as usize;
                sk.joints
                    .iter()
                    .position(|p| p.children.contains(&j))
                    .map(|p| p as f32)
                    .unwrap_or(-1.0)
            }
            2 => {
                let f = ma.mixer.rig.feet.get(joint.max(0) as usize);
                f.map(|f| (f.end >= 0 && f.locked) as i32 as f32)
                    .unwrap_or(0.0)
            }
            _ => -1.0,
        }
    }

    /// Set a mixer clock (the selector of [`Self::anim_time`]): 0 base clip
    /// time, 1 layer clip time, 2 base clip phase 0..1. Shown by the next
    /// `advance_and_update`, which then adds its own dt.
    pub fn anim_seek(&mut self, handle: f64, which: u32, t: f32) {
        if let Some(ma) = self.animations.get_mut(handle) {
            let dur = |c: i64| {
                if c < 0 {
                    0.0
                } else {
                    ma.animations
                        .get(c as usize)
                        .map(|a| a.duration)
                        .unwrap_or(0.0)
                }
            };
            let base = dur(ma.mixer.cur_clip as i64);
            let layer = dur(ma.mixer.layer_clip as i64);
            ma.mixer.seek(which, t, base, layer);
        }
    }

    /// Play the base clip again from 0, crossfading over `fade` seconds.
    pub fn anim_restart(&mut self, handle: f64, fade: f32) {
        if let Some(ma) = self.animations.get_mut(handle) {
            ma.mixer.restart(fade);
        }
    }

    /// Mixer clocks, in seconds: 0 base clip time, 1 layer clip time,
    /// 2 base clip time as a 0..1 phase.
    pub fn anim_time(&self, handle: f64, which: u32) -> f32 {
        let Some(ma) = self.animations.get(handle) else {
            return 0.0;
        };
        match which {
            0 => ma.mixer.cur_time,
            1 => ma.mixer.layer_time,
            2 => {
                let d = ma
                    .animations
                    .get(ma.mixer.cur_clip)
                    .map(|a| a.duration)
                    .unwrap_or(0.0);
                if d > 0.0 {
                    ma.mixer.cur_time / d
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: Q = [0.0, 0.0, 0.0, 1.0];

    /// shoulder at the origin, elbow 0.3 along +X, hand 0.25 further, with a
    /// slight pre-bend so the chain has a plane.
    fn arm() -> (Topology, Vec<V3>, Vec<Q>, Vec<V3>) {
        let ch: Vec<Vec<usize>> = vec![vec![1], vec![2], vec![3], vec![]];
        let refs: Vec<&[usize]> = ch.iter().map(|c| c.as_slice()).collect();
        let topo = topology(&refs, &[0]);
        let t = vec![
            [0.0, 1.4, 0.0],
            [0.2, 0.0, 0.0],
            [0.3, 0.0, 0.0],
            [0.25, 0.0, 0.0],
        ];
        let r = vec![ID, ID, axis_angle([0.0, 1.0, 0.0], 0.3), ID];
        let s = vec![[1.0; 3]; 4];
        (topo, t, r, s)
    }

    fn end_of(topo: &Topology, t: &[V3], r: &[Q], s: &[V3], j: usize) -> (V3, Q) {
        let n = t.len();
        let mut pos = vec![[0.0; 3]; n];
        let mut rot = vec![ID; n];
        let mut scl = vec![[1.0; 3]; n];
        fk(topo, t, r, s, &mut pos, &mut rot, &mut scl);
        (pos[j], rot[j])
    }

    #[test]
    fn thirty_two_rotation_slots_and_no_more() {
        assert_eq!(ROT_SLOTS, 32);
        let mut m = crate::models::ModelManager::new();
        let h = m.animations.alloc(crate::models::ModelAnimation {
            skeleton: None,
            animations: std::sync::Arc::new(vec![]),
            ref_rest_rotations: None,
            joint_matrices: vec![],
            mixer: Default::default(),
            joint_world: vec![],
            mask_weights: vec![],
            mask_cached_root: -1,
        });
        m.anim_set_joint_rotation(h, 31, 7, [0.0, 1.0, 0.0], 0.5);
        m.anim_set_joint_rotation(h, 32, 9, [0.0, 1.0, 0.0], 0.5);
        let rig = &m.get_animation(h).unwrap().mixer.rig;
        assert_eq!(rig.rots[31].joint, 7);
        assert!(rig.rots[..31].iter().all(|r| r.joint < 0));
        assert!(rig.has_post());
    }

    #[test]
    fn topology_is_parents_first() {
        let (topo, ..) = arm();
        assert_eq!(topo.parent, vec![usize::MAX, 0, 1, 2]);
        assert_eq!(topo.order, vec![0, 1, 2, 3]);
    }

    #[test]
    fn ik_reaches_targets_in_range() {
        for target in [
            [0.5, 1.5, 0.2],
            [0.3, 1.0, -0.25],
            [0.45, 1.75, 0.1],
            [0.2, 1.4, 0.4],
        ] {
            let (topo, t, mut r, s) = arm();
            let mut rig = AnimRig::default();
            rig.iks[0] = IkSlot {
                end: 3,
                target,
                weight: 1.0,
                keep_end_rotation: false,
                pole: [0.0; 3],
                pole_on: false,
            };
            apply_post(&rig, &topo, &t, &mut r, &s);
            let (p, _) = end_of(&topo, &t, &r, &s, 3);
            assert!(
                len(sub(p, target)) < 2e-3,
                "target {:?} got {:?}",
                target,
                p
            );
            // bone lengths are untouched: the solve only rotates
            let (e, _) = end_of(&topo, &t, &r, &s, 2);
            let (sh, _) = end_of(&topo, &t, &r, &s, 1);
            assert!((len(sub(e, sh)) - 0.3).abs() < 1e-4);
        }
    }

    #[test]
    fn ik_out_of_reach_points_at_target() {
        let (topo, t, mut r, s) = arm();
        let target = [3.0, 1.4, 0.0];
        let mut rig = AnimRig::default();
        rig.iks[0] = IkSlot {
            end: 3,
            target,
            weight: 1.0,
            keep_end_rotation: false,
            pole: [0.0; 3],
            pole_on: false,
        };
        apply_post(&rig, &topo, &t, &mut r, &s);
        let (p, _) = end_of(&topo, &t, &r, &s, 3);
        let (sh, _) = end_of(&topo, &t, &r, &s, 1);
        assert!((len(sub(p, sh)) - 0.549).abs() < 2e-3);
        assert!(dot(norm(sub(p, sh)), norm(sub(target, sh))) > 0.9999);
    }

    #[test]
    fn pole_picks_the_elbow_side_and_keeps_the_hand() {
        let target = [0.45, 1.4, 0.0];
        for pole_y in [3.0f32, -3.0] {
            let (topo, t, mut r, s) = arm();
            let mut rig = AnimRig::default();
            rig.iks[0] = IkSlot {
                end: 3,
                target,
                weight: 1.0,
                keep_end_rotation: false,
                pole: [0.3, 1.4 + pole_y, 0.0],
                pole_on: true,
            };
            apply_post(&rig, &topo, &t, &mut r, &s);
            let (p, _) = end_of(&topo, &t, &r, &s, 3);
            assert!(len(sub(p, target)) < 2e-3);
            let (e, _) = end_of(&topo, &t, &r, &s, 2);
            assert!(
                (e[1] - 1.4) * pole_y > 0.0,
                "elbow {:?} for pole_y {}",
                e,
                pole_y
            );
        }
    }

    #[test]
    fn keep_end_rotation_restores_the_hand() {
        let (topo, t, mut r, s) = arm();
        let (_, before) = end_of(&topo, &t, &r, &s, 3);
        let mut rig = AnimRig::default();
        rig.iks[0] = IkSlot {
            end: 3,
            target: [0.3, 1.1, 0.3],
            weight: 1.0,
            keep_end_rotation: true,
            pole: [0.0; 3],
            pole_on: false,
        };
        apply_post(&rig, &topo, &t, &mut r, &s);
        let (_, after) = end_of(&topo, &t, &r, &s, 3);
        let d = (before[0] * after[0]
            + before[1] * after[1]
            + before[2] * after[2]
            + before[3] * after[3])
            .abs();
        assert!(d > 0.9999);
    }

    #[test]
    fn joint_rotation_turns_the_subtree_about_a_model_axis() {
        let (topo, t, mut r, s) = arm();
        let mut rig = AnimRig::default();
        // quarter turn about model +Y at the shoulder joint (index 1)
        rig.rots[0] = RotSlot {
            joint: 1,
            axis: [0.0, 1.0, 0.0],
            angle: std::f32::consts::FRAC_PI_2,
        };
        let (before, _) = end_of(&topo, &t, &r, &s, 2);
        apply_post(&rig, &topo, &t, &mut r, &s);
        let (after, _) = end_of(&topo, &t, &r, &s, 2);
        // elbow was 0.3 along +X from the shoulder; +90 deg about Y sends +X to -Z
        assert!((before[0] - 0.5).abs() < 1e-5);
        assert!(
            (after[0] - 0.2).abs() < 1e-4 && (after[2] + 0.3).abs() < 1e-4,
            "{:?}",
            after
        );
    }

    #[test]
    fn zero_weight_and_empty_rig_change_nothing() {
        let (topo, t, mut r, s) = arm();
        let orig = r.clone();
        let mut rig = AnimRig::default();
        assert!(!rig.has_post());
        rig.iks[0].end = 3;
        rig.iks[0].target = [9.0, 9.0, 9.0];
        apply_post(&rig, &topo, &t, &mut r, &s);
        assert_eq!(r, orig);
    }

    /// hip at 1 m, knee 0.5 below, ankle 0.45 below that, a little bent.
    fn leg() -> (Topology, Vec<V3>, Vec<Q>, Vec<V3>) {
        let ch: Vec<Vec<usize>> = vec![vec![1], vec![2], vec![3], vec![]];
        let refs: Vec<&[usize]> = ch.iter().map(|c| c.as_slice()).collect();
        let topo = topology(&refs, &[0]);
        let t = vec![
            [0.0, 1.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, -0.45, 0.0],
        ];
        let r = vec![
            ID,
            axis_angle([1.0, 0.0, 0.0], -0.3),
            axis_angle([1.0, 0.0, 0.0], 0.5),
            ID,
        ];
        let s = vec![[1.0; 3]; 4];
        (topo, t, r, s)
    }

    fn world(place: &FootPlace, m: V3) -> V3 {
        let (sy, cy) = place.yaw.sin_cos();
        [
            place.pos[0] + place.scale * (m[0] * cy + m[2] * sy),
            place.pos[1] + place.scale * m[1],
            place.pos[2] + place.scale * (-m[0] * sy + m[2] * cy),
        ]
    }

    fn step(rig: &mut AnimRig, place: FootPlace) -> V3 {
        let (topo, mut t, mut r, s) = leg();
        rig.place = place;
        apply_feet(rig, &topo, &mut t, &mut r, &s, true);
        let (p, _) = end_of(&topo, &t, &r, &s, 3);
        world(&place, p)
    }

    fn at(x: f32, z: f32, yaw: f32, scale: f32) -> FootPlace {
        FootPlace {
            fresh: true,
            dt: 1.0 / 60.0,
            scale,
            pos: [x, 0.0, z],
            yaw,
        }
    }

    #[test]
    fn planted_foot_stays_in_the_world_while_the_body_moves_and_turns() {
        for scale in [1.0f32, 0.6] {
            let mut rig = AnimRig::default();
            rig.feet[0] = FootSlot::OFF;
            rig.feet[0].end = 3;
            rig.feet[0].planted = true;
            rig.feet[0].max_dist = 0.3;
            let first = step(&mut rig, at(2.0, 3.0, 0.4, scale));
            assert!(rig.feet[0].locked);
            // the body walks on 12 cm and turns a little: the foot does not
            let mut last = first;
            for i in 1..=6 {
                let f = i as f32 / 6.0;
                last = step(
                    &mut rig,
                    at(2.0 + 0.07 * f, 3.0 + 0.1 * f, 0.4 + 0.2 * f, scale),
                );
            }
            assert!(rig.feet[0].locked);
            assert!(
                (last[0] - first[0]).abs() < 2e-3 && (last[2] - first[2]).abs() < 2e-3,
                "foot went from {:?} to {:?}",
                first,
                last
            );
            // the height is the clip's own
            assert!((last[1] - first[1]).abs() < 1e-4);
        }
    }

    #[test]
    fn pose_staged_again_keeps_the_lock() {
        let mut rig = AnimRig::default();
        rig.feet[0].end = 3;
        rig.feet[0].planted = true;
        rig.feet[0].max_dist = 0.3;
        let first = step(&mut rig, at(2.0, 3.0, 0.4, 1.0));
        let moved = step(&mut rig, at(2.05, 3.05, 0.5, 1.0));
        // the same pose staged a second time (dt 0, no new place): the same foot
        let (topo, mut t, mut r, s) = leg();
        apply_feet(&mut rig, &topo, &mut t, &mut r, &s, false);
        assert!(rig.feet[0].locked);
        let (p, _) = end_of(&topo, &t, &r, &s, 3);
        let again = world(&at(2.05, 3.05, 0.5, 1.0), p);
        assert!((again[0] - moved[0]).abs() < 1e-4 && (again[2] - moved[2]).abs() < 1e-4);
        // and it still holds on the next real step
        let next = step(&mut rig, at(2.1, 3.1, 0.55, 1.0));
        assert!((next[0] - first[0]).abs() < 2e-3 && (next[2] - first[2]).abs() < 2e-3);
    }

    #[test]
    fn foot_gives_way_past_its_reach_and_eases_back_to_the_clip() {
        let mut rig = AnimRig::default();
        rig.feet[0].end = 3;
        rig.feet[0].planted = true;
        rig.feet[0].max_dist = 0.1;
        rig.feet[0].blend = 0.1;
        rig.feet[0].lift = 0.05;
        let first = step(&mut rig, at(0.0, 0.0, 0.0, 1.0));
        let held = step(&mut rig, at(0.0, 0.08, 0.0, 1.0));
        assert!((held[2] - first[2]).abs() < 2e-3);
        // 15 cm on: past max_dist, it lets go and steps (lifted) to the clip's place
        let mut p = step(&mut rig, at(0.0, 0.15, 0.0, 1.0));
        assert!(!rig.feet[0].locked);
        let mut top = p[1];
        for _ in 0..12 {
            p = step(&mut rig, at(0.0, 0.15, 0.0, 1.0));
            top = top.max(p[1]);
        }
        assert!(top > first[1] + 0.03, "the step lifts the foot");
        assert!(
            (p[2] - (first[2] + 0.15)).abs() < 2e-3,
            "ends where the clip has it"
        );
        assert!(rig.feet[0].locked, "and stands again");
    }

    #[test]
    fn released_foot_follows_the_clip_and_no_place_lets_go() {
        let mut rig = AnimRig::default();
        rig.feet[0].end = 3;
        rig.feet[0].planted = true;
        rig.feet[0].blend = 0.05;
        let first = step(&mut rig, at(0.0, 0.0, 0.0, 1.0));
        rig.feet[0].planted = false;
        let mut p = first;
        for i in 1..=8 {
            p = step(&mut rig, at(0.0, 0.02 * i as f32, 0.0, 1.0));
        }
        assert!((p[2] - (first[2] + 0.16)).abs() < 1e-3);
        // an update with no place said: the lock is dropped, the pose is the clip's
        rig.feet[0].planted = true;
        step(&mut rig, at(0.0, 0.16, 0.0, 1.0));
        assert!(rig.feet[0].locked);
        let (topo, mut t, mut r, s) = leg();
        let orig = r.clone();
        apply_feet(&mut rig, &topo, &mut t, &mut r, &s, true);
        assert_eq!(r, orig);
        assert!(!rig.feet[0].locked);
    }

    #[test]
    fn pivoting_foot_turns_on_its_spot_and_others_give_way() {
        for pivot in [0.0f32, 0.3] {
            let mut rig = AnimRig::default();
            rig.feet[0].end = 3;
            rig.feet[0].planted = true;
            rig.feet[0].max_dist = 0.3;
            rig.feet[0].pivot = pivot;
            let first = step(&mut rig, at(1.0, 2.0, 0.0, 1.0));
            // the body turns half round where it stands, in a third of a second
            let mut gave = false;
            let mut last = first;
            for i in 1..=20 {
                last = step(&mut rig, at(1.0, 2.0, 1.6 * i as f32 / 20.0, 1.0));
                gave = gave || !rig.feet[0].locked;
            }
            if pivot > 0.0 {
                assert!(!gave, "a pivoting foot holds");
                let f = &rig.feet[0];
                assert!(
                    wrap_pi(f.lock_yaw - 1.6).abs() <= pivot + 1e-4,
                    "and turns with the body"
                );
                // (the ankle stays where it stood, give or take the turn of the foot about it)
                let d = ((last[0] - first[0]).powi(2) + (last[2] - first[2]).powi(2)).sqrt();
                assert!(d < 2e-3, "on its spot: moved {}", d);
            } else {
                assert!(gave, "without a pivot the turn makes it step");
            }
        }
    }

    #[test]
    fn no_foot_slots_change_nothing() {
        let rig = AnimRig::default();
        assert!(!rig.has_feet());
        assert_eq!(rig.rate_of(3), None);
    }
}
