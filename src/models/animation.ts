// Skeletal animation and morph targets: clips, layers, IK, joints, morph weights.

import { Model } from '../core/types';

declare function bloom_load_model_animation(path: number): number;
declare function bloom_instantiate_animation(src: number): number;
declare function bloom_free_animation(handle: number): number;
declare function bloom_update_model_animation(handle: number, animIndex: number, time: number, scale: number, px: number, py: number, pz: number, rotY: number): void;
export function loadModelAnimation(path: string): number {
  return bloom_load_model_animation(path as any);
}

/// EN-055 — a fresh animation INSTANCE (own mixer, own joint matrices) over
/// an already-loaded clip set. The parsed keyframe data is shared, so a crowd
/// of N characters costs one GLB parse + N cheap instances instead of N
/// parses. Returns 0 if `src` is not a live animation handle.
export function instantiateAnimation(src: number): number {
  return bloom_instantiate_animation(src);
}

/**
 * Let an animation go: an instance from instantiateAnimation, or a clip set from loadModelAnimation (instances made
 * from it keep working). Frees its mixer and joint state and what the renderer keeps for it: the last pose for motion
 * vectors, the last morph weights and its morphed vertex buffers. Do not use the handle afterwards. True when it was
 * live.
 */
export function freeAnimation(handle: number): boolean {
  return bloom_free_animation(handle) !== 0;
}

export function updateModelAnimation(handle: number, animIndex: number, time: number, scale: number, px: number, py: number, pz: number, rotY: number): void {
  bloom_update_model_animation(handle, animIndex, time, scale, px, py, pz, rotY);
}

// ---- EN-028: animation mixer -----------------------------------------------
// The single-clip `updateModelAnimation` above stays for callers that drive
// their own clip clock. The mixer below owns the clock instead, which is what
// makes crossfades possible at all: a fade needs the *outgoing* clip to keep
// advancing, and a caller that only passes one time value cannot express that.
//
// Typical use, per model per frame:
//   animPlay(h, moving ? CLIP_WALK : CLIP_IDLE, 0.15);   // idempotent
//   animSetLayer(h, attacking ? CLIP_ATTACK : -1, 1, spineJoint);
//   animUpdate(h, dt, scale, x, y, z, yaw);

declare function bloom_anim_play(handle: number, clip: number, fade: number, speed: number, looping: number): void;
declare function bloom_anim_set_layer(handle: number, clip: number, weight: number, maskRoot: number, speed: number, looping: number): void;
declare function bloom_anim_set_root_motion(handle: number, on: number): void;
declare function bloom_anim_update(handle: number, dt: number, scale: number, px: number, py: number, pz: number, rotY: number): void;
declare function bloom_anim_update_matrix(handle: number, dt: number, m0: number, m1: number, m2: number, m3: number, m4: number, m5: number, m6: number, m7: number, m8: number, m9: number, m10: number, m11: number, m12: number, m13: number, m14: number, m15: number): void;
declare function bloom_anim_finished(handle: number): number;
declare function bloom_anim_clip_duration(handle: number, clip: number): number;
declare function bloom_anim_root_delta(handle: number, axis: number): number;
declare function bloom_anim_set_blend(handle: number, slot: number, clip: number, weight: number): void;
declare function bloom_anim_set_joint_rotation(handle: number, slot: number, joint: number, ax: number, ay: number, az: number, angle: number): void;
declare function bloom_anim_set_ik(handle: number, slot: number, endJoint: number, tx: number, ty: number, tz: number, weight: number, keepRot: number): void;
declare function bloom_anim_set_ik_pole(handle: number, slot: number, px: number, py: number, pz: number, on: number): void;
declare function bloom_anim_set_blend_sync(handle: number, slot: number, of: number, phase: number, cycles: number): void;
declare function bloom_anim_set_clip_rate(handle: number, slot: number, clip: number, rate: number): void;
declare function bloom_anim_set_foot_place(handle: number, dt: number, scale: number, px: number, py: number, pz: number, rotY: number): void;
declare function bloom_anim_set_foot_lock(handle: number, slot: number, endJoint: number, planted: number, maxDist: number, blend: number, lift: number): void;
declare function bloom_anim_set_foot_pivot(handle: number, slot: number, twist: number): void;
declare function bloom_anim_joint_info(handle: number, joint: number, which: number): number;
declare function bloom_anim_time(handle: number, which: number): number;
declare function bloom_anim_seek(handle: number, which: number, t: number): void;
declare function bloom_anim_restart(handle: number, fade: number): void;
declare function bloom_model_find_joint(handle: number, name: number): number;
declare function bloom_model_joint_world(handle: number, joint: number, comp: number): number;

/// Transition the base track to `clip` over `fade` seconds. Safe to call every
/// frame with the clip you *want* — re-requesting the clip already playing is
/// a no-op, so callers don't have to track edges. To play the current clip
/// again use `animRestart`; to start it part way in, `animSeek` after this.
export function animPlay(handle: number, clip: number, fade: number = 0.15, speed: number = 1.0, looping: boolean = true): void {
  bloom_anim_play(handle, clip, fade, speed, looping ? 1 : 0);
}

/// Drive the subtree below `maskRoot` (a joint index — see `findJoint`) from a
/// second clip at `weight`. Pass clip = -1 to switch the layer off. This is how
/// a character attacks while still walking.
export function animSetLayer(handle: number, clip: number, weight: number, maskRoot: number, speed: number = 1.0, looping: boolean = false): void {
  bloom_anim_set_layer(handle, clip, weight, maskRoot, speed, looping ? 1 : 0);
}

/// Opt in to authored root motion. Off by default: with it on, the pose stops
/// carrying the root translation and you must feed `animRootDelta` to your
/// character controller, or the model animates in place.
export function animSetRootMotion(handle: number, on: boolean): void {
  bloom_anim_set_root_motion(handle, on ? 1 : 0);
}

/// Advance all clocks on this model and upload the blended pose. One call per
/// model per frame, in place of `updateModelAnimation`.
export function animUpdate(handle: number, dt: number, scale: number, px: number, py: number, pz: number, rotY: number): void {
  bloom_anim_update(handle, dt, scale, px, py, pz, rotY);
}

/// `animUpdate` for a character carried by something that pitches and rolls
/// (a driver in a car): `m16` is the full column-major model matrix that
/// places the character, in place of scale, position and a turn about Y.
/// IK targets and `jointWorld` stay in the character's own model space.
export function animUpdateMatrix(handle: number, dt: number, m16: number[]): void {
  bloom_anim_update_matrix(handle, dt,
    m16[0], m16[1], m16[2], m16[3], m16[4], m16[5], m16[6], m16[7],
    m16[8], m16[9], m16[10], m16[11], m16[12], m16[13], m16[14], m16[15]);
}

/// True once a non-looping clip has run past its end — the death/attack
/// one-shot query.
export function animFinished(handle: number): boolean {
  return bloom_anim_finished(handle) !== 0;
}

export function animClipDuration(handle: number, clip: number): number {
  return bloom_anim_clip_duration(handle, clip);
}

/// Root-motion translation applied by the last `animUpdate`, in model space.
export function animRootDelta(handle: number, axis: number): number {
  return bloom_anim_root_delta(handle, axis);
}

// ---- EN-064: the procedural rig over the mixer -----------------------------------
// Everything below is per-instance state: set it when it changes (or every
// frame, it is five numbers) and `animUpdate` applies it after the masked
// layer. All positions and axes are MODEL space, the space `jointWorld`
// reports: undo the scale / position / yaw you hand to `animUpdate` first.

/// Mix a second, third or fourth clip into the base clip. `slot` is 0..2;
/// `weight` is that clip's share (the base keeps 1 minus the sum). Partners
/// are sampled at the base clip's PHASE, so a strafe and a forward walk of
/// different lengths stay in step. `clip = -1` or `weight = 0` frees the slot.
export function animSetBlend(handle: number, slot: number, clip: number, weight: number): void {
  bloom_anim_set_blend(handle, slot, clip, weight);
}

/// Turn one joint, and with it everything below it, by `angle` radians about
/// a model-space axis, after the clips are sampled. `slot` is 0..31 and slots
/// apply in order, so list a chain root first (spine, spine1, spine2 for an
/// aim offset). `joint = -1` frees the slot.
export function animSetJointRotation(handle: number, slot: number, joint: number, ax: number, ay: number, az: number, angle: number): void {
  bloom_anim_set_joint_rotation(handle, slot, joint, ax, ay, az, angle);
}

/// Two-bone IK. `endJoint` is the hand or foot; its parent and grandparent
/// bend so it lands on the model-space target. `slot` is 0..3 (two hands and
/// two feet, say; they are solved in slot order). `weight`
/// blends from the animated position to the target. With `keepEndRotation`
/// the end joint keeps the model-space rotation the clip gave it instead of
/// turning with the arm. `endJoint = -1` or `weight = 0` switches it off.
export function animSetIK(handle: number, slot: number, endJoint: number, tx: number, ty: number, tz: number, weight: number, keepEndRotation: boolean = false): void {
  bloom_anim_set_ik(handle, slot, endJoint, tx, ty, tz, weight, keepEndRotation ? 1 : 0);
}

/// Which side the middle joint (elbow, knee) of an IK chain bends toward: a
/// model-space point it should lean at. Without one the chain keeps the bend
/// plane the clip had.
export function animSetIKPole(handle: number, slot: number, px: number, py: number, pz: number, on: boolean = true): void {
  bloom_anim_set_ik_pole(handle, slot, px, py, pz, on ? 1 : 0);
}

// ---- gait: a walk and its run as one clip, the clock by the ground, feet that stay put ----
// All opt-in and per instance: an instance that calls none of these is posed
// exactly as before.

/// Bind blend partner `slot` (see `animSetBlend`) to the base clip `ofClip`:
/// it is mixed into that clip's pose only, wherever that clip is on the base
/// track (current, or fading out after an `animPlay` of something else), and
/// at that track's own phase times `cycles` plus `phaseOffset` (0..1). A walk
/// with its run bound to it is one gait: it crossfades to an idle as a whole,
/// and the two stay in step whatever their lengths. `cycles` is the partner's
/// cycles for one of the base clip's (a walk clip of four strides mixed with
/// a run clip of two: 2). `ofClip = -1` unbinds the slot (it is then mixed
/// over the whole base track again, as `animSetBlend` describes).
export function animSetBlendSync(handle: number, slot: number, ofClip: number, phaseOffset: number = 0.0, cycles: number = 1.0): void {
  bloom_anim_set_blend_sync(handle, slot, ofClip, phaseOffset, cycles);
}

/// Run `clip`'s clock at `rate` (seconds of clip per second of the dt handed
/// to `animUpdate`) wherever it is on the base track, in place of the speed
/// given to `animPlay`. Set it each frame from the distance the character
/// really moved and the clip's stride, and the gait's clock stops with the
/// character while the idle fades in over it at its own speed. `slot` is
/// 0..1; `clip = -1` frees it.
export function animSetClipRate(handle: number, slot: number, clip: number, rate: number): void {
  bloom_anim_set_clip_rate(handle, slot, clip, rate);
}

/// Where the model stands this frame, for the foot locks: the scale,
/// position and turn the next `animUpdate` is handed, and the frame's real
/// dt. Call before every `animUpdate` of an instance with foot locks; an
/// update without it lets every foot go.
export function animSetFootPlace(handle: number, dt: number, scale: number, px: number, py: number, pz: number, rotY: number): void {
  bloom_anim_set_foot_place(handle, dt, scale, px, py, pz, rotY);
}

/// Foot lock `slot` (0..3): while `planted`, the joint `endJoint` (an ankle,
/// a fetlock; its parent and grandparent bend) is held at the WORLD point
/// (x, z) it had when the plant began, whatever the model does over it; its
/// height stays the clip's, and it is turned back by as much as the model
/// has turned since. A foot whose clip position is more than `maxDist`
/// world metres from the held point gives way and steps to the clip's place
/// over `blend` seconds, lifted `lift` metres at the middle; a foot no
/// longer `planted` eases back to the clip over `blend` without the lift.
/// The game says when a foot is planted (from the clip's phase: see
/// `animPhase`). `endJoint = -1` frees the slot.
export function animSetFootLock(handle: number, slot: number, endJoint: number, planted: boolean, maxDist: number = 0.2, blend: number = 0.15, lift: number = 0.0): void {
  bloom_anim_set_foot_lock(handle, slot, endJoint, planted ? 1 : 0, maxDist, blend, lift);
}

/// Foot lock `slot` pivots: while planted, a turn of the body past it does
/// not make it step; it turns on the spot where it stands, at most `twist`
/// radians off the body's heading (a start, a turn on the spot). Its reach
/// (`maxDist`) still lets it go. `twist = 0` (the default) turns it off.
export function animSetFootPivot(handle: number, slot: number, twist: number): void {
  bloom_anim_set_foot_pivot(handle, slot, twist);
}

/// Number of joints in the instance's skeleton.
export function animJointCount(handle: number): number { return bloom_anim_joint_info(handle, 0, 0); }
/// Parent of a joint (-1 for a root). Load-time: it searches.
export function animJointParent(handle: number, joint: number): number { return bloom_anim_joint_info(handle, joint, 1); }
/// Whether foot lock `slot` holds its foot now (after the last `animUpdate`).
export function animFootLocked(handle: number, slot: number): boolean { return bloom_anim_joint_info(handle, slot, 2) > 0.5; }

/// Seconds into the base clip (the mixer owns the clock; this reads it).
export function animTime(handle: number): number { return bloom_anim_time(handle, 0); }
/// Seconds into the masked layer's clip.
export function animLayerTime(handle: number): number { return bloom_anim_time(handle, 1); }
/// Base clip position as a 0..1 phase: footsteps, the end of a roll.
export function animPhase(handle: number): number { return bloom_anim_time(handle, 2); }

/// Play the base clip again from its start, crossfading from the pose it is
/// in now over `fade` seconds (0 = cut). `animPlay` of the clip already
/// playing is a no-op by contract (so it can be called every frame); this is
/// the explicit "again": a second blow, a one-shot that has finished.
export function animRestart(handle: number, fade: number = 0.0): void {
  bloom_anim_restart(handle, fade);
}

/// Set the base clip's clock to `seconds` (wrapped on a loop, clamped on a
/// one-shot, which counts as finished at its end). Call after `animPlay` to
/// start a clip part way in; the next `animUpdate` shows it, plus its dt.
/// A crossfade in flight carries on, and root motion does not count the jump.
export function animSeek(handle: number, seconds: number): void {
  bloom_anim_seek(handle, 0, seconds);
}
/// `animSeek` by a 0..1 phase of the base clip.
export function animSeekPhase(handle: number, phase: number): void {
  bloom_anim_seek(handle, 2, phase);
}
/// `animSeek` for the masked layer's clip (no effect while no layer is set).
export function animSeekLayer(handle: number, seconds: number): void {
  bloom_anim_seek(handle, 1, seconds);
}

// ---- EN-033: bone sockets ---------------------------------------------------

/// Joint index by name (exact, else case-insensitive substring). Call once at
/// load and cache — it parses a string, which must never happen per-frame
/// (perry-quirks #5). Returns -1 if not found.
export function findJoint(handle: number, name: string): number {
  return bloom_model_find_joint(handle, name as any);
}

/// One component of a joint's model-space 4x4 (column-major, 0..15).
/// Translation is 12/13/14. Model-space, not world: apply the same scale /
/// position / yaw you passed to `animUpdate` to place it in the world.
export function jointWorld(handle: number, joint: number, comp: number): number {
  return bloom_model_joint_world(handle, joint, comp);
}

// ---- Morph targets (blend shapes) -------------------------------------------
// docs/morph-targets.md. A model's morph SLOTS are its distinct target names
// over all its meshes (glTF `targetNames`): "jawOpen" on the face, the teeth
// and the tongue is one slot, and one weight drives all three. Weights belong
// to an animation instance and are drawn with its next `animUpdate` (set them
// before it). What is drawn is clamp(clip weights + these, -1, 1): authored
// `weights` channels in the clips play through the mixer like joints, and the
// weights set here add on top. Only skinned models morph.

declare function bloom_model_morph_count(model: number): number;
declare function bloom_model_morph_index(model: number, name: number): number;
declare function bloom_anim_set_morph_weight(handle: number, index: number, weight: number): void;
declare function bloom_anim_set_morph_weights(handle: number, first: number, count: number, w0: number, w1: number, w2: number, w3: number, w4: number): void;
declare function bloom_anim_clear_morphs(handle: number): void;
declare function bloom_anim_morph_weight(handle: number, index: number): number;

/// Number of morph slots (distinct target names) of a model; 0 without.
export function modelMorphCount(model: Model): number {
  return bloom_model_morph_count(model.handle);
}

/// Slot of the target called `name`, or -1. It compares strings: call it
/// once at load and keep the index (perry-quirks #5).
export function modelMorphIndex(model: Model, name: string): number {
  return bloom_model_morph_index(model.handle, name as any);
}

/// Set one slot's weight on an animation instance (-1..1, kept until changed
/// or cleared).
export function animSetMorphWeight(handle: number, index: number, weight: number): void {
  bloom_anim_set_morph_weight(handle, index, weight);
}

/// Set `weights.length` consecutive slots from `first`, five per native
/// call (a face of 60 shapes is 12 calls).
export function animSetMorphWeights(handle: number, first: number, weights: number[]): void {
  const n = weights.length;
  let i = 0;
  while (i < n) {
    let count = n - i;
    if (count > 5) {
      count = 5;
    }
    let w1 = 0;
    let w2 = 0;
    let w3 = 0;
    let w4 = 0;
    if (count > 1) { w1 = weights[i + 1]; }
    if (count > 2) { w2 = weights[i + 2]; }
    if (count > 3) { w3 = weights[i + 3]; }
    if (count > 4) { w4 = weights[i + 4]; }
    bloom_anim_set_morph_weights(handle, first + i, count, weights[i], w1, w2, w3, w4);
    i = i + count;
  }
}

/// Drop every weight set on this instance (the clips' weights stay).
export function animClearMorphs(handle: number): void {
  bloom_anim_clear_morphs(handle);
}

/// The weight a slot is drawn with: clips plus the set weights, clamped.
export function animMorphWeight(handle: number, index: number): number {
  return bloom_anim_morph_weight(handle, index);
}
