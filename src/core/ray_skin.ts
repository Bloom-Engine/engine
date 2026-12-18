// Skinned meshes in the ray scene (re-exported by ../index and ./index).
// Engine side: native/shared/src/renderer/pt_dyn_still.rs.

declare function bloom_set_ray_skin_cut(far: number, behind: number): number;
declare function bloom_set_ray_skin_turns(from: number, every: number): number;

/**
 * Where skinned meshes stop being posed in the ray scene. Past `far` metres from the camera, or
 * behind it past `behind`, a skinned mesh (a person, an animal) is not skinned again nor its ray
 * geometry refitted: it stays in the ray scene at the pose it was last posed in, moved with its body
 * every frame. It still casts its traced shadow and bounce light, from a pose that may be out of
 * date: a walker's legs held mid-stride. Nearer, or in front within `behind`, it is posed every
 * frame as before. 0 turns either off; both 0 (the default) is no cut. Morphed meshes are never cut.
 * Counted on BLOOM_PASS_STATS' rays line as skins-cut. Returns false where it is not applied.
 */
export function setRaySkinCut(far: number, behind: number): boolean {
  return bloom_set_ray_skin_cut(far, behind) !== 0;
}

/**
 * Skinned meshes posed in the ray scene in turns. Past `from` metres from the camera (and short of
 * `setRaySkinCut`'s distance, past which nothing is posed), a skinned mesh is posed in the ray scene
 * one frame in `every`, neighbours on different frames, and in between held at its last pose, moved
 * with its body: its traced shadow and bounce come from a pose at most `every - 1` frames old. The
 * frame cost of posing those meshes falls to about 1 / `every`. `from` 0 or `every` under 2 (the
 * default) is off. Morphed meshes are never held. Counted on BLOOM_PASS_STATS' rays line with the
 * cut, as skins-cut. Returns false where it is not applied.
 */
export function setRaySkinTurns(from: number, every: number): boolean {
  return bloom_set_ray_skin_turns(from, every) !== 0;
}
