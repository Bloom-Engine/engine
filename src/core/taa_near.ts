// The TAA's near match (re-exported by ../index). Engine side: native/shared/src/renderer/taa_near.rs.

declare function bloom_set_taa_near_match(distance: number): number;

/**
 * Smooth edges on something that travels with the camera, such as a vehicle or a figure seen from behind. TAA
 * evens out edges with the frames before, and tells by the depth whether those show the same surface. It expects a
 * surface that stands still in the world, so one that keeps its distance to a moving camera lost its past on every
 * frame and stayed jagged. With this, a past at the present distance counts too.
 *
 * `distance` is measured from the camera along the view, in world units, and is kept within 0 to 10,000. `0`, the
 * default, is off; take a little more than the distance to the far end of the vehicle. A value that is not a number
 * counts as 0. A still camera and surfaces beyond the distance are not affected.
 *
 * Works in the engine's full TAA at every render scale and in the mobile temporal upscale (`TemporalUpscale.Mobile`,
 * or `Auto` where it picks that), with a perspective camera. No effect with a platform upscaler
 * (`setPlatformUpscaler`) or an orthographic camera.
 */
export function setTaaNearMatch(distance: number): boolean {
  return bloom_set_taa_near_match(distance) !== 0;
}
