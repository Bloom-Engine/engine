// Where the height fog begins (re-exported by ../game). Engine side:
// native/shared/src/renderer/fog_start.rs.

declare function bloom_set_fog_start(d0: number, ramp: number): number;

/**
 * Start the fog (`setFog`) `d0` metres from the camera: nothing before it, the
 * full density `ramp` metres later, rising smoothly in between. The fog is
 * integrated along each view ray from there, so a thin far-air density can
 * haze distant land without lifting the shadows close by. 0 and 0 (the
 * default) is fog from the camera, as before.
 */
export function setFogStart(d0: number, ramp: number = 0): boolean {
  return bloom_set_fog_start(d0, ramp) !== 0;
}
