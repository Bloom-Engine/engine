declare function bloom_set_impulse_field(extent: number, texels: number, follow: number): number;
declare function bloom_set_impulse_decay_seconds(seconds: number): number;

/** Set the splat window (128 m, 256 texels, fixed by default). Changing size clears history.
 * Use a power of two from 128 to 1024. The field accepts 48 splats per frame. */
export function setImpulseField(extentMetres: number, texels: number, followCamera: boolean): boolean {
  return bloom_set_impulse_field(extentMetres, texels, followCamera ? 1 : 0) !== 0;
}

/** Seconds for a splat to fade to 2% of its strength. Defaults to 2. */
export function setImpulseDecaySeconds(seconds: number): boolean {
  return bloom_set_impulse_decay_seconds(seconds) !== 0;
}

declare function bloom_set_foliage_interactor(index: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number, radius: number, trample: number): number;
declare function bloom_set_foliage_interactor_count(count: number): number;
declare function bloom_get_foliage_interactor_limit(): number;
declare function bloom_set_impulse_spring(hz: number, damping: number): number;
declare function bloom_set_impulse_memory_seconds(seconds: number): number;

/** Live interactor `index`: a capsule from (ax, ay, az) to (bx, by, bz) of `radius` metres (a sphere when its ends
 *  meet), kept until set again. Materials that read the impulse field push their vertices out of it with
 *  `interactor_push`; the field's bush spring is pushed away from it, and `trample` (memory a second where it covers
 *  the ground fully, 0 for none) flattens grass that recovers over `setImpulseMemorySeconds`. Keep each body in the
 *  same slot from frame to frame. False past `getFoliageInteractorLimit()`, for a radius not above 0, a negative
 *  trample or a value that is not finite. */
export function setFoliageInteractor(index: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number, radius: number, trample: number): boolean {
  return bloom_set_foliage_interactor(index, ax, ay, az, bx, by, bz, radius, trample) !== 0;
}

/** Slots 0 .. count - 1 take part from the next frame on. False past `getFoliageInteractorLimit()`. */
export function setFoliageInteractorCount(count: number): boolean {
  return bloom_set_foliage_interactor_count(count) !== 0;
}

/** How many interactors this device takes: 64 on desktop and high-class devices, 32 on mid, 16 on low. */
export function getFoliageInteractorLimit(): number {
  return bloom_get_foliage_interactor_limit();
}

/** The bush spring: natural frequency in hertz (0.05 .. 20, default 1.5) and damping ratio (0 .. 1, default 0.5:
 *  one swing back of about 16%, then settled). 1 springs back without overshoot. */
export function setImpulseSpring(hz: number, damping: number): boolean {
  return bloom_set_impulse_spring(hz, damping) !== 0;
}

/** Seconds for trampled grass to recover to 2% of its flattening. Defaults to 30. */
export function setImpulseMemorySeconds(seconds: number): boolean {
  return bloom_set_impulse_memory_seconds(seconds) !== 0;
}
