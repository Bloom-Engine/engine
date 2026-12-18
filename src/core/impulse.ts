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
