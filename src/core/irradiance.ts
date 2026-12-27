// Baked irradiance boxes (re-exported by ../game). Engine side:
// native/shared/src/renderer/irradiance_boxes.rs.

declare function bloom_set_irradiance_box(box: number, data: string, contact: number): number;
declare function bloom_set_irradiance_box_intensity(box: number, value: number): number;

/**
 * Set a baked box of irradiance probes, with a probe count of your choice. `box` is 0, the outer
 * box; 1 is reserved for an inner box and returns false for now.
 *
 * `data` is numbers separated by white space: the first probe's position (x y z), the spacing in
 * metres (x y z), the probe counts (x y z, each at least 2, at most 256 probes in all), then 17
 * numbers a probe, x fastest, then y, then z: four L0/L1 rows (constant, x, y, z) for red, green,
 * blue and sky visibility, and the probe's validity.
 *
 * The box reaches from the first probe to the last; outside it the light gives way to the open sky
 * over one probe spacing.
 *
 * Validity, 0 to 1, is the probe's weight in the blend with its neighbours, as you send it: the
 * engine judges nothing. With 1 everywhere the blend is the plain one. Only a probe with exactly 0
 * is unusable: its numbers are replaced by those of the nearest usable probes. (Weights are kept
 * in steps of 1/255 and are at least 4/255.)
 *
 * `contact` not 0: blend all eight probes round a place and enable enhanced GTAO, for the whole
 * picture. An empty string removes the box. The intensity goes back to 1. The box stays from frame
 * to frame: set it once, not every frame.
 *
 * The outer box and `setIrradianceVolume` take each other's place. False, and nothing changes, if
 * the data is not valid.
 */
export function setIrradianceBox(box: number, data: string, contact: number): boolean {
  return bloom_set_irradiance_box(box, data, contact) !== 0;
}

/**
 * Scale a box's red, green and blue, not its sky visibility. 1 after `setIrradianceBox`; below 0
 * counts as 0. False if that box is not set or the value is not finite.
 */
export function setIrradianceBoxIntensity(box: number, value: number): boolean {
  return bloom_set_irradiance_box_intensity(box, value) !== 0;
}
