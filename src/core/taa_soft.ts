// The full TAA's soft read of the newest frame (re-exported by ../index). Engine side: native/shared/src/renderer/taa_soft.rs.

declare function bloom_set_taa_soft_current(radius: number): number;

/**
 * Fewer single-pixel dots in fast motion below native render scale. TAA reads the newest frame with a sharp filter
 * and evens out its flaws over several frames. Where there is no past to do so (fast motion, freshly uncovered
 * places, water and other transparent surfaces), the newest frame stands nearly alone, and those flaws show as dots
 * and hard rims. This reads it with a soft filter there, and only there: a settled picture stays as it is.
 *
 * `radius` is the soft filter's, in pixels of the render resolution, kept within 0 to 1. `0`, the default, is off;
 * `0.25` is the measured value; more is softer. A value that is not a number counts as 0.
 *
 * It costs sharpness: 9 to 11 % less in a game's moving pictures at 0.25 (scale 0.68), with a third to four fifths
 * fewer dots. Ground that rushes past close by gets softer too, and specks smaller than a render pixel may stand out
 * more. Four more texture reads for each pixel where it acts, none elsewhere.
 *
 * Only the engine's full TAA has it, at a render scale from 0.65 to below 0.95: no effect with a platform upscaler
 * (`setPlatformUpscaler`) or the mobile temporal upscale (`TemporalUpscale.Mobile`, or `Auto` where it picks that).
 */
export function setTaaSoftCurrent(radius: number): boolean {
  return bloom_set_taa_soft_current(radius) !== 0;
}
