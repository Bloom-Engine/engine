// The full TAA's soft read of the newest frame (re-exported by ../index). Engine side: native/shared/src/renderer/taa_soft.rs.

declare function bloom_set_taa_soft_current(radius: number): number;

/**
 * Fewer single-pixel dots in fast motion below native render scale. TAA reads the newest frame with a sharp filter
 * and evens out its flaws over several frames. Where there is no past to do so (fast motion, freshly uncovered
 * places, water and other transparent surfaces), the newest frame stands nearly alone, and those flaws show as dots
 * and hard rims. This reads it with a soft filter there, and only there: a settled picture hardly changes.
 *
 * `radius` is the soft filter's, in pixels of the render resolution, kept within 0 to 1. `0`, the default, is off;
 * `0.25` is the measured value; more is softer. A value that is not a number counts as 0.
 *
 * It costs sharpness wherever it acts: ground that rushes past close by and thin wires in fast motion get softer.
 * At 0.25, test scenes of nothing but fine detail in fast motion had 60 to 73 % fewer dots and 29 to 51 % less
 * sharpness; a game's whole pictures 34 to 80 % and 9 to 11 % (at scale 0.68, with an earlier form that kept a
 * residual which now fades out). Four more texture reads for each pixel where it acts, none elsewhere.
 *
 * Only the engine's full TAA has it, at a render scale from 0.65 to below 0.95: no effect with a platform upscaler
 * (`setPlatformUpscaler`) or the mobile temporal upscale (`TemporalUpscale.Mobile`, or `Auto` where it picks that).
 */
export function setTaaSoftCurrent(radius: number): boolean {
  return bloom_set_taa_soft_current(radius) !== 0;
}
