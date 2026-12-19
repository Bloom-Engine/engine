// The scene-luminance meter (#819): how bright the scene is before exposure, read a frame or two
// late and never waited for, for a game that sets its own exposure and corrects it slowly by what
// it meters (re-exported by ../game, so from /core and the package root). Engine side:
// native/shared/src/renderer/luminance_meter.rs.

declare function bloom_get_scene_luminance(percentile: number): number;
declare function bloom_get_scene_luminance_age(): number;

/**
 * The scene's luminance before exposure at `percentile` (0..100; 50 is the median, 90 the bright
 * end), or -1 while there is no reading yet.
 *
 * Units are the engine's linear HDR units, not cd/m²: lights are artist-scaled, tuned so that an
 * exposure of 1.0 looks right. The value is metered from the picture the composite turns into the
 * screen's image (after TAA, upscaling, depth of field, motion blur when they are on), before any
 * exposure, the same picture auto-exposure meters. It works with setAutoExposure on or off.
 * The scene compose pass caps that picture's luminance at 50, so a brighter pixel reads as 50.
 *
 * The first call starts the meter; its first reading comes back a frame or two later. The meter
 * costs nothing until called and stops 120 frames after the last call. Any number of percentiles a
 * frame cost no more than one. log2 of the value gives a relative EV (not EV100).
 */
export function getSceneLuminance(percentile: number): number {
  return bloom_get_scene_luminance(percentile);
}

/** How many frames old getSceneLuminance's reading is, or -1 while there is none. */
export function getSceneLuminanceAge(): number {
  return bloom_get_scene_luminance_age();
}
