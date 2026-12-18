declare function bloom_set_dof_bokeh(enabled: number): number;
declare function bloom_set_dof_lens(focalMm: number, fNumber: number, sensorHeightMm: number): number;

/**
 * Opt into disc bokeh for setDepthOfField. Default false. MobileLow keeps
 * the original gather. setDepthOfFieldRange caps the radius at up to 5%
 * of frame height. A zero aperture still turns depth of field off.
 */
export function setDepthOfFieldBokeh(enabled: boolean): boolean {
  return bloom_set_dof_bokeh(enabled ? 1 : 0) !== 0;
}

/**
 * Use a thin lens for bokeh. Focal length and sensor height are in mm,
 * focus and sharp ranges in metres. A positive f-number replaces the
 * aperture scale. Pass fNumber <= 0 to use that scale again.
 */
export function setDepthOfFieldLens(focalMm: number, fNumber: number, sensorHeightMm: number): boolean {
  return bloom_set_dof_lens(focalMm, fNumber, sensorHeightMm) !== 0;
}
