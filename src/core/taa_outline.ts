declare function bloom_set_taa_outline_history(on: number): number;

/** Below native render scale, let thin outlines (grass, twigs, leaf edges) keep their temporal
 * history while they tremble or the camera walks: they stop flickering and breaking into blocks,
 * and lag a little more in a very fast camera swing. Off by default. */
export function setTaaOutlineHistory(on: boolean): boolean {
  return bloom_set_taa_outline_history(on ? 1 : 0) !== 0;
}
