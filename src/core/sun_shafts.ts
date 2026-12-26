declare function bloom_set_sun_shaft_reach(metres: number): number;

/** Metres of air a sun shaft needs in front of a surface to show: a near figure is not veiled by
 * the glow behind it. 0 (the default) adds the shafts alike at every distance. */
export function setSunShaftReach(metres: number): boolean {
  return bloom_set_sun_shaft_reach(metres) !== 0;
}
