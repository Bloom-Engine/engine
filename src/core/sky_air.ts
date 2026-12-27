// The sky's air and clouds, further settings (re-exported by ../index). Engine side: native/shared/src/renderer/sky_air.rs.

declare function bloom_set_taa_far_match(on: number): number;

/**
 * Lets temporal anti-aliasing keep the history of a horizon more than 10 km away. TAA compares each
 * pixel's distance (metres along the view) with last frame's and gives the sky a distance of
 * 10,000: sea or land beyond that never matched the sky it meets, lost its history along the
 * horizon and stood there as a staircase. On, every distance past 10,000 counts as 10,000, the
 * sky's too. The price: past 10 km TAA no longer tells near from far, so what an island 12 km away
 * uncovers behind it may trail for a few frames (the colour test still applies). Perspective
 * cameras only; no effect on anything nearer. Off by default.
 */
export function setTaaFarMatch(on: boolean): boolean {
  return bloom_set_taa_far_match(on ? 1 : 0) !== 0;
}
