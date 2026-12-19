declare function bloom_set_white_balance(kelvin: number, strength: number): number;

/**
 * Neutralise light of this colour temperature (1000–25000 K) before exposure.
 * Strength blends from off (0) to full correction (1). Nonpositive kelvin
 * also turns it off. Use 6504 K for the engine's D65 white.
 */
export function setWhiteBalance(kelvin: number, strength: number): boolean {
  return bloom_set_white_balance(kelvin, strength) !== 0;
}
