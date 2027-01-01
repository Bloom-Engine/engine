// Short-range contact occlusion (re-exported by ./index).
// Engine side: native/shared/src/renderer/contact_occlusion_pass.rs; docs/contact-occlusion.md.

declare function bloom_set_contact_occlusion(strength: number): number;
declare function bloom_set_contact_occlusion_radius(metres: number): number;
declare function bloom_set_contact_occlusion_downscale(divisor: number): number;
declare function bloom_set_ambient_occlusion_in_light(share: number): number;

/**
 * Short-range contact occlusion: the dark line where something touches or
 * nearly touches a surface (feet, hems, stones), on sky and ambient light
 * only. The exponent on the near visibility, 0 to 1. 0, the default, is off
 * and costs nothing; 0.8 is a good start, 0.5 to 0.6 in rooms lit by lamps.
 * No quality preset switches it on. See docs/contact-occlusion.md.
 */
export function setContactOcclusion(strength: number): boolean {
  return bloom_set_contact_occlusion(strength) !== 0;
}

/** Reach of the contact occlusion in metres, 0.03 to 0.5 (default 0.15). */
export function setContactOcclusionRadius(metres: number): boolean {
  return bloom_set_contact_occlusion_radius(metres) !== 0;
}

/**
 * Size of the contact occlusion pass as a divisor of the render resolution:
 * 1, 2, or 0 (the default) for 1 up to 1.5 million render pixels and 2 above.
 */
export function setContactOcclusionDownscale(divisor: number): boolean {
  return bloom_set_contact_occlusion_downscale(divisor) !== 0;
}

/**
 * How much of the ambient occlusion also applies where the sun's shadow map
 * says lit, 0 to 1. 0 (the default) in sunshine; towards 1 when it is
 * overcast, at dusk and at night, when nearly all light is ambient. Today it
 * reaches the contact occlusion only: the wide occlusion (`setSsaoEnabled`)
 * keeps its own weight, and with `setContactOcclusion(0)` this does nothing.
 */
export function setAmbientOcclusionInLight(share: number): boolean {
  return bloom_set_ambient_occlusion_in_light(share) !== 0;
}
