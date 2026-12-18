// When a moving sun re-bakes the sky and redraws the shadow cascades, and how much sun its shadow keeps
// (re-exported by ../index).
// Engine side: native/shared/src/renderer/sun_rebake.rs and ShadowMap::light_hold_degrees.

declare function bloom_light_config(key: number, value: number): number;

/**
 * How far the sun may move from its last sky bake before the sky (its LUT, the procedural IBL and the
 * sun-shaft and fog tints) re-bakes: an angle in degrees (default 0.02) and a relative intensity change
 * (default 0.005, half a percent). Measured from the last bake, so small steps add up and bake once past
 * it. Until then the sky and its lighting are up to that much behind the sun; the sun disk follows at once.
 * 0 and 0 re-bake on any change.
 */
export function setSkyRebakeThreshold(degrees: number, relativeIntensity: number): boolean {
  return bloom_light_config(10, degrees) !== 0 && bloom_light_config(11, relativeIntensity) !== 0;
}

/**
 * How far the sun light may turn from where the shadow cascades were drawn before they are redrawn, in
 * degrees (default 0.02; 0 redraws on any change). Measured from the drawn direction, so small steps add
 * up. A shadow is at most that angle off. Ignored while cascade stagger is on (it holds 0.15 degrees).
 */
export function setShadowLightHold(degrees: number): boolean {
  return bloom_light_config(12, degrees) !== 0;
}

/**
 * The share of the sun a surface in the sun's shadow still gets, 0 to 0.03 (default 0.03). The 3 %
 * stands in for light the scene does not otherwise bring into the shade; a game that lights its shade
 * itself (the sky, its own bounce light, SSGI) can lower it so that sun and shade differ as much as they
 * should. Rooms and traced diffuse light take none already.
 */
export function setSunShadowFloor(share: number): boolean {
  return bloom_light_config(13, share) !== 0;
}

/**
 * How strongly the environment lights surfaces diffusely, on its own. By default (or with a negative
 * value) it follows setEnvIntensity, which also scales the environment's reflections and the sky. A game
 * that lights the shade from the sky itself (its own ambient, from a physical sky) can take the
 * environment's diffuse light down here, so the sky's light is counted once, and keep its reflections.
 */
export function setEnvDiffuseIntensity(intensity: number): boolean {
  return bloom_light_config(14, intensity) !== 0;
}
