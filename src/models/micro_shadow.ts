// Micro-shadowing: a material's ambient-occlusion map also occludes direct light.
// Engine side: native/shared/src/renderer/micro_shadow.rs.

declare function bloom_set_material_micro_shadow(suffix: string, strength: number): number;
declare function bloom_set_micro_shadow_default(strength: number): number;

/**
 * Micro-shadowing strength of imported glTF materials whose name ends with `suffix`
 * (case-sensitive; the longest matching suffix wins), for models loaded before and
 * after, skinned included. The material's AO map then also darkens the sun and the
 * local lights where it is dark (inside a mouth, a nostril, a cloth fold), not only
 * the indirect light: 0 none, 1 full. A rule overrides `setMicroShadowDefault`, so 0
 * exempts a material from it; a negative strength removes the rule. False for an
 * empty suffix or a strength above 1.
 */
export function setMaterialMicroShadow(suffix: string, strength: number): boolean {
  return bloom_set_material_micro_shadow(suffix, strength) !== 0;
}

/**
 * Micro-shadowing strength (0..1) of every material no `setMaterialMicroShadow` rule
 * names. 0, the default, leaves the picture exactly as it was. False outside 0..1.
 */
export function setMicroShadowDefault(strength: number): boolean {
  return bloom_set_micro_shadow_default(strength) !== 0;
}
