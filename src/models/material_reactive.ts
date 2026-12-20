// Temporal-reactive coverage per material (docs/temporal-reactive-coverage.md).
// Engine side: native/shared/src/renderer/material_reactive.rs.

declare function bloom_set_material_reactive(material: number, mode: number): number;
declare function bloom_set_material_reactive_profile(suffix: string, scale: number): number;

/** `setMaterialReactive` mode: the material writes no temporal-reactive coverage. */
export const MATERIAL_REACTIVE_OFF = 0;
/** `setMaterialReactive` mode: the default, coverage as the shader writes it. */
export const MATERIAL_REACTIVE_DEFAULT = 1;

/**
 * Whether a custom compiled material (`compileTransparentMaterial` and the like) with
 * an authored `fs_reactive` writes temporal-reactive coverage. With TAA or TSR on,
 * covered pixels take at least that share of the current frame, which keeps moving
 * or changing see-through surfaces free of trails but drops history, and with it
 * the edge smoothing, under them. `MATERIAL_REACTIVE_OFF` (0) for a thin overlay
 * that moves with what is under it; `MATERIAL_REACTIVE_DEFAULT` (1) brings the
 * coverage back. False for an unknown material or another mode.
 */
export function setMaterialReactive(material: number, mode: number): boolean {
  return bloom_set_material_reactive(material, mode) !== 0;
}

/**
 * The same for imported glTF materials whose name ends with `suffix` (case-sensitive;
 * the longest matching suffix wins), for models loaded before and after. Their blended
 * draws mark coverage = alpha x `scale`: 1 is the default, 0 none (an eye occlusion
 * shell or a tear film, which sit on the eye and move with it), between scales it.
 * Ordinary sorted blending only: weighted OIT, transmission, layered PBR and
 * strand-lit hair keep theirs. False for an empty suffix or a scale outside 0..1.
 */
export function setMaterialReactiveProfile(suffix: string, scale: number): boolean {
  return bloom_set_material_reactive_profile(suffix, scale) !== 0;
}
