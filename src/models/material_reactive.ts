// Temporal-reactive coverage per material (docs/temporal-reactive-coverage.md).
// Engine side: native/shared/src/renderer/material_reactive.rs.

declare function bloom_set_material_reactive(material: number, mode: number): number;
declare function bloom_set_material_reactive_profile(suffix: string, scale: number): number;
declare function bloom_set_material_reactive_value(suffix: string, value: number): number;
declare function bloom_materials_ready(): number;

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

/**
 * Mark opaque and alpha-cut (MASK) glTF materials whose name ends with `suffix`
 * (case-sensitive; the longest matching suffix wins) for the platform upscaler
 * (MetalFX, `setPlatformUpscaler`): the pixels they cover after the alpha cut write
 * `value` into its reactive mask, so it keeps that much less of its old frames there.
 * For thin cut-out detail, such as leaf cards, that smears while the camera moves.
 * 0 is the default (and clears the rule); it holds for models loaded before and after.
 * BLEND materials use `setMaterialReactiveProfile`. Costs nothing while no material
 * has a value or no platform upscaler is in use; TAA does not read it.
 * Custom opaque materials write their own value from an authored
 * `@fragment fn fs_reactive_mask(...) -> @location(0) f32`.
 * False for an empty suffix or a value outside 0..1.
 */
export function setMaterialReactiveValue(suffix: string, value: number): boolean {
  return bloom_set_material_reactive_value(suffix, value) !== 0;
}

/**
 * Whether nothing is left to wait for before custom translucent materials
 * (`compileTransparentMaterial` and the like) are drawn under TAA, TSR or a platform upscaler: each
 * needs a second pipeline there.
 * With TAA on, these compile in the background once a material with an authored `fs_reactive` is
 * compiled, or once blended or refractive glTF materials were drawn; a material drawn sooner holds
 * its frame up until its own is done. A loading screen can compile its materials, apply the quality
 * settings and `setMaterialReactive`, and ask each frame until this returns true: the first call
 * starts the work. It says nothing about other shaders.
 *
 * True does not always mean compiled. It is also true while TAA is off, and before the work above has
 * a reason to start: with materials of which none has an `fs_reactive` in use, until the first frame that
 * draws blended or refractive glTF materials. On the web nothing compiles ahead of its first use, and
 * it always returns true. If no background thread can be started, it returns true once none is compiling.
 * In all these cases the first draw compiles what it needs, and its frame waits. A pipeline that failed to
 * compile is an error, which this call does not report.
 */
export function materialsReady(): boolean {
  return bloom_materials_ready() !== 0;
}
