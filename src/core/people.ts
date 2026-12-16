// People: skin, hair, eyes and the characters' own sun shadow tiles (re-exported by ./index).
// Engine side: native/shared/src/renderer/skin_profile.rs, native/shared/src/character_shadows.rs,
// native/shared/src/renderer/skin_scattering.rs.

declare function bloom_set_skin_material_profile(nameSuffix: string, red: number, green: number, blue: number): number;
/** Match opaque metallic/roughness materials on skinned GLBs by case-sensitive name suffix.
 * Channel widths (0..1) are the diffuse wrap where the skin curves at a 1 cm radius (a nose, an ear, a lip);
 * flatter skin wraps in proportion to its curvature, so a cheek stays close to plain diffuse. Three zeros remove the profile.
 * The longest matching suffix wins, including for previously loaded models. */
export function setSkinMaterialProfile(nameSuffix: string, red: number, green: number, blue: number): boolean {
  return bloom_set_skin_material_profile(nameSuffix, red, green, blue) !== 0;
}
declare function bloom_set_fiber_material_profile(suffix: string, value: number): number;
/** Skinned glTF suffix. Use (0, 1] for hair cards, 2 for individual fibre ribbons, [-1, 0) for fleece, -2 for woven costume, -3 for woven costume without the built-in yarn relief, or 0 to clear.
 * Woven costume reads coverage and yarn type from the otherwise unused red channel of its metallic-roughness map;
 * -3 keeps its grazing sheen and wool roughness for cloth whose yarns are already in its own maps. */
export function setFiberMaterialProfile(suffix: string, value: number): boolean {
  return bloom_set_fiber_material_profile(suffix, value) !== 0;
}
declare function bloom_set_eye_material_profile(suffix: string, value: number): number;
/** Set wet eye or socket shading on skinned material names ending in suffix. Positive values add a corneal lobe, negative values strengthen the authored occlusion shell. Zero clears the profile. */
export function setEyeMaterialProfile(suffix: string, value: number): boolean {
  return bloom_set_eye_material_profile(suffix, value) !== 0;
}
declare function bloom_set_character_shadow_capacity(tiles: number): number;
/** Reserve high-resolution sun shadow tiles for nearby characters (0-8). Call before initWindow, like setShadowMapSize:
 * each tile is one more depth layer the size of the cascades (setShadowMapSize): 16 MB at 2048, 64 MB at 4096, 4 MB at 1024. False after the window exists. */
export function setCharacterShadowCapacity(tiles: number): boolean {
  return bloom_set_character_shadow_capacity(tiles) !== 0;
}
declare function bloom_set_character_shadows(count: number, range: number): number;
/** Give the nearest `count` characters within `range` metres their own sun shadow tile (about 1 mm texels at 2048),
 * drawn every frame with everything over them; receivers on and near them sample it instead of the cascades.
 * Sun only: local lights keep their own shadows. 0 turns it off. False above the capacity reserved before initWindow. */
export function setCharacterShadows(count: number, range: number): boolean {
  return bloom_set_character_shadows(count, range) !== 0;
}
declare function bloom_set_portrait_shadow_range(value: number): number;
/** Set the near shadow cascade reach in metres for a portrait and soften lamp penumbrae. Zero restores the standard fit and filtering. */
export function setPortraitShadowRange(value: number): void {
  bloom_set_portrait_shadow_range(value);
}
declare function bloom_set_skin_scattering_capacity(on: number): number;
/** Reserve the skin's colour target in the main pass (one RGBA16F target and one more of the same size, 16 bytes a pixel
 * together). Call before initWindow. Not available with the reduced scene shader (low tier, mobile) or under five colour
 * attachments: setSkinScattering then returns false. False after the window exists. */
export function setSkinScatteringCapacity(on: boolean): boolean {
  return bloom_set_skin_scattering_capacity(on ? 1 : 0) !== 0;
}
declare function bloom_set_skin_scattering(radiusRed: number, radiusGreen: number, radiusBlue: number, albedoRed: number, albedoGreen: number, albedoBlue: number): number;
/** Subsurface scattering on the materials of setSkinMaterialProfile: light entering the skin leaves it up to a few millimetres
 * away. Radii are the per-channel scattering radius in millimetres (Cycles' random-walk subsurface radius; skin is about
 * 3.67, 1.37, 0.68), albedo the skin's mean linear albedo, which shapes the profile. Close up the passes replace the profile's
 * wrap; at a distance, where the radius is under a pixel, the wrap stays. Three zero radii turn it off.
 * False without setSkinScatteringCapacity or for values out of range. */
export function setSkinScattering(radiusRed: number, radiusGreen: number, radiusBlue: number, albedoRed: number, albedoGreen: number, albedoBlue: number): boolean {
  return bloom_set_skin_scattering(radiusRed, radiusGreen, radiusBlue, albedoRed, albedoGreen, albedoBlue) !== 0;
}
