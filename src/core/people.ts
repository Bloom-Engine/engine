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
declare function bloom_set_leaf_material_profile(suffix: string, red: number, green: number, blue: number): number;
/** How much sunlight, lamp light and sky light passes through the leaves of materials whose name ends with `suffix`:
 * a share of the base colour per linear RGB channel. Every cut-out non-metal is a leaf unless told otherwise, with an
 * olive-like default (0.20, 0.265, 0.007, a thick leaf from PROSPECT-D). Thin leaves: a broadleaf about
 * (0.56, 0.63, 0.04), grass (0.86, 0.94, 0.08). 0, 0, 0 for nets, fences and other cut-outs that are not leaves.
 * A negative red brings back the default. Holds for models loaded before and after. */
export function setLeafTransmission(suffix: string, red: number, green: number, blue: number): boolean {
  return bloom_set_leaf_material_profile(suffix, red, green, blue) !== 0;
}
declare function bloom_set_model_leaf_transmission(handle: number, red: number, green: number, blue: number): number;
/** The same for every mesh of one loaded model, over its materials' settings. False when the model is not loaded. */
export function setModelLeafTransmission(model: number, red: number, green: number, blue: number): boolean {
  return bloom_set_model_leaf_transmission(model, red, green, blue) !== 0;
}
declare function bloom_set_strand_light(pixels: number): number;
/** Light the individual fibre ribbons of a groom (setFiberMaterialProfile 2) once per strand and step along it, instead of
 * at every pixel of every layer: the same picture for a fraction of the time when a head is close. `pixels` is the step
 * on screen; 8 is a good value, 0 (the default) turns it off. For skinned, blended meshes made of ribbons two vertices
 * wide (vertices no triangle uses are allowed); any other hair is lit per pixel, and the log says once which model's and
 * why. (native/shared/src/renderer/strand_light.rs) */
export function setStrandLight(pixels: number): void {
  bloom_set_strand_light(pixels);
}
declare function bloom_set_strand_light_steps(steps: number): number;
/** The fewest samples setStrandLight takes along the longest strand of a head, however small it is on screen: 2 to 24.
 * 24 is the default. A head two metres away and more needs only a few, so a lower number makes distant hair
 * cheaper, and close hair stays as it is; 6 is a good first try. Under 24 the number of samples changes in a few
 * fixed steps, and only once a head has clearly come nearer or gone further away. */
export function setStrandLightSteps(steps: number): void {
  bloom_set_strand_light_steps(steps);
}
declare function bloom_strand_light_ready(): number;
/** Whether nothing is left to wait for before hair is drawn with setStrandLight. Its shaders compile in the background, from the
 * moment setStrandLight and setFiberMaterialProfile 2 are set and a model with such hair is loaded; hair drawn sooner
 * holds its frame up until they are done. A loading screen can load its heads, apply its settings and ask each frame
 * until this returns true: the first call starts the work. True while setStrandLight is off or no loaded model has hair
 * for it, so ask after loading. On the web nothing compiles ahead of its first use, and it always returns true. If no
 * background thread can be started, it returns true once none is compiling. In these two cases the first draw compiles
 * the shaders, and its frame waits. A shader that failed to compile is an error, which this call does not report. */
export function strandLightReady(): boolean {
  return bloom_strand_light_ready() !== 0;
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
 * A character out of the picture takes no tile. Another figure over a character is drawn into its tile from the figure's
 * `_ray_proxy` mesh, if its model has one (all but the nearest within 0.25 m), else from its full meshes, which costs.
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

declare function bloom_register_fabric(name: string, filePrefix: string, tileMetres: number, yarnsU: number, yarnsV: number,
  weaveRepeatU: number, weaveRepeatV: number, sheenRed: number, sheenGreen: number, sheenBlue: number, sheenRoughness: number): number;
declare function bloom_register_cooked_fabric(name: string, filePrefix: string): number;
declare function bloom_set_fabric_material_shift(nameSuffix: string, moved: number): number;
declare function bloom_set_fabric_detail(level: number): number;
declare function bloom_fabrics_ready(): number;
declare function bloom_set_fabric_facet_shading(on: number): number;

/** Register a woven fabric for the tiling fabric layer (engine side: native/shared/src/renderer/fabric_layer.rs).
 * A skinned garment whose glTF material has `extras.cloth = { "fabric": name, "tile_m": tileMetres }` and a second
 * texture coordinate set in metres of cloth (u across the warps, v along the warp) then shows this fabric's yarns,
 * tiled; the garment's own maps keep the dye, the folds and the dirt, and the blue channel of its metal-rough map wears
 * the yarns away. Models loaded before or after are both taken. Materials that name no registered fabric are unchanged.
 *
 * The fabric's six images are read from `filePrefix` + `_albedo.png`, `_ao.png`, `_rough.png`, `_height.png`,
 * `_sheen.png` and `_normal.png`: square, a power of two, all one size, one tile of `tileMetres` each.
 * `yarnsU`/`yarnsV` are the yarns on the tile and `weaveRepeatU`/`weaveRepeatV` the yarns in one repeat of the weave;
 * the repeat must divide the yarns, because each tile-sized cell is moved by whole repeats so that the tile does not
 * show. The sheen colour (0..1) and roughness are the fuzz of the fibres. The fuzz's shape comes from published data
 * under the Apache License 2.0: a game that ships the engine must include THIRD_PARTY_NOTICES.md.
 * Returns false, with a line in the log, when the description or a file is refused. On the web the page fetches the six files. */
export function registerFabric(name: string, filePrefix: string, tileMetres: number, yarnsU: number, yarnsV: number,
  weaveRepeatU: number, weaveRepeatV: number, sheenRed: number, sheenGreen: number, sheenBlue: number, sheenRoughness: number): boolean {
  return bloom_register_fabric(name, filePrefix, tileMetres, yarnsU, yarnsV, weaveRepeatU, weaveRepeatV,
    sheenRed, sheenGreen, sheenBlue, sheenRoughness) !== 0;
}

/** `registerFabric` from a fabric cooked with `bloom-cook fabric`: `filePrefix` + `.bc.fabric` or `.astc.fabric`,
 * whichever the device samples (docs/cooked-asset-store.md). The file holds the tile, the yarns, the weave and the
 * sheen, and every mip level, so nothing is decoded or worked out at start and the maps take less memory.
 * A device that samples neither format, or whose file is missing beside the other, gets it decoded at half the size,
 * with a line in the log. `setTextureArrayDetail` and the device class leave out top levels as for a cooked texture
 * array. A name registered before is replaced, however it was registered.
 * Returns false, with a line in the log, when no file is there or it is broken or of another cooker version. */
export function registerCookedFabric(name: string, filePrefix: string): boolean {
  return bloom_register_cooked_fabric(name, filePrefix) !== 0;
}

/** Whether the cells of a fabric are moved on materials whose name ends in `nameSuffix` (default: moved).
 * Unmoved, the tile repeats exactly: for a printed or striped cloth whose pattern must run on. */
export function setFabricMaterialShift(nameSuffix: string, moved: boolean): boolean {
  return bloom_set_fabric_material_shift(nameSuffix, moved ? 1 : 0) !== 0;
}

/** How much of the light on a fabric's yarns is worked out: 2 sums the sun's light and fuzz over the yarns' normals,
 * 1 sums the sun's light and corrects the fuzz per fabric, 0 lights the fabric's maps as any surface.
 * applyQualityPreset sets it (presets 0 to 2: 0; preset 3: 1; the highest: 2); call this after it to override. */
export function setFabricDetail(level: number): void {
  bloom_set_fabric_detail(level);
}

/** Whether nothing is left to wait for before garments are drawn. Their shaders compile in the background, seconds on a
 * machine that has not seen them before; a garment drawn sooner holds its frame up until they are done. They include those
 * of a figure that fades between its mesh levels or in and out. A loading
 * screen can register its fabrics, apply the quality preset (a change of setFabricDetail's level or of the facet shading
 * compiles again) and ask each frame until this returns true: the first call starts the work. True when no fabric is
 * registered. On the web nothing compiles ahead of its first use, and it always returns true. If no background thread
 * can be started, it returns true once none is compiling. In these two cases the first draw compiles the shaders, and
 * its frame waits. A shader that failed to compile is an error, which this call does not report. */
export function fabricsReady(): boolean {
  return bloom_fabrics_ready() !== 0;
}

/** Whether a yarn that faces the sun more than the cloth does is dimmed, as yarns standing in their neighbours' shade
 * are (default on). For comparison. */
export function setFabricFacetShading(on: boolean): void {
  bloom_set_fabric_facet_shading(on ? 1 : 0);
}
