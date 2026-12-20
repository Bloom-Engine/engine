declare function bloom_set_texture_array_detail(dropLevels: number, maxSize: number): number;

/**
 * How much of a texture array the device keeps: `dropLevels` top mip levels
 * left out, and then more until the largest edge is at most `maxSize` texels
 * (0: no cap). Applies to arrays loaded afterwards with `loadTextureArray`
 * (from the cooked mip chain, nothing is cooked again) and
 * `createTextureArrayFromFiles` (each layer halved as it is decoded). Arrays
 * built from your own texels are left alone.
 *
 * Without this call the device class decides: phones, tablets and TVs cap
 * arrays as they cap model textures (`setMaxTextureSize`, see
 * docs/quality-presets.md) and the low class drops one more level; desktop
 * keeps everything. Calling it pins the setting: the class leaves it.
 * `setTextureArrayDetail(0, 0)` keeps every array whole on every device.
 */
export function setTextureArrayDetail(dropLevels: number, maxSize: number = 0): boolean {
  return bloom_set_texture_array_detail(dropLevels, maxSize) !== 0;
}
