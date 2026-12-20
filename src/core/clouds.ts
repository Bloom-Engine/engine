// The volumetric cloud layer (re-exported by ../index). Engine side: native/shared/src/renderer/volumetric_clouds.rs.

declare function bloom_set_volumetric_clouds(enabled: number, base: number, top: number, coverage: number, density: number): number;
declare function bloom_set_volumetric_cloud_light(ambient: number, sun: number, range: number): number;
declare function bloom_set_volumetric_cloud_quality(quality: number): number;
declare function bloom_set_volumetric_cloud_reflections(on: number): number;
declare function bloom_set_volumetric_cloud_shape(size: number, detailSize: number, detailStrength: number, softness: number): number;
declare function bloom_set_volumetric_cloud_base(flatness: number, softness: number): number;

/**
 * Volumetric clouds: a layer of cumulus from `base` to `top` metres, marched at a quarter of the
 * render resolution (one of those pixels in sixteen each frame, carried over the others) and blended
 * over everything behind it. A negative `base` follows the cloud deck's height (`setCloudShadows`),
 * `top` then being the layer's thickness. `coverage` is the share of the sky covered, 0 to 1;
 * negative follows the weather (`setWeather`). `density` is the extinction per metre inside a dense
 * cloud, about 0.02 (thin) to 0.1 (solid). The cover seen from above is the cloud deck's own field,
 * so the shadows `setCloudShadows` casts on the ground lie under these clouds. While on, the sky's
 * flat cloud deck is not drawn; a game drawing its own sky should leave its own clouds out. Off by
 * default. On every platform but the watch; phones, the TV and the web draw them at low quality
 * (setVolumetricCloudQuality). The first four point lights whose range reaches the layer light the
 * clouds too (a fire under a low base, a flash inside one). Returns false where not applied.
 */
export function setVolumetricClouds(enabled: boolean, base: number = -1, top: number = 900, coverage: number = -1, density: number = 0.04): boolean {
  return bloom_set_volumetric_clouds(enabled ? 1 : 0, base, top, coverage, density) !== 0;
}

/**
 * How the volumetric clouds are lit: multipliers of the scene's ambient light and of its sun (1 = as
 * the ground gets them), and how far the march reaches in metres (2,000 to 80,000; far clouds fade
 * out over its second half).
 */
export function setVolumetricCloudLight(ambient: number = 1, sun: number = 1, range: number = 30000): boolean {
  return bloom_set_volumetric_cloud_light(ambient, sun, range) !== 0;
}

/**
 * How much work the volumetric clouds do a frame: 0 low (a quarter of the render resolution each way,
 * one pixel in 8 x 8 marched a frame, fewer steps: the default on phones, the TV and the web), 1 high
 * (half the resolution, one in 4 x 4: the desktop's default). Any other value: the device's own.
 */
export function setVolumetricCloudQuality(quality: number): boolean {
  return bloom_set_volumetric_cloud_quality(quality) !== 0;
}

/**
 * The volumetric clouds' shape. `size` is the metres across one tile of the noise that builds each
 * cloud's body, its heaps and towers (where the clouds are and how far apart is the cloud deck's
 * field: `setCloudShadows`' featureScale). `detailSize` is the metres across one tile of the detail
 * noise that frays their edges and heaps their tops, and `detailStrength` how deep that detail eats
 * in, 0 (smooth) to 1 (ragged). `softness` is how gradually a cloud thickens from its edge: 0.06
 * cuts it out hard, 1.4 (the default) gives the soft edge of a cumulus in a photograph; 0.02 to 3.
 * A size of 0 follows the layer's thickness: 4 and 0.25 times it. Defaults: 0, 0, 0.7, 1.4.
 *
 * `baseFlatness` (0 to 1, default 0) flattens the clouds' undersides: fair-weather cumulus share
 * one condensation level, so their bases are flat and shaded under heaped tops. The layer's bottom
 * ramp closes to a near step, the body noise is stretched upright over the lowest fifth of the
 * layer (so each cloud's lower part is a column under its own body, cut flat at the base) and the
 * detail erosion bites less deep there (it still frays the rim and textures the underside); the
 * tops are unchanged and everything stays smooth in height. At 0 the
 * clouds are drawn exactly as without it. `baseSoftness` (0.02 to 3) is the edge softness at the
 * base, while the top keeps its smaller share of `softness`; left out (or 0 or less) it equals
 * `softness`, which is the clouds as before.
 */
export function setVolumetricCloudShape(size: number = 0, detailSize: number = 0, detailStrength: number = 0.7, softness: number = 1.4, baseFlatness: number = 0, baseSoftness: number = -1): boolean {
  const base = bloom_set_volumetric_cloud_base(baseFlatness, baseSoftness) !== 0;
  return bloom_set_volumetric_cloud_shape(size, detailSize, detailStrength, softness) !== 0 && base;
}

/**
 * Whether the volumetric clouds are drawn into the environment the scene reflects and is lit by:
 * mirrors, water and metal, rough reflections, the sky's light on everything, and screen-space
 * reflections where they miss. Only with the procedural sky (`setProceduralSky`). The clouds are
 * marched over the environment from the camera once every 16 frames at high quality (32 at low)
 * and the environment is re-made half a sweep later. On by default, off on the
 * low device class; calling this keeps the game's choice on every device.
 */
export function setVolumetricCloudReflections(on: boolean): boolean {
  return bloom_set_volumetric_cloud_reflections(on ? 1 : 0) !== 0;
}
