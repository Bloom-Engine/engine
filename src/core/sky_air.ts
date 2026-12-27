// The sky's air and clouds, further settings (re-exported by ../index). Engine side: native/shared/src/renderer/sky_air.rs.

declare function bloom_set_taa_far_match(on: number): number;
declare function bloom_set_material_env_procedural(on: number): number;
declare function bloom_set_env_cloud_blend(on: number): number;
declare function bloom_set_aerial_far(on: number): number;
declare function bloom_set_cloud_aerial_perspective(on: number): number;
declare function bloom_set_volumetric_cloud_ambient_tint(r: number, g: number, b: number): number;
declare function bloom_set_volumetric_cloud_depth_history(on: number): number;
declare function bloom_set_volumetric_cloud_sun(dx: number, dy: number, dz: number, r: number, g: number, b: number, intensity: number): number;
declare function bloom_clear_volumetric_cloud_sun(): number;

/**
 * Lets temporal anti-aliasing keep the history of a horizon more than 10 km away. TAA compares each
 * pixel's distance (metres along the view) with last frame's and gives the sky a distance of
 * 10,000: sea or land beyond that never matched the sky it meets, lost its history along the
 * horizon and stood there as a staircase. On, every distance past 10,000 counts as 10,000, the
 * sky's too. The price: past 10 km TAA no longer tells near from far, so what an island 12 km away
 * uncovers behind it may trail for a few frames (the colour test still applies). Perspective
 * cameras only; no effect on anything nearer. Off by default.
 */
export function setTaaFarMatch(on: boolean): boolean {
  return bloom_set_taa_far_match(on ? 1 : 0) !== 0;
}

/**
 * Lets custom materials reflect the procedural sky (`setProceduralSky`). Their environment maps
 * (`env_tex`, `env_diffuse_tex` in the material ABI) hold a loaded panorama or, without one, a flat
 * grey, even while the built-in materials are lit by the procedural sky. On, custom materials get
 * the procedural sky's maps whenever it lights the scene, in the main view and in planar
 * reflections; they follow the sun (and the volumetric clouds, `setVolumetricCloudReflections`).
 * Without a procedural sky it changes nothing. Off by default.
 */
export function setMaterialEnvProcedural(on: boolean): boolean {
  return bloom_set_material_env_procedural(on ? 1 : 0) !== 0;
}

/**
 * Cross-fades the volumetric clouds in the environment (`setVolumetricCloudReflections`) from one
 * update to the next. They are marched into it afresh every 16 frames (every 32 at low quality), and
 * a mirror, such as calm water, shows them jump each time. On, the environment glides from one to the
 * next over those frames: what is reflected runs up to one update later. A sun that moves far enough
 * to re-bake the sky, and `resetTemporalHistory`, still take effect at once. Costs ten small passes
 * a frame (about 52,000 pixels together) and 0.8 MB. No effect without volumetric clouds over a
 * procedural sky. Off by default.
 */
export function setEnvCloudBlend(on: boolean): boolean {
  return bloom_set_env_cloud_blend(on ? 1 : 0) !== 0;
}

/**
 * How far the procedural sky's distance haze (`setAerialPerspective`) is worked out: 32 km (off, the
 * default; everything beyond wears the haze of 32 km) or 160 km. From a kilometre or more up, sea and
 * land 50 to 140 km away otherwise meet the sky in a hard line. The haze's volume keeps its 32 slices;
 * on, they lie closer together near the camera (the first 40 m out) and further apart far away. The
 * cost is the same.
 */
export function setAerialFar(on: boolean): boolean {
  return bloom_set_aerial_far(on ? 1 : 0) !== 0;
}

/**
 * Puts the procedural sky's distance haze (`setAerialPerspective`) in front of the volumetric clouds
 * too: each is seen through the air up to its mean distance, so far clouds sink into the horizon
 * with the sea and land under them instead of standing white before it. The clouds in reflections
 * have none. No effect without a procedural sky. `setAerialFar` takes it beyond 32 km. Off by default.
 */
export function setCloudAerialPerspective(on: boolean): boolean {
  return bloom_set_cloud_aerial_perspective(on ? 1 : 0) !== 0;
}

/**
 * Tints the light the volumetric clouds take from the sky and the scene's ambient light, their shaded
 * sides above all; the sun's and the point lights' stay as they are, and so does the rest of the
 * scene. A factor for each of red, green and blue, linear, 0 to 4; a value that is not a number counts
 * as 1. (`setVolumetricCloudLight` sets the strength of all three at once.) Default 1, 1, 1: no tint.
 */
export function setVolumetricCloudAmbientTint(r: number, g: number, b: number): boolean {
  return bloom_set_volumetric_cloud_ambient_tint(r, g, b) !== 0;
}

/**
 * Keeps thin volumetric clouds whole where they stand before the ground or the sea. A thin or distant
 * cloud is hit on some of a pixel's turns only; after a miss the pixel still held the cloud's colour
 * from the turns before but no distance, and was left out wherever the scene lies behind it, so the
 * clouds came apart in small squares. On, such a pixel keeps the distance it had, too. Clouds before
 * the open sky look the same either way. Off by default.
 */
export function setVolumetricCloudDepthHistory(on: boolean): boolean {
  return bloom_set_volumetric_cloud_depth_history(on ? 1 : 0) !== 0;
}

/**
 * Lights the volumetric clouds by a sun of their own in place of the scene's key light
 * (`setDirectionalLight`), until `clearVolumetricCloudSun`: for a key light that serves the ground,
 * turned for a face or already the moon's, while the clouds keep the evening's. `dx, dy, dz` points
 * toward the sun, at any length. `r, g, b` is its linear colour, 0 to 1 (not 0 to 255), and
 * `intensity` is in the key light's units: a key light of colour 255, 255, 255 and intensity 3 is
 * 1, 1, 1 and 3 here. An intensity of 0 leaves the clouds without a sun. The sun multiplier of
 * `setVolumetricCloudLight` applies as well. A direction of 0, 0, 0, or a value that is not a finite
 * number, changes nothing and returns false.
 *
 * The sun may stand a little under the horizon, where it lights the clouds from the side and below:
 * in full down to 1 degree under it, then less, and from 4 degrees on not at all. (The key light
 * stops lighting them at the horizon.) The clouds in reflections take this sun too, and so the light
 * they give the scene. The ground's direct light, the cloud shadows on it, the sky, its haze and the
 * sun shafts keep the scene's. A sudden change comes in over some seconds, as the key light's does;
 * `resetTemporalHistory` takes it at once on screen.
 */
export function setVolumetricCloudSun(dx: number, dy: number, dz: number, r: number = 1, g: number = 1, b: number = 1, intensity: number = 1): boolean {
  return bloom_set_volumetric_cloud_sun(dx, dy, dz, r, g, b, intensity) !== 0;
}

/** The scene's key light lights the volumetric clouds again (undoes `setVolumetricCloudSun`). */
export function clearVolumetricCloudSun(): boolean {
  return bloom_clear_volumetric_cloud_sun() !== 0;
}
