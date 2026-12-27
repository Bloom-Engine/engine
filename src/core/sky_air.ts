// The sky's air and clouds, further settings (re-exported by ../index). Engine side: native/shared/src/renderer/sky_air.rs.

declare function bloom_set_taa_far_match(on: number): number;
declare function bloom_set_material_env_procedural(on: number): number;
declare function bloom_set_env_cloud_blend(on: number): number;
declare function bloom_set_aerial_far(on: number): number;
declare function bloom_set_cloud_aerial_perspective(on: number): number;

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
