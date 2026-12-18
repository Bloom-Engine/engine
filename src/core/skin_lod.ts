declare function bloom_set_skin_cor_min_pixels_per_metre(value: number): number;
declare function bloom_set_skin_lod_bias(bias: number): number;
declare function bloom_set_skin_lod_force(level: number): number;
declare function bloom_set_skin_lod_first(level: number): number;

/** Minimum pixels per metre for CoR without skin levels. Default 117. Zero keeps CoR at any distance. */
export function setSkinCorMinPixelsPerMetre(value: number): boolean {
  return bloom_set_skin_cor_min_pixels_per_metre(value) !== 0;
}

/** Scale pixels per metre for skinned figures. Below 1 switches to coarser meshes sooner. Default 1. */
export function setSkinLodBias(bias: number): boolean {
  return bloom_set_skin_lod_bias(bias) !== 0;
}

/** Fix raster and shadow detail to the nearest resident level. Use -1 for automatic selection (default). */
export function setSkinLodForce(level: number): boolean {
  return bloom_set_skin_lod_force(level) !== 0;
}

/** Skip finer meshes when caching new figures. Rays use the finest uploaded level. Default 0. */
export function setSkinLodFirst(level: number): boolean {
  return bloom_set_skin_lod_first(level) !== 0;
}
