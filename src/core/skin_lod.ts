declare function bloom_set_skin_lod_bias(bias: number): number;
declare function bloom_set_skin_lod_force(level: number): number;
declare function bloom_set_skin_lod_first(level: number): number;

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
