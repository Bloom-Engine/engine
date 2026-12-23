// Whether the ray scene is kept, and how fast new meshes join it (re-exported by ../index).
// Engine side: native/shared/src/renderer/ray_scene_switch.rs and ray_scene_budget.rs, scene/blas_compaction.rs.

declare function bloom_set_blas_build_triangle_budget(triangles: number): number;
declare function bloom_set_blas_compaction_budget(mib: number): number;
declare function bloom_set_blas_loading_limit(mib: number): number;
declare function bloom_blas_pending(): number;
declare function bloom_set_ray_scene(on: number): number;

/**
 * Whether the engine may keep the ray scene: an acceleration structure for every mesh and the
 * TLAS, which hardware SSGI, traced GI (setTracedGi) and the path tracer read. True, the default:
 * nothing is built until one of those is on; once built it stays when they go off (only the
 * skinned meshes leave it), so turning SSGI back on is one TLAS build. False frees it and keeps it
 * out: SSGI takes its screen-space trace, traced GI does nothing and the path tracer does not run.
 * On a phone with ray queries a large level's ray scene is over a gigabyte (the blas line of
 * BLOOM_MEM_STATS). Returns true where the device has ray queries.
 */
export function setRayScene(on: boolean): boolean {
  return bloom_set_ray_scene(on ? 1 : 0) !== 0;
}

/**
 * Triangles of new meshes admitted to the ray scene (their acceleration structures built) a frame.
 * 0, the default, admits one mesh a frame whatever its size: a level of a thousand meshes then
 * takes a thousand frames to be whole in the ray-traced lighting, with a build in each. A budget
 * admits meshes until that many triangles a frame (and at least one), so fewer, larger batches.
 * While a streamed world is open its own budget holds (`WS_BLAS_TRIANGLES`); this one is in force
 * before it opens and again after it closes. Returns false where it is not applied (watchOS).
 */
export function setBlasBuildTriangleBudget(triangles: number): boolean {
  return bloom_set_blas_build_triangle_budget(triangles) !== 0;
}

/**
 * MiB of compacted acceleration structures made a frame. A static mesh's structure is copied into one
 * that fits once the GPU has built it, which gives about half of its memory back (getGpuMemoryMb(15) to
 * (18), and the static blas part of BLOOM_MEM_STATS); rays hit the same triangles. A frame makes one copy at
 * least, whatever its size, and for a few frames a copy and its original both exist. 32, the default with
 * Bloom's Metal; 0, the default elsewhere, is off. A structure made while it is off stays as it is, so set it
 * before the level loads. Returns false where it is not applied (watchOS).
 */
export function setBlasCompactionBudget(mib: number): boolean {
  return bloom_set_blas_compaction_budget(mib) !== 0;
}

/**
 * Meshes still waiting to join the ray scene, as of the last frame that admitted some: 0 once the
 * ray-traced lighting sees the whole level. A loading card can stay up until it is 0. Always 0
 * where nothing is ray traced (no hardware ray queries, or watchOS).
 */
export function getBlasPending(): number {
  return bloom_blas_pending();
}

/**
 * MiB of built acceleration structures still at full size past which builds wait while a level loads, so
 * that the peak stays near what is left once all are compacted (setBlasCompactionBudget): this much more, the
 * builds of one frame (setBlasBuildTriangleBudget) and the copies on their way. 512 by default; 0: builds never
 * wait. Builds wait a few frames at most, and not at all without compaction or where it gives nothing back.
 * Returns false where it is not applied (watchOS).
 */
export function setBlasLoadingLimit(mib: number): boolean {
  return bloom_set_blas_loading_limit(mib) !== 0;
}
