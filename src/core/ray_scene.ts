// Whether the ray scene is kept, and how fast new meshes join it (re-exported by ../index).
// Engine side: native/shared/src/renderer/ray_scene_switch.rs and ray_scene_budget.rs.

declare function bloom_set_blas_build_triangle_budget(triangles: number): number;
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
 * Meshes still waiting to join the ray scene, as of the last frame that admitted some: 0 once the
 * ray-traced lighting sees the whole level. A loading card can stay up until it is 0. Always 0
 * where nothing is ray traced (no hardware ray queries, or watchOS).
 */
export function getBlasPending(): number {
  return bloom_blas_pending();
}
