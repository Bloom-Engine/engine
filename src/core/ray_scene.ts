// How fast new meshes join the ray scene (re-exported by ../index).
// Engine side: native/shared/src/renderer/ray_scene_budget.rs.

declare function bloom_set_blas_build_triangle_budget(triangles: number): number;
declare function bloom_blas_pending(): number;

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
