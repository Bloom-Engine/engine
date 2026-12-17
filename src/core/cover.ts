// "The scene is covered": an opaque full-screen card (pause, loading, chapter title) over the 3D
// scene. Re-exported by ../index. Engine side: native/shared/src/renderer/scene_cover.rs.

declare function bloom_set_scene_covered(covered: number): number;
declare function bloom_scene_ready(): number;
declare function bloom_set_cover_warmup_frames(unchanged: number, changed: number): number;
declare function bloom_set_cover_budgets(blasTriangles: number, textureChains: number, textureBytes: number): number;

/**
 * Say that an opaque full-screen card is up (`true`) or down (`false`). While it is up a frame skips the
 * whole 3D frame (shadows, scene, sky, GI, SSR, AO, TAA, bloom, exposure) and draws only the 2D layer;
 * uploads, BLAS builds and texture streaming go on. Off unless called. After `setSceneCovered(false)` keep
 * drawing the card until `isSceneReady()`: the 3D frame renders behind it for a few warm-up frames first.
 */
export function setSceneCovered(covered: boolean): boolean {
  return bloom_set_scene_covered(covered ? 1 : 0) !== 0;
}

/** Whether the 3D frame is fit to show: uncovered and warmed up. Always true for a game that never covers. */
export function isSceneReady(): boolean {
  return bloom_scene_ready() !== 0;
}

/**
 * Full frames rendered behind the card after `setSceneCovered(false)` before `isSceneReady()`: `unchanged`
 * when the camera and the global lighting are as they were before the cover (default 8), `changed` when
 * they are not or `resetTemporalHistory` was called while covered (default 24).
 */
export function setCoverWarmupFrames(unchanged: number, changed: number): boolean {
  return bloom_set_cover_warmup_frames(unchanged, changed) !== 0;
}

/**
 * Budgets while covered: triangles of new BLAS admitted a frame, streamed texture chains put in place a frame
 * (0: by bytes, 32 MB a frame while covered and 8 MB otherwise), bytes of streamed texture data written a frame, a
 * larger chain over several. 0 keeps that budget as it is.
 */
export function setCoverBudgets(blasTriangles: number, textureChains: number, textureBytes: number): boolean {
  return bloom_set_cover_budgets(blasTriangles, textureChains, textureBytes) !== 0;
}
