// The edge filter of scene compose (re-exported by ../index). Engine side: native/shared/src/renderer/edge_filter.rs.

declare function bloom_set_scene_edge_filter(mode: number): number;

/**
 * The filter that softens the outline of a surface against another one behind it, in the frame at
 * render resolution, before TAA or an upscaler sees it. `setCutoutReconstruction` turns it on
 * together with the finer coverage of leaf cards; this sets the filter alone:
 *
 * - `-1` (the default): as `setCutoutReconstruction` says, on with it and off without it.
 * - `0`: off, whatever `setCutoutReconstruction` says. For a game whose TAA or upscaler
 *   (`setPlatformUpscaler`) resolves the edges by itself, where the filter only widens them. The
 *   leaf cards keep their coverage.
 * - `1`: on, also without `setCutoutReconstruction`.
 *
 * It is never switched by the engine itself: turning TAA or an upscaler on leaves it as set. Outlines
 * against the sky are not filtered in any mode. Any other value changes nothing and returns false.
 */
export function setSceneEdgeFilter(mode: number): boolean {
  return bloom_set_scene_edge_filter(mode) !== 0;
}
