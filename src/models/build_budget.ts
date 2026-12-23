declare function bloom_set_model_build_budget(ms: number): number;

/**
 * Milliseconds a frame, at most, of a loading model's work on the main thread (default 4; one step is made every
 * frame, however large): its textures (within setModelUploadBudget too), then with setModelCpuGeometry(false) its
 * meshes' buffers (encoded on a loader thread), then the geometry of the nodes it was attached to, all from one
 * share. When the textures of a loadModelAsync model are in, the nodes it was attached to while it loaded
 * are held hidden while their vertex and index buffers are made over frames; then they show together, in the frame
 * isModelReady first says true, instead of all their geometry going up in the frame they first show. What the game
 * sets of a held node's visibility meanwhile is kept for then; an attach asked in those last frames is done at once.
 * False where nothing loads over frames (the web).
 */
export function setModelBuildBudget(ms: number): boolean {
  return bloom_set_model_build_budget(ms) !== 0;
}
