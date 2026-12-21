declare function bloom_set_model_load_priority(handle: number, priority: number): number;
declare function bloom_set_streaming_budget(megabytes: number): number;
declare function bloom_streaming_resident_mb(): number;

import { Model } from '../core/types';

/**
 * Where a loadModelAsync load goes among the others: lower first, the first asked first among equals (a load's
 * priority is 0 until set). Distance to the camera works well. It can change while the model loads: the loader
 * threads take their next model by it, and the frames make loads' textures and meshes in its order. To stop a load,
 * unloadModel it. False when the model is not loading (in already, failed, or unknown) and on the web.
 */
export function setModelLoadPriority(model: Model, priority: number): boolean {
  return bloom_set_model_load_priority(model.handle, priority) !== 0;
}

/**
 * Megabytes of scene node geometry (vertex and index buffers) kept on the GPU at most; 0 (the default) no limit.
 * Over it, hidden scene nodes (not visible, not warm) give their geometry back, the longest hidden first, until it
 * fits; one shown again is uploaded from its CPU copy before the frame draws it. A visible or warm node never gives
 * its geometry back, so a budget below what shows is exceeded rather than obeyed. False on the web.
 */
export function setStreamingBudget(megabytes: number): boolean {
  return bloom_set_streaming_budget(megabytes) !== 0;
}

/** Scene node geometry on the GPU at the last frame, in megabytes, while a streaming budget is set (else 0). */
export function getStreamingResidentMb(): number {
  return bloom_streaming_resident_mb();
}
