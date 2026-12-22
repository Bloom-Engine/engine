declare function bloom_set_model_load_priority(handle: number, priority: number): number;
declare function bloom_set_streaming_budget(megabytes: number): number;
declare function bloom_streaming_resident_mb(): number;
declare function bloom_texture_streaming_resident_mb(): number;
declare function bloom_texture_streaming_whole_mb(): number;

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
 *
 * Geometry, not textures: those have setTextureBudget.
 */
export function setStreamingBudget(megabytes: number): boolean {
  return bloom_set_streaming_budget(megabytes) !== 0;
}

/** Scene node geometry on the GPU at the last frame, in megabytes, while a streaming budget is set (else 0). */
export function getStreamingResidentMb(): number {
  return bloom_streaming_resident_mb();
}

/**
 * Megabytes (1048576 bytes) of the streamed textures' mip levels on the GPU now: what setTextureStreaming's budget
 * limits, and what setTextureBudget shares out. It needs no open world; an open world's streamed textures count too, each shared texture once. 0 when
 * nothing streams and on the web.
 *
 * It counts, for every texture setTextureStreaming made streamable and that is still loaded, the levels in place,
 * the small ones that always stay included. It leaves out every texture that is whole from the start (PNG and JPEG,
 * KTX2 files outside a .glb or too small to stream, those of transmission and layered materials, texture arrays,
 * render targets), levels still being read or uploaded, and mesh memory. For all GPU memory: getGpuMemoryMb.
 */
export function getTextureStreamingResidentMb(): number {
  return bloom_texture_streaming_resident_mb();
}

/** What the textures of getTextureStreamingResidentMb would take with every level in place; the difference is what
 *  streaming saves now. */
export function getTextureStreamingWholeMb(): number {
  return bloom_texture_streaming_whole_mb();
}
