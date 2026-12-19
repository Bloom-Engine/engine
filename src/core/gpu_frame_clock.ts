// The GPU frame clock: how long the GPU worked on a frame, read a few frames late and never waited
// for, for a governor that picks the frame rate or resolution to suit the device (re-exported by
// ./index and ../index). Engine side: native/shared/src/profiler.rs, set_gpu_frame_clock.

declare function bloom_set_gpu_frame_clock(on: number): number;
declare function bloom_get_gpu_frame_time_us(): number;
declare function bloom_get_gpu_frame_time_age(): number;

/**
 * Switches the GPU frame clock on or off (off by default). Cheap enough to leave on in a shipping
 * build: each pass writes two timestamps, and a frame's few hundred bytes come back when the GPU has
 * done it, with no wait. Returns false where the device cannot time its passes; nothing is read then.
 */
export function setGpuFrameClock(on: boolean): boolean {
  return bloom_set_gpu_frame_clock(on ? 1 : 0) !== 0;
}

/**
 * How long the GPU was busy with the newest frame that has come back, in milliseconds (its passes
 * together, an overlap counted once), or -1 while there is none (the clock off, its first frames still
 * on their way, no timestamp queries). The frame is 0 to 3 frames old: getGpuFrameTimeAge.
 */
export function getGpuFrameTimeMs(): number {
  const us = bloom_get_gpu_frame_time_us();
  return us < 0 ? -1 : us / 1000;
}

/** How many frames ago the frame of getGpuFrameTimeMs ended, or -1 while there is none. */
export function getGpuFrameTimeAge(): number {
  return bloom_get_gpu_frame_time_age();
}
