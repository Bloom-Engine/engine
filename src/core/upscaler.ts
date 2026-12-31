// The platform upscaler (re-exported by ../index). Engine side: native/shared/src/renderer/platform_upscale.rs;
// the design: docs/rfc/0003-platform-upscaler.md.

declare function bloom_set_platform_upscaler(on: number): number;

/**
 * The platform's own upscaler (MetalFX's temporal scaler on Apple) in place of Bloom's TAA and upscale pass. Off by
 * default; `BLOOM_PLATFORM_UPSCALER=on|off` sets it too. Bloom still gives it the jitter, motion, depth, exposure and
 * history resets. Turning it on or off remakes the render targets and starts the temporal history again, so it is a
 * settings change, not a per-frame call. Returns true when the request holds: false when it is turned on where there
 * is none (every platform but Apple's, and Apple devices or systems without the scaler), or the render scale is
 * outside the range it takes.
 *
 * The engine goes back to its own TAA by itself, with one line in the log, when the GPU took too long over a command or
 * the system's memory pressure is critical: signs that the platform's upscaler may fail, which can end the game. It
 * then stays off, and `setPlatformUpscaler(true)` returns false, until the game turns it off and on again.
 */
export function setPlatformUpscaler(on: boolean): boolean {
  return bloom_set_platform_upscaler(on ? 1 : 0) !== 0;
}
