// The mip bias under a temporal resolve (re-exported by ../index). Engine side: native/shared/src/renderer/mip_bias.rs.

declare function bloom_set_temporal_mip_bias(offset: number): number;

/**
 * Finer or coarser textures while TAA or an upscaler (`setPlatformUpscaler`) runs, in mip levels: `-1` reads every
 * texture one level finer, `0` is the default, `1` one level coarser; kept within -2..1. It adds to what the engine
 * does by itself below native render scale (log2 of the scale). Without TAA it does nothing: nothing would then
 * gather the finer detail over frames, and it would only flicker.
 *
 * `-1` is a good start under a temporal upscaler, and what Apple advises for MetalFX. Fine regular patterns and leaf
 * cards may begin to shimmer: look at them in motion. A custom material follows only if it gives `bloom_mip_bias()`
 * to its texture samples (docs/mip-bias.md).
 *
 * False, and nothing changed, for a value that is no finite number.
 */
export function setTemporalMipBias(offset: number): boolean {
  return bloom_set_temporal_mip_bias(offset) !== 0;
}
