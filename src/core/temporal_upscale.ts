// The temporal path (re-exported by ./index and ../index). Engine side:
// native/shared/src/renderer/quality_preset.rs, set_temporal_upscale_mode.

declare function bloom_set_temporal_upscale(mode: number): number;

/** The temporal paths a game can choose. */
export const TemporalUpscale = {
  /** The TAA at the render resolution, then a spatial upscale (the path phones ran). */
  Render: 0,
  /** The mobile temporal super resolution: the fast TAA reconstructing at the output resolution. */
  Mobile: 1,
  /** The full temporal super resolution. */
  Full: 2,
  /** The device's own: provisional per device class until each has device measurements. The default. */
  Auto: 3,
} as const;

/**
 * Chooses the temporal path (TemporalUpscale). The render scale stays the game's own
 * (setRenderScale). Auto, the default, is the device's own: the full TSR on desktops and the high
 * class, the mobile TSR on the mid and low classes (the Apple TV among them), and on Android the
 * render-resolution TAA until phones have been measured.
 */
export function setTemporalUpscale(mode: number): boolean {
  return bloom_set_temporal_upscale(mode) !== 0;
}
