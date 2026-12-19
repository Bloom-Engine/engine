// A camera jump as a cut by itself (re-exported by ./index and ../index). Engine side:
// native/shared/src/renderer/temporal_history.rs, set_auto_camera_cut.

declare function bloom_set_auto_camera_cut(metres: number, degrees: number): number;

/**
 * Treat a camera jump as a camera cut: a camera that moves further than `metres`, or turns further
 * than `degrees`, from one frame to the next resets the temporal history as resetTemporalHistory does,
 * so a teleport the game did not announce leaves no frame of motion-blur streaks and ghosting. Off by
 * default, and with both at 0: a fast camera is not a cut, and only the game knows its own. Only the
 * frame's first 3D camera is compared; ignored with split views.
 */
export function setAutoCameraCut(metres: number, degrees: number): boolean {
  return bloom_set_auto_camera_cut(metres, degrees) !== 0;
}
