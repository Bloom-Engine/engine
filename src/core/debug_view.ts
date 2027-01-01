// Debug views that replace the finished picture (re-exported by ../game).
// Engine side: native/shared/src/renderer/debug_view.rs; docs/debug-views.md.

declare function bloom_set_debug_view(mode: number, index: number): number;

/** The picture as the game draws it (the default). */
export const DEBUG_VIEW_OFF = 0;
/**
 * The shadow term of the lamps (`addPointLightWithShadow`) in grey, 1 lit,
 * 0 in shadow: all of them multiplied (index < 0), or one lamp.
 */
export const DEBUG_VIEW_LOCAL_SHADOWS = 1;
/** Which face of one lamp's shadow cube each pixel falls in, as colours with a legend. */
export const DEBUG_VIEW_LOCAL_SHADOW_FACES = 2;
/**
 * The near visibility of the contact occlusion (`setContactOcclusion`) in
 * grey, before its strength: 1 open, 0 closed in. White while it is off.
 */
export const DEBUG_VIEW_CONTACT_OCCLUSION = 3;

/**
 * Replace the finished picture with a debug view, or go back to it with
 * `DEBUG_VIEW_OFF`. A lamp's `index` counts the lights asked a shadow for this
 * frame, from 0, in the order the game asks. `BLOOM_DEBUG_VIEW` sets the same
 * at start (`local_shadows[:index]`, `local_shadow_faces[:index]`,
 * `contact_occlusion`). False, and
 * nothing changes, for an unknown mode or one this device cannot draw.
 */
export function setDebugView(mode: number, index: number = -1): boolean {
  return bloom_set_debug_view(mode, index) !== 0;
}
