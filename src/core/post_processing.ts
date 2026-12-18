declare function bloom_set_bloom_enabled(on: number): number;
declare function bloom_set_bloom_intensity(value: number): number;
declare function bloom_set_tonemap(kind: number): number;
declare function bloom_set_color_saturation(value: number): number;
declare function bloom_set_color_grade(path: number, strength: number): number;
declare function bloom_set_color_grade_strength(strength: number): number;
declare function bloom_write_color_grade_neutral(path: number, size: number): number;
declare function bloom_set_auto_exposure_key(key: number): number;
declare function bloom_set_auto_exposure_rate(rate: number): number;
declare function bloom_set_ssao_enabled(on: number): number;
declare function bloom_set_ssao_intensity(intensity: number): number;
declare function bloom_set_ssao_downscale(divisor: number): number;
declare function bloom_set_ssao_radius(worldRadius: number): number;
declare function bloom_set_post_pass(source: number): number;
declare function bloom_clear_post_pass(): number;
declare function bloom_add_post_pass(source: number): number;
declare function bloom_clear_all_post_passes(): number;
declare function bloom_set_ssr_enabled(on: number): number;
declare function bloom_set_ssr_view_fix(on: number): number;
declare function bloom_set_ssr_range(maxDistance: number, steps: number, curve: number): number;
declare function bloom_set_ssr_strength(strength: number): number;
declare function bloom_set_motion_blur_enabled(on: number): number;
declare function bloom_set_sss_enabled(on: number): number;

/** Toggle the bloom down/upsample chain (~10 passes). Default on. */
export function setBloomEnabled(on: boolean): boolean {
  return bloom_set_bloom_enabled(on ? 1 : 0) !== 0;
}

/**
 * Bloom contribution strength added to the HDR scene before tonemap.
 * 0 = none, ~0.04 subtle default, higher = stronger glow around bright pixels.
 */
export function setBloomIntensity(intensity: number): boolean {
  return bloom_set_bloom_intensity(intensity) !== 0;
}

/** Tonemap operator selection. */
export enum Tonemap {
  /** Compact filmic ACES fit. */
  ACES = 0,
  /** AgX — more filmic highlight roll-off + a punchier, better-saturated look. */
  AgX = 1,
  /** Full ACES RRT+ODT fit with a 6.0 white point (Godot 4 compatible). */
  ACESFull = 2,
}

/** Choose the tonemap operator applied in the composite pass. */
export function setTonemap(kind: Tonemap): boolean {
  return bloom_set_tonemap(kind) !== 0;
}

/** Post-tonemap output saturation. 1 is neutral; 0 is grayscale. */
export function setColorSaturation(saturation: number): boolean {
  return bloom_set_color_saturation(saturation) !== 0;
}

/**
 * Colour-grade the final image through a lookup table. `path` is a strip PNG:
 * N*N pixels wide and N high (N = 16, 32 or 64), N tiles side by side with red
 * along each tile, green down it and blue from tile to tile, the layout most
 * grading tools export. The table is display-referred (sRGB in, sRGB out) and
 * applied after the tonemap. `strength` blends it: 0 off, 1 as authored.
 * An empty path removes the grade. Returns false if the file is missing or is
 * not a strip. Not available in the web build yet.
 *
 * To author one: `writeNeutralColorGradeLut('neutral.png')`, apply to that
 * image the same adjustments you would make to a screenshot, save, load.
 */
export function setColorGrade(path: string, strength: number = 1): boolean {
  return bloom_set_color_grade(path as any, strength) !== 0;
}

/** Blend of the loaded colour grade: 0 = off, 1 = as authored. */
export function setColorGradeStrength(strength: number): boolean {
  return bloom_set_color_grade_strength(strength) !== 0;
}

/** Write the neutral (identity) grade strip of edge `size` as a PNG. */
export function writeNeutralColorGradeLut(path: string, size: number = 32): boolean {
  return bloom_write_color_grade_neutral(path as any, size) !== 0;
}

/**
 * Auto-exposure target (scene-average luma key). Lower aims for a darker,
 * more saturated midpoint (counteracts wash-out from very bright skies);
 * higher aims brighter. Only affects frames where auto-exposure is on.
 */
export function setAutoExposureKey(key: number): boolean {
  return bloom_set_auto_exposure_key(key) !== 0;
}

/** Auto-exposure adaptation rate per frame (0 = frozen, ~0.05 smooth, 1 = instant). */
export function setAutoExposureRate(rate: number): boolean {
  return bloom_set_auto_exposure_rate(rate) !== 0;
}

/** Toggle screen-space ambient occlusion + its bilateral blur. Default on. */
export function setSsaoEnabled(on: boolean): boolean {
  return bloom_set_ssao_enabled(on ? 1 : 0) !== 0;
}

/** SSAO strength. 0 disables corner darkening, 1 is default, 2 is heavy. */
export function setSsaoIntensity(intensity: number): boolean {
  return bloom_set_ssao_intensity(intensity) !== 0;
}

/**
 * Resolution of the ambient-occlusion pass as a divisor of the render
 * resolution. Engine default 2 (half resolution), range 1 to 4. Higher is
 * cheaper, and gives softer and somewhat weaker occlusion.
 */
export function setSsaoDownscale(divisor: number): boolean {
  return bloom_set_ssao_downscale(divisor) !== 0;
}

/** SSAO sampling radius in world units. 0.1..2.0 m is the sane range. */
export function setSsaoRadius(worldRadius: number): boolean {
  return bloom_set_ssao_radius(worldRadius) !== 0;
}

/// EN-017 — install a game-supplied fullscreen WGSL post-pass.
/// Runs after composite + tonemapping, before the 2D overlay, so
/// the HUD stays crisp. The fragment shader sees scene_color_tex
/// (LDR, post-tonemap) and scene_depth_tex at @group(0), and the
/// frame clock `post_frame` (binding 4):
///   post_frame.time            seconds (the clock of material shaders' frame.time)
///   post_frame.delta_time      seconds since the previous frame
///   post_frame.frame_index     frames the post stack has drawn (u32, never reset)
///   post_frame.resolution      output size in pixels (vec2<f32>)
///   post_frame.inv_resolution  one pixel in uv (vec2<f32>)
///
/// Example — heat haze over the lower half of the picture:
///   setPostPass(`
///     @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
///       let t = post_frame.time;
///       let rise = smoothstep(0.35, 0.95, uv.y);           // strongest near the ground
///       let wob = vec2<f32>(sin(uv.y * 90.0 - t * 5.0) + sin(uv.y * 37.0 + uv.x * 23.0 - t * 3.1),
///                           cos(uv.x * 70.0 + t * 4.0)) * 0.5;
///       let d = wob * rise * 2.0 * post_frame.inv_resolution;   // about two pixels
///       return vec4<f32>(textureSample(scene_color_tex, scene_color_samp, uv + d).rgb, 1.0);
///     }
///   `);
///
/// Example — underwater tint:
///   setPostPass(`
///     @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
///       let scene = textureSample(scene_color_tex, scene_color_samp, uv);
///       return vec4<f32>(scene.rgb * vec3<f32>(0.4, 0.7, 0.9), 1.0);
///     }
///   `);
///
/// Returns true on successful compile, false on shader error.
/// In V2 this is shorthand for `clearAllPostPasses()` followed by
/// `addPostPass(wgsl)` — the existing stack is wiped before the new
/// pass is installed, matching V1 single-slot semantics.
export function setPostPass(wgslSource: string): boolean {
  return bloom_set_post_pass(wgslSource as any) > 0;
}

/// EN-017 — uninstall the active post-pass. The composite output
/// goes directly to the swapchain again (zero post-pass cost).
/// V2 alias for `clearAllPostPasses()`.
export function clearPostPass(): boolean {
  return bloom_clear_post_pass() !== 0;
}

/// EN-017 V2 — append a fullscreen WGSL post-pass to the stack.
/// Each pass samples the previous pass's output (or scene_color_tex
/// for the first pass) and writes either to the next intermediate
/// (if more passes follow) or to the swapchain (if last).
///
/// Stack order matters: addPostPass(A); addPostPass(B); means A
/// runs first, then B sees A's output. Compose effects (e.g.
/// underwater tint, then damage flash, then scope vignette) in the
/// order they should apply.
///
/// Returns the 0-based index of the newly added pass on success,
/// or -1 if the shader failed to compile (existing stack untouched).
export function addPostPass(wgslSource: string): number {
  const r = bloom_add_post_pass(wgslSource as any);
  return r > 0 ? (r - 1) : -1;
}

/// EN-017 V2 — wipe the entire post-pass stack. The composite
/// output goes directly to the swapchain again (zero post-pass cost).
export function clearAllPostPasses(): boolean {
  return bloom_clear_all_post_passes() !== 0;
}

/** Toggle screen-space reflections. Default on. */
export function setSsrEnabled(on: boolean): boolean {
  return bloom_set_ssr_enabled(on ? 1 : 0) !== 0;
}

/**
 * Opt-in: march screen-space reflections from the true inverse projection.
 * Without it every ray takes the environment fallback (the march's view
 * positions were reconstructed from a transposed inverse), so smooth floors
 * show no traced reflection. Off by default, which keeps existing pictures.
 */
export function setSsrViewFix(on: boolean): boolean {
  return bloom_set_ssr_view_fix(on ? 1 : 0) !== 0;
}

/**
 * How far screen-space reflections reach. The default (8 m in 8 even steps)
 * suits rooms. An open scene with a wet road wants a few hundred metres:
 * raise `steps` (4 to 64) and set `curve` around 2 so the steps start short
 * beside the surface and grow with distance (1 = even steps).
 */
export function setSsrRange(maxDistance: number, steps: number = 8, curve: number = 1): boolean {
  return bloom_set_ssr_range(maxDistance, steps, curve) !== 0;
}

/**
 * How much of a smooth surface's reflection comes from the traced screen
 * (the rest stays with the prefiltered environment). 0.5 is the default;
 * 1 gives wet roads and polished floors a full mirror image.
 */
export function setSsrStrength(strength: number): boolean {
  return bloom_set_ssr_strength(strength) !== 0;
}

/** Toggle per-object motion blur. Default off. */
export function setMotionBlurEnabled(on: boolean): boolean {
  return bloom_set_motion_blur_enabled(on ? 1 : 0) !== 0;
}

/** Toggle subsurface scattering (for skin/wax materials). Default off. */
export function setSssEnabled(on: boolean): boolean {
  return bloom_set_sss_enabled(on ? 1 : 0) !== 0;
}
