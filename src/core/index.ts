import { Color, Camera2D, Camera3D } from './types';

export type { Color, Vec2, Vec3, Vec4, Rect, Camera2D, Camera3D, Texture, Font, Sound, Music, Quat, Ray, BoundingBox, Model, Mat4, RayHit, FrustumPlanes } from './types';
// GH #53 — `Color` is deliberately NOT re-exported from './colors' any more.
// `Color` is the RGBA TYPE (`./types`, re-exported above); './colors' exports a
// palette MAP that also happened to be called `Color`, so the name arrived at
// every consumer as both a type and a value. It shadowed the thing people
// actually annotate with. The palette has always had two other names —
// `Colors` and `ColorConstants` (the latter is literally `= Color`) — so
// nothing is lost by dropping the third.
//
// Verified before removing: no code in engine, shooter, editor, garden or jump
// reads the palette through the name `Color` (i.e. `Color.Red`). `jump` imports
// `Color` from here, but only ever in TYPE position (`const WHITE: Color = {...}`),
// which the type re-export above still serves.
export { ColorConstants, Colors } from './colors';
export { Key, MouseButton } from './keys';
export {
  AppState, getAppState, getAppStateChanges, getBackgroundSeconds, getDeviceGravity,
  kvSet, kvGet, kvRemove, kvSync, kvSetCloud, kvCloudAvailable, kvCloudChanges,
  getThermalState, getLowPowerMode, getDeviceMemoryGb, getDeviceCores, getDeviceModel,
  getMemoryFootprintMb, getMemoryAvailableMb, getMemoryPressure, getFrameCounter, getGpuMemoryMb,
  setGpuFrameSampling, setGpuFrameSamplingLight, getGpuFrameMs, getGpuFrameSamples, setFramePacing, setSurfaceScale,
  PackState, PackError, assetPackDeclare, assetPackRequest, assetPackState, assetPackProgress, assetPackError,
  assetPackBytes, assetPackSimulate,
} from './app';
export {
  getGamepadCount, getGamepadKindAt, getGamepadAxisAt, isGamepadButtonDownAt, isGamepadButtonPressedAt,
  isGamepadButtonReleasedAt, gamepadRumbleAt,
} from './pads';
// Skinned meshes in the ray scene (also from the package root).
export { setRaySkinCut } from './ray_skin';
// How fast new meshes join the ray scene (also from the package root).
export { setBlasBuildTriangleBudget, getBlasPending } from './ray_scene';

// FFI declarations
declare function bloom_init_window(width: number, height: number, title: number, fullscreen: number): void;
declare function bloom_attach_native(handle: number, width: number, height: number): number;
declare function bloom_close_window(): void;
declare function bloom_attach_hwnd(hwnd: number, width: number, height: number): void;
declare function bloom_resize(physW: number, physH: number, logW: number, logH: number): void;
declare function bloom_window_should_close(): number;
declare function bloom_begin_drawing(): void;
declare function bloom_end_drawing(): void;
declare function bloom_take_screenshot(path: number): void;
declare function bloom_capture_frame_to_png(path: string): number;
declare function bloom_capture_debug_intermediates(path: string): number;
declare function bloom_capture_frame_ready(): number;
declare function bloom_clear_background(r: number, g: number, b: number, a: number): void;
declare function bloom_set_env_clear_from_hdr(path: number): number;
declare function bloom_set_fog(r: number, g: number, b: number, density: number, height_ref: number, height_falloff: number): number;
declare function bloom_set_volumetric_fog(enabled: number, density: number, height_ref: number, height_falloff: number, range: number): number;
declare function bloom_set_volumetric_fog_light(r: number, g: number, b: number, sun_strength: number, light_strength: number, anisotropy: number): number;
declare function bloom_set_chromatic_aberration(strength: number): number;
declare function bloom_set_vignette(strength: number, softness: number): number;
declare function bloom_set_film_grain(strength: number): number;
declare function bloom_set_sharpen_strength(strength: number): number;
declare function bloom_set_ssgi_probe_spacing(pixels: number): number;
declare function bloom_set_shadow_distance(metres: number): number;
declare function bloom_set_shadow_cascade_stagger(on: number): number;
declare function bloom_light_config(key: number, value: number): number;
declare function bloom_set_far_shadow(cx: number, cz: number, halfX: number, halfZ: number, yMin: number, yMax: number, refreshFrames: number): number;
declare function bloom_far_shadow_stat(which: number): number;
declare function bloom_set_max_texture_size(px: number): number;
declare function bloom_set_texture_streaming(budgetMb: number): number;
declare function bloom_set_irradiance_volume(data: string, contact: number): number;
/** Set a baked 4×3×4 L1 irradiance volume (origin, spacing, 48×16 floats). Empty string disables it. Contact enables enhanced GTAO. */
export function setIrradianceVolume(data: string, contact: number): boolean {
  return bloom_set_irradiance_volume(data, contact) !== 0;
}
declare function bloom_set_irradiance_intensity(value: number): number;
/** Scale the local bounce in the active volume independently of its sky transfer. */
export function setIrradianceIntensity(value: number): void {
  bloom_set_irradiance_intensity(value);
}
declare function bloom_set_bounce_light(r: number, g: number, b: number, intensity: number): number;
/** Opt-in, for this frame (it resets each frame): diffuse light bounced up off sunlit ground and across from sunlit walls into
 *  shade. r, g, b 0..1 (the bounce's colour), intensity >= 0 (0 = off, the default). Faces turned down and sideways get most. */
export function setBounceLight(r: number, g: number, b: number, intensity: number): void {
  bloom_set_bounce_light(r, g, b, intensity);
}
declare function bloom_set_ray_scene_skin_pool(on: number): number;
/** Opt-in, kept until set again: the skinned meshes' windows of the ray scene are kept from frame to frame, so a crowd
 *  coming into and going out of view writes only the meshes that are new (and gives only them a new BLAS) instead of
 *  laying every skinned mesh out again each time the set of skinned draws changes. Off by default. */
export function setRaySceneSkinPool(on: boolean): void {
  bloom_set_ray_scene_skin_pool(on ? 1 : 0);
}
declare function bloom_set_bounce_terms(ground: number, wall: number): number;
/** Opt-in, for this frame, with a bounce grid only: the weights of the light given back by the sunlit ground (from below) and
 *  the sunlit walls (from the sides). The grid gives each surface the colours round it; setBounceLight's colour is then the
 *  sun's and its intensity the overall scale. */
export function setBounceTerms(ground: number, wall: number): void {
  bloom_set_bounce_terms(ground, wall);
}
declare function bloom_set_vertex_occlusion(on: number): number;
/** Opt-in, kept until changed: an opaque material's vertex colour alpha occludes its indirect light (ambient, sky, probes,
 *  bounce, IBL) as a glTF occlusion map would; direct light is untouched. Off by default (vertex alpha ignored as before). */
export function setVertexOcclusion(on: boolean): void {
  bloom_set_vertex_occlusion(on ? 1 : 0);
}
declare function bloom_set_traced_gi(on: number): number;
declare function bloom_get_traced_gi_active(): number;
/** Opt-in, kept until changed: traced room light. The diffuse sky and bounce are traced (the path tracer's traced
 *  diffuse, or the SSGI probes' hardware trace) instead of the forward pass's diffuse IBL, ambient, irradiance volume,
 *  bounce grid and room lights; specular is untouched. It needs hardware ray queries and SSGI on, and does nothing
 *  without them (tracedGiActive says whether it runs). Turning it on or off restarts the traced history. Off by default. */
export function setTracedGi(on: boolean): void {
  bloom_set_traced_gi(on ? 1 : 0);
}
/** Whether traced room light (setTracedGi) carries the diffuse light now: false when it is off, or on but unable to run
 *  (no hardware ray queries, or SSGI off). */
export function tracedGiActive(): boolean {
  return bloom_get_traced_gi_active() !== 0;
}
declare function bloom_set_room_box(index: number, cx: number, cy: number, cz: number, yaw: number, hx: number, hy: number, hz: number): number;
/** Opt-in, for this frame: room light `index` (0 .. 11) is the inside of a room, a box: its centre, its yaw about y (radians;
 *  the box's own x axis is (cos yaw, 0, -sin yaw)) and its half extents along its own axes. Only what lies inside the box
 *  takes the room's light. False past 11 or for a value that is not finite. */
export function setRoomBox(index: number, cx: number, cy: number, cz: number, yaw: number, hx: number, hy: number, hz: number): boolean {
  return bloom_set_room_box(index, cx, cy, cz, yaw, hx, hy, hz) !== 0;
}
declare function bloom_set_room_occluder(index: number, slot: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number, radius: number): number;
/** Opt-in, for this frame: occluder `slot` (0 .. 15) of room light `index` is a capsule from (ax, ay, az) to (bx, by, bz)
 *  of `radius` (a sphere when its ends are one point), standing for a thing in the room (a jar, a bin, an open leaf). The
 *  room light is shaded by it: the patch's light where it stands between a surface and the patch, and the room's fill
 *  close round it, so the floor darkens toward its foot. Stand a capsule a radius above the floor it rests on; a surface
 *  inside a capsule is the thing itself and is not shaded by it. False past the limits or for a radius not above 0. */
export function setRoomOccluder(index: number, slot: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number, radius: number): boolean {
  return bloom_set_room_occluder(index, slot, ax, ay, az, bx, by, bz, radius) !== 0;
}
declare function bloom_set_room_patch(index: number, px: number, py: number, pz: number, radius: number, nx: number, ny: number, nz: number, r: number, g: number, b: number, fill: number): number;
/** Opt-in, for this frame: the sun's patch in room `index` (setRoomBox first): a disc of `radius` about (px, py, pz) facing
 *  (nx, ny, nz), sending its reflected flux (r, g, b: the sun's irradiance on the opening x its area x the patch's albedo)
 *  back into the room as a Lambertian emitter; `fill` x flux is the room's own interreflection, everywhere in it. The engine
 *  tests the sun's shadow at the patch. */
export function setRoomPatch(index: number, px: number, py: number, pz: number, radius: number, nx: number, ny: number, nz: number, r: number, g: number, b: number, fill: number): boolean {
  return bloom_set_room_patch(index, px, py, pz, radius, nx, ny, nz, r, g, b, fill) !== 0;
}
declare function bloom_set_bounce_grid(data: string): number;
/** The bounce grid (kept until set again): "x0 z0 cell 16" then 16x16 cells, z rows of x, eight numbers each: the ground's
 *  albedo r g b and the share of it the sun reaches, the walls' albedo r g b and the share of the view they fill. Empty
 *  string removes it. False if malformed. */
export function setBounceGrid(data: string): boolean {
  return bloom_set_bounce_grid(data) !== 0;
}
declare function bloom_set_fiber_material_profile(suffix: string, value: number): number;
/** Skinned glTF suffix. Use (0, 1] for hair cards, 2 for individual fibre ribbons, [-1, 0) for fleece, -2 for woven costume or 0 to clear.
 * Woven costume reads coverage and yarn type from the otherwise unused red channel of its metallic-roughness map. */
export function setFiberMaterialProfile(suffix: string, value: number): boolean {
  return bloom_set_fiber_material_profile(suffix, value) !== 0;
}
declare function bloom_set_cutout_reconstruction(value: number): number;
/** Enable footprint-filtered MASK silhouettes and pre-TAA contour reconstruction (1 or 0). */
export function setCutoutReconstruction(value: number): void {
  bloom_set_cutout_reconstruction(value);
}
declare function bloom_set_eye_material_profile(suffix: string, value: number): number;
/** Set wet eye or socket shading on skinned material names ending in suffix. Positive values add a corneal lobe, negative values strengthen the authored occlusion shell. Zero clears the profile. */
export function setEyeMaterialProfile(suffix: string, value: number): boolean {
  return bloom_set_eye_material_profile(suffix, value) !== 0;
}
declare function bloom_set_character_shadow_capacity(tiles: number): number;
/** Reserve high-resolution sun shadow tiles for nearby characters (0-8). Call before initWindow, like setShadowMapSize:
 * each tile is one more depth layer the size of the cascades (setShadowMapSize): 16 MB at 2048, 64 MB at 4096, 4 MB at 1024. False after the window exists. */
export function setCharacterShadowCapacity(tiles: number): boolean {
  return bloom_set_character_shadow_capacity(tiles) !== 0;
}
declare function bloom_set_character_shadows(count: number, range: number): number;
/** Give the nearest `count` characters within `range` metres their own sun shadow tile (about 1 mm texels at 2048),
 * drawn every frame with everything over them; receivers on and near them sample it instead of the cascades.
 * Sun only: local lights keep their own shadows. 0 turns it off. False above the capacity reserved before initWindow. */
export function setCharacterShadows(count: number, range: number): boolean {
  return bloom_set_character_shadows(count, range) !== 0;
}
declare function bloom_set_portrait_shadow_range(value: number): number;
/** Set the near shadow cascade reach in metres for a portrait and soften lamp penumbrae. Zero restores the standard fit and filtering. */
export function setPortraitShadowRange(value: number): void {
  bloom_set_portrait_shadow_range(value);
}
declare function bloom_set_skin_material_profile(nameSuffix: string, red: number, green: number, blue: number): number;
/** Match opaque metallic/roughness materials on skinned GLBs by case-sensitive name suffix.
 * Channel widths (0..1) are the diffuse wrap where the skin curves at a 1 cm radius (a nose, an ear, a lip);
 * flatter skin wraps in proportion to its curvature, so a cheek stays close to plain diffuse. Three zeros remove the profile.
 * The longest matching suffix wins, including for previously loaded models. */
export function setSkinMaterialProfile(nameSuffix: string, red: number, green: number, blue: number): boolean {
  return bloom_set_skin_material_profile(nameSuffix, red, green, blue) !== 0;
}
declare function bloom_set_skin_scattering_capacity(on: number): number;
/** Reserve the skin's colour target in the main pass (one RGBA16F target and one more of the same size, 16 bytes a pixel
 * together). Call before initWindow. Not available with the reduced scene shader (low tier, mobile) or under five colour
 * attachments: setSkinScattering then returns false. False after the window exists. */
export function setSkinScatteringCapacity(on: boolean): boolean {
  return bloom_set_skin_scattering_capacity(on ? 1 : 0) !== 0;
}
declare function bloom_set_skin_scattering(radiusRed: number, radiusGreen: number, radiusBlue: number, albedoRed: number, albedoGreen: number, albedoBlue: number): number;
/** Subsurface scattering on the materials of setSkinMaterialProfile: light entering the skin leaves it up to a few millimetres
 * away. Radii are the per-channel scattering radius in millimetres (Cycles' random-walk subsurface radius; skin is about
 * 3.67, 1.37, 0.68), albedo the skin's mean linear albedo, which shapes the profile. Close up the passes replace the profile's
 * wrap; at a distance, where the radius is under a pixel, the wrap stays. Three zero radii turn it off.
 * False without setSkinScatteringCapacity or for values out of range. */
export function setSkinScattering(radiusRed: number, radiusGreen: number, radiusBlue: number, albedoRed: number, albedoGreen: number, albedoBlue: number): boolean {
  return bloom_set_skin_scattering(radiusRed, radiusGreen, radiusBlue, albedoRed, albedoGreen, albedoBlue) !== 0;
}
declare function bloom_set_shadow_filter_4tap(on: number): number;
declare function bloom_set_shadow_map_size(texels: number): number;
declare function bloom_set_ssao_downscale(divisor: number): number;
declare function bloom_set_present_mode(mode: number): number;
declare function bloom_get_present_mode(): number;
declare function bloom_get_material_binding_capabilities(): string;
declare function bloom_get_renderer_capabilities(): string;
declare function bloom_get_imported_refraction_mode(): number;
declare function bloom_set_transparency_composition_mode(mode: number): number;
declare function bloom_get_transparency_composition_mode(): number;
declare function bloom_get_active_transparency_composition_mode(): number;
declare function bloom_set_material_binding_tier_override(tier: number): number;
declare function bloom_set_sun_shafts(strength: number, decay: number, r: number, g: number, b: number): number;
declare function bloom_set_auto_exposure(on: number): number;
declare function bloom_set_camera_clip_planes(near: number, far: number): number;
declare function bloom_set_taa_enabled(on: number): number;
declare function bloom_set_occlusion_culling(on: number): number;
declare function bloom_set_hardware_rays(on: number): number;
declare function bloom_set_render_scale(scale: number): number;
declare function bloom_set_output_scale(scale: number): number;
declare function bloom_launch_process(cmd: string, args: string, cwd: string): number;
declare function bloom_command_line_arg_count(): number;
declare function bloom_command_line_arg(index: number): string;
declare function bloom_preferred_language_count(): number;
declare function bloom_preferred_language(index: number): string;
declare function bloom_get_output_scale(): number;
declare function bloom_get_render_scale(): number;
declare function bloom_set_upscale_mode(mode: number): number;
declare function bloom_set_cas_strength(strength: number): number;
declare function bloom_get_physical_width(): number;
declare function bloom_get_monitor_count(): number;
declare function bloom_get_monitor_metric(index: number, what: number): number;
declare function bloom_get_monitor_name(index: number): string;
declare function bloom_get_current_monitor(): number;
declare function bloom_set_monitor(index: number): number;
declare function bloom_get_physical_height(): number;
declare function bloom_set_auto_resolution(targetHz: number, enabled: number): number;
declare function bloom_set_manual_exposure(value: number): number;
declare function bloom_set_aerial_perspective(strength: number): number;
declare function bloom_set_env_intensity(intensity: number): number;
declare function bloom_set_ssgi_enabled(on: number): number;
declare function bloom_set_path_tracing(mode: number): number;
declare function bloom_reset_temporal_history(): number;
declare function bloom_path_tracing_supported(): number;
declare function bloom_set_ssgi_intensity(intensity: number): number;
declare function bloom_set_ssgi_radius(radius: number): number;
declare function bloom_set_dof(enabled: number, focusDistance: number, aperture: number): number;
declare function bloom_set_dof_range(nearSharp: number, farSharp: number, maxBlur: number): number;
declare function bloom_set_quality_preset(preset: number): number;
declare function bloom_set_shadows_enabled(on: number): number;
declare function bloom_set_shadows_always_fresh(on: number): number;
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
declare function bloom_set_post_pass(source: number): number;
declare function bloom_clear_post_pass(): number;
declare function bloom_add_post_pass(source: number): number;
declare function bloom_clear_all_post_passes(): number;
declare function bloom_set_ssao_intensity(intensity: number): number;
declare function bloom_set_ssao_radius(worldRadius: number): number;
declare function bloom_set_wind(dirX: number, dirZ: number, amplitude: number, frequency: number): number;
declare function bloom_set_weather(cloudCover: number, wetness: number): number;
declare function bloom_set_cloud_shadows(strength: number, deckHeight: number, featureScale: number, driftSpeed: number): number;
declare function bloom_set_ssr_enabled(on: number): number;
declare function bloom_set_ssr_strength(strength: number): number;
declare function bloom_set_ssr_range(maxDistance: number, steps: number, curve: number): number;
declare function bloom_set_ssr_view_fix(on: number): number;
declare function bloom_set_motion_blur_enabled(on: number): number;
declare function bloom_set_sss_enabled(on: number): number;
declare function bloom_set_profiler_enabled(on: number): void;
declare function bloom_get_profiler_frame_cpu_us(): number;
declare function bloom_get_profiler_frame_gpu_us(): number;
declare function bloom_is_low_tier_gpu(): number;
declare function bloom_write_quality_telemetry(
  path: string,
  warmupFrames: number,
  measuredFrames: number,
  fixedTimestep: number,
  qualityPreset: number,
  renderScale: number,
  measurementWallMs: number,
): number;
declare function bloom_print_profiler_summary(): void;
declare function bloom_profiler_overlay_text(): string;
declare function bloom_profiler_frame_history(): string;
// EN-020 — numeric profiler ABI. Perry 0.5.x's split()/parseFloat()
// overread their own exact-sized slice allocations; parsing a packed
// text blob every overlay frame crashes within seconds once a slice
// lands at the end of a heap page. Numbers cross as f64, labels cross
// whole and are only ever drawn, never parsed.
declare function bloom_profiler_row_count(): number;
declare function bloom_profiler_row_label(i: number): string;
declare function bloom_profiler_row_cpu_us(i: number): number;
declare function bloom_profiler_row_gpu_us(i: number): number;
declare function bloom_profiler_hist_count(): number;
declare function bloom_profiler_hist_cpu_us(i: number): number;
declare function bloom_profiler_hist_gpu_us(i: number): number;
declare function bloom_splat_impulse(x: number, z: number, radius: number, strength: number): void;
declare function bloom_set_material_params_scratch(handle: number, paramCount: number): number;
declare function bloom_mesh_scratch_reset(): void;
declare function bloom_mesh_scratch_push_f32(v: number): void;
declare function bloom_set_target_fps(fps: number): void;
declare function bloom_set_direct_2d_mode(on: number): void;
declare function bloom_get_delta_time(): number;
declare function bloom_get_fps(): number;
declare function bloom_get_screen_width(): number;
declare function bloom_get_display_scale(): number;
declare function bloom_set_menu_button_exits(on: number): number;
declare function bloom_get_safe_area_inset(edge: number): number;
declare function bloom_get_screen_height(): number;
declare function bloom_is_key_pressed(key: number): number;
declare function bloom_is_key_repeated(key: number): number;
declare function bloom_is_key_down(key: number): number;
declare function bloom_is_key_released(key: number): number;
declare function bloom_get_mouse_x(): number;
declare function bloom_get_mouse_y(): number;
declare function bloom_is_mouse_button_pressed(btn: number): number;
declare function bloom_is_mouse_button_down(btn: number): number;
declare function bloom_is_mouse_button_released(btn: number): number;

// Camera FFI
declare function bloom_begin_mode_2d(ox: number, oy: number, tx: number, ty: number, rot: number, zoom: number): void;
declare function bloom_end_mode_2d(): void;
declare function bloom_begin_mode_3d(px: number, py: number, pz: number, tx: number, ty: number, tz: number, ux: number, uy: number, uz: number, fovy: number, proj: number): void;
declare function bloom_end_mode_3d(): void;
declare function bloom_set_split_view_count(n: number): number;
declare function bloom_get_split_view_count(): number;
declare function bloom_set_split_view_camera(view: number, px: number, py: number, pz: number, tx: number, ty: number, tz: number, ux: number, uy: number, uz: number, fovy: number, projection: number): void;
declare function bloom_get_split_view_rect(view: number, part: number): number;
declare function bloom_is_gamepad_available_at(pad: number): number;

// Gamepad FFI
declare function bloom_is_gamepad_available(): number;
declare function bloom_get_gamepad_kind(): number;
declare function bloom_get_gamepad_axis(axis: number): number;
declare function bloom_is_gamepad_button_pressed(btn: number): number;
declare function bloom_is_gamepad_button_down(btn: number): number;
declare function bloom_is_gamepad_button_released(btn: number): number;
declare function bloom_get_gamepad_axis_count(): number;

// Touch FFI
declare function bloom_get_touch_x(index: number): number;
declare function bloom_get_touch_y(index: number): number;
declare function bloom_get_touch_count(): number;
declare function bloom_is_touch_active(index: number): number;
declare function bloom_get_max_touch_points(): number;

// Input injection FFI
declare function bloom_inject_key_down(key: number): void;
declare function bloom_inject_key_up(key: number): void;
declare function bloom_inject_gamepad_axis(axis: number, value: number): void;
declare function bloom_inject_gamepad_button_down(button: number): void;
declare function bloom_inject_gamepad_button_up(button: number): void;
declare function bloom_get_platform(): number;
declare function bloom_restart_app(): number;
declare function bloom_get_language(): number;
declare function bloom_is_any_input_pressed(): number;
declare function bloom_get_crown_rotation(): number;

// Utility FFI
declare function bloom_toggle_fullscreen(): void;
declare function bloom_set_window_title(title: number): void;
declare function bloom_get_time(): number;
declare function bloom_set_window_icon(path: number): void;
declare function bloom_disable_cursor(): void;
declare function bloom_enable_cursor(): void;
declare function bloom_get_mouse_delta_x(): number;
declare function bloom_get_mouse_delta_y(): number;
declare function bloom_get_mouse_wheel(): number;
declare function bloom_get_char_pressed(): number;
declare function bloom_set_cursor_shape(shape: number): void;
declare function bloom_set_clipboard_text(text: number): void;
declare function bloom_get_clipboard_text(): number;
declare function bloom_open_file_dialog(filter: number, title: number): number;
declare function bloom_save_file_dialog(defaultName: number, title: number): number;
declare function bloom_write_file(path: number, data: number): number;
declare function bloom_set_crash_report_path(path: number): void;
declare function bloom_file_exists(path: number): number;
declare function bloom_read_file(path: number): number;
declare function bloom_run_game(callback: number): void;

// Window management

export function initWindow(width: number, height: number, title: string, fullscreen: boolean = false): void {
  bloom_init_window(width, height, title as any, fullscreen ? 1.0 : 0.0);
}

/**
 * Attach the engine to a host-owned native render surface instead of
 * creating its own window (PerryTS/perry#5519). `handle` is the
 * platform's native view / window / surface pointer — e.g. the `NSView*`
 * / `UIView*` / `GtkWidget*` / `ANativeWindow*` / `HWND` returned by
 * Perry UI's `bloomViewGetNativeHandle`. `width`/`height` are the host
 * view's size in logical points. On success the host owns the run loop
 * and drives frames with `beginDrawing()` / `endDrawing()` as usual.
 *
 * Returns `true` if the engine attached and built its surface, `false`
 * on a null/invalid handle or if surface bring-up failed. Idempotent: a
 * second call once attached is a no-op that returns `true`.
 *
 * The platform-named aliases below forward to this same entry point; use
 * whichever reads clearest for the target you're building.
 */
export function attachToNativeView(handle: number, width: number, height: number): boolean {
  return bloom_attach_native(handle, width, height) !== 0;
}

/** macOS — attach to a host `NSView*`. See {@link attachToNativeView}. */
export function attachToNSView(view: number, width: number, height: number): boolean {
  return bloom_attach_native(view, width, height) !== 0;
}

/** iOS / tvOS / visionOS — attach to a host `UIView*`. See {@link attachToNativeView}. */
export function attachToUIView(view: number, width: number, height: number): boolean {
  return bloom_attach_native(view, width, height) !== 0;
}

/**
 * Linux/GTK4 (`GtkWidget*`), Android (`ANativeWindow*`), Windows (`HWND`)
 * — attach to a host surface handle. See {@link attachToNativeView}.
 */
export function attachToSurface(handle: number, width: number, height: number): boolean {
  return bloom_attach_native(handle, width, height) !== 0;
}

export function closeWindow(): void {
  bloom_close_window();
}

/**
 * @deprecated Windows-only, and returns nothing so you cannot tell whether the
 * attach actually worked. Use {@link attachToNativeView} — it is portable
 * (NSView* / UIView* / GtkWidget* / ANativeWindow* / HWND) and returns a
 * boolean. Perry's `bloomViewGetHwnd` is likewise a deprecated alias of
 * `bloomViewGetNativeHandle` (perry #5519), so a caller on this path is using
 * the old name at BOTH ends.
 *
 * Embed Bloom inside a host-provided native window — e.g. a Perry UI
 * `BloomView` widget. Pass the window handle and the logical viewport size.
 * Bloom builds its render surface on that window and subclasses it for
 * resize/input; the host owns the message loop, so drive frames yourself with
 * `beginDrawing()` / `update` / `endDrawing()` (do NOT call `runGame`, which
 * blocks). Call once, after the host window is shown and laid out — i.e. on the
 * first frame where the handle is non-zero, not merely the first tick.
 */
export function attachToHwnd(hwnd: number, width: number, height: number): void {
  bloom_attach_hwnd(hwnd, width, height);
}

/** Resize the embedded surface explicitly (physical + logical pixels). */
export function resize(physW: number, physH: number, logW: number, logH: number): void {
  bloom_resize(physW, physH, logW, logH);
}

export function windowShouldClose(): boolean {
  return bloom_window_should_close() !== 0;
}

// Drawing lifecycle

export function beginDrawing(): void {
  bloom_begin_drawing();
}

export function endDrawing(): void {
  bloom_end_drawing();
}

/**
 * Capture the next rendered frame and write it as a PNG to `path`.
 * The actual capture happens during the next `endDrawing()` call —
 * call this immediately before that endDrawing(), and the file will
 * be on disk afterwards.
 *
 * Used by `bloom-diff` and CI image regression workflows.
 */
export function takeScreenshot(path: string): void {
  bloom_take_screenshot(path as any);
}

/** Queue a PNG readback and report whether the native renderer accepted it. */
export function captureFrameToPng(path: string): boolean {
  return bloom_capture_frame_to_png(path) !== 0.0;
}

/** Queue HDR/depth/shadow and per-pixel TAA diagnostics for the next frame. */
export function captureDebugIntermediates(directory: string): boolean {
  return bloom_capture_debug_intermediates(directory) !== 0.0;
}

/** True after the most recently accepted PNG readback has completed. */
export function isFrameCaptureReady(): boolean {
  return bloom_capture_frame_ready() !== 0.0;
}

export function clearBackground(color: Color): void {
  bloom_clear_background(color.r, color.g, color.b, color.a);
}

/**
 * Set the clear color from the average luminance-weighted color of
 * an HDR environment map (.hdr / Radiance format). A stand-in for
 * proper equirect-sky-pass rendering until that lands — lets us
 * immediately close most of the background-color gap between Bloom's
 * realtime output and the path-traced reference.
 */
export function setEnvClearFromHdr(path: string): boolean {
  return bloom_set_env_clear_from_hdr(path as any) !== 0;
}

// ---- Post-FX knobs ----
// All default to off. Calling these turns the corresponding
// composite-pass / TAA-pass effect on for the rest of the run
// (or until called again with 0 / disabled values).

/**
 * Lit fog: a second, optional medium whose brightness depends on what reaches
 * it (the sun through its shadow maps, the nearest point lights, a flat
 * ambient colour). `density` is per metre at and below `heightRef`, thinning by
 * `heightFalloff` per metre above it (0 = uniform), out to `range` metres from
 * the camera. Off by default; desktop only (ignored on mobile and web).
 */
export function setVolumetricFog(enabled: boolean, density: number, heightRef: number, heightFalloff: number, range: number = 80): boolean {
  return bloom_set_volumetric_fog(enabled ? 1 : 0, density, heightRef, heightFalloff, range) !== 0;
}

/**
 * How the lit fog is lit: its colour where no light reaches it (linear, the
 * units of `setFog`'s colour), how strongly the sun and the point lights
 * scatter in it (1 = an isotropic medium), and how much of the sun's share is
 * thrown forward (0 = the same from every side, up to 0.9).
 */
export function setVolumetricFogLight(r: number, g: number, b: number, sunStrength: number, lightStrength: number, anisotropy: number = 0.4): boolean {
  return bloom_set_volumetric_fog_light(r, g, b, sunStrength, lightStrength, anisotropy) !== 0;
}

/** Height-based exponential fog. Density 0 = off. */
export function setFog(r: number, g: number, b: number, density: number, heightRef: number, heightFalloff: number): boolean {
  return bloom_set_fog(r, g, b, density, heightRef, heightFalloff) !== 0;
}

/** Radial RGB-channel split at the screen edges. 0 = off. */
export function setChromaticAberration(strength: number): boolean {
  return bloom_set_chromatic_aberration(strength) !== 0;
}

/** Smooth radial darkening of the corners. strength 0..1, softness 0..1. */
export function setVignette(strength: number, softness: number): boolean {
  return bloom_set_vignette(strength, softness) !== 0;
}

/** Animated film grain post-tonemap. 0 = off. */
export function setFilmGrain(strength: number): boolean {
  return bloom_set_film_grain(strength) !== 0;
}

/**
 * Composite unsharp-mask strength. Engine default 0.5; 0 disables the
 * sharpen taps entirely. At high output resolutions the default visibly
 * halos high-contrast silhouettes — tune per game.
 */
export function setSharpenStrength(strength: number): boolean {
  return bloom_set_sharpen_strength(strength) !== 0;
}

/**
 * Swapchain present mode: 0 = Fifo (vsync, default), 1 = Mailbox
 * (uncapped, no tearing), 2 = Immediate (uncapped, tearing allowed),
 * 3 = AutoNoVsync (portable uncapped preference).
 * With a non-vsync mode active, `setTargetFPS`'s sleep-based cap
 * becomes effective — under Fifo it is inert by design.
 */
export function setPresentMode(mode: number): boolean {
  return bloom_set_present_mode(mode) !== 0;
}

/** Configured present-mode request, using the numeric values from setPresentMode(). */
export function getPresentMode(): number {
  return bloom_get_present_mode();
}

export type MaterialBindingTier = "A" | "B" | "C";

export interface MaterialBindingCapabilityReport {
  readonly version: number;
  readonly detected_tier: MaterialBindingTier;
  readonly selected_tier: MaterialBindingTier;
  readonly override_tier: MaterialBindingTier | null;
  readonly features: Readonly<{
    texture_binding_array: boolean;
    non_uniform_indexing: boolean;
  }>;
  readonly limits: Readonly<{
    max_binding_array_elements: number;
    max_binding_array_samplers: number;
    max_texture_array_layers: number;
    max_sampled_textures: number;
    max_samplers: number;
    max_material_records: number;
  }>;
  readonly capacities: Readonly<{
    tier_a_textures: number;
    tier_a_samplers: number;
    tier_b_page_layers: number;
  }>;
  readonly diagnostic: string | null;
  readonly residency: Readonly<{
    materials: number;
    textures: number;
    samplers: number;
    meshes: number;
    buffer_views: number;
    stale_fallbacks: number;
    limit_fallbacks: number;
  }>;
  readonly dispatch: Readonly<{
    tier_a_per_material_bind_group_switches: 0;
    tier_b_last_page_count: number;
    tier_b_last_page_switches: number;
    tier_b_last_fallback_materials: number;
  }>;
}

/** Adapter-derived material/texture tier and hard limits. This is read-only. */
export function getMaterialBindingCapabilities(): MaterialBindingCapabilityReport {
  return JSON.parse(
    bloom_get_material_binding_capabilities(),
  ) as MaterialBindingCapabilityReport;
}

export type RendererCapabilityTier = "baseline" | "modern" | "high-end";

export interface RendererSystemPaths {
  readonly materials: string;
  readonly geometry: string;
  readonly shadows: string;
  readonly gi: string;
  readonly reflections: string;
  readonly anti_aliasing: string;
  readonly textures: string;
  readonly path_tracing: string;
}

export interface RendererCapabilityReport {
  readonly version: 1;
  readonly availability: "available" | "unavailable";
  readonly reason: string | null;
  readonly adapter: Readonly<{
    availability: "reported";
    name: string;
    vendor_id: number;
    device_id: number;
    device_type: string;
    driver: string;
    driver_info: string;
    backend: string;
    capability_tier: RendererCapabilityTier;
    renderer_capabilities: Readonly<{
      detected: RendererCapabilityTier;
      selected: RendererCapabilityTier;
      requested: RendererCapabilityTier | null;
      forced: RendererCapabilityTier | null;
      diagnostic: string | null;
      available: Readonly<{
        features: Readonly<{
          texture_binding_array: boolean;
          non_uniform_indexing: boolean;
          indirect_first_instance: boolean;
          ray_query: boolean;
        }>;
        limits: Readonly<{
          max_binding_array_elements_per_shader_stage: number;
          max_binding_array_sampler_elements_per_shader_stage: number;
          max_texture_array_layers: number;
          max_sampled_textures_per_shader_stage: number;
          max_samplers_per_shader_stage: number;
          max_bind_groups: number;
          max_color_attachments: number;
        }>;
      }>;
      paths: Readonly<RendererSystemPaths>;
    }>;
    device_negotiation: Readonly<{
      preferred_tier: RendererCapabilityTier;
      selected_tier: RendererCapabilityTier;
      profile: "native-full" | "folded-mobile";
      selected_request: string;
      fallback_cause: string | null;
      required_features: string;
      required_limits: Readonly<{
        max_bind_groups: number;
        max_color_attachments: number;
        max_sampled_textures_per_shader_stage: number;
        max_samplers_per_shader_stage: number;
        max_storage_buffers_per_shader_stage: number;
        max_uniform_buffer_binding_size: number;
        max_binding_array_elements_per_shader_stage: number;
        max_binding_array_sampler_elements_per_shader_stage: number;
      }>;
    }> | null;
    features: readonly string[];
  }> | null;
  readonly material_binding: Readonly<MaterialBindingCapabilityReport> | null;
  readonly runtime_support: Readonly<{
    hardware_ray_query: boolean;
    path_tracing: boolean;
    gpu_driven: Readonly<{
      enabled: boolean;
      indirect_count_supported: boolean;
      submitted: number;
      compatibility: number;
      indirect_calls: number;
      frustum_visible_oracle: number;
      frustum_culled_oracle: number;
      frustum_culled_ratio: number;
      classification_source: string;
    }>;
    imported_refraction: ImportedRefractionMode;
    transparency_modes: readonly ("sorted" | "auto" | "weighted")[];
  }>;
}

/**
 * Adapter, tier, renderer-path, material-capacity, and fallback information.
 * Read this to choose content/settings; do not infer capabilities from GPU
 * names or startup logs.
 */
export function getRendererCapabilities(): RendererCapabilityReport {
  return JSON.parse(
    bloom_get_renderer_capabilities(),
  ) as RendererCapabilityReport;
}

export type ImportedRefractionMode =
  | "disabled-legacy"
  | "scene-snapshot"
  | "environment-fallback";

/** Capability-selected route used by imported glTF transmission materials. */
export function getImportedRefractionMode(): ImportedRefractionMode {
  const mode = bloom_get_imported_refraction_mode();
  return mode === 1
    ? "scene-snapshot"
    : mode === 2
      ? "environment-fallback"
      : "disabled-legacy";
}

export type TransparencyCompositionMode = "sorted" | "auto" | "weighted";
export type ActiveTransparencyCompositionMode = "sorted" | "weighted";

/**
 * Select conventional imported glTF transparency composition.
 * "auto" preserves sorted alpha for ordinary scenes and enables weighted OIT
 * only for high-count sets; "weighted" is useful for intersecting surfaces.
 */
export function setTransparencyCompositionMode(
  mode: TransparencyCompositionMode,
): boolean {
  return bloom_set_transparency_composition_mode(
    mode === "sorted" ? 0 : mode === "weighted" ? 2 : 1,
  ) !== 0;
}

/** Configured transparency policy. */
export function getTransparencyCompositionMode(): TransparencyCompositionMode {
  const mode = bloom_get_transparency_composition_mode();
  return mode === 0 ? "sorted" : mode === 2 ? "weighted" : "auto";
}

/** Route selected for the most recently prepared frame. */
export function getActiveTransparencyCompositionMode():
  ActiveTransparencyCompositionMode {
  return bloom_get_active_transparency_composition_mode() === 1
    ? "weighted"
    : "sorted";
}

/**
 * Qualification-only lower-tier override. "auto" restores adapter selection.
 * Returns false for an unsupported upward override or an invalid value.
 */
export function setMaterialBindingTierOverride(
  tier: "auto" | MaterialBindingTier,
): boolean {
  const code = tier === "auto" ? 0 : tier === "C" ? 1 : tier === "B" ? 2 : 3;
  return bloom_set_material_binding_tier_override(code) !== 0;
}

/** Screen-space sun shafts (god rays). strength 0 = off. */
export function setSunShafts(strength: number, decay: number, r: number, g: number, b: number): boolean {
  return bloom_set_sun_shafts(strength, decay, r, g, b) !== 0;
}

/** Toggle physically-based auto-exposure. 18% gray target, log-average metered. */
export function setAutoExposure(on: boolean): boolean {
  return bloom_set_auto_exposure(on ? 1 : 0) !== 0;
}

/** Toggle temporal anti-aliasing (sub-pixel jitter + reprojected history blend). */
/**
 * Hi-Z occlusion culling: scene nodes provably hidden behind other
 * geometry (per last frame's depth) are skipped in the main camera
 * pass. Conservative with one frame of latency; on by default. This is
 * the kill switch for debugging or for scenes that pathologically
 * defeat it (e.g. every object visible every frame).
 */
/**
 * Before initWindow: false keeps the renderer off hardware ray queries, so it builds no acceleration structures and its
 * traced passes take their software paths (or none). For measuring raster cost alone; not a shipping mode.
 */
export function setHardwareRays(on: boolean): boolean {
  return bloom_set_hardware_rays(on ? 1 : 0) !== 0;
}

export function setOcclusionCulling(on: boolean): boolean {
  return bloom_set_occlusion_culling(on ? 1 : 0) !== 0;
}

/**
 * Near and far clip planes of the 3D camera (default 0.01 and 1000), used from
 * the next `beginMode3D`. Depth precision follows the near plane: at 15 units
 * away, 0.01 resolves only about a millimetre, so nearly coplanar surfaces
 * (a decal, a board on its frame) z-fight. Pick the largest near plane the
 * scene allows, as with three.js's PerspectiveCamera(fov, aspect, near, far).
 */
export function setCameraClipPlanes(near: number, far: number): boolean {
  return bloom_set_camera_clip_planes(near, far) !== 0;
}

/** Toggle temporal anti-aliasing without changing render resolution. */
export function setTaaEnabled(on: boolean): boolean {
  return bloom_set_taa_enabled(on ? 1 : 0) !== 0;
}

/**
 * Render-resolution multiplier. 0.5 = quarter-pixel shading (cheap, soft);
 * 1.0 = native (sharp, expensive). Clamped to [0.15, 1.0]. Resolution and
 * TAA are independent: `setTaaEnabled` never changes this value.
 *
 * On a 4K display: 0.75 hits a quality/perf sweet spot for 3D scenes.
 * Catmull-Rom is the default upscale filter (see `setUpscaleMode`).
 */
export function setRenderScale(scale: number): boolean {
  // SH-055 — floor lowered from 0.5 to 0.15 alongside the matching Rust-side
  // clamp in renderer::render_extent()/set_render_scale(). A weak mobile GPU
  // (Adreno 618) needs to go lower than 0.5 to hit a playable frame time.
  return bloom_set_render_scale(Math.min(1.0, Math.max(0.15, scale))) !== 0;
}

/// OUTPUT scale — configure the swapchain at this fraction of the window's real
/// size and let the display stretch it back up.
///
/// This is NOT `setRenderScale`, and the difference is the whole point.
/// `setRenderScale` shrinks the G-buffer and everything that runs at render
/// resolution, then TSR upscales to the swapchain. `setOutputScale` shrinks the
/// swapchain ITSELF — so it is the only knob that touches the fixed cost of that
/// upscale and the final composite. On a 4K display those two passes were measured
/// at 3.1 ms + 2.4 ms and did not care what the render scale was.
///
/// 1.0 = native. Expose it to players: at 4K it is the difference between a locked
/// frame rate and a pretty one, and which of those they want is not the game's call.
export function setOutputScale(scale: number): boolean {
  return bloom_set_output_scale(Math.min(1.0, Math.max(0.25, scale))) !== 0;
}
export function getOutputScale(): number { return bloom_get_output_scale(); }
export function getRenderScale(): number { return bloom_get_render_scale(); }

/** Upscale filter when render_scale < 1 and TAA is off. "bilinear" = cheap/soft, "catmull-rom" = sharper (default). */
export type UpscaleMode = "bilinear" | "catmull-rom";
export function setUpscaleMode(mode: UpscaleMode): boolean {
  return bloom_set_upscale_mode(mode === "catmull-rom" ? 1 : 0) !== 0;
}

/**
 * Contrast-adaptive sharpen strength. 0 = off (default, pass skipped);
 * 0.3 subtle; 0.6 punchy; 1.0 max. Useful at any render_scale — pairs
 * particularly well with TAA-softened native or Catmull-Rom upscale.
 */
export function setCasStrength(strength: number): boolean {
  return bloom_set_cas_strength(strength) !== 0;
}

/**
 * Displays attached to the machine. Enumerated on macOS; every other platform
 * reports the one display the game is drawing to (count 1, and `setMonitor(0)`
 * is the only move that succeeds). Sizes are physical pixels; a refresh rate
 * of 0 means the platform did not say. Call these from a settings screen, not
 * per frame.
 */
export function getMonitorCount(): number { return bloom_get_monitor_count(); }
export function getMonitorWidth(index: number): number { return bloom_get_monitor_metric(index, 0); }
export function getMonitorHeight(index: number): number { return bloom_get_monitor_metric(index, 1); }
export function getMonitorRefreshRate(index: number): number { return bloom_get_monitor_metric(index, 2); }
export function getMonitorName(index: number): string { return bloom_get_monitor_name(index); }
/** Index of the display the window is on. */
export function getCurrentMonitor(): number { return bloom_get_current_monitor(); }
/**
 * Move the window to another display, keeping it fullscreen if it was. On
 * macOS this takes a second or so: the window leaves its fullscreen space,
 * moves and enters one on the new display. Returns false for a bad index.
 */
export function setMonitor(index: number): boolean { return bloom_set_monitor(index) !== 0; }

/** Physical-pixel size of the GPU surface (HiDPI-aware on macOS today). */
export function getPhysicalWidth(): number { return bloom_get_physical_width(); }
export function getPhysicalHeight(): number { return bloom_get_physical_height(); }

/**
 * Dynamic resolution scaling. When enabled, the engine self-tunes
 * `render_scale` toward the given target framerate using a 6-rung
 * ladder (0.50–1.00) with EMA-smoothed frame time, asymmetric
 * hysteresis, and a 30-frame cooldown between steps.
 *
 * Call with `enabled = false` to disarm. Manual `setRenderScale`
 * still works while DRS is on (DRS will simply step away from the
 * value on its next eligible frame).
 */
export function setAutoResolution(targetHz: number, enabled: boolean = true): boolean {
  return bloom_set_auto_resolution(targetHz, enabled ? 1 : 0) !== 0;
}

/** Manual exposure multiplier (ignored when auto-exposure is on). 1.0 = default. */
export function setManualExposure(value: number): boolean {
  return bloom_set_manual_exposure(value) !== 0;
}

/** How much of the procedural sky's aerial perspective (distance haze) is laid over the scene: 1.0 is the
 * physical amount for the sky's brightness (the default), 0 none. Lower it for a scene looked down on from the
 * air, where every pixel is kilometres away and the full veil washes the ground out. */
export function setAerialPerspective(strength: number): boolean {
  return bloom_set_aerial_perspective(strength) !== 0;
}

/** Env-map intensity multiplier for IBL + sky pass. 1.0 = reference, 0.2–0.5 typical for bright outdoor HDRs. */
export function setEnvIntensity(intensity: number): boolean {
  return bloom_set_env_intensity(intensity) !== 0;
}

/** Toggle screen-space global illumination (single-bounce indirect diffuse). Default on. */
export function setSsgiEnabled(on: boolean): boolean {
  return bloom_set_ssgi_enabled(on ? 1 : 0) !== 0;
}

/**
 * Path-tracing mode (engine docs/pt/pt-roadmap.md):
 *   0 — off: the normal raster + Lumen pipeline (default).
 *   1 — progressive: 1 sample/frame accumulated while the camera is still;
 *       resets on movement. Converges to ground truth — the "final quality"
 *       view for the editor and for stills.
 *   2 — realtime: denoised 1-sample path tracing for gameplay.
 * Returns false when the requested mode needs unavailable hardware ray query;
 * the engine stays on Lumen and no renderer state is changed.
 */
export function setPathTracing(mode: number): boolean {
  return bloom_set_path_tracing(mode) !== 0;
}

/**
 * Reset every temporal rendering history after a camera cut, teleport,
 * discontinuous FOV change, or world load. Call before the next beginMode3D.
 */
export function resetTemporalHistory(): boolean {
  return bloom_reset_temporal_history() !== 0;
}

/** True when the device can hardware-path-trace (ray query + TLAS). */
export function isPathTracingSupported(): boolean {
  return bloom_path_tracing_supported() !== 0;
}

/** SSGI intensity multiplier. 0 = off, 0.5 = default, 1+ = strong. */
export function setSsgiIntensity(intensity: number): boolean {
  return bloom_set_ssgi_intensity(intensity) !== 0;
}

/**
 * Spacing of the screen-space GI probes in half-resolution pixels. Engine
 * default 8, range 4 to 32. Cost falls with the square of the spacing, and
 * indirect light is low-frequency, so high-density displays can use 12 or 16
 * with little visible change.
 */
export function setSsgiProbeSpacing(pixels: number): boolean {
  return bloom_set_ssgi_probe_spacing(pixels) !== 0;
}

/**
 * How far from the camera the sun's shadow cascades reach, in metres. Engine
 * default 80, range 5 to 20000 (kilometres are for views from the air: one
 * cascade texel is then metres wide). The three cascades split this range: a scene
 * that ends or fogs out at 30 m gets much sharper shadows by saying so, and
 * casters beyond the range are no longer drawn into the maps.
 */
export function setShadowDistance(metres: number): boolean {
  return bloom_set_shadow_distance(metres) !== 0;
}

/**
 * Side of each sun-shadow cascade map: 1024, 2048 (engine default) or 4096.
 * Call it BEFORE initWindow; afterwards it returns false and changes nothing.
 * Shadow sharpness is texels per metre, so together with a shorter
 * setShadowDistance a smaller map keeps the look for a quarter of the pixels.
 */
export function setShadowMapSize(texels: number): boolean {
  return bloom_set_shadow_map_size(texels) !== 0;
}

/**
 * The sun shadow's filter: true takes 4 hardware-PCF taps (a 3x3-texel tent,
 * the usual mobile filter), false the 16-tap Poisson disc (the default except
 * on Android). The filter runs for every lit pixel, so on a mobile GPU at a
 * high resolution it costs more than drawing the shadow maps.
 */
export function setShadowFilter4Tap(on: boolean): boolean {
  return bloom_set_shadow_filter_4tap(on ? 1 : 0) !== 0;
}

/**
 * Redraw the second and third sun-shadow cascades on alternate frames
 * (default off). Moving casters in those cascades then cast a shadow that is
 * one frame old every other frame; the nearest cascade is always current.
 * Worth it when every caster moves every frame (a ship at sea, a vehicle
 * interior) and the shadow cache therefore never hits.
 */
export function setShadowCascadeStagger(on: boolean): boolean {
  return bloom_set_shadow_cascade_stagger(on ? 1 : 0) !== 0;
}

/**
 * As setShadowCascadeStagger, with the period: each sun-shadow cascade beyond the nearest is redrawn once in
 * `period` frames (2..8; 2 is setShadowCascadeStagger(true)), each on a frame of its own, so a frame draws the
 * nearest cascade and at most one other. 0 turns the stagger off. For a GPU whose shadow pass is bound by the
 * casters' triangles: at 4 a frame draws 1.5 cascades on average instead of 3. While the stagger is on, the maps also
 * keep the light direction they were drawn from until the light has turned 0.15 degrees: a sun or moon that moves a
 * little every frame no longer redraws every caster every frame (the static casters' cached depth is reused).
 */
export function setShadowCascadeStaggerPeriod(period: number): boolean {
  return bloom_set_shadow_cascade_stagger(period >= 2 ? Math.min(8, Math.floor(period)) : 0) !== 0;
}

/**
 * The angular diameter of the sun (or whatever the directional light is) in degrees: 0.53 for the sun and the moon.
 * 0 (the default) keeps the fixed shadow filter. With it the sun shadow's filter finds the caster over each receiver and
 * widens with the distance between them, as a real penumbra does: sharp where a foot meets the ground, soft under a
 * tree's crown, softer still for a far ridge. While cascades are held on an earlier light direction
 * (setShadowCascadeStaggerPeriod) the lookup is also moved by the caster's distance times the light's turn since, so a
 * shadow moves continuously with a moving sun instead of in steps. It costs 8 depth reads and 16 comparisons a lit pixel
 * instead of 16 (or 4 in a material shader); the 4-tap filter (setShadowFilter4Tap) is left as it is.
 */
export function setSunAngularDiameter(degrees: number): boolean {
  return bloom_light_config(1, degrees) !== 0;
}

/**
 * The radius in metres of the flame or lamp behind the shadowed point lights submitted after this call
 * (addPointLightWithShadow), until it is called again: 0.18 for a camp fire, 0.05 a torch, 0.012 an oil lamp's flame.
 * Their shadows then have the penumbra of a source that size: sharp at the caster's foot, wider with the distance
 * behind it. 0 (the default) is a point: the fixed filter, as before.
 */
export function setLocalLightSourceRadius(metres: number): boolean {
  return bloom_light_config(2, metres) !== 0;
}

/**
 * Shadow level of detail for the sun's cascades: from cascade `fromCascade` (1 or 2; 0 = off, the default) on, a scene
 * node with levels of detail casts with its level `level` (0 = the first reduced level; its coarsest if it has fewer),
 * whatever level the camera draws it at. The nearest cascade keeps what is drawn. For a scene whose near meshes are
 * dense (laid stones) and whose farther cascades only need their outline: their triangles go into those cascades once
 * at the reduced count. Alpha-tested nodes keep their own geometry.
 */
export function setShadowLod(fromCascade: number, level: number): boolean {
  return bloom_light_config(9, level) !== 0 && bloom_light_config(8, fromCascade) !== 0;
}

/**
 * The widest penumbra a flame's shadow may have (setLocalLightSourceRadius), in texels of its shadow map: 12 is the
 * default and the filter as it was, 12 to 64 here. A fire 18 cm in radius with a man sitting 1.3 m from it leaves a
 * penumbra half a metre wide three metres off; held to 12 texels (14 cm there on a 512 map) that shadow's edge is
 * three times too sharp, and it jumps when the flame's wandering light has its cube drawn again. More than 12 also
 * changes how the filter looks things up: its taps lie on the receiver's own surface (no surface shadows itself
 * however wide the filter, and a tap past a cube face's edge is read from the face it falls in: no seam), and they
 * are turned by a fine pattern in world space instead of one that follows the map's texels (grain that anti-aliasing
 * in time takes out, where the old pattern would stand as blocks). Same number of reads.
 */
export function setLocalLightPenumbraLimit(texels: number): boolean {
  return bloom_light_config(7, texels) !== 0;
}

/**
 * Whether the shadowed point lights submitted after this call move (a carried torch, a flame whose light dances):
 * a moving light keeps its shadow cube as it goes and the cube is redrawn from its new place each frame it has moved,
 * with no fade. false (the default): a light is one that stands still, and one submitted somewhere else is another
 * light, whose cube is drawn over three frames and faded in.
 */
export function setLocalLightMoving(on: boolean): boolean {
  return bloom_light_config(3, on ? 1 : 0) !== 0;
}

/**
 * Night vision, opt-in: before the tone curve the picture is taken, pixel by pixel, toward what a dark-adapted eye sees
 * at that pixel's luminance. Under about 5 cd/m2 the rods take over (the CIE mesopic weight): colour goes (none under
 * 0.003 cd/m2), what is left is a slightly blue grey, and blues and greens gain on reds. A fire's pool, a lamp-lit wall
 * and the moon's disc are bright enough to keep their colour against it. `nitsPerUnit`: how many cd/m2 one unit of the
 * scene's radiance stands for (a game that lights its scene with lux times k passes 1 / k); 0 = off, the default.
 * `blueShift` 0..1: the rods' grey from neutral to Jensen's full blue. `colourKept` 0..1: the share of its colour the
 * darkest thing keeps (0: none, as the eye; a screen is looked at by cones, and a picture with none reads as black and
 * white, so a game that wants a colour picture by moonlight passes a half or more).
 */
export function setNightVision(nitsPerUnit: number, blueShift: number = 0.35, colourKept: number = 0.0): boolean {
  return bloom_light_config(4, nitsPerUnit) !== 0 && bloom_light_config(5, blueShift) !== 0 && bloom_light_config(6, colourKept) !== 0;
}

/**
 * Static far sun shadows: sun shadows to the horizon over a large static world
 * (a city seen from a hill or from the air) at almost no cost per frame. With
 * it on, the third shadow cascade stops following the camera and becomes one
 * fixed map over the rectangle reaching `halfX` and `halfZ` metres either side
 * of (`centerX`, `centerZ`), holding the casters between `yMin` and `yMax`. It is
 * drawn from the static casters only (moving characters keep their shadows in
 * the two camera cascades, which now split `setShadowDistance` between them),
 * and redrawn at most once every `refreshFrames` frames when the sun or the
 * static casters changed; between redraws it costs one texture lookup per
 * pixel beyond the shadow distance. Its sharpness is the cascade map size
 * (`setShadowMapSize`) over the rectangle as the sun sees it: 4096 texels over
 * 6 km is 1.5 m a texel. A half-extent `<= 0` turns it off.
 */
export function setFarShadow(
  centerX: number, centerZ: number, halfX: number, halfZ: number,
  yMin: number = -50, yMax: number = 300, refreshFrames: number = 30,
): boolean {
  return bloom_set_far_shadow(centerX, centerZ, halfX, halfZ, yMin, yMax, refreshFrames) !== 0;
}

/** Far-shadow statistics: 0 redraws so far, 1 casters in the last redraw, 2 frames since it. */
export function farShadowStat(which: number): number {
  return bloom_far_shadow_stat(which);
}

/**
 * The largest edge, in pixels, a model texture keeps (0 = no cap, the
 * default). A PNG / JPEG / DDS texture in a glTF model that is larger is
 * downscaled by a power of two when it is decoded, which is the same as
 * dropping its top mip levels: 4096 px RGBA with mips is 85 MB, 2048 is 21 MB,
 * 1024 is 5 MB. Call it BEFORE loading models; it applies to models loaded
 * afterwards. KTX2 block-compressed textures are left alone. For machines
 * with little video memory, or integrated GPUs sharing system memory.
 */
export function setMaxTextureSize(px: number): boolean {
  return bloom_set_max_texture_size(px) !== 0;
}

/**
 * Texture streaming: keep only the mip levels each texture needs at its
 * present distance, inside a budget of `budgetMb` megabytes (0 = off, the
 * default). A far-off prop then holds a 64 px version of its 2048 px texture
 * instead of all of it; the engine raises and lowers textures as the camera
 * moves, reading the levels from the model's file on a worker thread.
 *
 * Call it BEFORE loading models: it applies to textures loaded afterwards.
 * Only block-compressed (KTX2) textures embedded in a .glb are streamed.
 * Meant for large worlds on phones, tablets and TV, where everything that is
 * loaded does not fit in memory at full size. Returns false where it is not
 * available (the web, where models have no file to read levels from later).
 */
export function setTextureStreaming(budgetMb: number): boolean {
  return bloom_set_texture_streaming(budgetMb) !== 0;
}

/** SSGI max view-space march distance in meters. Default 20. Tune to scene scale. */
export function setSsgiRadius(radius: number): boolean {
  return bloom_set_ssgi_radius(radius) !== 0;
}

/** Depth of field. focusDistance = view-space distance in world units. aperture = blur strength (0 = off, 0.03 = subtle, 0.1 = heavy). */
export function setDepthOfField(focusDistance: number, aperture: number): boolean {
  return bloom_set_dof(aperture > 0 ? 1 : 0, focusDistance, aperture) !== 0;
}

/**
 * The band around the focus distance that stays sharp: `nearSharp` metres in
 * front of it and `farSharp` behind it. Blur starts at the band's edges and
 * grows with `aperture`. Without a band (the default, 0 / 0) only the exact
 * focus distance is sharp, which softens whatever you focused on.
 * `maxBlur` caps the blur radius as a fraction of the frame's height
 * (default 0.006; 0 leaves it as it is).
 */
export function setDepthOfFieldRange(nearSharp: number, farSharp: number, maxBlur: number = 0): boolean {
  return bloom_set_dof_range(nearSharp, farSharp, maxBlur) !== 0;
}

// ============================================================
// Render quality — let games pick a preset for the target device
// or toggle individual effects. Presets apply a known-good set of
// flags; individual setters can override afterward.
// ============================================================

export enum QualityPreset {
  /** 0.50 scale, bilinear upscale, no TAA/sharpening or optional effects. */
  Off = 0,
  /** 0.67 scale, Catmull-Rom + light sharpen, bloom; no TAA/shadows/GI. */
  Low = 1,
  /** 0.75 scale, TAA + balanced sharpen, shadows/SSAO/bloom. */
  Medium = 2,
  /** 0.85 scale, TAA + stronger sharpen, SSR/SSGI and subtle CA. */
  High = 3,
  /** Native 1.0 scale and the full effect stack. */
  Ultra = 4,
}

/**
 * Apply a coherent resolution, reconstruction, sharpening, and effect tier.
 * Call individual setters afterward for fine-tuning.
 */
export function setQualityPreset(preset: QualityPreset): boolean {
  return bloom_set_quality_preset(preset) !== 0;
}

/** Toggle cascaded shadow maps. Default on. Disable on low-end GPUs — biggest single win. */
export function setShadowsEnabled(on: boolean): boolean {
  return bloom_set_shadows_enabled(on ? 1 : 0) !== 0;
}

/**
 * Force cascaded shadow maps to re-render every frame, bypassing the
 * static-caster cache (ticket 004). Default off. Turn on for games
 * with continuously-changing light state (day/night cycles set from
 * native code, heavily-deformable casters) where the cache hit rate
 * would be ~zero anyway, so skipping the check saves a few µs.
 */
export function setShadowsAlwaysFresh(on: boolean): boolean {
  return bloom_set_shadows_always_fresh(on ? 1 : 0) !== 0;
}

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

/// Set the global wind field used by foliage materials.
/// dirX/dirZ define the wind direction in the XZ plane (need not be
/// normalised; magnitude scales effective amplitude).
/// amplitude is the displacement scale (~0.1 m typical for grass).
/// frequency is in Hz (~1.0 typical).
export function setWind(dirX: number, dirZ: number, amplitude: number, frequency: number): boolean {
  return bloom_set_wind(dirX, dirZ, amplitude, frequency) !== 0;
}

/// The weather, as two numbers the whole picture reads.
///
/// `cloudCover` is how much of the sky the cloud deck fills: 0 a clear day,
/// about 0.3 fair-weather puffs, 0.6 broken cloud, 1 a closed overcast. As it
/// closes, the clouds turn from sunlit white to a grey ceiling, the sun's
/// direct light is taken away by the same field the sky draws (whether or not
/// `setCloudShadows` was called), and the sky's own light is what remains.
///
/// `wetness` is how wet surfaces are, 0 to 1: rough materials darken, a film
/// makes them shine, and what faces the sky takes the most. It is global;
/// set it to 0 while the camera is indoors.
///
/// A negative `cloudCover` returns to the deck of a game that never set any
/// weather. Change both a little each frame for weather that rolls in.
/// (No default parameter values: Perry 0.5.x silently drops the call.)
export function setWeather(cloudCover: number, wetness: number): boolean {
  return bloom_set_weather(cloudCover, wetness) !== 0;
}

/// Cloud deck — the clouds the sky draws and the shadows they cast, from ONE
/// field. Look up at a cloud, and the shadow you are standing in is its shadow.
///
/// `strength` is the only argument most callers need. 0 (the default) leaves the
/// world unshadowed and the clouds sky-only; ~0.45 dims a shadowed surface to a
/// bit over half its direct sunlight, which is about right for a bright day. It
/// scales DIRECT sun only — a cloud blocks the sun, it does not stop the sky
/// from being blue.
///
/// `deckHeight` and `featureScale` are not independent knobs for "cloud size
/// overhead" and "shadow size underfoot": they are the same cloud seen from two
/// directions. Raise the deck and the puffs look smaller overhead while their
/// shadows stay the same size; lower `featureScale` and the clouds get bigger
/// both above and below.
///
/// Drift direction comes from `setWind`, so the deck travels the way the foliage
/// beneath it is leaning.
/// (No default parameter values: Perry 0.5.x silently drops the call.)
export function setCloudShadows(
  strength: number,
  deckHeight: number,
  featureScale: number,
  driftSpeed: number,
): boolean {
  return bloom_set_cloud_shadows(strength, deckHeight, featureScale, driftSpeed) !== 0;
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

// ============================================================
// Profiler — measure CPU phase timings and (on supported GPUs)
// per-pass GPU times. Off by default; enable at runtime.
// ============================================================

/** Enable/disable the frame profiler. When off, it has zero per-frame cost. */
export function setProfilerEnabled(on: boolean): void {
  bloom_set_profiler_enabled(on ? 1 : 0);
}

/**
 * The profiler on with per-pass GPU time attributed in order of completion: on a tile-based GPU (every Apple GPU)
 * the passes of a frame submitted at once overlap, and the default even split between overlapping passes says little.
 * Here a pass gets the time from the previous pass's end to its own. `setProfilerEnabled(false)` turns it off.
 */
export function setProfilerByCompletion(): void {
  bloom_set_profiler_enabled(2);
}

/** Average total CPU frame time (sum of all phases) over the rolling window, in microseconds. */
export function getProfilerFrameCpuUs(): number {
  return bloom_get_profiler_frame_cpu_us();
}

/** Average total GPU frame time over the rolling window, in microseconds. 0 if GPU timing unavailable. */
/**
 * Whether this run uses the engine's low tier (SH-069): an Android phone whose GPU is in the
 * budget class (an Adreno below 640, an older Mali, PowerVR; a Pixel 4a is the reference). The
 * engine then shades the scene with one texture read a pixel; a game can use the same answer
 * for its own content budget. Never true elsewhere unless BLOOM_LOW_TIER=1 is set. Known
 * after initWindow.
 */
export function isLowTierGpu(): boolean {
  return bloom_is_low_tier_gpu() !== 0;
}

export function getProfilerFrameGpuUs(): number {
  return bloom_get_profiler_frame_gpu_us();
}

/** Write a native, allocation-safe snapshot for the deterministic quality harness. */
export function writeQualityTelemetry(
  path: string,
  warmupFrames: number,
  measuredFrames: number,
  fixedTimestep: number,
  qualityPreset: number,
  renderScale: number,
  measurementWallMs: number,
): boolean {
  return bloom_write_quality_telemetry(
    path,
    warmupFrames,
    measuredFrames,
    fixedTimestep,
    qualityPreset,
    renderScale,
    measurementWallMs,
  ) !== 0.0;
}

/** Print a per-phase CPU/GPU timing table to stdout. Useful for quick diagnostics. */
export function printProfilerSummary(): void {
  bloom_print_profiler_summary();
}

/**
 * Phase 7 — submit a world-space impulse splat. Per-frame compute
 * accumulates + decays into a 256×256 top-down field covering a 128m
 * centred square. Refractive/translucent materials sampling
 * `impulse_tex` (group 4 binding 4) see the result. Up to 16 splats
 * per frame; excess is dropped. Typical uses:
 *   - Footsteps in mud / wet pavement
 *   - Splashes when the player enters water
 *   - Explosion rings, impact ripples
 */
export function splatImpulse(x: number, z: number, radius: number, strength: number): void {
  bloom_splat_impulse(x, z, radius, strength);
}

/**
 * Phase 5 — set per-material `user_params` (ABI §1.4). Bytes are
 * uploaded to `@group(2) @binding(11)` for the next dispatch of the
 * given material. The shader casts them to whatever struct it
 * declared. Up to 64 floats (256-byte ABI cap).
 *
 * Pass an empty array to revert to the default zero-initialised UBO.
 *
 * Example: a water material with a dynamic tint + wave amplitude
 *   `setMaterialParams(matWater, [0.10, 0.30, 0.40, 1.0,  0.20])`
 * lets game code change colour per-zone without recompiling WGSL.
 */
export function setMaterialParams(handle: number, params: number[]): boolean {
  // Perry 0.5.x rejects JS arrays passed into pointer params, so the floats
  // go through the all-f64 mesh scratch (same fix as createMesh /
  // createInstanceBuffer). ≤ 64 floats per the 256-byte UBO cap, so the
  // per-float FFI cost is negligible.
  bloom_mesh_scratch_reset();
  for (let i = 0; i < params.length; i++) bloom_mesh_scratch_push_f32(params[i]);
  return bloom_set_material_params_scratch(handle, params.length) !== 0;
}

/**
 * Per-pass timings, sorted descending by CPU time. Each row:
 *   `{ label, cpuUs, gpuUs }` (gpuUs = -1 when the device has no
 *   TIMESTAMP_QUERY feature).
 * Intended for an in-game overlay — games call it at draw time and
 * render one `drawText` per entry.
 */
export function getProfilerOverlay(): { label: string, cpuUs: number, gpuUs: number }[] {
  // EN-020: per-row numeric FFI — do NOT reintroduce a packed-text +
  // split()/parseFloat() path here (Perry runtime overread, crashes).
  const n = bloom_profiler_row_count();
  // Perry's native `.push()` lowering can leave array length/capacity out
  // of sync for FFI-derived rows. Pre-size and assign by index.
  const out: { label: string, cpuUs: number, gpuUs: number }[] = new Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = {
      label: bloom_profiler_row_label(i),
      cpuUs: bloom_profiler_row_cpu_us(i),
      gpuUs: bloom_profiler_row_gpu_us(i),
    };
  }
  return out;
}

/**
 * Phase 8 — last ~120 frames' CPU + GPU totals, oldest first.
 * Useful for an overlay bar-chart of frame-time variance. GPU time
 * is 0 when the device lacks TIMESTAMP_QUERY.
 */
export function getProfilerFrameHistory(): { cpuUs: number, gpuUs: number }[] {
  // EN-020: numeric FFI — see getProfilerOverlay.
  const n = bloom_profiler_hist_count();
  const out: { cpuUs: number, gpuUs: number }[] = new Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = {
      cpuUs: bloom_profiler_hist_cpu_us(i),
      gpuUs: bloom_profiler_hist_gpu_us(i),
    };
  }
  return out;
}

// Timing

export function setTargetFPS(fps: number): void {
  bloom_set_target_fps(fps);
}

/**
 * Enable direct-to-swapchain 2D mode. Skips scene prep, shadow maps,
 * HDR/tonemap, SSAO, bloom, SDF/WSRC bakes and mesh-card passes —
 * rendering goes straight through the batched 2D pipeline. Intended
 * for pure-2D games that never populate the scene graph; on mobile
 * GPUs this is the difference between ~15 fps and 60 fps.
 *
 * Call once after initWindow(). Off by default.
 */
export function setDirect2DMode(on: boolean): void {
  bloom_set_direct_2d_mode(on ? 1.0 : 0.0);
}

export function getDeltaTime(): number {
  return bloom_get_delta_time();
}

export function getFPS(): number {
  return bloom_get_fps();
}

export function getTime(): number {
  return bloom_get_time();
}

// Screen

/**
 * Physical pixels per point (UIKit's displayScale): 2 or 3 on iPhone and iPad,
 * 1 where the platform doesn't report one. On iOS `getScreenWidth()` is in
 * pixels, so `getScreenWidth() / getDisplayScale()` is the width in points.
 */
export function getDisplayScale(): number { return bloom_get_display_scale(); }

/**
 * tvOS: whether the Siri Remote's Menu button leaves the app (back to the Home screen) instead of
 * reaching the game as Escape. Apple requires it at the app's top level, so turn it on while the
 * title screen shows and off everywhere Menu means "back" or "pause". No effect elsewhere.
 */
export function setMenuButtonExits(on: boolean): void { bloom_set_menu_button_exits(on ? 1 : 0); }

/** Edges for `getSafeAreaInset`. */
export const SafeAreaEdge = { TOP: 0, RIGHT: 1, BOTTOM: 2, LEFT: 3 } as const;

/**
 * How much of one edge of the window the system covers: the Dynamic Island or
 * notch, rounded corners, the home indicator, the status-bar column of an
 * iPhone Duo. In the units of `getScreenWidth()`; 0 where the platform has no
 * safe area. Keep buttons and text inside it, let the 3D view run underneath.
 * It changes with rotation and when a foldable opens or closes, so read it
 * per frame.
 */
export function getSafeAreaInset(edge: number): number { return bloom_get_safe_area_inset(edge); }

export function getScreenWidth(): number {
  return bloom_get_screen_width();
}

export function getScreenHeight(): number {
  return bloom_get_screen_height();
}

// Keyboard input

export function isKeyPressed(key: number): boolean {
  return bloom_is_key_pressed(key) !== 0;
}

/**
 * True for one frame each time the OS auto-repeats a held key. A SEPARATE
 * edge from isKeyPressed (which stays initial-press-only, so a held jump key
 * never machine-guns). Use `isKeyPressed(k) || isKeyRepeated(k)` for caret
 * navigation and other hold-to-repeat UI.
 */
export function isKeyRepeated(key: number): boolean {
  return bloom_is_key_repeated(key) !== 0;
}

export function isKeyDown(key: number): boolean {
  return bloom_is_key_down(key) !== 0;
}

export function isKeyReleased(key: number): boolean {
  return bloom_is_key_released(key) !== 0;
}

// Mouse input

export function getMouseX(): number {
  return bloom_get_mouse_x();
}

export function getMouseY(): number {
  return bloom_get_mouse_y();
}

export function isMouseButtonPressed(button: number): boolean {
  return bloom_is_mouse_button_pressed(button) !== 0;
}

export function isMouseButtonDown(button: number): boolean {
  return bloom_is_mouse_button_down(button) !== 0;
}

export function isMouseButtonReleased(button: number): boolean {
  return bloom_is_mouse_button_released(button) !== 0;
}

// Convenience wrappers

export function getMousePosition(): { x: number; y: number } {
  return { x: bloom_get_mouse_x(), y: bloom_get_mouse_y() };
}

export function getTouchPosition(index: number): { x: number; y: number } {
  return { x: bloom_get_touch_x(index), y: bloom_get_touch_y(index) };
}

// Camera 2D

export function beginMode2D(camera: Camera2D): void {
  bloom_begin_mode_2d(camera.offset.x, camera.offset.y, camera.target.x, camera.target.y, camera.rotation, camera.zoom);
}

// Raw variant: takes primitives directly. Workaround for aarch64 Android
// Perry miscompilation where obj.field reads feeding f64 FFI args arrive as NaN.
export function beginMode2DRaw(offsetX: number, offsetY: number, targetX: number, targetY: number, rotation: number, zoom: number): void {
  bloom_begin_mode_2d(offsetX, offsetY, targetX, targetY, rotation, zoom);
}

export function endMode2D(): void {
  bloom_end_mode_2d();
}

// Camera 3D

export function beginMode3D(camera: Camera3D): void {
  const proj = camera.projection === "orthographic" ? 1 : 0;
  bloom_begin_mode_3d(
    camera.position.x, camera.position.y, camera.position.z,
    camera.target.x, camera.target.y, camera.target.z,
    camera.up.x, camera.up.y, camera.up.z,
    camera.fovy, proj,
  );
}

export function endMode3D(): void {
  bloom_end_mode_3d();
}

// ---- Split screen: 2 to 4 views in one frame ----
//
// setSplitViewCount(2) renders top and bottom halves, 3 or 4 quarters (row-major: top-left, top-right,
// bottom-left, bottom-right; with 3 the last quarter is the 2D overlay's). Give each view its camera with
// setSplitViewCamera(i, cam) every frame (a view without one uses the beginMode3D camera). Draw the scene once
// between beginMode3D and endMode3D as usual: the engine renders it from every view's camera, then draws the
// 2D overlay once across the whole window (put each player's HUD into getSplitViewRect(i)). While split, TAA,
// SSR, SSGI and motion blur are off (they need a history of one view); every other effect runs per view.
// setSplitViewCount(0) goes back to one view. Each change rebuilds the render targets: not every frame.

/** 0/1 = one view (default), 2..4 = split. Returns the count in effect. */
export function setSplitViewCount(n: number): number {
  return bloom_set_split_view_count(n);
}

/** 0 when the screen is not split. */
export function getSplitViewCount(): number {
  return bloom_get_split_view_count();
}

/** The camera view `i` renders with (kept until changed). */
export function setSplitViewCamera(i: number, camera: Camera3D): void {
  const proj = camera.projection === "orthographic" ? 1 : 0;
  bloom_set_split_view_camera(
    i,
    camera.position.x, camera.position.y, camera.position.z,
    camera.target.x, camera.target.y, camera.target.z,
    camera.up.x, camera.up.y, camera.up.z,
    camera.fovy, proj,
  );
}

/** View `i`'s rectangle in screen units (as getScreenWidth): part 0 x, 1 y, 2 width, 3 height. */
export function getSplitViewRect(i: number, part: number): number {
  return bloom_get_split_view_rect(i, part);
}

// Gamepad — spec-compliant signatures with gamepad ID.
// Pad 0 is the id-less calls' pad, exactly as before. Pads 1..3 are the other controllers (macOS, iOS, tvOS:
// in GameController's order; on tvOS the Siri Remote is pad 0 unless an extended pad is connected, as before,
// and otherwise one of the others with kind GAMEPAD_KIND_REMOTE). Same axis and button numbers on every pad.

export function isGamepadAvailable(id?: number): boolean {
  if (id !== undefined && id > 0) return bloom_is_gamepad_available_at(id) !== 0;
  return bloom_is_gamepad_available() !== 0;
}

export const GAMEPAD_KIND_UNKNOWN = 0;
export const GAMEPAD_KIND_XBOX = 1;
export const GAMEPAD_KIND_PLAYSTATION = 2;
export const GAMEPAD_KIND_NINTENDO = 3;
export const GAMEPAD_KIND_OTHER = 4;
/** tvOS with only the Apple TV remote: touch surface on the left stick's axes, click = A, play/pause = Start. */
export const GAMEPAD_KIND_REMOTE = 5;

/**
 * The connected pad's family, for drawing the right button glyphs: one of the
 * GAMEPAD_KIND_* values. Known on macOS (from GameController) and Windows
 * (XInput pads are Xbox pads); 0 elsewhere and when no pad is connected.
 */
export function getGamepadKind(): number {
  return bloom_get_gamepad_kind();
}

export function getGamepadAxisValue(id: number, axis: number): number {
  if (id > 0) return bloom_get_gamepad_axis_at(id, axis);
  return bloom_get_gamepad_axis(axis);
}

export function getGamepadAxis(axis: number): number {
  return bloom_get_gamepad_axis(axis);
}

export function isGamepadButtonPressed(button: number): boolean {
  return bloom_is_gamepad_button_pressed(button) !== 0;
}

export function isGamepadButtonDown(button: number): boolean {
  return bloom_is_gamepad_button_down(button) !== 0;
}

declare function bloom_gamepad_rumble(low: number, high: number, seconds: number): void;

/// EN-031 — vibrate the pad. `low` drives the heavy (low-frequency) motor and
/// `high` the light one, both 0..1; `seconds` is how long before it stops on
/// its own, so callers never have to remember to switch it off.
///
/// A no-op on platforms with no motor, and silently ignored if no pad is
/// connected.
export function gamepadRumble(low: number, high: number, seconds: number): void {
  bloom_gamepad_rumble(low, high, seconds);
}

export function isGamepadButtonReleased(button: number): boolean {
  return bloom_is_gamepad_button_released(button) !== 0;
}

export function getGamepadAxisCount(): number {
  return bloom_get_gamepad_axis_count();
}

// Touch

export function getTouchX(index: number): number {
  return bloom_get_touch_x(index);
}

export function getTouchY(index: number): number {
  return bloom_get_touch_y(index);
}

export function getTouchCount(): number {
  return bloom_get_touch_count();
}

export function getTouchPointCount(): number {
  return bloom_get_touch_count();
}

/// Is touch *slot* `index` holding a live finger?
///
/// `getTouchCount()` is the number of active fingers, but touch points are
/// addressed by slot, and slots go sparse the moment a finger lifts out of
/// order: hold two fingers, lift the first, and the live finger is at slot 1
/// while the count is 1. Iterating `0..getTouchCount()` then reads slot 0 —
/// released, but still carrying its last coordinates — as though it were live,
/// which reads as a finger frozen at the point where it left the glass.
///
/// Track fingers by scanning `0..getMaxTouchPoints()` and skipping the slots
/// this returns false for.
export function isTouchActive(index: number): boolean {
  return bloom_is_touch_active(index) > 0.5;
}

export function getMaxTouchPoints(): number {
  return bloom_get_max_touch_points();
}

// Utility

export function toggleFullscreen(): void {
  bloom_toggle_fullscreen();
}

export function setWindowTitle(title: string): void {
  bloom_set_window_title(title as any);
}

export function setWindowIcon(path: string): void {
  bloom_set_window_icon(path as any);
}

export function disableCursor(): void {
  bloom_disable_cursor();
}

export function enableCursor(): void {
  bloom_enable_cursor();
}

export function getMouseDeltaX(): number {
  return bloom_get_mouse_delta_x();
}

export function getMouseDeltaY(): number {
  return bloom_get_mouse_delta_y();
}

/**
 * Accumulated vertical scroll-wheel delta since the last call to this
 * function. Positive values mean scrolling up (away from user on macOS);
 * use this for camera zoom and scrollable UI panels. Reading consumes
 * the value, so call it exactly once per frame.
 */
export function getMouseWheel(): number {
  return bloom_get_mouse_wheel();
}

/**
 * Dequeue the next typed character as a Unicode codepoint. Returns 0 when
 * the queue is empty. Call in a loop each frame to consume all pending
 * characters:
 *
 *   let c = getCharPressed();
 *   while (c !== 0) {
 *     // handle character c
 *     c = getCharPressed();
 *   }
 *
 * Printable characters (codepoint >= 32) plus backspace (8), return (13),
 * and tab (9) are enqueued. Platform-specific text input methods (NSEvent
 * characters on macOS, WM_CHAR on Windows, etc.) feed this queue.
 */
export function getCharPressed(): number {
  return bloom_get_char_pressed();
}

/**
 * Set the mouse cursor shape. Values:
 *   0 = default (arrow), 1 = hand, 2 = move, 3 = text (I-beam),
 *   4 = resize horizontal, 5 = resize vertical, 6 = crosshair.
 * Applied per-frame by the platform event loop.
 */
export const CursorShape = { Default: 0, Hand: 1, Move: 2, Text: 3, ResizeH: 4, ResizeV: 5, Crosshair: 6 } as const;

export function setCursorShape(shape: number): void {
  bloom_set_cursor_shape(shape);
}

/**
 * Copy text to the system clipboard.
 */
export function setClipboardText(text: string): void {
  bloom_set_clipboard_text(text as any);
}

/**
 * Read text from the system clipboard. Returns empty string on failure.
 */
export function getClipboardText(): string {
  return bloom_get_clipboard_text() as any;
}

/**
 * Open a native file-open dialog. Returns the selected file path, or
 * empty string if the user cancelled. `filter` is a file extension
 * (e.g. "world.json") or empty for all files.
 */
export function openFileDialog(filter: string, title: string): string {
  return bloom_open_file_dialog(filter as any, title as any) as any;
}

/**
 * Open a native file-save dialog. Returns the chosen save path, or
 * empty string if cancelled.
 */
export function saveFileDialog(defaultName: string, title: string): string {
  return bloom_save_file_dialog(defaultName as any, title as any) as any;
}

// File I/O

export function writeFile(path: string, data: string): boolean {
  return bloom_write_file(path as any, data as any) !== 0.0;
}

/**
 * Name the file a crash writes its report to: the panic message or the fatal
 * signal, with a backtrace where the platform can produce one. The path
 * resolves like `writeFile`'s. Call it once at start-up, then on the NEXT
 * launch `readFile` it: text there means the last run crashed. Show it or
 * send it, then clear it with `writeFile(path, '')`. Nothing is sent anywhere
 * by the engine. Windows writes a minidump besides (see
 * docs/crash-triage-windows.md); the web build has no file and ignores this.
 */
export function setCrashReportPath(path: string): void {
  bloom_set_crash_report_path(path as any);
}

export function fileExists(path: string): boolean {
  return bloom_file_exists(path as any) !== 0.0;
}

export function readFile(path: string): string {
  return bloom_read_file(path as any) as any;
}

// Input injection

export function injectKeyDown(key: number): void { bloom_inject_key_down(key); }
export function injectKeyUp(key: number): void { bloom_inject_key_up(key); }
export function injectGamepadAxis(axis: number, value: number): void { bloom_inject_gamepad_axis(axis, value); }
export function injectGamepadButtonDown(button: number): void { bloom_inject_gamepad_button_down(button); }
export function injectGamepadButtonUp(button: number): void { bloom_inject_gamepad_button_up(button); }

// Platform detection

export const Platform = { UNKNOWN: 0, MACOS: 1, IOS: 2, WINDOWS: 3, LINUX: 4, ANDROID: 5, TVOS: 6, WEB: 7, WATCHOS: 8, VISIONOS: 9 } as const;

export function getPlatform(): number { return bloom_get_platform(); }

/// Relaunch the program with the arguments it was started with: the way to
/// apply a choice that is only read at startup (a different level, a renderer
/// backend) without asking the player to quit and reopen.
///
/// macOS and Linux replace the process in place, Windows starts a successor
/// and exits, the web reloads the page. On those platforms a successful call
/// does not return (on the web it returns true and the page reloads after the
/// current frame). iOS, tvOS, visionOS, watchOS and Android cannot relaunch an
/// app from inside it: there this returns false and nothing happens, so the
/// caller must fall back to telling the player.
///
/// Save anything that must survive BEFORE calling: no shutdown code runs.
export function restartApp(): boolean { return bloom_restart_app() !== 0; }

/// User's preferred OS language as a packed 2-letter code (`c0 * 256 + c1`,
/// ASCII of the lowercased ISO-639 primary subtag, e.g. "en" = 101*256+110).
/// Script subtags are dropped (zh-Hans -> "zh"); callers map to their variant.
export function getLanguage(): number { return bloom_get_language(); }

export function isMobile(): boolean {
  const p = bloom_get_platform();
  return p === 2 || p === 5;
}

export function isTV(): boolean {
  return bloom_get_platform() === 6;
}

export function isWatch(): boolean {
  return bloom_get_platform() === 8;
}

/**
 * Digital Crown rotation accumulated since the last call, in radians.
 * Positive values = clockwise (scrolling away from the user).
 * Returns 0 on platforms without a crown. Reading consumes the accumulator.
 */
export function getCrownRotation(): number {
  return bloom_get_crown_rotation();
}

export function isAnyInputPressed(): boolean {
  return bloom_is_any_input_pressed() !== 0;
}

/**
 * Cross-platform game loop entry point (Emscripten-style).
 *
 * On native: blocks in a while loop calling beginDrawing/update/endDrawing each frame.
 * On web: passes the callback to the JS runtime which drives it via requestAnimationFrame.
 *
 * Usage:
 *   initWindow(800, 600, "My Game");
 *   runGame((dt) => {
 *     clearBackground({ r: 0, g: 0, b: 0, a: 255 });
 *     // game logic + draw calls
 *   });
 */
export function runGame(update: (dt: number) => void): void {
  const platform = bloom_get_platform();
  if (platform === 7) {
    // Web: delegate to JS glue layer via FFI.
    // bloom_glue.js intercepts this call and sets up requestAnimationFrame.
    bloom_run_game(update as any);
  } else {
    // Native: blocking game loop
    while (!windowShouldClose()) {
      beginDrawing();
      update(getDeltaTime());
      endDrawing();
    }
  }
}

// Pure TS camera helpers

export function getScreenToWorld2D(position: { x: number; y: number }, camera: Camera2D): { x: number; y: number } {
  const cos = Math.cos(camera.rotation * Math.PI / 180);
  const sin = Math.sin(camera.rotation * Math.PI / 180);
  const dx = (position.x - camera.offset.x) / camera.zoom;
  const dy = (position.y - camera.offset.y) / camera.zoom;
  return {
    x: cos * dx + sin * dy + camera.target.x,
    y: -sin * dx + cos * dy + camera.target.y,
  };
}

export function getWorldToScreen2D(position: { x: number; y: number }, camera: Camera2D): { x: number; y: number } {
  const cos = Math.cos(camera.rotation * Math.PI / 180);
  const sin = Math.sin(camera.rotation * Math.PI / 180);
  const dx = position.x - camera.target.x;
  const dy = position.y - camera.target.y;
  return {
    x: (cos * dx - sin * dy) * camera.zoom + camera.offset.x,
    y: (sin * dx + cos * dy) * camera.zoom + camera.offset.y,
  };
}


/// Launch another program, fire and forget. Returns its pid, or 0 on failure.
///
/// Perry's `child_process.spawn` COMPILES and then does nothing — undefined pid, no
/// process. So this is the only way for a Bloom tool to run another program (the
/// editor's play-in-editor: save the level, run the game on it).
///
/// The child is fully detached: we never wait on it and its stdio goes nowhere. A
/// GUI must not block on, or die with, the thing it launched.
///
/// `args` is passed as a real argv, not a command line — there is no shell here,
/// which is also why there is nothing to inject into.
export function launchProcess(cmd: string, args: string[], cwd: string): number {
  let joined = '';
  for (let i = 0; i < args.length; i++) {
    if (i > 0) joined = joined + '\n';
    joined = joined + args[i];
  }
  return bloom_launch_process(cmd, joined, cwd);
}

/**
 * The user's preferred languages as BCP 47 tags ("de-DE", "en-US"), most
 * preferred first: the system list on Apple platforms (including a per-app
 * language picked in iOS/tvOS Settings), the system locale on Android and
 * Windows, LANG/LANGUAGE elsewhere. Empty when nothing is known, and on web
 * (use navigator.languages there).
 */
export function getPreferredLanguages(): string[] {
  const count = Math.max(0, Math.floor(bloom_preferred_language_count()));
  const langs: string[] = new Array(count);
  for (let i = 0; i < count; i++) langs[i] = bloom_preferred_language(i);
  return langs;
}

/** Return the native process argv. Index 0 is the executable path. */
export function getCommandLineArgs(): string[] {
  const count = Math.max(0, Math.floor(bloom_command_line_arg_count()));
  const args: string[] = new Array(count);
  for (let i = 0; i < count; i++) args[i] = bloom_command_line_arg(i);
  return args;
}
