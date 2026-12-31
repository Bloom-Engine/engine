export {
  initWindow, closeWindow, windowShouldClose, resize,
  // Embedding (Perry UI `BloomView`, or any host that owns a native view).
  // attachToNativeView is the portable one and is what new code should use;
  // attachToHwnd is Windows-only, returns nothing, and is kept for the existing
  // callers. Until now only the DEPRECATED one was reachable from the `bloom`
  // root, which is a good way to make everyone write the wrong call.
  attachToNativeView, attachToNSView, attachToUIView, attachToSurface,
  attachToHwnd,
  beginDrawing, endDrawing, takeScreenshot, clearBackground, setEnvClearFromHdr,
  setTargetFPS, getDeltaTime, getFPS, getTime,
  getScreenWidth, getScreenHeight, getDisplayScale,
  isKeyPressed, isKeyDown, isKeyReleased, isKeyRepeated,
  getMouseX, getMouseY, isMouseButtonPressed, isMouseButtonDown, isMouseButtonReleased,
  getMousePosition, getTouchPosition,
  beginMode2D, endMode2D, beginMode3D, endMode3D,
  isGamepadAvailable, getGamepadAxis, getGamepadAxisValue, isGamepadButtonPressed,
  isGamepadButtonDown, isGamepadButtonReleased, getGamepadAxisCount, gamepadRumble,
  getGamepadKind, getGamepadCount, getGamepadKindAt, getGamepadAxisAt, isGamepadButtonDownAt,
  isGamepadButtonPressedAt, isGamepadButtonReleasedAt, gamepadRumbleAt,
  GamepadButton, GamepadAxis, getGamepadButtonLabel, setGamepadDeadzone,
  isGamepadJustConnected, isGamepadJustDisconnected,
  GAMEPAD_KIND_UNKNOWN, GAMEPAD_KIND_XBOX, GAMEPAD_KIND_PLAYSTATION, GAMEPAD_KIND_NINTENDO,
  GAMEPAD_KIND_OTHER, GAMEPAD_KIND_REMOTE,
  getTouchX, getTouchY, getTouchCount, getTouchPointCount,
  isTouchActive, getMaxTouchPoints,
  toggleFullscreen, setWindowTitle, setWindowIcon,
  disableCursor, enableCursor, getMouseDeltaX, getMouseDeltaY, getMouseWheel, getCharPressed,
  setCursorShape, CursorShape,
  setClipboardText, getClipboardText,
  openFileDialog, saveFileDialog,
  writeFile, fileExists, readFile,
  getScreenToWorld2D, getWorldToScreen2D,
  // `Color` is not here: it is the RGBA type, re-exported as a type below.
  // The palette map is `Colors` / `ColorConstants` (GH #53).
  ColorConstants, Colors, Key, MouseButton,
  injectKeyDown, injectKeyUp, isAnyInputPressed, getPlatform, restartApp, isMobile, isTV, Platform,
  injectGamepadAxis, injectGamepadButtonDown, injectGamepadButtonUp,
  runGame,
  setProfilerEnabled, getProfilerFrameCpuUs, getProfilerFrameGpuUs,
  printProfilerSummary, getProfilerOverlay, getProfilerFrameHistory,
  getMaterialBindingCapabilities, getRendererCapabilities, getImportedRefractionMode,
  setTransparencyCompositionMode, getTransparencyCompositionMode,
  getActiveTransparencyCompositionMode,
  setMaterialBindingTierOverride,
  splatImpulse, setMaterialParams, updateTextureRgba8,
} from './core/index';
export { setImpulseField, setImpulseDecaySeconds } from './core/impulse';
export { setWhiteBalance } from './core/white_balance';

export type {
  Color, Rect, Camera2D, Camera3D,
  Texture, Font, Sound, Music, Quat, Ray, BoundingBox, Model, Mat4,
  RayHit, FrustumPlanes,
  MaterialBindingTier, MaterialBindingCapabilityReport,
  RendererCapabilityTier, RendererSystemPaths, RendererCapabilityReport,
  ImportedRefractionMode,
  TransparencyCompositionMode, ActiveTransparencyCompositionMode,
} from './core/index';

export { setDepthOfField, setDepthOfFieldRange } from './core/index';
export { setDepthOfFieldBokeh, setDepthOfFieldLens } from './core/depth_of_field';
// An opaque full-screen card over the 3D scene (core/cover.ts).
export { setSceneCovered, isSceneReady, setCoverWarmupFrames, setCoverBudgets } from './core/cover';
// When a moving sun re-bakes the sky and redraws the shadows (core/light_thresholds.ts).
export { setSkyRebakeThreshold, setShadowLightHold, setSunShadowFloor, setEnvDiffuseIntensity } from './core/light_thresholds';
export { setGpuFrameClock, getGpuFrameTimeMs, getGpuFrameTimeAge } from './core/gpu_frame_clock';
export { setAutoCameraCut } from './core/camera_cut';
export { setSceneEdgeFilter } from './core/edge_filter';
export { setTemporalMipBias } from './core/mip_bias';
export { setTaaSoftCurrent } from './core/taa_soft';
export { setTaaNearMatch } from './core/taa_near';
// Skinned meshes in the ray scene (core/ray_skin.ts).
export { setRaySkinCut, setRaySkinTurns } from './core/ray_skin';
export { setVolumetricClouds, setVolumetricCloudLight, setVolumetricCloudQuality, setVolumetricCloudShape, setVolumetricCloudReflections } from './core/clouds';
// The sky's air and clouds, further settings (core/sky_air.ts).
export { setTaaFarMatch, setMaterialEnvProcedural, setEnvCloudBlend, setAerialFar, setCloudAerialPerspective, setVolumetricCloudAmbientTint, setVolumetricCloudDepthHistory, setVolumetricCloudSun, clearVolumetricCloudSun } from './core/sky_air';
export { setSkinCorMinPixelsPerMetre, setSkinLodBias, setSkinLodForce, setSkinLodFirst } from './core/skin_lod';
// Whether the ray scene is kept, and how fast new meshes join it (core/ray_scene.ts).
export { setRayScene, setBlasBuildTriangleBudget, setBlasCompactionBudget, setBlasLoadingLimit, getBlasPending } from './core/ray_scene';
// The platform upscaler, MetalFX on Apple (core/upscaler.ts).
export { setPlatformUpscaler } from './core/upscaler';
export {
  drawMeshWithMaterialInstancedAt, drawMeshWithMaterialInstancedRange, loadInstanceBuffer, loadInstanceBufferLod, getInstanceBufferCount,
} from './models/instancing';

export * from './game';
export { setJointTest } from './models/index';
export { dumpShadowMap } from './scene/index';

export { loadImposter, unloadImposter, drawImposter, drawImposterLod, setModelImposter, setImposterLodBias, setImposterAtmosphere, getImposterAtmosphereError } from './models/imposter';
