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
  splatImpulse, setMaterialParams,
} from './core/index';
export { setImpulseField, setImpulseDecaySeconds } from './core/impulse';
export { setWhiteBalance } from './core/white_balance';

export type {
  Rect, Camera2D, Camera3D,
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
export { setTemporalUpscale, TemporalUpscale } from './core/temporal_upscale';
export { setAutoCameraCut } from './core/camera_cut';
// Skinned meshes in the ray scene (core/ray_skin.ts).
export { setRaySkinCut, setRaySkinTurns } from './core/ray_skin';
export { setVolumetricClouds, setVolumetricCloudLight, setVolumetricCloudQuality } from './core/clouds';
export { setSkinCorMinPixelsPerMetre, setSkinLodBias, setSkinLodForce, setSkinLodFirst } from './core/skin_lod';
// Whether the ray scene is kept, and how fast new meshes join it (core/ray_scene.ts).
export { setRayScene, setBlasBuildTriangleBudget, getBlasPending } from './core/ray_scene';
// The platform upscaler, MetalFX on Apple (core/upscaler.ts).
export { setPlatformUpscaler } from './core/upscaler';
export { drawMeshWithMaterialInstancedAt } from './models/instancing';

// Vec2, Vec3, Vec4 as types come from core, as values (constructors) from math
export type { Vec2, Vec3, Vec4, Color } from './core/index';

export {
  drawLine, drawRect, drawRectRec, drawRectLines,
  drawCircle, drawCircleLines, drawTriangle, drawPoly, drawBezier,
  checkCollisionRecs, checkCollisionCircles, checkCollisionCircleRec,
  checkCollisionPointRec, checkCollisionPointCircle, getCollisionRec,
} from './shapes/index';

export {
  drawText, measureText, loadFont, loadFontEx, unloadFont, drawTextEx, measureTextEx, lineBreaks,
  drawTextWrapped, drawTextWrappedEx, measureTextWrapped, measureTextWrappedEx,
} from './text/index';

export {
  initAudio, closeAudio, initAudioDevice, closeAudioDevice,
  loadSound, playSound, stopSound,
  setSoundVolume, setMasterVolume,
  loadMusic, playMusic, stopMusic, updateMusicStream, updateMusic,
  setMusicVolume, isMusicPlaying,
  playSound3D, setListenerPosition,
  loadSoundAsync, loadMusicAsync, stageSounds, commitSound, commitMusic,
} from './audio/index';

export {
  loadTexture, createTextureRgba8, updateTextureRgba8, unloadTexture, drawTexture, drawTexturePro, drawTextureRec,
  getTextureWidth, getTextureHeight, loadImage,
  imageResize, imageCrop, imageFlipH, imageFlipV, loadTextureFromImage,
  genTextureMipmaps, setTextureFilter, FILTER_LINEAR, FILTER_NEAREST,
  TEXTURE_KIND_COLOR, TEXTURE_KIND_NORMAL, TEXTURE_KIND_DATA,
  loadTextureAsync, stageTextures, commitTexture,
  loadRenderTexture, loadRenderTextureKind, unloadRenderTexture,
  renderTextureGlsl, renderTextureSobel,
  beginTextureMode, endTextureMode, getRenderTextureTexture,
} from './textures/index';

export {
  loadModel, setModelCpuGeometry, setEmissiveStrengthHonoured, prefetchModel, drawModel, drawModelRotated, drawModelTransform, unloadModel, getModelBounds, genMeshSplineRibbon,
  setModelFoliageWind, setFoliageShadowMotion, setCutoutEdgeFade, setCutoutEnvSpecular,
  requestVirtualGeometry, enableVirtualGeometry, attachVirtualGeometry, drawModelVirtual,
  setVirtualGeometryErrorPixels, virtualGeometryStat, setVirtualGeometryProxyError,
  drawCube, drawCubeWires, drawSphere, drawSphereWires, setDrawShadowCasting, setDrawLocalShadowCasting, setDrawDissolve,
  drawCylinder, drawPlane, drawGrid, drawRay, genMeshCube, genMeshHeightmap,
  loadShader, compileMaterial, drawMeshWithMaterial, drawModelWithMaterial,
  beginMaterialFigure, endMaterialFigure,
  compileRefractiveMaterial, compileTransparentMaterial, compileAdditiveMaterial,
  compileMaterialCutout,
  compileMaterialInstanced, createInstanceBuffer, createInstanceBufferLod,
  drawMeshWithMaterialInstanced, destroyInstanceBuffer,
  createPlanarReflection, setMaterialReflectionProbe, setMaterialProbeVisible,
  setMaterialCastsShadow,
  compileMaterialFromFile, loadMaterial,
  createMeshExplicit,
  loadModelAnimation, instantiateAnimation, updateModelAnimation, createMesh,
  setAmbientLight, setDirectionalLight, setJointTest,
  setProceduralSky, setSunDirection,
  loadModelAsync, raiseModelTextures, modelTexturesReady, releaseModelTextures, isModelReady, modelLoadProgress, setModelUploadBudget, stageModels, stageModelsSync, commitModel,
} from './models/index';

export type { DrawCubeOpts, ProceduralSkyOptions } from './models/index';
export type { LineBreak } from './text/index';

export {
  vec2, vec2Add, vec2Sub, vec2Scale, vec2Length, vec2LengthSq,
  vec2Normalize, vec2Dot, vec2Distance, vec2Lerp,
  vec3, vec3Add, vec3Sub, vec3Scale, vec3Length, vec3LengthSq,
  vec3Normalize, vec3Dot, vec3Cross, vec3Distance, vec3Lerp,
  vec4, vec4Add, vec4Scale, vec4Length, vec4Normalize,
  Vec2, Vec3, Vec4,
  lerp, clamp, remap, randomFloat, randomInt,
  easeInQuad, easeOutQuad, easeInOutQuad, easeInCubic, easeOutCubic,
  easeInOutCubic, easeInElastic, easeOutElastic, easeBounce,
  mat4Identity, mat4Multiply, mat4Translate, mat4Scale,
  mat4RotateX, mat4RotateY, mat4RotateZ,
  mat4Perspective, mat4Ortho, mat4LookAt, mat4Invert,
  quatIdentity, quatFromEuler, quatToMat4, quatSlerp,
  quatNormalize, quatMultiply,
  rayIntersectsBox, rayIntersectsSphere, checkCollisionBoxes, checkCollisionSpheres,
  extractFrustumPlanes, isBoxInFrustum,
  rayIntersectsTriangle, getRayCollisionBox, getRayCollisionMesh,
} from './math/index';

export {
  createVirtualJoystick, updateVirtualJoystick, drawVirtualJoystick,
  createVirtualButton, updateVirtualButton, drawVirtualButton,
  getMovementInput, resetTouchClaims,
} from './mobile/index';

export type { VirtualJoystick, VirtualButton } from './mobile/index';

export {
  createSceneNode, destroySceneNode,
  setSceneNodeVisible, setSceneNodeCastShadow, setSceneNodeLocalShadow, setSceneNodeReceiveShadow,
  setSceneNodeGiOnly,
  setSceneNodeRenderLayer,
  setSceneNodeParent, setSceneNodeTransform,
  updateSceneNodeGeometry,
  setSceneNodeColor, setSceneNodePbr, setSceneNodeMaterial, setSceneNodeTexture,
  setSceneNodeMaterialTextureHandles,
  setSceneNodeMaterialTextureTransform, setSceneNodeMaterialTextureStrengths,
  MATERIAL_TEXTURE_SLOT_BASE_COLOR, MATERIAL_TEXTURE_SLOT_NORMAL,
  MATERIAL_TEXTURE_SLOT_METALLIC_ROUGHNESS, MATERIAL_TEXTURE_SLOT_EMISSIVE,
  MATERIAL_TEXTURE_SLOT_OCCLUSION,
  setSceneNodeWaterMaterial, pickSceneAll,
  getSceneNodeTransform, getSceneNodeBounds,
  setSceneNodeUserData, getSceneNodeUserData,
  getSceneNodeCount,
  registerFrameCallback, unregisterFrameCallback,
  addDirectionalLight, addPointLight, addShadowedPointLight, addShadowedSpotLight, addSpotLight,
  setLocalLightShadows, addPointLightWithShadow,
  extrudePolygon, subtractBox,
  pickScene,
  enableShadows, disableShadows, dumpShadowMap,
  attachModelToNode,
  setNodeAnimation,
  attachVirtualModelToNode,
  enablePostFx, disablePostFx,
  setPostFxSelected, setPostFxHovered,
  setOutlineColor, setOutlineThickness,
  projectToScreen,
} from './scene/index';

export type {
  SceneNodeHandle, PbrMaterial, LayeredPbrMaterial,
  ClearcoatMaterial, SpecularMaterial, SheenMaterial,
  AnisotropyMaterial, IridescenceMaterial, PickHit,
} from './scene/index';

export {
  createPhysicsWorld, setGravity, setPhysicsTimestep,
  createRigidBody, destroyRigidBody,
  setBodyEnabled, setBodyCcd, setBodyGravityScale,
  setKinematicTarget, lockRotations,
  addBoxCollider, addSphereCollider, addCapsuleCollider, addCylinderCollider,
  setColliderProperties,
  applyForce, applyImpulse, applyTorque, applyTorqueImpulse,
  setLinearVelocity, setAngularVelocity,
  stepPhysics, syncPhysicsTransforms,
  getBodyPosition, getBodyRotation, getLinearVelocity, getAngularVelocity,
  physicsRaycast, getCollisions,
  attachPhysicsBody,
  createFixedJoint, createRevoluteJoint, createPrismaticJoint, destroyJoint,
  BodyType,
} from './physics/index';

export type {
  RigidBodyHandle, ColliderHandle, JointHandle,
  PhysicsRayHit, CollisionInfo,
} from './physics/index';

export { loadImposter, unloadImposter, drawImposter, drawImposterLod, setModelImposter, setImposterLodBias } from './models/imposter';
