// Public game APIs shared by the package root and /core. Keep explicit lists
// so submodule internals and conflicting types (e.g. physics.RayHit) stay local.
// The math module exports Vec2/3/4 as both types and constructors.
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
  loadTexture, createTextureRgba8, unloadTexture, drawTexture, drawTexturePro, drawTextureRec,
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
  loadModel, setModelCpuGeometry, setModelSkinnedCpuGeometry, setEmissiveStrengthHonoured, prefetchModel, drawModel, drawModelRotated, drawModelTransform, unloadModel, getModelBounds, genMeshSplineRibbon,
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
  setMaterialCastsShadow, setMaterialTexture,
  MATERIAL_TEXTURE_BASE_COLOR, MATERIAL_TEXTURE_NORMAL, MATERIAL_TEXTURE_MR,
  MATERIAL_TEXTURE_EMISSIVE, MATERIAL_TEXTURE_OCCLUSION,
  compileMaterialFromFile, loadMaterial,
  createMeshExplicit,
  loadModelAnimation, instantiateAnimation, updateModelAnimation, createMesh,
  setAmbientLight, setDirectionalLight,
  setProceduralSky, setSunDirection,
  loadModelAsync, raiseModelTextures, modelTexturesReady, releaseModelTextures, isModelReady, modelLoadProgress, setModelUploadBudget, stageModels, stageModelsSync, commitModel,
} from './models/index';

export { setTextureArrayDetail } from './models/texture_array_detail';
export { setModelBuildBudget } from './models/build_budget';
export {
  setModelLoadPriority, setStreamingBudget, getStreamingResidentMb,
  getTextureStreamingResidentMb, getTextureStreamingWholeMb,
} from './models/streaming';
export {
  setTextureBudget, getTextureMemory, TEXTURE_BUDGET_AUTO, hintTextureView, texturesSettled,
} from './textures/budget';
export type { TextureMemory } from './textures/budget';
export {
  setMaterialReactive, setMaterialReactiveProfile, setMaterialReactiveValue, materialsReady,
  MATERIAL_REACTIVE_OFF, MATERIAL_REACTIVE_DEFAULT,
} from './models/material_reactive';
export { setMaterialMicroShadow, setMicroShadowDefault } from './models/micro_shadow';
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
  enableShadows, disableShadows,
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

// Physics v2 uses explicit world and shape handles. Keep the old spellings
// where the Jolt operation accepts the same arguments and returns the same type.
export {
  setGravity, setBodyCcd, setLinearVelocity, setAngularVelocity,
  getBodyPosition, getBodyRotation, getLinearVelocity, getAngularVelocity,
  destroyBody as destroyRigidBody, setGravityFactor as setBodyGravityScale,
  addForce as applyForce, addImpulse as applyImpulse,
  addTorque as applyTorque, addAngularImpulse as applyTorqueImpulse,
  destroyConstraint as destroyJoint,
} from './physics/index';
export type { BodyHandle as RigidBodyHandle, ConstraintHandle as JointHandle } from './physics/index';

export {
  UiRole, UiAlign, UiState, UiAction, UiField, UiMetric,
  uiStyle, uiCreate, uiDestroy, uiBegin, uiEnd, uiDraw,
  uiPop, uiFocus, uiNeighbours, uiBeginColumn, uiBeginRow, uiBeginOverlay,
  uiBeginScroll, uiText, uiImage, uiButton, uiToggle, uiSlider,
  uiProgress, uiSemanticCount, uiSemanticRevision, uiErrors, uiWantsPointer, uiWantsKeyboard,
  uiButtonConsumed, uiKeyConsumed, uiBack, uiActiveSeat, uiFocused, uiMetric,
  uiSemantic, uiSemanticLabel,
  UiScope, UiDebug, UiPointer, uiSetDebug, uiSetReducedMotion, uiBindSeat, uiFocusListRow,
  uiPointerConsumed, uiRemainingWheel, uiActivationCount, uiBackScope, uiSeatFocused,
  uiPromptRevision, uiQueueOverflow, uiCapturing, uiDropdownOpen, uiGameKeyDown,
  uiGamePadButtonPressed, uiBeginScope, uiBeginList, uiListRow, uiKeyBinding, uiDropdown, uiDropdownPopup,
  UiAccessibility, uiAccessibility, uiAnnounce, uiAccessibilityFocus, uiAccessibilityFocused,
  AccessibilityPreference, AccessibilityCapability, getAccessibilityPreference,
} from './ui/index';
export type { UiStyle } from './ui/index';
// The temporal path (core/temporal_upscale.ts).
export { setTemporalUpscale, TemporalUpscale } from './core/temporal_upscale';
// The scene-luminance meter (core/scene_luminance.ts).
export { getSceneLuminance, getSceneLuminanceAge } from './core/scene_luminance';
// Interactive foliage on the impulse field (core/impulse.ts).
export {
  setFoliageInteractor, setFoliageInteractorCount, getFoliageInteractorLimit,
  setImpulseSpring, setImpulseMemorySeconds,
} from './core/impulse';
export { setModelImpulseBend } from './models/impulse_bend';
// Baked irradiance boxes (core/irradiance.ts).
export { setIrradianceBox, setIrradianceBoxIntensity } from './core/irradiance';
// Where the height fog begins (core/fog_start.ts).
export { setFogStart } from './core/fog_start';
// Debug views over the finished picture (core/debug_view.ts).
export {
  setDebugView, DEBUG_VIEW_OFF, DEBUG_VIEW_LOCAL_SHADOWS, DEBUG_VIEW_LOCAL_SHADOW_FACES,
  DEBUG_VIEW_CONTACT_OCCLUSION,
} from './core/debug_view';
