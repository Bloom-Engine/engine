# Package root and /core export audit

On `imposter-dither-phase` at `eaee2953`, the root listed 528 distinct names.
Of these, 32 physics names had no target. Of the 496 that resolved, 306 values
and 14 types were missing from core. Three of those values already existed as
types. The tables group names that have the same use in a game.

Both entry points now export the 304 missing game values and 14 types below.
They also share nine restored physics aliases. The two diagnostic functions
stay root-only. No working root export was removed.

## Game APIs added to core

### Renderer controls

| Values | Why a game uses them |
| --- | --- |
| `setImpulseField` | Choose the trample field's extent and resolution and make it follow the camera. |
| `setSceneCovered`, `isSceneReady` | Pause 3D drawing behind a loading card and decide when to reveal the scene. |
| `setCoverWarmupFrames`, `setCoverBudgets` | Tune pre-reveal warmup and the work allowed during loading. |
| `setSkyRebakeThreshold`, `setShadowLightHold` | Control sky and shadow updates as the sun moves. |
| `setSkinCorMinPixelsPerMetre` | Set the screen density threshold for center-of-rotation skinning. |
| `setPlatformUpscaler` | Enable the device upscaler in graphics settings. |

`splatImpulse` and `setImpulseDecaySeconds` already reached core, as did
`loadImposter`, `unloadImposter`, `drawImposter`, `drawImposterLod`,
`setModelImposter`, `setImposterLodBias`, `setImposterAtmosphere` and
`getImposterAtmosphereError`.

### Shapes, text and controls

| Values | Why a game uses them |
| --- | --- |
| `drawLine`, `drawBezier` | Draw straight and curved paths. |
| `drawRect`, `drawRectRec`, `drawRectLines`, `drawCircle`, `drawCircleLines`, `drawTriangle`, `drawPoly` | Draw 2D game objects and HUD shapes. |
| `checkCollisionRecs`, `checkCollisionCircles`, `checkCollisionCircleRec`, `getCollisionRec` | Test 2D overlaps and find the intersection of two rectangles. |
| `checkCollisionPointRec`, `checkCollisionPointCircle` | Hit-test a pointer or a touch. |
| `loadFont`, `loadFontEx`, `unloadFont` | Load and release font assets. |
| `drawText`, `drawTextEx`, `measureText`, `measureTextEx` | Size and draw labels with default or custom fonts. |
| `lineBreaks`, `drawTextWrapped`, `drawTextWrappedEx`, `measureTextWrapped`, `measureTextWrappedEx` | Break, measure and draw multiline dialogue. |
| `createVirtualJoystick`, `updateVirtualJoystick`, `drawVirtualJoystick` | Provide a touch movement stick. |
| `createVirtualButton`, `updateVirtualButton`, `drawVirtualButton` | Provide on-screen action buttons. |
| `getMovementInput`, `resetTouchClaims` | Read movement and reset per-frame touch ownership. |

### Audio and textures

| Values | Why a game uses them |
| --- | --- |
| `initAudio`, `closeAudio`, `initAudioDevice`, `closeAudioDevice` | Start and shut down audio with either supported spelling. |
| `loadSound`, `playSound`, `stopSound`, `setSoundVolume`, `setMasterVolume` | Play effects and tune effect and master levels. |
| `loadMusic`, `playMusic`, `stopMusic`, `updateMusicStream`, `updateMusic`, `setMusicVolume`, `isMusicPlaying` | Load, stream and control background music. |
| `playSound3D`, `setListenerPosition` | Position sounds relative to the player. |
| `loadSoundAsync`, `loadMusicAsync`, `stageSounds`, `commitSound`, `commitMusic` | Prepare audio in the background and commit staged assets. |
| `loadTexture`, `createTextureRgba8`, `unloadTexture` | Manage file-backed and procedural textures. |
| `drawTexture`, `drawTexturePro`, `drawTextureRec`, `getTextureWidth`, `getTextureHeight` | Size and draw sprites or atlas regions. |
| `loadImage`, `imageResize`, `imageCrop`, `imageFlipH`, `imageFlipV`, `loadTextureFromImage` | Prepare image data before uploading it. |
| `genTextureMipmaps`, `setTextureFilter`, `FILTER_LINEAR`, `FILTER_NEAREST` | Control sampling for 3D surfaces or pixel art. |
| `TEXTURE_KIND_COLOR`, `TEXTURE_KIND_NORMAL`, `TEXTURE_KIND_DATA` | Identify color, normal and data maps. |
| `loadTextureAsync`, `stageTextures`, `commitTexture` | Stream textures during gameplay. |
| `loadRenderTexture`, `loadRenderTextureKind`, `unloadRenderTexture` | Allocate and release offscreen targets in the desired format. |
| `renderTextureGlsl`, `renderTextureSobel` | Generate shader effects and edge maps. |
| `beginTextureMode`, `endTextureMode`, `getRenderTextureTexture` | Draw offscreen and sample the result. |

### Models, materials and lighting

| Values | Why a game uses them |
| --- | --- |
| `loadModel`, `prefetchModel`, `unloadModel`, `getModelBounds` | Manage model lifetime and determine placement bounds. |
| `setModelCpuGeometry`, `setModelSkinnedCpuGeometry`, `setEmissiveStrengthHonoured` | Choose CPU geometry retention and emissive import behavior. |
| `drawModel`, `drawModelRotated`, `drawModelTransform` | Render placed or rotated models. |
| `genMeshSplineRibbon`, `genMeshCube`, `genMeshHeightmap`, `createMesh`, `createMeshExplicit` | Generate trails, terrain and custom geometry at runtime. |
| `setModelFoliageWind`, `setFoliageShadowMotion` | Animate vegetation and its shadows. |
| `setCutoutEdgeFade`, `setCutoutEnvSpecular` | Control edge visibility and reflections on cutout cards. |
| `requestVirtualGeometry`, `enableVirtualGeometry`, `attachVirtualGeometry`, `drawModelVirtual` | Initialize geometry streaming and draw cooked models. |
| `setVirtualGeometryErrorPixels`, `setVirtualGeometryProxyError`, `virtualGeometryStat` | Tune mesh detail and monitor residency against a memory budget. |
| `drawCube`, `drawCubeWires`, `drawSphere`, `drawSphereWires`, `drawCylinder`, `drawPlane`, `drawGrid`, `drawRay` | Draw primitives, playfield grids, targeting lines and outlines. |
| `setDrawShadowCasting`, `setDrawLocalShadowCasting`, `setDrawDissolve` | Set shadows and fades per draw. |
| `loadShader`, `compileMaterial`, `compileMaterialFromFile`, `loadMaterial` | Load or compile custom surface shaders. |
| `compileRefractiveMaterial`, `compileTransparentMaterial`, `compileAdditiveMaterial`, `compileMaterialCutout` | Create glass, translucent, glowing and masked surfaces. |
| `drawMeshWithMaterial`, `drawModelWithMaterial` | Apply a material when drawing a mesh or model. |
| `beginMaterialFigure`, `endMaterialFigure` | Share a character pose across material draws. |
| `compileMaterialInstanced`, `createInstanceBuffer`, `createInstanceBufferLod`, `loadInstanceBuffer`, `loadInstanceBufferLod`, `getInstanceBufferCount`, `drawMeshWithMaterialInstanced`, `drawMeshWithMaterialInstancedRange`, `destroyInstanceBuffer` | Batch repeated objects and manage instance data. |
| `createPlanarReflection`, `setMaterialReflectionProbe`, `setMaterialProbeVisible` | Configure reflected surfaces and probe visibility. |
| `setMaterialCastsShadow` | Choose shadow casting per material. |
| `setMaterialReactive`, `setMaterialReactiveProfile`, `MATERIAL_REACTIVE_OFF`, `MATERIAL_REACTIVE_DEFAULT` | Keep TAA history under thin overlays that move with the surface below. |
| `setMaterialReactiveValue` | Mark opaque and cut-out materials (leaf cards) reactive for the platform upscaler. |
| `setMaterialMicroShadow`, `setMicroShadowDefault` | Let a material's AO map occlude direct light too (micro-shadows in mouths and cloth folds). |
| `loadModelAnimation`, `instantiateAnimation`, `updateModelAnimation` | Load clips and animate individual characters. |
| `setAmbientLight`, `setDirectionalLight`, `setProceduralSky`, `setSunDirection` | Light a level and update daylight. |
| `loadModelAsync`, `isModelReady`, `modelLoadProgress`, `setModelUploadBudget`, `setModelBuildBudget`, `setModelLoadPriority`, `setStreamingBudget`, `getStreamingResidentMb` | Stream models, display progress and limit work per frame. |
| `raiseModelTextures`, `modelTexturesReady`, `releaseModelTextures` | Manage model texture residency. |
| `setTextureBudget`, `TEXTURE_BUDGET_AUTO`, `getTextureMemory`, `TextureMemory` | Keep all textures within one budget and show what takes it. |
| `hintTextureView`, `texturesSettled` | Have a camera cut's textures in place before the cut. |
| `getTextureStreamingResidentMb`, `getTextureStreamingWholeMb` | Show what streamed textures hold and what streaming saves. |
| `stageModels`, `stageModelsSync`, `commitModel` | Prepare model batches with or without workers and commit them. |

### Math and collision

| Values | Why a game uses them |
| --- | --- |
| `Vec2`, `Vec3`, `Vec4`, `vec2`, `vec3`, `vec4` | Construct vectors. Core already had the three capitalized types. The math module now exports those same types alongside the constructors to avoid duplicate re-exports. |
| `vec2Add`, `vec2Sub`, `vec2Scale`, `vec3Add`, `vec3Sub`, `vec3Scale`, `vec4Add`, `vec4Scale` | Combine positions, velocities and offsets. |
| `vec2Length`, `vec2LengthSq`, `vec2Normalize`, `vec2Distance`, `vec3Length`, `vec3LengthSq`, `vec3Normalize`, `vec3Distance`, `vec4Length`, `vec4Normalize` | Measure ranges and derive unit vectors. |
| `vec2Dot`, `vec3Dot`, `vec3Cross` | Compute alignment and surface directions. |
| `vec2Lerp`, `vec3Lerp`, `lerp`, `clamp`, `remap` | Interpolate movement and map gameplay values to bounded ranges. |
| `randomFloat`, `randomInt` | Randomize spawns or rewards. |
| `easeInQuad`, `easeOutQuad`, `easeInOutQuad`, `easeInCubic`, `easeOutCubic`, `easeInOutCubic`, `easeInElastic`, `easeOutElastic`, `easeBounce` | Shape animation and menu transitions. |
| `mat4Identity`, `mat4Multiply`, `mat4Translate`, `mat4Scale`, `mat4RotateX`, `mat4RotateY`, `mat4RotateZ`, `mat4Invert` | Build, combine and invert transforms. |
| `mat4Perspective`, `mat4Ortho`, `mat4LookAt` | Set up camera projections and views. |
| `quatIdentity`, `quatFromEuler`, `quatToMat4`, `quatSlerp`, `quatNormalize`, `quatMultiply` | Represent, combine and interpolate rotations. |
| `rayIntersectsBox`, `rayIntersectsSphere`, `rayIntersectsTriangle`, `getRayCollisionBox`, `getRayCollisionMesh` | Test shots and picking rays against geometry. |
| `checkCollisionBoxes`, `checkCollisionSpheres` | Detect 3D overlaps. |
| `extractFrustumPlanes`, `isBoxInFrustum` | Cull objects outside the camera view. |

### Scene and physics

| Values | Why a game uses them |
| --- | --- |
| `createSceneNode`, `destroySceneNode`, `getSceneNodeCount` | Manage scene entity lifetime and population. |
| `setSceneNodeVisible`, `setSceneNodeRenderLayer`, `setSceneNodeGiOnly` | Select visible, overlay and indirect lighting geometry. |
| `setSceneNodeCastShadow`, `setSceneNodeLocalShadow`, `setSceneNodeReceiveShadow` | Control node participation in shadows. |
| `setSceneNodeParent`, `setSceneNodeTransform`, `getSceneNodeTransform`, `getSceneNodeBounds` | Attach, position and measure objects. |
| `updateSceneNodeGeometry`, `extrudePolygon`, `subtractBox` | Build or modify procedural level geometry at runtime. |
| `setSceneNodeColor`, `setSceneNodePbr`, `setSceneNodeMaterial`, `setSceneNodeTexture`, `setSceneNodeWaterMaterial` | Assign appearance and water shading to objects. |
| `setSceneNodeMaterialTextureHandles`, `setSceneNodeMaterialTextureTransform`, `setSceneNodeMaterialTextureStrengths` | Bind maps, set UV transforms and tune sampling. |
| `MATERIAL_TEXTURE_SLOT_BASE_COLOR`, `MATERIAL_TEXTURE_SLOT_NORMAL`, `MATERIAL_TEXTURE_SLOT_METALLIC_ROUGHNESS`, `MATERIAL_TEXTURE_SLOT_EMISSIVE`, `MATERIAL_TEXTURE_SLOT_OCCLUSION` | Identify which material texture to update. |
| `pickScene`, `pickSceneAll`, `projectToScreen` | Target objects under the cursor and place HUD markers. |
| `setSceneNodeUserData`, `getSceneNodeUserData` | Associate picked nodes with gameplay entity IDs. |
| `registerFrameCallback`, `unregisterFrameCallback` | Schedule and stop per-frame updates. |
| `addDirectionalLight`, `addPointLight`, `addSpotLight` | Illuminate the world and local objects. |
| `addShadowedPointLight`, `addShadowedSpotLight`, `addPointLightWithShadow`, `setLocalLightShadows` | Configure local lights that cast shadows. |
| `enableShadows`, `disableShadows` | Switch scene shadows with quality settings. |
| `attachModelToNode`, `attachVirtualModelToNode`, `setNodeAnimation` | Place and animate regular or streamed models. |
| `enablePostFx`, `disablePostFx`, `setPostFxSelected`, `setPostFxHovered`, `setOutlineColor`, `setOutlineThickness` | Highlight interactive targets or selected units during play. |
| `setGravity`, `setBodyCcd` | Configure world gravity and continuous collision detection. |
| `setLinearVelocity`, `setAngularVelocity`, `getLinearVelocity`, `getAngularVelocity` | Drive and read body motion. |
| `getBodyPosition`, `getBodyRotation` | Synchronize rendering to physics poses. |

### Types

| Types | Why a game uses them |
| --- | --- |
| `DrawCubeOpts`, `ProceduralSkyOptions` | Type primitive and sky settings. |
| `LineBreak` | Store text layout results. |
| `VirtualJoystick`, `VirtualButton` | Keep touch control state between frames. |
| `SceneNodeHandle`, `PickHit` | Store scene references and picking results. |
| `PbrMaterial`, `LayeredPbrMaterial` | Describe base and layered surfaces. |
| `ClearcoatMaterial`, `SpecularMaterial`, `SheenMaterial`, `AnisotropyMaterial`, `IridescenceMaterial` | Type the individual material layers. |

## Physics declarations with missing targets

The old root still named 32 Rapier exports after the Jolt migration.
The following aliases retain compatible call signatures and handle types
in both entry points. Their targets are in `src/physics/index.ts`.

| Game name | Jolt target | Use |
| --- | --- | --- |
| `applyImpulse` | `addImpulse` | Give a body an instantaneous change in momentum. |
| `applyTorqueImpulse` | `addAngularImpulse` | Give a body an angular impulse. |
| `applyForce` | `addForce` | Accelerate a body. |
| `applyTorque` | `addTorque` | Accelerate rotation. |
| `destroyRigidBody` | `destroyBody` | Release a body. |
| `setBodyGravityScale` | `setGravityFactor` | Scale gravity for a body. |
| `destroyJoint` | `destroyConstraint` | Remove a constraint. |
| `RigidBodyHandle` | `BodyHandle` | Type a body reference. |
| `JointHandle` | `ConstraintHandle` | Type a constraint reference. |

The remaining 23 declarations had no compatible export. They were removed from
the root so an unresolved target fails the contract in either entry point.
The current physics API is available through `@bloomengine/engine/physics`.

| Stale name | Why a direct alias would be incorrect |
| --- | --- |
| `createPhysicsWorld`, `setPhysicsTimestep`, `stepPhysics` | Jolt creates an explicit world handle and uses it when configuring and stepping the simulation. |
| `createRigidBody` | Body creation requires a world, a shape and a different configuration. |
| `BodyType` | Motion type numbers and kinematic modes changed. |
| `setBodyEnabled` | Waking or sleeping a body does not toggle its participation in physics. |
| `setKinematicTarget` | Moving a kinematic body now takes a transform and time step. |
| `lockRotations` | The old call defaulted all axes to locked. The new function requires all three flags. |
| `addBoxCollider`, `addSphereCollider`, `addCapsuleCollider`, `addCylinderCollider`, `ColliderHandle` | Jolt creates reusable shapes independently of bodies. A shape handle cannot identify an attached collider. |
| `setColliderProperties` | Surface and sensor controls now act on bodies. |
| `syncPhysicsTransforms`, `attachPhysicsBody` | The physics module has no scene-node attachment or synchronization binding. |
| `physicsRaycast`, `PhysicsRayHit` | The world and hit contract changed. A hit fraction replaces the old distance field. |
| `getCollisions`, `CollisionInfo` | The contact queue returns event records with a different shape. |
| `createFixedJoint`, `createRevoluteJoint`, `createPrismaticJoint` | Constraint factories take a different anchor structure and axis or limit arguments. |

## Intentional root-only exports

| Value | Reason |
| --- | --- |
| `setJointTest` | Manual joint rotation for testing the skinning pipeline. |
| `dumpShadowMap` | Writes a shadow depth PNG for renderer debugging. |

## Verification

Run `node tools/check-core-exports.js` or `./scripts/ci-check.sh --quick --component contracts`.
The guard checks values and types independently because a game may both construct
a vector and use its name in an annotation. It allows additions exclusive to core.

| Source tree | Missing values | Missing types | Unresolved re-exports | Exit |
| --- | ---: | ---: | ---: | ---: |
| Local main at `6fdcb0f9` | 275 | 13 | 32 | 1 |
| origin/main at `896c7c61` | 310 | 14 | 32 | 1 |
| Branch at `eaee2953` | 304 | 14 | 32 | 1 |
| Updated branch | 0 | 0 | 0 | 0 |

Counts exclude the two deliberate exceptions. The six additional values on
origin/main were the original impostor functions. Local main predates the
field control at the root.

```text
Core exports OK: 505 root names, 2 intentional root-only exceptions.
```
