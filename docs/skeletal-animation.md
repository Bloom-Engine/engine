# Skeletal Animation in Bloom Engine

Bloom Engine supports GPU-accelerated skeletal animation via glTF/GLB models with embedded skin and animation data. This document covers the full pipeline from Blender export to runtime rendering.

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [GPU Skinning Pipeline](#gpu-skinning-pipeline)
- [TypeScript API](#typescript-api)
- [Blender Export Pipeline](#blender-export-pipeline)
- [Common Pitfalls](#common-pitfalls)
- [Centre-of-rotation skinning](#centre-of-rotation-skinning)
- [Distance levels for skinned figures](#distance-levels-for-skinned-figures)
- [Morph targets](#morph-targets)
- [Key Engine Files](#key-engine-files)
- [Debugging](#debugging)

---

## Architecture Overview

The animation system is split into three layers:

1. **Asset loading** (`models.rs`) -- parses glTF/GLB files, extracts skeleton hierarchy, inverse bind matrices, animation channels (translation/rotation/scale keyframes per joint), and skin data (JOINTS_0 + WEIGHTS_0 vertex attributes). Since EN-055, the parsed clip data (`SkeletonData`, animations, rest rotations) is immutable and `Arc`-shared: `instantiateAnimation(src)` creates a new instance with a fresh mixer and joint state without re-parsing the GLB.

2. **Animation update** (`models.rs` + `anim_mixer.rs`) -- each frame, the per-instance `AnimMixer` (EN-028) advances clip time, crossfades between clips, applies masked additive layers and optional root motion, samples keyframes, walks the joint hierarchy to compute world transforms, and multiplies by inverse bind matrices to produce final joint matrices. These are stored in a pending buffer. (The older raw-`time` sampling path still exists for direct `updateModelAnimation` calls.)

3. **GPU skinning** (`renderer/`) -- the WGSL vertex shader (`renderer/shaders/core.rs`) applies 4-bone linear blend skinning using joint matrices from a 1024-entry uniform buffer, flushed to the GPU in `end_frame()`. A second `joints_prev` buffer at `@group(3) @binding(1)` feeds motion vectors (EN-022).

```
Game Loop                Engine                          GPU
─────────              ─────────                      ──────
updateModelAnimation → sample keyframes
                       walk hierarchy
                       joint_matrices = world * IBM
                       set pending_joint_matrices ──→ flush to uniform buffer
drawModel           → push skinned vertices        ──→ vertex shader applies
                                                       4-bone blend skinning
endDrawing          → end_frame()                  ──→ render pass executes
```

---

## GPU Skinning Pipeline

### Vertex Layout

Every 3D vertex in Bloom includes joint/weight data, whether skinned or not:

```rust
// native/shared/src/renderer/types.rs
#[repr(C)]
pub struct Vertex3D {
    pub position: [f32; 3],   // @location(0) — bind-pose position
    pub normal:   [f32; 3],   // @location(1)
    pub color:    [f32; 4],   // @location(2) — vertex color or material base color
    pub uv:       [f32; 2],   // @location(3) — texture coordinates
    pub joints:   [f32; 4],   // @location(4) — bone indices (as floats)
    pub weights:  [f32; 4],   // @location(5) — bone weights (sum to 1.0)
    pub tangent:  [f32; 4],   // @location(6) — xyz tangent + w handedness
}
// Total stride: 96 bytes per vertex
```

For unskinned geometry, `joints` and `weights` are all zeros. The shader checks `total_weight > 0.01` to decide whether to apply skinning.

### Joint Uniform Buffer

Joint matrices are stored in a uniform buffer at **bind group 3, binding 0**:

```wgsl
struct JointMatrices {
    matrices: array<mat4x4<f32>, 1024>,
};
@group(3) @binding(0) var<uniform> joints: JointMatrices;
```

The buffer is 65536 bytes (1024 matrices x 64 bytes each). Initialized to identity matrices at startup. Updated via `queue.write_buffer()` in `flush_joint_matrices()` during `end_frame()`, right before the render pass. Two additions since this doc was first written: a `joints_prev` uniform at `@group(3) @binding(1)` holds last frame's matrices for motion vectors (EN-022), and the material-system pipeline binds the same joint UBO in its per-draw group at binding 1 (`renderer/material_pipeline.rs`).

### WGSL Vertex Shader (Skinning)

The 3D vertex shader performs 4-bone linear blend skinning:

```wgsl
@vertex
fn vs_main_3d(in: VertexInput3D) -> VertexOutput3D {
    let total_weight = in.weights.x + in.weights.y + in.weights.z + in.weights.w;
    var pos = vec4<f32>(in.position, 1.0);
    var norm = vec4<f32>(in.normal, 0.0);
    if (total_weight > 0.01) {
        // GPU skinning: joint matrices already include model scale
        let j0 = u32(in.joints.x); let j1 = u32(in.joints.y);
        let j2 = u32(in.joints.z); let j3 = u32(in.joints.w);
        let skinned_pos = joints.matrices[j0] * pos * in.weights.x
                        + joints.matrices[j1] * pos * in.weights.y
                        + joints.matrices[j2] * pos * in.weights.z
                        + joints.matrices[j3] * pos * in.weights.w;
        let skinned_norm = joints.matrices[j0] * norm * in.weights.x
                         + joints.matrices[j1] * norm * in.weights.y
                         + joints.matrices[j2] * norm * in.weights.z
                         + joints.matrices[j3] * norm * in.weights.w;
        pos = skinned_pos;
        norm = skinned_norm;
    }
    out.clip_position = u.mvp * pos;
    // ...
}
```

Key details:
- Joint indices are stored as floats and cast to `u32` in the shader.
- Skinned vertices pass through bind-pose positions; scale/position are baked into the joint matrices by `set_joint_matrices_scaled()`.
- Unskinned vertices have CPU-side position + scale applied in `draw_model_mesh_tinted()`.
- Normals are also skinned for correct lighting on deformed meshes.

### Bind Group Layout

The 3D pipeline uses four bind groups:

| Group | Purpose | Contents |
|-------|---------|----------|
| 0 | Transform | MVP matrix (4x4 uniform) |
| 1 | Lighting | Ambient + directional light uniforms |
| 2 | Texture | 2D texture + sampler |
| 3 | Joints | 1024 x mat4x4 uniform buffer (+ `joints_prev` at binding 1, the morph arena texture at binding 2) |

### Flush Timing

Joint matrices are written to the GPU in `end_frame()` via `flush_joint_matrices()`. This happens **before** the render pass begins, ensuring all skinned draw calls in the frame see the same joint state. The flow is:

1. Game calls `updateModelAnimation()` -- computes joint matrices, stores in `pending_joint_matrices`
2. Game calls `drawModel()` -- queues skinned vertices (bind-pose positions)
3. Game calls `endDrawing()` -> `end_frame()` -> `flush_joint_matrices()` -- writes to GPU
4. Render pass executes -- shader reads joint buffer and skins vertices

---

## TypeScript API

### Loading

```typescript
import { loadModel, loadModelAnimation, drawModel, updateModelAnimation } from "@bloomengine/engine";

// Load the mesh (vertices with skin data: JOINTS_0 + WEIGHTS_0)
const model = loadModel("assets/models/character.glb");

// Load the skeleton + animation channels (can be the same GLB file)
const animHandle = loadModelAnimation("assets/models/character.glb");
```

`loadModel(path)` returns a `Model` object with a numeric `handle`. Loads GLB/glTF files, extracting mesh geometry including joint indices and weights from `JOINTS_0` and `WEIGHTS_0` vertex attributes.

`loadModelAnimation(path)` returns a numeric handle. Parses the glTF skin (skeleton hierarchy + inverse bind matrices) and all animation clips (translation/rotation/scale keyframes per joint).

### Instancing (EN-055)

Crowds should parse each GLB **once** and instantiate per entity:

```typescript
const src = loadModelAnimation("assets/models/enemy.glb");   // one parse
const anim1 = instantiateAnimation(src);   // Arc-shared clips, fresh mixer
const anim2 = instantiateAnimation(src);   // each instance animates freely
```

`instantiateAnimation(src)` shares the immutable parsed data (skeleton, clips, rest rotations) and gives the new handle its own mixer, joint matrices, and mask cache. The shooter's boot went from ~30 re-parses of seven GLBs to seven parses.

### Updating — mixer API (preferred)

The per-instance `AnimMixer` (EN-028, `native/shared/src/anim_mixer.rs`) owns clip time, crossfades, masked layers, and opt-in root motion:

```typescript
animPlay(anim, moving ? CLIP_WALK : CLIP_IDLE, 0.15); // crossfade; idempotent per frame
const spine = findJoint(anim, "Spine");               // joint index — once, at load
animSetLayer(anim, attacking ? CLIP_ATTACK : -1, 1.0, spine); // masked layer (-1 = off)
animSetRootMotion(anim, true);                        // opt in (off by default)
animUpdate(anim, dt, scale, px, py, pz, yawRadians);  // one call per model per frame
if (animFinished(anim)) { /* non-looping clip ended */ }
const dx = animRootDelta(anim, 0);                    // root-motion delta, axis 0/1/2
```

Because `animPlay` of the clip already playing is a no-op, playing it *again* and starting part way in are separate calls:

```typescript
animRestart(anim, 0.1);            // the current clip again from 0, crossfading from where it is (0 = cut)
animPlay(anim, CLIP_LIFT, 0.15);   // a clip from part way in: play it, then set its clock
animSeek(anim, 1.3);               // seconds; animSeekPhase (0..1) and animSeekLayer (the masked layer) too
```

A seek wraps on a loop and clamps on a one-shot (which then counts as finished at its end); a crossfade in flight carries on, and root motion does not count the jump. A one-shot that has finished holds its last frame.

See `src/models/index.ts` for the full surface (`animPlay`, `animRestart`, `animSeek`, `animSetLayer`, `animSetRootMotion`, `animUpdate`, `animFinished`, `animClipDuration`, `animRootDelta`).

On top of the mixer sits a small procedural rig (EN-064), set per instance and applied by `animUpdate` after the masked layer. Positions and axes are model space, like `jointWorld`:

```typescript
animSetBlend(anim, 0, CLIP_STRAFE_R, 0.4);                 // 40% strafe mixed into the base clip, phase-locked
animSetJointRotation(anim, 0, spine, 0, 0, 1, pitch / 3);  // aim offset, one slot per spine joint
animSetIK(anim, 0, leftHand, gx, gy, gz, 1.0, true);       // off hand onto the foregrip
animSetIKPole(anim, 0, ex, ey, ez);                        // elbow leans toward this point
const phase = animPhase(anim);                             // 0..1 through the base clip
```

### Updating — raw-time API (legacy, still supported)

```typescript
// In your game loop:
const time = getTime();  // seconds since start
updateModelAnimation(animHandle, 0, time, 1.0, playerX, playerY, playerZ, rotY);
```

`updateModelAnimation(handle, animIndex, time, scale, px, py, pz, rotY)`:
- `handle` -- animation handle from `loadModelAnimation()`
- `animIndex` -- which animation clip to play (0-based, order matches GLB)
- `time` -- current time in seconds (automatically wraps via modulo with clip duration)
- `scale` -- model scale (baked into joint matrices for correct skinned positioning)
- `px, py, pz` -- world position (baked into joint matrices)
- `rotY` -- yaw in **radians** (baked into joint matrices; note `drawModelRotated` takes degrees — these two differ deliberately, see the FFI comment in `ffi_core/models.rs`)

This function samples all animation channels at the given time, walks the skeleton hierarchy, and produces final joint matrices that include scale, position, and yaw. The matrices are staged for GPU upload.

### Rendering

```typescript
drawModel(model, { x: playerX, y: playerY, z: playerZ }, 1.0, WHITE);
```

`drawModel(model, position, scale, tint)` renders the model. For skinned meshes, the position and scale parameters are still passed but the actual transform comes from the joint matrices set by `updateModelAnimation()`. The `scale` parameter should match what was passed to `updateModelAnimation()`.

### Complete Example

```typescript
import { initWindow, windowShouldClose, beginDrawing, endDrawing,
         clearBackground, loadModel, loadModelAnimation,
         updateModelAnimation, drawModel, getTime, Colors } from "@bloomengine/engine";

initWindow(800, 600, "Animation Demo");

const character = loadModel("assets/models/character.glb");
const anim = loadModelAnimation("assets/models/character.glb");

while (!windowShouldClose()) {
    const t = getTime();
    updateModelAnimation(anim, 0, t, 1.0, 0.0, 0.0, 0.0, 0.0);

    beginDrawing();
    clearBackground(Colors.SKYBLUE);
    drawModel(character, { x: 0, y: 0, z: 0 }, 1.0, Colors.WHITE);
    endDrawing();
}
```

---

## Blender Export Pipeline

Getting animated characters from Mixamo into Bloom requires a specific export workflow. The steps below were discovered through extensive trial and error -- each one addresses a specific failure mode.

### Prerequisites

- Blender 3.6+ (glTF exporter with NLA support)
- Mixamo character + animation FBX files from the **same character pack**
- The reusable export script: `scripts/export_mixamo_glb.py`

### Manual Workflow

#### Step 1: Import Character FBX

```
File > Import > FBX > select character FBX from Mixamo
```

This gives you an armature + skinned mesh.

#### Step 2: Import Animation FBX

```
File > Import > FBX > select animation FBX (e.g., "standing run forward.fbx")
```

This creates a second armature with the animation baked as an action.

**Why same pack?** Two different Mixamo character packs have incompatible armature rest orientations. The bone hierarchy names may match, but rest-pose quaternions differ, causing joints to twist when retargeted.

#### Step 3: Transfer Animation to Character Armature

1. Find the animation action in the new armature's action list
2. Delete the imported armature (keep the action)
3. Select the character armature
4. In the Action Editor, assign the animation action to the character armature

```python
# Equivalent Blender Python:
arm_obj.animation_data_create()
arm_obj.animation_data.action = run_action
```

#### Step 4: Push Action to NLA Track

Blender's glTF exporter only exports animations that are on NLA tracks (when using `NLA_TRACKS` mode). Simply having an active action is not enough.

```python
track = arm_obj.animation_data.nla_tracks.new()
track.name = "Run"
strip = track.strips.new("Run", int(action.frame_range[0]), action)
arm_obj.animation_data.action = None  # Clear active action
```

#### Step 5: Decimate Mesh (Mobile)

For mobile targets, reduce vertex count to ~2000:

```python
mod = mesh_obj.modifiers.new(name="Dec", type='DECIMATE')
mod.ratio = 2000.0 / len(mesh_obj.data.vertices)
bpy.ops.object.modifier_apply(modifier="Dec")
```

#### Step 6: Apply Armature Scale (CRITICAL)

Mixamo FBX imports often have a 0.01 or 100x scale on the armature. This must be applied (baked into the transform) **before** export:

```python
bpy.ops.object.select_all(action='SELECT')
bpy.context.view_layer.objects.active = arm_obj
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
```

**Why?** If the armature has a non-identity scale, vertex positions are in one coordinate space (meters) while bone transforms are in another (centimeters). Applying the scale unifies them.

**Warning:** If you bake animation keyframes and THEN apply scale, the baked keyframes become invalid. Apply scale first, or don't bake.

#### Step 7: Clean Up

Remove any extra objects (lights, cameras, extra meshes):

```python
for obj in list(bpy.data.objects):
    if obj not in (mesh_obj, arm_obj):
        bpy.data.objects.remove(obj, do_unlink=True)
```

#### Step 8: Export GLB with CRITICAL Settings

```python
bpy.ops.export_scene.gltf(
    filepath="output.glb",
    export_format='GLB',
    export_animations=True,
    export_skins=True,
    export_apply=False,                              # Do NOT apply modifiers
    export_texcoords=True,
    export_normals=True,
    export_image_format='JPEG',
    export_animation_mode='NLA_TRACKS',              # REQUIRED: export from NLA
    export_optimize_animation_size=False,             # CRITICAL: without this, only 2-3 keyframes survive!
    export_force_sampling=True,                       # REQUIRED: sample all frames
    export_optimize_animation_keep_anim_armature=True # REQUIRED: keep armature animations
)
```

**The most important setting is `export_optimize_animation_size=False`.** Blender's "optimize animation size" feature aggressively strips keyframes that it considers redundant. For character animation, this reduces a 30-frame walk cycle to 2-3 keyframes, producing a static T-pose or barely-twitching character. This took days to diagnose.

### Automated Script

Use the provided export script for repeatable results:

```bash
blender --background --python scripts/export_mixamo_glb.py -- \
    character.fbx walk.fbx run.fbx idle.fbx \
    -o assets/models/character.glb \
    --max-verts 2000
```

See `scripts/export_mixamo_glb.py` for full documentation.

---

## Common Pitfalls

### Blender Export Issues

| Problem | Cause | Solution |
|---------|-------|----------|
| Character stuck in T-pose | Keyframes stripped by optimizer | Set `export_optimize_animation_size=False` |
| Only 2-3 keyframes in GLB | Same as above | Same as above |
| Joints twist/distort | Animation from different Mixamo pack | Use character + animations from same pack |
| Animation not in GLB | Action not on NLA track | Push action to NLA track before export |
| Mesh explodes at runtime | Armature scale not applied | `bpy.ops.object.transform_apply()` before export |
| Baked animation broken after scale apply | Scale applied after baking | Apply scale BEFORE baking, or don't bake |

### Runtime Issues

| Problem | Cause | Solution |
|---------|-------|----------|
| Character slides across ground | Root joint has translation keys | Root translation is locked to rest pose by default (see `root_translation_at` in `models.rs`); enable it deliberately with `animSetRootMotion(handle, true)` and consume `animRootDelta` |
| Character renders at wrong position | Scale mismatch between `updateModelAnimation` and `drawModel` | Use same scale value in both calls |
| Character invisible / at origin | `loadModelAnimation` failed (returned 0) | Check file path; on iOS check `resolve_path()` |
| Perry crash on animation call | NaN-boxed pointer from failed load used as handle | Check return value of `loadModelAnimation()` before using |
| Lighting wrong on deformed mesh | Normals not skinned | Bloom skins normals in the vertex shader (already handled) |

### Scale Conventions

- **Mixamo FBX**: Characters are in centimeters (1 unit = 1cm). Blender's FBX importer converts to meters, adding a 0.01 armature scale.
- **Bloom Engine**: Expects meter-scale models. Use `scale: 1.0` for properly exported models.
- **Inverse Bind Matrices**: May contain 100x scale from Blender's cm-to-m conversion. The engine detects this and compensates (see `skin_vertex_scale` in `load_gltf_with_textures`).

---

## Centre-of-rotation skinning

Set `skins[i].extras.bloomCenterOfRotation` to the boolean `true` in glTF to opt in a skin.
Omit the flag or set it to `false` to keep ordinary linear blend skinning.

Bloom selects detail once per figure (one placement of a model) each frame.
Two figures using the same model can use different skinning methods.

If any node supplies `extras.skin_lod`, the figure's selected level applies to
every opted-in mesh. By default CoR runs only at level 0. Set
`skins[i].extras.bloomCenterOfRotationLevels` to a positive integer N for the
N finest levels. For example, 2 selects levels 0 and 1. Invalid counts default
to 1. Skipping uploads does not renumber levels.

When clothes change level, a shared body switches skinning as soon as the new
level is selected. It draws once and keeps its centres for the return trip.
During the fade the outgoing clothes retain their old method and the incoming
clothes use the new one. Shadows use the same method as their raster draw and
switch replacement geometry halfway through the fade.

Without `skin_lod`, CoR starts at **117 pixels per metre** or higher, rounded
from the 8 metre threshold in the example below. Change the renderer default
with `setSkinCorMinPixelsPerMetre(value)` or override it in the file with
`skins[i].extras.bloomCenterOfRotationMinPixelsPerMetre`. If several flagged
skins specify a threshold, the highest explicit value applies to the figure.
Zero keeps CoR at every distance. Negative or non-finite settings reset the
default, and invalid file values are ignored. Bloom uses the same camera
projection, split views and bias as skin levels. It switches to LBS below 90%
of the threshold and back to CoR above 110%, holding each change for half a
second. There is no geometry fade. Level counts and forced levels have no
effect on this threshold.

To check which figures load with CoR, run with `BLOOM_QUALITY_LOG=1` (or
`BLOOM_MEM_STATS=1`). Each model with a flagged skin logs one line: how many of
its skins are flagged, how many primitives received centres, the finest level
count and the threshold, for example
`[bloom] centre-of-rotation skinning: figure.glb: 1 of 2 skins, 1 primitives with centres, finest 1 level(s), from 90 px/m`.

Rays keep the finest uploaded geometry but use the figure's current skinning
method, even during a fade. Coarser replacements outside the CoR levels and
`_ray_proxy` primitives always use LBS. The cooker and loader skip their
centres, and the renderer allocates no centre buffer for them.

```sh
bloom-cook cor character.glb character-cor.glb
```

Add `--all-skins` to set the flag on every skin. The cooker writes
`_BLOOM_COR_CENTER` on each selected skinned primitive, one bind-space
`VEC3` of 32-bit floats per source vertex. It computes centres across material
boundaries within each selected mesh.
The cooker accepts an embedded first buffer and additional inline data URIs.
It rejects external buffers and non-regular output paths.
For multi-joint vertices with negligible similarity, the cooker lists their indices
in the accessor's `extras.bloomCorLinear` so import can restore the linear fallback.

The solver processes at most 65,536 triangles per batch. A joint pair references
a triangle and two weight slots with one 32-bit index. For dense pairs it groups
triangle weights into cells of width 1/128 and integrates a sixth-order Taylor
polynomial of the Gaussian using each cell’s moments. The relative kernel error
is below 0.000086, giving a centre error below 0.000087 times the mesh diameter
before floating-point rounding. The solver recomputes ambiguous fallback decisions
exactly. See `models_cor/dense.rs` for the bound.

Native import reads the attribute or computes and caches missing or invalid centres.
Native and WebGPU evaluate the same CoR function in each supported shader.
watchOS continues to use linear blend skinning (LBS). Each opted-in mesh
stores a read-only 16-byte centre and fallback marker per vertex on the GPU.
Only figures drawing with CoR need rotations and scales alongside their
current and previous joint matrices. Ordinary meshes keep their LBS pipelines.

Morph targets move the bind-space vertex and leave its centre fixed. The shader
blends the transformed centres linearly, then adds the rotated vertex offset
scaled by the common joint scale. It aligns the quaternions to the joint with
the greatest weight, breaking ties by lowest joint index. The same rotation turns normals and tangents
and preserves tangent handedness. Motion vectors use the previous morph and
pose for the previous position.

A solver fallback marker, reflection, shear, non-uniform scale or incompatible
joint scales selects LBS for that vertex. Scale and orthogonality checks use a
relative tolerance of 0.0001. Current and previous poses qualify independently.
Uniform placement scales such as 0.01 are supported.

Raster, shadows and the ray skin dispatch evaluate the pose inline.
`drawModelWithMaterial` shares one pose across its per-mesh calls for a CoR figure. For a
multi-material figure, wrap the draws in `beginMaterialFigure(model)` and
`endMaterialFigure(model)`. The first skinned `drawModel` or weighted material
draw that reaches `world_position_from_skinned` takes the pose for the entire
scope, including instanced draws and world tiles. All instances in a batch
share the same pose and detail selection. The first weighted draw supplies
the figure position. Material calls without a position use the origin.

The renderer discards ordinary shader source after compilation. For CoR draws,
a material compiled before the first opted-in mesh reaches the renderer gets
posed positions from a compute pass and an identity joint palette. Pass
`vertex.position` directly to the helper in these materials. Compile after
caching an opted-in mesh for inline skinning if the shader edits the bind
position before calling the helper or reads joint matrices itself.

Culling includes transformed joint centre boxes expanded by the
largest scaled vertex offset and morph displacement, plus the linear and rigid bounds.

## Distance levels for skinned figures

Put `extras.skin_lod` on a node in the active glTF scene. List the coarser levels in order, starting at level 1. Place each level mesh on its own scene node with the same skin as the figure.

```json
{
  "extras": {
    "skin_lod": [
      { "mesh": 2, "from_m": 8, "picture_px": 1080, "vfov_deg": 60, "triangles": 9000, "replaces": [[0, 1], [1, 0]] },
      { "mesh": 3, "from_m": 16, "picture_px": 1080, "vfov_deg": 60, "triangles": 3000, "replaces": [[0, 1], [1, 0]] }
    ]
  }
}
```

Level 0 contains the original placements except meshes 2 and 3. At level 1, mesh 2 replaces every placement of primitive 1 of mesh 0 and primitive 0 of mesh 1. At level 2, mesh 3 replaces the same primitives. All other placements stay visible. Mesh and primitive indices are zero-based. Bloom takes the union of the node's `replaces` lists. Omit them to replace all primitives whose material carries `extras.cloth`. The triangle count is informative.

Every level mesh must contribute drawable triangles. Explicit replacement pairs must refer to drawable base primitives. A level mesh can itself use a cloth material.

The example targets 8 and 16 metres at a picture height of 1080 pixels and a vertical field of view of 60 degrees. Bloom compares pixels per metre at the figure's draw position with each threshold, `picture_px / (2 * from_m * tan(vfov_deg * π / 360))`. These thresholds must strictly decrease in file order. If several nodes supply levels for one figure, use the same thresholds on each.

Bloom switches to coarser geometry below 90% of a threshold and finer geometry above 110%, then holds the choice for half a second from the start of the switch. During the first 0.25 seconds, the two levels draw complementary pixel patterns. Shared placements draw once. Shadows switch from the old level to the new one at 0.125 seconds, without dithering.

Figures that share both model and animation handles keep separate histories by draw order. Draw them in the same relative order each frame, even as they move.

Set split cameras before drawing the figures. All views share the detail required by the highest pixels per metre across the recording camera and active split cameras.

| TypeScript control | Default | Effect |
| --- | --- | --- |
| `setSkinCorMinPixelsPerMetre(value)` | 117 | Sets the default CoR threshold for figures without skin levels. |
| `setSkinLodBias(value)` | 1 | Multiplies pixels per metre. Values below 1 switch sooner. |
| `setSkinLodForce(level)` | -1 | Pins the camera and shadows to the nearest uploaded level immediately. Use -1 to resume automatic selection at the current distance. Neither change fades. |
| `setSkinLodFirst(level)` | 0 | Skips finer placements when a model first enters the renderer cache. Call before the first draw. Existing caches and figures without levels are unaffected. |

Rays use the finest uploaded geometry and ignore both fades. Their skinning follows the selected detail. Culling always uses the level 0 bounds, so keep the coarser silhouette inside them. CPU model data retains all levels. The renderer allocates geometry buffers and ray-scene copies only for the uploaded placements.

### Dissolving a figure

Call `setDrawDissolve(d)` before `drawModel` or `drawModelRotated` to dissolve a skinned figure, including one without detail levels. The setting persists until you change it or the next frame starts at zero (solid). Bloom clamps finite values to [-1, 1] and rounds to the nearest 1/32. Non-finite values become zero.

To cross-fade two skinned models, decrease `d` from 1 to 0. Round once before constructing the pair so each shared pixel is drawn exactly once. Rounding the two values separately can leave gaps at halfway points such as `31 / 64`.

```ts
const q = Math.round(d * 32) / 32;
setDrawDissolve(q);
drawModel(incoming, position, scale, tint);
setDrawDissolve(q - 1);
drawModel(outgoing, position, scale, tint);
setDrawDissolve(0);
```

For skinned draws, `Uniforms3D.fade.x` holds the automatic level cross-fade and `fade.y` holds the game's signed dissolve. Both use the same noise sample at each pixel. Either can discard the pixel, so the two levels cover each surviving pixel exactly once. Sun cascades and lamp shadow cubes keep the selected level's full shadow while `abs(fade.y) < 1` and drop it at either endpoint, -1 or 1.

Static draws, including `drawModelTransform`, carry the same setting in `misc.x`. Only paths that run the dissolve test discard pixels. On the usual desktop path, a solid opaque depth prepass can leave a static mesh fully visible even at -1 or 1. Static shadows stay whole at every value.

## Morph targets

Skinned models can carry glTF morph targets (blend shapes); their weights belong to the
animation instance and are drawn with its pose. `modelMorphIndex(model, "jawOpen")` once at
load, `animSetMorphWeight(anim, index, w)` before `animUpdate`; glTF `weights` channels in the
clips are blended by the mixer like joints, and the game's weights add on top. Joint rotation
slots (`animSetJointRotation`) are 0..31 since the same change (24 before). The whole design,
the data layout, motion vectors and costs: [`morph-targets.md`](morph-targets.md).

---

## Key Engine Files

### Rust (native layer)

- **`native/shared/src/models.rs`** -- Core animation system:
  - `ModelAnimation`, `SkeletonData` (Arc-shared since EN-055), `JointData`, `AnimationChannel`, `AnimationData` structs
  - `load_gltf_animation()` -- parses GLB skin + animation data
  - `instantiate_animation()` -- EN-055: Arc-shares parsed clips, fresh per-instance mixer/joint state
  - `update_model_animation()` -- delegates clip time to the mixer, walks hierarchy, computes joint matrices
  - `load_gltf_with_textures()` -- loads skinned mesh with JOINTS_0/WEIGHTS_0
  - Matrix/quaternion math: `mat4_from_trs`, `quat_slerp`, `mat4_mul`, `compute_joint_transforms`

- **`native/shared/src/anim_mixer.rs`** -- `AnimMixer` (EN-028): crossfades, masked additive layers, opt-in root motion, per-instance clip time.

- **`native/shared/src/renderer/`** -- GPU skinning (the old single `renderer.rs` was split into this module):
  - `types.rs` -- `Vertex3D` struct with `joints`, `weights`, `tangent` fields
  - `shaders/core.rs` -- WGSL with `JointMatrices` uniform (1024 entries) + `joints_prev` for motion vectors, 4-bone blend skinning
  - `mod.rs` -- `joint_buffer` + `joint_bind_group` at bind group 3; `set_joint_matrices()`, `set_joint_matrices_scaled()`, `flush_joint_matrices()`; `draw_model_mesh_tinted()` for skinned vs unskinned positioning

- **`native/shared/src/ffi_core/models.rs`** -- FFI functions, generated once for every platform by the `define_core_ffi!` macro (each platform crate just invokes the macro in its `lib.rs`; web hand-writes `#[wasm_bindgen]` wrappers):
  - `bloom_load_model()` -- loads GLB mesh
  - `bloom_load_model_animation()` -- loads GLB skeleton + animations
  - `bloom_instantiate_animation()` -- EN-055 instancing
  - `bloom_update_model_animation()` -- updates joint matrices from animation
  - `bloom_anim_*` -- the mixer surface (play/layer/root-motion/update/…)
  - `bloom_draw_model()` -- renders model (skinned or static)
  - `bloom_set_joint_test()` -- debug: manually set a single joint rotation

### TypeScript (API surface)

- **`src/models/index.ts`** -- Public API:
  - `loadModel(path)` -- returns `Model` with handle
  - `loadModelAnimation(path)` -- returns numeric animation handle
  - `instantiateAnimation(src)` -- EN-055: cheap per-entity instance of a parsed animation
  - `animPlay` / `animRestart` / `animSeek` / `animSetLayer` / `animSetRootMotion` / `animUpdate` / `animFinished` / `animClipDuration` / `animRootDelta` -- the mixer API (EN-028)
  - `updateModelAnimation(handle, animIndex, time, scale, px, py, pz, rotY)` -- legacy raw-time update
  - `drawModel(model, position, scale, tint)` -- renders
  - `findJoint(handle, name)` / `jointWorld(handle, joint)` -- joint queries (EN-033)
  - `setJointTest(joint, angle)` -- debug function

### Blender Scripts

- **`scripts/export_mixamo_glb.py`** -- Automated Mixamo-to-GLB export pipeline

---

## Debugging

### Debug Logging

In debug builds (`#[cfg(debug_assertions)]`), the engine prints detailed animation info to stderr:

```
[anim] Skeleton: 65 joints, 1 roots
[anim]   joint 0: 'mixamorig:Hips' children=[1, 2, 3]
[anim] Animation 'Run': 195 channels mapped, 0 skipped, duration=0.83s, avg 25/ch keyframes
[anim] joints=65, t=0.000, anim_index=0
[anim] Joint0 local: t=[0.00,96.47,0.00] r=[0.0000,0.0000,0.0000,1.0000]
[anim] Joint0 final diag=[1.0000,1.0000,1.0000] trans=[0.0000,0.0000,0.0000]
```

Things to check:
- **"channels mapped"** should be > 0 (otherwise animation data isn't being applied)
- **"avg N/ch keyframes"** should be 20+ for a typical animation (if it's 2-3, the export optimizer stripped keyframes)
- **Joint0 final diag** should be near 1.0 for a properly scaled model

### Manual Joint Testing

Use `setJointTest(jointIndex, angle)` to manually rotate a single joint, useful for verifying the skinning pipeline works before adding animation data:

```typescript
setJointTest(0, Math.sin(getTime()) * 0.8);  // wobble the root joint
```

### Verifying GLB Contents

Use `gltf-validator` or inspect the GLB in a viewer:

```bash
# Check animation keyframe counts
npx gltf-validator character.glb

# Visual inspection
# Open in https://gltf-viewer.donmccurdy.com/ or Blender
```

If the validator shows only 2-3 keyframes per channel, the Blender export optimizer stripped them -- re-export with `export_optimize_animation_size=False`.
