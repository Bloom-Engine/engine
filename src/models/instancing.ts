// Instance buffers from files, and instanced material draws culled per instance (#767; re-exported
// by ../index). Engine side: native/shared/src/renderer/material_instancing/file.rs, instance_cull.rs.

import { Model } from '../core/types';

declare function bloom_load_instance_buffer(path: number, start: number, end: number, minFraction: number, band: number, minDensity: number): number;
declare function bloom_instance_buffer_count(handle: number): number;
declare function bloom_submit_material_draw_instanced_at(material: number, meshHandle: number, meshIdx: number, instanceBuffer: number, instanceCount: number, originX: number, originY: number, originZ: number, margin: number): void;
declare function bloom_submit_material_draw_instanced_range(material: number, meshHandle: number, meshIdx: number, instanceBuffer: number, instanceCount: number, near: number, far: number, originX: number, originY: number, originZ: number, margin: number): void;

/// Make an instance buffer of a file, without a call per number. The file is `BINS`, a u32
/// version (1), a u32 count, then nine f32 an instance: x, y, z, rotation about Y, scale, tint
/// r g b a (the layout of `createInstanceBuffer`), all little-endian; the same file the world
/// streamer's `addTileInstances` takes. The path is resolved as any asset's, and on the web the
/// file is fetched with the game's other assets. The handle works wherever one from
/// `createInstanceBuffer` does; `getInstanceBufferCount` has the count a draw needs, and
/// `destroyInstanceBuffer` releases it. Returns 0, and logs the file and the reason, when it is
/// missing, cut short, not an instance file, empty, or too large for the device, or when a number
/// in it is not finite. The file is read at once: call it while loading, not in the middle of play.
export function loadInstanceBuffer(path: string): number {
  return bloom_load_instance_buffer(path as any, 0, 0, 1, 0, 0);
}

/// `loadInstanceBuffer` with the distance thinning of `createInstanceBufferLod`, which says what
/// the five numbers mean and what the material has to do.
export function loadInstanceBufferLod(
  path: string,
  start: number, end: number, minFraction: number, band: number, minDensity: number,
): number {
  return bloom_load_instance_buffer(path as any, start, end, minFraction, band, minDensity);
}

/// How many instances a buffer holds, for the `instanceCount` of a draw. 0 for handle 0 and for a
/// buffer that was destroyed. For a dynamic buffer: its capacity.
export function getInstanceBufferCount(handle: number): number {
  return bloom_instance_buffer_count(handle);
}

/// #767 — `drawMeshWithMaterialInstanced` for instances the material
/// moves by `(originX, originY, originZ)` in its vertex stage, such as a
/// ring of grass that follows the camera and adds the camera's grid square.
/// Pass the same offset the material gets. The engine then culls the
/// instances where they are drawn: one by one on the GPU in the main view,
/// by tiles in the other passes. `margin` (metres) is how far the vertex
/// stage may move a vertex past the mesh's bounds (wind sway, jitter): an
/// instance that close to the view is kept. Opaque and cut-out materials:
/// the culled instances are drawn in no fixed order.
export function drawMeshWithMaterialInstancedAt(
  material: number, mesh: Model, meshIdx: number,
  instanceBuffer: number, instanceCount: number,
  originX: number, originY: number, originZ: number, margin: number,
): void {
  bloom_submit_material_draw_instanced_at(
    material, mesh.handle, meshIdx, instanceBuffer, instanceCount,
    originX, originY, originZ, margin,
  );
}

/// `drawMeshWithMaterialInstancedAt` for the instances at `near <= distance < far` metres from
/// the camera: levels of detail from one buffer.
///
///   const stones = loadInstanceBuffer('assets/stones.bins');
///   const count = getInstanceBufferCount(stones);
///   // each frame
///   drawMeshWithMaterialInstancedRange(rock, detailed, 0, stones, count, 0, 8);
///   drawMeshWithMaterialInstancedRange(rock, simple, 0, stones, count, 8, 45);
///
/// The distance is from the camera position the material reads (`view.camera_pos`) to the
/// instance's position plus the origin, in 3D. In the main view the GPU tests every instance of
/// an opaque or cut-out draw, so each mesh pays vertices for its own instances only, and of two
/// ranges that touch exactly one draws an instance (unless the draws of a frame are too large for
/// the device's compute shaders: docs/instancing.md). For a cross-fade let the ranges overlap and
/// fade in the material by `distance(view.camera_pos.xyz, instance_pos)`: the engine then cuts
/// where the fade has ended. `Infinity` for `far` is no limit; `far` at or under `near` draws
/// nothing. Works with a thinned buffer (`createInstanceBufferLod`).
///
/// Shadow casters, planar reflections and translucent materials draw the buffer by its cells
/// (about 128 instances each): every instance in the range, and others that share a cell with it.
/// Two levels then overlap by about a cell (in shadows 3.5 m more). That costs triangles; where it
/// would show, fade by the distance above in the vertex stage. An impostor attached with
/// `setModelImposter` is not used by these draws.
export function drawMeshWithMaterialInstancedRange(
  material: number, mesh: Model, meshIdx: number,
  instanceBuffer: number, instanceCount: number,
  near: number, far: number,
  originX: number = 0, originY: number = 0, originZ: number = 0, margin: number = 0,
): void {
  bloom_submit_material_draw_instanced_range(
    material, mesh.handle, meshIdx, instanceBuffer, instanceCount,
    near, far, originX, originY, originZ, margin,
  );
}
