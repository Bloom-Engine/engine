// Instance buffers from files, and instanced material draws culled per instance (#767; re-exported
// by ../index). Engine side: native/shared/src/renderer/material_instancing/file.rs, instance_cull.rs.

import { Model } from '../core/types';

declare function bloom_load_instance_buffer(path: number, start: number, end: number, minFraction: number, band: number, minDensity: number): number;
declare function bloom_instance_buffer_count(handle: number): number;
declare function bloom_submit_material_draw_instanced_at(material: number, meshHandle: number, meshIdx: number, instanceBuffer: number, instanceCount: number, originX: number, originY: number, originZ: number, margin: number): void;

/// Make an instance buffer of a file, without a call per number. The file is `BINS`, a u32
/// version (1), a u32 count, then nine f32 an instance: x, y, z, rotation about Y, scale, tint
/// r g b a (the layout of `createInstanceBuffer`), all little-endian; the same file the world
/// streamer's `addTileInstances` takes. The path is resolved as any asset's, and on the web the
/// file is fetched with the game's other assets. The handle works wherever one from
/// `createInstanceBuffer` does; `getInstanceBufferCount` has the count a draw needs, and
/// `destroyInstanceBuffer` releases it. Returns 0, and logs the file and the reason, when it is
/// missing, cut short, not an instance file, empty, or too large for the device. The file is read
/// at once: call it while loading, not in the middle of play.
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
