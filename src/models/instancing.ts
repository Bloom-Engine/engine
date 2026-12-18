// Instanced material draws placed by a per-draw origin, culled per instance (#767; re-exported by
// ../index). Engine side: native/shared/src/renderer/instance_cull.rs.

import { Model } from '../core/types';

declare function bloom_submit_material_draw_instanced_at(material: number, meshHandle: number, meshIdx: number, instanceBuffer: number, instanceCount: number, originX: number, originY: number, originZ: number, margin: number): void;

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
