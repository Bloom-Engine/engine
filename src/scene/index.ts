/**
 * Bloom Scene Graph — Retained-mode 3D scene management.
 *
 * Unlike immediate-mode drawing (drawCube, drawModel), the scene graph holds
 * persistent meshes that survive across frames. Systems update geometry and
 * transforms; the renderer draws all visible nodes each frame automatically.
 *
 * Use immediate-mode for prototypes and small scenes; use the scene graph
 * when you need persistence, picking, per-node materials, or hundreds of
 * objects (nodes are frustum- and occlusion-culled automatically).
 *
 * Coordinate system: right-handed, Y-up, world units are meters.
 * Surface colors are 0-255 per channel; light colors are 0-1 floats with
 * a separate intensity (see addDirectionalLight).
 *
 * Designed for architecture/CAD editors compiled natively via Perry.
 */

// ============================================================
// FFI declarations (match package.json nativeLibrary.functions)
// ============================================================

declare function bloom_scene_create_node(): number;
declare function bloom_scene_destroy_node(handle: number): void;
declare function bloom_scene_set_visible(handle: number, visible: number): number;
declare function bloom_scene_set_hidden_residency(frames: number): number;
declare function bloom_scene_set_warm(handle: number, warm: number): number;
declare function bloom_scene_set_warm_budget(triangles: number): number;
declare function bloom_scene_warm_pending(): number;
declare function bloom_scene_set_render_layer(handle: number, layer: number): number;
declare function bloom_scene_set_gi_only(handle: number, gi_only: number): number;
declare function bloom_scene_set_cast_shadow(handle: number, cast: number): number;
declare function bloom_scene_set_local_shadow(handle: number, cast: number): number;
declare function bloom_scene_set_receive_shadow(handle: number, receive: number): number;
declare function bloom_scene_set_parent(handle: number, parent: number): number;
declare function bloom_scene_set_transform(handle: number, matrix: number): number;
// All-scalar transform + geometry entry points. Perry 0.5.x cannot pass a
// `number[]` into the i64 pointer params above, so these are the ones the
// wrappers actually call.
declare function bloom_scene_set_transform16(
  handle: number,
  m0: number, m1: number, m2: number, m3: number,
  m4: number, m5: number, m6: number, m7: number,
  m8: number, m9: number, m10: number, m11: number,
  m12: number, m13: number, m14: number, m15: number,
): number;
declare function bloom_scene_update_geometry_scratch(
  handle: number,
  vertexCount: number,
  indexCount: number,
): void;
declare function bloom_mesh_scratch_reset(): void;
declare function bloom_mesh_scratch_push_f32(v: number): void;
declare function bloom_mesh_scratch_push_u32(v: number): void;
declare function bloom_scene_set_trs(handle: number, px: number, py: number, pz: number, yaw: number, scale: number): number;
declare function bloom_scene_update_geometry(
  handle: number,
  vertices: number,
  vertexCount: number,
  indices: number,
  indexCount: number,
): void;
declare function bloom_scene_set_lod(
  handle: number,
  lodIndex: number,
  vertices: number,
  vertexCount: number,
  indices: number,
  indexCount: number,
  maxCoverage: number,
): number;
declare function bloom_scene_attach_model_lod(
  node: number,
  model: number,
  meshIndex: number,
  lodIndex: number,
  maxCoverage: number,
): number;
declare function bloom_scene_set_material_color(handle: number, r: number, g: number, b: number, a: number): number;
declare function bloom_scene_set_indirect_occlusion(handle: number, occlusion: number): number;
declare function bloom_scene_set_material_pbr(handle: number, roughness: number, metalness: number): number;
declare function bloom_scene_set_material_emissive(handle: number, r: number, g: number, b: number): number;
declare function bloom_scene_set_material_layered_pbr(
  handle: number,
  lobeMask: number,
  clearcoatFactor: number,
  clearcoatRoughness: number,
  clearcoatNormalScale: number,
  specularFactor: number,
  specularR: number,
  specularG: number,
  specularB: number,
  ior: number,
  sheenR: number,
  sheenG: number,
  sheenB: number,
  sheenRoughness: number,
  anisotropyStrength: number,
  anisotropyRotation: number,
  iridescenceFactor: number,
  iridescenceIor: number,
  iridescenceThicknessMinimum: number,
  iridescenceThicknessMaximum: number,
): number;
declare function bloom_scene_set_material_texture(handle: number, textureIdx: number): number;
declare function bloom_scene_set_material_texture_handles(
  handle: number,
  baseColor: number,
  normal: number,
  metallicRoughness: number,
  emissive: number,
  occlusion: number,
): number;
declare function bloom_scene_set_material_texture_transform(
  handle: number,
  slot: number,
  m00: number, m01: number, m02: number,
  m10: number, m11: number, m12: number,
): number;
declare function bloom_scene_set_material_texture_strengths(
  handle: number,
  normalScaleX: number,
  normalScaleY: number,
  occlusionStrength: number,
): number;
declare function bloom_scene_node_count(): number;

// Frame callbacks
declare function bloom_register_frame_callback(priority: number, callback: number): number;
declare function bloom_unregister_frame_callback(id: number): void;

// Multiple lights
declare function bloom_add_directional_light(
  dx: number, dy: number, dz: number,
  r: number, g: number, b: number,
  intensity: number,
): void;
declare function bloom_add_point_light(
  x: number, y: number, z: number, range: number,
  r: number, g: number, b: number,
  intensity: number,
): void;
declare function bloom_add_spot_light(
  x: number, y: number, z: number,
  directionX: number, directionY: number, directionZ: number,
  range: number, innerConeDegrees: number, outerConeDegrees: number,
  r: number, g: number, b: number,
  intensity: number, nearFade: number, upperCutoffDegrees: number,
): void;
declare function bloom_add_shadowed_point_light(
  x: number, y: number, z: number, range: number,
  r: number, g: number, b: number,
  intensity: number,
): number;
declare function bloom_set_local_light_shadows(maxLights: number, resolution: number): number;
declare function bloom_add_point_light_with_shadow(
  x: number, y: number, z: number, range: number,
  r: number, g: number, b: number,
  intensity: number,
): number;
declare function bloom_add_shadowed_spot_light(
  x: number, y: number, z: number,
  directionX: number, directionY: number, directionZ: number,
  range: number, innerConeDegrees: number, outerConeDegrees: number,
  r: number, g: number, b: number,
  intensity: number,
): number;

// Shadows
declare function bloom_enable_shadows(): number;
declare function bloom_disable_shadows(): number;
declare function bloom_dump_shadow_map(path: number): void;

// Post-processing
declare function bloom_enable_postfx(): void;
declare function bloom_disable_postfx(): void;
declare function bloom_postfx_set_selected(handle: number): number;
declare function bloom_postfx_set_hovered(handle: number): number;
declare function bloom_postfx_set_outline_color(r: number, g: number, b: number, a: number): number;
declare function bloom_postfx_set_outline_thickness(thickness: number): number;

// Model attachment
declare function bloom_scene_attach_virtual_model(node: number, model: number, meshIndex: number): number;
declare function bloom_scene_attach_model(nodeHandle: number, modelHandle: number, meshIndex: number): void;

// 3D→2D Projection
declare function bloom_project_to_screen(wx: number, wy: number, wz: number): number;
declare function bloom_project_screen_y(): number;

// Scene picking
declare function bloom_scene_pick(screenX: number, screenY: number): number;
declare function bloom_pick_hit_handle(): number;
declare function bloom_pick_hit_distance(): number;
declare function bloom_pick_hit_x(): number;
declare function bloom_pick_hit_y(): number;
declare function bloom_pick_hit_z(): number;
declare function bloom_pick_hit_normal_x(): number;
declare function bloom_pick_hit_normal_y(): number;
declare function bloom_pick_hit_normal_z(): number;

// Geometry generation
// Q6: multi-hit picking
declare function bloom_scene_pick_all(screenX: number, screenY: number, maxResults: number): number;
declare function bloom_pick_all_handle(index: number): number;
declare function bloom_pick_all_distance(index: number): number;

// Q8: water material
declare function bloom_scene_set_material_water(handle: number, waveAmp: number, waveSpeed: number, r: number, g: number, b: number, a: number): number;

// Q4: transform read-back
declare function bloom_scene_get_transform(handle: number, index: number): number;
// Q5: node bounds
declare function bloom_scene_get_bounds_min_x(handle: number): number;
declare function bloom_scene_get_bounds_min_y(handle: number): number;
declare function bloom_scene_get_bounds_min_z(handle: number): number;
declare function bloom_scene_get_bounds_max_x(handle: number): number;
declare function bloom_scene_get_bounds_max_y(handle: number): number;
declare function bloom_scene_get_bounds_max_z(handle: number): number;
// Q7: user data
declare function bloom_scene_set_user_data(handle: number, data: number): number;
declare function bloom_scene_get_user_data(handle: number): number;

declare function bloom_scene_extrude_polygon(
  handle: number,
  polygon: number,
  pointCount: number,
  depth: number,
): void;
declare function bloom_scene_subtract_box(
  handle: number,
  minX: number, minY: number, minZ: number,
  maxX: number, maxY: number, maxZ: number,
): void;

// ============================================================
// Types
// ============================================================

export type SceneNodeHandle = number;

export interface ClearcoatMaterial {
  factor?: number;
  roughness?: number;
  normalScale?: number;
}

export interface SpecularMaterial {
  factor?: number;
  color?: [number, number, number];
  ior?: number;
}

export interface SheenMaterial {
  color?: [number, number, number];
  roughness?: number;
}

export interface AnisotropyMaterial {
  strength?: number;
  rotation?: number;
}

export interface IridescenceMaterial {
  factor?: number;
  ior?: number;
  thicknessMinimum?: number;
  thicknessMaximum?: number;
}

export interface LayeredPbrMaterial {
  clearcoat?: ClearcoatMaterial;
  specular?: SpecularMaterial;
  sheen?: SheenMaterial;
  anisotropy?: AnisotropyMaterial;
  iridescence?: IridescenceMaterial;
}

export interface PbrMaterial {
  /** Base color in the engine-wide 0-255 color scale. */
  color?: [number, number, number];
  /** Perceptual roughness in [0, 1]. */
  roughness?: number;
  /** Metallic weight in [0, 1]. */
  metalness?: number;
  /** Surface opacity in [0, 1]. */
  opacity?: number;
  /**
   * Linear emissive radiance; values above 1 are valid. The surface looks as bright as asked, up to
   * 50, and lights its surroundings up to about 10: traced light is capped there against speckles.
   */
  emissive?: [number, number, number];
  textureIdx?: number;
  layered?: LayeredPbrMaterial;
}

/** Public Bloom Texture handles for the standard retained PBR slots. */
export interface PbrTextureHandles {
  baseColor?: number;
  normal?: number;
  metallicRoughness?: number;
  emissive?: number;
  occlusion?: number;
}

export const MATERIAL_TEXTURE_SLOT_BASE_COLOR = 0;
export const MATERIAL_TEXTURE_SLOT_NORMAL = 1;
export const MATERIAL_TEXTURE_SLOT_METALLIC_ROUGHNESS = 2;
export const MATERIAL_TEXTURE_SLOT_EMISSIVE = 3;
export const MATERIAL_TEXTURE_SLOT_OCCLUSION = 4;

function finiteOr(value: number, fallback: number): number {
  return Number.isFinite(value) ? value : fallback;
}

function unitMaterialValue(value: number, fallback: number): number {
  return Math.min(1, Math.max(0, finiteOr(value, fallback)));
}

// ============================================================
// Public API
// ============================================================

/**
 * Create a new empty scene node. Returns a handle.
 * The node is visible by default but has no geometry.
 */
export function createSceneNode(): SceneNodeHandle {
  return bloom_scene_create_node();
}

/**
 * Destroy a scene node, freeing its GPU resources.
 */
export function destroySceneNode(handle: SceneNodeHandle): void {
  bloom_scene_destroy_node(handle);
}

/**
 * Set visibility of a scene node.
 */
export function setSceneNodeVisible(handle: SceneNodeHandle, visible: boolean): boolean {
  return bloom_scene_set_visible(handle, visible ? 1 : 0) !== 0;
}

/**
 * Opt-in, kept until set again: a node hidden (not visible, not warm) for this many frames in a row gives its GPU
 * vertex and index buffers and its BLAS back; 0, the default, never. Geometry another node still shows stays. Shown
 * again, the node is uploaded from its CPU copy and its BLAS built that same frame, so it never draws without it; for a
 * big node that frame costs tens of ms. Warm it (setSceneNodeWarm) a little before showing it to spread that over the
 * frames before. getGpuMemoryMb(9..11) counts what was given back and uploaded again.
 */
export function setSceneHiddenResidency(frames: number): boolean {
  return bloom_scene_set_hidden_residency(Math.max(0, Math.floor(frames))) !== 0;
}

/**
 * Prepare a hidden node as if it were visible (its buffers, BLAS, uniforms and materials), so that showing it costs
 * nothing that frame. Nothing draws a warm node. Clear it once the node is shown or no longer coming.
 * Many nodes warmed at once are spread over frames: past 64 MB of uploads a frame on a phone or a TV (256 MB elsewhere)
 * the rest wait for the next, and getSceneWarmPending counts them. Nodes that are shown never wait: they all go up in
 * the frame they show, and that frame waits for the GPU each time the limit is reached.
 */
export function setSceneNodeWarm(handle: SceneNodeHandle, warm: boolean): boolean {
  return bloom_scene_set_warm(handle, warm ? 1 : 0) !== 0;
}

/**
 * Triangles a frame of warm nodes brought back after giving their geometry back (setSceneHiddenResidency): uploaded
 * again, and built into the ray scene (BLAS). Kept until set again: 120k by default, about 9 ms of GPU build a frame on
 * an M1 Max (measured on a loaded machine). Keep it low while the player watches; raise it behind a fade or a
 * full-screen card, where the frame time is not seen.
 */
export function setSceneWarmBudget(triangles: number): boolean {
  return bloom_scene_set_warm_budget(Math.max(0, Math.floor(triangles))) !== 0;
}

/**
 * Warm nodes not ready to show at the last frame (buffers not made or ray-scene BLAS not built). 0 = every warm node can
 * be shown with nothing left to build; a fade can wait for it.
 */
export function getSceneWarmPending(): number {
  return bloom_scene_warm_pending();
}

/**
 * Select a native 3D render layer. Layer 0 is the world; layers above zero
 * render over it with independent depth and are excluded from world GI.
 */
export function setSceneNodeRenderLayer(handle: SceneNodeHandle, layer: number): boolean {
  return bloom_scene_set_render_layer(handle, Math.max(0, Math.floor(layer))) !== 0;
}

/**
 * Set whether this node casts shadows.
 */
export function setSceneNodeCastShadow(handle: SceneNodeHandle, cast: boolean): boolean {
  return bloom_scene_set_cast_shadow(handle, cast ? 1 : 0) !== 0;
}

/**
 * Set whether this node casts into the local lights' shadow cubes
 * (`addPointLightWithShadow`); it keeps casting for the sun. Default on.
 */
export function setSceneNodeLocalShadow(handle: SceneNodeHandle, cast: boolean): boolean {
  return bloom_scene_set_local_shadow(handle, cast ? 1 : 0) !== 0;
}

/**
 * Set whether this node receives shadows.
 */
export function setSceneNodeReceiveShadow(handle: SceneNodeHandle, receive: boolean): boolean {
  return bloom_scene_set_receive_shadow(handle, receive ? 1 : 0) !== 0;
}

/**
 * Mark a node as a GI proxy: it feeds the global-illumination inputs
 * (ray-tracing BLAS/TLAS, mesh cards, SDF clipmap) but is skipped by the
 * main render, planar reflections, and the sun-shadow pass.
 *
 * Use this when your world renders through the material system (custom
 * WGSL materials, no scene nodes): register invisible duplicates of the
 * big static geometry — terrain, buildings, tree trunks — so SSGI picks
 * up bounce light from surfaces that are off-screen. Set an approximate
 * flat base colour via setSceneNodeMaterialPbr so the bounce carries the
 * right hue; leave the node visible (the flag handles exclusion).
 */
export function setSceneNodeGiOnly(handle: SceneNodeHandle, giOnly: boolean): boolean {
  return bloom_scene_set_gi_only(handle, giOnly ? 1 : 0) !== 0;
}

/**
 * Set the parent of a scene node. Pass 0 for no parent (root node).
 */
export function setSceneNodeParent(handle: SceneNodeHandle, parent: SceneNodeHandle): boolean {
  return bloom_scene_set_parent(handle, parent) !== 0;
}

/**
 * Set the 4x4 transform matrix for a scene node.
 * Matrix is in column-major order (same as Three.js/glm).
 *
 * Takes a column-major 16-element matrix, so arbitrary rotation and
 * non-uniform scale are expressible (`setSceneNodeTrs` covers only
 * position + yaw + uniform scale).
 *
 * The matrix crosses the FFI as 16 scalars rather than a pointer: Perry
 * 0.5.x refuses to pass a `number[]` into an `i64` pointer param
 * ("Expected safe integer for native i64 parameter"), which made the old
 * pointer-based entry point unreachable from TypeScript.
 */
export function setSceneNodeTransform(handle: SceneNodeHandle, matrix: number[]): boolean {
  return bloom_scene_set_transform16(
    handle,
    matrix[0], matrix[1], matrix[2], matrix[3],
    matrix[4], matrix[5], matrix[6], matrix[7],
    matrix[8], matrix[9], matrix[10], matrix[11],
    matrix[12], matrix[13], matrix[14], matrix[15],
  ) !== 0;
}

/**
 * Place a scene node with position + Y-axis rotation + uniform scale.
 * All-scalar FFI (Perry 0.5.x safe). Yaw is radians, same convention as
 * `drawModelRotated`.
 */
export function setSceneNodeTrs(
  handle: SceneNodeHandle,
  x: number, y: number, z: number,
  yaw: number = 0,
  scale: number = 1,
): boolean {
  return bloom_scene_set_trs(handle, x, y, z, yaw, scale) !== 0;
}

/**
 * Update the geometry of a scene node.
 *
 * @param vertices — Flat array of vertex data. Each vertex has 12 floats:
 *   [x, y, z, nx, ny, nz, r, g, b, a, u, v]
 * @param indices — Flat array of triangle indices (3 per triangle).
 *
 * Uploads through the mesh scratch buffers (one scalar per FFI call) for the
 * same reason as `createMesh`: Perry 0.5.x rejects `number[]` in an `i64`
 * pointer param. Cost is linear in the mesh size, so this is for
 * edit-time re-meshing (terrain sculpting), not per-frame streaming.
 */
export function updateSceneNodeGeometry(
  handle: SceneNodeHandle,
  vertices: number[],
  indices: number[],
): void {
  const vertexCount = Math.floor(vertices.length / 12);
  const indexCount = indices.length;
  if (vertexCount === 0 || indexCount === 0) return;

  bloom_mesh_scratch_reset();
  const floatCount = vertexCount * 12;
  for (let i = 0; i < floatCount; i++) bloom_mesh_scratch_push_f32(vertices[i]);
  for (let i = 0; i < indexCount; i++) bloom_mesh_scratch_push_u32(indices[i]);
  bloom_scene_update_geometry_scratch(handle, vertexCount, indexCount);
}

/**
 * Set the material color and opacity of a scene node.
 * Color components are 0-1 (not 0-255).
 */
/**
 * Set a node's material base color.
 *
 * Color components are 0-255 (the engine-wide convention — same scale as
 * the `Colors` presets and every draw* call). Before v0.5 this function
 * alone took 0-1 floats; passing a `Colors` constant silently rendered
 * white. Values are clamped; alpha defaults to opaque.
 */
export function setSceneNodeColor(handle: SceneNodeHandle, r: number, g: number, b: number, a: number = 255): boolean {
  return bloom_scene_set_material_color(handle, r / 255, g / 255, b / 255, a / 255) !== 0;
}

/**
 * Occlusion of a node's indirect light, 0 to 1 (1, the default: none). The probes, the bounce and the sky's diffuse and
 * specular light on the node are multiplied by it, as by a vertex occlusion baked into its vertex alpha; direct light
 * is not. Opt-in with setVertexOcclusion(true); opaque nodes only, and never makes a node blend. Per node, so per placed
 * instance of a shared model: a jar inside a dark room takes that room's light, not the open sky's.
 */
export function setSceneNodeIndirectOcclusion(handle: SceneNodeHandle, occlusion: number): boolean {
  return bloom_scene_set_indirect_occlusion(handle, occlusion) !== 0;
}

/**
 * Set PBR material properties (roughness and metalness).
 */
/**
 * Add a reduced-detail geometry variant to a node. The node's normal
 * geometry is the finest level; `lodIndex` 0,1,2… are progressively
 * coarser variants. `maxCoverage` is the screen-coverage threshold
 * (0..1, fraction of the viewport the node's bounds span) below which
 * this variant renders — give coarser variants smaller values, e.g.
 * LOD0 at 0.4, LOD1 at 0.15, LOD2 at 0.05. Selection has hysteresis to
 * avoid flicker at boundaries. Shadows and picking always use the full
 * geometry. Vertex layout matches updateSceneNodeGeometry (12 floats).
 */
export function setSceneNodeLod(
  handle: SceneNodeHandle, lodIndex: number,
  vertices: number[], indices: number[], maxCoverage: number,
): boolean {
  return bloom_scene_set_lod(handle, lodIndex, vertices as any, vertices.length / 12, indices as any, indices.length, maxCoverage) !== 0;
}

/**
 * Attach a mesh from a loaded model as a reduced-detail variant — the
 * model-based counterpart of setSceneNodeLod. Export your LOD meshes as
 * separate meshes (or models) and attach each with its threshold. A model
 * still loading (loadModelAsync) is attached when it is ready (true now).
 */
export function attachModelLodToNode(
  node: SceneNodeHandle, model: { handle: number }, meshIndex: number,
  lodIndex: number, maxCoverage: number,
): boolean {
  return bloom_scene_attach_model_lod(node, model.handle, meshIndex, lodIndex, maxCoverage) !== 0;
}

export function setSceneNodePbr(handle: SceneNodeHandle, roughness: number, metalness: number): boolean {
  return bloom_scene_set_material_pbr(handle, roughness, metalness) !== 0;
}

/**
 * Replace a node's complete PBR material from one descriptor.
 *
 * Every property is optional and falls back to the engine/glTF default.
 * Omitted layered lobes are disabled and retain the unchanged base-material
 * fast path. Layered colors use linear 0-1 values; base `color` uses Bloom's
 * engine-wide 0-255 color scale. Iridescence thickness is in nanometres and
 * anisotropy rotation is in radians.
 *
 * Layer textures and texture transforms remain asset-authored in this first
 * API version; imported glTF materials preserve and render them losslessly.
 */
export function setSceneNodeMaterial(
  handle: SceneNodeHandle,
  material: PbrMaterial = {},
): boolean {
  const color = material.color ?? [255, 255, 255];
  const emissive = material.emissive ?? [0, 0, 0];
  const emissiveR = Math.max(0, finiteOr(emissive[0], 0));
  const emissiveG = Math.max(0, finiteOr(emissive[1], 0));
  const emissiveB = Math.max(0, finiteOr(emissive[2], 0));
  const colorApplied = bloom_scene_set_material_color(
    handle,
    Math.min(255, Math.max(0, finiteOr(color[0], 255))) / 255,
    Math.min(255, Math.max(0, finiteOr(color[1], 255))) / 255,
    Math.min(255, Math.max(0, finiteOr(color[2], 255))) / 255,
    unitMaterialValue(material.opacity ?? 1, 1),
  ) !== 0;
  const pbrApplied = bloom_scene_set_material_pbr(
    handle,
    unitMaterialValue(material.roughness ?? 0.8, 0.8),
    unitMaterialValue(material.metalness ?? 0, 0),
  ) !== 0;
  const emissiveApplied = bloom_scene_set_material_emissive(
    handle,
    emissiveR,
    emissiveG,
    emissiveB,
  ) !== 0;
  const textureApplied = bloom_scene_set_material_texture(
    handle,
    Math.floor(Math.max(0, finiteOr(material.textureIdx ?? 0, 0))),
  ) !== 0;

  const clearcoat = material.layered?.clearcoat;
  const specular = material.layered?.specular;
  const sheen = material.layered?.sheen;
  const anisotropy = material.layered?.anisotropy;
  const iridescence = material.layered?.iridescence;
  const lobeMask = (clearcoat === undefined ? 0 : 1 << 0)
    | (sheen === undefined ? 0 : 1 << 1)
    | (anisotropy === undefined ? 0 : 1 << 2)
    | (iridescence === undefined ? 0 : 1 << 3)
    | (specular === undefined ? 0 : 1 << 4);
  const specularColor = specular?.color ?? [1, 1, 1];
  const sheenColor = sheen?.color ?? [0, 0, 0];
  const layeredApplied = bloom_scene_set_material_layered_pbr(
    handle,
    lobeMask,
    clearcoat?.factor ?? 0,
    clearcoat?.roughness ?? 0,
    clearcoat?.normalScale ?? 1,
    specular?.factor ?? 1,
    specularColor[0],
    specularColor[1],
    specularColor[2],
    specular?.ior ?? 1.5,
    sheenColor[0],
    sheenColor[1],
    sheenColor[2],
    sheen?.roughness ?? 0,
    anisotropy?.strength ?? 0,
    anisotropy?.rotation ?? 0,
    iridescence?.factor ?? 0,
    iridescence?.ior ?? 1.3,
    iridescence?.thicknessMinimum ?? 100,
    iridescence?.thicknessMaximum ?? 400,
  ) !== 0;
  const emissiveDisabled =
    emissiveR === 0 && emissiveG === 0 && emissiveB === 0;
  return colorApplied
    && pbrApplied
    && textureApplied
    && (emissiveApplied || emissiveDisabled)
    && (layeredApplied || lobeMask === 0);
}

/**
 * Set the texture for a scene node's material.
 * Pass 0 for the default white texture.
 */
export function setSceneNodeTexture(handle: SceneNodeHandle, textureIdx: number): boolean {
  return bloom_scene_set_material_texture(handle, textureIdx) !== 0;
}

/**
 * Bind standard PBR textures using public Texture handles. Missing/zero
 * handles select Bloom's neutral fallback for that slot.
 */
export function setSceneNodeMaterialTextureHandles(
  handle: SceneNodeHandle,
  textures: PbrTextureHandles,
): boolean {
  return bloom_scene_set_material_texture_handles(
    handle,
    textures.baseColor ?? 0,
    textures.normal ?? 0,
    textures.metallicRoughness ?? 0,
    textures.emissive ?? 0,
    textures.occlusion ?? 0,
  ) !== 0;
}

/**
 * Set the composed 2D affine UV transform for one standard PBR texture.
 * The six values are two row-major rows: `[m00,m01,m02,m10,m11,m12]`.
 */
export function setSceneNodeMaterialTextureTransform(
  handle: SceneNodeHandle,
  slot: number,
  matrix: readonly [number, number, number, number, number, number],
): boolean {
  return bloom_scene_set_material_texture_transform(
    handle,
    Math.floor(slot),
    finiteOr(matrix[0], 1),
    finiteOr(matrix[1], 0),
    finiteOr(matrix[2], 0),
    finiteOr(matrix[3], 0),
    finiteOr(matrix[4], 1),
    finiteOr(matrix[5], 0),
  ) !== 0;
}

/** Set Three/glTF-style normal-map and AO sampling strengths. */
export function setSceneNodeMaterialTextureStrengths(
  handle: SceneNodeHandle,
  normalScale: readonly [number, number] = [1, 1],
  occlusionStrength: number = 1,
): boolean {
  return bloom_scene_set_material_texture_strengths(
    handle,
    finiteOr(normalScale[0], 1),
    finiteOr(normalScale[1], 1),
    Math.max(0, finiteOr(occlusionStrength, 1)),
  ) !== 0;
}

/**
 * Get the number of live scene nodes.
 */
export function getSceneNodeCount(): number {
  return bloom_scene_node_count();
}

// ============================================================
// Frame Callbacks (replaces R3F's useFrame)
// ============================================================

/**
 * Register a callback that runs every frame, ordered by priority.
 * Lower priority numbers run first (matching R3F convention:
 * SlabSystem=1, ItemSystem=2, DoorSystem=3, WallSystem=4, RoofSystem=5).
 *
 * Returns an ID that can be used to unregister the callback.
 */
export function registerFrameCallback(priority: number, callback: (deltaTime: number) => void): number {
  return bloom_register_frame_callback(priority, callback as any);
}

/**
 * Unregister a frame callback by ID.
 */
export function unregisterFrameCallback(id: number): void {
  bloom_unregister_frame_callback(id);
}

// ============================================================
// Multiple Lights
// ============================================================

/**
 * Add a directional light. Color is 0-1 range. Up to 4 additional directional lights.
 * Called each frame (lights are cleared at frame start).
 */
/**
 * Add a directional light. Light color is a 0-1 float per channel with a
 * separate intensity multiplier (radiometric convention, like Unity and
 * Unreal — light colors are not surface colors and may meaningfully
 * exceed 1.0 via intensity). Direction need not be normalized.
 */
export function addDirectionalLight(
  dx: number, dy: number, dz: number,
  r: number, g: number, b: number,
  intensity: number,
): void {
  bloom_add_directional_light(dx, dy, dz, r, g, b, intensity);
}

/**
 * Add a point light. Color is 0-1 range. Up to 16 point lights.
 * Called each frame (lights are cleared at frame start).
 */
// ============================================================
// Shadow Mapping
// ============================================================

/**
 * Enable shadow mapping (single directional light).
 * Shadows are rendered from the primary directional light's perspective.
 */
export function enableShadows(): boolean {
  return bloom_enable_shadows() !== 0;
}

/**
 * Disable shadow mapping.
 */
export function disableShadows(): boolean {
  return bloom_disable_shadows() !== 0;
}

/**
 * Dump the shadow map depth texture to a grayscale PNG for debugging.
 */
export function dumpShadowMap(path: string): void {
  bloom_dump_shadow_map(path as any);
}

// ============================================================
// Post-Processing (Outlines, SSAO)
// ============================================================

/**
 * Enable the post-processing pipeline (outlines, SSAO).
 * Must be called after initWindow.
 */
export function enablePostFx(): void {
  bloom_enable_postfx();
}

/**
 * Disable post-processing (render directly to screen).
 */
export function disablePostFx(): void {
  bloom_disable_postfx();
}

/**
 * Set the selected scene node for outline rendering.
 * Pass 0 to clear selection. Matching Pascal Editor's outliner.selectedObjects.
 */
export function setPostFxSelected(handle: SceneNodeHandle): boolean {
  return bloom_postfx_set_selected(handle) !== 0;
}

/**
 * Set the hovered scene node for outline rendering.
 * Pass 0 to clear hover.
 */
export function setPostFxHovered(handle: SceneNodeHandle): boolean {
  return bloom_postfx_set_hovered(handle) !== 0;
}

/**
 * Set the outline color for selected objects (0-1 range).
 */
/** Selection-outline color, 0-255 per channel (engine-wide convention). */
export function setOutlineColor(r: number, g: number, b: number, a: number = 255): boolean {
  return bloom_postfx_set_outline_color(r / 255, g / 255, b / 255, a / 255) !== 0;
}

/**
 * Set the outline thickness in pixels.
 */
export function setOutlineThickness(thickness: number): boolean {
  return bloom_postfx_set_outline_thickness(thickness) !== 0;
}

// ============================================================
// Model Attachment (GLTF → Scene Node)
// ============================================================

/**
 * Put one mesh of a model that has a cooked archive (`attachVirtualGeometry`)
 * on a scene node, drawn through virtual geometry. The node keeps a reduced
 * stand-in of the mesh that casts its shadows and feeds GI; move, hide and
 * destroy the node as usual. Call it once per mesh, as with
 * `attachModelToNode`. Meshes that cannot be virtual (cut-out, translucent)
 * are attached the ordinary way by the same call.
 *
 * Returns false when the model has no archive: attach it with
 * `attachModelToNode` instead.
 */
export function attachVirtualModelToNode(
  nodeHandle: SceneNodeHandle,
  modelHandle: number,
  meshIndex: number = 0,
): boolean {
  return bloom_scene_attach_virtual_model(nodeHandle, modelHandle, meshIndex) !== 0;
}

/**
 * Attach a loaded GLTF model's mesh to a scene node.
 * Attaches a model primitive to a scene node. Immutable imported geometry is
 * shared between repeated placements; later procedural geometry updates use
 * copy-on-write storage and do not modify the model payload.
 * This is the native equivalent of R3F's useGLTF + Clone.
 *
 * The mesh keeps its placement in the glTF scene: the node draws it at
 * `nodeTransform × meshPlacement`, where the placement is the transform of
 * the glTF node(s) that hold the mesh. Attaching every mesh of a model to
 * one node therefore rebuilds the model as authored. A file that lays out
 * separate pieces side by side (a kit, a row of variants) puts each piece
 * that far from the node's origin, along the node's own axes, so a piece
 * meant to be placed alone should sit at its glTF node's origin (or its
 * placement be undone in the node's matrix). The node's bounds, culling,
 * shadow and GI all use the same combined transform.
 *
 * A model still loading (loadModelAsync) is attached when it is ready, in the order asked.
 *
 * @param nodeHandle — scene node to receive the geometry
 * @param modelHandle — loaded model handle (from loadModel() or loadModelAsync())
 * @param meshIndex — which mesh in the model (0 for single-mesh models)
 */
export function attachModelToNode(
  nodeHandle: SceneNodeHandle,
  modelHandle: number,
  meshIndex: number = 0,
): void {
  bloom_scene_attach_model(nodeHandle, modelHandle, meshIndex);
}

declare function bloom_scene_set_node_animation(nodeHandle: number, animation: number): number;
/**
 * Moves a node's mesh with the model's animation, when the mesh sits on a glTF node that moves in
 * it (a door, a wheel, a fan) and is no skin. attachModelToNode records which joint that is; this
 * names the animation (loadModelAnimation or instantiateAnimation) whose pose it follows each
 * frame. Update the animation as for a skinned model (updateModelAnimation or animUpdate). The mesh
 * keeps its static geometry: moving it costs one matrix a frame, in the ray scene too, whatever its
 * triangles, and its shadow is drawn as a mover's. Returns false where the mesh does not move (or
 * on the web, where scene nodes do not follow animations yet). 0 stops it, at its last pose.
 */
export function setNodeAnimation(nodeHandle: SceneNodeHandle, animation: number): boolean {
  return bloom_scene_set_node_animation(nodeHandle, animation) !== 0;
}

// ============================================================
// 3D → 2D Projection (for UI overlays in 3D space)
// ============================================================

/**
 * Project a world-space 3D point to screen coordinates.
 * Returns { x, y, visible }. If the point is behind the camera, visible is false.
 *
 * This is the native equivalent of R3F's drei Html component positioning.
 * Used for zone labels, dimension references, interactive controls.
 */
export function projectToScreen(
  worldX: number, worldY: number, worldZ: number,
): { x: number; y: number; visible: boolean } {
  const sx = bloom_project_to_screen(worldX, worldY, worldZ);
  const sy = bloom_project_screen_y();
  return {
    x: sx,
    y: sy,
    visible: sx > -9000,
  };
}

// ============================================================
// Scene Picking (raycasting from screen)
// ============================================================

export interface PickHit {
  hit: boolean;
  handle: SceneNodeHandle;
  distance: number;
  point: { x: number; y: number; z: number };
  normal: { x: number; y: number; z: number };
}

/**
 * Raycast from screen coordinates against all visible scene nodes.
 * Returns the closest hit with world-space point and normal.
 *
 * Must be called after beginMode3D() so the camera matrices are set.
 */
export function pickScene(screenX: number, screenY: number): PickHit {
  const hit = bloom_scene_pick(screenX, screenY) !== 0;
  if (!hit) {
    return {
      hit: false,
      handle: 0,
      distance: 0,
      point: { x: 0, y: 0, z: 0 },
      normal: { x: 0, y: 0, z: 0 },
    };
  }
  return {
    hit: true,
    handle: bloom_pick_hit_handle(),
    distance: bloom_pick_hit_distance(),
    point: {
      x: bloom_pick_hit_x(),
      y: bloom_pick_hit_y(),
      z: bloom_pick_hit_z(),
    },
    normal: {
      x: bloom_pick_hit_normal_x(),
      y: bloom_pick_hit_normal_y(),
      z: bloom_pick_hit_normal_z(),
    },
  };
}

// ============================================================
// Geometry Generation
// ============================================================

/**
 * Extrude a 2D polygon along Y axis and set as the node's geometry.
 * The polygon is a flat array of 2D points: [x0, z0, x1, z1, ...].
 * Extrusion goes from Y=0 to Y=depth.
 */
export function extrudePolygon(
  handle: SceneNodeHandle,
  polygon: number[],
  depth: number,
): void {
  bloom_scene_extrude_polygon(handle, polygon as any, polygon.length / 2, depth);
}

/**
 * Subtract an axis-aligned box from a scene node's geometry.
 * Removes triangles fully inside the box (simplified CSG for door cutouts).
 */
export function subtractBox(
  handle: SceneNodeHandle,
  minX: number, minY: number, minZ: number,
  maxX: number, maxY: number, maxZ: number,
): void {
  bloom_scene_subtract_box(handle, minX, minY, minZ, maxX, maxY, maxZ);
}

// ============================================================
// Q4: Transform Read-back
// ============================================================

/**
 * Read back the 4x4 transform matrix of a scene node as a flat 16-element
 * array in column-major order (same layout as setSceneNodeTransform).
 */
export function getSceneNodeTransform(handle: SceneNodeHandle): number[] {
  const m: number[] = new Array(16);
  for (let i = 0; i < 16; i++) {
    m[i] = bloom_scene_get_transform(handle, i);
  }
  return m;
}

// ============================================================
// Q5: Scene Node Bounds
// ============================================================

/**
 * Return the cached AABB of a scene node's geometry in local space.
 * Recomputed automatically when geometry is updated via updateSceneNodeGeometry.
 */
export function getSceneNodeBounds(handle: SceneNodeHandle): { min: { x: number; y: number; z: number }; max: { x: number; y: number; z: number } } {
  return {
    min: {
      x: bloom_scene_get_bounds_min_x(handle),
      y: bloom_scene_get_bounds_min_y(handle),
      z: bloom_scene_get_bounds_min_z(handle),
    },
    max: {
      x: bloom_scene_get_bounds_max_x(handle),
      y: bloom_scene_get_bounds_max_y(handle),
      z: bloom_scene_get_bounds_max_z(handle),
    },
  };
}

// ============================================================
// Q7: Scene Node User Data
// ============================================================

/**
 * Attach an arbitrary integer to a scene node. Used by editors to associate
 * entity ids with scene nodes so picking can return the entity id directly.
 */
export function setSceneNodeUserData(handle: SceneNodeHandle, data: number): boolean {
  return bloom_scene_set_user_data(handle, data) !== 0;
}

export function getSceneNodeUserData(handle: SceneNodeHandle): number {
  return bloom_scene_get_user_data(handle);
}

// ============================================================
// Q6: Multi-Hit Picking
// ============================================================

/**
 * Raycast against all visible scene nodes and return all hits sorted by
 * distance (closest first). Used by editors for Alt-click cycling through
 * occluded objects. Returns an array of { handle, distance }.
 */
export function pickSceneAll(screenX: number, screenY: number, maxResults: number = 8): { handle: number; distance: number }[] {
  const count = bloom_scene_pick_all(screenX, screenY, maxResults);
  const results: { handle: number; distance: number }[] = [];
  for (let i = 0; i < count; i++) {
    results.push({
      handle: bloom_pick_all_handle(i),
      distance: bloom_pick_all_distance(i),
    });
  }
  return results;
}

// ============================================================
// Q8: Water Material
// ============================================================

/**
 * Set a water-like material on a scene node with translucent tint and
 * low roughness. The wave parameters are stored for a future animated
 * water shader; currently they're visual-only placeholders.
 */
/**
 * Water surface material. Color is 0-255 per channel (engine-wide
 * convention; was 0-1 before v0.5).
 */
export function setSceneNodeWaterMaterial(
  handle: SceneNodeHandle,
  waveAmplitude: number, waveSpeed: number,
  r: number, g: number, b: number, a: number,
): boolean {
  return bloom_scene_set_material_water(handle, waveAmplitude, waveSpeed, r / 255, g / 255, b / 255, a / 255) !== 0;
}

export function addPointLight(
  x: number, y: number, z: number, range: number,
  r: number, g: number, b: number,
  intensity: number,
): void {
  bloom_add_point_light(x, y, z, range, r, g, b, intensity);
}

/**
 * Submit an unshadowed spot light for this frame: a cone from (x, y, z) along
 * the direction (need not be normalized), reaching `range` metres with the
 * point lights' fall-off. Cone values are full vertex angles in degrees; the
 * light fades from the inner cone to the outer one. `nearFade` (m, 0 = off)
 * brings the light in over that distance from the lamp (a headlamp throws its
 * light ahead, not onto what is right in front of it). `upperCutoffDegrees`
 * (below 89 to use it) cuts the light above that angle over the axis, in the
 * axis's vertical plane: a dipped headlight's flat top. Up to 32 a frame; cleared
 * with the other lights each frame. Headlights, torches, stage lights.
 */
export function addSpotLight(
  x: number, y: number, z: number,
  directionX: number, directionY: number, directionZ: number,
  range: number, innerConeDegrees: number, outerConeDegrees: number,
  r: number, g: number, b: number,
  intensity: number,
  nearFade: number = 0,
  upperCutoffDegrees: number = 90,
): void {
  bloom_add_spot_light(
    x, y, z,
    directionX, directionY, directionZ,
    range, innerConeDegrees, outerConeDegrees,
    r, g, b, intensity, nearFade, upperCutoffDegrees,
  );
}

/**
 * Submit a point light that must remain shadowed.
 *
 * Returns false when the active renderer cannot provide local virtual
 * shadows; no unshadowed replacement light is submitted in that case.
 * Call each frame, like addPointLight. More than 100 requests are accepted
 * on the high tier, while visibility and the shared page budget bound the
 * lights that are actually shaded.
 */
export function addShadowedPointLight(
  x: number, y: number, z: number, range: number,
  r: number, g: number, b: number,
  intensity: number,
): boolean {
  return bloom_add_shadowed_point_light(
    x, y, z, range, r, g, b, intensity,
  ) !== 0;
}

/**
 * Turn on shadows from local lights, or turn them off with `maxLights` 0.
 * They fall on the engine's own lit models (characters, props; EN-069) and on
 * surfaces drawn by custom material shaders that ask for them (see below).
 *
 * Up to `maxLights` (1 to 4) of the lights submitted with
 * `addPointLightWithShadow` get a cube of six depth maps, `resolution` texels
 * a side (0 = 512; 128 to 1024); the nearest to the camera win. Models drawn
 * by the engine's own shader need nothing more. A material
 * shader receives them by including `common/local_shadows.wgsl` and
 * multiplying a light's contribution by
 * `local_light_shadow(lightIndex, worldPos, normal)`. Needs `enableShadows()`.
 *
 * Returns false where the renderer does not carry the feature (mobile, web,
 * lower capability tiers): everything then draws as before.
 */
export function setLocalLightShadows(maxLights: number, resolution: number = 0): boolean {
  return bloom_set_local_light_shadows(maxLights, resolution) !== 0;
}

/**
 * `addPointLight`, plus a request that this light cast shadows (see
 * `setLocalLightShadows`). Call each frame. The light is always submitted:
 * without a shadow cube to spare, or where the feature is off, it is an
 * ordinary unshadowed point light. Meant for lights that stay put (a lamp):
 * what does not move around them is drawn once and kept.
 *
 * Returns true when shadows from local lights are switched on; the light may
 * still be one of those left without a cube this frame.
 */
export function addPointLightWithShadow(
  x: number, y: number, z: number, range: number,
  r: number, g: number, b: number,
  intensity: number,
): boolean {
  return bloom_add_point_light_with_shadow(
    x, y, z, range, r, g, b, intensity,
  ) !== 0;
}

/**
 * Submit a shadow-required spot light.
 *
 * The direction need not be normalized. Inner and outer cone values are full
 * vertex angles in degrees. Capable high-tier renderers use one perspective
 * page in the shared local-light VSM budget; unsupported paths return false
 * and never substitute an unshadowed light.
 */
export function addShadowedSpotLight(
  x: number, y: number, z: number,
  directionX: number, directionY: number, directionZ: number,
  range: number, innerConeDegrees: number, outerConeDegrees: number,
  r: number, g: number, b: number,
  intensity: number,
): boolean {
  return bloom_add_shadowed_spot_light(
    x, y, z,
    directionX, directionY, directionZ,
    range, innerConeDegrees, outerConeDegrees,
    r, g, b, intensity,
  ) !== 0;
}
