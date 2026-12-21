import { parallelMap } from 'perry/thread';
import { Color, Model, Vec3, Mat4, BoundingBox } from '../core/types';

// FFI declarations
declare function bloom_load_model(path: number): number;
declare function bloom_prefetch_model(path: number): number;
declare function bloom_set_model_cpu_geometry(keep: number): number;
declare function bloom_set_emissive_strength_honoured(on: number): number;
declare function bloom_unload_model(handle: number): void;
declare function bloom_draw_model(handle: number, x: number, y: number, z: number, scale: number, r: number, g: number, b: number, a: number): void;
declare function bloom_draw_model_rotated(handle: number, x: number, y: number, z: number, scale: number, rotY: number, colorPackedArgb: number): void;
declare function bloom_draw_model_transform16(
  handle: number,
  m0: number, m1: number, m2: number, m3: number,
  m4: number, m5: number, m6: number, m7: number,
  m8: number, m9: number, m10: number, m11: number,
  m12: number, m13: number, m14: number, m15: number,
  colorPackedArgb: number,
): void;
declare function bloom_set_model_foliage_wind(handle: number, amount: number): number;
declare function bloom_set_model_sheet_transmission(handle: number, amount: number): number;
declare function bloom_set_foliage_shadow_motion(on: number): number;
declare function bloom_set_cutout_edge_fade(full: number, none: number): number;
declare function bloom_set_cutout_env_specular(keep: number): number;
declare function bloom_request_virtual_geometry(): number;
declare function bloom_enable_virtual_geometry(poolMegabytes: number): number;
declare function bloom_model_attach_virtual_geometry(handle: number, path: number): number;
declare function bloom_draw_model_virtual_transform16(
  handle: number,
  m0: number, m1: number, m2: number, m3: number,
  m4: number, m5: number, m6: number, m7: number,
  m8: number, m9: number, m10: number, m11: number,
  m12: number, m13: number, m14: number, m15: number,
  colorPackedArgb: number,
): number;
declare function bloom_set_virtual_geometry_error_pixels(pixels: number): number;
declare function bloom_virtual_geometry_stat(which: number): number;
declare function bloom_set_virtual_geometry_proxy_error(relativeError: number): number;
declare function bloom_unload_model(handle: number): void;
declare function bloom_draw_cube(x: number, y: number, z: number, w: number, h: number, d: number, r: number, g: number, b: number, a: number): void;
declare function bloom_draw_cube_wires(x: number, y: number, z: number, w: number, h: number, d: number, r: number, g: number, b: number, a: number): void;
declare function bloom_draw_sphere(x: number, y: number, z: number, radius: number, r: number, g: number, b: number, a: number): void;
declare function bloom_draw_sphere_wires(x: number, y: number, z: number, radius: number, r: number, g: number, b: number, a: number): void;
declare function bloom_draw_cylinder(x: number, y: number, z: number, rt: number, rb: number, h: number, r: number, g: number, b: number, a: number): void;
declare function bloom_draw_cylinder_ex(x: number, y: number, z: number, rt: number, rb: number, h: number, slices: number, r: number, g: number, b: number, a: number): void;
declare function bloom_draw_plane(x: number, y: number, z: number, w: number, d: number, r: number, g: number, b: number, a: number): void;
declare function bloom_draw_grid(slices: number, spacing: number): void;
declare function bloom_set_draw_shadow_casting(on: number): number;
declare function bloom_set_draw_local_shadow_casting(on: number): number;
declare function bloom_set_draw_dissolve(d: number): number;
declare function bloom_draw_ray(ox: number, oy: number, oz: number, dx: number, dy: number, dz: number, r: number, g: number, b: number, a: number): void;
declare function bloom_gen_mesh_cube(w: number, h: number, d: number): number;
declare function bloom_gen_mesh_heightmap(imageHandle: number, sizeX: number, sizeY: number, sizeZ: number): number;
declare function bloom_load_shader(source: number): number;
declare function bloom_compile_material(source: number): number;
declare function bloom_compile_material_refractive(source: number): number;
declare function bloom_compile_material_transparent(source: number): number;
declare function bloom_compile_material_additive(source: number): number;
declare function bloom_compile_material_cutout(source: number): number;
declare function bloom_compile_material_instanced(source: number): number;
declare function bloom_create_instance_buffer(dataPtr: any, instanceCount: number): number;
declare function bloom_create_instance_buffer_scratch(instanceCount: number): number;
declare function bloom_create_instance_buffer_lod_scratch(instanceCount: number, start: number, end: number, minFraction: number, band: number, minDensity: number): number;
declare function bloom_submit_material_draw_instanced(material: number, meshHandle: number, meshIdx: number, instanceBuffer: number, instanceCount: number): void;
declare function bloom_destroy_instance_buffer(handle: number): void;
declare function bloom_create_planar_reflection(planeY: number, normalX: number, normalY: number, normalZ: number, resolution: number): number;
declare function bloom_set_material_reflection_probe(material: number, probe: number): number;
declare function bloom_set_material_texture_array(material: number, slot: number, array: number): number;
declare function bloom_set_material_shading_model(material: number, model: number): number;
declare function bloom_set_material_probe_visible(material: number, visible: number): number;
declare function bloom_set_material_casts_shadow(material: number, cascades: number, share: number, moves: number): number;
declare function bloom_set_material_foliage(material: number, transR: number, transG: number, transB: number, transAmount: number, wrapFactor: number): number;
declare function bloom_compile_material_from_file(path: number, bucketKind: number): number;
declare function bloom_set_material_params_scratch(handle: number, paramCount: number): number;
declare function bloom_material_figure(handle: number, begin: number): void;
declare function bloom_draw_material(material: number, meshHandle: number, meshIdx: number, x: number, y: number, z: number, scale: number, r: number, g: number, b: number, a: number): void;
declare function bloom_load_model_animation(path: number): number;
declare function bloom_instantiate_animation(src: number): number;
declare function bloom_free_animation(handle: number): number;
declare function bloom_update_model_animation(handle: number, animIndex: number, time: number, scale: number, px: number, py: number, pz: number, rotY: number): void;
declare function bloom_create_mesh(vertexPtr: number, vertexCount: number, indexPtr: number, indexCount: number): number;
declare function bloom_mesh_scratch_reset(): void;
declare function bloom_mesh_scratch_push_f32(v: number): void;
declare function bloom_mesh_scratch_push_u32(v: number): void;
declare function bloom_create_mesh_scratch(vertexCount: number, indexCount: number): number;
declare function bloom_set_ambient_light(r: number, g: number, b: number, intensity: number): number;
declare function bloom_set_directional_light(dx: number, dy: number, dz: number, r: number, g: number, b: number, intensity: number): number;
declare function bloom_set_procedural_sky(enabled: number, rayleighDensity: number, mieDensity: number, groundAlbedo: number): number;
declare function bloom_set_sun_direction(dx: number, dy: number, dz: number, intensity: number): number;
declare function bloom_gen_mesh_spline_ribbon(pointsPtr: number, pointCount: number, widthsPtr: number, widthCount: number): number;
declare function bloom_gen_mesh_spline_ribbon_scratch(pointCount: number, widthCount: number): number;
declare function bloom_get_model_mesh_count(handle: number): number;
declare function bloom_get_model_material_count(handle: number): number;
declare function bloom_get_model_bounds_min_x(handle: number): number;
declare function bloom_get_model_bounds_min_y(handle: number): number;
declare function bloom_get_model_bounds_min_z(handle: number): number;
declare function bloom_get_model_bounds_max_x(handle: number): number;
declare function bloom_get_model_bounds_max_y(handle: number): number;
declare function bloom_get_model_bounds_max_z(handle: number): number;

function makeModel(handle: number): Model {
  const mc = bloom_get_model_mesh_count(handle);
  const matc = bloom_get_model_material_count(handle);
  return { handle, meshCount: mc, materialCount: matc, transform: [1.0,0.0,0.0,0.0, 0.0,1.0,0.0,0.0, 0.0,0.0,1.0,0.0, 0.0,0.0,0.0,1.0] };
}

// OBJ parser (pure TypeScript)
function parseOBJ(text: string): { vertices: number[]; indices: number[] } | null {
  const positions: number[][] = [];
  const normals: number[][] = [];
  const texcoords: number[][] = [];
  const vertexMap = new Map<string, number>();
  const vertices: number[] = [];
  const indices: number[] = [];
  let vertexCount = 0;

  const lines = text.split('\n');
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (line.length === 0 || line[0] === '#') continue;

    const parts = line.split(/\s+/);
    const cmd = parts[0];

    if (cmd === 'v' && parts.length >= 4) {
      positions.push([parseFloat(parts[1]), parseFloat(parts[2]), parseFloat(parts[3])]);
    } else if (cmd === 'vn' && parts.length >= 4) {
      normals.push([parseFloat(parts[1]), parseFloat(parts[2]), parseFloat(parts[3])]);
    } else if (cmd === 'vt' && parts.length >= 3) {
      texcoords.push([parseFloat(parts[1]), parseFloat(parts[2])]);
    } else if (cmd === 'f') {
      // Triangulate face (fan from first vertex)
      const faceIndices: number[] = [];
      for (let j = 1; j < parts.length; j++) {
        const key = parts[j];
        if (vertexMap.has(key)) {
          faceIndices.push(vertexMap.get(key)!);
        } else {
          const segs = key.split('/');
          const pi = parseInt(segs[0]) - 1;
          const ti = segs.length > 1 && segs[1] !== '' ? parseInt(segs[1]) - 1 : -1;
          const ni = segs.length > 2 ? parseInt(segs[2]) - 1 : -1;

          const pos = pi >= 0 && pi < positions.length ? positions[pi] : [0, 0, 0];
          const norm = ni >= 0 && ni < normals.length ? normals[ni] : [0, 1, 0];
          const uv = ti >= 0 && ti < texcoords.length ? texcoords[ti] : [0, 0];

          // Format: x,y,z, nx,ny,nz, r,g,b,a, u,v (12 floats per vertex)
          vertices.push(pos[0], pos[1], pos[2]);
          vertices.push(norm[0], norm[1], norm[2]);
          vertices.push(1, 1, 1, 1); // white color
          vertices.push(uv[0], uv[1]);

          const idx = vertexCount;
          vertexCount++;
          vertexMap.set(key, idx);
          faceIndices.push(idx);
        }
      }

      // Fan triangulation
      for (let j = 2; j < faceIndices.length; j++) {
        indices.push(faceIndices[0], faceIndices[j - 1], faceIndices[j]);
      }
    }
  }

  if (vertexCount === 0) return null;
  return { vertices, indices };
}

declare function bloom_read_file(path: number): number;

/**
 * Free a loaded model's CPU + GPU resources. The FFI existed for years with
 * no TS wrapper, so nothing could ever call it — long-lived tools (the world
 * editor's project switching) leaked every model.
 */
export function unloadModel(model: Model): void {
  bloom_unload_model(model.handle);
}

/** Start reading a model file into the system's file cache on a background thread, so a later loadModel of it
 *  does not wait on the disk. Call it a while before the load (a scene or a phase early); it returns at once, keeps
 *  nothing in the engine, and the system may drop the pages again under memory pressure. A loose .gltf brings the
 *  buffers and images it names too. False where nothing can be read ahead (the web, or no thread). */
export function prefetchModel(path: string): boolean {
  return bloom_prefetch_model(path as any) !== 0;
}

/**
 * Whether models loaded from now on keep their static geometry on the CPU beside the GPU's (true, the default). False
 * saves about 60 bytes a vertex: each mesh goes to the GPU while its file loads, and its CPU copy is dropped at once.
 * Call it before the first load. What reads that copy then passes over such a mesh, and the log says so once: picking
 * (scenePick, scenePickAll), the path tracer, cutting a box out of a node, and on a device without ray queries the
 * bounced light (SSGI): no light bounces off such a mesh there, so leave the copies where a game has that on. With ray
 * queries, or with bounced light off, the picture is the same. Such meshes are also drawn one by one, not in the GPU's own batches, where a device
 * has those. Skinned and morphed meshes, cooked scenes and streamed worlds keep theirs. On a device without ray
 * queries (an Apple TV, most phones) the renderer's own copy of each skinned mesh that isn't morphed goes too, about
 * 100 bytes a vertex of every figure: register skin profiles (setSkinMaterialProfile) before loading the figures
 * there, as one registered later doesn't reach them (the log says so). False on the web, which ignores it.
 */
export function setModelCpuGeometry(keep: boolean): boolean {
  return bloom_set_model_cpu_geometry(keep ? 1 : 0) !== 0;
}

/**
 * Whether models loaded from now on multiply their glow (emissive factor) by the file's
 * KHR_materials_emissive_strength (true, the default). False reads every strength as 1, the look
 * from before the engine read it, for files whose strengths were never seen; the load report names
 * the extension as not honoured. Call it before loading. Applies to glTF files and cooked scenes
 * alike (a cooked scene keeps the strength apart, so the same cooked file serves both).
 */
export function setEmissiveStrengthHonoured(on: boolean): boolean {
  return bloom_set_emissive_strength_honoured(on ? 1 : 0) !== 0;
}

export function loadModel(path: string): Model {
  // Check for OBJ format
  const pathLower = (path as string).toLowerCase();
  if (pathLower.endsWith('.obj')) {
    const text: string = bloom_read_file(path as any) as any;
    if (text) {
      const parsed = parseOBJ(text);
      if (parsed) {
        return uploadMeshScratch(
          parsed.vertices, parsed.vertices.length / 12,
          parsed.indices, parsed.indices.length,
        );
      }
    }
    return makeModel(0);
  }

  const handle = bloom_load_model(path as any);
  return makeModel(handle);
}

export function drawModel(model: Model, position: Vec3, scale: number, tint: Color): void {
  bloom_draw_model(model.handle, position.x, position.y, position.z, scale, tint.r, tint.g, tint.b, tint.a);
}

/// Draw a model with a Y-axis rotation (radians). RGBA is packed into
/// a single f64 (ARGB byte order) to keep the FFI to 7 args, dodging
/// the Perry-ARM64 9th-arg quirk.
/**
 * Draw a model with a Y-axis rotation in DEGREES (engine-wide angle
 * convention, matching Camera2D.rotation and raylib; was radians before
 * v0.5). Tint components are 0-255.
 */
export function drawModelRotated(
  model: Model, position: Vec3, scale: number, rotY: number, tint: Color,
): void {
  // Color components are 0..255 ints (matching drawModel above).
  const a = (tint.a & 0xff) << 24;
  const r = (tint.r & 0xff) << 16;
  const g = (tint.g & 0xff) <<  8;
  const b =  tint.b & 0xff;
  // Use unsigned-shift-zero to keep the value positive when stored as f64.
  const packed = (a | r | g | b) >>> 0;
  bloom_draw_model_rotated(model.handle, position.x, position.y, position.z, scale, rotY * Math.PI / 180, packed);
}

/**
 * EN-039 — draw a model under a full column-major 4x4 transform, so an
 * immediate-mode draw can pitch and roll. `drawModelRotated` above can only
 * express a Y rotation: a held weapon cannot tilt with the aim, and neither can
 * a thrown prop or a debris chunk.
 *
 * `m16` is column-major (same layout as `setSceneNodeTransform16` and as
 * `mat4_*` in this engine — note the two conventions warning in the PT docs:
 * `mat4_multiply` is RAW). It carries translation and scale too, so this
 * REPLACES position/scale rather than combining with them.
 *
 * Skinned models are a no-op here on purpose: their joint matrices already bake
 * world orientation, so applying a model matrix on top double-transforms them.
 * Use `animUpdate` for those.
 *
 * Tint components are 0-255. RGBA packs into one f64 (ARGB byte order), as in
 * `drawModelRotated`.
 */
export function drawModelTransform(model: Model, m16: number[], tint: Color): void {
  const a = (tint.a & 0xff) << 24;
  const r = (tint.r & 0xff) << 16;
  const g = (tint.g & 0xff) <<  8;
  const b =  tint.b & 0xff;
  const packed = (a | r | g | b) >>> 0;
  bloom_draw_model_transform16(
    model.handle,
    m16[0], m16[1], m16[2], m16[3],
    m16[4], m16[5], m16[6], m16[7],
    m16[8], m16[9], m16[10], m16[11],
    m16[12], m16[13], m16[14], m16[15],
    packed,
  );
}

// ---------------------------------------------------------------------------
// Virtual geometry: dense static models drawn as streamed clusters, with the
// level of detail chosen per cluster on the GPU. See docs/virtualized-geometry.md.
//
//   requestVirtualGeometry();                 // before initWindow
//   initWindow(...);
//   enableVirtualGeometry();                  // page pool sized for the device
//   const house = loadModel('house.glb');
//   attachVirtualGeometry(house, 'house.bgeo');   // cooked from that same file
//   ... each frame: drawModelVirtual(house, matrix, WHITE)
//
// Every call returns false when it did nothing (an older device, the web, a
// missing archive), so a game falls back to `drawModelTransform`.
// ---------------------------------------------------------------------------

/**
 * Ask for the renderer to start in the mode virtual geometry is drawn through.
 * Call it BEFORE `initWindow`: the mode is fixed when the device is created.
 */
export function requestVirtualGeometry(): boolean {
  return bloom_request_virtual_geometry() !== 0;
}

/**
 * Create the page pool: `poolMegabytes` of GPU memory for the clusters in view
 * (clamped to the device's largest storage buffer). Without a size (or 0) the
 * device class sizes it (128 MB desktop and high, 96 mid, 64 low); a size
 * given wins on every device. Call after `initWindow`. False: not supported.
 */
export function enableVirtualGeometry(poolMegabytes: number = 0): boolean {
  return bloom_enable_virtual_geometry(poolMegabytes) !== 0;
}

/**
 * Give a loaded model its cooked archive (`bloom-cook geometry model.glb
 * model.bgeo --hierarchy-levels 8`). The archive must be cooked from the very
 * file the model was loaded from; anything else is refused.
 */
export function attachVirtualGeometry(model: Model, bgeoPath: string): boolean {
  return bloom_model_attach_virtual_geometry(model.handle, bgeoPath as any) !== 0;
}

/**
 * Draw one placement of a model through virtual geometry. `m16` is a
 * column-major model matrix as in `drawModelTransform`. The model's cut-out
 * and translucent parts are drawn by the ordinary renderer in the same call.
 * Returns false when the model has no archive attached.
 */
export function drawModelVirtual(model: Model, m16: number[], tint: Color): boolean {
  const a = (tint.a & 0xff) << 24;
  const r = (tint.r & 0xff) << 16;
  const g = (tint.g & 0xff) <<  8;
  const b =  tint.b & 0xff;
  const packed = (a | r | g | b) >>> 0;
  return bloom_draw_model_virtual_transform16(
    model.handle,
    m16[0], m16[1], m16[2], m16[3],
    m16[4], m16[5], m16[6], m16[7],
    m16[8], m16[9], m16[10], m16[11],
    m16[12], m16[13], m16[14], m16[15],
    packed,
  ) !== 0;
}

/**
 * The on-screen error, in pixels, at which finer clusters are brought in
 * (default 1; the device class sets 1.5 on mid and 2 on low phones and TVs).
 * Larger values draw coarser geometry and stream less. Once called, neither
 * the device class nor the quality governor changes it.
 */
export function setVirtualGeometryErrorPixels(pixels: number): boolean {
  return bloom_set_virtual_geometry_error_pixels(pixels) !== 0;
}

/**
 * Virtual clusters are drawn to the camera only; shadows and GI use a reduced
 * stand-in mesh cut from the same archive. This sets its geometric error as a
 * share of the model's size (default 0.002; 0 keeps every source triangle).
 * Call it before `attachVirtualGeometry`.
 */
export function setVirtualGeometryProxyError(relativeError: number): boolean {
  return bloom_set_virtual_geometry_proxy_error(relativeError) !== 0;
}

/** 0 resident bytes, 1 pool bytes, 2 resident pages, 3 instances last frame. */
export function virtualGeometryStat(which: number): number {
  return bloom_virtual_geometry_stat(which);
}

/**
 * Return the axis-aligned bounding box of a loaded model in its local
 * coordinate space. Computed once at load time from mesh vertex positions.
 *
 * Used by editors to:
 *   - size move/rotate/scale gizmos to the selected entity
 *   - auto-frame the camera on the current selection
 *   - snap placed entities onto terrain by the lowest vertex
 *   - build precise ray-pick colliders
 *
 * Returns a zero-sized box at the origin if the model handle is invalid.
 */
/**
 * Q9: Generate a ribbon mesh along a Catmull-Rom spline.
 * `points` is a flat array [x0,y0,z0, x1,y1,z1, ...] of control points.
 * `widths` has one width per control point.
 * Returns a Model whose mesh is a smooth triangle-strip ribbon.
 */
/**
 * Build a ribbon mesh that follows a Catmull-Rom spline through `points`
 * (flat x,y,z triples), with a per-point half-width from `widths`.
 *
 * Goes through the mesh scratch buffers — positions first, then widths — for
 * the same reason as `createMesh`: Perry 0.5.x will not pass a `number[]` into
 * an `i64` pointer param, which made the pointer form unreachable from TS.
 */
export function genMeshSplineRibbon(points: number[], widths: number[]): Model {
  const pointCount = Math.floor(points.length / 3);
  const widthCount = widths.length;
  if (pointCount < 2 || widthCount === 0) return makeModel(0);

  bloom_mesh_scratch_reset();
  for (let i = 0; i < pointCount * 3; i++) bloom_mesh_scratch_push_f32(points[i]);
  for (let i = 0; i < widthCount; i++) bloom_mesh_scratch_push_f32(widths[i]);

  const handle = bloom_gen_mesh_spline_ribbon_scratch(pointCount, widthCount);
  return makeModel(handle);
}

/** The model's bounds. A model still loading (loadModelAsync, before isModelReady) has none yet and reads as a
 *  box at the origin, as an unknown model does: place and cull with it only once it is ready. In debug builds,
 *  or with BLOOM_DEBUG_ASYNC=1, reading it early logs once per model. */
export function getModelBounds(model: Model): BoundingBox {
  return {
    min: {
      x: bloom_get_model_bounds_min_x(model.handle),
      y: bloom_get_model_bounds_min_y(model.handle),
      z: bloom_get_model_bounds_min_z(model.handle),
    },
    max: {
      x: bloom_get_model_bounds_max_x(model.handle),
      y: bloom_get_model_bounds_max_y(model.handle),
      z: bloom_get_model_bounds_max_z(model.handle),
    },
  };
}

/**
 * Whether the 3D draws that follow cast shadows: the primitives
 * (`drawCube`, `drawSphere`, `drawCylinder`, `drawPlane`, the wires,
 * `drawGrid`, `drawRay`) and models drawn with `drawModel*`. They are still
 * drawn and still receive shadows; only their shadow is left out. The
 * setting holds until it is changed and is reset to on at the start of
 * every frame. Scene nodes use `setSceneNodeCastShadow` instead.
 *
 *   setDrawShadowCasting(false);
 *   for (const d of drops) drawSphere(d.pos, 0.01, BLOOD);   // no shadows
 *   setDrawShadowCasting(true);
 *
 * Returns false when the renderer did not apply it.
 */
export function setDrawShadowCasting(on: boolean): boolean {
  return bloom_set_draw_shadow_casting(on ? 1 : 0) !== 0;
}

/**
 * Whether the immediate 3D draws that follow cast into the local lights'
 * shadow cubes (`addPointLightWithShadow`); they keep casting for the sun.
 * Reset to on every frame. Returns false when the renderer did not apply it.
 */
export function setDrawLocalShadowCasting(on: boolean): boolean {
  return bloom_set_draw_local_shadow_casting(on ? 1 : 0) !== 0;
}

/**
 * Dissolve subsequent skinned `drawModel` and `drawModelRotated` calls until
 * changed or reset to 0 (solid) at frame start. Bloom clamps finite values
 * to [-1, 1] and rounds to the nearest 1/32. Non-finite values become 0.
 *
 * As d falls from 1 to 0, round once so the two skinned models cover each
 * shared pixel exactly once. Rounding separately can leave gaps at ties.
 *
 *   const q = Math.round(d * 32) / 32;
 *   setDrawDissolve(q);
 *   drawModel(incoming, position, scale, tint);
 *   setDrawDissolve(q - 1);
 *   drawModel(outgoing, position, scale, tint);
 *   setDrawDissolve(0);
 *
 * Static draws, including `drawModelTransform`, carry the value in `misc.x`.
 * The usual desktop opaque depth prepass can keep them fully visible even
 * at -1 or 1. Static shadows stay whole.
 *
 * Skinned draws use `fade.y` alongside the automatic level fade in `fade.x`.
 * Either can discard a pixel. Skinned sun and lamp shadows disappear at -1
 * and 1 after rounding. Rays ignore both fades.
 *
 * Returns false when the renderer did not apply it.
 */
export function setDrawDissolve(d: number): boolean {
  return bloom_set_draw_dissolve(d) !== 0;
}

export interface DrawCubeOpts {
  rotationY?: number;
}

export function drawCube(position: Vec3, width: number, height: number, depth: number, color: Color, opts?: DrawCubeOpts): void {
  // Note: rotationY is accepted for API compatibility but applied only when native support exists
  bloom_draw_cube(position.x, position.y, position.z, width, height, depth, color.r, color.g, color.b, color.a);
}

export function drawCubeWires(position: Vec3, width: number, height: number, depth: number, color: Color): void {
  bloom_draw_cube_wires(position.x, position.y, position.z, width, height, depth, color.r, color.g, color.b, color.a);
}

export function drawSphere(position: Vec3, radius: number, color: Color): void {
  bloom_draw_sphere(position.x, position.y, position.z, radius, color.r, color.g, color.b, color.a);
}

export function drawSphereWires(position: Vec3, radius: number, color: Color): void {
  bloom_draw_sphere_wires(position.x, position.y, position.z, radius, color.r, color.g, color.b, color.a);
}

export function drawCylinder(position: Vec3, radiusTop: number, radiusBottom: number, height: number, color: Color, slices?: number): void {
  bloom_draw_cylinder(position.x, position.y, position.z, radiusTop, radiusBottom, height, color.r, color.g, color.b, color.a);
}

export function drawPlane(position: Vec3, width: number, depth: number, color: Color): void {
  bloom_draw_plane(position.x, position.y, position.z, width, depth, color.r, color.g, color.b, color.a);
}

export function drawGrid(slices: number, spacing: number): void {
  bloom_draw_grid(slices, spacing);
}

export function drawRay(origin: Vec3, direction: Vec3, color: Color): void {
  bloom_draw_ray(origin.x, origin.y, origin.z, direction.x, direction.y, direction.z, color.r, color.g, color.b, color.a);
}

export function genMeshCube(width: number, height: number, depth: number): Model {
  const handle = bloom_gen_mesh_cube(width, height, depth);
  return makeModel(handle);
}

export function genMeshHeightmap(imageHandle: number, sizeX: number, sizeY: number, sizeZ: number): Model {
  const handle = bloom_gen_mesh_heightmap(imageHandle, sizeX, sizeY, sizeZ);
  return makeModel(handle);
}

export function loadShader(wgslSource: string): number {
  return bloom_load_shader(wgslSource as any);
}

// Source flags also work in files and survive hot reload without a second FFI signature.
function impulseSource(source: string, readsImpulse: boolean): string {
  return readsImpulse ? "// bloom: reads_impulse\n" + source : source;
}

/// Phase 1c — compile a material against the shader ABI in
/// `native/shared/shaders/material_abi.wgsl`. Source may `#include`
/// the header and common helpers. Returns a handle (>0 on success, 0
/// on compile failure — errors log to stderr).
///
/// For CoR, pass `vertex.position` directly to `world_position_from_skinned`.
/// Materials compiled before the renderer caches its first CoR mesh receive
/// posed positions and an identity palette. If the shader changes the bind
/// position first or reads the palette directly, compile it after the first
/// `beginMaterialFigure(model)` with a loaded CoR model.
///
/// Pass readsImpulse to sample the trample field in either stage.
export function compileMaterial(wgslSource: string, readsImpulse: boolean = false): number {
  return bloom_compile_material(impulseSource(wgslSource, readsImpulse) as any);
}

/// Material profile — matches `FragmentProfile` in the engine's
/// material_pipeline. Opaque writes the full 4-MRT G-buffer;
/// Translucent writes a single HDR attachment with alpha blending.
export const PROFILE_OPAQUE = 0;
export const PROFILE_TRANSLUCENT = 1;

/// Compile a translucent refractive material with SceneInputs enabled.
/// Sample the pre-translucent scene colour via `scene_color_tex`.
export function compileRefractiveMaterial(wgslSource: string): number {
  return bloom_compile_material_refractive(wgslSource as any);
}

/// Compile a transparent material (profile=Translucent, bucket=
/// Transparent, reads_scene=false). Alpha-blended, sorted back-to-
/// front. No scene-colour sampling.
export function compileTransparentMaterial(wgslSource: string): number {
  return bloom_compile_material_transparent(wgslSource as any);
}

/// Compile an additive material (profile=Translucent, bucket=
/// Additive, reads_scene=false). Order-independent — use for
/// particle flares, weapon glows, spell effects.
export function compileAdditiveMaterial(wgslSource: string): number {
  return bloom_compile_material_additive(wgslSource as any);
}

/// Compile a material into the Cutout bucket: writes the full G-buffer
/// (so it casts/receives sun shadow + SSAO), but the fragment shader
/// is expected to call `discard` against `material.metal_rough.w`
/// (`MaterialFactors.alpha_cutoff`) to drop transparent texels. Use
/// for foliage cards, chain-link fences, leaf silhouettes. Rendered
/// double-sided (cull_mode=None) so foliage is visible from both
/// faces.
/// Pass readsImpulse to sample the trample field in either stage.
export function compileMaterialCutout(wgslSource: string, readsImpulse: boolean = false): number {
  return bloom_compile_material_cutout(impulseSource(wgslSource, readsImpulse) as any);
}

/// EN-001 — compile a material that draws via the instanced pipeline.
/// Per-instance data is uploaded once via `createInstanceBuffer` and
/// drawn via `drawMeshWithMaterialInstanced`. The game shader's
/// VertexInput must declare these locations IN ADDITION to the
/// standard 0..6 (see `material_abi.wgsl` for the canonical layout):
///
///   @location(7)  instance_pos:    vec3<f32>
///   @location(8)  instance_rot_y:  f32
///   @location(9)  instance_scale:  f32
///   @location(10) instance_tint:   vec4<f32>
///
/// The pipeline lives in the Opaque bucket (cuts opaque profile +
/// no scene-color reads). For the shooter's grass/foliage workload
/// this is the right default; future work can extend to other buckets.
/// Pass readsImpulse to sample the trample field in either stage.
export function compileMaterialInstanced(wgslSource: string, readsImpulse: boolean = false): number {
  return bloom_compile_material_instanced(impulseSource(wgslSource, readsImpulse) as any);
}

declare function bloom_compile_material_instanced_bucket(src: number, bucket: number, readsScene: number): number;

/// Wire values for `bloom_compile_material_instanced_bucket`. These differ
/// from Rust's Bucket discriminants. Use `compileRefractiveMaterial` for
/// refraction, which has no instanced wire value.
export const BUCKET_OPAQUE = 0;
export const BUCKET_CUTOUT = 1;
export const BUCKET_ADDITIVE = 2;
export const BUCKET_TRANSPARENT = 3;

/// EN-026/027 — instanced compile into a chosen bucket. `compileMaterialInstanced`
/// is opaque-only, which suits grass and suits nothing that blends: particles
/// want BUCKET_ADDITIVE, decals want BUCKET_CUTOUT (alpha-tested against the
/// atlas so they still write depth and receive shadow).
///
/// Set `readsScene` if the shader samples `scene_color_tex` / `scene_depth_tex`
/// — soft particles need it, and WITHOUT it the scene bind group is simply
/// absent from the pipeline layout and the shader fails validation when the
/// pipeline is created (not when it is written), which is a confusing way to
/// find out.
///
/// Fast-changing particles should also provide an optional second fragment
/// entry named `fs_reactive`. It returns the same HDR color as `fs_main` plus
/// authored 0..1 TAA rejection coverage:
///
///   @fragment
///   fn fs_reactive(in: VsOut) -> ReactiveTranslucentOut {
///     var out: ReactiveTranslucentOut;
///     out.hdr = particleColor(in);
///     out.reactive = in.alpha;
///     return out;
///   }
///
/// Only a submitted material with that entry activates the lazy R8 coverage
/// target. Existing shaders and frames containing only ordinary custom
/// translucency keep the original attachment topology and pipeline.
export function compileMaterialInstancedBucket(
  wgslSource: string, bucket: number, readsScene: boolean = false, readsImpulse: boolean = false,
): number {
  return bloom_compile_material_instanced_bucket(impulseSource(wgslSource, readsImpulse) as any, bucket, readsScene ? 1 : 0);
}

/// EN-001 — upload a flat per-instance buffer to the GPU. `data` is
/// laid out as 9 floats per instance:
///   [pos.x, pos.y, pos.z, rot_y, scale, tint.r, tint.g, tint.b, tint.a]
/// × instanceCount. Returns a handle to use with
/// `drawMeshWithMaterialInstanced`. The buffer is persistent across
/// frames; call `destroyInstanceBuffer` when the data is no longer
/// needed.
///
/// IMPORTANT: pass `instanceCount` derived from a literal-init array
/// length OR from a manually-tracked counter. Don't compute
/// `data.length / 9` if `data` was built via `.push()` — Perry's
/// `.length` reports the literal-init size, not the post-push count
/// (a Perry codegen bug — see `feedback_perry_array_push.md`).
export function createInstanceBuffer(data: number[], instanceCount: number): number {
  // Perry 0.5.x rejects JS arrays passed into i64 pointer params, so the
  // instance data goes through the all-f64 mesh scratch instead (same fix
  // as createMesh). 9 floats per instance; instance buffers are built once
  // at startup, so the per-float FFI calls are a one-time cost.
  bloom_mesh_scratch_reset();
  const n = instanceCount * 9;
  for (let i = 0; i < n; i++) bloom_mesh_scratch_push_f32(data[i]);
  return bloom_create_instance_buffer_scratch(instanceCount);
}

/// EN-060 — `createInstanceBuffer` with distance thinning, for a dense
/// static scatter (grass). Between `start` and `end` metres from the
/// camera the share of instances that is drawn falls from all of them to
/// `minFraction`; past `end` it stays there. `band` (0.05 to 0.3 is
/// sensible) is how gradually one instance goes: the slice of the field
/// that is part-way gone at any one distance. `minDensity` (instances per
/// square metre of ground, 0 for no limit) protects the places where the
/// scatter is sparse and each instance can be told apart: nothing is
/// thinned below that density, and ground at or under it is left alone.
///
/// This is only half of it. The MATERIAL has to shrink each instance away
/// before the engine stops drawing it, or the field thins in visible
/// tile-sized steps: `#include "common/instance_lod.wgsl"`, read the
/// per-instance rank and floor from `@location(11) instance_extra.xy`, and
/// pass `start`, `end`, `minFraction` and `band` to the shader as material
/// parameters. That file's
/// header is the recipe. With a material that does not do this, use
/// `createInstanceBuffer`.
///
/// Instances are stored in a different order than `createInstanceBuffer`
/// would store them, which changes nothing for opaque and cutout
/// materials (the only ones the thinning applies to).
export function createInstanceBufferLod(
  data: number[], instanceCount: number,
  start: number, end: number, minFraction: number, band: number, minDensity: number,
): number {
  bloom_mesh_scratch_reset();
  const n = instanceCount * 9;
  for (let i = 0; i < n; i++) bloom_mesh_scratch_push_f32(data[i]);
  return bloom_create_instance_buffer_lod_scratch(instanceCount, start, end, minFraction, band, minDensity);
}

/// EN-001 — draw `mesh` (a single primitive at `meshIdx`)
/// `instanceCount` times using `material`'s instanced pipeline. The
/// instance buffer is bound at vertex slot 1 and the engine emits a
/// single draw_indexed call. Per-draw model/MVP are identity / current
/// camera VP — per-instance pos/rot_y/scale dominate from the buffer.
/// Use beginMaterialFigure and endMaterialFigure around all the primitives
/// of one animated batch. Every instance in that batch shares its pose.
export function drawMeshWithMaterialInstanced(
  material: number, mesh: Model, meshIdx: number,
  instanceBuffer: number, instanceCount: number,
): void {
  bloom_submit_material_draw_instanced(
    material, mesh.handle, meshIdx, instanceBuffer, instanceCount,
  );
}

/// EN-001 — release the GPU memory backing an instance buffer
/// returned by `createInstanceBuffer`. Safe to call with handle 0
/// (no-op).
export function destroyInstanceBuffer(handle: number): void {
  bloom_destroy_instance_buffer(handle);
}

/// EN-011 — create a planar reflection probe. Each frame, the engine
/// renders the world (minus excluded materials) from a mirror camera
/// across the given plane into an HDR RT, bound at `@group(2)
/// @binding(12)` on materials that opt in via
/// `setMaterialReflectionProbe`.
///
/// Use for water surfaces where the static `env_tex` sky reflection
/// isn't enough — the planar reflection captures the actual scene
/// geometry (trees, bridges) reflected on the water plane, with
/// wave-normal wobble applied by the material's WGSL.
///
/// Arguments:
///   - `planeY` — world-space Y offset of the reflective plane
///   - `normalX/Y/Z` — plane normal (typically (0,1,0) for water)
///   - `resolution` — square texture side in pixels; pass 0 to
///     default to half the swapchain width
///
/// Returns a 1-based probe handle (0 on failure).
///
/// V1 limits: one probe per plane, repainted every frame, hardcoded
/// exclude list (materials linked to a probe never appear in their
/// own reflection — the water plane doesn't show up in itself).
/// Future: cull-mode flip for correct front-face winding (V1 leaves
/// pipelines' compiled cull mode in place; the artifact is mostly
/// hidden for typical horizontal-water-from-above viewpoints).
///
/// WGSL pattern in a water material:
///   ```wgsl
///   let screen_uv = clip_position.xy / vec2<f32>(frame.screen_resolution);
///   let perturb = wave_normal.xz * 0.05;
///   let refl = textureSample(planar_reflection_tex,
///                            planar_reflection_samp,
///                            screen_uv + perturb).rgb;
///   ```
export function createPlanarReflection(
  planeY: number,
  normalX: number, normalY: number, normalZ: number,
  resolution: number,
): number {
  return bloom_create_planar_reflection(planeY, normalX, normalY, normalZ, resolution);
}

/// EN-011 — link `material` to a planar reflection probe (handle
/// returned by `createPlanarReflection`). The probe's RT is bound at
/// `@group(2) @binding(12)` on subsequent draws. Pass `probe = 0` to
/// unlink and revert to the default 1×1 black texture.
///
/// Materials linked to any probe are automatically excluded from
/// every probe's render — the water surface doesn't reflect itself.
export function setMaterialReflectionProbe(material: number, probe: number): boolean {
  return bloom_set_material_reflection_probe(material, probe) !== 0;
}

/// Whether this material's draws render into planar-reflection probes
/// (default true). Turn off for content that is sub-pixel at probe
/// resolution — e.g. an instanced grass field in a 512-px water probe —
/// where it costs full vertex + raster work and contributes nothing
/// resolvable to the reflection.
export function setMaterialProbeVisible(material: number, visible: boolean): boolean {
  return bloom_set_material_probe_visible(material, visible ? 1 : 0) !== 0;
}

/// Let an instanced material (`compileMaterialInstanced`) cast into the
/// sun's shadow, which it does not by itself. `cascades`: how many of the
/// three shadow maps, counted from the camera, it goes into: 0 switches
/// it off, 1 is near the camera only, 3 is all of them, the far layer of
/// `setFarShadow` included. `share` (0 to 1): the part of its instances
/// that casts. It applies to buffers large enough to be tiled, and only
/// `createInstanceBufferLod` buffers are thinned evenly. `moves`: the
/// material sways, so its shadow is redrawn every frame in the first
/// map; without it, and in the other maps, it stands still and costs
/// nothing while the camera does. Impulse readers update in every
/// selected cascade because the field changes even in still air.
///
/// The shadow is drawn with the material's own vertex shader, which must
/// use `view.view_proj` (not `draw.mvp`). Where the shader discards, its
/// fragment shader runs too: give it a short
/// `@fragment fn fs_shadow(in: VsOut) { if (...) { discard; } }` with the
/// cut-out alone. False for a material that can't cast: see-through, one
/// that reads the scene, or not instanced (those cast already).
export function setMaterialCastsShadow(
  material: number, cascades: number, share: number, moves: boolean,
): boolean {
  return bloom_set_material_casts_shadow(material, cascades, share, moves ? 1 : 0) !== 0;
}

/// EN-014 — slot indices for `setMaterialTextureArray`.
export const TEXTURE_ARRAY_ALBEDO = 0;
export const TEXTURE_ARRAY_NORMAL = 1;
export const TEXTURE_ARRAY_MR     = 2;

/// EN-014 — create a 2D texture array from a flat RGBA8 byte buffer.
/// All `layerCount` layers must share the same `width × height` (wgpu
/// requires uniform extent for D2Array). The buffer holds each layer
/// back-to-back: byte[0..(W·H·4)] = layer 0, byte[W·H·4..2·W·H·4] =
/// layer 1, and so on. Layer count is capped at 16 in V1.
///
/// Returns a 1-based handle (0 on failure: zero count, zero extent,
/// or short buffer). Pair with `setMaterialTextureArray` to bind to
/// one of three slots (albedo / normal / MR) on a terrain material;
/// the WGSL fragment samples the array via:
///   ```wgsl
///   let albedo = textureSample(albedo_array, albedo_array_samp,
///                              uv_world_xz, layer_idx);
///   ```
///
/// IMPORTANT: pass `dataLen` and `layerCount` derived from manually-
/// tracked counters — NOT `bytes.length` if `bytes` was built via
/// `.push()` — Perry's `.length` reports the literal-init size, not
/// the post-push count. (See `feedback_perry_array_push.md`.)
export function createTextureArray(
  bytes: number[], dataLen: number,
  width: number, height: number, layerCount: number,
): number {
  // Routes through the all-f64 mesh scratch (like createTextureArrayFromTexels):
  // the raw *const u8 FFI is uncallable from Perry (number[] into an i64 pointer
  // param throws). `bytes` is RGBA8 back-to-back, so pack each 4 bytes into one
  // u32 the scratch consumer expects. SRGB / 1 mip to match the V1 semantics.
  bloom_mesh_scratch_reset();
  const texelCount = dataLen / 4;
  for (let i = 0; i < texelCount; i = i + 1) {
    const b = i * 4;
    bloom_mesh_scratch_push_u32(
      bytes[b] | (bytes[b + 1] << 8) | (bytes[b + 2] << 16) | (bytes[b + 3] << 24),
    );
  }
  return bloom_create_texture_array_scratch(
    width, height, layerCount, TEX_ARRAY_FORMAT_SRGB, 1,
  );
}

/// EN-014 V2 — texture-array pixel format codes for `createTextureArrayEx`.
///   `TEX_ARRAY_FORMAT_SRGB`   (0) → Rgba8UnormSrgb (albedo / colour textures)
///   `TEX_ARRAY_FORMAT_LINEAR` (1) → Rgba8Unorm (normal / MR / data textures —
///     mandatory for normal maps so the GPU doesn't sRGB-decode the encoded
///     data and silently corrupt the channels).
export const TEX_ARRAY_FORMAT_SRGB:   number = 0;
export const TEX_ARRAY_FORMAT_LINEAR: number = 1;

/// EN-014 V2 — create a texture array with explicit format + mip control.
///
/// `format`:
///   `TEX_ARRAY_FORMAT_SRGB`   (0) → Rgba8UnormSrgb (albedo / colour)
///   `TEX_ARRAY_FORMAT_LINEAR` (1) → Rgba8Unorm (normal / MR / data)
///
/// `mipLevels`:
///   `1` → no mips (matches V1 `createTextureArray`; data is just mip 0)
///   `0` → auto-generate `floor(log2(max(w,h))) + 1` levels, filled by
///         point-downsample copies. V2.5 follow-up will upgrade to a
///         render-pass box filter for higher-quality minification.
///   `N` (N > 1) → not yet supported in V2; treated as auto-generate.
///
/// Backwards compatible: `createTextureArray` (no Ex) stays available
/// and is equivalent to `createTextureArrayEx(.., TEX_ARRAY_FORMAT_SRGB, 1)`.
export function createTextureArrayEx(
  bytes: number[], dataLen: number,
  width: number, height: number, layerCount: number,
  format: number, mipLevels: number,
): number {
  // Same scratch reroute as createTextureArray, with explicit format + mips.
  bloom_mesh_scratch_reset();
  const texelCount = dataLen / 4;
  for (let i = 0; i < texelCount; i = i + 1) {
    const b = i * 4;
    bloom_mesh_scratch_push_u32(
      bytes[b] | (bytes[b + 1] << 8) | (bytes[b + 2] << 16) | (bytes[b + 3] << 24),
    );
  }
  return bloom_create_texture_array_scratch(width, height, layerCount, format, mipLevels);
}

declare function bloom_create_texture_array_scratch(
  width: number, height: number, layerCount: number, format: number, mipLevels: number,
): number;

/// EN-049 — build a texture array from data you computed, not from files.
///
/// `createTextureArray`/`createTextureArrayEx` originally took a `*const u8`,
/// which the manifest must declare `i64` — and Perry cannot pass a `number[]`
/// to an i64 param ("Expected safe integer for native i64 parameter"). They now
/// reroute through this same scratch path internally (repacking their RGBA8
/// bytes into packed u32s), so they are callable again; this entry point is the
/// direct one when your data is already packed u32-per-texel — e.g. a terrain
/// splat map computed at load out of the world file, with no file to point at.
///
/// So the payload goes through the mesh scratch buffer, exactly as
/// `updateSceneNodeGeometry` already does for vertices. `texels` is one PACKED
/// u32 per texel — `r | g<<8 | b<<16 | a<<24`, each channel 0..255 — so a 128²
/// map is 16,384 FFI calls, not 65,536. Layers are back-to-back, layer 0 first.
///
/// Load-time only. It is linear in the texel count and crosses the FFI once per
/// texel; do not put it on a frame path.
export function createTextureArrayFromTexels(
  texels: number[], texelCount: number,
  width: number, height: number, layerCount: number,
  format: number = TEX_ARRAY_FORMAT_LINEAR, mipLevels: number = 1,
): number {
  bloom_mesh_scratch_reset();
  for (let i = 0; i < texelCount; i = i + 1) bloom_mesh_scratch_push_u32(texels[i]);
  return bloom_create_texture_array_scratch(width, height, layerCount, format, mipLevels);
}

declare function bloom_create_texture_array_from_files(paths: number, format: number, mipLevels: number): number;

/// EN-014 V3 — build a texture array by naming the files, letting the engine
/// decode them.
///
/// Prefer this to `createTextureArray`: that one asks the caller to marshal
/// every texel across the FFI (a 6-layer 256² array is 1.5 M numbers), which is
/// both slow and exactly the call shape Perry's array bridge handles worst.
/// Here the only thing crossing is a path list, parsed once at load — never on
/// a frame path (perry-quirks #5).
///
/// All layers must share dimensions; the first file's size wins and mismatched
/// ones are skipped with a warning. Layer index = position in the list, so the
/// ORDER IS AN ABI — shaders index by it. Returns 0 if nothing decoded.
///
/// For large layers, cook them and use `loadTextureArray`: a quarter of the
/// memory, and no mips to build at load.
export function createTextureArrayFromFiles(
  paths: string[],
  format: number = TEX_ARRAY_FORMAT_SRGB,
  mipLevels: number = 1,
): number {
  // Join rather than pass an array: one string is one pointer, and the engine
  // splits it. Building the joined string with an explicit loop keeps clear of
  // Perry's `.push()`/`.length` foot-gun.
  let joined = '';
  for (let i = 0; i < paths.length; i = i + 1) {
    if (i > 0) joined = joined + ',';
    joined = joined + paths[i];
  }
  return bloom_create_texture_array_from_files(joined as any, format, mipLevels);
}

declare function bloom_load_texture_array(path: number): number;

/// Load a texture array that `bloom-cook texture-array <path> <layer>...`
/// wrote. The layers stay block-compressed on the GPU, a quarter of RGBA8's
/// memory, and come with their mips. Colour or linear data, and the order of
/// the layers, were settled by the cooker.
///
/// `path` is the name given to the cooker, without an ending:
/// `loadTextureArray('assets/terrain/albedo')`. The cooker writes one file per
/// block family, `albedo.bc.ktx2` and `albedo.astc.ktx2`, and the engine reads
/// the one the device can sample: BC on desktop GPUs, ASTC on phones and
/// tablets. Ship both in a web package, where the browser's device decides.
///
/// Normal maps cooked with `--normal-xy` hold x and y only. The material gets
/// the normal with `normal_from_xy(texel)` from `common/normal_xy.wgsl`, or x
/// and y alone with `normal_xy(texel)`.
///
/// If only the other family was shipped, the engine decodes it on the CPU at
/// half the resolution, which takes the same memory, and logs which file is
/// missing.
///
/// Returns a 1-based handle for `setMaterialTextureArray`, or 0 if no file was
/// found or it is no cooked array; the log says which.
export function loadTextureArray(path: string): number {
  return bloom_load_texture_array(path as any);
}

declare function bloom_set_texture_array_anisotropy(samples: number): number;

/// How many samples a material's texture arrays take where their footprint is
/// longer than it is wide, as on ground seen at a low angle: 1, 2, 4, 8 or 16.
/// More keeps such ground sharp in the distance and costs GPU time there.
///
/// `setQualityPreset` sets it (see docs/quality-presets.md), so call this
/// after it. Without a preset it is 1. Returns false where it does nothing.
export function setTextureArrayAnisotropy(samples: number): boolean {
  return bloom_set_texture_array_anisotropy(samples) !== 0;
}

/// EN-014 — link a texture-array handle to a material at one of three
/// slots: `TEXTURE_ARRAY_ALBEDO` (binding 14), `TEXTURE_ARRAY_NORMAL`
/// (binding 15), `TEXTURE_ARRAY_MR` (binding 16). Pass `array = 0` to
/// revert the slot to the engine's 1×1×1 stub.
///
/// Materials don't need to bind every slot — the stub is safe to
/// sample. A common pattern is to bind only `TEXTURE_ARRAY_ALBEDO`
/// for a non-PBR splat-mapped terrain.
export function setMaterialTextureArray(material: number, slot: number, array: number): boolean {
  return bloom_set_material_texture_array(material, slot, array) !== 0;
}

/// EN-012 — shading-model selectors. Pass to `setMaterialShadingModel`.
export const SHADING_MODEL_DEFAULT_LIT = 0;
export const SHADING_MODEL_FOLIAGE     = 1;
export const SHADING_MODEL_SUBSURFACE  = 2;   // V2 stub — currently behaves as default lit

/// EN-012 — switch a material's shading model. The game shader is
/// responsible for branching on `material.shading_model.x` and calling
/// either standard PBR or `shade_foliage` (wrap-lambert + transmission)
/// from `common/pbr.wgsl`. The engine just exposes the slot.
///
/// V1 limitation: SSAO doesn't half-strength on backfaces — the
/// G-buffer doesn't carry an isFrontFace channel today. Documented as a
/// follow-up requirement on the EN-012 ticket.
export function setMaterialShadingModel(material: number, model: number): boolean {
  return bloom_set_material_shading_model(material, model) !== 0;
}

/// EN-012 — set the foliage shading parameters for a material. Only
/// takes effect when `shading_model == SHADING_MODEL_FOLIAGE`.
///
/// `transmissionR/G/B`: rgb tint for back-lit foliage (1,1,1 = neutral).
/// `transmissionAmount`: the leaf's diffuse transmission as a share of a
///   grass blade's (`LEAF_GRASS_THROUGH`): 1 a grass blade, 0.25 about an
///   olive leaf, 0 none (`shade_foliage` in shaders/common/pbr.wgsl).
/// `wrapFactor`: no longer used (the light through the leaf replaced the
///   wrap); kept so callers need not change.
export function setMaterialFoliage(
  material: number,
  transmissionR: number, transmissionG: number, transmissionB: number,
  transmissionAmount: number, wrapFactor: number,
): boolean {
  return bloom_set_material_foliage(material, transmissionR, transmissionG, transmissionB, transmissionAmount, wrapFactor) !== 0;
}

/**
 * Phase 6 — file-backed material compile with hot reload. Reads the
 * WGSL from disk, compiles it, and registers the path with the
 * engine's hot-reload watcher. Editing the file while the game is
 * running re-compiles the pipeline and replaces it in place — the
 * material handle stays valid; existing draws automatically pick up
 * the new shader on the next frame.
 *
 * Failures during reload (parse error, validation) keep the previous
 * pipeline running; the error is logged but doesn't crash the game.
 *
 * `bucket` selects the same presets as the dedicated compile* APIs:
 *   'opaque' | 'cutout' | 'transparent' | 'refractive' | 'additive'
 */
export function compileMaterialFromFile(
  path: string,
  bucket: 'opaque' | 'cutout' | 'transparent' | 'refractive' | 'additive',
): number {
  const kind = bucket === 'opaque'      ? 0
             : bucket === 'transparent' ? 1
             : bucket === 'refractive'  ? 2
             : bucket === 'additive'    ? 3
             :                            4; // cutout
  return bloom_compile_material_from_file(path as any, kind);
}

/**
 * Phase 5 — material descriptor loader. Compiles a material from
 * a typed descriptor in one call:
 *   - resolves `shader` via `compileMaterialFromFile` (gets hot
 *     reload)
 *   - applies `params` via `setMaterialParams` if provided
 *
 * Returns the material handle (0 on failure).
 *
 * Why a typed object instead of a JSON string: Perry's runtime
 * `JSON.parse` mishandles array `.length`, so a JSON-string variant
 * would force every game to roll its own parser. Games that DO
 * want JSON-on-disk should preprocess at build time (see
 * `shooter/tools/build-world.ts` for the pattern) and emit a TS
 * module that calls `loadMaterial` with literal descriptors.
 */
export interface MaterialDesc {
  shader: string;
  bucket: 'opaque' | 'cutout' | 'transparent' | 'refractive' | 'additive';
  params?: number[];
}

export function loadMaterial(desc: MaterialDesc): number {
  const handle = compileMaterialFromFile(desc.shader, desc.bucket);
  if (handle > 0 && desc.params) {
    // Params go through the all-f64 mesh scratch, same as setMaterialParams:
    // the raw pointer variant (bloom_set_material_params) is not in the FFI
    // manifest, so Perry silently no-ops it, and it also hits the
    // number[]-into-i64-pointer bug. The _scratch path avoids both.
    const p = desc.params;
    if (p.length > 0) {
      bloom_mesh_scratch_reset();
      for (let i = 0; i < p.length; i++) bloom_mesh_scratch_push_f32(p[i]);
      bloom_set_material_params_scratch(handle, p.length);
    }
  }
  return handle;
}

/**
 * Share one queued pose and its morph weights across a CoR figure's draws. Use one scope per
 * figure even at identical transforms. A skinned drawModel call or the first weighted primitive
 * calling `world_position_from_skinned` takes the pose. Mix materials, repeat or reorder primitives,
 * or draw instanced or tiled batches. All instances share the pose. Close the scope this frame
 * before opening another for this model. Ordinary models ignore scopes and leave the queue alone.
 *
 *     beginMaterialFigure(hero);
 *     drawMeshWithMaterial(body, hero, position, scale, tint, 0);
 *     drawMeshWithMaterial(coat, hero, position, scale, tint, 1);
 *     endMaterialFigure(hero);
 */
export function beginMaterialFigure(mesh: Model): void {
  bloom_material_figure(mesh.handle, 1);
}

/// Close this figure before drawing the next one with the same model.
export function endMaterialFigure(mesh: Model): void {
  bloom_material_figure(mesh.handle, 0);
}

/// Draw a mesh with a material. `mesh` must be a Model created via
/// `createMesh` or `loadModel`. Transform is a position + uniform
/// scale; tint is an RGBA color multiplied into PerDraw.model_tint.
/// `meshIdx` selects which primitive of a multi-mesh GLB to draw —
/// default 0 for single-mesh models. Use drawModelWithMaterial for one
/// material or beginMaterialFigure and endMaterialFigure for several.
/// Outside a scope, increasing indices at the same placement or in the
/// same instance buffer or tile class share a pose. Restarting the indices
/// starts a figure.
export function drawMeshWithMaterial(
  material: number, mesh: Model,
  position: Vec3, scale: number, tint: Color,
  meshIdx: number = 0,
): void {
  bloom_draw_material(
    material, mesh.handle, meshIdx,
    position.x, position.y, position.z, scale,
    tint.r, tint.g, tint.b, tint.a,
  );
}

/// Draw every primitive of a multi-mesh GLB with the same material.
/// Convenience wrapper around `drawMeshWithMaterial` that loops
/// 0..mesh.meshCount internally.
export function drawModelWithMaterial(
  material: number, mesh: Model,
  position: Vec3, scale: number, tint: Color,
): void {
  for (let i = 0; i < mesh.meshCount; i = i + 1) {
    bloom_draw_material(
      material, mesh.handle, i,
      position.x, position.y, position.z, scale,
      tint.r, tint.g, tint.b, tint.a,
    );
  }
}

export function loadModelAnimation(path: string): number {
  return bloom_load_model_animation(path as any);
}

/// EN-055 — a fresh animation INSTANCE (own mixer, own joint matrices) over
/// an already-loaded clip set. The parsed keyframe data is shared, so a crowd
/// of N characters costs one GLB parse + N cheap instances instead of N
/// parses. Returns 0 if `src` is not a live animation handle.
export function instantiateAnimation(src: number): number {
  return bloom_instantiate_animation(src);
}

/**
 * Let an animation go: an instance from instantiateAnimation, or a clip set from loadModelAnimation (instances made
 * from it keep working). Frees its mixer and joint state and what the renderer keeps for it: the last pose for motion
 * vectors, the last morph weights and its morphed vertex buffers. Do not use the handle afterwards. True when it was
 * live.
 */
export function freeAnimation(handle: number): boolean {
  return bloom_free_animation(handle) !== 0;
}

export function updateModelAnimation(handle: number, animIndex: number, time: number, scale: number, px: number, py: number, pz: number, rotY: number): void {
  bloom_update_model_animation(handle, animIndex, time, scale, px, py, pz, rotY);
}

// ---- EN-028: animation mixer -----------------------------------------------
// The single-clip `updateModelAnimation` above stays for callers that drive
// their own clip clock. The mixer below owns the clock instead, which is what
// makes crossfades possible at all: a fade needs the *outgoing* clip to keep
// advancing, and a caller that only passes one time value cannot express that.
//
// Typical use, per model per frame:
//   animPlay(h, moving ? CLIP_WALK : CLIP_IDLE, 0.15);   // idempotent
//   animSetLayer(h, attacking ? CLIP_ATTACK : -1, 1, spineJoint);
//   animUpdate(h, dt, scale, x, y, z, yaw);

declare function bloom_anim_play(handle: number, clip: number, fade: number, speed: number, looping: number): void;
declare function bloom_anim_set_layer(handle: number, clip: number, weight: number, maskRoot: number, speed: number, looping: number): void;
declare function bloom_anim_set_root_motion(handle: number, on: number): void;
declare function bloom_anim_update(handle: number, dt: number, scale: number, px: number, py: number, pz: number, rotY: number): void;
declare function bloom_anim_update_matrix(handle: number, dt: number, m0: number, m1: number, m2: number, m3: number, m4: number, m5: number, m6: number, m7: number, m8: number, m9: number, m10: number, m11: number, m12: number, m13: number, m14: number, m15: number): void;
declare function bloom_anim_finished(handle: number): number;
declare function bloom_anim_clip_duration(handle: number, clip: number): number;
declare function bloom_anim_root_delta(handle: number, axis: number): number;
declare function bloom_anim_set_blend(handle: number, slot: number, clip: number, weight: number): void;
declare function bloom_anim_set_joint_rotation(handle: number, slot: number, joint: number, ax: number, ay: number, az: number, angle: number): void;
declare function bloom_anim_set_ik(handle: number, slot: number, endJoint: number, tx: number, ty: number, tz: number, weight: number, keepRot: number): void;
declare function bloom_anim_set_ik_pole(handle: number, slot: number, px: number, py: number, pz: number, on: number): void;
declare function bloom_anim_set_blend_sync(handle: number, slot: number, of: number, phase: number, cycles: number): void;
declare function bloom_anim_set_clip_rate(handle: number, slot: number, clip: number, rate: number): void;
declare function bloom_anim_set_foot_place(handle: number, dt: number, scale: number, px: number, py: number, pz: number, rotY: number): void;
declare function bloom_anim_set_foot_lock(handle: number, slot: number, endJoint: number, planted: number, maxDist: number, blend: number, lift: number): void;
declare function bloom_anim_set_foot_pivot(handle: number, slot: number, twist: number): void;
declare function bloom_anim_joint_info(handle: number, joint: number, which: number): number;
declare function bloom_anim_time(handle: number, which: number): number;
declare function bloom_anim_seek(handle: number, which: number, t: number): void;
declare function bloom_anim_restart(handle: number, fade: number): void;
declare function bloom_model_find_joint(handle: number, name: number): number;
declare function bloom_model_joint_world(handle: number, joint: number, comp: number): number;

/// Transition the base track to `clip` over `fade` seconds. Safe to call every
/// frame with the clip you *want* — re-requesting the clip already playing is
/// a no-op, so callers don't have to track edges. To play the current clip
/// again use `animRestart`; to start it part way in, `animSeek` after this.
export function animPlay(handle: number, clip: number, fade: number = 0.15, speed: number = 1.0, looping: boolean = true): void {
  bloom_anim_play(handle, clip, fade, speed, looping ? 1 : 0);
}

/// Drive the subtree below `maskRoot` (a joint index — see `findJoint`) from a
/// second clip at `weight`. Pass clip = -1 to switch the layer off. This is how
/// a character attacks while still walking.
export function animSetLayer(handle: number, clip: number, weight: number, maskRoot: number, speed: number = 1.0, looping: boolean = false): void {
  bloom_anim_set_layer(handle, clip, weight, maskRoot, speed, looping ? 1 : 0);
}

/// Opt in to authored root motion. Off by default: with it on, the pose stops
/// carrying the root translation and you must feed `animRootDelta` to your
/// character controller, or the model animates in place.
export function animSetRootMotion(handle: number, on: boolean): void {
  bloom_anim_set_root_motion(handle, on ? 1 : 0);
}

/// Advance all clocks on this model and upload the blended pose. One call per
/// model per frame, in place of `updateModelAnimation`.
export function animUpdate(handle: number, dt: number, scale: number, px: number, py: number, pz: number, rotY: number): void {
  bloom_anim_update(handle, dt, scale, px, py, pz, rotY);
}

/// `animUpdate` for a character carried by something that pitches and rolls
/// (a driver in a car): `m16` is the full column-major model matrix that
/// places the character, in place of scale, position and a turn about Y.
/// IK targets and `jointWorld` stay in the character's own model space.
export function animUpdateMatrix(handle: number, dt: number, m16: number[]): void {
  bloom_anim_update_matrix(handle, dt,
    m16[0], m16[1], m16[2], m16[3], m16[4], m16[5], m16[6], m16[7],
    m16[8], m16[9], m16[10], m16[11], m16[12], m16[13], m16[14], m16[15]);
}

/// True once a non-looping clip has run past its end — the death/attack
/// one-shot query.
export function animFinished(handle: number): boolean {
  return bloom_anim_finished(handle) !== 0;
}

export function animClipDuration(handle: number, clip: number): number {
  return bloom_anim_clip_duration(handle, clip);
}

/// Root-motion translation applied by the last `animUpdate`, in model space.
export function animRootDelta(handle: number, axis: number): number {
  return bloom_anim_root_delta(handle, axis);
}

// ---- EN-064: the procedural rig over the mixer -----------------------------------
// Everything below is per-instance state: set it when it changes (or every
// frame, it is five numbers) and `animUpdate` applies it after the masked
// layer. All positions and axes are MODEL space, the space `jointWorld`
// reports: undo the scale / position / yaw you hand to `animUpdate` first.

/// Mix a second, third or fourth clip into the base clip. `slot` is 0..2;
/// `weight` is that clip's share (the base keeps 1 minus the sum). Partners
/// are sampled at the base clip's PHASE, so a strafe and a forward walk of
/// different lengths stay in step. `clip = -1` or `weight = 0` frees the slot.
export function animSetBlend(handle: number, slot: number, clip: number, weight: number): void {
  bloom_anim_set_blend(handle, slot, clip, weight);
}

/// Turn one joint, and with it everything below it, by `angle` radians about
/// a model-space axis, after the clips are sampled. `slot` is 0..31 and slots
/// apply in order, so list a chain root first (spine, spine1, spine2 for an
/// aim offset). `joint = -1` frees the slot.
export function animSetJointRotation(handle: number, slot: number, joint: number, ax: number, ay: number, az: number, angle: number): void {
  bloom_anim_set_joint_rotation(handle, slot, joint, ax, ay, az, angle);
}

/// Two-bone IK. `endJoint` is the hand or foot; its parent and grandparent
/// bend so it lands on the model-space target. `slot` is 0..3 (two hands and
/// two feet, say; they are solved in slot order). `weight`
/// blends from the animated position to the target. With `keepEndRotation`
/// the end joint keeps the model-space rotation the clip gave it instead of
/// turning with the arm. `endJoint = -1` or `weight = 0` switches it off.
export function animSetIK(handle: number, slot: number, endJoint: number, tx: number, ty: number, tz: number, weight: number, keepEndRotation: boolean = false): void {
  bloom_anim_set_ik(handle, slot, endJoint, tx, ty, tz, weight, keepEndRotation ? 1 : 0);
}

/// Which side the middle joint (elbow, knee) of an IK chain bends toward: a
/// model-space point it should lean at. Without one the chain keeps the bend
/// plane the clip had.
export function animSetIKPole(handle: number, slot: number, px: number, py: number, pz: number, on: boolean = true): void {
  bloom_anim_set_ik_pole(handle, slot, px, py, pz, on ? 1 : 0);
}

// ---- gait: a walk and its run as one clip, the clock by the ground, feet that stay put ----
// All opt-in and per instance: an instance that calls none of these is posed
// exactly as before.

/// Bind blend partner `slot` (see `animSetBlend`) to the base clip `ofClip`:
/// it is mixed into that clip's pose only, wherever that clip is on the base
/// track (current, or fading out after an `animPlay` of something else), and
/// at that track's own phase times `cycles` plus `phaseOffset` (0..1). A walk
/// with its run bound to it is one gait: it crossfades to an idle as a whole,
/// and the two stay in step whatever their lengths. `cycles` is the partner's
/// cycles for one of the base clip's (a walk clip of four strides mixed with
/// a run clip of two: 2). `ofClip = -1` unbinds the slot (it is then mixed
/// over the whole base track again, as `animSetBlend` describes).
export function animSetBlendSync(handle: number, slot: number, ofClip: number, phaseOffset: number = 0.0, cycles: number = 1.0): void {
  bloom_anim_set_blend_sync(handle, slot, ofClip, phaseOffset, cycles);
}

/// Run `clip`'s clock at `rate` (seconds of clip per second of the dt handed
/// to `animUpdate`) wherever it is on the base track, in place of the speed
/// given to `animPlay`. Set it each frame from the distance the character
/// really moved and the clip's stride, and the gait's clock stops with the
/// character while the idle fades in over it at its own speed. `slot` is
/// 0..1; `clip = -1` frees it.
export function animSetClipRate(handle: number, slot: number, clip: number, rate: number): void {
  bloom_anim_set_clip_rate(handle, slot, clip, rate);
}

/// Where the model stands this frame, for the foot locks: the scale,
/// position and turn the next `animUpdate` is handed, and the frame's real
/// dt. Call before every `animUpdate` of an instance with foot locks; an
/// update without it lets every foot go.
export function animSetFootPlace(handle: number, dt: number, scale: number, px: number, py: number, pz: number, rotY: number): void {
  bloom_anim_set_foot_place(handle, dt, scale, px, py, pz, rotY);
}

/// Foot lock `slot` (0..3): while `planted`, the joint `endJoint` (an ankle,
/// a fetlock; its parent and grandparent bend) is held at the WORLD point
/// (x, z) it had when the plant began, whatever the model does over it; its
/// height stays the clip's, and it is turned back by as much as the model
/// has turned since. A foot whose clip position is more than `maxDist`
/// world metres from the held point gives way and steps to the clip's place
/// over `blend` seconds, lifted `lift` metres at the middle; a foot no
/// longer `planted` eases back to the clip over `blend` without the lift.
/// The game says when a foot is planted (from the clip's phase: see
/// `animPhase`). `endJoint = -1` frees the slot.
export function animSetFootLock(handle: number, slot: number, endJoint: number, planted: boolean, maxDist: number = 0.2, blend: number = 0.15, lift: number = 0.0): void {
  bloom_anim_set_foot_lock(handle, slot, endJoint, planted ? 1 : 0, maxDist, blend, lift);
}

/// Foot lock `slot` pivots: while planted, a turn of the body past it does
/// not make it step; it turns on the spot where it stands, at most `twist`
/// radians off the body's heading (a start, a turn on the spot). Its reach
/// (`maxDist`) still lets it go. `twist = 0` (the default) turns it off.
export function animSetFootPivot(handle: number, slot: number, twist: number): void {
  bloom_anim_set_foot_pivot(handle, slot, twist);
}

/// Number of joints in the instance's skeleton.
export function animJointCount(handle: number): number { return bloom_anim_joint_info(handle, 0, 0); }
/// Parent of a joint (-1 for a root). Load-time: it searches.
export function animJointParent(handle: number, joint: number): number { return bloom_anim_joint_info(handle, joint, 1); }
/// Whether foot lock `slot` holds its foot now (after the last `animUpdate`).
export function animFootLocked(handle: number, slot: number): boolean { return bloom_anim_joint_info(handle, slot, 2) > 0.5; }

/// Seconds into the base clip (the mixer owns the clock; this reads it).
export function animTime(handle: number): number { return bloom_anim_time(handle, 0); }
/// Seconds into the masked layer's clip.
export function animLayerTime(handle: number): number { return bloom_anim_time(handle, 1); }
/// Base clip position as a 0..1 phase: footsteps, the end of a roll.
export function animPhase(handle: number): number { return bloom_anim_time(handle, 2); }

/// Play the base clip again from its start, crossfading from the pose it is
/// in now over `fade` seconds (0 = cut). `animPlay` of the clip already
/// playing is a no-op by contract (so it can be called every frame); this is
/// the explicit "again": a second blow, a one-shot that has finished.
export function animRestart(handle: number, fade: number = 0.0): void {
  bloom_anim_restart(handle, fade);
}

/// Set the base clip's clock to `seconds` (wrapped on a loop, clamped on a
/// one-shot, which counts as finished at its end). Call after `animPlay` to
/// start a clip part way in; the next `animUpdate` shows it, plus its dt.
/// A crossfade in flight carries on, and root motion does not count the jump.
export function animSeek(handle: number, seconds: number): void {
  bloom_anim_seek(handle, 0, seconds);
}
/// `animSeek` by a 0..1 phase of the base clip.
export function animSeekPhase(handle: number, phase: number): void {
  bloom_anim_seek(handle, 2, phase);
}
/// `animSeek` for the masked layer's clip (no effect while no layer is set).
export function animSeekLayer(handle: number, seconds: number): void {
  bloom_anim_seek(handle, 1, seconds);
}

// ---- EN-033: bone sockets ---------------------------------------------------

/// Joint index by name (exact, else case-insensitive substring). Call once at
/// load and cache — it parses a string, which must never happen per-frame
/// (perry-quirks #5). Returns -1 if not found.
export function findJoint(handle: number, name: string): number {
  return bloom_model_find_joint(handle, name as any);
}

/// One component of a joint's model-space 4x4 (column-major, 0..15).
/// Translation is 12/13/14. Model-space, not world: apply the same scale /
/// position / yaw you passed to `animUpdate` to place it in the world.
export function jointWorld(handle: number, joint: number, comp: number): number {
  return bloom_model_joint_world(handle, joint, comp);
}

// ---- Morph targets (blend shapes) -------------------------------------------
// docs/morph-targets.md. A model's morph SLOTS are its distinct target names
// over all its meshes (glTF `targetNames`): "jawOpen" on the face, the teeth
// and the tongue is one slot, and one weight drives all three. Weights belong
// to an animation instance and are drawn with its next `animUpdate` (set them
// before it). What is drawn is clamp(clip weights + these, -1, 1): authored
// `weights` channels in the clips play through the mixer like joints, and the
// weights set here add on top. Only skinned models morph.

declare function bloom_model_morph_count(model: number): number;
declare function bloom_model_morph_index(model: number, name: number): number;
declare function bloom_anim_set_morph_weight(handle: number, index: number, weight: number): void;
declare function bloom_anim_set_morph_weights(handle: number, first: number, count: number, w0: number, w1: number, w2: number, w3: number, w4: number): void;
declare function bloom_anim_clear_morphs(handle: number): void;
declare function bloom_anim_morph_weight(handle: number, index: number): number;

/// Number of morph slots (distinct target names) of a model; 0 without.
export function modelMorphCount(model: Model): number {
  return bloom_model_morph_count(model.handle);
}

/// Slot of the target called `name`, or -1. It compares strings: call it
/// once at load and keep the index (perry-quirks #5).
export function modelMorphIndex(model: Model, name: string): number {
  return bloom_model_morph_index(model.handle, name as any);
}

/// Set one slot's weight on an animation instance (-1..1, kept until changed
/// or cleared).
export function animSetMorphWeight(handle: number, index: number, weight: number): void {
  bloom_anim_set_morph_weight(handle, index, weight);
}

/// Set `weights.length` consecutive slots from `first`, five per native
/// call (a face of 60 shapes is 12 calls).
export function animSetMorphWeights(handle: number, first: number, weights: number[]): void {
  const n = weights.length;
  let i = 0;
  while (i < n) {
    let count = n - i;
    if (count > 5) {
      count = 5;
    }
    let w1 = 0;
    let w2 = 0;
    let w3 = 0;
    let w4 = 0;
    if (count > 1) { w1 = weights[i + 1]; }
    if (count > 2) { w2 = weights[i + 2]; }
    if (count > 3) { w3 = weights[i + 3]; }
    if (count > 4) { w4 = weights[i + 4]; }
    bloom_anim_set_morph_weights(handle, first + i, count, weights[i], w1, w2, w3, w4);
    i = i + count;
  }
}

/// Drop every weight set on this instance (the clips' weights stay).
export function animClearMorphs(handle: number): void {
  bloom_anim_clear_morphs(handle);
}

/// The weight a slot is drawn with: clips plus the set weights, clamped.
export function animMorphWeight(handle: number, index: number): number {
  return bloom_anim_morph_weight(handle, index);
}

// Upload a mesh via the scratch buffer (array-free). Perry 0.5.1171 rejects
// passing a `number[]` to a native `i64` pointer param (strict safe-integer
// check), so we push each vertex float + index scalar through the all-f64
// scratch FFI and then build. One-time init cost; fine for static meshes.
function uploadMeshScratch(
  vertices: number[], vertexCount: number,
  indices: number[], indexCount: number,
): Model {
  bloom_mesh_scratch_reset();
  const vfloats = vertexCount * 12;
  for (let i = 0; i < vfloats; i++) bloom_mesh_scratch_push_f32(vertices[i]);
  for (let i = 0; i < indexCount; i++) bloom_mesh_scratch_push_u32(indices[i]);
  const handle = bloom_create_mesh_scratch(vertexCount, indexCount);
  return makeModel(handle);
}

export function createMesh(vertices: number[], indices: number[]): Model {
  // vertices: flat array of [x,y,z, nx,ny,nz, r,g,b,a, u,v] per vertex (12 floats each)
  // NOTE: `vertices.length` / `indices.length` are correct only for arrays
  // built via literals or `new Array(N)` + index assignment. Arrays built via
  // `.push()` report the literal-init size (a Perry codegen bug) — use
  // createMeshExplicit and pass the counts manually for those.
  return uploadMeshScratch(vertices, vertices.length / 12, indices, indices.length);
}

/// Explicit-count variant of createMesh — pass `vertexCount` (number
/// of complete 12-float vertex records) and `indexCount` directly.
/// Use this when the underlying `number[]` arrays were built with
/// `.push()`, since Perry's `.length` doesn't reflect post-push size.
export function createMeshExplicit(
  vertices: number[], vertexCount: number,
  indices: number[], indexCount: number,
): Model {
  return uploadMeshScratch(vertices, vertexCount, indices, indexCount);
}

export function setAmbientLight(color: Color, intensity: number): boolean {
  return bloom_set_ambient_light(color.r, color.g, color.b, intensity) !== 0;
}

export function setDirectionalLight(direction: Vec3, color: Color, intensity: number): boolean {
  return bloom_set_directional_light(direction.x, direction.y, direction.z, color.r, color.g, color.b, intensity) !== 0;
}

// EN-005 — Hillaire 2020 procedural sky.
//
// `setProceduralSky(true)` swaps the static HDR-panorama background
// for a physics-based atmosphere driven by Rayleigh + Mie scattering.
// `setSunDirection` then steers the sun: the sky-view LUT re-bakes
// on the next frame and the sun disk + transmittance update together.
//
// `setProceduralSky(false)` returns to the panorama path; the
// existing `loadEnvironment` / `setEnvironmentIntensity` flow is
// untouched.

export interface ProceduralSkyOptions {
  /** Rayleigh density multiplier. 1.0 = Earth standard. Higher = bluer
   * thicker air; lower = thinner. */
  rayleighDensity?: number;
  /** Mie density multiplier. Drives haze + sun-glow size. 1.0 = Earth
   * standard, raise for hazy/dusty scenes. */
  mieDensity?: number;
  /** Ground albedo (0..1). Affects how much light bounces back up
   * into the lower atmosphere. 0.1 = soil/grass, 0.9 = snow. */
  groundAlbedo?: number;
}

export function setProceduralSky(enabled: boolean, opts?: ProceduralSkyOptions): boolean {
  const rd = opts?.rayleighDensity ?? 1.0;
  const md = opts?.mieDensity ?? 1.0;
  const ga = opts?.groundAlbedo ?? 0.1;
  return bloom_set_procedural_sky(enabled ? 1 : 0, rd, md, ga) !== 0;
}

export function setSunDirection(direction: Vec3, intensity: number = 1.0): boolean {
  return bloom_set_sun_direction(direction.x, direction.y, direction.z, intensity) !== 0;
}

declare function bloom_set_joint_test(joint: number, angle: number): number;
export function setJointTest(joint: number, angle: number): boolean {
  return bloom_set_joint_test(joint, angle) !== 0;
}

// Async / threaded loading

declare function bloom_stage_model(path: number): number;
declare function bloom_commit_model(handle: number): number;
declare function bloom_load_model_async(path: number): number;
declare function bloom_is_model_ready(handle: number): number;
declare function bloom_raise_model_textures(handle: number, maxDim: number): number;
declare function bloom_model_textures_ready(handle: number): number;
declare function bloom_release_model_textures(handle: number): void;
declare function bloom_model_load_progress(handle: number): number;
declare function bloom_set_model_upload_budget(megabytes: number): number;

/**
 * Start loading a model and return it at once; threads read and prepare it, and each frame makes up to
 * setModelUploadBudget of its textures, so a large load spreads over frames instead of stopping one. The result is
 * what loadModel makes of the file (and a file already loaded is shared at once, as loadModel shares it).
 *
 * Until isModelReady(model):
 * - model.meshCount and model.materialCount are 0; the isModelReady call that returns true fills them in;
 * - draws of it draw nothing;
 * - getModelBounds reads a box at the origin, mesh and material counts 0, findJoint -1, morph counts 0 (logged
 *   once per model in debug builds or with BLOOM_DEBUG_ASYNC=1): place and cull with it once it is ready;
 * - attachModelToNode and attachModelLodToNode are kept and done when it is in, in the order asked; their nodes then
 *   stay hidden until all their geometry is up (setModelBuildBudget) and show in the frame isModelReady turns true;
 * - attachVirtualGeometry and attachVirtualModelToNode refuse (false, with a log line): call them once ready;
 * - settings kept by model (setModelFoliageWind and the like) are kept, as for any model;
 * - unloadModel stops the load.
 * A file that cannot be read gives model handle 0 at once; one that cannot be loaded makes modelLoadProgress -1.
 * An .obj loads now, as loadModel. On the web models come as bytes, and this returns handle 0 as loadModel does.
 *
 * (This replaces an earlier loadModelAsync that returned a Promise; `await loadModelAsync(path)` still compiles and
 * gives the model at once, not yet ready.)
 */
export function loadModelAsync(path: string): Model {
  const pathLower = (path as string).toLowerCase();
  if (pathLower.endsWith('.obj')) {
    return loadModel(path);
  }
  const handle = bloom_load_model_async(path as any);
  // the counts are not known yet (a file loaded before is in at once: then they are)
  if (handle !== 0 && bloom_is_model_ready(handle) !== 0) { return makeModel(handle); }
  return { handle: handle, meshCount: 0, materialCount: 0, transform: [1.0,0.0,0.0,0.0, 0.0,1.0,0.0,0.0, 0.0,0.0,1.0,0.0, 0.0,0.0,0.0,1.0] };
}

/**
 * With texture streaming on (setTextureStreaming): bring this model's textures in now, before a close shot of it, and
 * keep them until releaseModelTextures, shown or not. `maxDim` is the larger side in texels they go to at most (0:
 * their full size). Without it a texture is raised only once the camera is there, and a face is soft for a moment.
 *
 * Call it when the game knows of the shot, a second or two ahead, and ask modelTexturesReady. A call for a model that
 * has one already changes its size. It goes ahead of what the screen asks for, within the streaming budget: if that
 * can't hold them, they come as sharp as fits and the log says so once. False for a model that isn't in yet, and where
 * nothing streams (the web); without streaming the textures are whole and it does nothing.
 */
export function raiseModelTextures(model: Model, maxDim: number): boolean {
  return bloom_raise_model_textures(model.handle, maxDim) !== 0;
}

/** Whether the textures of raiseModelTextures are in, or as sharp as the budget allows. True without a raise. */
export function modelTexturesReady(model: Model): boolean {
  return bloom_model_textures_ready(model.handle) !== 0;
}

/** Ends raiseModelTextures: the model's textures follow the camera again. unloadModel does it too. */
export function releaseModelTextures(model: Model): void {
  bloom_release_model_textures(model.handle);
}

/** Whether the model is in: true for any loaded model, false while loadModelAsync loads it, and for a failed or
 *  unknown one. When it says true it also fills in model.meshCount and model.materialCount. */
export function isModelReady(model: Model): boolean {
  if (bloom_is_model_ready(model.handle) === 0) { return false; }
  if (model.meshCount === 0) {
    model.meshCount = bloom_get_model_mesh_count(model.handle);
    model.materialCount = bloom_get_model_material_count(model.handle);
  }
  return true;
}

/** How far loadModelAsync is with the model: 0 to 1 while it loads, 1 when ready, -1 when the load failed (or the
 *  model is unknown). Reading and preparing its images is the first half, making their textures the second. */
export function modelLoadProgress(model: Model): number {
  return bloom_model_load_progress(model.handle);
}

/** Megabytes of texture uploads loadModelAsync makes a frame, at most (default 64); one texture is made every
 *  frame, however large. Lower spreads a load over more frames, higher finishes it sooner. False where nothing loads over frames
 *  (the web). */
export function setModelUploadBudget(megabytes: number): boolean {
  return bloom_set_model_upload_budget(megabytes) !== 0;
}

export function stageModels(paths: string[]): number[] {
  return parallelMap(paths, (path: string) => bloom_stage_model(path as any));
}

/// Sequential twin of stageModels for hosts where worker threads have no
/// engine FFI (web: each Perry worker is its own WASM instance, but the
/// engine lives on the main thread, so a staged load from a worker reaches
/// nothing). Same tickets, same commitModel() contract — just decoded on
/// the calling thread.
export function stageModelsSync(paths: string[]): number[] {
  const out = new Array<number>(paths.length);
  for (let i = 0; i < paths.length; i++) {
    out[i] = bloom_stage_model(paths[i] as any);
  }
  return out;
}

export function commitModel(stagingHandle: number): Model {
  const handle = bloom_commit_model(stagingHandle);
  return makeModel(handle);
}

// ---------------------------------------------------------------------
// EN-015 V1 — Octahedral imposter / billboard helpers.
//
// V1 ships the runtime piece only: the WGSL helper library
// (`common/imposter.wgsl`) plus this TS-side LOD selector +
// `drawImposterAtlas` wrapper. Bake tooling is a follow-up — V1 expects
// games to bake atlases externally (Blender's ScreenSpace add-on,
// Unity Tree Creator, etc.) until the engine bake tool ships.
//
// The atlas convention is fixed at 8×8 octahedral views (64 cells
// total) packed into a single RGBA8 texture.
//
// Typical game-side imposter material WGSL (drop in your own .wgsl
// file and pass to compileMaterial):
//
//   #include "material_abi.wgsl"
//   #include "common/imposter.wgsl"
//
//   struct VsOut {
//     @builtin(position) clip_pos: vec4<f32>,
//     @location(0)       view_dir: vec3<f32>,
//     @location(1)       uv:       vec2<f32>,
//   };
//
//   @vertex
//   fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
//     // node.transform[3].xyz holds the per-instance world position;
//     // node.scale_x is the imposter scale.
//     let center = node.transform[3].xyz;
//     let bb = billboard_quad(
//       center, node.scale_x,
//       view.camera_pos.xyz, vec3<f32>(0.0, 1.0, 0.0),
//       vid,
//     );
//     var out: VsOut;
//     out.clip_pos = view.view_proj * vec4<f32>(bb.world_pos, 1.0);
//     out.view_dir = normalize(view.camera_pos.xyz - center);
//     out.uv       = bb.uv;
//     return out;
//   }
//
//   @fragment
//   fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
//     let atlas_uv = imposter_atlas_uv(in.view_dir, in.uv);
//     return textureSample(material_albedo, material_sampler, atlas_uv);
//   }
//
// Then at runtime:
//
//   const useImposter = pickImposterLOD(
//     camera.x, camera.y, camera.z,
//     tree.x, tree.y, tree.z,
//     50.0,
//   );
//   if (useImposter) {
//     drawImposterAtlas(impMaterial, impAtlasMesh, treePos, treeScale);
//   } else {
//     drawModel(treeModel, treePos, treeScale, WHITE);
//   }
// ---------------------------------------------------------------------

/// EN-015 — pick LOD by distance. Returns true if the camera is far
/// enough that the imposter should be drawn in place of the full mesh.
///
/// Typical `switchDistance` is 40–60 m for trees. To mitigate pop at
/// the LOD boundary, layer a small hysteresis band on top from the
/// caller (e.g. switch to imposter at 50 m, switch back to mesh at
/// 47 m); when TAA is enabled the residual flicker is mostly resolved
/// across frames.
export function pickImposterLOD(
  cameraX: number, cameraY: number, cameraZ: number,
  worldX: number, worldY: number, worldZ: number,
  switchDistance: number,
): boolean {
  const dx = cameraX - worldX;
  const dy = cameraY - worldY;
  const dz = cameraZ - worldZ;
  const distSq = dx * dx + dy * dy + dz * dz;
  const threshSq = switchDistance * switchDistance;
  return distSq > threshSq;
}

/// EN-015 — draw a billboard quad sampling an imposter atlas.
///
/// V1 is a thin wrapper around `drawMeshWithMaterial`: the game
/// supplies its own quad mesh (any 4-vertex / 2-triangle plane the
/// imposter material's vertex shader will reposition via
/// `billboard_quad`). The atlas texture is bound through the standard
/// material albedo slot before this call (via the engine's material
/// param / texture binding APIs).
///
/// Future revs may add a dedicated FFI that submits a hard-coded unit
/// quad so games don't need to author a quad mesh; for V1 we keep the
/// API surface tight and reuse the existing draw path.
export function drawImposterAtlas(
  material: number, quadMesh: Model,
  position: Vec3, scale: number,
): void {
  bloom_draw_material(
    material, quadMesh.handle, 0,
    position.x, position.y, position.z, scale,
    1.0, 1.0, 1.0, 1.0,
  );
}

// ---- EN-025: ragdolls -------------------------------------------------------
//
// A ragdoll is not something you configure; it is something you TRIGGER, once,
// at the moment of death, and then forget about. So the API is four calls:
// build it, shove it, read the pose, put it away.
//
// The engine builds the bodies from the skeleton it already has — one capsule
// per bone, one limited six-DOF joint per articulation — so there is no ragdoll
// asset to author and it works for any skinned model the game loads.

declare function bloom_ragdoll_create(): number;
declare function bloom_ragdoll_activate(rag: number, anim: number, world: number, scale: number, px: number, py: number, pz: number, rotY: number): number;
declare function bloom_ragdoll_push(rag: number, dx: number, dy: number, dz: number, impulse: number): void;
declare function bloom_ragdoll_update(rag: number, anim: number, dt: number): number;
declare function bloom_ragdoll_release(rag: number): void;
declare function bloom_ragdoll_configure(rag: number, maxBodies: number, radiusScale: number, swing: number, twist: number): void;
declare function bloom_ragdoll_set_joint(rag: number, joint: number, simulate: number, swing: number, twist: number): void;

/// Allocate a ragdoll slot. Pool these — one per corpse you intend to have on
/// screen at once — and reuse them; a slot is cheap, but the bodies it holds
/// are not.
export function createRagdoll(): number {
  return bloom_ragdoll_create();
}

/// Build the bodies from the model's CURRENT pose and let go.
///
/// Pass the same `(scale, position, yaw)` you last handed `animUpdate`. That
/// transform is the bridge between model space (where skinning lives) and world
/// space (where physics lives), and it is FROZEN here — from now on the corpse's
/// motion belongs to the bodies, not to the dead thing's old position.
///
/// Returns false if the model has no skeleton, or no bones long enough to
/// simulate.
export function activateRagdoll(
  rag: number, anim: number, world: number,
  scale: number, px: number, py: number, pz: number, rotY: number,
): boolean {
  return bloom_ragdoll_activate(rag, anim, world, scale, px, py, pz, rotY) !== 0;
}

/// The killing blow. Applied across all the bodies, so the corpse is thrown as
/// a whole rather than having one limb yanked off.
export function pushRagdoll(rag: number, dx: number, dy: number, dz: number, impulse: number): void {
  bloom_ragdoll_push(rag, dx, dy, dz, impulse);
}

/// Pull the simulated pose back into the model's joint matrices and upload it.
/// Call once per frame per active ragdoll, then `drawModel()` as usual — no
/// `animUpdate`, because physics owns the pose now. Returns the ragdoll's age in
/// seconds, which is what you settle and despawn on.
export function updateRagdoll(rag: number, anim: number, dt: number): number {
  return bloom_ragdoll_update(rag, anim, dt);
}

/// Destroy the bodies and constraints and free the slot for reuse. A pooled
/// ragdoll that is never released leaks bodies into the physics world — a slow,
/// invisible death.
export function releaseRagdoll(rag: number): void {
  bloom_ragdoll_release(rag);
}

/// How this slot builds its ragdoll; kept across `releaseRagdoll`, so set a
/// pooled slot up once for its rig. Pass 0 to leave a value as it is.
/// Defaults: 24 bodies, limb radius 0.22 of the bone's length, a 0.7 rad swing
/// cone and 0.3 rad of twist either way at every joint.
///
/// Every joint that has a parent gets one capsule, running to its main child
/// (a head or a hand gets a short stub); when there are more than `maxBodies`
/// the shortest bones go without and ride their parent.
export function configureRagdoll(
  rag: number, maxBodies: number, radiusScale: number = 0, swing: number = 0, twist: number = 0,
): void {
  bloom_ragdoll_configure(rag, maxBodies, radiusScale, swing, twist);
}

/// One joint's part in the ragdoll. `simulate = false` keeps it out: it then
/// rides its parent in the pose it died in (a tail tip, a weapon bone, a jaw).
/// `swing` / `twist` (radians) override the slot's limits for the joint that
/// ties this bone to its parent, e.g. a knee that barely twists; leave them
/// negative for the defaults.
export function setRagdollJoint(
  rag: number, joint: number, simulate: boolean, swing: number = -1, twist: number = -1,
): void {
  bloom_ragdoll_set_joint(rag, joint, simulate ? 1 : 0, swing, twist);
}

/// Forget every `setRagdollJoint` on this slot.
export function clearRagdollJoints(rag: number): void {
  bloom_ragdoll_set_joint(rag, -1, 0, -1, -1);
}

/// Mark a model as foliage, so the wind actually bends it.
///
/// `amount` scales the whole effect: ~1.0 for a tree, less for a stiff shrub,
/// 0 to turn it off. Direction, strength and rate come from `setWind`.
///
/// The wind is hierarchical (trunk bend, branch sway, leaf flutter) and the
/// layer weights are derived from where each vertex sits relative to the model
/// origin — nothing has to be authored into the mesh. Before this the engine
/// swayed alpha-cut materials only, which meant leaf cards fluttered while every
/// trunk in the scene stood perfectly rigid.
export function setModelFoliageWind(model: Model, amount: number): boolean {
  return bloom_set_model_foliage_wind(model.handle, amount) !== 0;
}

/// Mark a model as foliage moved by the wind as a FIELD rather than by the three
/// sines of `setModelFoliageWind` (see `common/foliage_wind.wgsl`).
///
/// With this, `setWind`'s amplitude is the weather's strength, 0 (still) to 1 (a
/// storm): gusts travel downwind across the world so neighbouring trees answer at
/// different times, trunks and boughs stay rigid until the wind is strong, branches
/// wander slowly, leaves tremble in patches, and nothing repeats. `amount` is the
/// plant's own give (1 a tree, less for a stiff one).
export function setModelFoliageWindField(model: Model, amount: number): boolean {
  return bloom_set_model_foliage_wind(model.handle, amount > 0 ? 2.0 + amount : 0.0) !== 0;
}

/// Mark a model as CLOTH moved by the same wind field (see `cloth_wind_world` in
/// `common/foliage_wind.wgsl`). The model's local origin plane (y = 0) is where
/// the cloth is held; what lies below it moves by its depth. `stretched` false: it
/// hangs (a curtain, a cloth on a line) and swings downwind; true: it is laced to a
/// frame (an awning) and its belly rises and falls. `give` (0 .. 9.9, 1 ordinary)
/// scales it; 0 turns it off.
export function setModelClothWind(model: Model, stretched: boolean, give: number): boolean {
  const g = Math.max(0.0, Math.min(9.9, give));
  return bloom_set_model_foliage_wind(model.handle, g > 0 ? (stretched ? 20.0 : 10.0) + g : 0.0) !== 0;
}

/// Mark a model as HEAVY hanging cloth moved by the wind field (opt-in; see
/// `cloth_wind_world`, amount 30 .. 40): wet washing, a blanket, a rug on a line.
/// It swings as a pendulum of its own length, its angle bounded, and billows,
/// where `setModelClothWind(model, false, give)` lets it stream out with the load.
/// `give` as there (0 .. 9.9, 1 ordinary); 0 turns it off.
export function setModelClothWindHeavy(model: Model, give: number): boolean {
  const g = Math.max(0.0, Math.min(9.9, give));
  return bloom_set_model_foliage_wind(model.handle, g > 0 ? 30.0 + g : 0.0) !== 0;
}

/// Opt-in: mark a model as a thin woven sheet (an awning, a cloth on a line): with the sun on its far side, `amount`
/// (0 .. 1) of it comes through, diffusely and tinted by the yarn, by the weave's thickness in the metal-rough map's red
/// channel (0 a gap, 1 a crossing or a seam), with the shadows of what lies over it. 0 turns it off.
export function setModelSheetTransmission(model: Model, amount: number): boolean {
  return bloom_set_model_sheet_transmission(model.handle, Math.max(0.0, Math.min(1.0, amount))) !== 0;
}

/// Let foliage sway in the SHADOW pass too, so a bending tree and its shadow bend
/// together and the canopy dapple on the ground actually moves.
///
/// Off by default, and not free: a caster that moves every frame cannot reuse the
/// cached static shadow depth, so every plant re-renders into every cascade every
/// frame. Measure before leaving it on.
export function setFoliageShadowMotion(on: boolean): boolean {
  return bloom_set_foliage_shadow_motion(on ? 1 : 0) !== 0;
}

/// Thin out leaf cards (glTF alpha MASK materials drawn by the engine's own shader) as they
/// turn edge on to the camera. A card seen edge on squeezes its whole picture into a few pixel
/// rows, and a crown built of cards shows a streak wherever one stands along the view.
///
/// `full` and `none` are |cos| of the angle between the card's plane normal and the view
/// direction: below `full` the card is gone, above `none` it is untouched, between them it is
/// dithered. `setCutoutEdgeFade(0.12, 0.30)` is a good start. `0, 0` (the default) is off.
/// A tree needs cards in more than one orientation for this to leave something to look at.
export function setCutoutEdgeFade(full: number, none: number): boolean {
  return bloom_set_cutout_edge_fade(full, none) !== 0;
}

/// How much of the environment's specular reflection leaf cards (glTF alpha MASK materials
/// drawn by the engine's own shader) keep: 1 = all of it (the default), 0 = none. A card in a
/// crown mirrors mostly other leaves, and its shading normal is made up; at 1 the sky's
/// reflection can be as strong as the leaf's own colour and a crown renders flat and pale.
/// `setCutoutEnvSpecular(0.2)` is a good value for trees.
export function setCutoutEnvSpecular(keep: number): boolean {
  return bloom_set_cutout_env_specular(keep) !== 0;
}
