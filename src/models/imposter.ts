import { Model, Vec3 } from '../core/types';

declare function bloom_load_imposter(path: number): number;
declare function bloom_unload_imposter(id: number): void;
declare function bloom_draw_imposter(id: number, key: number, x: number, y: number, z: number, yaw: number, scale: number): void;
declare function bloom_draw_imposter_lod(model: number, id: number, key: number, x: number, y: number, z: number, yaw: number, scale: number): void;
declare function bloom_set_model_imposter(model: number, id: number): void;
declare function bloom_set_imposter_lod_bias(bias: number): void;

declare function bloom_set_imposter_atmosphere(wgsl: number): number;
declare function bloom_get_imposter_atmosphere_error(): string;

/** Set the shared HDR colour hook. Empty WGSL clears it. Zero means success (WebGPU device validation can finish later). */
export function setImposterAtmosphere(wgsl: string): number {
  return bloom_set_imposter_atmosphere(wgsl as any);
}

/** Diagnostic from the last failed setter, cleared on success. */
export function getImposterAtmosphereError(): string {
  return bloom_get_imposter_atmosphere_error();
}

/** Load an offline .bimp. Zero means the asset could not be loaded. */
export function loadImposter(path: string): number {
  return bloom_load_imposter(path as any);
}

export function unloadImposter(id: number): void {
  bloom_unload_imposter(id);
}

/** Y rotation in degrees. Use a stable positive key if placements change order. */
export function drawImposter(id: number, position: Vec3, yRotation: number, scale: number, key: number = 0): void {
  bloom_draw_imposter(id, key, position.x, position.y, position.z, yRotation * Math.PI / 180, scale);
}

/** Draw the rigid model or its final level. Each placement needs its own stable key. */
export function drawImposterLod(model: Model, id: number, key: number, position: Vec3, yRotation: number, scale: number): void {
  bloom_draw_imposter_lod(model.handle, id, key, position.x, position.y, position.z, yRotation * Math.PI / 180, scale);
}

export function setImposterLodBias(bias: number): void {
  bloom_set_imposter_lod_bias(bias);
}

/** Split rigid single-mesh drawMeshWithMaterialInstancedAt draws on the GPU. Zero detaches. */
export function setModelImposter(model: Model, id: number): void {
  bloom_set_model_imposter(model.handle, id);
}
