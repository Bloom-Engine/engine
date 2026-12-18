// Bloom world streaming: one connected world, resident in tiles round a focus.
//
// `import { ... } from 'bloom/stream'`. Nothing here does anything until
// `openWorld`: a game that never calls it is untouched.
//
//   openWorld(96, 128, 2500, 2800)            radii: near load/drop, far load/drop
//   t = addTile(minX, minY, minZ, maxX, maxY, maxZ)
//   addTilePart(t, LEVEL_NEAR, 0, 'assets/world/hills_3_4.glb')
//   addTilePart(t, LEVEL_FAR, 0, 'assets/world/hills_3_4_far.glb')
//   setTileCollision(t, 'assets/world/hills_3_4.bcol')
//   each frame: updateWorld(player.x, player.y, player.z, dt)
//
// The tiles are cut by `bloom-cook world-tiles`. A part of class 0 becomes
// scene nodes; a part of any other class is drawn by the game with its own
// material (`drawWorldClass(class, material)`): terrain, water.
//
// Collision (`worldGround`, `worldBlocked`, `worldSlide`) follows the tiles:
// fine where a near level is resident, the coarse field elsewhere.
//
// Entities are what must outlive their tile: people, animals, things put
// down. The engine decides who is awake (near the focus), walks the dormant
// ones along the course the game gave them, and asks the game for a thought
// when one is due (`pollWorldEvent`). `saveWorld` / `loadWorldSave` write and
// read the clock, the entities and the named facts.

declare function bloom_ws_open(nearLoad: number, nearDrop: number, farLoad: number, farDrop: number): number;
declare function bloom_ws_close(): number;
declare function bloom_ws_config(key: number, value: number): number;
declare function bloom_ws_add_tile(minX: number, minY: number, minZ: number, maxX: number, maxY: number, maxZ: number): number;
declare function bloom_ws_tile_part(tile: number, level: number, cls: number, path: number): number;
declare function bloom_ws_tile_collision(tile: number, path: number): number;
declare function bloom_ws_coarse_ground(path: number): number;
declare function bloom_ws_update(x: number, y: number, z: number, dt: number): number;
declare function bloom_ws_draw_class(cls: number, material: number): number;
declare function bloom_ws_draw_class_fade(cls: number, material: number, fadeMaterial: number): number;
declare function bloom_ws_tile_instances(tile: number, level: number, cls: number, path: number): number;
declare function bloom_ws_class_lod(cls: number, start: number, end: number, minFraction: number, band: number, minDensity: number): number;
declare function bloom_ws_draw_instances(cls: number, material: number, meshHandle: number, meshIndex: number, keep: number): number;
declare function bloom_ws_stat(index: number): number;
declare function bloom_ws_tile_shown(tile: number): number;
declare function bloom_ws_ground(x: number, z: number): number;
declare function bloom_ws_ground_fine(x: number, z: number): number;
declare function bloom_ws_blocked(x: number, z: number, radius: number, yFrom: number, step: number): number;
declare function bloom_ws_slide(ox: number, oz: number, nx: number, nz: number, radius: number, yFrom: number, step: number): number;
declare function bloom_ws_slide_x(): number;
declare function bloom_ws_slide_z(): number;
declare function bloom_ws_entity_create(kind: number, x: number, y: number, z: number, yaw: number): number;
declare function bloom_ws_entity_remove(id: number): number;
declare function bloom_ws_entity_set(id: number, x: number, y: number, z: number, yaw: number): number;
declare function bloom_ws_entity_get(id: number, field: number): number;
declare function bloom_ws_entity_slot(id: number, slot: number): number;
declare function bloom_ws_entity_set_slot(id: number, slot: number, value: number): number;
declare function bloom_ws_entity_course(id: number, x: number, z: number, speed: number, thinkIn: number): number;
declare function bloom_ws_entity_next(after: number, kind: number, awake: number): number;
declare function bloom_ws_poll_event(): number;
declare function bloom_ws_event_entity(): number;
declare function bloom_ws_time(): number;
declare function bloom_ws_set_time(time: number): number;
declare function bloom_ws_set_fact(key: number, value: number): number;
declare function bloom_ws_fact(key: number, fallback: number): number;
declare function bloom_ws_save(path: number): number;
declare function bloom_ws_load(path: number): number;

export const LEVEL_NEAR = 0;
export const LEVEL_FAR = 1;

// setWorldConfig keys
export const WS_COMMIT_MS = 0;
export const WS_WARM_BYTES = 1;
export const WS_READERS = 2;
export const WS_IN_FLIGHT = 3;
export const WS_LEAD_SECONDS = 4;
export const WS_TEXTURE_LINGER = 5;
export const WS_WAKE_RADIUS = 6;
export const WS_SLEEP_RADIUS = 7;
export const WS_BLAS_TRIANGLES = 8;
export const WS_BATCH = 9;
export const WS_FADE_SECONDS = 10;
export const WS_NEAR_LOAD = 11;
export const WS_NEAR_DROP = 12;
export const WS_TEXTURE_TRIM_SECONDS = 13;
export const WS_TEXTURE_MAX_DIM = 14;
export const WS_FAR_SHADOWS = 15;
/** 1 (the default): a tile's far stand-in stays resident under its near level. 0: it is dropped while the near
 *  level is shown and the player is well inside the near radius, and read again before the tile can change back. */
export const WS_FAR_UNDER_NEAR = 16;
/** Bytes of streamed texture data handed to the GPU in one frame (0, the default: a level chain whole on the frame
 *  its read comes back). Set it where the sources are large: a 4K chain is 10 MB, an 8K one 40 MB. */
export const WS_TEXTURE_UPLOAD_BYTES = 17;
/** Seconds after the last tile level was dropped at which the system allocator is asked to hand its emptied pages back
 *  (0, the default: never). With it the process's memory follows what is resident instead of holding at its peak. */
export const WS_HEAP_RETURN_SECONDS = 18;

// worldStat indices
export const WS_STAT_TILES = 0;
export const WS_STAT_NEAR_SHOWN = 1;
export const WS_STAT_FAR_SHOWN = 2;
export const WS_STAT_READING = 3;
export const WS_STAT_COMMITTING = 4;
export const WS_STAT_COMMIT_MS = 5;
export const WS_STAT_COMMIT_MS_MAX = 6;
export const WS_STAT_LEVELS_LOADED = 7;
export const WS_STAT_LEVELS_DROPPED = 8;
export const WS_STAT_BYTES_READ = 9;
export const WS_STAT_TEXTURE_BYTES = 10;
export const WS_STAT_TEXTURES = 11;
export const WS_STAT_NODES = 12;
export const WS_STAT_READ_MS_MEAN = 13;
export const WS_STAT_READ_MS_MAX = 14;
export const WS_STAT_HOLES = 15;
export const WS_STAT_COLLISION_TILES = 16;
export const WS_STAT_WARM_BYTES = 17;
export const WS_STAT_SWITCHES = 18;
export const WS_STAT_TRIANGLES = 19;
export const WS_STAT_ENTITIES = 20;
export const WS_STAT_AWAKE = 21;
export const WS_STAT_MOVED = 22;
export const WS_STAT_EVENTS = 23;
export const WS_STAT_FADING = 24;
export const WS_STAT_MESH_BYTES = 25;
export const WS_STAT_TEXTURE_RESIDENT_BYTES = 26;
export const WS_STAT_TEXTURE_WHOLE_BYTES = 27;
export const WS_STAT_INSTANCES = 28;

// pollWorldEvent results
export const WS_EVENT_NONE = 0;
export const WS_EVENT_WOKE = 1;
export const WS_EVENT_SLEPT = 2;
export const WS_EVENT_THINK = 3;

// entityGet fields
export const ENT_X = 0;
export const ENT_Y = 1;
export const ENT_Z = 2;
export const ENT_YAW = 3;
export const ENT_KIND = 4;
export const ENT_AWAKE = 5;
export const ENT_ALIVE = 6;
export const ENT_DORMANT_SECONDS = 7;
export const ENT_HAS_COURSE = 8;
export const ENT_COURSE_X = 9;
export const ENT_COURSE_Z = 10;
export const ENT_COURSE_SPEED = 11;

/** Start a streamed world. False where the engine cannot stream (the web). */
export function openWorld(nearLoad: number, nearDrop: number, farLoad: number, farDrop: number): boolean {
  return bloom_ws_open(nearLoad, nearDrop, farLoad, farDrop) !== 0;
}
export function closeWorld(): void {
  bloom_ws_close();
}
export function setWorldConfig(key: number, value: number): boolean {
  return bloom_ws_config(key, value) !== 0;
}
/** A tile's box. Returns its number (from 1); 0 when no world is open. */
export function addTile(minX: number, minY: number, minZ: number, maxX: number, maxY: number, maxZ: number): number {
  return bloom_ws_add_tile(minX, minY, minZ, maxX, maxY, maxZ);
}
export function addTilePart(tile: number, level: number, cls: number, path: string): boolean {
  return bloom_ws_tile_part(tile, level, cls, path as any) !== 0;
}
export function setTileCollision(tile: number, path: string): boolean {
  return bloom_ws_tile_collision(tile, path as any) !== 0;
}
export function setCoarseGround(path: string): boolean {
  return bloom_ws_coarse_ground(path as any) !== 0;
}
/** Once a frame. Returns how many wanted levels are not ready yet. */
export function updateWorld(x: number, y: number, z: number, dt: number): number {
  return bloom_ws_update(x, y, z, dt);
}
/** Draw the shown tiles' parts of `cls` with the game's material. Returns the draws. */
export function drawWorldClass(cls: number, material: number): number {
  return bloom_ws_draw_class(cls, material);
}
/**
 * As `drawWorldClass`, and a tile that is cross-fading between its levels draws the part of both with
 * `fadeMaterial`: the same shader with `if (draw_dissolved(in.clip_pos.xy)) { discard; }` at the top of its
 * fragment stage (material_abi.wgsl), so the ground changes level as invisibly as the tile's own meshes.
 * Keep `material` free of `discard`: a fragment stage that can discard loses hidden-surface removal on phones.
 */
export function drawWorldClassFaded(cls: number, material: number, fadeMaterial: number): number {
  return bloom_ws_draw_class_fade(cls, material, fadeMaterial);
}
/**
 * The distance thinning of an instance class, as `createInstanceBufferLod` takes it. Call it before the tiles'
 * instance files of that class are registered.
 */
export function setWorldClassLod(cls: number, start: number, end: number, minFraction: number, band: number, minDensity: number): void {
  bloom_ws_class_lod(cls, start, end, minFraction, band, minDensity);
}
/**
 * A file of instances of a tile's level (ground cover, stones: anything scattered by the thousand), loaded and
 * dropped with it and drawn by the game with `drawWorldInstances(cls, ...)`. The file is `BINS`, a u32 version
 * (1), a u32 count, then nine f32 an instance: x, y, z, rotation about Y, scale, tint r g b a (the layout of
 * `createInstanceBuffer`). Give a far level the near level's file: it keeps only what the class's thinning
 * leaves far off, so the change of level shows nothing.
 */
export function addTileInstances(tile: number, level: number, cls: number, path: string): boolean {
  return bloom_ws_tile_instances(tile, level, cls, path as any) !== 0;
}
/**
 * Draw the shown tiles' instances of `cls` with an instanced material and a mesh (as
 * `drawMeshWithMaterialInstanced`). `keep` is the share of them drawn, evenly spread (a quality tier's thinning;
 * 1 for all). Returns the draws.
 * All tiles of a class share one CoR pose across increasing mesh indices.
 * For repeated or reordered indices or mixed draw APIs, wrap the calls in
 * `beginMaterialFigure(model)` and `endMaterialFigure(model)`.
 */
export function drawWorldInstances(cls: number, material: number, meshHandle: number, meshIndex: number, keep: number): number {
  return bloom_ws_draw_instances(cls, material, meshHandle, meshIndex, keep);
}
export function worldStat(index: number): number {
  return bloom_ws_stat(index);
}
/** -1 nothing, 0 the near level, 1 the far stand-in. */
export function tileShown(tile: number): number {
  return bloom_ws_tile_shown(tile);
}

export function worldGround(x: number, z: number): number {
  return bloom_ws_ground(x, z);
}
export function worldGroundIsFine(x: number, z: number): boolean {
  return bloom_ws_ground_fine(x, z) !== 0;
}
export function worldBlocked(x: number, z: number, radius: number, yFrom: number, step: number): boolean {
  return bloom_ws_blocked(x, z, radius, yFrom, step) !== 0;
}
/** Move with sliding; read the end with worldSlideX / worldSlideZ. */
export function worldSlide(ox: number, oz: number, nx: number, nz: number, radius: number, yFrom: number, step: number): boolean {
  return bloom_ws_slide(ox, oz, nx, nz, radius, yFrom, step) !== 0;
}
export function worldSlideX(): number {
  return bloom_ws_slide_x();
}
export function worldSlideZ(): number {
  return bloom_ws_slide_z();
}

export function entityCreate(kind: number, x: number, y: number, z: number, yaw: number): number {
  return bloom_ws_entity_create(kind, x, y, z, yaw);
}
export function entityRemove(id: number): void {
  bloom_ws_entity_remove(id);
}
export function entitySet(id: number, x: number, y: number, z: number, yaw: number): void {
  bloom_ws_entity_set(id, x, y, z, yaw);
}
export function entityGet(id: number, field: number): number {
  return bloom_ws_entity_get(id, field);
}
export function entitySlot(id: number, slot: number): number {
  return bloom_ws_entity_slot(id, slot);
}
export function entitySetSlot(id: number, slot: number, value: number): void {
  bloom_ws_entity_set_slot(id, slot, value);
}
/** A dormant entity's course (speed 0: stand) and seconds to its next thought (negative: none). */
export function entityCourse(id: number, x: number, z: number, speed: number, thinkIn: number): void {
  bloom_ws_entity_course(id, x, z, speed, thinkIn);
}
/** The next entity after `after` (0 to begin); kind and awake negative for any. 0: no more. */
export function entityNext(after: number, kind: number, awake: number): number {
  return bloom_ws_entity_next(after, kind, awake);
}
export function pollWorldEvent(): number {
  return bloom_ws_poll_event();
}
export function worldEventEntity(): number {
  return bloom_ws_event_entity();
}
export function worldTime(): number {
  return bloom_ws_time();
}
export function setWorldTime(time: number): void {
  bloom_ws_set_time(time);
}
export function setWorldFact(key: string, value: number): void {
  bloom_ws_set_fact(key as any, value);
}
export function worldFact(key: string, fallback: number): number {
  return bloom_ws_fact(key as any, fallback);
}
/** Write the save. A bare name goes to the app's own writable folder. */
export function saveWorld(name: string): boolean {
  return bloom_ws_save(name as any) !== 0;
}
/** Read a save. Returns the entities read, -1 when there is no whole save. */
export function loadWorldSave(name: string): number {
  return bloom_ws_load(name as any);
}
