declare function bloom_set_texture_budget(megabytes: number): number;
declare function bloom_texture_memory(what: number): number;
declare function bloom_hint_texture_view(x: number, y: number, z: number, fovY: number, frames: number): void;
declare function bloom_textures_settled(): number;

/**
 * For setTextureBudget: a budget by the device's memory. Phones, tablets and TVs: 370 MB with 3 GB and less, 500 with
 * 4, 512 above. Desktops: 1024 MB, 1536 from 8 GB, 3072 from 16; 2048 at most where the graphics card may have its own
 * memory. These are estimates to start from, not measured on a range of devices, and may change: a game that knows
 * what it needs gives a number.
 */
export const TEXTURE_BUDGET_AUTO = -1;

/**
 * What the game's textures take (getTextureMemory), in megabytes of 1048576 bytes where nothing else is said.
 * -1: this platform doesn't count it.
 */
export interface TextureMemory {
  /** setTextureBudget's; 0: none. */
  budget: number;
  /** What of the budget the streamed textures may take, the others having theirs; less while memory is short; 0
   *  without a budget. */
  share: number;
  /** All that the budget is about: streamed and fixed. */
  total: number;
  /** All that can't stream: the seven below and `other`. */
  fixed: number;
  /** By how much the budget can't be met, though every streamed texture is at its small levels. */
  over: number;
  /** The streamed textures' levels in place. */
  streamed: number;

  /** Models' textures that don't stream, in compressed blocks (KTX2). */
  modelBlocks: number;
  /** Models' textures as plain texels (PNG, JPEG, alpha masks): four times what blocks take. */
  modelUncompressed: number;
  /** Texture arrays. */
  arrays: number;
  /** Fabrics' maps. */
  fabrics: number;
  imposters: number;
  /** The interface's textures, the fonts', and those the game loads or makes itself. */
  images: number;
  /** The sky, its light and their tables. */
  environment: number;
  /** What the engine has no name for: noise, lookup tables, what compute passes write. On Apple's systems only. */
  other: number;

  /** Beside the budget: what passes draw into, shadow maps included, on Apple's systems only. */
  renderTargets: number;
  /** Beside the budget: the shadow maps and their buffers. */
  shadowMaps: number;

  /** What the streamed textures would take at the size the screen and raiseModelTextures ask for. */
  wanted: number;
  /** What they would take at the size that fits. */
  due: number;
  /** What they would take whole. */
  whole: number;
  /** What is missing to what is asked for: more than fits, or still being read. */
  short: number;
  /** How many textures that is. */
  shortTextures: number;
  /** Levels taken off everything but figures so that it fits: 1 is hardly seen, 99 is the small levels only. */
  blurScene: number;
  /** Levels taken off skinned figures. */
  blurFigures: number;
  /** How many textures of raiseModelTextures are not at the size asked for. */
  heldShort: number;
}

/**
 * Keep all of the game's textures within `megabytes` (0, the default: no budget, they are only counted). What can't
 * stream (PNG and JPEG, texture arrays, fabrics, imposters, images, the sky) is counted first, 32 MB stay free for
 * textures being exchanged, and the streamed ones share the rest: the scene gets blurrier before the figures do, and
 * those before what raiseModelTextures asked for. Render targets and shadow maps are not in it.
 *
 * Call it BEFORE loading models: it turns texture streaming on for those loaded afterwards (KTX2 textures in a .glb),
 * unless the game called setTextureStreaming(0). With setTextureStreaming(mb) as well, the streamed textures stay
 * within the smaller of the two. Up to 768 MB a streamed texture always keeps its levels of 128 texels and less, else
 * of 256. The budget can change at any time; that floor is the one of when the texture was loaded.
 *
 * Nothing is refused: when what can't stream leaves no room, the streamed textures go to their small levels, the log
 * says once what takes the memory, and getTextureMemory().over by how much.
 *
 * While the system is short of memory the streamed textures keep to three quarters of what they held when that began, to
 * half when it is critical (of their share where that is less; less than 128 MB held counts as 128). From 10 seconds after
 * it is over a tenth comes back every 5, then twice as much each time up to the whole share. Only with a budget:
 * setTextureStreaming alone keeps its own whatever the system says. iOS, tvOS and visionOS say so themselves, a
 * Mac only when it is critical, Android when the game's Activity passes it on (docs/porting-0.5.md).
 *
 * TEXTURE_BUDGET_AUTO takes what suits the device's memory. False for a number that is no budget, for AUTO on a system the
 * engine has no number for, and on the web, where nothing streams.
 */
export function setTextureBudget(megabytes: number): boolean {
  return bloom_set_texture_budget(megabytes) !== 0;
}

/** What the textures take now, by what they are for, and how the budget is met. It looks at every texture: for a
 *  readout now and then, not for every frame. */
export function getTextureMemory(): TextureMemory {
  // The first one counts, the others read that count: it has to stay first.
  const budget = bloom_texture_memory(0);
  return {
    budget: budget,
    share: bloom_texture_memory(1),
    total: bloom_texture_memory(2),
    fixed: bloom_texture_memory(3),
    over: bloom_texture_memory(4),
    streamed: bloom_texture_memory(5),
    modelBlocks: bloom_texture_memory(6),
    modelUncompressed: bloom_texture_memory(7),
    arrays: bloom_texture_memory(8),
    fabrics: bloom_texture_memory(9),
    imposters: bloom_texture_memory(10),
    images: bloom_texture_memory(11),
    environment: bloom_texture_memory(12),
    other: bloom_texture_memory(13),
    renderTargets: bloom_texture_memory(14),
    shadowMaps: bloom_texture_memory(15),
    wanted: bloom_texture_memory(16),
    due: bloom_texture_memory(17),
    whole: bloom_texture_memory(18),
    short: bloom_texture_memory(19),
    shortTextures: bloom_texture_memory(20),
    blurScene: bloom_texture_memory(21),
    blurFigures: bloom_texture_memory(22),
    heldShort: bloom_texture_memory(23),
  };
}

/**
 * Before a camera cut: for `frames` frames the streamed textures are asked for from a camera at x, y, z with the vertical
 * angle `fovY` (degrees) as well as from the one in use, whichever needs more detail, so that the first frame after the
 * cut is sharp. Call it a second or two ahead, wait for texturesSettled() if the cut can wait, then cut.
 *
 * It asks for what is drawn, and for scene nodes that are visible though out of the present view; a model nobody draws yet
 * is not known (raiseModelTextures is for those). It has no direction: what is behind the new camera is raised too. A new
 * call replaces the last one, 0 frames ends it. It stays within the budget.
 */
export function hintTextureView(x: number, y: number, z: number, fovY: number, frames: number): void {
  bloom_hint_texture_view(x, y, z, fovY, frames);
}

/** Whether all streamed textures have the detail asked of them, by the screen, hintTextureView and raiseModelTextures, as
 *  far as the budget allows. After loading a model or moving the camera it knows of it two frames later. True where
 *  nothing streams. */
export function texturesSettled(): boolean {
  return bloom_textures_settled() !== 0;
}
