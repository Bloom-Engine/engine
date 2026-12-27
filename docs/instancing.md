# Instanced draws

An instance buffer holds many placements of one mesh: position, rotation about Y, scale and tint, nine numbers each. An instanced material (`compileMaterialInstanced`) draws them in one call.

| Call | What it does |
|---|---|
| `createInstanceBuffer`, `createInstanceBufferLod` | Make a buffer from numbers in the script; the second thins it with distance. |
| `loadInstanceBuffer`, `loadInstanceBufferLod` | The same from a file, without a call per number. |
| `getInstanceBufferCount` | How many instances a buffer holds. |
| `drawMeshWithMaterialInstanced` | Draw a buffer. The CPU leaves out the cells of it that are out of view. |
| `drawMeshWithMaterialInstancedAt` | The same for instances the material moves by an origin. The GPU leaves out single instances that are out of view. |
| `drawMeshWithMaterialInstancedRange` | As `...At`, and only the instances within a range of distances. |

## Instance files

A file is `BINS`, a u32 version (1), a u32 count, then nine f32 an instance: x, y, z, rotation about Y, scale, tint r g b a. Everything is little-endian. The world streamer's `addTileInstances` reads the same files.

`loadInstanceBuffer(path)` returns 0 when the file is missing, cut short, of another format or version, empty, holds a number that is not finite, or holds more than the device has a buffer for. The log names the file and the reason. On the web a file under `assets/` is fetched before the game starts, like every other asset.

## Two levels of detail from one buffer

```ts
const stones = loadInstanceBuffer('assets/stones.bins');
const count = getInstanceBufferCount(stones);

// each frame: the detailed mesh up to 8 m, the simple one from there to 45 m
drawMeshWithMaterialInstancedRange(rock, detailed, 0, stones, count, 0, 8);
drawMeshWithMaterialInstancedRange(rock, simple, 0, stones, count, 8, 45);
```

A draw takes the instances at `near <= distance < far`. The distance is measured in 3D from the camera position the material reads (`view.camera_pos`) to the instance's position plus the draw's origin. Ranges that touch share no instance and leave none out, and each mesh pays vertices only for its own.

To hide the change of level, let the ranges overlap and fade in the material:

```ts
drawMeshWithMaterialInstancedRange(rock, detailed, 0, stones, count, 0, 9);
drawMeshWithMaterialInstancedRange(rock, simple, 0, stones, count, 7, 45);
```

```wgsl
let d = distance(view.camera_pos.xyz, in.instance_pos); // + the origin, if the draw has one
let detailed = 1.0 - smoothstep(7.0, 9.0, d);           // the simple mesh takes 1.0 - detailed
```

The two materials need their own parameters for the two directions of the fade. The engine's cut and the shader's distance agree to rounding, so end a fade a few centimetres inside the range if its last step would show.

The range works together with the thinning of `createInstanceBufferLod` and with the origin and margin of `drawMeshWithMaterialInstancedAt`.

### What each pass does

| Pass | What a ranged draw draws |
|---|---|
| Main view, opaque and cut-out, each split view too | Exactly the instances in the range and in view. |
| Sun shadows | Whole cells that reach into the range. The range is 3.5 m wider at both ends and its centre moves in steps of 4 m, so that cached cascades are not drawn again for every step of the camera. |
| Planar reflections | Whole cells that reach into the range, measured from the mirrored camera (the `view.camera_pos` of that pass). |
| Translucent materials | Whole cells that reach into the range. |
| Main view, when the buffer or the frame's shared output (below) is larger than the device can bind to a compute shader | Whole cells that reach into the range. |

The GPU copies the instances it keeps into one output that the draws it culls in a frame share. A ranged draw needs room there for every instance it tests, which is those of the cells in reach, at 48 bytes each, and the number of instances in the whole is rounded up to a power of two. A draw that would take the output past the device's limit (the smaller of `maxBufferSize` and `maxStorageBufferBindingSize`) falls back to whole cells, even when its own buffer is small. With a limit of 128 MiB there is room for about 2 million instances a frame.

A cell holds about 128 instances; a buffer of fewer than 512 is one cell (with thinning it is always divided). A dynamic buffer is one cell that reaches everywhere.

Where whole cells are drawn, two levels both draw the instances of a cell at their border. No instance is missing. For shadows and reflections that costs triangles and rarely shows. For a translucent material it does show: fade each level by the distance in the vertex stage (scale the vertex to the instance's position outside the range). It has `view.camera_pos` and `instance_pos` for that in every pass, and in the sun's shadow passes `view.camera_pos` is the main camera's.

An impostor attached with `setModelImposter` is not used by ranged draws.
