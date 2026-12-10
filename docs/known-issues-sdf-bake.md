# The per-mesh distance field bake: wrong as written, but switched off

Found by reading `Renderer::bake_pending_sdfs` (`gi_bake.rs`), 10 December 2026. **No picture is affected**, so nothing was changed.

**It never runs.** The only place that queues a mesh for it is `scene.rs`, behind `let mesh_sdf_consumed = false;` (since 02951e37, 9 August 2026). The comment there
says why: no trace path samples per-mesh fields, they are for a later merge of moving objects. Before that commit the bake ran with hardware ray queries on, but nothing read the result then either.

**What is wrong.** For each of up to 8 pending meshes it writes `SdfBakeParams` (the mesh's bounds and triangle count) to one buffer with `queue.write_buffer` and records a
compute pass that reads it. All passes go into the frame's one encoder, and wgpu applies `write_buffer` before the commands of the submit. So every pass would see the last mesh's
bounds and triangle count. Read, not run.

**Before switching it on:**
1. Give each mesh its own parameters, as the scene clipmap bake in the same file does.
2. Raise `FILE_VERSION` in `sdf_cache.rs`. The results are cached on disk by mesh hash (`~/Library/Caches/bloom/sdf` on a Mac), so fields from before 9 August, which may be wrong, would
   be loaded instead of baked.
3. Test it: point `HOME` at an empty folder, bake two meshes of different size in one frame, then each alone, and compare the cache files.
