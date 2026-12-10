# Suspected: mesh distance fields baked in one frame share one mesh's parameters

Found by reading, 10 December 2026, at `gi_bake.rs`, `Renderer::bake_pending_sdfs`. **Not reproduced.** Not fixed here: a fix changes pictures.

**What should happen.** Each pending mesh gets a distance field baked from its own triangles, inside its own bounds (`SdfBakeParams`: `aabb_min`, `aabb_max`,
triangle count).

**What the code does.** It takes up to 8 pending meshes per frame. For each it writes `SdfBakeParams` to the same buffer, `sdf_bake_uniform`, with
`queue.write_buffer`, and records a compute pass that reads it. All the passes go into the frame's one encoder. wgpu applies `write_buffer` before the commands of the
submit, so every pass should see the last mesh's values: its bounds and its triangle count. With fewer triangles in the last mesh, the others are baked from part of their
triangles. The clipmap bake some hundred lines above has a comment on exactly this and makes a uniform per job.

The result is also written to the distance field cache on disk (`sdf_cache_writes`), keyed by the mesh's own hash, so a wrong field would be loaded again on later runs.

**Who is affected.** Only with hardware ray queries on (`hw_rt_enabled`; the function returns otherwise), and only meshes baked in the same frame as a later one. One mesh per frame is right.

**How to reproduce.** Empty the distance field cache. Add two meshes of clearly different size and triangle count in one frame, with ray queries on. Read back both
`mesh_sdf` textures. Then add each alone, in different frames, and read back again. If the reading is right, the first mesh's two fields differ.

**A fix.** A uniform per mesh, as the clipmap bake does, or one buffer with a dynamic offset. The cache needs a new version, or old files keep the wrong fields.
