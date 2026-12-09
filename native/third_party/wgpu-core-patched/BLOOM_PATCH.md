# wgpu-core 29.0.3, patched for Bloom

Upstream crates.io `wgpu-core` 29.0.3 with one change in
`src/command/ray_tracing.rs` (search for "Bloom patch"):

- A BLAS created with `AccelerationStructureUpdateMode::PreferUpdate` and
  `AccelerationStructureFlags::ALLOW_UPDATE`, once a submitted command buffer
  has built it, is refitted in place on later builds (hal `Update` mode with
  the BLAS as its own source). Upstream 29 always does a full rebuild.
- The scratch offset uses the larger of the build and update scratch sizes.

Used by the Apple platform crates through `[patch.crates-io]`. Bloom rebuilds
its skinned-mesh BLASes every frame; see `DYN_BLAS_REFIT` in
`native/shared/src/renderer/mod.rs`. Drop this copy when upstream implements
BLAS updates.

## Staging buffer pool (2026-11-20, Home Stretch build 21)

`src/resource.rs` (search "Bloom: a pool"): `StagingBuffer::new` takes a buffer of its power-of-two size class
(256 B .. 4 MiB) from a pool, and `FlushedStagingBuffer::drop` (after its submission completed) puts it back instead
of destroying it; at most 64 MiB and 64 buffers per class are kept. Upstream creates a GPU buffer for every
`queue.write_buffer`, which on Metal was about 5% of the main thread in Bloom games.

## No empty "Pre Pass" command buffer on Metal (2026-12-08)

`src/command/mod.rs` (`CommandEncoder::pre_pass_is_empty`, search "Bloom patch"), used in `src/command/render.rs` and
`src/command/compute.rs`: upstream records every render and compute pass into a raw command buffer of its own and
inserts a second one before it ("(wgpu internal) Pre Pass") for the pass's barriers, the clears of discarded surfaces,
the query resets and the indirect-draw validation. The Metal hal ignores barriers, so when none of the other three is
pending that command buffer is empty; it is no longer created (one `MTLCommandBuffer` created, committed and released
per pass, about 30 a frame in a Bloom game). The device tracker still takes the pass's usages. Other backends are
unchanged. `BLOOM_WGPU_PRE_PASS=1` restores the upstream behaviour (for A/B measurements).

## Draw, triangle and pass counters (2026-12-09)

`src/command/mod.rs` (the end of the file, `bloom_wgpu_counters`): four process-wide counters, the draw calls, the
triangles of direct draws (`count / 3 * instances`; an indirect draw counts as a draw, its triangles are not known
here), the render passes and the compute passes begun. They are added to in `src/command/render.rs` (`draw`,
`draw_indexed`, `multi_draw_indirect`, `command_encoder_begin_render_pass`) and `src/command/compute.rs`
(`command_encoder_begin_compute_pass`), one relaxed atomic add each. Bloom reads them once a frame
(`app_services::device_info::frame_counters_mark`) for an on-device diagnostics readout (`getFrameCounter`).
