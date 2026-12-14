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

Since 2026-12-10 the pool is a field of its device (`Device::staging_pool`, `src/device/resource.rs`), and
`Device::drop` destroys what is in it. Before, it was one pool for the process, keyed by the device's address and
never emptied: the buffers were still alive at `vkDestroyDevice`, and a later device that the allocator put at the
same address was handed buffers of the dead one (an invalid `VkBuffer` on Vulkan, a crash in MoltenVK; nothing to see
on Metal). The limits (64 MiB, 64 buffers per class) are now per device. Test: `native/shared/tests/second_device.rs`,
meant to be run on Vulkan under the validation layer (`WGPU_BACKEND=vulkan WGPU_VALIDATION=1 WGPU_DEBUG=1`).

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

## Render passes by label (2026-12-14)

`src/command/mod.rs`: with `BLOOM_PASS_STATS` set, the encoder's render-pass dispatch (`ArcCommand::RunRenderPass`)
keeps each pass's draws and triangles under its label, `[passes, draws, triangles]`, as the growth of the counters
above while the pass is encoded (Bloom encodes on one thread). `bloom_wgpu_pass_stats` hands them out and empties the
list; `app_services::device_info::pass_stats_mark` prints them in the same format as Bloom's own backends
(`gpu/totals.rs`). Off, a pass costs one cached check.

**Known wrong (2026-12-14): the draw and triangle totals.** In the Bethlehem game with a full-screen card up, from
frame 2100 on, `bloom_wgpu_counters` reports 2,719 to 2,745 draws and about 16.1 M triangles a frame (frames 2161 to
2641). The labelled rows of the same frames add up to 29 passes and 39 draws, the same as Bloom's Metal per label and in
total. The pass counts agree (29 render passes), so the gap is in draws only. They have the size of a town frame, not
of a card frame.
- The totals and the labels read the same two atomics, so the extra draws must be counted outside an
  `ArcCommand::RunRenderPass` bracket.
- Ruled out by reading: render bundles (Bloom makes none), and indirect draws (they count in the bracket too).
- Not found: which encoder or thread adds them, or whether the counters are read across frames in a way that adds an
  earlier frame's draws.
- The label rows are the ones to trust on wgpu. The totals are not worth more time, since they leave with wgpu.

## What wgpu tracks, read from outside (2026-12-10)

Two features that only test builds of `bloom-shared` turn on. With neither, this crate is as before.

`bloom-usage-dump` (the engine's `graph-check` and `vulkan-hybrid`), in `src/bloom_dump.rs` and one-line taps:

- The usage scope of every render pass, every dispatch, and every copy and clear, per thread
  (`track/texture.rs`, `track/buffer.rs`, `command/{render,compute,pass,mod,transfer,clear}.rs`). The engine's
  graph check holds its declared accesses against them.
- The device tracker's state of every texture and buffer after each submit (`device/queue.rs`, before
  `pending_writes.pre_submit`). `vulkan-hybrid` derives the image layouts wgpu left behind from it.
- For every texture view, its texture, mips, layers and a serial number, by the address of its backend object
  (`device/resource.rs`, at the end of `create_texture_view`). Entries are never removed; a later view at the same
  address replaces the entry.
- Every WGSL text a shader module is created from, written to `BLOOM_WGSL_DUMP_DIR` if that is set
  (`device/resource.rs`): the input of the shader cooker.
- `snatch.rs`: `Snatchable::peek`, to read a backend object's address without a guard.

`bloom-moltenvk` (the engine's `vulkan-reference`): compute pipelines are made with
`zero_initialize_workgroup_memory: false` (`device/resource.rs`). MoltenVK 1.4.2 cannot translate naga's zeroing
of an array in workgroup memory (`docs/vulkan-backend-known-issues.md`). Only for wgpu's Vulkan backend on a Mac.
