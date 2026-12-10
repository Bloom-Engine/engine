# The `gpu` interface

What the renderer programs against once the wgpu aliases in `native/shared/src/gpu` are replaced. So far only the buffer
types, the device and recording wrappers, and the render targets exist. The audit below describes `gpu-layer` at 6c358f68; what changed since is under "Done". The audit's per-site lists are in `gpu-interface-audit.md`.

Rules: the backend is a compile-time choice; the wgpu backend must do per frame what the renderer does today and no
more; explicit, not tracked: a native backend never has to find out something the render graph already knows. One
exception, the objects Vulkan needs for a pass, is in section 4.

Words used below: a **plan** is a `CompiledGraph`; a **node** is one of its passes (`hdr_scene`, `ssgi`); a **GPU pass**
is one render or compute pass. A node can hold several GPU passes.

## What the audit says

Call sites in `native/shared/src`, without comments and definitions. The plan's 236 `create_bind_group` sites are 133
`create_bind_group(` lines plus 103 `create_bind_group_layout(` lines.

| Call | Outside tests | Every frame | On a game call or content edit | Captures, diagnostics | Cached |
|---|---|---|---|---|---|
| `create_bind_group` | 127 | **4** | 11 | 6 | 106 |
| `create_view` | 135 | **3** | 20 | 4 | 108 |
| `create_buffer` | 133 | **0** | 0 | 8 | 125 |
| `create_buffer_init` | 42 | **0** | 6 | 0 | 36 |

Every frame, while the feature is in use:

| Site | What | Change |
|---|---|---|
| `renderer/pt_dynamic_skin.rs:242` | one bind group **per skinned mesh**, with ray tracing on | keep per mesh; rebuild when a buffer is replaced |
| `renderer/material_system.rs:2199` | scene inputs, with translucent draws | key by plan and allocation epoch, as the weighted resolve does |
| `renderer/refractive_reflections.rs:160` | refraction inputs | same |
| `renderer/impulse_field.rs:253` | impulse field | two, one per ping-pong side |
| `renderer/mod.rs:13253`, `12963` | view of the surface image | the surface hands out the view (below) |
| `renderer/mod.rs:12969` | view of the depth texture, 2D path | keep it with the texture |

A game can also make these run every frame: `bloom_begin_texture_mode` creates a depth texture and two views per call,
and editing a retained material rebuilds its uniform buffer, views and bind group.

**Buffer writes are the larger cost.** 130 `write_buffer` sites outside tests; 42 ran every frame in at least one run,
11 to 31 calls and 19 to 190 KB per frame in the test scenes (median 14 calls, 22 KB). wgpu takes one staging buffer and records
one copy per call. `submit_draw_instanced` makes one 224-byte call **per draw**. That is the plan's "creating and
destroying GPU buffers every frame in `submit_draw_instanced`": the function itself creates nothing in steady frames.
In the Mac wolf trace all 68 buffer-creation samples under it (of 5,632 on the thread) are wgpu's
`StagingBuffer::new`. Our wgpu-core patch pools those, but keeps at most 64 per size class; more draws than that
allocate again, which fits the trace but was not tested separately.

## 1. Resources and handles

```rust
pub struct Buffer(..); pub struct Texture(..); pub struct TextureView(..);      // backend type inside, no id, no Arc of ours
impl Device {
    fn create_buffer(&self, d: &BufferDesc) -> Buffer;       // BufferDesc { label, size, usage, memory }
    fn create_texture(&self, d: &TextureDesc) -> Texture;
    fn create_view(&self, t: &Texture, d: &ViewDesc) -> TextureView;
}
pub enum Memory { Gpu, Upload, Readback, Transient }         // Transient: never leaves tile memory
```

Formats, usages and descriptors are Bloom's and are converted at creation. The graph's `TextureUsage`/`BufferUsage` become
the only usage types (today `transient.rs` converts them to wgpu's).

**Unwritten memory reads as zero.** A buffer or texture made through this layer reads as zero until something is written to it, on every backend.
wgpu promises it and the engine relies on it (5b). Metal, Vulkan and the consoles do not give it for GPU memory, so a native backend clears when it creates:
buffers and textures with a fill or copy, multisampled targets with a clear pass. The cost is at creation, never per frame. `Transient` targets have no memory to
clear; their first pass must clear or discard.

**Lifetime.** wgpu keeps a resource alive until the GPU is done. A native backend needs the same without reference counts
per use: dropping a handle puts it on the device's list for the current frame, freed when that frame's fence passes.

**Handles are `Clone`.** 32 places outside tests clone a GPU handle by name, and three structs that hold handles are cloned whole. The
renderer relies on it: retained nodes with the same mesh share its buffers and distance field (`scene.rs`, `SharedSceneGpuResources`), batches share
material groups, planar probes hand their views to materials, the world streamer passes textures between threads. So a handle is a
reference-counted pointer. The count changes at clone and drop only, never when a handle is bound, recorded or submitted; the last drop puts the
object on the frame's list. Per frame that is a few clones today (a kept bind group handed out, a target view in texture mode).

| | Metal | Vulkan | D3D12 | WebGPU | wgpu backend |
|---|---|---|---|---|---|
| Buffer, texture | `MTLBuffer`, `MTLTexture` from a heap | `VkBuffer`/`VkImage` in our own allocator | placed resource in a heap | same names | same call |
| View | texture view | `VkImageView` | CPU descriptor | same | same call |
| `Transient` | memoryless | lazily allocated memory | none, `Gpu` | none | plain texture |

## 2. The frame arena

```rust
impl Device { fn create_frame_buffer<T: Pod>(&self, label: &str) -> FrameBuffer<T>; }      // exists, a uniform buffer
impl FrameBuffer<T> { fn write(&self, queue: &Queue, value: &T); }                          // exists, always the whole value
pub fn frame_ended(device: &Device, queue: &Queue);                                        // exists, after the frame's last submit
impl Frame { fn alloc(&self, bytes, align) -> ArenaSlice; }
impl Encoder { fn update_buffer(&mut self, b: &Buffer, at: u64, data: &[u8]); }             // rare changes to a long-lived buffer
```

- `FrameBuffer` is one `T`, written in every frame that reads it. Native: `FRAMES` copies in mapped memory, the write is a memcpy,
  `frame_ended` moves to the next copy. wgpu: one copy, and the write is today's `write_buffer`. 33 uniform buffers use it.
- Not converted, because they break that rule or are not one whole value: `per_view_buffer` (its tail is written again), the lighting buffer (dirty
  ranges), the local light shadow parameters (written on change), the prefilter uniforms (several submits), and the pools of draw, joint, shadow and
  vertex data, which are for `alloc`.
- **The check.** `cargo test --features frame-buffer-check` overwrites every `FrameBuffer` after each frame and reports a second write within one. It
  finds only what a test draws and a picture shows: leaving out every 7th write of the SSAO blur parameters changed one golden frame. So each
  buffer was also checked by reading that its write comes before the pass that reads it, in the same frame.
- The golden tests never write four of them. What the reading found:

| Buffer | Write before use |
|---|---|
| `gpu_driven_cull_params` | `GpuDrivenRenderer::prepare` writes it and records the only pass that binds it, some lines later. Both are behind the same early return |
| `vfog_params` | `record_volumetric_fog` writes it, then records the three passes that bind it (scatter, integrate, apply), without a branch between |
| `vsm_gpu_receiver_params` | `record` writes it, then records the one pass that binds it, without a branch between |
| `virtual_geometry_visibility_frame` | `record_producers` writes it as its last step and only then sets `prepared`; the raster and shading draws need `prepared`, which every frame's start clears |

- **`sdf_bake_uniform` must not become a `FrameBuffer` as it stands.** `bake_pending_sdfs` writes it in a loop, once per mesh, and records a pass after
  each write, all in one submit. The bake is switched off today. See `known-issues-sdf-bake.md`.
- `update_buffer` is for buffers written only on change (13 sites ran now and then). In a `FrameBuffer` the other
  copies would keep the old value; this is the mistake to expect when moving sites over.
- `alloc` is for per-draw data: one slice for all draws, one write. It also replaces the per-draw `write_buffer`
  on wgpu and is worth doing before any native backend.
- wgpu applies `write_buffer` at submit, so the last write of a frame wins for all its draws. Mapped memory behaves the
  same only while nothing is submitted before the frame's last write. The check above reports a `FrameBuffer` written twice in a frame
  (split screen's views count as a frame each); it reported none in the golden tests.
- The submits in the middle of a frame, until they are gone, and what each one reads:

| Submit | `FrameBuffer`s it reads | Written again in the same frame |
|---|---|---|
| `morph_pass.rs:937` | `params_buffer`; the instances' morph weights (`weights_buffer`), not converted yet | not found in the code |
| `mod.rs` aerial perspective | `aerial_perspective_uniform_buffer` | no: none in the code, none reported by the check |
| `geometry_arena.rs:227` | none, it copies GPU buffers | - |
| **split screen**, one submit per view | **every per-view one**: camera, lights, shadow cascades, node and per-draw uniforms | yes, for the next view, until the change below |

- **Split screen becomes one submission.** Per-view data is small and its cameras are known when the frame starts, so each view gets its own
  slice of the frame arena (camera, lights, shadow matrices, node and per-draw uniforms) and all views are recorded into the frame's encoder.
  Then one copy per frame in flight holds everywhere. The work is in the buffers that are written per view today with `write_buffer`; on wgpu
  all of them would take the last view's values if the submits were merged without it. Nothing found so far needs a submit between views: the
  occlusion readback is already off while split. Fallback if something does: copies per frame and view.

Metal: shared `MTLBuffer`. Vulkan: host-visible, coherent, device-local where the device has it. D3D12: upload heap, constant buffers on
256 bytes. WebGPU: no mapped path, stays on `writeBuffer`.

## 3. Bind groups

```rust
fn create_bind_group(&self, layout: &BindLayout, entries: &[Bind]) -> BindGroup;          // cold
fn create_frame_bind_group(&self, layout: &BindLayout, entries: &[Bind]) -> FrameBindGroup; // holds FrameBuffers
pass.set_bind_group(i, &group, offsets);
```

A `FrameBindGroup` is `[BindGroup; FRAMES]`, indexed by the frame: no offsets to patch and nothing created per frame. On wgpu it is
one bind group. Dynamic offsets stay for pooled per-draw data (4 layouts use them today).

| | What a bind group is | Cost of `set_bind_group` |
|---|---|---|
| Metal | argument buffer, filled at creation | one `setBuffer` per stage, plus residency |
| Vulkan | `VkDescriptorSet` | one call |
| D3D12 | range in the shader-visible heap; **samplers need a second range** | one or two root tables |
| WebGPU, wgpu | same object | as today |

- wgpu on Metal sets every buffer, texture and sampler of a group one by one on each `set_bind_group`. Argument buffers
  are most of what a Metal backend can win per draw, and residency (`useResource`) must then be declared: per plan, not per draw.
- D3D12 root signatures and Metal slots depend on the layout of *all* groups, so `PipelineLayout` stays an explicit object.

**Metal argument buffers: tier 1 is the floor.** From Apple's feature set tables (23 October 2026): tier 2 starts at family Apple6 (A13). The A12Z iPad
and the Apple TV 4K (2nd generation, A12) are Apple5, so tier 1. Its limits there, per stage: 96 buffers, 96 textures, 16 samplers (tier 2 on Apple6: no
limit, 1M, 128). And from Apple's argument buffer guide: in tier 1 the layout is private and must be written by an `MTLArgumentEncoder`;
**writable textures are not allowed**; no pointers to other argument buffers; the GPU cannot change the contents.

- A bind group is a fixed-layout argument buffer filled at creation. On tier 1 through the encoder, on tier 2 (iOS/tvOS 16, macOS 13) by
  writing `gpuAddress`/`gpuResourceID`. Same shader source, two ways to fill.
- Layouts with a storage texture (28 such entries in the code, all for compute) are bound directly on tier 1. They are few per
  frame and are not in the draw loops.
- `global_material_indirection_layout` and `pt_tex_layout` use arrays of textures. They already need a higher capability tier and can require tier 2.
- 16 samplers per stage counts all groups together, and `constexpr` samplers too. Not yet checked against every pipeline.
- Dynamic offsets: an argument buffer cannot hold them. The per-draw slot is a plain `setBuffer` offset beside the argument buffers.

## 4. Targets and passes

```rust
let mut pass = enc.begin_render(&gpu::RenderTargets {
    label,
    color: &[Some(gpu::ColorTarget::new(&hdr, gpu::LoadOp::Load, gpu::StoreOp::Store))],
    depth: Some(gpu::DepthTarget::new(&depth, gpu::LoadOp::Clear(1.0), gpu::StoreOp::Discard)),
    timestamps,
});
pass.set_pipeline(&p); pass.set_bind_group(..); pass.set_vertex_buffer(..); pass.draw_indexed(..);   // drop ends it
```

- The targets are borrowed and described on the stack where the pass begins. The renderer keeps no object for them. The
  first version had a kept `TargetSet` beside each of about 50 passes; one missed rebuild after a resize would have drawn into a
  texture no longer used, without an error, and only Vulkan without dynamic rendering needs such an object.
- The load op is an argument. The 8 passes that choose it per frame pass the one they want.
- The store op has no default: `Store` and `Discard` are the same amount of typing, and a pass has to say one. Most passes
  say `Store` today. The graph knows the last use, so the op can later be **derived**; that changes a backend's work, not the picture, and is a separate step.
- No resolve targets, stencil or depth slices: the renderer uses none. They are added with their first user.
- The surface returns `SurfaceFrame { view, index }`.

| | `begin_render` |
|---|---|
| Metal | fills an `MTLRenderPassDescriptor` |
| Vulkan | `vkCmdBeginRendering`; or a kept `VkRenderPass` and `VkFramebuffer` (below) |
| D3D12 | `OMSetRenderTargets`, or a D3D12 render pass on tile GPUs |
| WebGPU, wgpu | fills the descriptor on the stack |

**What a backend may keep by itself.** This is the exception to "explicit, not tracked". It covers these objects and no others:

| | Key | Dropped |
|---|---|---|
| Vulkan without dynamic rendering: `VkRenderPass` | formats, samples, load and store ops | with the device; bounded by the passes in the code |
| the same: `VkFramebuffer` | the render pass, the identity of each view, the size | before any view in it is destroyed, which the drop list already delays until the GPU is done with it; a swapchain image's with the swapchain |
| Metal: a pool of `MTLRenderPassDescriptor` | none: any free one is refilled completely | with the device. **Only if** making one per pass shows up in a profile |

The renderer cannot see these objects, and a stale one cannot be picked: a replaced target is a new view with a new identity.
The cost is one lookup per render pass, some tens per frame. Our wgpu-hal fork keeps framebuffers this way
(`third_party/wgpu-hal-patched/BLOOM_PATCH.md`): on a Pixel, none made in steady frames and at most 20 alive. A view made
every frame defeats it, so views of render targets are kept.

**The identity of a view** is given when the view is made and is never used again while the program runs. A backend never
hashes what a view describes, and never uses the API's own handle or address, which may be given out again after the view is destroyed:

| | Identity |
|---|---|
| wgpu | wgpu's own: `TextureView` is `Eq` and `Hash` by its inner object, valid as a key while the key holds the view. `RecentBindGroups` relies on this. In our wgpu-hal fork, a 64-bit counter |
| Vulkan | a 64-bit counter on the device, stored in the `TextureView`. Not the `VkImageView`, whose value can return |
| Metal | none needed for passes. Where Bloom's own caches compare views: the same counter, not the `MTLTexture` address |
| D3D12 | none needed for passes; the same counter for Bloom's caches. Not the descriptor slot, which is reused |

**Recording contexts.** `Encoder`, `RenderPass` and `ComputePass` are `#[repr(transparent)]` over the backend's object, are `Send`,
and borrow nothing from the renderer. To record in parallel, each GPU pass gets its own `Encoder` from the `Frame`, submitted in plan
order. Serial recording keeps one `Encoder` per frame, as now. Natively: a command buffer per encoder on Metal, a
`VkCommandPool` per thread and frame on Vulkan, a command allocator per thread and frame on D3D12. wgpu: one `CommandEncoder` each.

Recording in parallel is out of scope until Metal runs serially. The contexts stay `Send`, nothing more is built for it.

Two places submit on their own in the middle of a frame: `morph_pass.rs:937` and `mod.rs:11865` (aerial
perspective); `geometry_arena.rs:227` does when the arena grows. They must become nodes or GPU passes of the frame's encoder; an early submit breaks the arena rule in 2.

## 5. Pipelines

`RenderPipelineDesc` is Bloom's, with the target formats taken from a `TargetLayout` (formats, samples), never from a pass.
Shaders enter as `ShaderId` of a cooked module: WGSL for wgpu and WebGPU; metallib, SPIR-V, DXIL or the
console's own format otherwise. `LazyPipeline` (compile on worker threads, wait only for the one needed) stays above the interface.
Vulkan needs a compatible `VkRenderPass` from the `TargetLayout` unless it uses dynamic rendering. D3D12 and Metal need
only formats. Pipeline caches are the backend's, keyed by Bloom's descriptor hash.

**No compile outlives its device.** Dropping a device's owner must not leave a thread compiling on that device: some drivers crash when the process exits meanwhile. The renderer joins its
prewarm threads when it is dropped (`lazy_pipeline::Prewarming`). A backend that compiles on threads of its own joins them in its device's drop. The Metal backend has none.

## 5a. Shaders

Today: 103 bind group layouts; WGSL from Rust constants and `.wgsl` files, with `#include` and text substitution resolved at run time (`shader_library`);
one pipeline-overridable constant (`BLOOM_DETAILED_SURFACE`, 3 modules); no immediates. Games also compile their own WGSL materials.

| Question | Plan, to be tested by the prototype |
|---|---|
| WGSL to MSL | naga's MSL writer, the translation wgpu already uses, run at cook time. **Tested, see 5c** |
| Argument buffers | naga writes direct bindings only. A pass over its output gathers each group's arguments into a struct. **Tested, see 5c** |
| Includes, substitutions | resolved by the same Rust code at cook time; each variant is one module, named by the hash of its final text |
| Overridable constants | resolved by naga at cook time, one module per value. Two values exist, so this stays small |
| Cache | `metallib` per module and platform (macOS, iOS, tvOS, visionOS have separate ones), keyed by text hash and compiler version. Compiling offline needs Apple's Metal Toolchain (a separate Xcode download, not installed on the Mac used here) |
| Shipping | one archive beside the assets, loaded by `ShaderId`; a pipeline archive (`MTLBinaryArchive`) can follow |
| Game materials | cooked with the game; hot reload in development translates at run time with the same code |

## 5b. Bringing Metal up

Two ways. **Hybrid**: one build where wgpu owns device, textures and frame, and single passes are drawn natively into its textures
through `as_hal`. **Separate**: a full second backend, exercised only by tests of single passes until the whole frame runs.

| | Hybrid | Separate |
|---|---|---|
| First comparison with a real frame | after one pass | after all passes |
| Finding a wrong pass | swap one pass, compare goldens | compare whole frames |
| Cost | wgpu does not see native use: its tracking and the command buffer's order have to be kept right by hand; interop code that is thrown away | test scaffolding per pass |

**Decided: hybrid, as a test-only build of the `gpu` module, never in a shipping one.** The renderer's passes are written against `gpu::`, so a native pass beside a wgpu
one needs no second version of the pass if the module itself can be both. With a feature `metal-hybrid`:

- wgpu creates textures and buffers; the Metal code takes their `MTLTexture` and `MTLBuffer`. Pipelines and bind groups are created twice.
- `RenderPass` and `ComputePass` are either wgpu's or Metal's, chosen by the pass's label from a list in the environment. The calls are a closed list
  already (`wgpu_commands.rs`), so this is one `match` per call, in this build only.
- `CommandEncoder` starts a new wgpu encoder around each native pass; `finish` returns them all and they are submitted together, in order.
- One pass at a time goes into the list, and the golden frames are compared after each.

What it tests is the real Metal code: pipelines, argument buffers, encoders, residency. Scaffolding is the `match`, the split encoder and the borrowed textures.
It does not test memory, synchronisation between passes, presentation or lifetimes: wgpu still does those.

**Order.** One fullscreen post pass to settle the plumbing, then the draw-heavy passes: depth prepass, shadows, scene. That is where the gain per draw is and where
argument buffers and residency are really tested.

**When the hybrid ends.** When the scene, shadow and depth passes run natively, the next step is the native device, resources and frame: memory, synchronisation, presentation,
lifetimes. Not more passes in the hybrid.

**Costs that are the hybrid's only.** They stay inside the feature and change nothing in the interface:

| Habit of wgpu | What the hybrid does |
|---|---|
| It panics when one encoder records both ways | `CommandEncoder` closes the wgpu encoder before a native pass and opens another after it. The renderer still sees one |
| It clears what it has not seen written: over what a native pass wrote, or not at all when only a native pass reads it | `create_texture` and `create_buffer` make the resource with `metal` and clear it there. wgpu takes what it is handed as written. Its own passes store where the renderer asks for a discard, because a discard makes it forget |

The second is more than a habit of the hybrid's: **the engine relies on it.** `scene_compose_pass` samples a texture that no pass has written. Without the
zeros 85 of 89 test frames came out wrong. Hence the rule in section 1. Which textures are read before their first write is to be logged when the native
device exists, and listed as a known issue. Found by reading, not confirmed by a run; each is read by a pass that always runs while its writer is off:

| Texture | Read by | Not written when |
|---|---|---|
| SSR result or history, `ssgi_rt_views`, `bloom_mip_views[0]`, `aerial_perspective_view` | `scene_compose_pass` | SSR, SSGI, bloom, the procedural sky are off |
| `ssao_rt_view` | `ssao_blur_pass` | SSAO is off |
| `exposure_views[src]` | the composite | auto exposure is off |
| the read side of the TAA, SSR, SSAO, probe and fog histories | their own passes | first frame |

**State, 10 December 2026.** `src/gpu/hybrid.rs` and `src/gpu/metal/`. All render and compute passes can be recorded natively, ray queries included. Copies and timestamps are still wgpu's, and stay so until the native frame.

```
cargo test --release --features metal-hybrid --test golden_render      # in native/shared, with
BLOOM_NATIVE_PASSES='bloom_depth_prepass,shadow_pass_*'                # labels to record natively, or '*'
BLOOM_SPLIT_PASSES=...                                                 # recorded by wgpu, with the hybrid's costs around them
BLOOM_PASS_STATS=file                                                  # passes, draws and GPU time per label
BLOOM_PASS_ALONE=1                                                     # one command buffer at a time, for the GPU times
```

Pictures: the golden tests' 1,769 frames against the base build, bit for bit, no tolerance. "Unstable" are the frames that also differ between runs of one wgpu build.

| Native | Passes in the test run | Draws | Counts against wgpu | Frames that differ |
|---|---|---|---|---|
| `bloom_depth_prepass` | 5,600 | 10,829 | equal | 0 (1 from the shared cache below) |
| `shadow_pass_dynamic`, `shadow_pass_static` | 3,951 | 7,797 | equal | 0 |
| `bloom_hdr_pass` (the scene) | 5,600 | 14,075 | equal | 0 |
| every render pass, 40 labels | all | all | equal | 0 |
| every render and compute pass, the compute-heavy ones below | all | all | equal, but for `occlusion_reduce_pass` | 0 |

Metal's API validation reports nothing in the run with every pass native. The golden tests do not cover the GPU-driven path, whose materials use arrays of textures. For that the visibility buffer and virtual geometry tests give the same results
both ways, and the last frames of render-perf's three workloads are identical.

`occlusion_reduce_pass` is left out of a frame while its last readback is under way, so its count depends on timing, with wgpu as well.

| Compute pass | Passes in the golden run | What it covers |
|---|---|---|
| `froxel_assign_pass` | 3,967 | buffers written by one pass, read by the next |
| `probe_place`, `_trace`, `_temporal`, `_spatial`, `_resolve` | about 1,800 each | storage textures, histories |
| `hiz_chain_pass` | 1,620 | 5 dispatches, each reading what the one before wrote |
| `ssao_pass` | 1,522 | storage textures |
| `pt_pass`, `pt_atrous2`, `probe_trace_hw_pass`, `wsrc_bake_hw_pass` | 1,371, 239, 530, 135 | ray queries, arrays of textures |
| `virtual_geometry_*`, `gpu_driven_frustum_cull`, `vsm_gpu_receiver_mark` | in other tests | indirect dispatch, buffers for indirect draws |

- Not natively recorded: five passes of tests that let wgpu make the layout from the shader. The engine does not do that.
- Never run by any test here: `vfog_scatter`, `vfog_integrate`, `sdf_bake` (dead code).
- **On the A12Z class**, 71 of the 94 compute pipelines of section 5c build. The 23 others are the passes that trace rays (`pt_pass`, `probe_trace_hw_pass`, `wsrc_bake_hw_pass` and the card light's
  ray variant) and those that index arrays of textures (the path tracer). They fail with direct bindings too, and the capability tiers do not start them there.

Instructions per frame of the render thread (`tools/render-perf/instructions.py`, 1280x720, M1 Max). "wgpu" is the split build, so both columns carry the hybrid's costs and the
difference is the recording alone:

| Workload | Native | wgpu | Native | Change | Saved per draw |
|---|---|---|---|---|---|
| 4,608 draws in each of two passes (`BLOOM_GPU_DRIVEN=0`) | depth prepass | 205.4 M | 141.0 M | -31% | 14,000 |
| | scene pass | 205.5 M | 132.6 M | -35% | 15,800 |
| | every render pass | 208.7 M | 75.4 M | -64% | |
| 600 material draws | translucent pass | 9.05 M | 4.51 M | -50% | 7,600 |
| | every render pass | 11.17 M | 6.14 M | -45% | |
| The same 4,608, GPU-driven | depth prepass | 34.25 M | 33.06 M | -3% | |
| | scene pass | 34.31 M | 32.83 M | -4% | |
| | every render pass | 37.65 M | 33.67 M | -11% | |
| Static scene, 6 shadow draws | shadow passes | 3.11 M | 3.02 M | -3% | |
| | every render pass | 5.27 M | 4.68 M | -11% | |

- GPU-driven draws cost wgpu little, so there is little to gain. What is left there is the engine's own preparation of the scene.
- The native passes bind vertex buffers for Metal's own vertex fetch. wgpu lets the shader fetch, with bounds checks. The effect on the GPU was not measured.
- Argument buffers are encoded when a native pass first uses the group. In these workloads that is before the measured frames.

With compute passes native as well, and without the empty pass the hybrid used to record before each native one:

| Workload | Every pass, wgpu | Every pass, Metal | Change |
|---|---|---|---|
| Static scene | 3.54 M | 2.68 M | -24% |
| 600 material draws | 9.50 M | 4.32 M | -55% |
| 4,608 draws in two passes, GPU-driven | 35.57 M | 30.33 M | -15% |

**GPU time**, 4,608 draws in each of two passes, not GPU-driven, one command buffer at a time, 10th percentile of 230 frames, best of 6 alternating runs (other work on the Mac at the same time):

| Pass | wgpu | Metal | Change |
|---|---|---|---|
| `bloom_hdr_pass` (the scene) | 501 us | 469 us | -6% |
| `bloom_depth_prepass` | 355 us | 361 us | +2% |
| `taa_pass` | 335 us | 339 us | +1% |
| `hiz_chain_pass` | 20 us | 28 us | +40% |
| Sum of the frame's passes | 1,893 us | 1,913 us | +1% |

Most small passes took 1 to 3 us longer with Metal. **Explained and gone in the native backend, see 5d.** One suspect then is the measurement: wgpu commits a small command buffer of its own before each pass, so the GPU is awake when the pass starts.
Others are the argument buffers and, in the Hi-Z chain, the resources named between dispatches. It was the argument buffers.

**The goldens' one false alarm, fixed.** `gltf_blend_is_fractional_and_not_cutout_or_opaque`, frame 003, differed in some runs, in builds without any native pass too. Two caches of the scene's triangles were one per
process and compared by scene version only, so two engines in one process baked from each other's triangles. They belong to the renderer now (`sdf_clipmap_soup`): 0 of 100 runs differ, against 11 of 100 for the
build before, run in turns with it. A game has one engine and was not affected.

## 5d. The native Metal backend

Feature `metal-native`, `src/gpu/metal/native/`. No wgpu device is made. The `wgpu` crate is still linked: it lends plain data (formats, limits, descriptors without
objects) and naga. It cannot be combined with `metal-hybrid`, `graph-check` or `frame-buffer-check`.

- **Lifetimes.** A dropped object goes on its device's list. A submission takes the list and frees it when its command buffers are done. Command buffers do not count references.
  While an encoder is open the list waits. When the GPU is idle and no encoder is open, what was dropped is freed at once.
- **A bind group can outlive the texture handle it was made from**, and the engine does that. "The handle was dropped" does not mean "unused".
- **Writes** are copied to blocks of shared memory and recorded into one command buffer of their own, committed before the next submission's.
- **Zeros.** New memory is zeroed in that command buffer, when something is submitted, not when it is made. What is gone by then costs nothing. Zeroing at creation kept the targets a
  renderer makes and at once replaces: 230 MB more at startup.
- **Small groups are direct.** A group with at most 3 buffers (4 if only compute sees it), 12 textures and as many samplers as its index has slots (7, 3, 2, 2, 2) sets each member itself;
  the others are argument buffers. An argument buffer must be fetched before a shader starts, about 1 us for each dispatch or fullscreen pass. Direct groups cost the CPU -0.3 to +0.6%.
- Buffers the shader only reads are declared immutable in the pipeline, and shaders use the newest language version the system has, as wgpu does.

```
cargo test --release --features metal-native --test golden_render     # in native/shared; BLOOM_FRAME_DUMP_DIR=<folder>, then tools/compare_frames.py
tools/device_goldens.py                                               # the same on an iPad or iPhone
tools/render-perf/gputrace/passes.py                                  # GPU time, per frame and pass, of unmodified builds in turns
```

**Pictures, M1 Max.** 1,778 golden frames: 1,767 bit-identical to wgpu's, 11 differ that also differ between runs of one wgpu build, none else. API validation is silent. All unit tests pass, and the
other GPU tests have the same outcome, except that `dropping_a_renderer_releases_its_textures`, which cannot check anything on wgpu (its counters are off), passes.
`local_light_shadows` does its work only when run alone: 4 of 4 frames identical.

**Pictures, iPad Pro A12Z** (argument buffers tier 1). 1,631 frames on each backend: 1,599 bit-identical, 9 differ that also differ between two runs of wgpu there, 23 differ in one to three
pixels by one step of 255. Two runs of wgpu do not show those 23, so they are the backend's. Cause not looked for. API validation is silent.

**Cost, M1 Max, 1280x720.** Instructions of the render thread per frame (`end_frame`, median of 4 runs). GPU time: the time some pass ran, 5th percentile of 200 frames, mean of the best 3 of 8 runs, the two
builds and a second run of wgpu in turns, other work on the Mac at the same time. Memory: peak footprint of the process, median of 3.

| Workload | Instructions, wgpu | Metal | | GPU, wgpu | Metal | | wgpu again | Peak, wgpu | Metal |
|---|---|---|---|---|---|---|---|---|---|
| Static scene | 2.70 M | 1.43 M | -47% | 1,753 us | 1,655 us | -5.6% | +0.1% | 510 MB | 506 MB |
| 600 material draws | 8.84 M | 3.09 M | -65% | 898 us | 910 us | +1.4% | +3.4% | 504 MB | 521 MB |
| 4,608 draws in two passes, GPU-driven | 34.1 M | 30.1 M | -12% | 1,417 us | 1,261 us | -11.0% | +0.7% | 785 MB | 580 MB |

- `hiz_chain_pass` was 28.8 us with argument buffers against wgpu's 20.6, and 21.7 with direct groups in the same build. Now it is within the noise.
- `bloom_depth_prepass` of the third workload is 2 to 8% slower than wgpu's in every measurement, all of it in the fragment part. Not explained.
- The GPU's clock follows the load of the machine: one binary against itself gave -38% before the tool kept the GPU busy between frames. Never compare runs made one after the other.

**Not verified:** frame times in ms, the real game, presentation beyond the surface test's frames, iPhone, Apple TV, more than one frame in flight, the passes no test runs (`vfog_*`, `sdf_bake`).

## 5c. The Metal prototype

`tools/metal-prototype`, on an M1 Max, macOS. It is not part of the engine.

**Shaders** (`shaders <dir>`). Every WGSL module the unit and golden tests create: 149 different texts, 344 entry points (75 vertex, 175 fragment, 94 compute).
All are translated and compiled by Metal, with direct bindings and with argument buffers. Counted per entry point, 450 groups become argument buffers and 85
stay direct, because they hold a writable texture, an acceleration structure or an array of textures. 151 entry points need the buffer lengths naga asks for.
- Not covered: 13 labelled modules these tests do not create, the mobile and web variants, and game materials beyond the tests' own.
- Compiling is all that is shown here. Pictures were compared for one shader.
- The struct must hold every binding of the group, used or not, or later members move. The prototype takes them from the module; the backend must take them from the
  bind group layout. A binding with a dynamic offset has to stay outside the struct.

**One pass** (`pass`). The engine's RCAS pass, native, between two wgpu passes, all in one submit: 0 of 1,048,576 channels differ from wgpu's, in the pass
itself and in the wgpu pass that reads it. Metal's API and GPU validation report nothing.
- wgpu panics when one encoder is used both ways, so a native pass gets its own encoder. The order inside one submit holds.
- wgpu clears a texture it has not seen written, and it does not see native writes: with such a target the native result was lost. The hybrid has to make wgpu count each target as written.
- wgpu does not keep alive what only the native pass uses. The hybrid has to, until the submit is done.

**Cost** (`cost`). Instructions on the recording thread to record and submit, every draw changing a bind group of three; three runs within 2%:

| Passes x draws | wgpu | Native | |
|---|---|---|---|
| 50 x 1 | 4.10 M | 2.43 M | 1.7x |
| 1 x 100 | 527 K | 210 K | 2.5x |
| 1 x 1,000 | 4.01 M | 1.40 M | 2.9x |

That is about 4,000 instructions per draw against 1,400. The engine's draws bind more and were not measured.

**Tier 1** (`tier`, run on an iPad Pro with A12Z by `device.py`, 10 December 2026). The device reports tier 1, family Apple5. The binding design holds there:
- RCAS with an argument buffer against direct bindings: 0 of 1,048,576 channels differ.
- One argument buffer, encoded once from the layout without a shader, read by two entry points that each use part of it and write to buffers through it: 0 of 4,096 channels differ.
- That group of seven takes 280 bytes there and 56 on the M1 Max. So argument buffers are always written with an `MTLArgumentEncoder`, never as a struct from the CPU.
- All 149 modules compile, both ways. Compute pipelines were also built: 71 of 94. The other 23 fail the same way with direct bindings: 5 need hardware ray tracing, 18 are
  the path tracer's, which index an array of textures. Both already need a higher capability tier.
- Not tested there: render pipelines other than RCAS, and speed.

## 6. What the graph hands over

```rust
let gpu_plan = device.prepare_plan(&compiled, &allocation);      // on a new plan or a resize
gpu_plan.enter(&mut enc, step, side);                            // before a step
gpu_plan.leave(&mut enc, step, side);                            // after it, if the step is optional or repeated
pass.enter(&gpu_plan, step, side);                               // in a ComputePass, between dispatches
```

- `side` is a bit mask, one bit per pair of textures that swap each frame, because one step can touch two pairs that swap on their own.
- A step can be smaller than a GPU pass: `hiz_chain_pass`, `pt_atrous2` and the virtual geometry selection dispatch over what the dispatch before wrote. Vulkan and D3D12
  need a barrier there. A render pass needs none inside, so it has no `enter`.
- A step that repeats a number of times only the frame knows (shadow pages, cube faces, cascades) is entered once for the whole resource and left once. `leave` puts the
  resource back in its resting state. If the loop is empty or the step does not run, neither is called and the next reader's barrier is still right. There is no layer
  argument until a pass is found that reads one layer while another is drawn, or the whole-array transition is measured to cost something.
- Steps marked optional or repeated always have both calls; the check below fails when one is missing.

`prepare_plan` turns `CompiledGraph::transitions` into ready barrier batches with the real handles in them. `enter` issues one
batch. In the wgpu backend the prepared plan is a zero-sized type and `enter` is an empty inline function. Metal mostly needs nothing
here with tracked resources; with heaps and untracked resources it becomes fences.

**The graph does not carry enough for this today.** wgpu's tracker hides it. Needed before a native backend:

1. **Steps inside a node.** Transitions are listed per node, at its start, but one node records many GPU passes: `bloom` 7 in the test scenes,
   `ssgi` 5 compute and at times a render pass, `postfx_tail` several. `translucent` declares `COPY_DST` and then `SAMPLED` for the same texture in
   one node, so its transition cannot be placed. Nodes need an ordered list of steps with accesses.
2. **Subresources.** Accesses name whole textures. The bloom and Hi-Z chains read one mip and write the next.
3. **Write after write.** `plan_transitions` emits nothing when the usage does not change (`compiler.rs:677`). Storage write
   after storage write needs a barrier on Vulkan, D3D12 and consoles.
4. **Shader stages.** `SAMPLED` does not say vertex, fragment or compute; without it every barrier waits for all stages.
5. **Undeclared resources.** The plan names 16 persistent or external resources plus the shadow maps. Six nodes
   (`accel_rebuild`, `card_capture`, `sdf_bake`, `scene_sdf_clipmap`, `card_light`, `wsrc_bake`) are only marked
   `EXTERNAL_STATE`. Not named anywhere in it: the local-light shadow maps, the TAA, SSR, SSAO and SSGI histories, GPU-driven indirect buffers, morph and
   skinning outputs, the impulse field, fog volumes, path-tracing buffers, virtual shadow maps.

Proposed check, usable on wgpu now: in debug builds each pass compares what it binds and draws into with the step's
declared accesses and fails on a difference. The goldens then prove the declarations before any native backend relies on them. Release builds contain none of it.

`ExecutableGraph` builds a closure table and looks nodes up by name every frame. It is about 20 calls a frame, not measured
as a cost; it can become a `match` on a node enum when steps are added.

## 7. A console API of the Vulkan/D3D12 kind

From the general shape of such APIs, **not from an SDK**; no console documentation was available. Expected needs, all met above: explicit
barriers with stages (6.1 to 6.4), memory placed by the application (1), descriptor memory written by the application (3),
shaders compiled offline (5), a fixed number of frames in flight with application-owned fences (1, 2), and command memory per thread and frame (4).
Open: how tile or compression metadata is tied to load and store ops.

## Costs that must not come in

| Cost | Where the interface could cause it | Kept out by |
|---|---|---|
| Per-frame tracking | resource lifetime; finding barriers while recording | drop lists per frame; prepared batches |
| Record, then replay | parallel recording through a Bloom command list | contexts write into the native command buffer |
| Staging copy | `update_buffer` used for per-frame data | `FrameBuffer`, and `update_buffer` living on the encoder, where it is visible |
| Dynamic dispatch | backend traits as objects | concrete types, one backend compiled in |
| Per-call conversion | load/store ops, index formats, clear colours, bind entries in a pass | two-value enums converted in `begin_render`, checked with instruction counts |

**These stay in the wgpu backend** and cannot be removed by this interface: wgpu's replay of passes at `finish`, its usage tracking, and its
staging copies. The interface only avoids adding to them.

Load and store ops are converted inside `begin_render`. That this costs nothing measurable is checked with instruction counts, not assumed.

## Decisions

From the review of the first version:

1. Vulkan baseline: `VkRenderPass` with the backend's own framebuffer cache, on every Vulkan device (1.1 phones, MoltenVK, desktops). Dynamic rendering comes later as a
   fast path behind the same `begin_render`.
2. Frames in flight: 2 everywhere, one constant per backend.
3. Steps and subresources in the graph (section 6): not needed for Metal, which starts with tracked resources. A track of its own, on wgpu, required before Vulkan. Started 10 December 2026 with
   the Vulkan backend, on the branch `vulkan-backend`.
4. Pooled per-draw write: done.
5. Metal floor: tier 1 argument buffers work; tier 2 only where the capability tier already asks for newer hardware (section 3).
6. Direct3D 12 scope: later.
7. Targets are borrowed per pass; what Vulkan has to keep, its backend keeps (section 4).
8. Console SDK access: with the owner. **Section 7 stays unconfirmed until then.**
9. Memory reads as zero until written, on every backend (section 1).
10. A native backend lives in its own folder, `src/gpu/metal/` and `src/gpu/vulkan/`, with its own list of the names in `wgpu_backend.rs`. `mod.rs` re-exports one list by
    `cfg`, so the choice stays at compile time.

## Done since the first version

Measured with `tools/gpu-audit` and, for instructions on the render thread, `tools/render-perf/instructions.py` (M1 Max, 1280x720).

| | Before | After |
|---|---|---|
| 600 material draws a frame, instructions | 25.4 M | 9.1 M |
| `write_buffer` calls a frame, about 600 material draws on average | 624 | 25 |
| Bind groups made per frame | up to 4, plus one per ray-traced skinned mesh | 0 in the steady frames measured |
| Views made per frame | 1, 2 in the 2D path | 1, the surface image's (stays until a native backend) |

The other two workloads (static scene, retained nodes) are unchanged within their noise of about 2% and 0.4%.

Step by step, each against the build before it. "Within noise" is at most the spread between rounds of one build: about 2% for the static scene (up to 7%
when the Mac is busy), 0.5% for retained nodes, 1.5% for 600 material draws.

| Step | Instructions per frame |
|---|---|
| `gpu` module, buffer types | within noise |
| Pooled per-draw write | 600 draws: `draw` 15.8 M to 0.28 M, `end_frame` 9.6 M to 8.8 M; others within noise |
| Kept bind groups | within noise |
| One per-draw bind group with a dynamic offset | 600 draws: `end_frame` +1.0%, about 150 per draw; others within noise |
| Encoder and pass wrappers | within 0.11% |
| Borrowed render targets | `end_frame` static +0.5%, retained nodes 0.0%, 600 draws +0.4%: within noise |
| `FrameBuffer` for uniform buffers (34 then, 33 now) | `end_frame` static +0.5%, retained nodes 0.0%, 600 draws -0.1%: within noise |
| Own types for pipelines, layouts, bind groups, buffers | `end_frame` static +0.5%, retained nodes -0.1%, 600 draws -0.1%: within noise |
| Own types for queue, command buffer, sampler, bindings | `end_frame` static -0.1%, retained nodes 0.0%, 600 draws -0.2%: within noise |

## How the audit was made, and its limits

Temporary copy of the `wgpu` crate that records caller, frame and bytes of each call, under the golden and runtime tests on Metal
(95 tests recorded, 57 of them runs of 12 frames or more; six runs that created a second renderer were left out). "Every frame" means at least
80% of the frames after the fifth, and then the code was read, which removed one false hit (`postfx_chain.rs:884`, whose key the test
changes).

- `pt_dynamic_skin.rs:242` comes from the code and from the Mac wolf trace; no test reached it.
- Of the 127 bind group sites, 72 ran in long runs, 25 only in short ones and 30 not at all. The last two groups are classified from the code,
  some only from the function they are in (`new`, `ensure_*`, `load_*`). Sites that never ran carry a `*` in the list.
- The two views of the 2D path ran only in short runs; the code makes them on every frame that draws to the surface.
- Not measured in the real game, so there is no count per frame for it. Android, web and Windows paths were not run.
- The mapping tables are from knowledge of the APIs; nothing was prototyped.
