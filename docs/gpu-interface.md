# The `gpu` interface

What the renderer programs against once the wgpu aliases in `native/bgpu/src/gpu` are replaced. So far only the buffer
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
- **The ray scene's meshes on Metal** (`gpu/metal/scene.rs`): a scene names its meshes by numbers Metal does not
  follow, so they must be made resident. Which path a system takes:

  | System | Path |
  |---|---|
  | macOS 15, iOS 18, tvOS 18, visionOS 2 and later | one `MTLResidencySet` per scene, on the queue: every command buffer has the meshes, and no pass names one. The set changes only when a mesh enters or leaves the scene (wgpu: one set per command buffer). |
  | Earlier systems, or `BLOOM_METAL_RESIDENCY_SET=0` | every compute pass that binds the scene, and its build, name each mesh once (`useResource`). |

  The choice is made by asking the device for `newResidencySetWithDescriptor:error:`. A mesh that leaves the scene leaves
  the set only when the commands submitted after it left are done, and the mesh is freed after that, so a command buffer
  in flight never loses a mesh it can reach. `BLOOM_PASS_STATS`' `rays` line counts `residency-calls`: per pass and mesh on
  the old path, one per mesh entering or leaving the set on the new.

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
- Resolve targets (`ColorTarget::with_resolve_target`) and stencil (`DepthTarget::with_stencil`, `set_stencil_reference`)
  came with their first user, a WebGPU-API program; the renderer uses neither. A stencil left unsaid follows the depth's
  load and is stored. Still missing: depth slices, and on Metal a view of a depth-stencil texture's stencil alone for
  sampling (`X32_Stencil8`), and copies to and from a depth-stencil texture that choose an aspect (Metal and Direct3D 12
  copy one aspect a call). A depth target may be read-only (`read_only_depth`, `read_only_stencil`), and then sampled
  in the same pass (on Direct3D 12 in `DIRECT_QUEUE_GENERIC_READ`, RFC 0004 section 7).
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
The cost is one lookup per render pass, some tens per frame. Our wgpu-hal fork kept framebuffers this way (it went with
wgpu in issue 402, step 3; main a160b76d still has `third_party/wgpu-hal-patched/BLOOM_PATCH.md`): on a Pixel, none made in steady frames and at most 20 alive. A view made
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
| Cache | `metallib` per module and platform (macOS, iOS, tvOS, visionOS have separate ones). **Done for the Mac, see 5e**: keyed by the translated MSL, the language version and the system; compiled offline with Apple's Metal Toolchain (a separate Xcode download) |
| Shipping | one pack beside the assets (`gpu/cooked.rs`, section `MTL1`); a pipeline archive (`MTLBinaryArchive`) can follow (5e) |
| Game materials | cooked with the game; hot reload in development translates at run time with the same code |

## 5e. Cooked Metal libraries (`MTL1`)

`gpu/metal/cooked.rs`, metal-native only. A pipeline's stages are still translated in the process (`shader.rs`: the translation needs the
pipeline's layouts); what is cooked is Metal's compile of the result. A request's text is the translated MSL; the variant is the system, the language
version and the hash of `metal/cooked.rs`. With a pack (`BLOOM_COOKED_SHADERS` through the engine's `gpu_env`, the option `shaders.pack`, or `use_pack`) a library is loaded with `newLibraryWithData`. A miss, or
a metallib that does not load, is compiled in the process as before, with a line on stderr naming the request; `BLOOM_COOK_STRICT=1` makes a miss an
error. The pack is made by `bloom-cook shaders --target metal` (`tools/bloom-cook`, on a Mac) from a `BLOOM_COOK_RECORD` folder (`xcrun metal` / `metallib`,
`-std=metal3.x`, the lowest system version with that language, `-fpreserve-invariance`; fast math is the default of both compilers).

Measured on an M1 Max (12 December 2026):

- golden_render with a pack of its 159 requests (3.5 MB), strict: every frame identical to the run without a pack, except the frames that also differ
  between two runs without one.
- Instructions per frame on render-perf's three scenes: unchanged, with and without a pack.
- First frame with Metal's library cache missing: static-ultra 1.41-2.75 s compiling in the process, 0.14-0.49 s from a pack; material-draws
  1.54-2.67 s against 0.13-0.20 s. Warm starts are the same.

**What a pack does not remove.** It removes the MSL compile, about 1.3 s of wall time at a cold start of render-perf. The compile of AIR to the GPU's
code when a pipeline state is made stays: Metal caches it by the AIR, and on a first install it is paid with or without a pack (2.2-3.1 s summed over
threads where it was cold). Only a binary archive per GPU family would remove it.

Rulings and planned work:

- **Language versions.** A pack carries every language version that the game's lowest supported system can ask for (3.2 from macOS 15 / iOS 18, 3.1
  from 14 / 17, 3.0 before). A miss is slower, never broken. tvOS is not built until an Apple TV is available; simulators compile in the process
  (the variant does not tell them from devices, so their library fails to load and is compiled).
- **In the apps.** The macOS and iOS crates call `gpu::use_bundled_cooked_shaders()` before the renderer makes its first pipeline: it uses
  `shaders/metal.pack` in a Mac app's `Contents/Resources`, or beside an iOS app's executable, and says in one line on stderr whether it found one
  and how many modules it has. A program outside an app, or a run whose options name a pack (`BLOOM_COOKED_SHADERS` through `gpu_env`), does not look. The game's release step copies the
  pack into the base app (it is needed at the first start, before any download pack); that is the game's change.
- **A pack never stops a start.** Format `BLPACK02` ends with a hash of all before it, and each backend's section names its cooker's version and its
  variants. A file that is cut short or changed is not used; a section made by another cooker, or without this device's variant (another system or
  language version), is not used for that backend. Either is said in one line on stderr and the shaders are compiled in the process as without a
  pack; with `BLOOM_COOK_STRICT=1` either is an error. Older `BLPACK01` packs are refused the same way.
- **What a recording covers.** A pack answers only the translations it has seen, and which ones a device asks for depends on more than its
  system: (1) the argument-buffer tier, which changes how groups are bound in the MSL (tier 1: the A12Z and Apple5 GPUs and older; tier 2: A13 and
  later, Macs); (2) the adapter's features and limits, which choose pipelines and shaders (texture binding arrays pick the renderer's HighEnd tier;
  `PRIMITIVE_INDEX`, Apple7 and Macs, the visibility buffer; ray queries; the sampled-texture, storage-buffer and binding-array limits of each GPU
  family); (3) iOS's compile-time choices (no volumetric fog grid, no local-light shadows, smaller atmosphere tables); (4) the game's own choices by
  platform. **A Mac recording does not cover iPhones or iPads**: each GPU family is recorded on a device of it. Packs from several devices add up
  (`bloom-cook shaders --requests` takes several folders, comma-separated; a request is named by its key, so the same one from two devices is cooked once, and different
  MSL for the same system and language version simply sits beside it). A family nobody recorded misses and compiles in the process as without a
  pack, so shipping with partial coverage is safe, only slower there. Order: the Mac first; then record, cook, run strictly and measure the cold
  start on the iPad in one session; then an iPhone.
- **Counts for proof runs.** With a pack in use, each prewarm that runs to its end prints `gpu shaders: <n> from the pack, <m> cooked in the
  process` (`gpu::say_cooked_counts`), so a run shows a pack's coverage without being strict.
- **Planned, its own step with its own decision: naga out of shipping metal-native builds** (about 760 KB of code on iOS, 2026-12-12). The key would come
  from the WGSL request, as Vulkan's does (text, entry, constants, arrays, and the layouts' places in `own`), and the payload would carry the metallib
  and `Translated`'s metadata, so a hit needs no naga. The in-process path would go behind a feature (`metal-compile`) that shipping builds leave off,
  and a miss there is an error naming the request. It turns a slow path into a failing one, so it waits until the shipping wiring has run in the real
  game with a strict check and the recording is proven complete.
- **Later candidate: `MTLBinaryArchive`** for the GPU-code step. Per GPU family (Apple GPUs of each generation, and each Mac family), so it is built on a
  device of that family or in CI on one, and shipped per family or built on the player's device at first start (which only moves the cost). No work yet.

## 5b. Bringing Metal up

It went pass by pass in a hybrid: a test build in which wgpu owned the device, the textures and the frame, and passes chosen by their labels were recorded by Bloom's Metal code into wgpu's
textures. The golden frames were compared after each pass. When every render and compute pass was native and no frame differed, the native device, resources, memory and presentation followed (5d).
**The Metal hybrid was removed on 11 December 2026.** The last commit with Metal's is ebe21d8a. The Vulkan hybrid (`vulkan-hybrid`, `vulkan-reference`) followed on 15 December 2026 (issue 402); the last commit with it is a1a31563.

What it taught:

- **The engine relies on zeros.** `scene_compose_pass` samples a texture that no pass has written. Without them 85 of 89 test frames came out wrong. Hence the rule in section 1.
- wgpu panics when one encoder records both ways, clears what it has not seen written, and does not keep alive what only a native pass uses. A hybrid has to work around all three.
- `occlusion_reduce_pass` is left out of a frame while its last readback is under way, so its count depends on timing, with wgpu as well.
- Never run by any test: `sdf_bake` (dead code).
- On the A12Z, 71 of the 94 compute pipelines of section 5c build. The 23 others trace rays or index arrays of textures. They fail with direct bindings too, and the capability tiers do not start them there.

## 5d. The native Metal backend

`native/bgpu/src/gpu/metal/native/`. **The default on Macs with Apple's chips and on iPhones and iPads** (since 12 December 2026, `build.rs`, `default_backend`):
a game gets it with no feature set. Feature `metal-native` still names it, on any Apple target. `frame-buffer-check` runs on any backend but Direct3D 12's.

**wgpu is gone** (issue 402, step 3, 15 December 2026): its backend (`src/gpu/wgpu_*.rs`), the feature `wgpu-backend`, the graph check on
wgpu-core's usage tracking (`graph-check`; a check on Bloom's own backends under `BLOOM_GPU_CHECK` is its own issue), the API trace (`trace`,
`gpu::Trace`), the patched wgpu-core, wgpu-hal and metal crates, and the wgpu-only tests (`framebuffer_lifetimes`, `framebuffer_surface`). Main
a160b76d still has them. naga stays, named by bloom-shared itself. A target without a row below has no backend, and its build
stops with a `compile_error!` that says so (`native/bgpu/src/gpu/mod.rs`). Where the rows below and the sections after them speak of wgpu, they record
what was compared or measured while it was there.

Where a build gets which backend with no feature set:

| Target | Backend | Why |
|---|---|---|
| macOS, Apple's chips | Bloom's Metal | The pictures, cost and the game, below. |
| macOS, Intel | Bloom's Metal | **Compiled only, never run: no Intel hardware in the loop.** Intel Macs are supported but optional for now, and do not hold back removing wgpu (the owner's decision, issue 402). Proof: bloom-shared compiles for `x86_64-apple-darwin` on its default in CI (`apple-targets`, shared-metal). Intel Macs' GPUs (AMD or Intel) have other argument buffer tiers and feature sets than Apple's chips; the Mac kit (5f) on one would be the first run. See the known speed question below. |
| iOS, iPadOS devices | Bloom's Metal | The golden suite on an iPad Pro (A12Z), below. An iPhone run is wanted before it ships. |
| iOS simulators | Bloom's Metal | Their Metal has 31 texture slots a stage, and the direct groups' textures are at 30 to 95: with direct groups, golden_render on an iPhone 17 Pro simulator (iOS 26.5) gave 20 passed, 80 failed ("texture binding has argument index 42 that is greater than 30"). `shader::FEW_SLOTS` (`target_env = "sim"`) makes no group direct there, so only writable textures have slots (0 to 29), and the limits say 31 textures a stage and no texture arrays. The golden suite on an iPhone 17 Pro simulator (iOS 26.5), 14 December 2026, main 6e208fdd: **100 passed, 0 failed, 6 ignored** (the two PT hardware qualifiers, three measurements and a morph bench), 1,667 frames. The tool's own line, `aarch64-apple-ios-sim: 106 of 106 tests ran, 0 failed, 1667 frames`, counts the ignored six as run. Adapter "Apple iOS simulator GPU (Metal, DiscreteGpu)". Run headless through `tools/device_goldens.py` on a simulator made for it and deleted afterwards. **Not run:** an app; and the x86_64 simulator, **compiled only, never run** (no Intel hardware in the loop), which is on Bloom's Metal by default like Intel Macs. |
| visionOS simulators | Bloom's Metal | **The golden suite** on an Apple Vision Pro simulator (visionOS 27.2), 14 December 2026, main 6312ff29, through `tools/device_goldens.py --target aarch64-apple-visionos-sim`: **100 passed, 0 failed, 6 ignored** (the same six as the iOS and tvOS simulators), 1,669 frames, adapter "Apple xrOS simulator GPU (Metal, DiscreteGpu)"; the tool's line, "106 of 106 tests ran, 0 failed", counts the ignored six as run. Their Metal gets `shader::FEW_SLOTS` (`target_env = "sim"`). **The window** (`tools/visionos_window.py`, 14 December 2026, main b43654d3): the visionOS crate's flat window, under a stand-in for Perry's game loop (`tools/visionos_window/host.c`), shows a frame Bloom drew. Bloom's swapchain read back at frame 300: the rectangle (255, 0, 0) at its centre, the clear colour (100, 146, 180) in a corner; the simulator's screen: the window in the room with the red rectangle, 2.34% of the screen, the window's blue above it. The same on wgpu. Both run headless on a simulator made for the run and deleted afterwards. |
| tvOS devices and simulators | Bloom's Metal | `aarch64-apple-tvos` and `aarch64-apple-tvos-sim` (build.rs, `default_backend`). **The golden suite on the tvOS simulator** (14 December 2026, main 6e208fdd): **100 passed, 0 failed, 6 ignored** (the same six as the iOS simulator), 1,667 frames (the tool's line, "106 of 106 tests ran, 0 failed", counts the ignored six as run), adapter "Apple tvOS simulator GPU (Metal, DiscreteGpu)", an Apple TV 4K (3rd generation) device on tvOS 26.5 on a Mac with Apple's chips, Metal validation on and silent; 100 passed, and 6 are ignored by the suite (diagnose_pt_production_queries and qualify_pt_oracle_hardware want a ray-query adapter; frame_objects::measure_many_material_draws, morph_targets::bench_morph_pass_eight_faces, quality_presets::profile_fractional_taa_native_advantage and quality_presets::profile_fractional_taa_reconstruction are measurements). The simulator takes `shader::FEW_SLOTS`. **The game on a device**: run on an Apple TV 4K (A12): the title, a five-minute soak, a correct picture, less processor time, the first frame twice as fast, and two faults on wgpu that Metal did not show. **Not run**: the golden suite on an Apple TV device (only the simulator has run it); the surface fixes of #300 on a device. CI compiles the tvOS crate on this default for both targets (`apple-targets`, group tvos-visionos, rows without a backend feature). |
| visionOS devices | Bloom's Metal | The visionOS crate compiles on its default for the device and the simulator (CI, `apple-targets`, group tvos-visionos). **No Vision Pro has run it**: the default follows the simulator's golden suite and window (the row above). It's a flat window in the Shared Space: its UIKit view's `CAMetalLayer`, which Bloom's Metal takes on every UIKit target. Like the iOS crate, it now follows the view's size and display scale each frame (the window can be resized), pauses the game thread in the background (`app_state`), takes an sRGB surface format (it was non-sRGB) and allows screenshots (`COPY_SRC`). **Not built:** an immersive space (Compositor Services, stereo), which is a separate piece. **Not run:** anything on a Vision Pro. The kit there is `tools/device_goldens.py --target aarch64-apple-visionos`, and the window check would need a device path in `tools/visionos_window.py` (it drives a simulator). |
| Mac Catalyst | Bloom's Metal | Apple's chips: the iOS crate compiles for `aarch64-apple-ios-macabi` on its default (CI, `apple-targets`). Its surface is the iOS one (a UIKit view's `CAMetalLayer`, which Bloom's Metal takes on every UIKit target), and it follows a resized window, since the drawable is sized from the view each frame. A hardware keyboard and the mouse's other buttons come from GameController (`apple_keyboard_mouse`, also for iPads), and the pointer between clicks from a hover gesture. Not built: the wheel, and the pointer's movement while it is locked. The Mac kit, a Catalyst build run on the Mac itself (`tools/gpu_kit_apple.sh metal <folder> --target aarch64-apple-ios-macabi`, 5f), 14 December 2026 on an M1 Max, PR 387's head efc562b6: golden_render `100 passed; 0 failed; 6 ignored` (the same six as the simulators), 1,814 frames, adapter "Apple M1 Max (Metal, IntegratedGpu)"; the library's own suite 693 passed, 0 failed; none of the 18 suites failed. **Proven without Jolt**: Jolt has no prebuilt Catalyst slice and its source build targets iOS, so bloom-shared's build stops on `jolt` for Catalyst and the kit builds without it; the physics tests did not run. **Not run**: any app. **No game can be built for it yet**: Perry has no Catalyst target. Intel: on Bloom's Metal by default, **compiled only, never run** (no Intel hardware in the loop): the iOS crate compiles for `x86_64-apple-ios-macabi` on its default in CI. Intel Macs' GPUs (AMD or Intel) have other argument buffer tiers and feature sets, and nothing has run Bloom's Metal on them. |
| watchOS | none | The watchOS crate does not use bloom-shared's renderer. |
| Android, 64-bit ARM | Bloom's Vulkan | Since 13 December 2026. A game on a Pixel 4a (Adreno 618): start, a level, home and back, a change of the surface's size, screen off and unlock, equal to wgpu in frame times (`android-known-issues.md`, section 5). The golden suite ran on that phone on 11 December, not with this commit. No Mali GPU, no second phone. |
| Android x86_64 | Bloom's Vulkan | Emulators only, since 14 December 2026: not a store ABI (a game for the store is arm64-v8a). Proof: CI's `android-emulator` job, the golden kit on an x86_64 emulator (API 34, SwiftShader), Bloom's Vulkan against the stored pictures (`tools/ci/android_emulator_kit.sh`; against wgpu's frames until issue 402, step 2). Run 49500778183 (09a76f5f): 67 passed, 35 failed, 6 ignored, 1540 frames; not gating. None of the 35 failed against a stored picture: 14 need ray queries, which are off on Android by default, and 21 are temporal tests (TAA, the fractional and half-scale upscalers, SSGI stability) that measure against references drawn in the same run and miss their bounds on SwiftShader. Issue 443 tracks them; the job fails unless a run fails exactly the tests listed in `native/shared/tests/golden_android_emulator_expected.txt` (36 since run 49510089570: a 15th ray-query test, from #441). |
| Android 32-bit ARM, x86 | none | Not Bloom's targets since 14 December 2026 (issue 402: Android is Vulkan 1.1 on 64-bit ARM, no OpenGL ES). CI does not build them. |
| Windows, x86_64 (MSVC) | Bloom's Direct3D 12 | Since this change (issue 329, A5): build.rs, `default_backend`; `vulkan-backend` selects Bloom's Vulkan. **The gate, 14 December 2026, on an AMD Radeon 760M** (integrated, driver 32.0.12033.1030), Windows 11 build 26300: the kit `d3d12` with ray queries required (`BLOOM_REQUIRE_RAY_QUERY=1`), golden 99 passed and 1 failed (`ssgi_hiz_immediate_scene_produces_finite_indirect_radiance`, red on main on every backend), 1816 frames, the ray-query goldens among them; `d3d12 -Validation`, the same with 0 validation messages (Graphics Tools; with #411's fix of the exit report). A game with rays (`examples/pbr-spheres --path-tracing 2`, and Lumen with hardware GI) gave frames bit-identical to wgpu's DX12 (#397). In CI, on the runner's WARP: the library suite and every integration suite green (`shared-tests`, #398); the golden suite leaves WARP out, as every CPU adapter. A game built with no backend feature in a window (`examples/pbr-spheres`, 14 December, the same Radeon): the window's client area captured from the screen against the engine's own read-back of the same moment, before and after a resize and an alt-tab: the same frame but for TAA's jitter on the spheres' outlines (mean difference 1.1 and 0.6 of 255); after the resize both had the new size, the grid re-centred, not stretched; no error in the log (issue 329). Not run: NVIDIA or Intel GPUs; fullscreen; minimise and restore; a second monitor or another DPI. Before (13 December): Not moved. The Windows kits (5f), 13 December 2026, on an AMD Radeon 760M (integrated, driver 32.0.12033.1030; Vulkan driver 24.12.1), Windows 11 build 26300: `d3d12` (PR 284), `vulkan` and `wgpu` (on Vulkan) each ran the golden suite to 99 passed and 1 failed (`ssgi_hiz_immediate_scene_produces_finite_indirect_radiance`, red on main on every backend). Their golden lines are the suite's own. Their suite counts cannot be relied on: that script then counted result lines, which a suite that crashed doesn't print, and the runs exited 1 anyway for that failure. So a dead non-golden suite would not have shown. The next run reads cargo's own list of failed suites. Each of Bloom's backends gave the frames of wgpu on the same API, but for the 5 foliage frames that never repeat (D3D12 against wgpu's DX12 with DXC; Bloom's Vulkan against wgpu's Vulkan); DX12 and Vulkan differ in 1401 of 1816 frames on wgpu itself. `d3d12 -Validation`: 0 messages (Graphics Tools). `vulkan -Validation` first proved nothing (no Vulkan SDK there); rerun with the Khronos layer's nightly build from a folder (`VK_ADD_LAYER_PATH`), it found a draw with a set not bound (fixed, `gpu/vulkan/record.rs`), and after the fix: 99 passed, the same one failed, 1816 frames, 1811 of them bit-identical to wgpu's Vulkan, 0 validation messages. `wgpu -Validation` said 0 messages without a layer, which the kit now refuses. What the runs found (an integer target cleared with float bits and dropped objects freed a level a poll on Bloom's Vulkan, the same poll fault on Bloom's D3D12, the kit's golden line) is fixed with them (issue 329). |
| Windows, ARM64 (MSVC) | Bloom's Direct3D 12 | **Compiled only, never run: no such machine in the loop.** Since issue 329's follow-up to A5 (build.rs, `default_backend`, every Windows target). CI (`windows-targets`) checks bloom-shared and the Windows crate for `aarch64-pc-windows-msvc` without Jolt and proves the build chose `bloom_d3d12`; that is all it proves. Found by that check: minimp3 (the Windows crate's MP3 decoder, C) stops under MSVC for ARM64, its header knowing NEON only by `__ARM_NEON` or `__aarch64__`; a build for this target needs `CFLAGS_aarch64_pc_windows_msvc=-D__ARM_NEON` (CI sets it), and its NEON path under MSVC has never run. Not known: whether DXC's ARM64 `dxcompiler.dll` and `dxil.dll` load beside a game and cook its shaders at run time (the x64 ones are what `tools/fetch-dxc.ps1` fetches), whether a game links with the Jolt archive (no ARM64 prebuilt is published), whether anything draws. |
| Windows, x86_64 with the GNU toolchain | Bloom's Direct3D 12 | **Compiled only, never run: no such machine in the loop.** As the ARM64 row: CI checks both crates for `x86_64-pc-windows-gnu` without Jolt with MinGW-w64's gcc for minimp3. Not known: whether a game links (the `windows` crate's import libraries under GNU ld, the Jolt archive, which is built with MSVC), whether DXC loads, whether anything draws. |
| Linux, x86_64 | Bloom's Vulkan | Since 15 December 2026. **The Linux kit on a real GPU** (issue 366, 15 December 2026): main 62cc3e81 on an AMD Radeon 760M (integrated, RADV PHOENIX, Mesa 25.3.6, Vulkan 1.4.328), Fedora 43, with the Khronos validation layer 1.4.341 and `BLOOM_REQUIRE_RAY_QUERY=1`. Golden suite on Bloom's Vulkan: 101 passed, 1 failed, 6 ignored; the failure is `ssgi_hiz_immediate_scene_produces_finite_indirect_radiance`, which fails on wgpu too with the same count (step d: 101 passed, 1 failed), as in `golden_lavapipe_expected.txt` and the Direct3D 12 and Vulkan known-issues docs. The ray against a known triangle and the visibility buffer binaries passed; ray queries ran on a Linux driver for the first time. The kit's other two FAILED lines were its own count of Bloom's summary of the naga messages it hides (VUID-StandaloneSpirv-None-10684), not a layer message: fixed in the kit (PR 438). **Not run:** the window on X11 or Wayland, a discrete or vendor-driver GPU, the frame comparison with wgpu (numpy and Pillow were missing), the separate validation mode. No OpenGL path (issue 402). CI: the crate builds on this default (host-build), and bloom-shared's suite runs on it without a GPU (the GPU tests skip and say so); `vulkan-lavapipe` runs the golden suite on Mesa's software Vulkan. |
| Linux, 64-bit ARM | Bloom's Vulkan | Since 15 December 2026. **Compiled only, never run**: CI builds the Linux crate on this default on GitHub's ARM runner (`build-linux`, `ubuntu-22.04-arm`); no GPU has run it. |
| The web | Bloom's WebGPU | Since pull request 370. Since issue 402's step 2, the browser goldens (`tools/web_goldens_kit.sh`, job browser-goldens) run Bloom's backend twice against the stored pictures and gate on `native/shared/tests/golden_web_expected.txt` (two tests, both failing on wgpu's WebGPU too); `wasm-check` no longer compiles `wgpu-backend`. Before, they compared with wgpu's WebGPU, as below. For a browser without WebGPU the glue puts up a page that says so, in place of the canvas; there is no WebGL fallback. Seen in headless Firefox 161 on a macOS runner (pull request 370's smoke): "This game needs WebGPU … WebGPU is there but offers no adapter". The variant for a browser with no WebGPU at all has not been seen. Chrome, in CI: headless on a macOS runner (macos-15), the golden suite in the browser (`tools/web_goldens_kit.sh`, run 49132050899): 99 tests pass on Bloom's backend against 97 on wgpu, none that passes on wgpu fails on ours, and 1659 of 1660 frames are bit-identical to wgpu's, the one remaining frame within wgpu's own run-to-run noise; on pull request 370 (run 49258873763), with the same test counts, all 1660 frames were bit-identical. The two tests that fail on ours fail on wgpu too; the extra one on ours is the deliberately bad pipeline test, which exists only on Bloom's backend. Safari 27.2 on an Apple silicon Mac, by hand: the smoke page presents the known blue frame; not run: the golden suite, the 3D scene, a game. Firefox, by hand on an Apple silicon Mac: the smoke page presents the known blue frame; headless on the macOS runner WebGPU is present in a secure page but offers no adapter (pull request 363's lines), so the smoke there does not draw. Not run: a phone's browser, a real game in a browser, the not-supported page in a browser with no WebGPU at all. |

**What a game meets on Bloom's Metal that it did not on wgpu** (12 December 2026; the details are in this section and in `known-issues-macos-window.md`):

- Memory: less. render-perf's static scene, peak footprint over 120+300 frames, five runs each: 324 MB on Metal, 514 on wgpu (textures are zeroed at first use,
  so one that is never used gets no memory). The game's `journey`, before that: 175 MB more in one pair of runs, 114 MB less in another, not explained, and not measured again yet.
- Textures bound before their first write read zero; the engine relies on it (the table below).
- With hardware ray queries the ray scene is built beside the depth and main passes, not before them: the same pictures, other overlap.
- The game's own profiler reports a higher GPU time on Metal (9.2 ms against 8.6), where the measurement with the GPU's clock held reports 2 to 7% less. Not explained.
- The window state in which macOS reports "not visible" at start-up is handled (`Surface::hidden`); a wgpu build can still meet it.
- In the simulators the game runs on wgpu, on the device on Metal.
- Shaders are compiled at the first start as with wgpu, until the cooked pack ships with the apps (5e). It is not slower than wgpu's today: render-perf from one build (682af979),
  both backends' MSL salted so that Metal's library cache misses alike (a local patch, the vendored wgpu-hal included), five launches each in turns:

  | First frame, cold | wgpu, median [range] | Bloom's Metal |
  |---|---|---|
  | static-ultra | 2,758 ms [1,753-3,225] | 1,961 ms [1,532-2,982] |
  | material-draws | 1,907 ms [1,729-2,060] | 1,740 ms [1,671-1,830] |

  The whole process, static-ultra: 3.25 s against 2.29 s. Warm, the first frame takes 39-51 M instructions on wgpu and 19-30 M on Metal. Metal's compile of AIR to the GPU's code was not salted; both share its cache.

- **Lifetimes.** A dropped object goes on its device's list. A submission takes the list and frees it when its command buffers are done. Command buffers do not count references.
  While an encoder is open the list waits. When the GPU is idle and no encoder is open, what was dropped is freed at once.
- **A bind group can outlive the texture handle it was made from**, and the engine does that. "The handle was dropped" does not mean "unused".
- **Writes** are copied to blocks of shared memory and recorded into one command buffer of their own, committed before the next submission's.
- **Zeros** (`fresh.rs`). A texture is zeroed ahead of the submission that uses it first. Until then it is *fresh*. Each encoder notes its first use of a fresh texture: a bind group, a copy, a target.
  The submission decides, because commands need not be submitted in the order they were recorded. No zeroing is needed if the first use writes all of it: a pass that clears and stores a texture of one mip and one layer, or a copy to
  all of it. A texture that nothing uses never gets memory. A bind group whose textures are all settled costs one branch. A buffer is zeroed at the next submission.
- **Proof of the zeros:** `--features unwritten-check` fills every new texture with garbage, except multisampled ones. A read before the zeroing then shows in the pictures. Metal's new memory often happens to be zero,
  so equal pictures without the garbage prove little: with the zeroing taken out on purpose, 19 golden tests fail without garbage and 33 with it.
- **Most groups are direct:** each member is set itself, at slots that depend on the group's index only. Limits: 3 buffers (4 if only compute sees the group); 12, 12, 24, 6 and 12 textures; 8, 3, 10, 0 and 3
  samplers, where groups 0 and 2 share ten slots and a pipeline in which they would overlap is refused. What is larger is an argument buffer. Measured reasons:
  - An argument buffer is fetched before a shader starts, about 1 us for each dispatch or fullscreen pass.
  - Many buffers are better in one: the static scene's main pass takes 303 us with the lighting group (5 buffers) in an argument buffer and 361 without.
  - **On the A12Z an argument buffer in a scene shader changes its rounding** against direct bindings: 23 golden frames differed from wgpu's by 1/255 in one to three pixels. So GPUs with tier 1 argument
    buffers may have 5 buffers in a direct group. Tier 2 phones (A13 and later) were not tested.
- Buffers the shader only reads are declared immutable in the pipeline, and shaders use the newest language version the system has, as wgpu does.

```
cargo test --release --features metal-native --test golden_render     # in native/shared; BLOOM_FRAME_DUMP_DIR=<folder>, then tools/compare_frames.py
tools/device_goldens.py                                               # the same on an iPad or iPhone
tools/render-perf/gputrace/passes.py                                  # GPU time, per frame and pass, of unmodified builds in turns
```

**Pictures, M1 Max.** 1,780 golden frames: 1,769 bit-identical to wgpu's, 11 differ that also differ between runs of one wgpu build, none else. API validation is silent. All unit tests pass, and the
other GPU tests have the same outcome, except that `dropping_a_renderer_releases_its_textures`, which cannot check anything on wgpu (its counters are off), passes.

**Pictures, iPad Pro A12Z** (argument buffers tier 1). 1,631 frames on each backend: 1,622 bit-identical, 9 differ that also differ between two runs of wgpu there, none else. API validation is silent. iOS ends
the test app every 20 seconds, on either backend: its launch watchdog (0x8BADF00D), because a test harness never finishes launching. `device_goldens.py` starts it again.

**Cost, M1 Max, 1280x720.** Instructions of the render thread per frame (`end_frame`, median of 4 runs). GPU time: the time some pass ran, 5th percentile of 200 frames, mean of the best 3 of 8 runs, the two
builds and a second run of wgpu in turns, other work on the Mac at the same time. Memory: peak footprint of the process, median of 3.

| Workload | Instructions, wgpu | Metal | | GPU, wgpu | Metal | | wgpu again | Peak, wgpu | Metal |
|---|---|---|---|---|---|---|---|---|---|
| Static scene | 2.68 M | 1.43 M | -47% | 1,488 us | 1,413 us | -5.1% | +0.2% | 508 MB | 509 MB |
| 600 material draws | 8.85 M | 3.09 M | -65% | 855 us | 827 us | -3.4% | -1.3% | 481 MB | 521 MB |
| 4,608 draws in two passes, GPU-driven | 34.3 M | 30.2 M | -12% | 1,337 us | 1,244 us | -6.9% | +0.3% | 723 MB | 575 MB |

- **Zeros are most of the difference in memory.** Without them the static scene peaks at 318 MB, not 509: 190 MB are textures that were only ever zeroed. Zeroing at first use would save most of it. Not done.
- `hiz_chain_pass` was 28.8 us with argument buffers against wgpu's 20.6, and 21.7 with direct groups in the same build. Now it is within the noise.
- `bloom_depth_prepass` reads 2 to 8% slower than wgpu's because it shares the GPU: the main pass's vertices overlap its fragments. On wgpu they wait for its check of indirect draws. From the prepass's start to the
  main pass's end it is 700 us against 970 in the third workload, and 3,330 against 3,420 in the game. **Compare spans, not passes, when passes overlap.**
- The GPU's clock follows the load of the machine: one binary against itself gave -38% before the tool kept the GPU busy between frames. Never compare runs made one after the other.

**The real game.** A game built on Bloom, a snapshot of its source of 10 December, M1 Max, a real window, 2560x1440 pixels.
- Five scenes (`noroom`, `wolf`, `star`, `hill`, `journey`), 1,800 to 2,400 frames each, four pictures each. The game is not deterministic: two wgpu runs never give the same picture. Native differs from wgpu by about as much as
  wgpu from itself. API validation is silent.
- GPU time per frame, the same frames of each run, runs in turns: `noroom` at medium 7.80 ms on wgpu, 7.63 on Metal (-2.2%, wgpu again +0.3%). `hill` at high 47.1 and 46.9 (-0.4%, +1.0%), which is the same.
- With hardware ray queries the two order work differently: Metal builds the ray scene beside the depth and main passes, wgpu before them.
- The game's own profiler, `noroom` at medium, mean of two runs each, a loaded machine: frame 15.7 ms on wgpu and 14.0 on Metal, the engine's CPU part 3.7 and 1.8. Its GPU figure says the opposite of the one above, 8.6 and 9.2 ms.
  Not explained; the GPU's clock is not held in that measurement.
- Memory over ten minutes of `journey` is flat: 4,802 MB after two minutes and 4,813 after ten. wgpu 4,629 and 4,638. Metal's is 175 MB more. A second pair of runs, after the merge with main, ended at 4,551 MB on Metal and 4,665 on wgpu, 114 MB less; Metal's moved between 4,539 and 4,729 MB for the first five and a half minutes. Why the runs differ is not known.
- Random crashes on both backends came from `alloc_perry_string`, not from this layer: the game's strings had no Perry header, so Perry's collector wrote into the system's heap. Fixed; 40 runs of `hill` and `star` since, none crashed.
- **On an iPad Pro (A12Z)**, scenario `wolf` at level 4 (HIGH), the limit there being the GPU. Both from ef4c3bfd, textures zeroed at first use; order wgpu, native, native, wgpu. Processor time from two
  Time Profiler traces each, seconds 25 to 50; the rest from the game's own counters, 600 frames of a second launch.

  | ms per frame | wgpu | Metal |
  |---|---|---|
  | Frame | 70.6, 70.1 | 67.5, 67.6 |
  | GPU | 51.6, 51.3 | 51.2, 51.0 |
  | Processor, all threads | 30.2, 30.4 | 18.8, 18.9 |
  | Processor, game thread | 17.8, 17.7 | 14.0, 13.9 |
  | of it: the backend's own code | 4.5, 4.6 | 1.4, 1.4 |
  | Metal's driver | 5.2, 5.0 | 3.5, 3.4 |
  | the engine's renderer (native calls inlined into it count here) | 2.0, 2.1 | 2.9, 3.0 |
  | the engine, called from the game | 3.5, 3.5 | 3.5, 3.4 |
  | the game's code | 2.4, 2.3 | 2.5, 2.5 |
  | Memory, highest | 2,598 MB, 2,594 | 2,479 MB, 2,478 |

  The second wgpu trace is that of the warm-up launch: the one after it could not be saved, twice.
- The profiler counts the same draws, triangles and passes on both (`gpu/totals.rs`).
- Perry reads `[native-library]` from the `perry.toml` in the folder that holds all modules by their real paths. With the engine linked into the game, that is not the game's own file, and the feature is dropped silently.

**Textures bound before their first write** (`--features unwritten-check`, over the golden tests). They read as zero, which the engine relies on. A known issue, not to be hunted:

| Texture | Bound in |
|---|---|
| `ssr_rt`, `ssgi_rt`, `bloom_mip_tex`, `aerial_perspective_lut` | `scene_compose_pass`; `ssgi_rt` also in `probe_resolve_pass` |
| `exposure_a` | `exposure_pass`, `bloom_composite_pass` |
| `taa_b`, `taa_depth_history_b`, `ssr_history`, `ssao_history_b`, `probe_history_1`, `vfog_scatter_0`, `impulse_field_a` | their own passes, first frame |
| `shadow_depth_cascades` | every pass with the lighting group, when nothing has cast a shadow yet |
| `morph_prev_displacement` | every pass with the joints, without morphs |
| `wsrc_atlas`, `mesh_card_radiance_atlas` | `probe_trace_hw_pass` |

**Not verified:** iPhones; on an Apple TV the golden suite (the game ran there, see the table above); tier 2 phones (A13 and later); `sdf_bake`, which no test runs.

## 5c. The Metal prototype

`tools/metal-prototype`, on an M1 Max, macOS. It was never part of the engine, and it is gone now that Bloom's Metal is the default there (the wgpu removal); its source is in the history, last at 0ec65038. What follows is the record of what it showed.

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

## 5f. Test kits: every target ready to be proven elsewhere

A target's support is done on our side when (1) it compiles on our backend in CI, (2) a kit runs the library suite and
the golden suite on our backend there with one command, judged against the stored pictures (`tests/golden/`, with
golden_render's one tolerance table: since issue 402, step 2, no kit compares with wgpu), and (3) its row in 5d says built, kit, and run on what (or "not yet run"). The run can then happen anywhere, by anyone; the
default row for a target follows its run.

**Every kit says by itself when it proved nothing**, in one line that every kit prints the same way, and exits 2:
`KIT PROVED NOTHING: <why>`: no GPU adapter, golden tests skipped for want of one, the wrong backend built, no golden
test passed, no frames captured. Exit 0: everything ran and passed; 1: everything ran and tests failed (the run counts).

**Macs** (`tools/gpu_kit_apple.sh metal <folder> [--target <triple>]`). Needs macOS 13 or later, Xcode's command line tools
(`xcode-select --install`), CMake (the Jolt shim), Rust stable, the repository cloned with `--recurse-submodules`, and
about 15 GB. It writes `kit.log` (the system; every Metal device with its argument-buffer tier, unified memory and
power; the one Metal gives a process, which on a Mac with two GPUs may be either; the build; both suites), `frames/`
(every captured frame), `differs/` (the goldens that differ from the repository's, with pictures) and `result.txt`.
`metal` names `metal-native`, so it runs where Bloom's Metal is not the default yet. `--target aarch64-apple-ios-macabi`
(or `x86_64-apple-ios-macabi`) builds both suites for Mac Catalyst and runs them on the Mac itself, without the `jolt`
feature (Jolt has no Catalyst build: bloom-shared's build script stops on it and says so); the kit says it proved
nothing when the target is not installed (`rustup target add`), does not run on that Mac, or the build failed. `kit.log`
says where Jolt came from (a prebuilt folder, or the source). On one Mac:

```
git clone --recurse-submodules https://github.com/Bloom-Engine/engine.git && cd engine
tools/gpu_kit_apple.sh metal kit/metal
```

The golden baselines are an M1 Max's, so another GPU may differ from them; golden_render's tolerances (a mean of 2 per
channel, 1% of pixels past 32/255) are what absorb that. Two runs' frames (two GPUs, or two commits) can still be
compared with `tools/compare_frames.py <one>/frames <other>/frames`.

**Windows** (`tools\gpu_kit_windows.ps1 <d3d12|vulkan> <folder> [-Validation]`). The same folder, line and exit
codes as the Mac kit. Needs Windows 10 or 11, Visual Studio 2022 Build Tools with "Desktop development with C++",
CMake, Rust stable, Git and about 15 GB; run from a "Developer PowerShell for VS 2022". `kit.log` lists every display
adapter with its driver (the golden suite's `golden adapter:` line says which one the backend took). `vulkan` needs a
Vulkan 1.1 driver. `d3d12` needs a checkout with the
`d3d12-backend` feature (PR 284 and later); without it the kit says it proved nothing. `-Validation` asks for the
backend's validation layer; for D3D12's GPU-based validation, "Graphics Tools" must be installed once (Optional
features, as an administrator); a run that asked for the layer and did not get it proved nothing. On one PC:

```
git clone --recurse-submodules https://github.com/Bloom-Engine/engine.git; cd engine
powershell -ExecutionPolicy Bypass -File tools\gpu_kit_windows.ps1 d3d12 kit\d3d12
powershell -ExecutionPolicy Bypass -File tools\gpu_kit_windows.ps1 vulkan kit\vulkan
```

CI (`gpu-kit-windows`) runs the kit for both backends on a runner, where it must stop with `KIT PROVED NOTHING`
(the runner has only Microsoft's software adapters): that checks the script on Windows, not a GPU. The library suite
on Bloom's backends runs in `shared-tests` (Bloom's Direct3D 12, Windows' default) and `shared-tests-windows-backends`
(Bloom's Vulkan by name); the golden tests and the Vulkan test rig skip there for want of a GPU and say so.

**iPhones, iPads, Apple TVs, Vision Pros and their simulators** (`tools/device_goldens.py`): the golden suite as an
app (`build native --features metal-native`), run with `run <name> <UDID> <folder>`, judged against the stored pictures;
`tools/compare_frames.py` compares two runs. `--target <triple>`, given alike to build and run, picks the
platform: `aarch64-apple-ios` (the default), `aarch64-apple-tvos`, `aarch64-apple-visionos`, or a simulator's
(`aarch64-apple-ios-sim`, `-tvos-sim`, `-visionos-sim`). A device is reached with `xcrun devicectl` and needs an
Apple Development identity and a development profile that lists it (`SIGN`, `PROFILE`, `TEAM`). A simulator is
reached with `xcrun simctl`, and the app is signed ad hoc; the simulators get `shader::FEW_SLOTS`. `run` ends with one
line and exits 0 when every test passed, 1 when some failed, and 2 with `KIT PROVED NOTHING: <why>` when no test ran or
no frame came back. The iOS device path has run (the iPad Pro, above), and the iOS, tvOS and visionOS simulator paths
(14 December 2026); the tvOS and visionOS device paths have not.

**The visionOS window** (`tools/visionos_window.py`): `build [cargo arguments]` builds the visionOS crate for
`aarch64-apple-visionos-sim` and links `tools/visionos_window/host.c` against it, a stand-in for Perry's game loop that
draws a known frame; `run <UDID> <folder>` runs it on a booted visionOS simulator and checks Bloom's swapchain read back
and the simulator's screen. It ends with one line and exits 0 when both show the frame, 1 when either does not, and 2
with `KIT PROVED NOTHING: <why>` when no frame was drawn or no picture came back.

**Compiling in CI**: the `apple-targets` job checks bloom-shared on Bloom's Metal where nothing runs it on a GPU: on
their default for x86_64 macOS, the x86_64 iOS simulator and Mac Catalyst on Intel (their only proof), and for the
visionOS simulators and devices; the iOS simulator and Mac Catalyst on Apple's chips, tvOS and visionOS have it by default, and the tvos-visionos group compiles the tvOS and visionOS crates on it. All nine rows passed on their first run (#314): bloom-shared itself has no compile gap left on Apple's
targets; what is left is the platform crates and runs.

**Known speed question, Intel Macs.** Bloom's Metal keeps argument buffers in shared storage (`group.rs`), which on a
discrete GPU is read over PCIe at each draw; wgpu keeps them in GPU memory. Correct on every GPU (only shared and private
storage are used, textures always private), but it may be slower there. To be measured with the game on an Intel Mac,
not changed before.

## 5g. The platform upscaler

An optional capability of the interface (RFC 0003, `docs/rfc/0003-platform-upscaler.md`): `Adapter::platform_upscaler_limits`
and the same on `Device` (the renderer holds only the device), `Device::create_platform_upscaler`,
`CommandEncoder::platform_upscale` (its own step between passes), with the vocabulary in `native/bgpu/src/gpu/vocab/upscaler.rs`.
A backend without one declares `pub enum PlatformUpscaler {}`: the limits are `None`, nothing is made, and the renderer's
`Option<PlatformUpscaler>` compiles to nothing. **Opt-in, off by default:** the renderer uses it in place of TAA and the upscale
pass when `set_platform_upscaler(true)` or `BLOOM_PLATFORM_UPSCALER=on` (`native/shared/src/renderer/platform_upscale.rs`);
`BLOOM_PLATFORM_UPSCALER=off` hides it from the backend too.

| Backend, OS | Upscaler | Run |
|---|---|---|
| Bloom's Metal, macOS 14 and later | MetalFX's temporal scaler (`MTLFXTemporalScaler`), opened at run time (dlopen), never linked | **Only an M1 Max has run it** (`native/bgpu/tests/platform_upscaler.rs`, and through the renderer `tests/golden_render/platform_upscaler.rs`). No other Apple GPU, no Intel or AMD Mac |
| Bloom's Metal, macOS 13 | none: MetalFX has the scaler from 13.0, but the scale-range queries Bloom needs are 14.0, so the limits are `None` | compiled, never run |
| Bloom's Metal, iOS / iPadOS 17 and later | the same scaler (the headers: 16.0, scale queries 17.0, reactive mask 17.4) | **compiled, never run**: no iPhone or iPad has run it |
| Bloom's Metal, iOS 16 | none (no scale queries) | compiled, never run |
| Bloom's Metal, tvOS 27.1 and later | the same scaler (the headers: everything at tvOS 27.1) | **compiled, never run** |
| Bloom's Metal, tvOS before 27.1 | none (no MetalFX scaler) | compiled, never run |
| Bloom's Metal, visionOS | none: the headers mark the temporal scaler unavailable | compiled, never run |
| Bloom's Metal, every simulator | none: the simulator SDKs ship no MetalFX | compiled, never run |
| Bloom's Vulkan, Bloom's Direct3D 12, Bloom's WebGPU, wgpu, the external template | none (`pub enum PlatformUpscaler {}`) | the test asserts `None` where it runs |

Whether `supportsDevice:` accepts a GPU is MetalFX's call at run time; the headers list no GPU families.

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

## 6a. An external backend

A backend whose source is outside this repository is compiled into bloom-shared like the built-in ones: concrete types,
static dispatch, inlined as they are, nothing virtual and no crate boundary.

- **Selecting it.** `--features external-backend` with `BLOOM_EXTERNAL_BACKEND=<absolute folder>`. The folder holds a
  `mod.rs` that declares `pub mod native` with the names a built-in backend's `native` has (`Instance`, `Adapter`,
  `Device`, `Queue`, `Buffer`, ..., `frame_ended`, `util`). `build.rs` writes `#[path = "<folder>/mod.rs"] mod external;`
  into `$OUT_DIR/external_backend.rs`, which `native/bgpu/src/gpu/mod.rs` includes; `gpu::` then exports `external::native::*`.
- **Where to start.** `native/bgpu/tests/external_backend_template`: a backend with no base, one file per area, every
  body `todo!()`. Copy the folder. CI compiles the library and its tests through it, so it is always complete.
- **What it must provide.** bgpu's API list, `native/bgpu/src/gpu/api.rs`: one entry per public type and method of the
  backends, compiled in every build and never called. A missing or mismatched method is a compile error under the entry's
  name: the work list. bgpu's `ci/api_check.py --check` (bgpu.yml, and the gpu-facade job until bgpu leaves) holds it to the backends:
  - the methods every native backend has, listed plainly;
  - those only some have, under the `#[cfg]` where they apply: `Adapter::is_surface_supported` (every backend but
    Metal's), `Device::same` (every backend but Direct3D 12's), `Device::report_validation_error` (the native ones),
    `Instance::create_surface` (the browser's);
  - two under `#[cfg(not(bloom_external))]`, `Device::set_validation` and `Device::carry_error_scopes`: every backend
    has them, but their types are an external backend's own, so the seam does not ask for them;
  - and, in the script's `API_EXCLUDED`, with why, those left out: `Device::framebuffers_made` is Vulkan's own test
    hook, and two take types not every backend exports by name (their entries use them another way).

  The engine keeps its own list, `native/shared/src/gpu_interface.rs`: the subset its renderer calls, held to the calls
  in the code outside bgpu's backends (the library, its tests, the platform crates, bgpu's tests), with the script's
  `EXCLUDED`. A backend that fills only that subset runs the engine; one that fills `api.rs` is a bgpu backend.
  `--self-test` shows that an entry taken out of either list is reported.
- **A base.** With exactly one of `d3d12-backend` or `vulkan-backend`, that backend is compiled as the base: its cfg
  (`bloom_d3d12`, `bloom_vulkan`) is set, so the code outside `gpu::` takes its paths (the prewarm threads, the planned
  graph steps), but its types are not exported; the folder's are. The folder is a child of `gpu`, so it sees the base's
  `native` and, through modules widened to `pub(in crate::gpu)`, the base's internal modules; items inside them keep their
  own visibility, and widening one is a public change. The renderer still sees only what `gpu::` exports.
  - The limit: the backend types that the shared vocabulary, descriptors and targets name are the build's, and the
    base's code is written against them, so over a base they must stay the base's own (re-exported). Today they are 12:
    `Buffer`, `Texture`, `TextureView`, `Sampler`, `BindGroupLayout`, `PipelineLayout`, `ShaderModule`, `PipelineCache`,
    `QuerySet`, `SubmissionIndex`, `Tlas` and `Surface` (`descriptors.rs`, `targets.rs`, `vocab/`). The rest can be
    wrapped. Types that hold each other can be wrapped, not swapped one at a time. With no base there is no such limit.
  - `compile_error!` refuses two bases, and `metal-native` or `webgpu-backend` with `external-backend`.
- **Linking.** The folder may hold `link.txt`, one directive a line, blank lines and `#` comments skipped:
  `rustc-link-lib=[KIND[:MODIFIERS]=]NAME` (KIND `static`, `dylib` or `framework`) and `rustc-link-search=[KIND=]PATH`
  (KIND `native`, `dependency`, `framework` or `all`; a relative PATH is taken from the folder). Any other line stops the
  build with "link.txt line N is not an allowed directive", the number and never the line.
- **What the build shows.** The folder's path, in the one line that says why the build stops, and nothing else from the
  folder: no file names, no contents. The link file is read whole before any of it goes to cargo.
- **The known limit.** The folder is source compiled into bloom-shared, so it cannot bring crates of its own. It has
  bloom-shared's dependencies (naga among them); bindings come as source (generated, `extern "C"`) with `link.txt`.
- **Counting.** The profiler's frame counters (`getFrameCounter`: draws, triangles, render and compute passes) read
  `gpu::totals()`, which a backend adds to: `gpu/totals.rs`'s `Drawn` in each render pass (`draw`, `indirect`, added up
  when the pass ends) and `compute_pass()` at each compute pass. They are visible to the folder, a child of `gpu`; Bloom's
  Metal and WebGPU use them. A backend that does not reads zero there, and nothing else depends on them.
- **Proof here.**
  - `native/bgpu/tests/external_backend_template` is compiled with no base (`cargo check` of the library and its
    tests; the `external-backend` component).
  - `native/bgpu/tests/external_backend_stub` fills the seam over the Vulkan base by re-exporting the base's types.
    The `vulkan-lavapipe` job (component `external-backend`) builds through it and runs the golden suite on lavapipe,
    held to `tests/golden_lavapipe_expected.txt` as the Vulkan run is.
  - `native/bgpu/tests/external_backend_stub_d3d12` is the same over the Direct3D 12 base, compiled only (`cargo
    check`, the Windows `d3d12-backend` lane), since the golden suite skips on a runner without a GPU.
  - `tools/external_goldens.sh [--base vulkan|d3d12] <folder>` runs the golden suite against any external backend: 0
    all passed, 1 some failed, 2 with `KIT PROVED NOTHING` when no test ran.
  - The stubs do not prove that a backend written from scratch fills every method; `api.rs`, compiled against
    every built-in backend, does, and the template shows it can be filled with no base.

## 7. A console API of the Vulkan/D3D12 kind

From the general shape of such APIs, **not from an SDK**; no console documentation was available. Expected needs, all met above: explicit
barriers with stages (6.1 to 6.4), memory placed by the application (1), descriptor memory written by the application (3),
shaders compiled offline (5), a fixed number of frames in flight with application-owned fences (1, 2), and command memory per thread and frame (4).
Open: how tile or compression metadata is tied to load and store ops.

## 8. The vocabulary: Bloom's own names for what is not an object

Written while wgpu was a backend; it went in issue 402, step 3, and with it `wgpu_backend.rs`, `wgpu_vocab.rs`, `wgpu_textures.rs` and
`gpu::Trace` (main a160b76d still has them). `tools/gpu_facade.py` now reads each backend's `native/mod.rs` for what `gpu::` may mean.

The objects (devices, buffers, pipelines, passes) are each backend's own. The plain data they are made from and
answer with (formats, limits, descriptors, enums) was still wgpu's, lent to every backend by `pub use ::wgpu::{…}`:
in `wgpu_backend.rs`, in each native backend's `mod.rs`, and in the browser backend's `borrowed.rs`, which may not
pass its gate while it names wgpu. The vocabulary replaced those names with Bloom's own, slice by slice, in
`native/bgpu/src/gpu/vocab.rs` and `native/bgpu/src/gpu/vocab/`, one set of files for every backend, with no `::wgpu` name in them.

- **Same names, same shapes.** A call site does not change when a name becomes Bloom's: the renderer and the
  platform crates compile as they were. Where a definition's text follows wgpu's, it is used under wgpu's licence
  (attribution at the top of `vocab.rs`).
- **The wgpu backend converts at its boundary**, in `wgpu_vocab.rs`, where a call hands a value to wgpu: on the
  stack, one `match` per enum, flags by their bits (Bloom's bit for a name is wgpu's), no allocation on a per-frame
  path (WGSL stays a borrowed `Cow`; a pipeline's vertex layouts, colour targets and depth-stencil state, a
  layout's entries, a texture's view formats, a surface's configuration and a structure's geometry sizes are
  copied when it is made, configured or built; a view's descriptor, a copy's size and place and a texture's
  size and format convert by value on every call). Where the renderer reached wgpu through `Deref` (`push_error_scope`, `BufferSlice::map_async`,
  `create_surface_unsafe`, `adapter_info`, `get_info`, `create_query_set`, `Queue::write_texture`), the wrapper
  now has the method itself. A wgpu object whose methods take vocabulary (`Texture`, `TextureView`, `Surface`,
  `SurfaceTexture`) is the backend's own `#[repr(transparent)]` newtype over wgpu's, without `Deref`
  (`wgpu_textures.rs`); a surface texture hands its texture out and takes it back when presented or dropped. The cost is part of what "ours against wgpu" measures (the table under "Done").
- **The backends of Bloom's own use the names as they are**: no conversion.

Slices:

1. **What wgpu itself defined** (done, branch `vocab-slice1`): `ShaderSource` (WGSL only: nothing hands over
   another kind), `ShaderModuleDescriptor`, `BindGroupLayoutDescriptor`, `PipelineCompilationOptions`, `MapMode`,
   `ErrorFilter`, `BufferAsyncError`, `SurfaceTarget` (the web canvas), `SurfaceTargetUnsafe` (raw handles; a
   `CAMetalLayer` on Apple's systems), `vertex_attr_array!`, `util::DrawIndexedIndirectArgs`,
   `util::TextureDataOrder`. `PipelineCache` is each backend's (wgpu's own on wgpu, empty elsewhere; none is made).
2. **Instance, adapter, vertices, primitives, copies, queries, ray geometry** (done, branch `vocab-slice2`):
   `Backend`, `Backends`, `InstanceFlags`, `Dx12Compiler`, `BackendOptions` (the Direct3D 12 shader compiler, the
   one option Bloom sets), `InstanceDescriptor`, `PowerPreference`, `RequestAdapterOptions`, `DeviceType`,
   `AdapterInfo`; `VertexFormat`, `VertexStepMode`, `VertexAttribute`, `VertexBufferLayout`, `PrimitiveState`,
   `PrimitiveTopology`, `IndexFormat`, `FrontFace`, `Face`, `PolygonMode`, `MultisampleState`, `Color`;
   `BufferAddress`, `TexelCopyBufferLayout`, `TexelCopyBufferInfo`, `CommandEncoderDescriptor`; `QueryType`,
   `QuerySetDescriptor`; the acceleration structure flags and descriptors, `BlasGeometrySizeDescriptors`, and
   `BlasGeometries`/`BlasTriangleGeometry`, which the three native backends each defined alike. The `WGPU_*`
   environment variables read as before. `RequestAdapterError` keeps wgpu's `Backends` until slice 4.
3. **The `TextureFormat` group** (done, branch `vocab-slice3`), what contains a format: `TextureFormat` (its
   variants, ASTC's `AstcBlock` and `AstcChannel`, `TextureChannel`, and the methods except the three that need
   `Features`; `is_bcn` and `is_astc` match the variants), `TextureAspect`, `TextureSampleType`; `Extent3d`,
   `Origin3d`, `TextureDimension`, `TextureViewDimension`, `TextureUsages`, `TextureDescriptor`,
   `TextureViewDescriptor`, `TexelCopyTextureInfo` (the three native backends each defined it alike);
   `SurfaceConfiguration`, `SurfaceCapabilities`, `PresentMode`, `CompositeAlphaMode`; `ColorTargetState`,
   `BlendState`, `BlendComponent`, `BlendFactor`, `BlendOperation`, `ColorWrites`, `DepthStencilState`,
   `StencilState`, `StencilFaceState`, `StencilOperation`, `DepthBiasState`, `CompareFunction`;
   `BindGroupLayoutEntry`, `BindingType`, `BufferBindingType`, `BufferSize`, `SamplerBindingType`,
   `StorageTextureAccess`, `ShaderStages`; `SamplerDescriptor`, `AddressMode`, `FilterMode`, `MipmapFilterMode`,
   `SamplerBorderColor`. A test in the wgpu backend holds every flag type's bits to wgpu's, name for name, and
   every format's conversion and block answers to wgpu's. `borrowed.rs` keeps 16 names, all slice 4's.
4. **The device group and the answers** (done, branch `vocab-slice4`): `Features` (the 18 Bloom asks for or
   reads, converted by name: Bloom's bits are its own, and what an adapter reports beyond them is dropped),
   `Limits` (wgpu-types 29's struct, defaults and methods, converted field by field over a complete list:
   wgpu's own `with_limits!` leaves out two fields), `DeviceDescriptor`, `ExperimentalFeatures`, `MemoryHints`,
   `Trace` (`Directory` and `Memory` only with the crate's `trace` feature, which render-perf turns on), `Error`
   and `UncapturedErrorHandler`, `PollType`, `PollStatus`, `PollError`, `InternalCounters` (`HalCounters`,
   `InternalCounter`), `RequestAdapterError` (now with Bloom's `Backends`), `RenderPassTimestampWrites`,
   `ComputePassTimestampWrites`, `ComputePassDescriptor` (the three native backends each defined them alike),
   `COPY_BUFFER_ALIGNMENT`, `COPY_BYTES_PER_ROW_ALIGNMENT`, and `rwh` (the raw-window-handle crate, which wgpu
   uses too). The wgpu backend's `QuerySet` and `SubmissionIndex` are its own newtypes; its `Adapter` and
   `Device` have their own `features`, `limits`, `request_device`, `get_internal_counters`,
   `on_uncaptured_error` and an `ErrorScope` whose `pop` answers in Bloom's `Error`. No backend's list names
   wgpu, and `borrowed.rs` is empty. The device plan's report writes the requested features as
   `Features(A | B)`, not in wgpu's debug form; `tools/quality` checks only that it is a string.
5. **The rule** (done, branch `vocab-slice5`): `tools/gpu_facade.py --check` fails when a backend's list
   (`wgpu_backend.rs`, each native backend's `mod.rs`) hands out a name of wgpu's, and when a backend of Bloom's own
   (`metal/native`, `vulkan/native`, `webgpu/native`) names wgpu anywhere in its code. The browser backend's
   exemption for `borrowed.rs` is gone; the file, emptied by slice 4, is its owner's to delete. Every run first tries
   the rule on text that breaks it, so a change that makes it stop seeing fails the check.

What each slice kept callable when it made a name Bloom's (from the backends that use them):
`Features`' set operations; `Limits`: a plain struct with readable fields, `Clone`, struct update from
`downlevel_defaults()` (the browser backend compares 30 fields one by one); `InternalCounters`;
`PollStatus`/`PollError`; `RequestAdapterError`; `UncapturedErrorHandler`. `TextureFormat::guaranteed_format_features`,
`required_features` and `sample_type`, which slice 3 left out because they answer in `Features`, have no caller
and stay out.

Each slice's gate compares the golden frames by hash. Four tests vary between two runs of the same build (M1 Max,
wgpu): gltf_transmission_uses_physical_retained_and_cached_paths (frames 1-3),
motion_producer_audit-procedural_foliage_wind_reconstructs_previous_deformation_velocity (0-4),
physical_texcoord_1_matches_between_retained_cached_shadow_and_reactive_paths (2) and
physical_transmission_casts_a_bounded_colored_directional_shadow (1; also in the browser). They pass, within their
tolerance; a comparison between builds subtracts them.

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
10. A backend lives in its own folder (`native/bgpu/src/gpu/metal/`, `native/bgpu/src/gpu/vulkan/`, `native/bgpu/src/gpu/d3d12/`, `native/bgpu/src/gpu/webgpu/`), with its own list of names in its `native/mod.rs`. `mod.rs` re-exports one list by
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
| Vocabulary slice 1 (section 8), 5 rounds against main ca6582cc | `end_frame` static +0.14%, layered overdraw -0.07%, 600 draws -0.11%; `draw` +0.05 to +0.13%: within noise (spread 0.1 to 1.7%) |
| Vocabulary slice 2 (section 8), 9 rounds against main 9d1e3d57 | `end_frame` static -0.12%, layered overdraw -0.16%, 600 draws -0.01%; `draw` -0.08 to +0.05%: within noise (spread 0.1 to 1.9%). Goldens 100/0/6 both sides; 8 of 1,816 frames differ, all from the four tests above |
| Vocabulary slice 3 (section 8), 15 rounds against main 2472bb0f | `end_frame` static +0.25%, layered overdraw +0.17%, 600 draws +0.01%; `draw` +0.03 to +0.21%: within noise (spread 0.2 to 1.6%); the wrappers alone (first commit) +0.24%, +0.05%, -0.01%. One `create_view`: +23 instructions with the default descriptor (1,728 to 1,751), a known cost of the wgpu reference backend only, which copies the view descriptor into wgpu's (not `repr(C)`, so it cannot be passed by pointer; moving the enums by layout instead of `match` did not remove it); the native backends take the descriptor as it is and do not pay it. All three workloads make one view per frame: 23 of 2.66M `end_frame` instructions in the static scene. With a full descriptor -1.5% (22,607 to 22,274), not explained, not chased. Cold first frame and peak memory on static-ultra within noise. Goldens 100/0/6 both sides; 10 of 1,816 frames differ, all from the four tests above |
| Vocabulary slice 4 (section 8), 15 rounds against main 682af979 | `end_frame` static +0.24%, layered overdraw +0.06%, 600 draws +0.13%; `draw` -0.08 to +0.01%: within noise (spread 0.1 to 4.1%); the wrappers alone (first commit) +0.18%, +0.04%, +0.16%. Nothing converts per frame but a pass's descriptor and a poll's answer. One `begin_compute_pass`: 2,852 instructions on main in 5 of 5 launches, 2,959 with the wrappers in 5 of 5, 2,859 or 2,959 with the swap (3 and 2 of 5): at most +107, a cost of the wgpu reference backend only (it copies the descriptor into wgpu's; the native backends take it as it is), cause not established, as with the 23 of slice 3; 8 to 11 passes a frame, at most 0.04% of `end_frame`; a `poll` 2,374 to 2,485 on all three. `create_view` with the default descriptor reads 3,227 or 3,327 on main too: a step of 100 that comes with the build, not the code. Cold first frame and peak memory on static-ultra within noise. Goldens 100/0/6 both sides; 10 of 1,816 frames differ, all from the four tests above |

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
