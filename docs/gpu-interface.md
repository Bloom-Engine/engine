# The `gpu` interface (proposal, for review)

What the renderer programs against once the wgpu aliases in `native/shared/src/gpu` are replaced. Nothing here is
implemented. Base: `gpu-layer` at 6c358f68. The audit's per-site lists are in `gpu-interface-audit.md`.

Rules: the backend is a compile-time choice; the wgpu backend must do per frame what the renderer does today and no
more; a native backend never has to find out something the render graph already knows.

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

**Lifetime.** wgpu keeps a resource alive until the GPU is done. A native backend needs the same without reference counts
per use: dropping a handle puts it on the device's list for the current frame, freed when that frame's fence passes.

| | Metal | Vulkan | D3D12 | WebGPU | wgpu backend |
|---|---|---|---|---|---|
| Buffer, texture | `MTLBuffer`, `MTLTexture` from a heap | `VkBuffer`/`VkImage` in our own allocator | placed resource in a heap | same names | same call |
| View | texture view | `VkImageView` | CPU descriptor | same | same call |
| `Transient` | memoryless | lazily allocated memory | none, `Gpu` | none | plain texture |

## 2. The frame arena

```rust
impl Frame { fn write<T: Pod>(&self, b: &FrameBuffer<T>, v: &T); fn alloc(&self, bytes, align) -> ArenaSlice; }
pub struct FrameBuffer<T>(..);   // one copy per frame in flight; written every frame it is used
impl Encoder { fn update_buffer(&mut self, b: &Buffer, at: u64, data: &[u8]); }  // rare changes to a long-lived buffer
```

- `FrameBuffer` is for the 42 sites. Native: `FRAMES` copies in mapped memory, the write is a memcpy. wgpu: `FRAMES` is
  1 and the write is today's `write_buffer`.
- `update_buffer` is for buffers written only on change (13 sites ran now and then). In a `FrameBuffer` the other
  copies would keep the old value; this is the mistake to expect when moving sites over.
- `alloc` is for per-draw data: one slice for all draws, one write. It also replaces the per-draw `write_buffer`
  on wgpu and is worth doing before any native backend.
- wgpu applies `write_buffer` at submit, so the last write of a frame wins for all its draws. Mapped memory behaves the
  same only while nothing is submitted before the frame's last write. Debug builds must reject a second write to a
  range already used by a submitted command buffer.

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

## 4. Target sets and passes

```rust
let set = device.create_target_set(&TargetSetDesc { color: &[&hdr, &material], depth: Some(&depth), ops });  // with the plan
let mut pass = enc.begin_render(&set, &PassArgs { label, clear, timestamps });
pass.set_pipeline(&p); pass.set_bind_group(..); pass.set_vertex_buffer(..); pass.draw_indexed(..);   // drop ends it
```

- A `TargetSet` is created with the plan's allocation and rebuilt on resize. Ping-pong targets need one per side.
- `ops` (load and store) are part of the set, because `VkRenderPass` depends on them. `hdr_scene` picks clear or load for
  depth per frame (`main_pass_clears_depth`): that is two sets, chosen by a `bool`, not a converted parameter.
- 109 uses of `StoreOp::Store`, 2 of `Discard`. On tile GPUs the interface should make `Discard` the easy choice: the
  graph knows the last use, so the store op can be **derived**. That changes wgpu's output nowhere but its work, so it is a separate step.
- The surface returns `SurfaceFrame { view, index }`; its target sets are indexed by `index`.

| | `TargetSet` | `begin_render` |
|---|---|---|
| Metal | `MTLRenderPassDescriptor`, kept | new encoder; clear and timestamps set on a kept descriptor |
| Vulkan | `VkRenderPass` + `VkFramebuffer`; or only views with dynamic rendering | begin |
| D3D12 | RTV/DSV descriptors | `OMSetRenderTargets`, or a D3D12 render pass on tile GPUs |
| WebGPU, wgpu | the views and ops | builds the descriptor on the stack, as each pass does today |

**Recording contexts.** `Encoder`, `RenderPass` and `ComputePass` are `#[repr(transparent)]` over the backend's object, are `Send`,
and borrow nothing from the renderer. To record in parallel, each GPU pass gets its own `Encoder` from the `Frame`, submitted in plan
order. Serial recording keeps one `Encoder` per frame, as now. Natively: a command buffer per encoder on Metal, a
`VkCommandPool` per thread and frame on Vulkan, a command allocator per thread and frame on D3D12. wgpu: one `CommandEncoder` each.

Two places submit on their own in the middle of a frame: `morph_pass.rs:937` and `mod.rs:11865` (aerial
perspective); `geometry_arena.rs:227` does when the arena grows. They must become nodes or GPU passes of the frame's encoder; an early submit breaks the arena rule in 2.

## 5. Pipelines

`RenderPipelineDesc` is Bloom's, with the target formats taken from a `TargetLayout` (formats, samples), never from a set.
Shaders enter as `ShaderId` of a cooked module: WGSL for wgpu and WebGPU; metallib, SPIR-V, DXIL or the
console's own format otherwise. `LazyPipeline` (compile on worker threads, wait only for the one needed) stays above the interface.
Vulkan needs a compatible `VkRenderPass` from the `TargetLayout` unless it uses dynamic rendering. D3D12 and Metal need
only formats. Pipeline caches are the backend's, keyed by Bloom's descriptor hash.

## 6. What the graph hands over

```rust
let gpu_plan = device.prepare_plan(&compiled, &allocation);      // on a new plan or a resize
gpu_plan.enter(&mut enc, step, side);                            // before each GPU pass; side = ping-pong index
```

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
| Per-call conversion | load/store ops, index formats, clear colours, bind entries in a pass | ops in the set; enums with the backend's values |

**These stay in the wgpu backend** and cannot be removed by this interface: wgpu's replay of passes at `finish`, its usage tracking, and its
staging copies. The interface only avoids adding to them.

Two points where "compiles to what we have today" needs care:

- Load and store ops are per-frame today, inside `begin_render_pass`. In step B they are therefore only defined, not
  swapped in; they move with the target sets in C.
- `TargetSet` on wgpu clones the views it holds (a reference count, when the set is built). Per pass it borrows them.

## Open questions for the owner

1. Vulkan baseline: require dynamic rendering, or support `VkRenderPass`/`VkFramebuffer` for older phones? Proposed: support
   both, chosen at device creation; I have not checked whether the Pixel 4a's driver offers dynamic rendering.
2. Frames in flight: 2 everywhere (today's `desired_maximum_frame_latency`), or per platform?
3. May the graph gain steps and subresources (section 6) as part of C, before the Metal backend? Proposed: yes; Metal with tracked
   resources could ship without it, Vulkan cannot.
4. May the per-draw uniforms move to one pooled write now, on wgpu? It changes commands but not images, and is the plan's item 8.
5. Metal floor: argument buffers tier 2 only? That decides which Apple GPUs the native backend covers.
6. Direct3D 12: Windows first, or with Xbox from the start? It decides the shader model and the heap limits to design for.
7. Is there console SDK access for the phase 4 sign-off? Section 7 cannot be confirmed without it.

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
