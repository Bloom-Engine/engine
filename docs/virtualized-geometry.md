# Virtualized geometry

Bloom's virtualized-geometry work is opt-in and staged. The #131 milestones now
cover the deterministic meshlet/page contract, strict runtime loading,
fixed-budget GPU residency, projected-error GPU hierarchy selection, raw-page
vertex decoding, bounded indirect draw emission, temporal/material ABI,
namespaced visibility raster, four-MRT PBR composition, and explicit production
`Renderer` ownership. The detailed Bistro now has a governed ordinary-versus-
virtual pixel and camera-motion qualification, plus a governed 10M-source-
triangle fixed-residency Metal stress gate. Ordinary glTF rendering remains
the default; this does not yet claim complete Nanite-equivalent store-backed
streaming or cross-backend qualification.

## Using it from a game

```ts
requestVirtualGeometry();                       // BEFORE initWindow
initWindow(1600, 900, "game");
if (enableVirtualGeometry()) {                  // page pool sized for the device
  const house = loadModel("house.glb");
  if (attachVirtualGeometry(house, "house.bgeo")) {
    const node = createSceneNode();
    attachVirtualModelToNode(node, house.handle, 0);   // once per mesh
    setSceneNodeTransform(node, matrix);
  }
}
```

- `requestVirtualGeometry()` asks for the visibility-shading start-up mode
  (what `BLOOM_VISIBILITY_BUFFER=shade` does from the environment). The mode
  is fixed when the device is created, so the call only counts before
  `initWindow`.
- `enableVirtualGeometry(mb)` creates the page pool and the producer chain.
  Without a size (or with 0) the device class sizes the pool (see "Device
  classes" below); a size given is used on every device. It returns false on
  a device or start-up mode that cannot run it; every later call then returns
  false too and the game draws the model as usual.
- `attachVirtualGeometry(model, path)` registers a cooked archive for a
  loaded model. The archive must be cooked from the very file the model was
  loaded from (the source hash is checked). Cook with a hierarchy:
  `bloom-cook geometry house.glb house.bgeo --hierarchy-levels 8`.
- `attachVirtualModelToNode(node, model, mesh)` is the retained form and the
  one to use: the node can be moved, hidden and destroyed like any other.
  `drawModelVirtual(model, matrix, tint)` is the immediate form; it draws the
  clusters and casts them into the sun's cascades and the local lights'
  shadow cubes, but feeds no GI.
- `setVirtualGeometryErrorPixels(px)` sets the on-screen error at which finer
  clusters are brought in (default 1; 1.5 on a mid-class phone or TV, 2 on a
  low one). Once a game sets it, neither the device class nor the quality
  governor changes it. `virtualGeometryStat(i)` reads resident bytes, pool
  bytes, resident pages and instances.

### Device classes

Phones and TVs take coarser clusters and a smaller pool without a change in
the game (issue #821, step 3). The class (`device_class.rs`, see
`docs/quality-presets.md`) sets the error threshold when the renderer starts,
and the pool and the other fixed allocations when virtual geometry is
enabled (`device_class::virtual_geometry_budget`):

| Class | Pool | Error | Cluster records | Selected | Instances | Upload a frame | Page reads | Fixed memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| desktop, high | 128 MiB | 1 px | 1,048,576 | 1,048,576 | 65,535 | 16 MiB | 32 MiB | about 494 MiB |
| mid | 96 MiB | 1.5 px | 524,288 | 262,144 | 32,768 | 8 MiB | 16 MiB | about 267 MiB |
| low | 64 MiB | 2 px | 262,144 | 131,072 | 16,384 | 4 MiB | 8 MiB | about 150 MiB |

Why these values:

- **The pool is not the largest cost.** The cluster table holds every
  attached archive's clusters, 128 bytes each on the GPU and again on the
  CPU. At the desktop's million records that is 256 MiB, twice the pool. On
  the low class it is the first thing cut, to 32 MiB on each side: 262,144
  records still hold the whole 10M-source-triangle stress archive (245,500
  clusters, every level).
- **Low: 64 MiB pool, 2 px.** A 3 GB TV leaves about 1.9 GB to the whole
  app, so virtual geometry gets under 10% of it: about 150 MiB in all,
  against about 494 MiB at desktop budgets. The error is measured in render
  pixels; such a TV renders about 1286 x 723 (1080p output at render scale
  0.67), and at 2 px that is about 0.23 million error-sized cells, the same
  as the 10M stress gate's 640 x 360 at 1 px, which settled at 955 pages in a
  hard 64 MiB pool. A Pixel 4a (about 492 x 1066 rendered) needs fewer.
  Doubling the error cuts the selected triangles of a surface about four
  times; the low class's GPUs are limited by triangles more than pixels (the
  Pixel 4a's Sponza main pass did not change between render scale 0.67 and
  0.40).
- **Mid: 96 MiB, 1.5 px.** The 4 GB A15 TV and current phones: half the
  desktop's cluster records and a quarter of its selection.
- **High and desktop: unchanged.** 8 GB and larger phones carry the desktop
  budget at the desktop's 1 px.
- **Shadows.** The sun's cascades request the pages they want (refining
  past the camera's residency) on desktop and high only: on mid and low the
  pool is smaller and the frame tighter, and the cascades use what the camera
  loaded. A local light's cube takes coarser clusters on every class, at 2
  texels (the cascades stay at 1): a lamp redrawing its whole cube every
  frame costs about 2.5 ms on the desktop stress scene at 2 texels, 4.4 at 1.
  A game's own `set_virtual_geometry_shadow_requests` or shadow-error call
  wins over the class (pinned, like the other knobs).
- **Selection, instances, uploads, page reads.** The stress gate selected
  10,220 clusters in its last frame; the low class's 131,072 leave more than
  ten times that. Uploads of 4 MiB (64 pages) a frame and 8 MiB of page reads
  in flight keep the staging and CPU memory small; streaming then takes a few
  frames longer to settle, while the resident ancestors stand in.

The coarse roots of every attached archive stay resident, so content for the
low class should be cooked with enough hierarchy levels that its roots fit
well inside 64 MiB (the Bistro's 909 root pages, about 58 MiB, do not leave
room to stream; an archive whose roots do not fit is refused and the model is
drawn as usual).

On a mobile class the quality governor also coarsens the threshold when the
frame is over its time: after render scale, before bloom, doubling it up to
four times the class's value (8 px on the low class), and back as the frame
recovers. It never moves a threshold the game set.

Under `BLOOM_QUALITY_LOG=1` enabling virtual geometry prints one line with
the pool, error and budgets it used.

### Shadows: the clusters themselves

Every virtual instance of the frame casts into the sun's cascades, the
character shadow tiles, the virtual shadow pages (`BLOOM_VSM`) and the local
lights' shadow cubes through its own cluster hierarchy
(`renderer/virtual_geometry_shadows.rs`, `renderer/shadow_virtual_casters.rs`).
For each cascade, and each cube face, whose static depth is redrawn, the
selector walks the hierarchy once more from that view (the cascade's
orthographic one, the face's perspective one from the light), the emitter
writes its indirect draws, and the view's static depth pass draws them with
one indirect call (`virtual_geometry/shadow_raster.rs`, the ordinary shadow
pipelines' depth state: no culling, the same bias). All of it stays on the
GPU. A light's cube is selected once for all its faces
(`VirtualGeometryView::for_shadow_cube`): culled against the light's reach,
error by the distance along the nearest cube axis (what each face's
projection measures), and every selected cluster tagged with the faces its
bounds can reach; each face's pass then draws the same emitted commands and
drops the clusters not tagged for it in the vertex stage. Faces of one light
drawn one after another share that selection. A frame has 128 shadow-view
slots: three for the cascades' static casters, three for their movers, two
for each character tile (16), one for each virtual shadow page a frame
renders (64), then the cube selections and the faces' raster views (42); a
face that finds none left waits for the next frame, as it does for the face
budget.

Shadow views share the frame's page feedback with the camera within a
budget (see Residency below). Before that budget, they wrote feedback the
camera's selection then overwrote: requests for every group a light's face
wanted finer than the camera had made resident, each with a scan for
duplicate pages, which was most of a shadow view's cost.

Measured on the 10M stress scene (M1 Max, a lamp 12 m over the field with a
40 m reach and a 512 cube, moving every frame so all six faces are redrawn
every frame; paired, alternated runs against the same lamp with no virtual
casters): about 11.5 ms of GPU time per frame with a selection per face and
feedback written, 3.5 ms without the feedback, 1.6 ms with one selection per
cube (0.7 ms selection, 0.06 ms emission, 0.9 ms for the six face passes).

- **Error in shadow texels.** A shadow view measures projected error in
  texels of its map (`VirtualGeometryView::for_shadow_map`): a cascade that
  spreads 2048 texels over 100 m takes far coarser clusters than the camera
  does close up, and a smaller map coarser still.
  The thresholds are 1 texel for the sun's cascades and 2 for the local
  lights' cubes on every device class;
  `Renderer::set_virtual_geometry_shadow_errors(cascades, cubes)` (or
  `set_virtual_geometry_shadow_error(texels)` for both) sets them, and pins
  them against the class (Rust only for now).
- **Culled per cascade.** Groups are culled against the cascade's frustum;
  normal cones reject nothing (both faces cast, as with ordinary casters) and
  the camera's occlusion history is not used.
- **One selector for every view.** The camera's selector, emitter and
  instance table serve the shadow views too: counters and emission state are
  cleared in command order and each view has its own parameter slot
  (`VIRTUAL_SHADOW_VIEW_SLOTS`), and the shadow pass is recorded before the
  camera's selection, so no extra selection buffers exist.
- **Residency.** Shadow views request the pages they want and protect the
  pages they draw, so a cascade can refine beyond what the camera has
  loaded. The feedback counters (requests, page uses) are cleared once a
  frame, not per view: the shadow views write into the head of the tables
  the camera's selection appends to and the streamer reads back, up to a
  budget of a quarter of the readback (1,024 of 4,096 records by default;
  `GpuVirtualHierarchySelector::set_shadow_feedback_budget`). A shadow view
  asks for one page per missing group (the streamer loads the whole group),
  stops looking once the budget is spent, never counts as overflow, and
  writes an empty record (mesh 0, ignored) into a slot a racing invocation
  claimed past the budget, so the camera's records stay contiguous. Until
  pages arrive a view refines as far as residency allows; the coarse roots
  are always resident, so a view never draws a hole.
  `Renderer::set_virtual_geometry_shadow_requests(cascades, cubes)`
  sets which views request, and pins it against the device class, which
  otherwise decides (`VirtualGeometryBudget::shadow_cascade_requests`): the
  sun's cascades request on desktop and high, not on mid and low; the local
  lights' cubes on no class. On the
  10M stress scene, a lamp moving every frame whose cube requested filled
  the 64 MiB pool and cost about 18 ms a frame at a 1-texel error (6 ms at
  4, 2 ms at 8); with only the cascades requesting, the pool also fills
  (1,024 pages against 401 with the camera alone) and the moving lamp's cube,
  which can refine into those pages, costs about 4.4 ms instead of 1.6
  at a 1-texel cube error, and about 2.5 ms at the 2-texel cube error the
  device classes now set (a lamp that holds still costs nothing measurable
  once its cube is built).
- **Cache.** Virtual instances are static casters of the cascade cache: the
  cascade's signature covers every casting instance that reaches it, with its
  transform, and the pool's upload count. A cascade is redrawn when one of
  them moves or newly resident pages could refine it, and is kept otherwise.
  A cube face's cache works the same way within its own rules
  (`local_light_shadows.rs`): virtual instances newly reaching a face are
  added to its drawing; a change to those it holds rebuilds it, at most once
  in its rebuild interval.
- **Moving instances.** An instance whose transform changed since last frame
  (`GpuVirtualInstance::with_shadow_moving`, set by the shadow pass from the
  instance's previous transform) is a mover: it stays out of the cascades'
  and cube faces' static caches and their signatures, and is drawn every
  frame over the restored cache in the dynamic pass and the live cube layer,
  by a second shadow view that selects movers only. So a moving instance
  redraws no static cache; it joins the cache (one redraw) the first frame it
  holds still.
- A scene node with `setCastShadow(false)` leaves its instance out of the
  shadow views (`GpuVirtualInstance::with_shadow_casting`).
- Instances without a node (`drawModelVirtual`) widen the cascades' depth
  range with their bounds, as stand-ins do for nodes.
- `Renderer::set_virtual_geometry_shadows(false)` goes back to the stand-in
  for every shadow map (Rust only for now; on by default).

**Character shadow tiles** (`crate::character_shadows`). A tile is drawn
every frame: the cascades' static depth seeds it, and ordinary casters are
drawn over that at the tile's texels when they move or when they hold still
within `NEAR_STATIC_REACH` (0.6 m) of the character. Virtual instances follow
the same rules with two views a tile, both with error in the tile's own
texels (its size follows the character's on screen) at the cascades'
threshold, so leaves near a character close to the camera, and the
cascades' page requests:

- the instances holding still, culled to the part of the tile near the
  character: the tile's own sides, and in depth the character's bounds
  widened by the near reach. So a house beside a character casts its nearby
  clusters at the tile's texels and the rest of itself through the seed,
  where the ordinary path takes or leaves a caster whole (with a triangle
  budget, which the clusters do not need: what they draw is bounded by the
  volume and the error);
- the movers, culled to the whole tile, drawn over it in a pass of their own
  after the still ones (the shared selection holds one view at a time).

**Virtual shadow pages** (`BLOOM_VSM=1`, `renderer/shadow_virtual_pages.rs`).
A page's clusters have error in the page's texels (the sun's threshold for
directional pages, the cubes' for a local light's faces). The pages a frame
renders share selections, as a cube's faces do:

- **Directional pages** of one clipmap level share one selection
  (`VirtualGeometryView::for_shadow_pages`). It is culled to the union of
  those pages (each with its border), and measures error as each page does
  (the pages of a level have the same texels per metre). Every selected
  cluster carries the range of the level's pages its bounds reach (the first
  and last column and row, 5 bits each, in flag bits 4-23). Each page then
  draws the shared emission through its own projection, and its raster drops
  the clusters whose range misses it before any vertex is decoded
  (`VirtualShadowRasterFilter`). A frame renders up to three such
  selections, one a level, however many pages it renders.
- **A point light's faces** share the light's cube selection
  (`for_shadow_cube`, the faces tagged as for the cubes). A spot light's
  single face has its own selection.
- **Still and moving.** A group's selection takes the instances any of its
  pages draws. A page that draws only the instances holding still (or only
  the movers) drops the others in its raster.

The cache rules are the pages' own, with virtual instances in them as in the
cascades: instances holding still are static content of a page (the
directional pages' content signature is the cascade's, which folds them in;
a local face's signature folds them in too). Movers add their bounds to the
pages' dynamic bounds, so the pages they touch are redrawn every frame (the
dynamic overlay) and draw them; a local face a mover reaches carries the
frame in its signature and is redrawn every frame. A page that cannot have
its clusters this frame (no slot, a selection refused) is not drawn: it stays
dirty and its receivers keep the cascades, as the pages already do with any
caster set that does not fit.

**Virtual instances are receivers.** The pages a frame wants come from the
bounds of the receivers the camera sees. Every virtual instance of the frame
is one, by its world bounds, as an ordinary node is (a virtual model's
stand-in node is not; its instance is, and a casting instance that moves is
left out, as a moving ordinary caster is). Before, a field of virtual
geometry with no ordinary receiver under it marked no page, and the pages
fell back to following the camera's centre.

The stand-in meshes cast nothing into the tiles or the pages while virtual
shadows are on (as in the cascades and cubes): a stand-in is in no tile's
caster list and in no page's.

Measured on the 10M stress scene (M1 Max, Metal, a busy machine; paired,
alternated runs of `BLOOM_VIRTUAL_STRESS_SHADOWS=virtual` against `empty`,
sun only, `BLOOM_VIRTUAL_STRESS_LOW=1`: the camera 12 m over the field and
moving, so the cascades are redrawn every frame; GPU frame mean):

| Case | virtual | empty | Cost |
|---|---|---|---|
| Cascades only | 5.51, 5.45 ms | 4.18, 4.18 ms | about 1.3 ms |
| With the shadow pages (`BLOOM_VSM=1`, `..._GROUND=1`), 4 page views a frame, a selection a page (as first measured) | 7.84, 7.98 (and 8.32, 7.60, 8.09, 8.12) ms | 4.53, 4.33 (and 4.89, 4.86, 4.44, 4.57) ms | about 3.5 ms, 2.2 over the cascades |
| With a character tile (`..._CHARACTER=1`), 1 tile view a frame | 5.88, 5.84, 5.92, 6.18 ms | 4.83, 4.85, 4.80, 4.87 ms | about 1.1 ms: the cascades' share; the tile's own not measurable |

The tile's pass goes from 0.05 to 0.14 ms with its clusters drawn (a tile of
the size the figure has on screen, 30 m away). The pages had a selection
each then (about 0.5 ms a page view); they now share them (above).

The pages' share is measured within one run, as the machine is too busy for
frame totals of separate runs to compare: the frames take turns between no
clusters in the pages, the shared selections and a selection a page
(`Renderer::set_virtual_shadow_page_selection`, a measurement switch;
`BLOOM_VIRTUAL_STRESS_PAGE_MODES=2,0,1`, 600 frames, 200 each; GPU busy time
a frame; `..._LOW=1`, sun only):

| Case | no clusters | shared | a selection a page | Pages' cost, shared | Pages' cost, a page each |
|---|---|---|---|---|---|
| With `..._GROUND=1`, 4 page views a frame (two runs) | 5.65, 5.77 ms | 6.38, 6.18 ms | 8.17, 7.85 ms | 0.73, 0.41 ms | 2.51, 2.08 ms |
| Without the ground: the field's instances are the receivers, 8 page views a frame | 5.02 ms | 7.02 ms | 8.90 ms | 2.0 ms | 3.9 ms |

Without the ground, before the instances were receivers, the pages followed
the camera's centre (`bounded-center-fallback`, 8 page views a frame); now
they are marked from the 58 instances the camera sees (`receiver-bounds`).

### Backends

What virtual geometry needs, and what runs where (#821, step 2):

| Backend | Primitive index | Draws counted by the GPU | Virtual geometry |
|---|---|---|---|
| Metal | yes | no: the binned fallback (22 draws, under 2x the vertices) | runs; qualified on an M1 Max (camera, shadows, the 10M gate) |
| Direct3D 12 | yes | yes | compiles (`cargo check` for `x86_64-pc-windows-msvc` with `d3d12-backend`, library and tests); not run here, no Windows machine |
| Vulkan with geometry shaders (desktop GPUs, Adreno, lavapipe) | yes | yes where the driver has `drawIndirectCount` | the library's tests run on lavapipe in CI (`vulkan-lavapipe`); full frames need a GPU (the visibility shading pass crashes lavapipe's JIT, `tests/visibility_lavapipe_crashes.txt`) |
| Vulkan without geometry shaders (MoltenVK, Mali) | no | no on MoltenVK: the binned fallback | runs virtual-only (below); qualified on MoltenVK: the library's and the picture tests |
| WebGPU (browser) | no | no: the binned fallback, its 22 draws one `drawIndirect` each | virtual-only with material buckets (below); built and checked for wasm, not run in a browser |
| Any device without texture binding arrays (WebGPU, low-end Android such as a Pixel 4a) | either | either | virtual-only, shaded in material buckets (below) |

**Without a primitive index ("virtual-only").** Bloom's Vulkan names the
primitive index only where the device has geometry shaders; MoltenVK and Mali
GPUs do not, and the browser has none. There, shade mode still starts, for
virtual geometry alone (`visibility_buffer.rs`, composition
`virtual-only+forward`):

- Every ordinary draw is forward (nothing is routed to the visibility target).
- The depth prepass writes depth only; virtual geometry then rasterizes its
  IDs in a pass of its own against that depth (`bloom_virtual_visibility`),
  which clears the target. Ordinary geometry it covers then fails the main
  pass's depth test, as when both shared the prepass.
- The virtual raster takes the triangle from the vertex index: its draws are
  non-indexed, three corners a triangle, so `vertex_index / 3` is the number
  the primitive index would give (`visibility_raster_vertex_triangle.wgsl`).
- Shadows need no primitive index at all.

`BLOOM_VISIBILITY_NO_PRIMITIVE_INDEX=1` takes this path on any device. The
parity test (`virtual_geometry_shadow_runtime.rs`,
`virtual_geometry_draws_the_same_without_a_primitive_index`) renders the same
scene of virtual and ordinary geometry, sun and lamp shadows, in one process
per path: on Metal the two pictures are identical (mean difference 0.0000).
Cost on Metal, the 10M gate in paired, alternated runs (12, a busy machine
whose clock state doubled some runs in both paths): the frame's GPU time over
the camera's selection, which neither path changes, is 3.19 with the
primitive index and 3.16 without; no difference to measure.

**Without texture binding arrays: material buckets.** Virtual geometry's
shading pass is one fullscreen draw that finds each pixel's material in the
tier-A table and indexes one global binding array of textures. WebGPU and
low-end Android GPUs have no binding arrays, so there the shading takes its
textures from material buckets instead (`renderer/virtual_material_buckets.rs`):

- **Plan** (on the CPU, when virtual geometry's materials, their textures or
  the render size change): the materials are packed first-fit into buckets
  by the texture and sampler pairs they sample (base colour, normal,
  metallic-roughness, emissive, occlusion). A bucket binds at most five
  pairs besides the fallback pair, and up to eight materials; materials that
  share textures share a bucket.
- **Classify** (one compute pass a frame, after the visibility raster): a
  workgroup looks at a 16x16 tile of the visibility target and lists the tile
  under every bucket one of its virtual pixels needs, counting six vertices
  for that bucket's indirect draw.
- **Shade** (in the main pass, where the fullscreen draw was): one indirect
  draw a bucket over its tiles, the bucket's textures bound in group 2. A
  pixel whose material the bucket does not hold is discarded before any
  shading. The shading code is the binding-array pass's own; only the
  material header (`shaders/virtual_geometry/material_buckets.wgsl`) and the
  gradient samplers change, and they resolve the same slots to the same
  textures and samplers, with the same explicit gradients.
- The bucket group carries the virtual tables too, so the pass binds four
  groups, WebGPU's default limit (the binding-array pass binds five).
- The device needs, in its fragment stage, the lighting group's textures and
  samplers plus a bucket's six of each and the visibility IDs
  (`lighting::bucket_shading_fits`), and nine storage buffers, which the web
  device now asks the adapter for.

Shade mode then runs virtual-only (ordinary draws forward) wherever the
device lacks tier-A materials, with or without a primitive index.
`BLOOM_VIRTUAL_MATERIAL_BUCKETS=1` takes the bucket path on a device that has
binding arrays, to compare. `Renderer::virtual_geometry_material_buckets()`
says how many buckets the shading draws with (None with the binding array).

Proof on Metal (`tests/virtual_geometry_material_buckets.rs`): eight squares,
each its own material, with base colour, normal, metallic-roughness, emissive
and occlusion textures in different combinations (two sharing textures, one
untextured, one with all five), under an oblique camera. The binding array,
the buckets (3 of them) and the buckets without the primitive index (the
browser's and low-end phones' combination) give identical pictures: 0 of
64,000 pixels differ.

Cost on Metal, the 10M scene at the high class's budgets (M1 Max, a busy
machine, paired and alternated runs, 8): frame GPU means 3.57, 3.58, 3.39,
3.51 ms with the binding array, 3.48, 2.08, 3.12, 3.43 ms with buckets; no
cost to measure. That scene has one material, so one bucket: the
classification pass and the tile draws are the whole difference. Many
buckets cost one more indirect draw each, which is not measured here.

**The browser** gets the bucket path: shade mode when `requestVirtualGeometry`
is called, the web's FFI for virtual geometry, the archive fetched by the
glue, and virtual-only shading in buckets. It is built for wasm and its
shaders validate, but it has not run in a browser: headless Chrome on the
machine these were made on gives no WebGPU frame (#863).

### Bounded memory at the low class

`BLOOM_VIRTUAL_STRESS_CLASS=low BLOOM_VIRTUAL_STRESS_FLIGHT=1` runs the 10M
stress scene with the low class's budgets (`virtual_geometry_budget`: 64 MiB
pool, 2 px, 262,144 cluster records, 131,072 selected, 4 MiB uploads a frame,
8 MiB of page reads) from the store (pages read from the cooked chunk on a
worker), on a 600-frame flight 12 m over the field from corner to corner,
looking 30 m ahead, and checks the runtime report every 5 frames. On an M1
Max (Metal): residency peaked at the 64 MiB pool (789 to 1,024 pages) and
never passed it, 96 MiB of GPU memory in all, page reads at most 7 of their
8 MiB, about 14,000 pages streamed in, with no missing page (a hole), no
selection, request or page-use overflow, no invalid record, no failed read;
at most 68 groups a frame stood in with a resident ancestor while their
detail streamed.

The camera now asks for one page per missing group (the streamer loads groups
whole from any of their pages): its scan of every missing page of a group for
repeats was most of its selection time on that flight (12.6 ms, 7.1 ms
without it; one run each, a busy machine). The flight's selection is still
the largest cost of its frame, and the next thing to look at for the low
class.

Where that selection time goes (`BLOOM_VG_LEVEL_TIMING=1` times each of the
selection's dispatches in a pass of its own; the stress test's flight prints
the hierarchy's group sizes and the selection's counts). On the low-class
flight, an M1 Max: about 7 ms in all, of which 1.9 to 2.5 ms in the 5th
queued level and 2.9 to 3.4 ms in the 6th; the empty levels cost 0.03 to
0.05 ms each. A frame selects about 4,500 clusters from only about 200
visible groups. The stress archive's groups at its finest three levels hold
63, 224 and 333 clusters each (100 to 1,700 groups a level), and one
invocation judges, refines and emits a whole group cluster by cluster:
those levels run a few hundred invocations, each looping over hundreds of
clusters, so the GPU is mostly idle waiting on them. Deferring the residency
check of child groups to the groups that want refinement changed nothing
measurable, so it is not the cost.

**A workgroup a group.** The queued levels now spread each group over a
workgroup (`select_queued_groups_wide` in `traversal_shader.rs`): 256
workgroups stride over the level's queue, one group at a time each, and the
64 invocations of a workgroup judge the group's clusters, scan its child
ranges, check the children's residency and emit its clusters together. The
group's decision (frustum mask, largest error, bounds for the HiZ test,
whether its children are valid and resident) comes from workgroup atomics,
and invocation 0 makes it once, as the one-invocation kernel did, so the
counters and the selection are the same (the CPU reference checks both;
`gpu_hierarchy_selector_matches_cpu_for_groups_wider_than_a_workgroup`
covers groups of 150 clusters, missing children and more child groups than a
workgroup holds). Rare paths stay in invocation 0: a full queue or the depth
limit (the depth-first walk), and a group with more than 64 child ranges
(walked whole by the one-invocation code). `BLOOM_VG_NARROW_QUEUE=1` takes
the one-invocation kernel, to compare.

On the low-class flight (M1 Max, a busy machine, paired and alternated runs),
the selection went from 8.6, 8.1, 7.7, 7.3 ms to 1.3, 1.5, 1.7, 1.5 ms, and
the frame's GPU time from 8.2 to 9.7 ms to 2.8 to 3.5 ms. Per level
(`BLOOM_VG_LEVEL_TIMING=1`): the 5th queued level 2.3 ms to 0.3 ms, the 6th
3.6 ms to 0.5 ms. The 10M gate passes with it (selector 0.63 ms).

### GI: the stand-in mesh

The ray scene, mesh cards and the distance field consume ordinary triangles, so a virtual model also keeps a
**stand-in mesh**: one consistent cut through its own hierarchy at a chosen
geometric error, decoded on the CPU when the archive is attached
(`virtual_geometry/proxy.rs`). A node made by `attachVirtualModelToNode`
holds that mesh with `gi_only` and the `shadow_proxy` flag: it is in every GI
input and in no camera pass; with virtual shadows on it stays out of every
shadow map (the cascades, the character tiles, the virtual shadow pages and
the local lights' cubes), and with them off it casts into all of them.
`setVirtualGeometryProxyError(f)` sets the cut's error as a share of the
model's bounds diagonal (default 0.002, 2 cm on a 10 m house; 0 keeps every
source triangle). Call it before attaching.

The stand-in is ordinary geometry and costs ordinary memory: at the default
error a mesh that simplifies well keeps a small share of its triangles, one
that does not keeps most of them.

### Known limits of this first game-facing version

- Hierarchy selection walks each root group on one GPU thread (the queued
  levels below it take a workgroup a group, see above). A single dense mesh
  whose hierarchy ends in one large root group is walked almost serially at
  its root: an 80,000-triangle house measured 14 ms of selection on an M1
  Max at 3200x1800, 3.7 ms when cooked with three levels (both before the
  queued levels went wide). The evidence timings in this document were taken
  at 640x360 on scenes of many small meshes, where the roots spread the
  work.
- The cooker does not collapse across attribute seams, so a mesh with many
  UV islands stops simplifying early (the same house: 80,000 triangles to
  21,000 and no further).
- Skinned, cut-out and translucent primitives stay with the ordinary
  renderer, as described below.

## Cook and inspect

```shell
cargo run --release --manifest-path tools/bloom-cook/Cargo.toml -- \
  geometry scene.glb scene.bgeo

cargo run --release --manifest-path tools/bloom-cook/Cargo.toml -- \
  geometry-inspect scene.bgeo

# Content-addressed store and logical manifest (offline only).
cargo run --release --manifest-path tools/bloom-cook/Cargo.toml -- \
  geometry-store scenes/example scene.glb out/assets \
  --hierarchy-levels 8 --vertex-format quantized32
```

The default leaf limits are 64 unique vertices and 124 triangles per meshlet.
They are cooker details, not public engine API. Qualification experiments may
override them:

```shell
bloom-cook geometry scene.glb scene.bgeo \
  --max-vertices 32 --max-triangles 48 --page-bytes 32768

# Opt in to the offline coarse hierarchy (up to 16 levels).
bloom-cook geometry scene.glb scene.bgeo --hierarchy-levels 8

# Opt in to the version 2 packed static-vertex payload.
bloom-cook geometry scene.glb scene.bgeo \
  --hierarchy-levels 8 --vertex-format quantized32
```

Vertex limits must be 3–255. Page size must be a power of two between 4 KiB
and 4 MiB. The default is 64 KiB. A meshlet that cannot fit in one page fails
the cook instead of silently exceeding the residency budget.

Both commands write machine-readable JSON. `geometry` reports source and
payload hashes, eligible triangle/meshlet/page counts, limits, maximum page
size, vertex encoding and measured reconstruction error, and every
compatibility-routed primitive. For a packed cook it also constructs the
equivalent float32 artifact in memory and reports exact payload/root-page byte
reductions. `geometry-inspect` validates the complete artifact before
reporting it.

### Displacement: relief from real geometry (#821)

`--displace <edge>` turns a height map into geometry at cook time. The cooker
tessellates each primitive that has a height source until no edge is longer
than `<edge>` (in the mesh's own units), moves every vertex along its normal by
`(height - midpoint) * scale`, recomputes normals and tangents, and builds the
meshlets and hierarchy from the result. The runtime needs no tessellation
stage: the cluster hierarchy brings the detail in and out per device, and the
shadow stand-in mesh is cut from the displaced hierarchy too.

```shell
# Height from the materials (see below), clusters every 2 cm.
bloom-cook geometry wall.glb wall.bgeo --displace 0.02 --hierarchy-levels 8

# One height map for every primitive, from the command line.
bloom-cook geometry wall.glb wall.bgeo --displace 0.02 --hierarchy-levels 8 \
  --height-map wall_height.png --height-scale 0.03 --height-midpoint 0.5 \
  --height-wrap repeat --height-uv 0
```

glTF has no standard height field, so a material names its own in its extras,
beside `extras.cloth`:

```json
"materials": [{
  "name": "plaster",
  "extras": { "BLOOM_displacement": {
    "heightTexture": { "index": 3, "texCoord": 0 },
    "scale": 0.03,
    "midpoint": 0.5
  } }
}]
```

- `heightTexture.index` is a glTF texture: its image (a file, a buffer view or
  a base64 data URI) and its sampler's wrap modes are used. `texCoord` is 0 or
  1 (default 0). `heightTexture.extensions.KHR_texture_transform` is applied
  as on any glTF texture (offset, rotation, scale, and its `texCoord`, which
  wins over the texture info's).
- `scale` is required: the offset in mesh units for a height of 1 above the
  midpoint (negative carves inward). `midpoint` (default 0.5) is the height
  that leaves the surface where it is.
- The first channel is the height; 16-bit PNGs keep their 16 bits. Sampling is
  bilinear at glTF texel centres with the sampler's repeat, clamp or mirror.
- `--height-map` overrides every material; its `--height-scale` is required,
  and `--height-midpoint` (0.5), `--height-wrap` (repeat) and `--height-uv` (0)
  default as shown. Primitives with no height source are cooked unchanged and
  listed under `displacement.without_height` in the report.

How it stays correct:

- **Seams stay closed.** The displaced primitives of one mesh are displaced
  together. Their vertices are welded by position first: positions closer than
  a millionth of the mesh's size (the larger of its extent and its largest
  coordinate) are one, and their copies are snapped onto one point, so copies
  that an exporter wrote a rounding apart still weld. An edge is split from its
  two positions, so both triangles on it, its copies across a UV or normal
  seam, and its copies in another primitive (another material) on the same
  border, split it at the same midpoint (no T-junctions). Each welded position
  takes one height and one direction: the mean of its copies' offsets (each
  primitive's own map, scale and midpoint; each distinct map and texture
  coordinate counted once) and the normalized sum of their distinct normals
  (the face normals if those cancel). So every copy lands on the same point. A
  cube with a seam on every edge, a UV sphere with a seam and poles, and two
  materials meeting on one edge stay watertight.
- **Borders with undisplaced primitives.** A primitive without a height is
  cooked as it is, so a border it shares with a displaced primitive of the
  same mesh can open. The report warns (`displacement.warnings`, kind
  `open_border`, with the shared position count); give that material a height
  with `scale` 0 to keep it still and the border closed. Borders between two
  different meshes are not welded.
- **Lighting.** Normals are rebuilt with angle-weighted face normals per
  smoothing group: one position and one source normal, so hard edges stay hard
  and UV seams and material borders stay smooth. Tangents are rebuilt from
  TEXCOORD_0 on the displaced surface for every vertex that had one; a vertex
  without one keeps the missing-tangent value.
- **Normal maps.** A normal map baked from the same height would now show the
  relief twice: once in the geometry and once in the shading. Give such a
  material a detail normal map that holds only what is finer than the
  displaced geometry (bake it from the high-pass of the height, or from the
  sculpt against the displaced mesh), or no normal map. The cooker cannot tell
  what a normal map was baked from, so it warns for every displaced material
  that has both a `BLOOM_displacement` height and a normal map
  (`displacement.warnings`, kind `normal_map_with_height`).
- **Bounded memory.** `--displace-max-triangles` (default 8,000,000, over all
  displaced primitives of one cook) is checked before each refinement pass
  allocates, and one decoded height map is held at a time.

The report's `displacement` section lists, per primitive, the map, wrap,
UV set, whether a UV transform applies, scale, midpoint, source and output
triangles, passes and largest offset, and the warnings above.
`geometry-store` takes `--displace` and the height flags. Its build key
covers each height image's content hash and every setting that changes the
result (see `docs/cooked-asset-store.md`), and it displaces only on a cache
miss. The archive keeps the glTF's own source hash, so `attachVirtualGeometry` takes it for the undisplaced model as
before; where virtual geometry is off, the model draws undisplaced. `native/shared/tests/virtual_geometry_displaced_runtime.rs`
(`BLOOM_DISPLACE_COOK=<bloom-cook>`) renders a plain and a displaced plane
through virtual geometry and checks that the ridges show.

`geometry-store` uses the same cooker but writes the immutable artifact under
its complete SHA-256 and atomically maps a logical ID to it. Its recipe key
includes the source closure, hierarchy level count, meshlet/page limits,
vertex format, and explicit recipe version. A valid repeat is a strict
zero-write cache hit. See `docs/cooked-asset-store.md`. Native runtime code can
resolve that index asynchronously and stream validated page ranges from its
immutable chunks without requiring source assets or manifests.

## Versioned payload contract

`.bgeo` version 1 is little-endian and uses these fixed tables:

| Record | Size | Purpose |
|---|---:|---|
| Header | 160 B | Magic/version/endian tag, counts, canonical offsets, source and payload SHA-256, page budget |
| Cluster | 128 B | Mesh/primitive/material identity, page and payload ranges, bounds, normal cone, error and hierarchy links |
| Page | 64 B | Contiguous payload/cluster range for one LOD/residency class, independent SHA-256 |
| Compatibility | 16 B | Mesh/primitive, stable reason code, reason detail |

Cluster payloads contain fixed 72-byte static vertices—position, normal,
tangent, UV0, UV1, and color—followed by three local `u8` indices per
triangle. Clusters do not cross pages. Material boundaries cannot cross
clusters because each glTF primitive is partitioned independently.

Version 2 is an explicit `--vertex-format quantized32` opt-in. It keeps the
same endian-defined tables, hierarchy, page limits, hashes, and local indices,
but uses this fixed 32-byte vertex layout:

| Byte range | Encoding |
|---|---|
| 0–5 | Cluster-AABB-local position, three `UNORM16` components |
| 6–9 | Unit normal, octahedral `SNORM16x2` |
| 10–13 | Unit tangent direction, octahedral `SNORM16x2` |
| 14–21 | UV0 and UV1, four finite IEEE 754 binary16 values |
| 22–25 | Vertex color, `UNORM8x4` |
| 26–27 | Tangent handedness, `SNORM16` |
| 28–29 | Tangent-valid flags |
| 30–31 | Reserved zero padding |

The tangent-valid bit preserves an imported all-zero missing-tangent sentinel;
the decoder does not manufacture a direction that could silently enable
normal mapping. Because tangents are optional in glTF, a source tangent with
any non-finite component is normalized to that missing-tangent sentinel and
the sanitized vertex count is written to the cook report; the ordinary
importer applies the same finite contract. Other values outside the
representable safety contract—non-finite components, UVs outside finite
binary16, colors outside 0–1, invalid directions or handedness—fail the packed
cook. Unknown flags, non-zero padding, non-finite half values, or a malformed sentinel fail strict
inspection.

Packed payloads are not selected automatically. The lossless version 1 path
remains the default and is byte-identical to the previously qualified output.
This allows the future asset policy to enforce measured error limits per
asset; in particular, large tiled UV ranges must be evaluated from the
reported absolute error instead of assuming binary16 is always invisible.

The source hash covers the glTF/GLB bytes and the complete resolved buffer
contents, including external buffers. The payload and every page have separate
SHA-256 hashes. Regenerating the same source and settings is byte-identical.
The hierarchy level count and vertex format are cook settings and must
therefore be captured by the future #136 artifact key alongside the source
hash and meshlet/page limits.

The reader rejects before payload access when it sees:

- unknown magic, format version, or endian tag;
- truncated, overlapping, gapped, non-canonical, or overflowing ranges;
- a file, payload, or page length mismatch;
- a payload or page hash mismatch;
- invalid vertex/index counts, stride, local indices, bounds, cone, hierarchy
  links, NaN/Inf values, or page-budget overflow;
- hierarchy roots without the coarse-root flag, missing or out-of-range parent
  groups, non-reciprocal group ranges, non-increasing levels,
  identity/material crossings, or decreasing accumulated error;
- unknown compatibility reason codes.

Writers run the strict reader on the in-memory result before atomically
installing it. This prevents a writer regression from putting an unchecked
artifact on disk.

## Geometry and compatibility behavior

By default, version 1 builds deterministic leaf meshlets in source triangle
order, exactly as the first milestone did. `--hierarchy-levels` is explicit
opt-in and uses meshoptimizer's deterministic locality-aware leaf builder
before constructing coarse levels. Bounds include object-space AABB/sphere and
a conservative face-normal cone. Double-sided material clusters explicitly
disable backface-cone rejection. A primitive without normals is cooked as the
loader draws it (geometry recipe v5): flat, each triangle with its own three
vertices and its own face normal, and no tangents. Opaque and alpha-masked
triangles are cooked into static clusters. Runtime ownership currently retains
alpha-masked primitives on the ordinary renderer because virtual visibility
does not yet own their exact texture, sampler, and cutoff test.

The cooker also bakes the runtime importer's exact base-color factor into each
vertex color. This includes the same `KHR_materials_pbrSpecularGlossiness`
diffuse-to-metallic/roughness conversion used by model loading. The global
virtual material record intentionally does not apply that factor a second
time, so ordinary and virtual ownership produce the same authored base color.

## Atomic coarse hierarchy

Hierarchy traversal operates on atomic cluster groups. Every child stores the
first cluster and count of its replacement parent group. Every parent sibling
stores the same contiguous child range. A group can therefore simplify into
several ordinary 64-vertex meshlets; a future runtime must select all parents
or all children for that edge. The reader validates both directions before
accepting the archive.

Each level combines up to eight spatially ordered child groups and targets
half their triangle count. Exact complete-vertex welding restores adjacency
without merging normal, tangent, UV, or color discontinuities. The
attribute-aware simplifier weighs normals, tangents, both UV sets, and color,
and locks the complete group's topological border. Independently selected
neighboring groups therefore retain their shared boundary. A replacement that
does not reduce cluster count is rejected and its children become terminal
roots.

When several lower atomic groups are merged at a later hierarchy level, their
contiguous replacement ranges are coalesced before the new edge is encoded.
Every sibling then points at the same complete lower replacement union, and
every grandchild points back at the complete sibling group. A terminal/
refinable boundary or a gap in the lower ranges ends the partition. This keeps
multi-level traversal from following only the first sibling's children and
silently dropping the others.

The simplifier's quadric result orders collapses and nothing else. Since
geometry recipe v4 the error stored on a parent group is measured: the largest
distance from any source (level 0) vertex the group replaces to the group's
simplified triangle surface, and never less than its children's error.

Recipes v2 and v3 took the larger of the simplifier's result and a per-level
positional deviation, and summed that up the levels. Two things were wrong
with it on textured models. The simplifier's result includes the attribute
terms at the weights that order collapses (UV at 10), so it was dominated by
texture coordinates: halving an 11.6 m house whose surface had moved by 3 to
12 cm was recorded as up to 1 m, and its coarsest level as 6.3 m, so the
runtime had no reason to select anything but the leaves at any distance a
player sees it from. And a sum of per-level maxima
grows with every level whether or not the surface moves again. Measured
against the source, that house's levels read 0.03 to 0.12 m, 0.10 to 0.27 m
and 0.30 m. Textures stay in place because attribute seams and group borders
remain locked: rendered with the allowed error raised to 64 pixels the house
loses thin parts first and shows no texture fault
(`docs/evidence/issue-131-measured-source-error-v4.md`).

A level that removes less than a seventh of its triangles is treated as a
stall: its children become roots instead. Locked seams leave the simplifier
little to collapse on a mesh of many UV islands, and the near-copies it then
produced cost payload and traversal depth for nothing (the same house: five
levels of 19,800 down to 16,800 triangles, all with one error).

A flat-lit primitive shares no vertices between its triangles, so to the
simplifier every vertex is a seam of several wedges and nothing collapses: on
recipes v5 and v6 every leaf of such a mesh stayed a root, and the 10M stress
cook kept 15,362 root pages (issue #847). Since recipe v7 a flat-lit group is
simplified on its welded surface (normals and tangents set aside; texture
coordinates and colours still separate vertices), and the result is lit flat
again, triangle by triangle, as the loader lights the source. At the default
64-vertex limit its clusters hold 21 triangles where smooth ones hold up to
124, so its partitions take 24 child groups instead of 8; with 8, the patches
are so small that their locked borders stall the next level.

Collapsing across seams (meshoptimizer's `Permissive`) would take that house
from a floor of about 21,000 triangles to under 700, but a triangle that
spans two UV islands samples unrelated texels: garbage patches were visible
at an allowed error of 4 pixels. It needs a measured texture term before it
can be used, and is not enabled.

An automated hierarchy oracle independently walks every LOD0
descendant, measures it against each parent surface, and verifies both the
stored object-space bound and the projected one-pixel threshold. Parent
AABB/sphere bounds conservatively cover the complete replaced child group;
normal cones remain per rendered parent meshlet. The cook report exposes root
cluster/payload counts by level so an always-resident budget cannot be hidden
by aggregate totals.

Before encoding, hierarchy clusters are deterministically remapped into
coarse-first order while every atomic relation range remains contiguous.
Coarse roots occupy a page prefix, and no page may mix root and streamable
classes. Streamable pages also remain isolated by LOD level so atomic
refinement cannot accidentally couple unrelated levels. Pinned roots may
share a page across levels because every root page has the same lifetime and
residency policy. Geometry recipe v3 makes that distinction explicit; it
avoids wasting a physical slot each time mesh-first root ordering changes LOD.
`geometry` and `geometry-inspect` report the exact root-page count and bytes.
The reader rejects mixed residency classes, mixed streamable levels, or roots
placed after streamable pages, making the always-resident upload a bounded
prefix instead of a heuristic scan.

The cooker integration uses the Rust `meshopt` wrapper and its vendored
meshoptimizer implementation under their permissive MIT/Apache-2.0 terms.

The following content is recorded for the existing compatibility renderer and
does not produce virtualized meshlets:

| glTF content | Compatibility reason |
|---|---|
| Points, lines, strips, or fans | `non-triangle-topology` |
| A mesh referenced by a skinned node | `skinned` |
| A primitive with morph targets | `morph-targets` |
| `alphaMode: BLEND` | `alpha-blend` |
| Active `KHR_materials_transmission` | `transmission` |
| Authored clearcoat, sheen, anisotropy, or iridescence | `layered-pbr` |
| Specular or IOR values other than the defaults, unless `alphaMode: MASK` | `layered-pbr` |

An entirely incompatible asset still produces a valid metadata-only `.bgeo`.
For example, Fox records its skinned primitive and zero pages. This makes the
fallback decision inspectable instead of silently treating unsupported
geometry as static.

## Runtime loading and residency boundary

The `models3d` feature now exposes `bloom_shared::virtual_geometry` as an
explicit opt-in. `VirtualGeometryAsset::from_bytes` validates the full archive
before returning immutable metadata or page slices. The indexed form also
checks the complete file length/hash, format version, payload hash, and source
hash against #136's selected artifact identity. The reader lives in the small
`bloom-geometry-format` crate and is shared by the cooker and runtime, so the
writer cannot validate against a different interpretation than a backend will
load.

Native store assets are resolved by a bounded `VirtualGeometryStoreLoader`
worker. The complete chunk is validated once, but only immutable metadata and
coarse fallback pages remain CPU-resident. GPU feedback later sends exact
non-root page ranges to a separate bounded page worker; each page hash is
rechecked after the read and before any residency mutation. Direct-byte assets
retain the established memory-backed path, and web builds retain no filesystem
worker.

`VirtualGeometryResidency` models a hard GPU page-cache budget. Construction
pins the validated coarse-root page prefix and fails if the roots alone exceed
the budget. Group requests are atomic: every page needed by an atomic cluster
group fits or residency is unchanged. Streamable pages use deterministic LRU
eviction with page index as the tie-break. A missing detail group walks only
validated parent-group links until it finds a completely resident ancestor;
partially resident groups are never rendered. Telemetry reports pinned,
resident, upload, eviction, exact-resolution, fallback, and unresolved counts.

`GpuVirtualGeometryPool` is the corresponding explicit GPU owner. It uses one
fixed-size raw-page storage buffer rather than the compatibility renderer's
growable, expanded `Vertex3D`/`u32` arena. Its configuration fixes the physical
bytes, slot stride, mesh-table records, page-table records, geometry upload
bytes/pages per frame, and evictions per frame before any allocation occurs.
Construction fails against device buffer/binding limits instead of silently
shrinking a requested budget.

Registration allocates a generational `VirtualMeshId`, a contiguous logical
page-table range, and physical slots for every validated coarse-root page.
`VirtualPageId` combines that mesh generation with a local page index, so a
retired page cannot alias a later mesh that reuses the same descriptor slot.
The GPU mesh and page entries carry the complete mesh ID; a zero physical slot
means missing. Retired IDs, page-table ranges, and physical slots are not
reused until a queue-completion callback proves older commands have finished.

Detail requests plan every upload and deterministic global-LRU eviction before
writing anything. A complete atomic cluster group fits both the hard physical
pool and the remaining per-frame upload/eviction limits, or no page mapping is
changed. The physical buffer stores only bytes returned by the fully validated
archive reader. GPU-visible entries expose slot, payload length, ownership,
resident state, and pinned state. Telemetry distinguishes allocated GPU bytes,
resident slot bytes, useful payload bytes, pinned/retiring slots, frame and
lifetime upload/eviction counts, denials, and exact/ancestor fallback results.
It also preserves lifetime peak resident-slot bytes, rather than inferring a
peak from the final frame. Streaming telemetry separately reports the fixed
double-buffered GPU feedback allocation, the configured CPU page-I/O budget,
the current reservation, and its lifetime peak. The renderer capability report
publishes the physical-pool, page/mesh/cluster metadata, useful-payload, and
staging breakdowns so a budget regression cannot hide inside one aggregate.

`GpuVirtualHierarchySelector` consumes fixed 208-byte instance records and
walks each atomic hierarchy group on the GPU. The traversal-hot 128-byte prefix
holds the current model transform, derived normal rows, mesh/instance identity,
and cone-safety flag. The appended render state holds the previous model
transform and current tint. Projected pixel error controls LOD. Frustum and
transform-safe normal-cone tests reject invisible work; non-uniform or sheared
transforms conservatively disable only cone rejection. Refinement requires the
complete child group to be resident. Otherwise the selector keeps the resident
ancestor and writes bounded page requests. Camera cuts and instance motion
consume no prior selection state.

Selection runs breadth-first across dispatches. The first dispatch has one
invocation per instance and root group; a group that refines hands its child
groups to a shared queue for the next level instead of walking them itself,
and the next dispatch has one invocation per queued group. Twelve levels are
queued; the last walks whatever lies below it depth-first on a bounded stack,
which is what every invocation did before the queue existed. The queue lives
behind the traversal counters in their buffer (the layout already uses every
storage binding a stage may have) and holds 65,536 groups a level. A full
level is not a failure: a group that cannot queue all its children walks them
itself. The selection differs from the single-stack walk in one case, and for
the better: a group with more child groups than the 32-entry stack holds
could not refine at all and was drawn in its children's place; queued, each
child is an invocation of its own. The CPU reference models the hand-off and
a parity test covers that case. Before this, one large mesh
was walked by a single invocation: an 80,000-triangle model with one root
group cost 13.9 ms of selection on an M1 Max and 8.2 ms after. What remains
is the size of the groups themselves: the cooker's upper groups hold hundreds
of clusters. Judging such a group no longer reads them all: every simplified
parent group carries one set of bounds and one error, the pool marks a group
whose clusters agree bit for bit when the mesh is registered
(`GPU_VIRTUAL_CLUSTER_UNIFORM_GROUP_BOUNDS`), and traversal then decides from
the first cluster (the same model: 8.2 ms to 3.6 ms). A group that is
selected is still emitted by one invocation, cluster by cluster.

Selected-cluster records address instances by their dense dispatch index, not
the caller's stable instance ID. This keeps vertex pulling exact when stable IDs
are sparse. Page requests retain the stable ID for asynchronous feedback.
Before traversal, material binding must atomically map every archive material
slot—including the glTF default slot—to a nonzero generation-safe renderer
material ID. Production model callers use `bind_model_virtual_materials`, which
verifies the model/archive source closure, derives exact base-PBR records from
the loaded glTF meshes and renderer texture IDs, owns those IDs until rebind or
virtual shutdown, and rejects transmission/layered materials that are not yet
virtual-authoritative. The lower-level `bind_mesh_materials` remains available
for procedural and tooling assets. Duplicate, missing, unused, conflicting, or
zero bindings change no CPU or GPU table. Traversal rejects an unbound mesh
before dispatch, so streamed geometry cannot silently shade through material
zero.

`GpuVirtualDrawEmitter` converts the bounded selected table into compact
16-byte non-indexed indirect commands. `first_instance` addresses the matching
selected-cluster record for vertex pulling. Selection overflow, an invalid
record, or a missing current page publishes a zero draw count for the whole
virtual batch; request overflow remains safe because the complete resident
ancestor batch is still selected. Construction validates command-buffer and
compute-dispatch limits up front.

The shared WGSL page decoder reads local `u8` triangle indices directly from
the fixed physical pool and reconstructs every version 1 Float32 or version 2
quantized vertex lane. A Metal compute oracle reads the real mesh, cluster,
selection, instance, and physical-page buffers. It proves current/previous
world positions, inverse-transpose world normals, tint, and remapped materials
for sparse caller IDs and dense GPU instance addresses. A separate Metal render
oracle consumes the emitted indirect commands and proves the exact
`first_instance` values. An eventual production consumer must still combine
the temporal models with the frame's current and previous view-projection
state, use indirect-count support or provide a separately qualified bounded
fallback, and reproduce every visibility MRT. Unsupported adapters remain on
the compatibility renderer.

`GpuVirtualVisibilityRaster` is the first raw visibility consumer. It pulls
the emitted triangles from the physical page, cluster, render-ready selection,
and instance buffers and writes Bloom's shared `Rg32Uint` target plus depth. Draw
word bit 31 selects the virtual namespace; the lower 31 bits address the
selected record. Compatibility IDs keep bit 31 clear, while `0xffffffff`
remains the unambiguous background sentinel. Primitive word bit 31 continues
to carry front-face orientation independently.

Each unchanged 32-byte selected record carries an absolute cluster-table index,
an absolute physical-page byte base, and packed vertex encoding. The cluster's
formerly reserved payload lane carries its generation-safe owning mesh ID.
Together those fields reject cross-mesh aliases and remove one mesh-table fetch
and one storage binding from every raster and reconstruction invocation.

Construction requires `PRIMITIVE_INDEX`, `INDIRECT_FIRST_INSTANCE`, four
vertex-stage storage buffers, and a draw capacity that fits the namespace.
Adapters with `MULTI_DRAW_INDIRECT_COUNT` use the exact counted stream. Other
qualified adapters use the bounded 22-bin GPU compaction path, whose submitted
vertex amplification is strictly below 2x and whose empty bins carry zero
instances. Alpha-masked clusters are discarded and remain compatibility-owned;
opaque clusters follow the ordinary retained-scene glTF contract: single-sided
materials discard raster back faces and explicitly double-sided materials keep
both. Raster front-facing state already accounts for winding changes caused by
mirrored instance transforms. The face bit is retained for later shading,
while material double-sidedness also controls normal-cone safety and material
response. The 128-byte frame record already carries current and previous
view-projection transforms, although this raster consumes only the current
transform.

The renderer integration remains deliberately explicit:

- zero production render passes, draws, buffers, bindings, allocations, or
  shader branches unless a caller explicitly constructs the GPU pool;
- zero changes to existing immediate-mode or glTF selection and pixels;
- no silent `.bgeo` replacement of an ordinary model;
- loose-file native store I/O is supported; packed/network stores and web fetch
  integration remain future backends.

The opt-in virtual PBR consumer reconstructs perspective-correct current and
previous clip positions, inverse-transpose normals, mirrored tangent
handedness, UVs, vertex tint, remapped material identity, and face state before
calling the authoritative scene material evaluator. Its production pipeline
uses the established four MRTs and fits the renderer's eight fragment-stage
storage-buffer contract. `Renderer::enable_virtual_geometry` is the explicit
attachment point, so ordinary frames still construct and draw none of this
work. Normal callers use `submit_virtual_geometry_current_view`: hierarchy
selection receives the renderer-owned unjittered frustum/projection scale while
visibility and velocity receive the exact current/previous jittered transforms.
The fully explicit view form remains available for offline tools.

Runtime model routing validates the complete glTF source closure against the
archive, preserves source mesh/primitive/placement identity, and rejects an
incomplete or multiply owned partition before submission. A filtered virtual
instance traverses only its source glTF mesh within a shared scene archive.
Cooked compatibility records, plus alpha-masked primitives deferred by the
visibility contract, enter a compact compatibility-only cache and submit
allocation-free through the ordinary renderer. Virtual-eligible vertex/index
payloads are not uploaded to the ordinary static arena. This prevents both a
per-placement instance from duplicating every mesh in a scene archive and the
compatibility bridge from quietly duplicating the complete model on the GPU.
When that compact cache contains skin weights, the bridge consumes the staged
joint palette through the established cached-skinned draw. The arbitrary
full-transform and non-compact subset forms reject weighted content because a
skin palette already owns world placement and drawing the complete source cache
would duplicate virtual-owned primitives. Translucent and live skeletal
compatibility coverage are GPU-qualified on both sides of virtual depth;
`morph-targets` remains an inspectable cooker exclusion for a future ordinary
morph-animation owner and is never reinterpreted as static virtual geometry.

Missing-page feedback uses two fixed MAP_READ buffers and never waits in the
render loop. Each completed traversal copies at most 4,096 request records by
default (clamped to the traversal capacity), rejects out-of-order camera
completions, canonicalizes repeated instances to one mesh/group request, and
retains at most 8,192 pending groups. Newest feedback is serviced first;
generation-stale or malformed requests are discarded. Atomic group uploads
continue to obey the pool's existing per-frame byte, page, and eviction limits,
and budget-blocked groups stay pending while the nearest resident ancestor
remains visible. Advanced callers can override these feedback limits through
`enable_virtual_geometry_with_streaming`; ordinary rendering allocates and
records none of the feedback path.

File-backed requests additionally reserve at most 128 atomic groups and 32 MiB
of CPU payloads by default across in-flight and ready I/O. The render thread
only performs non-blocking channel operations and existing bounded GPU uploads.
Telemetry exposes I/O requests/completions/failures, bytes read, ready/in-flight
groups, and the exact reserved byte count.

An opt-in virtual submission also captures a private 256x256 previous-frame
max-depth pyramid (349,524 texture bytes) after the renderer's current linear
depth build. The next traversal can reject an atomic hierarchy group only when
the union AABB of every in-frustum sibling is proven behind the farthest depth
over its complete screen footprint. Camera cuts, resize, skipped frames, new
instances, near-plane/off-screen bounds, or motion beyond one base-grid cell
fail open. Queries project that group union at both previous and current
transforms, expand by two cells, and include relative and absolute depth bias.
Consequently an uncertain group remains visible instead of risking a hole.
Nine separate R32Float textures avoid Metal's sampled/written mip hazard.
Ordinary frames add no pass or allocation, and virtual-idle frames add no pass.
Asynchronous feedback telemetry exposes the latest visible, frustum-culled,
occlusion-culled, and occlusion-uncertain group counts without synchronizing
the render loop.

The versioned hardware driver now rebuilds this deterministic workload and
requires explicit Metal, Vulkan, or Direct3D 12 selection before capturing its
frame, timing, residency, and I/O bundle. Metal and Vulkan jobs are wired to
the quality runners; discrete/cross-backend results and a Direct3D 12 hardware
runner remain the next #131 qualification milestone. The compatibility
renderer remains responsible for unsupported and not-yet-qualified content
throughout that work.

The default version 1 artifact remains byte-identical to the qualified
leaf-only milestone (`parent` and `first_child` absent, both relation counts
zero, level/error zero). Opt-in hierarchy artifacts populate those formerly
reserved fields without changing the 128-byte cluster record. Opt-in packed
vertices use format version 2 so a version 1 reader can never reinterpret the
32-byte stride as float32. Runtime activation remains explicit opt-in until
store-backed IO, virtual occlusion stress/motion, and platform milestones are
independently qualified.

## Qualification

The quick CI quality contract runs release tests and strict Clippy for
`bloom-cook`. The focused tests cover deterministic partitioning, hierarchy
construction and encoding, atomic reciprocal relations, monotonic
error/bounds, locked outer boundaries, packed reconstruction/error limits,
missing-tangent preservation, non-canonical packed-bit rejection, limits,
normal generation, conservative bounds/cones, real GLB import, metadata-only
compatibility artifacts, repeated output replacement, and the
corruption/range/hash cases above.

The canonical static smoke asset is
`examples/renderer-test/assets/DamagedHelmet.glb`. With default limits it
currently produces 15,452 triangles in 258 meshlets and 20 pages, with a
maximum page of 63,216 bytes under the 65,536-byte budget. Two independent
cooks are byte-identical. The canonical compatibility control is
`examples/test-gltf-watch/assets/Fox.glb`.

With `--hierarchy-levels 8`, the same static asset produces 247 leaf clusters,
385 parent clusters, and 100 level-3 coarse roots. The roots reduce the
triangle set by 70.8% and raw payload by 60.2%; two cooks are byte-identical.
Those roots occupy the first eight pages and require exactly 469,360 resident
payload bytes, only 790 bytes of packing overhead beyond their raw cluster
payload. This is structural hierarchy/page qualification, not yet a measured
runtime residency budget.
The quantized version 2 hierarchy reduces the same payload from 2,937,040 to
1,363,968 bytes (53.56%) and the root-page prefix from 469,360 to 216,544
bytes (53.86%). Its two independent artifacts are byte-identical; maximum
Damaged Helmet reconstruction errors are 0.00001532 object units for position,
0.00342 degrees for normals, and 0.0004883 for UVs. Sponza separately
qualifies non-zero tangents at 0.00361 degrees and exposes its 0.01381
large-range UV error in the cook report.

The hierarchy, page-placement, and packed-payload records are
`docs/evidence/issue-131-atomic-hierarchy-v1.{md,json}` and
`docs/evidence/issue-131-coarse-page-prefix-v1.{md,json}`, and
`docs/evidence/issue-131-quantized-vertices-v2.{md,json}`.
The content-addressed manifest handoff to #136 is recorded in
`docs/evidence/issue-136-geometry-store-v1.{md,json}`; its deterministic
single-table lookup handoff is in
`docs/evidence/issue-136-asset-index-v1.{md,json}`.
Explicit platform/quality variants, ordered fallback, and the Bistro
loose-store qualification are recorded in
`docs/evidence/issue-136-asset-variants-v2.{md,json}`.
The fixed physical GPU pool, stable ID/page-table ABI, bounded frame work, and
Metal readback proof are recorded in
`docs/evidence/issue-131-gpu-page-pool-v1.{md,json}`.
GPU hierarchy selection and independent CPU parity are recorded in
`docs/evidence/issue-131-gpu-hierarchy-traversal-v1.{md,json}`. Raw-page decode,
bounded indirect emission, and executable Metal raster proof are recorded in
`docs/evidence/issue-131-virtual-draw-emission-v1.{md,json}`. Collision-free
visibility namespacing and raw virtual ID/depth rasterization are recorded in
`docs/evidence/issue-131-virtual-visibility-raster-v1.{md,json}`.
Detailed Bistro hierarchy, material, static parity, and camera-return
qualification is recorded in
`docs/evidence/issue-131-bistro-runtime-v1.{md,json}`. The 1,176-placement
scene routes 1,074 placements to virtual geometry and 102 to compatibility.
At 640x360 after 180 streaming warmup frames, virtual output measures 7.1355
mean RGB difference and 0.81425 SSIM against the ordinary path, with 0.00174%
clearly-lit missing geometry. Moving away and returning to the same camera
measures 0.000314 mean RGB difference, 0.999991 SSIM, and no missing geometry.
The 10M-source-triangle fixed-residency and integrated-Metal timing gate is
recorded in `docs/evidence/issue-131-10m-stress-v1.{md,json}`. Its 100
source-filtered placements settle at 955 pages inside a hard 64 MiB pool. Over
120 measured moving-camera frames, GPU mean is 4.7957 ms, GPU p95 is 7.9175
ms, hierarchy selection is 1.7576 ms, and bounded draw emission is 0.1224 ms,
with no missing pages, fallback, overflow, invalid records, or depth-limit
events.
