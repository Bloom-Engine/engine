# Debug views

Where to look when a picture is wrong and the lit result does not say why.

| View | Switch | What it shows |
| --- | --- | --- |
| Local-light shadows | `setDebugView` / `BLOOM_DEBUG_VIEW` (below) | the lamps' shadow terms alone, or the cube face of one lamp |
| Virtual shadow pages | `BLOOM_QUALITY_INTERMEDIATES` with `BLOOM_VSM=1` | page maps, physical pool, legend and cost report: [evidence/issue-132-debug-views-v1.md](evidence/issue-132-debug-views-v1.md), checked by `tools/quality/vsm_debug_views.py` |
| Path tracer | `BLOOM_PT_DEBUG=<n>` (`Renderer::set_path_tracing_debug_view`) | the path tracer's own channels: [pt/PT-1-progressive-megakernel.md](pt/PT-1-progressive-megakernel.md) |
| Cost of a custom material | `BLOOM_MATERIAL_COST=1` with `BLOOM_GPU_TIME=1` ([below](#what-a-custom-material-costs)) | a table on stderr: GPU time saved by leaving out each custom material |
| Cost of a cached model or a glTF material | `BLOOM_MATERIAL_COST=<tags>` with `BLOOM_GPU_TIME=1` ([below](#what-a-cached-model-costs)) | the same table for the models drawn with `drawModel`, skinned ones too |
| Cost of a pass or an optimisation | `BLOOM_PERF_AB=<tags>` with `BLOOM_GPU_TIME=1` ([below](#the-time-of-one-pass)) | a line on stderr for every 320 frames: GPU time of the frame and of one pass, on and off in turn |
| Content hashes of textures | `BLOOM_CHECK_TEXTURE_HASHES=1` ([below](#a-texture-that-stays-the-old-one)) | a line in the log: an image that changed while its `bloomContentHash` did not |
| Intermediates | `captureDebugIntermediates(dir)` | HDR, depth, shadow and TAA buffers of one frame as files |

## Local-light shadows (issue #874)

The shadow term of the point lights that cast shadows (`addPointLightWithShadow`,
`docs/tickets.md` § local-light shadows), drawn in place of the finished picture. A lamp's
shadow can then be told apart from ambient occlusion, the contact term, the sun's shadow and
the lamp's own falloff, none of which is in it.

```ts
import { setDebugView, DEBUG_VIEW_LOCAL_SHADOWS, DEBUG_VIEW_LOCAL_SHADOW_FACES, DEBUG_VIEW_OFF } from '@bloomengine/engine';

setDebugView(DEBUG_VIEW_LOCAL_SHADOWS);        // all lamps
setDebugView(DEBUG_VIEW_LOCAL_SHADOWS, 1);     // the second lamp only
setDebugView(DEBUG_VIEW_LOCAL_SHADOW_FACES, 0); // the first lamp's cube faces
setDebugView(DEBUG_VIEW_OFF);                  // the picture again
```

or, from the start of a run, with no change to the game:

```sh
BLOOM_DEBUG_VIEW=local_shadows ./game          # all lamps
BLOOM_DEBUG_VIEW=local_shadows:1 ./game        # one lamp
BLOOM_DEBUG_VIEW=local_shadow_faces:0 ./game   # one lamp's cube faces
```

`setDebugView` overrides the variable while the game runs. The Rust side is
`Renderer::set_debug_view(mode, index)` (`native/shared/src/renderer/debug_view.rs`).

**Which lamp.** An index counts the lights asked for a shadow in a frame, from 0, in the order
the game asks (`addPointLightWithShadow` calls, not all point lights). When the view or what it
resolves to changes, one line on stderr names the lamp: its index among the frame's point
lights, its place, and the cube slots read, for example
`bloom: debug view local_shadows lamp 1, point light 1 at (2.50, 1.50, 0.00): 1 cube(s) [1], 2 lamp(s) asked for a shadow`.
An index past the last lamp says `no such lamp`.

**What the pixels mean.**

- `local_shadows`: grey, the stored byte is the term times 255 (the view undoes the target's
  sRGB encoding), so 255 is lit and 0 is fully shadowed. With all lamps it is the product of
  every lamp's term (each cube once: lamps at one place share one), so a pixel is dark where any
  lamp is held back. A lamp without a cube this frame (more lamps than `setLocalLightShadows`
  allows, out of view, or not yet drawn) and any place past a lamp's range read 255. The term
  includes the new-light fade-in.
- `local_shadow_faces`: the face of the lamp's cube each pixel falls in, black past its range or
  without a cube, with a legend of six swatches (24 px, top left) in face order:

  | Face | Colour | RGB |
  | --- | --- | --- |
  | +X | red | 255, 25, 25 |
  | -X | cyan | 0, 229, 229 |
  | +Y | green | 25, 255, 25 |
  | -Y | magenta | 229, 0, 229 |
  | +Z | blue | 25, 77, 255 |
  | -Z | yellow | 255, 229, 0 |

- Where there is no surface (the sky) both views draw dark blue (20, 26, 82).

**How it is drawn.** One full-screen pass after the final composite and the game's post-passes,
before the 2D overlay (UI stays on top). It puts each pixel back into the world from the depth
buffer and runs the lit passes' own lookup (`local_light_shadow_slot` in
`shaders/local_shadows/material_helper.wgsl`) on this frame's maps. The normal for the
receiver bias comes from the depth's slope, there being no normal buffer, so at a silhouette or
on a normal-mapped surface the term can differ from the lit pass's by the bias's width.
Screenshots (`takeScreenshot`), `captureFrameToPng` and quality captures (`--quality-run`) read
the output after this pass and hold the view.

**Cost.** Off (the default), no pass runs and nothing is allocated: one test of a flag per
frame. The pipeline is built the first time the view is drawn.

**Where it is absent.** Wherever local-light shadows are absent (they need
`local_light_shadows::supported()`: desktop, the high capability tier, and not
`BLOOM_LOCAL_LIGHT_SHADOWS=0`; so not on mobile, TV or web), `setDebugView` returns false for
these modes and changes nothing, and `BLOOM_DEBUG_VIEW` draws nothing.

**Test.** `native/shared/tests/local_shadow_debug_view.rs`: two lamps either side of a box,
seen from above. All lamps shows both shadows, each lamp alone only its own, the faces view
covers the scene with the legend's six colours (a shelf over the first lamp gives it a +Y
face), and with the view off the picture is what it was. `BLOOM_KEEP_DEBUG_VIEW=<dir>` keeps
the frames.

## What a custom material costs

A pass's timer cannot tell the materials of the pass apart. These switches leave a material's
draws out instead, and compare the GPU time of the frames with and without them.

```sh
BLOOM_GPU_TIME=1 BLOOM_MATERIAL_COST=1 ./game                  # all materials, a table a round
BLOOM_GPU_TIME=1 BLOOM_MATERIAL_COST=grass,3 ./game            # these two only: a short round
BLOOM_GPU_TIME=1 BLOOM_PERF_AB=skip:material:grass ./game      # one material, on and off in turn
BLOOM_SKIP=material:3,material:#1f3a9c02 ./game                # left out for the whole run
```

**Names.** After `material:` comes the material's handle, the name of the file it was compiled from
(`compile_material_from_file`; its extensions may be left off), or `#` and the hash of its source. With
any of these switches on, a line on stderr names each material the first time it draws: handle,
bucket, file, hash and the first line of comment in its source. Handles follow the order of
compilation; the hash stays the same until the source changes. Materials compiled from the same
source share it, and a tag with that hash leaves them all out, as a file's name does for all
compiled from that file. A handle means one material, and the round of `BLOOM_MATERIAL_COST` takes
one handle at a time. After a hot reload a material keeps its handle and file, has the hash of the
edited source, and is named again.

**`BLOOM_MATERIAL_COST=1`.** After the warm-up of `BLOOM_PERF_AB` (240 frames, or
`BLOOM_PERF_AB_FROM=<frame>`: set it past the end of loading), each custom material that drew
something is left out in windows of 40 frames in the order on, off, off, on, twice: 320 frames a
material. The first entry of a round is a control that leaves nothing out; what it "saves" is the
noise. At the end of the round one table is printed, the dearest material first, and the next
round begins with the materials that drew something during this one. Keep the scene still.

**`BLOOM_MATERIAL_COST=<name>,<name>`.** The same with only the materials named: the control and
two materials take 960 frames. The names are those above, with or without `material:`. A name that
stands for several materials gives each of them a line. `1` means all materials; the material with
the handle 1 alone is `material:1`. A name that no material has which drew something in the warm-up
gets a line in the log; if one draws later, it joins the next round.

**A name that matches nothing** is repeated after every table and every result line of
`BLOOM_PERF_AB`, on one line of its own, custom materials and models alike. Search the log for
`NOT MEASURED`:

```
bloom material-cost: NOT MEASURED, no such name has drawn: model:sheepe (did you mean model:sheep?), material:water
```

A name is suggested only where one of the two holds the other and they are nearly as long. Once
something of that name has drawn, it is no longer listed. Where no table and no result line will
come (`BLOOM_SKIP` on its own, or no `BLOOM_GPU_TIME=1`), the line is repeated every 320 frames
after the warm-up.

| Column | Meaning |
| --- | --- |
| `draws`, `instances`, `triangles` | asked for by the game, the most in one frame, before culling |
| `mean` | GPU ms saved by leaving the material out |
| `least`, `greatest` | the same for single pairs of neighbouring windows |
| `pass`, and `least`, `greatest` after it | the same three in the time of one pass ([below](#the-time-of-one-pass)); the first line names the pass |

A saving no larger than the control's, or whose least and greatest differ in sign, is noise. The
switch does nothing without `BLOOM_GPU_TIME=1`, or beside `BLOOM_PERF_AB`, and says so. In the line
that `BLOOM_PERF_AB` prints, "saving" is off minus on: there a material that costs time shows a
negative one.

### The time of one pass

The time of a whole frame can stray by 1 to 3 ms from window to window. A difference of some tenths
of a millisecond in one pass is lost in that. So both tools give the GPU time of one pass beside the
frame's:

```sh
BLOOM_GPU_TIME=1 BLOOM_PERF_AB=skip:material:grass ./game                             # main_hdr_pass
BLOOM_GPU_TIME=1 BLOOM_PERF_AB=skip:ssr_march BLOOM_PERF_AB_PASS=ssr_pass ./game      # another pass
BLOOM_GPU_TIME=1 BLOOM_PERF_AB=skip:material:grass BLOOM_PERF_AB_PASS=none ./game     # the frame alone
```

The line of `BLOOM_PERF_AB` then ends with

```
; pass main_hdr_pass on 4.000 ms, off 3.700 ms, saving -0.300 ms (128 + 128 frames), by pair -0.310 to -0.290 ms
```

(the numbers are an example) and the table of `BLOOM_MATERIAL_COST` has three more columns. The rows
stay in the order of the frame's saving.

- **Which pass.** `BLOOM_PERF_AB_PASS` takes a name of the profiler's rows. Without it, it is
  `main_hdr_pass`, the main colour pass. A material that draws in another pass saves nothing there:
  for a translucent one take `translucent_pass`, for one in a pass of its own `material_pass`. In
  windows that leave the whole pass out its time is 0.
- **What is timed.** The number is the one in the profiler's row: the time from the end of the pass
  before to the end of this one. On a GPU that draws in tiles, passes overlap, so all passes write
  their two timestamps, not only this one. This does not switch the profiler on, so passes that
  it would split stay together. A pass without a timer (the merged Hi-Z chain) can count as part of the next
  one, on and off alike.
- **Which frame.** The time comes back after the frame. It is counted in the window in which its
  frame was drawn. The engine waits for it after the frame's own time was taken.
- **When there is none.** If the device or backend cannot time passes, or no pass has the name, or a
  frame has more than 96 timed passes, the log says so once and the output is the frame's alone. In
  split screen, where several views are drawn in a frame, there is none either.

**What the numbers are not.** They are lower bounds: what lies behind a material left out is
uncovered and shaded instead. They do not add up to the frame. And the CPU waits for the GPU in
every frame, so the frame time is no frame rate.

**What is left out.** The draws in the colour passes: the main view, the translucent pass, the
planar reflections and the platform upscaler's reactive mask. Still there:

- its shadows, in every shadow map it casts into;
- the GPU culling of its instances, and the imposters that stand in for distant ones;
- the pass itself, the scene snapshot a scene-reading material asks for, and the planar reflection
  it shows.

The depth prepass and the ray scene never hold custom materials, so nothing changes there. The
effects that read depth afterwards see the hole.

**Cost.** With none of the variables set: one cached check a frame, and one test of an empty list
for each dispatch. No pass is timed. Code: `native/shared/src/renderer/material_cost.rs`, over the
windows of `perf_ab.rs`; the pass times come from `native/shared/src/profiler.rs`.

## What a cached model costs

The same three variables can leave out cached models: those drawn with `drawModel` and its relatives,
skinned or not. They are named by the file they were loaded from, or by a glTF material.

```sh
BLOOM_GPU_TIME=1 BLOOM_MATERIAL_COST='model:*' ./game                        # each model in its turn
BLOOM_GPU_TIME=1 BLOOM_MATERIAL_COST='model_material:figure/*' ./game        # each material of one model
BLOOM_GPU_TIME=1 BLOOM_PERF_AB=skip:model_material:cloth ./game              # one material, on and off in turn
BLOOM_SKIP=model:figure,model_material:crate/wood ./game                     # left out for the whole run
```

| Tag | What it leaves out |
| --- | --- |
| `model:<file>` | the model loaded from this file, with all its materials |
| `model_material:<name>` | the glTF material of this name, in every model that has it |
| `model_material:<file>/<name>` | the same in one model |

`<file>` is the file's name without its folders; any number of extensions may be left off its end:
`sheep`, `sheep.astc` and `sheep.astc.glb` all mean `sheep.astc.glb`, and none means `sheep_b.astc.glb`. `*` stands for every
file or every name: put the tag in quotes then, so that the shell leaves it alone. With any of these
tags set, a line on stderr names each material of each model the first time it draws:

```
bloom model_material #5be0c1d2: figure.glb/cloth, opaque, skinned, of model #91a04c37
```

`#` and the number work as a name too, `model:#91a04c37` or `model_material:#5be0c1d2`. Use them for a
name with a comma in it, and for a model without a file or a material without a name. Two files of
the same name in different folders count as one model, and so do all copies of a model. A tag that
means nothing that has drawn by the end of the warm-up gets a line in the log, and is
[repeated beside the results](#what-a-custom-material-costs).

**Example: which material of this figure costs what.** Stand still with the figure near the camera,
after loading has ended, and run

```sh
BLOOM_GPU_TIME=1 BLOOM_PERF_AB_FROM=2000 BLOOM_MATERIAL_COST='model:figure,model_material:figure/*' ./game
```

The round has the control, the whole figure, and each of its materials: a table after 320 frames for each
of them. Read the column `pass`, the time in the main colour pass. The materials do not add up to
the figure. Blended hair is drawn in another pass: for it, run again with
`BLOOM_PERF_AB_PASS=translucent_pass`.

`BLOOM_MATERIAL_COST` takes both kinds of names in one list, `grass,model:figure`. `1` still means all
custom materials, and no model. For everything in one round, name the custom ones beside `model:*`.

**What is left out.** The draws in the colour passes:

- the main pass: plain, skinned, layered, skin and fabric materials, cut-outs, and the GPU-driven batches;
- the translucent pass: blended materials (sorted or weighted) and refractive ones;
- the planar reflections, the platform upscaler's reactive mask, and the metadata that reflections read
  for iridescence.

Still there are the depth prepass, all shadow maps, the light map of hair strands, the ray scene, and
the work on the pose: skinning data, morph targets, detail levels.

**The difference from a custom material.** Custom materials are never in the depth prepass, so behind
one left out the background is shaded. A cached model's depth stays: where the prepass drew it there is
a hole, and nothing behind it is shaded. So its number is nearer to its own cost. This does not hold
for blended and refractive materials, for cloth in the middle of a dissolve, and on Android and the web,
which have no depth prepass: there the background is shaded, as with a custom material.

**What else changes.** In the off windows a model of the GPU-driven batches is taken out of them, and
its depth is drawn by a draw of its own. With the visibility buffer on, it is not in that either. If a
figure's skin is left out, the pass that spreads the skin's light has less to do or does not run; that shows in the frame's
time, not in the main pass.

**What the tags do not reach.** Scene nodes (`attachModelToNode`), models drawn as virtual geometry,
imposters, and a model drawn with a custom material: that is the custom material's cost.

**Cost.** With none of these tags set no file name is kept and nothing is looked up: a frame pays one check,
and a loop over the cached models one test of an empty option for each draw. Code:
`native/shared/src/renderer/model_cost.rs`; the round is that of `material_cost.rs`.

## A texture that stays the old one

Models share a texture when their images carry the same `extras.bloomContentHash`, which
`bloom-cook glb-compress` writes. The engine does not check the hash against the image. If a tool
changes the image and leaves the hash, the picture loaded first is shown for both.

```sh
BLOOM_CHECK_TEXTURE_HASHES=1 ./game
```

compares the encoded bytes of each image that has a hash (their length and an FNV-1a hash, the
bytes are not kept) with those first seen under it, and logs one line for each hash that stands
for different images, naming both files. The picture stays as it is. The cure is to run the cook
tool again on the changed model.

Checked are the images inside a model's file, and with `loadModelAsync` the image files beside it
too. Not checked are images written into the model as a `data:` URI and, with `loadModelAsync`,
those in a buffer of their own beside the file (`.bin`). Images that feed an alpha mask and models
loaded with `stageModel` are never shared, so not checked. The tiles of a streamed world do share by
hash and are not checked. A model the engine takes from its source cache is not read again, so not
checked again either.

It works in release builds. Unset, it costs one cached check an image. Set, every image with a
hash is read and hashed in full, so loading takes longer. Code:
`native/shared/src/renderer/shared_textures.rs`.
