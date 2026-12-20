# Debug views

Where to look when a picture is wrong and the lit result does not say why.

| View | Switch | What it shows |
| --- | --- | --- |
| Local-light shadows | `setDebugView` / `BLOOM_DEBUG_VIEW` (below) | the lamps' shadow terms alone, or the cube face of one lamp |
| Virtual shadow pages | `BLOOM_QUALITY_INTERMEDIATES` with `BLOOM_VSM=1` | page maps, physical pool, legend and cost report: [evidence/issue-132-debug-views-v1.md](evidence/issue-132-debug-views-v1.md), checked by `tools/quality/vsm_debug_views.py` |
| Path tracer | `BLOOM_PT_DEBUG=<n>` (`Renderer::set_path_tracing_debug_view`) | the path tracer's own channels: [pt/PT-1-progressive-megakernel.md](pt/PT-1-progressive-megakernel.md) |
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
