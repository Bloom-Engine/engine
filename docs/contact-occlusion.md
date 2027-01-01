# Contact occlusion

The dark line where a thing touches the ground, or nearly does: under feet, hems, jars and stones.
It darkens sky and ambient light only, within 15 cm unless set otherwise. It adds to the screen-space
ambient occlusion (`setSsaoEnabled`), which stays as it is: that one is a soft wash over
decimetres, whose steps and blur are wider than a contact.

```ts
import {
  setContactOcclusion, setContactOcclusionRadius,
  setContactOcclusionDownscale, setAmbientOcclusionInLight,
} from '@bloomengine/engine/core';

setContactOcclusion(0.8);          // on; 0, the default, is off
setAmbientOcclusionInLight(0.0);   // sunshine; 0.7 when overcast, at dusk and at night
```

| Call | Default | Meaning |
| --- | --- | --- |
| `setContactOcclusion(strength)` | 0, off | Exponent on the near visibility, 0 to 1. Start with 0.8 beside the screen-space ambient occlusion as it is today; 0.5 to 0.6 in rooms lit by lamps, whose light counts as ambient in the sun's shade |
| `setContactOcclusionRadius(metres)` | 0.15 | Reach, 0.03 to 0.5. At most 64 render pixels |
| `setContactOcclusionDownscale(divisor)` | 0 | 1: render size, 2: half. 0: render size up to 1.5 million render pixels, half above |
| `setAmbientOcclusionInLight(share)` | 0 | How much of the ambient occlusion also applies where the sun's shadow map says lit. Today it reaches the contact term only; the wide occlusion keeps its own weight. The engine does not know that the sun is gone: drive this from the weather and the hour |

Each call returns whether the platform applies it. On watchOS, which has no such pass, all four
return `false` and nothing changes.

No quality preset switches it on. Off, no pass runs, its targets are 1x1, and the picture is the one
without it, byte for byte.

**How.** Four short rays a pixel, four steps each, through the scene's depth; a 3x3 blur that stops
at edges; then the scene compose multiplies the surface's light by
`mix(1, near ^ strength, max(indirect share, in-light share))`, before haze and fog and before TAA.
`near ^ strength` never goes below 0.25, so that folds and the gaps between fingers, which the wide
occlusion darkens already, do not turn black. Reflections and bloom are not darkened. It has no history of its own. TAA or the
platform's upscaler takes out the noise, which repeats every eight frames; without either it stands
still and can show, so use it with one of them. TAA can hold on to a thin dark line for some frames
after a foot has moved on, as it does with a line of the same width drawn by a material. It fades out between 10 and 14 m.

**What it cannot do.** It knows only what the picture shows.

- A gap that is seen stays a gap: under a hem 7 cm up it puts a soft shade, no line. Lay the cloth
  down, or give it a dark inner side.
- What hides behind a leg or inside a robe, or lies outside the picture, darkens nothing.
- Far figures at a low render scale: at 10 m and scale 0.34 a contact line is under two pixels wide.
- How thick things are is a guess (5 cm and more with distance). Dense grass can come out darker.
- Orthographic cameras and the path tracer, which has the real thing, do not use it.
- On Android the scene writes no indirect share, so only the in-light share applies there.

A game that lays dark patches under its figures should make them weaker or drop them with this on,
or the ground goes dark twice.

**Look at it.** `BLOOM_DEBUG_VIEW=contact_occlusion`, or `setDebugView(DEBUG_VIEW_CONTACT_OCCLUSION)`:
the near visibility in grey, before the strength. White while it is off.

**Measure it.** The game must have switched it on. Then

```sh
BLOOM_GPU_TIME=1 BLOOM_PERF_AB=contact_occlusion BLOOM_PERF_AB_PASS=contact_occlusion_trace ./game
```

prints the GPU time of the frame and of the trace with and without it, in turn
([debug-views.md](debug-views.md#the-time-of-one-pass)). `BLOOM_PERF_AB_PASS=contact_occlusion_blur`
gives the blur. `BLOOM_SKIP=contact_occlusion` leaves it out for a whole run.

Code: `native/shared/src/renderer/contact_occlusion_pass.rs` and `shaders/contact_occlusion.rs`. Tests:
`contact_occlusion_tests.rs`, against rays traced on the CPU; `BLOOM_KEEP_CONTACT=<directory>` keeps a
sheet of pictures.
