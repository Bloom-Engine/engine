# Depth of field

Use `setDepthOfField(focusDistance, aperture)` to focus the camera. Distance is
measured along the view axis in world units. A positive aperture enables the
effect. Zero switches it off, including when a physical lens is set.

The default path gathers 16 fixed Poisson samples at output resolution.
Its default radius limit is 0.006 (0.6% of frame height). At larger radii
a small bright object can split into visible copies. Opt into bokeh for
larger discs, defocused foreground coverage and depth aligned with the
reconstructed image.

```ts
import {
  setDepthOfField, setDepthOfFieldRange,
  setDepthOfFieldBokeh, setDepthOfFieldLens,
} from '@bloomengine/engine';

setDepthOfField(10, 0.04);
setDepthOfFieldRange(1, 2, 0.02);
setDepthOfFieldBokeh(true);
```

This keeps 9 through 12 metres sharp. The radius grows from the edges of
that band and stops at 2% of the output height. Both ranges default to zero.
`setDepthOfFieldRange(nearSharp, farSharp, maxBlur)` caps the radius at
0.05. Omitting the last argument or passing zero keeps the previous cap.
`setDepthOfFieldBokeh(false)` restores the default gather.

## Physical lens

```ts
setDepthOfFieldLens(85, 1.4, 24); // 85 mm at f/1.4 on a 24 mm high sensor
setDepthOfFieldLens(85, 0, 24);   // return to the aperture scale
```

Only bokeh uses the lens. With a lens, use one world unit per metre.
`setDepthOfFieldLens(focalMm, fNumber, sensorHeightMm)` converts focal length
`f` and sensor height `h` to metres. For focus distance `F`, surface distance
`z` and f-number `N`, the circle of confusion radius as a fraction of frame
height is

```text
off = max(F - nearSharp - z, z - F - farSharp, 0)
aperture radius = min(maxBlur, aperture * off / max(z, 0.1))
lens radius     = min(maxBlur, f² / (N * (F - f)) * off / z / h)
```

Without a band, `off` is the absolute distance from focus. Changing focus
recomputes the lens scale. A nonpositive f-number, focal length or sensor
height restores the aperture scale. The aperture scale also applies while
the focus distance is at or inside the focal length.

## Rendering and cost

Both paths run after reconstruction and before motion blur. Bokeh reads
the same colour as the unblurred composite, including the composed scene
with TAA off. It preserves the input alpha used for indirect lighting.
When TAA or TSR writes output-size depth, bokeh reads this frame's key.
With MetalFX, spatial upscaling after render-size TAA, or TAA disabled,
it takes the closest of four scene depths at the jitter-corrected UV.
Orthographic cameras convert NDC depth to view distance.

Bokeh packs HDR colour and signed radius into one texture. The prefilter
starts at half resolution and halves the grid again until the maximum
radius fits the aperture kernel. At 1080p with a 2% cap, desktop gathers
on a 480×270 grid. Each tap reads both colour and radius.

| Device class | Maximum radius on the grid | Maximum reads per cell, half grid | Coarser grids |
| --- | --- | --- | --- |
| Desktop and MobileHigh | 8 cells | 96 | 225 |
| MobileMid | 5 cells | 69 | 97 |
| MobileLow | Original gather, logs once per renderer | 16 at full resolution | |

Every cell in the disc counts once, including the centre. Up to a radius of
4 cells (8 pixels), and on the coarser grids, the gather reads them one by one.
That would be 225 reads for each cell of the half grid at its largest radius.
Past 4 cells it reads only the 6×6 cells in the middle one by one, and 2×2
blocks outside them. A small pass makes the blocks first. A block keeps the
colour and radius of one layer, and which of its four cells belong to that
layer or where in it a small light is. So outlines keep their coverage, and a
small disc goes along with its light to a quarter of a pixel.

| Radius on the half grid, in cells | 4 | 5 | 6.5 | 7.95 |
| --- | --- | --- | --- | --- |
| Cells in the disc | 69 | 97 | 145 | 221 |
| Reads | 69 | 60 | 76 | 92 |

Fewer reads spread over the disc, in a fixed pattern or one turned for each
pixel, are no substitute: nothing filters the picture after this pass, and
a small light's disc falls apart into dots.

`BLOOM_PERF_OFF=bokeh_taps` reads every cell at any radius. To measure the
difference in a game, let the two alternate (see [debug-views.md](debug-views.md)):

```sh
BLOOM_GPU_TIME=1 BLOOM_PERF_AB=bokeh_taps BLOOM_PERF_AB_PASS=dof_gather ./game
```

The `dof_gather` row includes the pass that makes the blocks. It changes only
where the cap is over 8 and at most 16 pixels of the output height.

Each source contributes evenly across its own circle, with partial weight
at the rim. One pass accumulates far colour and premultiplied foreground
coverage. The full-resolution composite interpolates both layers and uses
the original depth to keep focused pixels sharp. There is no separate tile
or postfilter pass. Intermediate targets shrink to 1×1 when unused.

The cap determines the grid for the whole frame. Increasing it can reduce
detail on smaller discs, and animating it across a grid change can cause
a visible step. For a focus pull, vary the focus distance at a fixed cap.

MASK cutouts write depth where they survive the alpha test. Blended hair
writes no depth, so its focus follows the surface behind it. As a screen-space
effect, bokeh cannot recover geometry hidden behind a foreground object.

To reproduce the comparisons and timings, run these from `native/shared`
on a machine with a GPU. Timing requires timestamp queries.

```sh
cargo test --release --lib renderer::bokeh::tests::comparison_pngs -- --ignored
cargo test --release --lib renderer::bokeh::tests::timing -- --ignored --nocapture
```

The six PNGs go to `target/dof-bokeh/` at the repository root.
The timing test prints per-pass, total DoF and whole-frame GPU medians
and quartiles. It alternates the original gather, bokeh and DoF off.
At 1080p it also measures a scene with two thirds of the frame in focus.
