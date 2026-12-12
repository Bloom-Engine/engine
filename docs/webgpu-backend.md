# Bloom's WebGPU backend for the browser

Issue 288. Status: **the JavaScript half exists and is checked by itself; the Rust half is not
written.** `native/shared/src/gpu/webgpu/js/bloom_gpu.js` holds the table of the browser's objects and
the imports; `js/smoke` draws an indexed, blended triangle with a depth target through it from wasm and
reads the picture back (`python3 native/shared/src/gpu/webgpu/js/smoke/run.py`). This file holds the
decisions taken and the measurements they rest on, and is updated as the backend lands. The backend will live in `native/shared/src/gpu/webgpu/`
behind the feature `webgpu-backend`; until it passes its gate the browser build uses wgpu's WebGPU.

## Scope

- WebGPU only. No WebGL 2 fallback: a browser without WebGPU gets a "not supported" page.
- The backend names no `wgpu` or `wgpu-types` item. It is written against the names in `crate::gpu`,
  which are becoming Bloom's own types.
- What it should remove from the web build: about 1.28 MB of the 6.0 MB of code in an 8.77 MB wasm
  (wgpu's stack 931 KB, and the 353 KB of naga that only wgpu needs). About 880 KB of naga stays while
  GLSL render targets are translated at run time.

## The gate

The same as for every backend of Bloom's own: identical pictures and no added cost against wgpu, here
wgpu's WebGPU in the same browser.

- **Pictures:** the golden suite in headless Chrome, `tools/web_goldens.py`, frame against frame, with
  a second wgpu run as the set of frames that vary by themselves. On wgpu today: 100 tests, 75 pass,
  1,402 frames in about a minute; two runs differ in 1 frame. The suite is Chrome-only by design (it
  needs JavaScript Promise Integration, which Safari lacks); Safari and phones have the smoke check.
- **Cost per frame:** crossings from wasm to JavaScript and CPU time to record a frame. Baseline on
  wgpu, the smoke check's 3D scene: 597 crossings a frame, of which 334 only build descriptors field by
  field (`tools/webgpu-boundary/README.md`).
- **Cold start:** the first 3D frames compile the pipelines. On the CI runner's Chrome the smoke
  check's first 3D step (12 frames) takes 7.46 s on wgpu, against 0.31 s on a Mac with a warm GPU
  process. The backend must not be above wgpu there.
- **Size:** the wasm file, raw and compressed, against the numbers above.

## Decisions

1. **The boundary is call by call.** One import per command, written by hand: a table of handles in
   JavaScript, descriptors assembled there from scalars. No buffer of commands played by JavaScript: in
   Chrome it is equal on frames of many passes and 11 to 13 % slower on frames of many draws. Provisional
   until Safari and a phone are measured; the recorder is kept apart from the calls so that a player
   could be added without touching the code above it. Measurement: `tools/webgpu-boundary`.
2. **No wasm-bindgen in the backend.** Its imports are plain `extern "C"` functions of a module
   `bloom_gpu`, given by one JavaScript file. Generated bindings build every descriptor across the
   boundary, one call per field, which costs 8 to 17 % of a frame's recording.
3. **No timestamps offered** until two reads in the renderer are asynchronous. The morph pass's timing
   (`morph_pass.rs`) and the GPU profiler's `frame_end` (`profiler.rs`) map a buffer, poll and read at
   once. In a browser a poll cannot wait, so the read would hit an unmapped buffer. Neither can be
   reached today, because `native/web` requests no `TIMESTAMP_QUERY`; they would panic the day it does.
   The third such read, `flush_sdf_cache_writes`, is compiled for wasm32 but its only call is not.

## Known differences of the browser build (on wgpu today, not caused by the backend)

- The lit volumetric fog is off: `renderer/volumetric_fog.rs` enables it on desktop only. Its golden
  test therefore fails in a browser.
- 22 golden tests need a file (a golden image, a fixture, a temporary folder), which a page does not
  have. Most write their frames before they fail.
