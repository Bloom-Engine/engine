# Bloom's WebGPU backend for the browser

Issue 288. Status: **the web's default backend** (`native/shared/build.rs`, `default_backend`, for
wasm32 with the `web` feature). It lives in `native/shared/src/gpu/webgpu/`; the feature
`webgpu-backend` names it, and `wgpu-backend` gives wgpu's WebGPU instead, the reference CI keeps
compiling. A browser without WebGPU gets a page that says so (`bloom_glue.js`, `notSupported`): there is
no WebGL fallback.

**No debt to wgpu.** The shared names of `crate::gpu` (formats, descriptors, features, limits) are
Bloom's own since the vocabulary slices (pull requests 303 to 306), and `borrowed.rs`, the one file that
took them from wgpu, is gone. No file of the backend names wgpu; `tools/gpu_facade.py --check` fails
if one does. wgpu is still a dependency of the crate, for the reference backend.

The default (pull request 370) followed the browser goldens and smoke in Chrome in CI, and Safari and Firefox
by hand; the evidence is the web's row in `gpu-interface.md`.

**Errors.** The page keeps what the device reports in a queue of at most 64 (`bloom_gpu.js`): an error nobody
caught, what an error scope caught ("error scope: ..."), and a pipeline that failed to compile, as
"pipeline <label>: <message>" (each pipeline is made inside a validation scope of the page's own, and carries its
label there). Each kept error is also written to the console at once. At the end of a frame `gpu::frame_ended`
hands the queue to the handler given to `Device::on_uncaptured_error`; a frame without errors costs one call into
the page. Errors beyond 64 are counted and the count is said with the next one kept. Not built yet: the renderer
acting on a failed pipeline (skipping its draws). Not run yet: any of this in a browser.

- `js/bloom_gpu.js`: the table of the browser's objects and the imports, one call per command,
  descriptors assembled there from words. `js/smoke` checks it by itself from a wasm module without the
  engine (`python3 native/shared/src/gpu/webgpu/js/smoke/run.py`).
- `native/`: the backend's types. Objects are handles into that table. The page makes the browser's
  device before the engine starts and gives it to `createBloomGpu`.
- As run (Chrome 158 headless, Apple GPU): `tools/web_goldens.py build own --features webgpu-backend`,
  then `run`. 100 tests: 75 pass and 25 fail, the same list as on wgpu in the browser (22 need a file,
  3 are not for a browser); 1,402 frames, 1,401 identical to wgpu's, the other one differs between two
  runs of either backend alone; no validation error from the browser.
- `native/web` builds with the feature (`wasm-pack build ... -- --features webgpu-backend`, then
  `native/web/use_bloom_gpu.py pkg`, which `build.sh` runs); `bloom_glue.js` asks for the device before the
  engine starts. `tools/ci/web_smoke.py` passes on that package, canvas included.
- Cost of a frame, `tools/web_cost.py`: the smoke check's 3D scene on a requestAnimationFrame loop, 300
  frames, nothing read back, Chrome 158 headless on an Apple M1 Max, same commit for both. Calls from
  wasm into JavaScript: 236 a frame against wgpu's 597. CPU from `bloom_begin_drawing` to the return of
  `bloom_end_drawing`, median of a run, seven runs each taken in turn: 0.375 to 0.41 ms against 0.46 to
  0.495 ms. On the golden scenes: 119 calls a steady frame against 562, and never more than wgpu in any test.
- A canvas resize (larger at twice the pixel ratio, then smaller) and a destroyed device, on the smoke
  page: the same on both backends. Frames go on drawing, no validation error, no exception; the resized
  pictures differ in 28 of 180,000 values, by 1.
- `native/web/build.sh` with `BLOOM_WEB_FEATURES=webgpu-backend` builds and splices a game for the
  backend. No example game runs in a browser today on either backend: `examples/pbr-spheres` starts the
  engine and then stops in Perry's runtime ("Invalid array length"), and pong and five others do not
  compile (`bloom/core` exports no `Color`).
- With goldens and fixtures read from the runner (`tests/golden_render/files.rs`) and the renderer's
  captures kept in memory (`src/capture_files.rs`, which is `std::fs` on every other build): 97 of 100
  pass on both backends; 1,660 frames, 1,659 identical, the same one unstable. The three left are not
  for a browser: a sleep, wgpu's counters, and `lighting_upload::golden_many_point_lights`, whose frame
  graph compiles once after warm-up in a browser build on either backend (a renderer fault on the web
  path, on the list).
- The runner's wait for the GPU also waits for the buffer mappings asked for: under a loaded machine
  the browser answered a mapping after "work done", and a test then read too early and never ended.
- Live objects are counted in the handle table when a test asks (`live`), never in a frame; texture
  memory is not known and stays zero. With it the 1,000-frame leak test runs on the own backend and
  passes (98 of 100); on wgpu in a browser it cannot, wgpu counts nothing there.
- A phone (Pixel 4a, Chrome 158, Adreno 6xx; `tools/web_cost.py --adb --canvas=WxH`, 300 frames, the
  same scene): CPU milliseconds a frame, median, own against wgpu: 2.0 against 2.5 at 641x217; 2.9
  against 3.8 at 1279x721, and 2.8 against 3.7 with the order of the two runs reversed. No validation
  error. At the phone's whole screen (1080x2340) Android ends Chrome for memory during warm-up on either
  backend. Calls a frame were not counted there; the golden suite has not run on a phone.
- Not done: Safari. (A game runs since pull request 310; errors reach the device's handler, see above.)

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
3. **Timestamps, read later.** The backend offers `TIMESTAMP_QUERY` when the page's device has
   "timestamp-query" (`bloom_glue.js` asks for it; `native/web` asks the device for it on this backend
   only, `render_settings.rs::device_features`). Query sets, a pass's timestamp writes and
   `resolve_query_set` go to the browser's own; the period is 1 ns. The two reads that mapped, polled and
   read at once now do it a frame or more later in a browser, where a poll cannot wait: the GPU
   profiler (`profiler.rs`) copies each frame's timestamps into a ring of three readback buffers and
   folds in whichever the browser has mapped since; the morph pass's timing (`morph_pass.rs`) does the
   same with its one buffer, skipping the copy while a map is outstanding. Native builds read as before.
   `flush_sdf_cache_writes` is still compiled for wasm32 and still not called there. Not run yet: any of
   this in a browser.

## Known differences of the browser build (on wgpu today, not caused by the backend)

- The lit volumetric fog is off: `renderer/volumetric_fog.rs` enables it on desktop only. Its golden
  test therefore fails in a browser.
- 22 golden tests need a file (a golden image, a fixture, a temporary folder), which a page does not
  have. Most write their frames before they fail.
