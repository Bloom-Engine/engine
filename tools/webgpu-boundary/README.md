# The wasm to JavaScript boundary for WebGPU commands

Issue 288, step 2. Bloom's own WebGPU backend has to call the browser's WebGPU from wasm. Two shapes were
on the table: one import call per command, or the frame's commands written as words into wasm memory and
played by a JavaScript loop in one call. This measures both, and a third way that is what generated bindings do.

    python3 tools/webgpu-boundary/run.py          # headless Chrome, prints the table
    python3 tools/webgpu-boundary/run.py serve    # http://localhost:8377/ for another browser or a phone

A 21 KB wasm module without wasm-bindgen sends one frame's commands to real WebGPU. The frame is given by
counts (render passes, draws per pass, compute passes, buffer writes), so all three ways send the same
commands. Time is CPU time to record and submit a frame.

- **calls**: one import per command; a pass's descriptor is made in JavaScript from scalars in that one call.
- **fields**: the same, but a pass's descriptor is built across the boundary, one call per object and field.
- **buffer**: the frame as words, one call, a JavaScript `switch` plays it.

## Decision

**Call by call, with imports written by hand: a handle table in JavaScript, descriptors assembled there from
scalars. No command player.** Provisional until Safari and one phone are measured. The backend keeps its
recorder apart from what it calls, so a player could be fed later without touching the code above it.

## Numbers

Chrome 158 headless, Apple M1 Max, Metal. Microseconds per frame, median of 30 blocks; three runs agree
within the ranges.

| frame | crossings: calls | fields | buffer | calls | fields | buffer |
|---|---|---|---|---|---|---|
| smoke-like (17 passes, 17 draws) | 181 | 487 | 1 | 42 to 44 | 45 to 47 | 41 to 42 |
| 200 passes | 1,279 | 4,879 | 1 | 275 to 280 | 318 to 328 | 265 to 278 |
| 2,000 draws | 4,343 | 4,415 | 1 | 160 to 164 | 163 to 164 | 175 to 179 |
| 10,000 draws | 21,343 | 21,415 | 1 | 700 to 705 | 710 | 780 to 800 |

1. A crossing costs about 10 ns in Chrome. The boundary is not where the time is.
2. The buffer does not win: equal on frames of many passes, 11 to 13 % slower on frames of many draws.
   Decoding in JavaScript costs more than the call it saves.
3. Building descriptors field by field costs 8 % on the smoke-like frame and 15 to 17 % with 200 passes.
   That is what hand-written imports avoid.

## The baseline it replaces

wgpu's WebGPU path, the smoke check's 3D scene, every wasm import counted over 8 frames: **597 crossings a
frame**. 223 are WebGPU methods. 334 build descriptors (a new object, then one crossing per field; about 13
for a pass). 40 are other: `performance.now` 7 times, and the device's limits read again every frame.

## Not measured

Safari, and any phone. The page shows its own table and a line to copy, for that.
