// The JavaScript half of Bloom's WebGPU backend (docs/webgpu-backend.md).
//
// The Rust half calls the functions of `imports` below, one call per command, with numbers only.
// Objects of the browser stay here, in a table; Rust holds their index. Descriptors are built
// here: from the arguments, or for the larger ones from a record of 32-bit words in wasm memory
// that is read in the same call. Names of formats and the like cross as small numbers, the index
// into the lists below; the Rust half has the same lists (`names.rs`), and a test compares them.
//
// Nothing here waits. What the browser gives as a promise (a mapped buffer, a compiled pipeline)
// is answered by calling an export of the wasm module with the token Rust gave.

export const NAMES = {
  format: [
    "r8unorm", "r8snorm", "r8uint", "r8sint", "r16uint", "r16sint", "r16float", "rg8unorm", "rg8snorm", "rg8uint", "rg8sint",
    "r32uint", "r32sint", "r32float", "rg16uint", "rg16sint", "rg16float", "rgba8unorm", "rgba8unorm-srgb", "rgba8snorm",
    "rgba8uint", "rgba8sint", "bgra8unorm", "bgra8unorm-srgb", "rgb9e5ufloat", "rgb10a2uint", "rgb10a2unorm", "rg11b10ufloat",
    "rg32uint", "rg32sint", "rg32float", "rgba16uint", "rgba16sint", "rgba16float", "rgba32uint", "rgba32sint", "rgba32float",
    "stencil8", "depth16unorm", "depth24plus", "depth24plus-stencil8", "depth32float", "depth32float-stencil8",
    "bc1-rgba-unorm", "bc1-rgba-unorm-srgb", "bc2-rgba-unorm", "bc2-rgba-unorm-srgb", "bc3-rgba-unorm", "bc3-rgba-unorm-srgb",
    "bc4-r-unorm", "bc4-r-snorm", "bc5-rg-unorm", "bc5-rg-snorm", "bc6h-rgb-ufloat", "bc6h-rgb-float", "bc7-rgba-unorm",
    "bc7-rgba-unorm-srgb", "etc2-rgb8unorm", "etc2-rgb8unorm-srgb", "etc2-rgb8a1unorm", "etc2-rgb8a1unorm-srgb",
    "etc2-rgba8unorm", "etc2-rgba8unorm-srgb", "eac-r11unorm", "eac-r11snorm", "eac-rg11unorm", "eac-rg11snorm",
    "astc-4x4-unorm", "astc-4x4-unorm-srgb", "astc-5x4-unorm", "astc-5x4-unorm-srgb", "astc-5x5-unorm", "astc-5x5-unorm-srgb",
    "astc-6x5-unorm", "astc-6x5-unorm-srgb", "astc-6x6-unorm", "astc-6x6-unorm-srgb", "astc-8x5-unorm", "astc-8x5-unorm-srgb",
    "astc-8x6-unorm", "astc-8x6-unorm-srgb", "astc-8x8-unorm", "astc-8x8-unorm-srgb", "astc-10x5-unorm", "astc-10x5-unorm-srgb",
    "astc-10x6-unorm", "astc-10x6-unorm-srgb", "astc-10x8-unorm", "astc-10x8-unorm-srgb", "astc-10x10-unorm",
    "astc-10x10-unorm-srgb", "astc-12x10-unorm", "astc-12x10-unorm-srgb", "astc-12x12-unorm", "astc-12x12-unorm-srgb",
  ],
  textureDimension: ["1d", "2d", "3d"],
  viewDimension: ["1d", "2d", "2d-array", "cube", "cube-array", "3d"],
  aspect: ["all", "stencil-only", "depth-only"],
  address: ["clamp-to-edge", "repeat", "mirror-repeat"],
  filter: ["nearest", "linear"],
  compare: [undefined, "never", "less", "equal", "less-equal", "greater", "not-equal", "greater-equal", "always"],
  load: ["load", "clear"],
  store: ["store", "discard"],
  topology: ["point-list", "line-list", "line-strip", "triangle-list", "triangle-strip"],
  frontFace: ["ccw", "cw"],
  cull: ["none", "front", "back"],
  indexFormat: ["uint16", "uint32"],
  stepMode: ["vertex", "instance"],
  vertexFormat: [
    "uint8", "uint8x2", "uint8x4", "sint8", "sint8x2", "sint8x4", "unorm8", "unorm8x2", "unorm8x4", "snorm8", "snorm8x2", "snorm8x4",
    "uint16", "uint16x2", "uint16x4", "sint16", "sint16x2", "sint16x4", "unorm16", "unorm16x2", "unorm16x4", "snorm16", "snorm16x2",
    "snorm16x4", "float16", "float16x2", "float16x4", "float32", "float32x2", "float32x3", "float32x4", "uint32", "uint32x2",
    "uint32x3", "uint32x4", "sint32", "sint32x2", "sint32x3", "sint32x4", "unorm10-10-10-2", "unorm8x4-bgra",
  ],
  blendFactor: [
    "zero", "one", "src", "one-minus-src", "src-alpha", "one-minus-src-alpha", "dst", "one-minus-dst", "dst-alpha",
    "one-minus-dst-alpha", "src-alpha-saturated", "constant", "one-minus-constant", "src1", "one-minus-src1", "src1-alpha",
    "one-minus-src1-alpha",
  ],
  blendOperation: ["add", "subtract", "reverse-subtract", "min", "max"],
  stencilOperation: ["keep", "zero", "replace", "invert", "increment-clamp", "decrement-clamp", "increment-wrap", "decrement-wrap"],
  bufferBinding: ["uniform", "storage", "read-only-storage"],
  samplerBinding: ["filtering", "non-filtering", "comparison"],
  sampleType: ["float", "unfilterable-float", "depth", "sint", "uint"],
  storageAccess: ["write-only", "read-only", "read-write"],
};

/** The features the backend knows, in the order of the bits `features()` answers with. */
const FEATURES = ["texture-compression-bc", "texture-compression-etc2", "texture-compression-astc", "float32-filterable",
  "depth32float-stencil8", "depth-clip-control", "indirect-first-instance", "rg11b10ufloat-renderable", "bgra8unorm-storage",
  "shader-f16", "dual-source-blending", "float32-blendable", "clip-distances", "timestamp-query"];

/** Asks the browser for a device and makes the backend's side for it. A page does this before the
 *  engine starts, because the engine does not wait for a device; so the page names what the engine will
 *  ask for, and the engine refuses a device that is anything else (`Adapter::request_device`).
 *  `features`: names, taken when the adapter has them. `limits`: "all" for every limit at the adapter's
 *  value, or the names of the limits to raise to the adapter's value, the others staying at the
 *  specification's defaults. Null without WebGPU. */
export async function requestBloomGpu(canvas, { features = [], limits = [] } = {}) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return null;
  const requiredLimits = {};
  if (limits === "all") {
    for (const name in adapter.limits) {
      if (typeof adapter.limits[name] === "number" && !/Subgroup/.test(name)) requiredLimits[name] = adapter.limits[name];
    }
  } else {
    for (const name of limits) requiredLimits[name] = adapter.limits[name];
  }
  const requiredFeatures = features.filter((name) => adapter.features.has(name));
  return createBloomGpu(await adapter.requestDevice({ requiredFeatures, requiredLimits }), canvas, adapter);
}

/** The device, the queue, and the table of objects. `canvas` may be left out when nothing is shown.
 *  `exports` are set once the module is instantiated. */
export function createBloomGpu(device, canvas, adapter) {
  const objects = [undefined]; // index 0 is "none"
  const free = [];
  const put = (o) => {
    const i = free.length ? free.pop() : objects.length;
    objects[i] = o;
    return i;
  };
  const N = NAMES;
  const queue = device.queue;
  const decoder = new TextDecoder();
  const state = { exports: null, u32: null, f32: null, u8: null };
  // Views of wasm memory. A grown memory has a new buffer, so they are made again when it changed.
  const words = () => (state.u32 && state.u32.buffer === state.exports.memory.buffer ? state.u32 : refresh());
  const refresh = () => {
    const b = state.exports.memory.buffer;
    state.f32 = new Float32Array(b);
    state.u8 = new Uint8Array(b);
    return (state.u32 = new Uint32Array(b));
  };
  const bytes = (ptr, len) => (words(), state.u8.subarray(ptr, ptr + len));
  const text = (ptr, len) => (len ? decoder.decode(bytes(ptr, len).slice()) : undefined);

  // The pass the pass commands go to. Rust says so (`pass_select`) only when it changes, so a draw
  // carries no handle.
  let pass = null;
  let timestamps = null; // the next pass's timestampWrites (pass_timestamps)
  let occlusion = null; // the next render pass's occlusionQuerySet (pass_occlusion)

  // Pipeline constants in a record: a count, then for each its name (where, how long) and its
  // value as the two halves of an f64.
  const f64 = new Float64Array(1), halves = new Uint32Array(f64.buffer);
  const constantsAt = (m, i) => {
    const out = {};
    for (let n = m[i], at = i + 1; n > 0; n--, at += 4) {
      halves[0] = m[at + 2];
      halves[1] = m[at + 3];
      out[text(m[at], m[at + 1])] = f64[0];
    }
    return out;
  };
  const stencilFace = (m, i) => ({
    compare: N.compare[m[i]], failOp: N.stencilOperation[m[i + 1]], depthFailOp: N.stencilOperation[m[i + 2]], passOp: N.stencilOperation[m[i + 3]],
  });

  // What a leak test counts, in the order of `live`'s argument. Asked for by a test, never in a frame.
  const kinds = ["GPUBuffer", "GPUTexture", "GPUTextureView", "GPUBindGroup", "GPUBindGroupLayout", "GPURenderPipeline",
    "GPUComputePipeline", "GPUPipelineLayout", "GPUSampler", ["GPUCommandEncoder", "GPUCommandBuffer"], "GPUShaderModule", "GPUQuerySet"]
    .map((names) => [names].flat().map((name) => globalThis[name]).filter(Boolean));

  // ---- errors ----------------------------------------------------------------------------
  // What the device reports goes into a short queue that the engine empties once a frame
  // (`error_next`, `error_take`) and hands to its handler. Two sources: an error nobody caught
  // ("uncapturederror"), and a scope of this file's own around each pipeline's creation, which
  // gives the failure the pipeline's label on every browser. That scope is the innermost one, so
  // a scope the engine pushed around the same call no longer sees a pipeline's error; nothing is
  // lost, because the engine's scopes report into the same queue (`error_scope_pop`).
  // A broken pipeline can raise an error every frame: the queue keeps ERRORS_KEPT, counts the
  // rest, and says the count with the next entry it keeps; the console gets a line for each
  // error kept, none for one dropped.
  const ERRORS_KEPT = 64;
  const errors = [];
  const utf8 = new TextEncoder();
  let dropped = 0;
  const report = (error, about) => {
    if (errors.length >= ERRORS_KEPT) {
      dropped++;
      return;
    }
    const kind = error instanceof GPUOutOfMemoryError ? 1 : globalThis.GPUInternalError && error instanceof GPUInternalError ? 2 : 0;
    const more = dropped ? ` (${dropped} errors before this one were not kept)` : "";
    dropped = 0;
    const text = (about ? about + ": " : "") + (error.message || "no message") + more;
    // The console hears it at once and whether or not the engine has a handler: never silent.
    console.error("bloom gpu: " + text);
    errors.push({ kind, text, bytes: null });
  };
  device.addEventListener?.("uncapturederror", (event) => report(event.error, ""));
  // The device's loss goes first in the queue and past its limit: kind 3, or 4 when destroyed.
  device.lost?.then((info) => {
    const text = info.message || "no message";
    console.error("bloom gpu: the device was lost: " + text);
    errors.unshift({ kind: info.reason === "destroyed" ? 4 : 3, text, bytes: null });
  });
  /** A pipeline, made inside a validation scope: its failure is reported as "pipeline <label>: <message>". */
  const scoped = (label, make) => {
    device.pushErrorScope("validation");
    const made = make();
    device.popErrorScope().then((error) => error && report(error, "pipeline " + (label ?? "")));
    return made;
  };

  const imports = {
    /** The bytes of the oldest error's text, 0 when there is none: the one call of a frame without errors. */
    error_next() {
      if (!errors.length) return 0;
      const first = errors[0];
      first.bytes ??= utf8.encode(first.text);
      return first.bytes.length;
    },
    /** The oldest entry's kind, which stays queued: as `error_take` returns it. */
    error_kind() {
      return errors.length ? errors[0].kind : 0;
    },
    /** Writes that text at `ptr` and forgets the error. Returns its kind: 0 validation, 1 out of memory, 2 internal; 3 the device was lost, 4 it was destroyed. */
    error_take(ptr) {
      const first = errors.shift();
      bytes(ptr, first.bytes.length).set(first.bytes);
      return first.kind;
    },
    // How many objects of a kind the engine holds; past the kinds, the bytes of the buffers it holds.
    live(kind) {
      let n = 0;
      if (kind < kinds.length) {
        for (const o of objects) if (o && kinds[kind].some((k) => o instanceof k)) n++;
      } else {
        for (const o of objects) if (o instanceof GPUBuffer) n += o.size;
      }
      return n;
    },
    drop(handle) {
      objects[handle] = undefined;
      free.push(handle);
    },
    destroy(handle) {
      objects[handle].destroy();
    },

    // ---- objects --------------------------------------------------------------------------
    /** A set of timestamp queries (the only kind the engine makes). */
    query_set_create(type, count, label, labelLen) {
      const kind = type === 1 ? "occlusion" : "timestamp";
      return put(device.createQuerySet({ type: kind, count, label: text(label, labelLen) }));
    },
    buffer_create(size, usage, mapped, label, labelLen) {
      return put(device.createBuffer({ size, usage, mappedAtCreation: !!mapped, label: text(label, labelLen) }));
    },
    texture_create(width, height, depth, mips, samples, dimension, format, usage, label, labelLen) {
      return put(device.createTexture({
        size: [width, height, depth], mipLevelCount: mips, sampleCount: samples, dimension: N.textureDimension[dimension],
        format: N.format[format], usage, label: text(label, labelLen),
      }));
    },
    /** `format` and `dimension` are one more than their index; 0 leaves them to the texture. */
    texture_view_create(texture, format, dimension, aspect, baseMip, mips, baseLayer, layers) {
      return put(objects[texture].createView({
        format: format ? N.format[format - 1] : undefined, dimension: dimension ? N.viewDimension[dimension - 1] : undefined,
        aspect: N.aspect[aspect], baseMipLevel: baseMip, mipLevelCount: mips || undefined, baseArrayLayer: baseLayer,
        arrayLayerCount: layers || undefined,
      }));
    },
    sampler_create(u, v, w, mag, min, mipmap, lodMin, lodMax, compare, anisotropy) {
      return put(device.createSampler({
        addressModeU: N.address[u], addressModeV: N.address[v], addressModeW: N.address[w], magFilter: N.filter[mag],
        minFilter: N.filter[min], mipmapFilter: N.filter[mipmap], lodMinClamp: lodMin, lodMaxClamp: lodMax,
        compare: N.compare[compare], maxAnisotropy: anisotropy,
      }));
    },
    shader_create(ptr, len, label, labelLen) {
      return put(device.createShaderModule({ code: text(ptr, len), label: text(label, labelLen) }));
    },
    /** Entries of 8 words: binding, visibility, kind, a, b, c, count (0: not an array), unused.
     *  kind 0 buffer (a type, b dynamic offset, c minimum size), 1 sampler (a type),
     *  2 texture (a sample type, b view dimension, c multisampled), 3 storage texture (a access, b format, c view dimension). */
    bind_group_layout_create(ptr, count) {
      const m = words();
      const entries = [];
      for (let i = ptr >> 2, end = i + count * 8; i < end; i += 8) {
        const e = { binding: m[i], visibility: m[i + 1] };
        const [a, b, c] = [m[i + 3], m[i + 4], m[i + 5]];
        if (m[i + 2] === 0) e.buffer = { type: N.bufferBinding[a], hasDynamicOffset: !!b, minBindingSize: c };
        else if (m[i + 2] === 1) e.sampler = { type: N.samplerBinding[a] };
        else if (m[i + 2] === 2) e.texture = { sampleType: N.sampleType[a], viewDimension: N.viewDimension[b], multisampled: !!c };
        else e.storageTexture = { access: N.storageAccess[a], format: N.format[b], viewDimension: N.viewDimension[c] };
        entries.push(e);
      }
      return put(device.createBindGroupLayout({ entries }));
    },
    /** Entries of 4 words: binding, object, and for a buffer its offset and size (0: to its end).
     *  Whether the object is a buffer is known here, so no kind crosses. */
    bind_group_create(layout, ptr, count) {
      const m = words();
      const entries = [];
      for (let i = ptr >> 2, end = i + count * 4; i < end; i += 4) {
        const o = objects[m[i + 1]];
        entries.push({ binding: m[i], resource: o instanceof GPUBuffer ? { buffer: o, offset: m[i + 2], size: m[i + 3] || undefined } : o });
      }
      return put(device.createBindGroup({ layout: objects[layout], entries }));
    },
    pipeline_layout_create(ptr, count) {
      const m = words();
      const bindGroupLayouts = [];
      for (let i = ptr >> 2, end = i + count; i < end; i++) bindGroupLayouts.push(objects[m[i]] ?? null);
      return put(device.createPipelineLayout({ bindGroupLayouts }));
    },
    /** One record of words; `pipeline.rs` writes it and says what each word is. */
    render_pipeline_create(ptr) {
      const m = words();
      let i = ptr >> 2;
      const str = () => {
        const s = text(m[i], m[i + 1]);
        i += 2;
        return s;
      };
      const label = str();
      const layout = objects[m[i++]] ?? "auto", vsModule = objects[m[i++]], vsEntry = str(), fsModule = m[i++], fsEntry = str();
      const primitive = { topology: N.topology[m[i++]], frontFace: N.frontFace[m[i++]], cullMode: N.cull[m[i++]] };
      const strip = m[i++];
      if (strip) primitive.stripIndexFormat = N.indexFormat[strip - 1];
      const multisample = { count: m[i++], mask: m[i++], alphaToCoverageEnabled: !!m[i++] };
      const buffers = [];
      for (let n = m[i++]; n > 0; n--) {
        const b = { arrayStride: m[i++], stepMode: N.stepMode[m[i++]], attributes: [] };
        for (let a = m[i++]; a > 0; a--) b.attributes.push({ format: N.vertexFormat[m[i++]], offset: m[i++], shaderLocation: m[i++] });
        buffers.push(b);
      }
      const targets = [];
      for (let n = m[i++]; n > 0; n--) {
        const format = m[i++];
        if (!format) {
          targets.push(null);
          i += 8;
          continue;
        }
        const t = { format: N.format[format - 1], writeMask: m[i++] };
        if (m[i++]) {
          t.blend = {
            color: { srcFactor: N.blendFactor[m[i]], dstFactor: N.blendFactor[m[i + 1]], operation: N.blendOperation[m[i + 2]] },
            alpha: { srcFactor: N.blendFactor[m[i + 3]], dstFactor: N.blendFactor[m[i + 4]], operation: N.blendOperation[m[i + 5]] },
          };
        }
        i += 6;
        targets.push(t);
      }
      const descriptor = { label, layout, vertex: { module: vsModule, entryPoint: vsEntry, buffers }, primitive, multisample };
      if (fsModule) descriptor.fragment = { module: objects[fsModule], entryPoint: fsEntry, targets };
      descriptor.vertex.constants = constantsAt(m, i);
      i += 1 + m[i] * 4;
      if (fsModule) descriptor.fragment.constants = constantsAt(m, i);
      i += 1 + m[i] * 4;
      const depthFormat = m[i++];
      if (depthFormat) {
        descriptor.depthStencil = {
          format: N.format[depthFormat - 1], depthWriteEnabled: !!m[i], depthCompare: N.compare[m[i + 1]],
          stencilFront: stencilFace(m, i + 2), stencilBack: stencilFace(m, i + 6), stencilReadMask: m[i + 10], stencilWriteMask: m[i + 11],
          depthBias: m[i + 12] | 0, depthBiasSlopeScale: state.f32[i + 13], depthBiasClamp: state.f32[i + 14],
        };
      }
      return put(scoped(label, () => device.createRenderPipeline(descriptor)));
    },
    compute_pipeline_create(layout, module, entry, entryLen, constants, label, labelLen) {
      const name = text(label, labelLen);
      return put(scoped(name, () => device.createComputePipeline({
        label: name,
        layout: objects[layout] ?? "auto",
        compute: { module: objects[module], entryPoint: text(entry, entryLen), constants: constantsAt(words(), constants >> 2) },
      })));
    },

    // ---- the canvas -----------------------------------------------------------------------
    /** `alpha`: 0 opaque, 1 premultiplied. */
    canvas_configure(format, usage, alpha, views, viewCount, width, height) {
      // The canvas takes the size of the configuration, as wgpu's does. 0: left as the page set it.
      if (width && canvas.width !== width) canvas.width = width;
      if (height && canvas.height !== height) canvas.height = height;
      const viewFormats = Array.from(words().subarray(views >> 2, (views >> 2) + viewCount), (f) => N.format[f]);
      canvas.getContext("webgpu").configure({ device, format: N.format[format], usage, viewFormats, alphaMode: alpha ? "premultiplied" : "opaque" });
    },
    /** The texture the page shows after this frame. Dropped by the caller when the frame is submitted. */
    canvas_texture() {
      return put(canvas.getContext("webgpu").getCurrentTexture());
    },
    /** The layout the browser made for a pipeline created without one. */
    pipeline_bind_group_layout(pipeline, index) {
      return put(objects[pipeline].getBindGroupLayout(index));
    },
    /** The format the browser prefers for a canvas, as its index. */
    canvas_format: () => N.format.indexOf(navigator.gpu.getPreferredCanvasFormat()),
    canvas_width: () => canvas.width,
    canvas_height: () => canvas.height,

    // ---- the queue ------------------------------------------------------------------------
    write_buffer(buffer, offset, ptr, len) {
      queue.writeBuffer(objects[buffer], offset, bytes(ptr, len));
    },
    write_texture(texture, mip, x, y, z, aspect, ptr, len, bytesPerRow, rowsPerImage, width, height, depth) {
      queue.writeTexture({ texture: objects[texture], mipLevel: mip, origin: [x, y, z], aspect: N.aspect[aspect] }, bytes(ptr, len),
        { bytesPerRow: bytesPerRow || undefined, rowsPerImage: rowsPerImage || undefined }, [width, height, depth]);
    },

    // ---- recording ------------------------------------------------------------------------
    encoder_begin() {
      return put(device.createCommandEncoder());
    },
    /** The encoder's place in the table becomes the command buffer's. */
    encoder_finish(encoder) {
      objects[encoder] = objects[encoder].finish();
    },
    submit(ptr, count) {
      const m = words();
      const buffers = [];
      for (let i = ptr >> 2, end = i + count; i < end; i++) buffers.push(objects[m[i]]);
      queue.submit(buffers);
    },
    /** Words: the number of colour targets, then the depth target as 9 words (view or 0, depth load, depth store,
     *  depth clear as f32, depth read-only, stencil load, stencil store, stencil clear, stencil read-only; a load of 2
     *  means the format has no such aspect), then 8 words for each colour target: view (0: none), resolve target,
     *  load, store, and the clear colour as four f32. */
    render_pass_begin(encoder, ptr) {
      const m = words(), f = state.f32;
      let i = ptr >> 2;
      const colorAttachments = [];
      const count = m[i];
      const d = i + 1;
      i += 10;
      for (let n = 0; n < count; n++, i += 8) {
        if (!m[i]) {
          colorAttachments.push(null);
          continue;
        }
        const a = { view: objects[m[i]], loadOp: N.load[m[i + 2]], storeOp: N.store[m[i + 3]] };
        if (m[i + 1]) a.resolveTarget = objects[m[i + 1]];
        if (m[i + 2]) a.clearValue = { r: f[i + 4], g: f[i + 5], b: f[i + 6], a: f[i + 7] };
        colorAttachments.push(a);
      }
      const descriptor = { colorAttachments };
      if (m[d]) {
        const a = { view: objects[m[d]] };
        if (m[d + 1] !== 2) {
          if (m[d + 4]) a.depthReadOnly = true;
          else {
            a.depthLoadOp = N.load[m[d + 1]];
            a.depthStoreOp = N.store[m[d + 2]];
            a.depthClearValue = f[d + 3];
          }
        }
        if (m[d + 5] !== 2) {
          if (m[d + 8]) a.stencilReadOnly = true;
          else {
            a.stencilLoadOp = N.load[m[d + 5]];
            a.stencilStoreOp = N.store[m[d + 6]];
            a.stencilClearValue = m[d + 7];
          }
        }
        descriptor.depthStencilAttachment = a;
      }
      if (timestamps) descriptor.timestampWrites = timestamps;
      timestamps = null;
      if (occlusion) descriptor.occlusionQuerySet = occlusion;
      occlusion = null;
      return put((pass = objects[encoder].beginRenderPass(descriptor)));
    },
    compute_pass_begin(encoder) {
      const descriptor = timestamps ? { timestampWrites: timestamps } : {};
      timestamps = null;
      return put((pass = objects[encoder].beginComputePass(descriptor)));
    },
    /** Where the next pass begun writes its timestamps; an index of 0xffffffff writes none. */
    pass_timestamps(set, beginning, end) {
      timestamps = { querySet: objects[set] };
      if (beginning !== 0xffffffff) timestamps.beginningOfPassWriteIndex = beginning;
      if (end !== 0xffffffff) timestamps.endOfPassWriteIndex = end;
    },
    /** The occlusion query set of the next render pass begun. */
    pass_occlusion(set) {
      occlusion = objects[set];
    },
    resolve_query_set(encoder, set, first, count, buffer, offset) {
      objects[encoder].resolveQuerySet(objects[set], first, count, objects[buffer], offset);
    },
    pass_select(handle) {
      pass = objects[handle];
    },
    /** Ends the pass and gives its place in the table back. */
    pass_end(handle) {
      objects[handle].end();
      objects[handle] = undefined;
      free.push(handle);
      pass = null;
    },
    set_pipeline(pipeline) {
      pass.setPipeline(objects[pipeline]);
    },
    set_bind_group(index, group) {
      pass.setBindGroup(index, objects[group]);
    },
    set_bind_group_offsets(index, group, ptr, count) {
      pass.setBindGroup(index, objects[group], words(), ptr >> 2, count);
    },
    set_vertex_buffer(slot, buffer, offset, size) {
      pass.setVertexBuffer(slot, objects[buffer], offset, size || undefined);
    },
    set_index_buffer(buffer, format, offset, size) {
      pass.setIndexBuffer(objects[buffer], N.indexFormat[format], offset, size || undefined);
    },
    set_viewport(x, y, width, height, near, far) {
      pass.setViewport(x, y, width, height, near, far);
    },
    set_scissor(x, y, width, height) {
      pass.setScissorRect(x, y, width, height);
    },
    set_stencil_reference(reference) {
      pass.setStencilReference(reference);
    },
    begin_occlusion_query(index) {
      pass.beginOcclusionQuery(index);
    },
    end_occlusion_query() {
      pass.endOcclusionQuery();
    },
    set_blend_constant(r, g, b, a) {
      pass.setBlendConstant([r, g, b, a]);
    },
    draw(vertices, instances, firstVertex, firstInstance) {
      pass.draw(vertices, instances, firstVertex, firstInstance);
    },
    draw_indexed(indices, instances, firstIndex, baseVertex, firstInstance) {
      pass.drawIndexed(indices, instances, firstIndex, baseVertex, firstInstance);
    },
    draw_indirect(buffer, offset) {
      pass.drawIndirect(objects[buffer], offset);
    },
    draw_indexed_indirect(buffer, offset) {
      pass.drawIndexedIndirect(objects[buffer], offset);
    },
    dispatch(x, y, z) {
      pass.dispatchWorkgroups(x, y, z);
    },
    dispatch_indirect(buffer, offset) {
      pass.dispatchWorkgroupsIndirect(objects[buffer], offset);
    },
    copy_buffer_to_buffer(encoder, from, fromOffset, to, toOffset, size) {
      objects[encoder].copyBufferToBuffer(objects[from], fromOffset, objects[to], toOffset, size);
    },
    copy_buffer_to_texture(encoder, buffer, offset, bytesPerRow, rowsPerImage, texture, mip, x, y, z, aspect, width, height, depth) {
      objects[encoder].copyBufferToTexture({ buffer: objects[buffer], offset, bytesPerRow: bytesPerRow || undefined, rowsPerImage: rowsPerImage || undefined },
        { texture: objects[texture], mipLevel: mip, origin: [x, y, z], aspect: N.aspect[aspect] }, [width, height, depth]);
    },
    /** Words: source texture, mip, x, y, z, aspect, then the same for the destination, then width, height, depth. */
    copy_texture_to_texture(encoder, ptr) {
      const m = words(), i = ptr >> 2;
      objects[encoder].copyTextureToTexture({ texture: objects[m[i]], mipLevel: m[i + 1], origin: [m[i + 2], m[i + 3], m[i + 4]], aspect: N.aspect[m[i + 5]] },
        { texture: objects[m[i + 6]], mipLevel: m[i + 7], origin: [m[i + 8], m[i + 9], m[i + 10]], aspect: N.aspect[m[i + 11]] }, [m[i + 12], m[i + 13], m[i + 14]]);
    },
    /** A size of 0 clears to the buffer's end. */
    clear_buffer(encoder, buffer, offset, size) {
      objects[encoder].clearBuffer(objects[buffer], offset, size || undefined);
    },
    copy_texture_to_buffer(encoder, texture, mip, x, y, z, aspect, buffer, offset, bytesPerRow, rowsPerImage, width, height, depth) {
      objects[encoder].copyTextureToBuffer({ texture: objects[texture], mipLevel: mip, origin: [x, y, z], aspect: N.aspect[aspect] },
        { buffer: objects[buffer], offset, bytesPerRow: bytesPerRow || undefined, rowsPerImage: rowsPerImage || undefined }, [width, height, depth]);
    },

    // ---- what the browser answers later ----------------------------------------------------
    /** The answer is a call of the export `bloom_gpu_mapped(token, ok)`. */
    buffer_map(buffer, write, offset, size, token) {
      objects[buffer].mapAsync(write ? GPUMapMode.WRITE : GPUMapMode.READ, offset, size).then(
        () => state.exports.bloom_gpu_mapped(token, 1),
        () => state.exports.bloom_gpu_mapped(token, 0),
      );
    },
    buffer_read(buffer, offset, ptr, len) {
      bytes(ptr, len).set(new Uint8Array(objects[buffer].getMappedRange(offset, len)));
    },
    buffer_fill(buffer, offset, ptr, len) {
      new Uint8Array(objects[buffer].getMappedRange(offset, len)).set(bytes(ptr, len));
    },
    buffer_unmap(buffer) {
      objects[buffer].unmap();
    },
    // ---- what the device is, and what it refuses -------------------------------------------
    /** A limit by its name in the WebGPU specification. */
    limit(ptr, len) {
      return device.limits[text(ptr, len)] ?? 0;
    },
    /** A limit of the adapter the device came from: what could have been asked for. */
    adapter_limit(ptr, len) {
      return (adapter ?? device).limits[text(ptr, len)] ?? 0;
    },
    /** A bit for each name of FEATURES that the device has. */
    features() {
      return FEATURES.reduce((bits, name, i) => (device.features.has(name) ? bits | (1 << i) : bits), 0);
    },
    /** `filter`: 0 validation, 1 out of memory, 2 internal. */
    error_scope_push(filter) {
      device.pushErrorScope(["validation", "out-of-memory", "internal"][filter]);
    },
    /** An error the scope caught goes to the queue of errors: nothing in the engine waits for the answer itself. */
    error_scope_pop() {
      device.popErrorScope().then((error) => error && report(error, "error scope"));
    },
    /** `Device::destroy`: its loss ("destroyed", kind 4) reaches the engine as any loss does. */
    device_destroy() {
      device.destroy();
    },

    /** The answer is a call of the export `bloom_gpu_work_done(token)`. */
    work_done(token) {
      queue.onSubmittedWorkDone().then(() => state.exports.bloom_gpu_work_done(token));
    },
  };

  return {
    imports,
    device,
    /** The table, for the page: a canvas's current texture is put into it each frame. */
    put,
    objects,
    setExports(exports) {
      state.exports = exports;
    },
    live: () => objects.length - 1 - free.length,
  };
}
