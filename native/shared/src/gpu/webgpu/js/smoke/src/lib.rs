//! A check of `bloom_gpu.js` by itself, before the backend that will call it exists: an indexed
//! triangle with a uniform colour, a depth target and a blend state, drawn into a texture and
//! read back. The imports are declared here as the backend will declare them.
#![allow(clippy::missing_safety_doc)]

#[link(wasm_import_module = "bloom_gpu")]
extern "C" {
    fn drop(handle: u32);
    fn buffer_create(size: f64, usage: u32, mapped: u32, label: *const u8, label_len: usize)
        -> u32;
    fn texture_create(
        w: u32,
        h: u32,
        depth: u32,
        mips: u32,
        samples: u32,
        dimension: u32,
        format: u32,
        usage: u32,
        label: *const u8,
        label_len: usize,
    ) -> u32;
    fn texture_view_create(
        texture: u32,
        format: u32,
        dimension: u32,
        aspect: u32,
        base_mip: u32,
        mips: u32,
        base_layer: u32,
        layers: u32,
    ) -> u32;
    fn shader_create(ptr: *const u8, len: usize, label: *const u8, label_len: usize) -> u32;
    fn bind_group_layout_create(ptr: *const u32, count: u32) -> u32;
    fn bind_group_create(layout: u32, ptr: *const u32, count: u32) -> u32;
    fn pipeline_layout_create(ptr: *const u32, count: u32) -> u32;
    fn render_pipeline_create(ptr: *const u32) -> u32;
    fn write_buffer(buffer: u32, offset: f64, ptr: *const u8, len: usize);
    fn encoder_begin() -> u32;
    fn encoder_finish(encoder: u32);
    fn submit(ptr: *const u32, count: u32);
    fn render_pass_begin(encoder: u32, ptr: *const u32) -> u32;
    fn pass_end(pass: u32);
    fn set_pipeline(pipeline: u32);
    fn set_bind_group(index: u32, group: u32);
    fn set_vertex_buffer(slot: u32, buffer: u32, offset: f64, size: f64);
    fn set_index_buffer(buffer: u32, format: u32, offset: f64, size: f64);
    fn draw_indexed(
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    );
    fn copy_texture_to_buffer(
        encoder: u32,
        texture: u32,
        mip: u32,
        x: u32,
        y: u32,
        z: u32,
        aspect: u32,
        buffer: u32,
        offset: f64,
        bytes_per_row: u32,
        rows_per_image: u32,
        w: u32,
        h: u32,
        depth: u32,
    );
    fn buffer_map(buffer: u32, write: u32, offset: f64, size: f64, token: u32);
    fn buffer_read(buffer: u32, offset: f64, ptr: *mut u8, len: usize);
    fn buffer_unmap(buffer: u32);
    fn compute_pipeline_create(
        layout: u32,
        module: u32,
        entry: *const u8,
        entry_len: usize,
        constants: *const u32,
        label: *const u8,
        label_len: usize,
    ) -> u32;
    fn compute_pass_begin(encoder: u32) -> u32;
    fn dispatch(x: u32, y: u32, z: u32);
    fn copy_buffer_to_buffer(
        encoder: u32,
        from: u32,
        from_offset: f64,
        to: u32,
        to_offset: f64,
        size: f64,
    );
    fn canvas_configure(
        format: u32,
        usage: u32,
        alpha: u32,
        views: *const u32,
        view_count: u32,
        width: u32,
        height: u32,
    );
    fn canvas_texture() -> u32;
    fn canvas_width() -> u32;
}

const COMPUTE: &str = "
@group(0) @binding(0) var<storage, read_write> d: array<u32>;
@compute @workgroup_size(4) fn main(@builtin(global_invocation_id) id: vec3<u32>) { d[id.x] = d[id.x] * 3u + id.x; }";

static mut SUMS: [u32; 4] = [0; 4];
static mut COMPUTE_HANDLES: [u32; 6] = [0; 6];
static mut COMPUTE_RESULT: i32 = 0;

/// A compute pass over a storage buffer, read back. The answer comes with token 8.
#[no_mangle]
pub unsafe extern "C" fn start_compute() {
    let (label, label_len) = text("smoke compute");
    let (code, code_len) = text(COMPUTE);
    let shader = shader_create(code, code_len, label, label_len);
    // binding 0: a storage buffer for the compute stage.
    let layout_entries = [0u32, 4, 0, 1, 0, 16, 0, 0];
    let group_layout = bind_group_layout_create(layout_entries.as_ptr(), 1);
    let data = buffer_create(16.0, 0x80 | 0x08 | 0x04, 0, label, label_len);
    let values = [10u32, 20, 30, 40];
    write_buffer(data, 0.0, values.as_ptr().cast(), 16);
    let group_entries = [0u32, data, 0, 0];
    let group = bind_group_create(group_layout, group_entries.as_ptr(), 1);
    let layouts = [group_layout];
    let pipeline_layout = pipeline_layout_create(layouts.as_ptr(), 1);
    let (entry, entry_len) = text("main");
    let pipeline = compute_pipeline_create(
        pipeline_layout,
        shader,
        entry,
        entry_len,
        [0u32].as_ptr(),
        label,
        label_len,
    );
    let readback = buffer_create(16.0, 0x08 | 0x01, 0, label, label_len);
    let encoder = encoder_begin();
    let pass = compute_pass_begin(encoder);
    set_pipeline(pipeline);
    set_bind_group(0, group);
    dispatch(1, 1, 1);
    pass_end(pass);
    copy_buffer_to_buffer(encoder, data, 0.0, readback, 0.0, 16.0);
    encoder_finish(encoder);
    submit(&encoder, 1);
    drop(encoder);
    buffer_map(readback, 0, 0.0, 16.0, 8);
    *core::ptr::addr_of_mut!(COMPUTE_HANDLES) =
        [shader, group_layout, data, group, pipeline_layout, readback];
    drop(pipeline);
}

/// Clears the canvas to a colour through its current texture. Returns the canvas's width.
#[no_mangle]
pub unsafe extern "C" fn show() -> u32 {
    canvas_configure(22, 0x10, 0, std::ptr::null(), 0, 0, 0); // bgra8unorm, a render target, opaque
    let texture = canvas_texture();
    let view = texture_view_create(texture, 0, 0, 0, 0, 0, 0, 0);
    let pass: [u32; 18] = [
        1,
        0,
        2,
        0,
        0,
        0,
        2,
        0,
        0,
        0,
        view,
        0,
        1,
        0,
        0.125f32.to_bits(),
        0.4375f32.to_bits(),
        0.875f32.to_bits(),
        1.0f32.to_bits(),
    ];
    let encoder = encoder_begin();
    let pass = render_pass_begin(encoder, pass.as_ptr());
    pass_end(pass);
    encoder_finish(encoder);
    submit(&encoder, 1);
    drop(encoder);
    drop(view);
    drop(texture);
    canvas_width()
}

#[no_mangle]
pub unsafe extern "C" fn compute_result() -> i32 {
    COMPUTE_RESULT
}

// Indices into the lists of bloom_gpu.js.
const RGBA8: u32 = 17;
const DEPTH32: u32 = 41;
const FLOAT32X2: u32 = 28;
const SIZE: u32 = 64;
const ROW: u32 = 256; // 64 pixels of 4 bytes

const SHADER: &str = "
struct U { color: vec4<f32> }
@group(0) @binding(0) var<uniform> u: U;
@vertex fn vs(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 0.5, 1.0); }
@fragment fn fs() -> @location(0) vec4<f32> { return u.color; }";

static mut PIXELS: [u8; (ROW * SIZE) as usize] = [0; (ROW * SIZE) as usize];
static mut HANDLES: [u32; 13] = [0; 13];
static mut RESULT: i32 = 0;

unsafe fn text(s: &str) -> (*const u8, usize) {
    (s.as_ptr(), s.len())
}

/// Draws and asks for the read-back. The answer comes to `bloom_gpu_mapped`.
#[no_mangle]
pub unsafe extern "C" fn start() {
    let (label, label_len) = text("smoke");
    let target = texture_create(SIZE, SIZE, 1, 1, 1, 1, RGBA8, 0x10 | 0x01, label, label_len);
    let depth = texture_create(SIZE, SIZE, 1, 1, 1, 1, DEPTH32, 0x10, label, label_len);
    let target_view = texture_view_create(target, 0, 0, 0, 0, 0, 0, 0);
    let depth_view = texture_view_create(depth, 0, 0, 0, 0, 0, 0, 0);
    let (code, code_len) = text(SHADER);
    let shader = shader_create(code, code_len, label, label_len);

    // binding 0: a uniform buffer for the fragment stage, at least 16 bytes.
    let layout_entries = [0u32, 2, 0, 0, 0, 16, 0, 0];
    let group_layout = bind_group_layout_create(layout_entries.as_ptr(), 1);
    let uniform = buffer_create(16.0, 0x40 | 0x08, 0, label, label_len);
    let color = [1.0f32, 0.5, 0.25, 1.0];
    write_buffer(uniform, 0.0, color.as_ptr().cast(), 16);
    let group_entries = [0u32, uniform, 0, 0];
    let group = bind_group_create(group_layout, group_entries.as_ptr(), 1);
    let layouts = [group_layout];
    let pipeline_layout = pipeline_layout_create(layouts.as_ptr(), 1);

    let (vs, vs_len) = text("vs");
    let (fs, fs_len) = text("fs");
    let pipeline_record: [u32; 53] = [
        label as u32,
        label_len as u32,
        pipeline_layout,
        shader,
        vs as u32,
        vs_len as u32,
        shader,
        fs as u32,
        fs_len as u32,
        3,
        0,
        0,
        0, // triangle list, counter-clockwise, no culling, no strip format
        1,
        0xFFFF_FFFF,
        0, // one sample
        1,
        8,
        0,
        1,
        FLOAT32X2,
        0,
        0, // one vertex buffer: stride 8, per vertex, one attribute
        1,
        RGBA8 + 1,
        0xF,
        1,
        4,
        5,
        0,
        1,
        5,
        0, // one target, blended: source alpha over
        0,
        0, // no constants for either stage
        DEPTH32 + 1,
        1,
        8,
        8,
        0,
        0,
        0,
        8,
        0,
        0,
        0,
        0xFF,
        0xFF,
        0,
        0,
        0, // depth written, always passing
        0,
        0,
    ];
    let pipeline = render_pipeline_create(pipeline_record.as_ptr());

    // A triangle over the lower left half: (-1,-1), (1,-1), (-1,1).
    let vertices = [-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0];
    let indices = [0u16, 1, 2, 0];
    let vertex_buffer = buffer_create(24.0, 0x20 | 0x08, 0, label, label_len);
    let index_buffer = buffer_create(8.0, 0x10 | 0x08, 0, label, label_len);
    write_buffer(vertex_buffer, 0.0, vertices.as_ptr().cast(), 24);
    write_buffer(index_buffer, 0.0, indices.as_ptr().cast(), 8);
    let readback = buffer_create((ROW * SIZE) as f64, 0x08 | 0x01, 0, label, label_len);

    let pass: [u32; 18] = [
        1,
        depth_view,
        1,
        0,
        1.0f32.to_bits(),
        0,
        2,
        0,
        0,
        0,
        target_view,
        0,
        1,
        0,
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    ];
    let encoder = encoder_begin();
    let pass = render_pass_begin(encoder, pass.as_ptr());
    set_pipeline(pipeline);
    set_bind_group(0, group);
    set_vertex_buffer(0, vertex_buffer, 0.0, 0.0);
    set_index_buffer(index_buffer, 0, 0.0, 0.0);
    draw_indexed(3, 1, 0, 0, 0);
    pass_end(pass);
    copy_texture_to_buffer(
        encoder, target, 0, 0, 0, 0, 0, readback, 0.0, ROW, SIZE, SIZE, SIZE, 1,
    );
    encoder_finish(encoder);
    submit(&encoder, 1);
    drop(encoder);
    buffer_map(readback, 0, 0.0, (ROW * SIZE) as f64, 7);
    *core::ptr::addr_of_mut!(HANDLES) = [
        target,
        depth,
        target_view,
        depth_view,
        shader,
        group_layout,
        uniform,
        group,
        pipeline_layout,
        pipeline,
        vertex_buffer,
        readback,
        index_buffer,
    ];
}

/// 1: the picture is the expected one. Negative: which check failed.
#[no_mangle]
pub unsafe extern "C" fn bloom_gpu_mapped(token: u32, ok: u32) {
    if token == 8 {
        let readback = COMPUTE_HANDLES[5];
        let sums = &mut *core::ptr::addr_of_mut!(SUMS);
        buffer_read(readback, 0.0, sums.as_mut_ptr().cast(), 16);
        buffer_unmap(readback);
        COMPUTE_RESULT = if ok == 1 && *sums == [30, 61, 92, 123] {
            1
        } else {
            -1
        };
        for handle in *core::ptr::addr_of!(COMPUTE_HANDLES) {
            drop(handle);
        }
        return;
    }
    let result = &mut *core::ptr::addr_of_mut!(RESULT);
    if token != 7 || ok != 1 {
        *result = -1;
        return;
    }
    let readback = HANDLES[11];
    let pixels = &mut *core::ptr::addr_of_mut!(PIXELS);
    buffer_read(readback, 0.0, pixels.as_mut_ptr(), pixels.len());
    buffer_unmap(readback);
    let at = |x: u32, y: u32| -> [u8; 4] {
        let i = (y * ROW + x * 4) as usize;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    };
    // Row 0 is the top. The triangle covers the lower left; the clear colour is blue.
    let inside = at(8, 56);
    let outside = at(56, 8);
    *result = if inside != [255, 128, 64, 255] {
        -2
    } else if outside != [0, 0, 255, 255] {
        -3
    } else {
        1
    };
    for handle in *core::ptr::addr_of!(HANDLES) {
        drop(handle);
    }
}

#[no_mangle]
pub unsafe extern "C" fn result() -> i32 {
    RESULT
}

#[no_mangle]
pub unsafe extern "C" fn pixel(x: u32, y: u32) -> u32 {
    let pixels = &*core::ptr::addr_of!(PIXELS);
    let i = (y * ROW + x * 4) as usize;
    u32::from_le_bytes([pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]])
}
