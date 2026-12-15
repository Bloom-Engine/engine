//! The calls into `js/bloom_gpu.js`, which says what each does. Numbers only: an object is its
//! index in that file's table, a name (a format, a filter) its index in that file's lists
//! (`native/names.rs`), a size or an offset an `f64`, which holds every integer a buffer can have.

#[link(wasm_import_module = "bloom_gpu")]
extern "C" {
    pub fn drop(handle: u32);
    pub fn destroy(handle: u32);

    pub fn buffer_create(
        size: f64,
        usage: u32,
        mapped: u32,
        label: *const u8,
        label_len: usize,
    ) -> u32;
    pub fn texture_create(
        width: u32,
        height: u32,
        depth: u32,
        mips: u32,
        samples: u32,
        dimension: u32,
        format: u32,
        usage: u32,
        label: *const u8,
        label_len: usize,
    ) -> u32;
    pub fn texture_view_create(
        texture: u32,
        format: u32,
        dimension: u32,
        aspect: u32,
        base_mip: u32,
        mips: u32,
        base_layer: u32,
        layers: u32,
    ) -> u32;
    pub fn sampler_create(
        u: u32,
        v: u32,
        w: u32,
        mag: u32,
        min: u32,
        mipmap: u32,
        lod_min: f32,
        lod_max: f32,
        compare: u32,
        anisotropy: u32,
    ) -> u32;
    pub fn shader_create(ptr: *const u8, len: usize, label: *const u8, label_len: usize) -> u32;
    pub fn bind_group_layout_create(ptr: *const u32, count: u32) -> u32;
    pub fn bind_group_create(layout: u32, ptr: *const u32, count: u32) -> u32;
    pub fn pipeline_layout_create(ptr: *const u32, count: u32) -> u32;
    pub fn render_pipeline_create(ptr: *const u32) -> u32;
    pub fn compute_pipeline_create(
        layout: u32,
        module: u32,
        entry: *const u8,
        entry_len: usize,
        constants: *const u32,
        label: *const u8,
        label_len: usize,
    ) -> u32;

    pub fn canvas_configure(
        format: u32,
        usage: u32,
        alpha: u32,
        views: *const u32,
        view_count: u32,
        width: u32,
        height: u32,
    );
    pub fn canvas_texture() -> u32;
    pub fn pipeline_bind_group_layout(pipeline: u32, index: u32) -> u32;
    pub fn canvas_format() -> u32;
    pub fn canvas_width() -> u32;
    pub fn canvas_height() -> u32;

    pub fn write_buffer(buffer: u32, offset: f64, ptr: *const u8, len: usize);
    pub fn write_texture(
        texture: u32,
        mip: u32,
        x: u32,
        y: u32,
        z: u32,
        aspect: u32,
        ptr: *const u8,
        len: usize,
        bytes_per_row: u32,
        rows_per_image: u32,
        width: u32,
        height: u32,
        depth: u32,
    );

    pub fn encoder_begin() -> u32;
    pub fn encoder_finish(encoder: u32);
    pub fn submit(ptr: *const u32, count: u32);
    pub fn render_pass_begin(encoder: u32, ptr: *const u32) -> u32;
    pub fn compute_pass_begin(encoder: u32) -> u32;
    pub fn pass_timestamps(set: u32, beginning: u32, end: u32);
    /// `ty`: 0 timestamps, 1 occlusion.
    pub fn query_set_create(ty: u32, count: u32, label: *const u8, label_len: usize) -> u32;
    pub fn pass_occlusion(set: u32);
    pub fn resolve_query_set(
        encoder: u32,
        set: u32,
        first: u32,
        count: u32,
        buffer: u32,
        offset: f64,
    );
    pub fn pass_select(pass: u32);
    pub fn pass_end(pass: u32);
    pub fn set_pipeline(pipeline: u32);
    pub fn set_bind_group(index: u32, group: u32);
    pub fn set_bind_group_offsets(index: u32, group: u32, ptr: *const u32, count: u32);
    pub fn set_vertex_buffer(slot: u32, buffer: u32, offset: f64, size: f64);
    pub fn set_index_buffer(buffer: u32, format: u32, offset: f64, size: f64);
    pub fn set_viewport(x: f32, y: f32, width: f32, height: f32, near: f32, far: f32);
    pub fn set_scissor(x: u32, y: u32, width: u32, height: u32);
    pub fn set_stencil_reference(reference: u32);
    pub fn begin_occlusion_query(index: u32);
    pub fn end_occlusion_query();
    pub fn set_blend_constant(r: f64, g: f64, b: f64, a: f64);
    pub fn draw(vertices: u32, instances: u32, first_vertex: u32, first_instance: u32);
    pub fn draw_indexed(
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    );
    pub fn draw_indirect(buffer: u32, offset: f64);
    pub fn draw_indexed_indirect(buffer: u32, offset: f64);
    pub fn dispatch(x: u32, y: u32, z: u32);
    pub fn dispatch_indirect(buffer: u32, offset: f64);
    pub fn copy_buffer_to_buffer(
        encoder: u32,
        from: u32,
        from_offset: f64,
        to: u32,
        to_offset: f64,
        size: f64,
    );
    pub fn copy_buffer_to_texture(
        encoder: u32,
        buffer: u32,
        offset: f64,
        bytes_per_row: u32,
        rows_per_image: u32,
        texture: u32,
        mip: u32,
        x: u32,
        y: u32,
        z: u32,
        aspect: u32,
        width: u32,
        height: u32,
        depth: u32,
    );
    pub fn copy_texture_to_texture(encoder: u32, ptr: *const u32);
    pub fn clear_buffer(encoder: u32, buffer: u32, offset: f64, size: f64);
    pub fn copy_texture_to_buffer(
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
        width: u32,
        height: u32,
        depth: u32,
    );

    pub fn buffer_map(buffer: u32, write: u32, offset: f64, size: f64, token: u32);
    pub fn buffer_read(buffer: u32, offset: f64, ptr: *mut u8, len: usize);
    pub fn buffer_fill(buffer: u32, offset: f64, ptr: *const u8, len: usize);
    pub fn buffer_unmap(buffer: u32);

    pub fn live(kind: u32) -> f64;
    pub fn limit(ptr: *const u8, len: usize) -> f64;
    pub fn adapter_limit(ptr: *const u8, len: usize) -> f64;
    pub fn features() -> u32;
    pub fn error_scope_push(filter: u32);
    pub fn error_scope_pop();
    /// `device.destroy()`: the browser loses the device with the reason "destroyed".
    pub fn device_destroy();
    /// The length in bytes of the oldest queued error's text; 0 when no error is queued.
    pub fn error_next() -> u32;
    /// Writes that text at `ptr` and removes the error. Its kind: 0 validation, 1 out of memory, 2 internal.
    pub fn error_take(ptr: *mut u8) -> u32;
    /// The oldest entry's kind, without taking it: 3 or 4 is the device's loss.
    pub fn error_kind() -> u32;
    pub fn work_done(token: u32);
}
