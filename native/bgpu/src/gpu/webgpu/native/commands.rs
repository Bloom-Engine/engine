//! Recording: one call into the browser per command, as it is given. Nothing is kept here but
//! which pass the browser's side is pointed at, so that a draw carries no handle.

use super::super::super::totals;
use super::super::imports;
use super::core::Handle;
use super::names;
use super::{
    BindGroup, Buffer, BufferSlice, CommandEncoderDescriptor, ComputePassDescriptor,
    ComputePipeline, Device, Extent3d, IndexFormat, QuerySetDescriptor, RenderPipeline,
    TexelCopyBufferInfo, TexelCopyTextureInfo,
};
use crate::gpu::{LoadOp, RenderTargets, StoreOp, MAX_COLOR_TARGETS};
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// The pass the JavaScript side sends pass commands to.
static CURRENT: AtomicU32 = AtomicU32::new(0);

#[inline(always)]
fn select(pass: u32) {
    if CURRENT.load(Relaxed) != pass {
        CURRENT.store(pass, Relaxed);
        unsafe { imports::pass_select(pass) };
    }
}

#[derive(Debug)]
pub struct CommandEncoder(Handle);

/// The encoder's place in the browser's table, holding the finished commands.
#[derive(Debug)]
pub struct CommandBuffer(Handle);

impl CommandBuffer {
    pub(super) fn handle(&self) -> u32 {
        self.0 .0
    }
}

/// A set of timestamp queries, the browser's `GPUQuerySet`.
#[derive(Debug)]
pub struct QuerySet(Handle);

impl QuerySet {
    /// WebGPU's `destroy`. Marks nothing and frees nothing early, with or without
    /// `Validation::Full`: the queries go with the last handle, after the work that writes them.
    /// A layer keeps the handle and refuses later use itself.
    pub fn destroy(&self) {}
}

/// Where the next pass begun writes its timestamps (bloom_gpu.js keeps it until then).
fn pass_timestamps(set: &QuerySet, beginning: Option<u32>, end: Option<u32>) {
    let none = u32::MAX;
    unsafe { imports::pass_timestamps(set.0 .0, beginning.unwrap_or(none), end.unwrap_or(none)) };
}

#[derive(Debug)]
pub struct RenderPass<'encoder> {
    pass: u32,
    drawn: totals::Drawn,
    _encoder: std::marker::PhantomData<&'encoder mut CommandEncoder>,
}

#[derive(Debug)]
pub struct ComputePass<'encoder> {
    pass: u32,
    _encoder: std::marker::PhantomData<&'encoder mut CommandEncoder>,
}

impl Device {
    pub fn create_command_encoder(&self, _: &CommandEncoderDescriptor<'_>) -> CommandEncoder {
        CommandEncoder(Handle(unsafe { imports::encoder_begin() }))
    }

    /// Timestamp and occlusion queries: a browser has no others.
    pub fn create_query_set(&self, desc: &QuerySetDescriptor<'_>) -> QuerySet {
        let ty = match desc.ty {
            crate::gpu::QueryType::Timestamp => 0,
            crate::gpu::QueryType::Occlusion => 1,
            other => panic!("gpu: no {other:?} query sets in a browser"),
        };
        let (label, len) = super::core::label(desc.label);
        QuerySet(Handle(unsafe {
            imports::query_set_create(ty, desc.count, label, len)
        }))
    }
}

fn load_of<V>(load: &LoadOp<V>) -> u32 {
    match load {
        LoadOp::Load => 0,
        LoadOp::Clear(_) => 1,
    }
}

fn store_of(store: StoreOp) -> u32 {
    match store {
        StoreOp::Store => 0,
        StoreOp::Discard => 1,
    }
}

impl CommandEncoder {
    #[inline(always)]
    fn handle(&self) -> u32 {
        self.0 .0
    }

    pub fn finish(self) -> CommandBuffer {
        unsafe { imports::encoder_finish(self.handle()) };
        CommandBuffer(self.0)
    }

    /// A pass with occlusion queries in `queries` (WebGPU's `occlusionQuerySet`).
    pub fn begin_render_occluded(
        &mut self,
        targets: &RenderTargets<'_>,
        queries: &QuerySet,
    ) -> RenderPass<'_> {
        unsafe { imports::pass_occlusion(queries.0 .0) };
        self.begin_render(targets)
    }

    /// The record `render_pass_begin` of bloom_gpu.js reads.
    pub fn begin_render(&mut self, targets: &RenderTargets<'_>) -> RenderPass<'_> {
        let mut record = [0u32; 10 + 8 * MAX_COLOR_TARGETS];
        record[0] = targets.color.len() as u32;
        if let Some(depth) = &targets.depth {
            let format = depth.view.texture().format();
            record[1] = depth.view.handle();
            // 2: the format has no such aspect.
            if format.has_depth_aspect() {
                record[2] = load_of(&depth.load);
                record[3] = store_of(depth.store);
                if let LoadOp::Clear(value) = depth.load {
                    record[4] = value.to_bits();
                }
                // depthReadOnly, which bloom_gpu.js gives without the load and store.
                record[5] = depth.depth_read_only as u32;
            } else {
                record[2] = 2;
            }
            // 6: the format has no such aspect.
            if format.has_stencil_aspect() {
                let (load, store) = depth.stencil_ops();
                record[6] = load_of(&load);
                record[7] = store_of(store);
                if let LoadOp::Clear(value) = load {
                    record[8] = value;
                }
                record[9] = depth.stencil_read_only as u32;
            } else {
                record[6] = 2;
            }
        }
        for (target, words) in targets.color.iter().zip(record[10..].chunks_exact_mut(8)) {
            let Some(target) = target else { continue };
            words[0] = target.view.handle();
            words[1] = target.resolve_target.map_or(0, |view| view.handle());
            words[2] = load_of(&target.load);
            words[3] = store_of(target.store);
            if let LoadOp::Clear(color) = target.load {
                words[4] = (color.r as f32).to_bits();
                words[5] = (color.g as f32).to_bits();
                words[6] = (color.b as f32).to_bits();
                words[7] = (color.a as f32).to_bits();
            }
        }
        if let Some(writes) = &targets.timestamps {
            pass_timestamps(
                writes.query_set,
                writes.beginning_of_pass_write_index,
                writes.end_of_pass_write_index,
            );
        }
        let pass = unsafe { imports::render_pass_begin(self.handle(), record.as_ptr()) };
        CURRENT.store(pass, Relaxed);
        RenderPass {
            pass,
            drawn: totals::Drawn::labelled(targets.label),
            _encoder: std::marker::PhantomData,
        }
    }

    pub fn begin_compute_pass(&mut self, desc: &ComputePassDescriptor<'_>) -> ComputePass<'_> {
        if let Some(writes) = &desc.timestamp_writes {
            pass_timestamps(
                writes.query_set,
                writes.beginning_of_pass_write_index,
                writes.end_of_pass_write_index,
            );
        }
        let pass = unsafe { imports::compute_pass_begin(self.handle()) };
        CURRENT.store(pass, Relaxed);
        totals::compute_pass();
        ComputePass {
            pass,
            _encoder: std::marker::PhantomData,
        }
    }

    pub fn copy_buffer_to_buffer(
        &mut self,
        from: &Buffer,
        from_at: u64,
        to: &Buffer,
        to_at: u64,
        size: impl Into<Option<u64>>,
    ) {
        let size = size.into().unwrap_or(from.size() - from_at);
        unsafe {
            imports::copy_buffer_to_buffer(
                self.handle(),
                from.handle(),
                from_at as f64,
                to.handle(),
                to_at as f64,
                size as f64,
            )
        };
    }

    pub fn copy_buffer_to_texture(
        &mut self,
        from: TexelCopyBufferInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        unsafe {
            imports::copy_buffer_to_texture(
                self.handle(),
                from.buffer.handle(),
                from.layout.offset as f64,
                from.layout.bytes_per_row.unwrap_or(0),
                from.layout.rows_per_image.unwrap_or(0),
                to.texture.handle(),
                to.mip_level,
                to.origin.x,
                to.origin.y,
                to.origin.z,
                names::aspect(to.aspect),
                size.width,
                size.height,
                size.depth_or_array_layers,
            )
        };
    }

    pub fn copy_texture_to_buffer(
        &mut self,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyBufferInfo<'_>,
        size: Extent3d,
    ) {
        unsafe {
            imports::copy_texture_to_buffer(
                self.handle(),
                from.texture.handle(),
                from.mip_level,
                from.origin.x,
                from.origin.y,
                from.origin.z,
                names::aspect(from.aspect),
                to.buffer.handle(),
                to.layout.offset as f64,
                to.layout.bytes_per_row.unwrap_or(0),
                to.layout.rows_per_image.unwrap_or(0),
                size.width,
                size.height,
                size.depth_or_array_layers,
            )
        };
    }

    pub fn copy_texture_to_texture(
        &mut self,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        let side = |info: &TexelCopyTextureInfo<'_>| {
            [
                info.texture.handle(),
                info.mip_level,
                info.origin.x,
                info.origin.y,
                info.origin.z,
                names::aspect(info.aspect),
            ]
        };
        let (from, to) = (side(&from), side(&to));
        let record = [
            from[0],
            from[1],
            from[2],
            from[3],
            from[4],
            from[5],
            to[0],
            to[1],
            to[2],
            to[3],
            to[4],
            to[5],
            size.width,
            size.height,
            size.depth_or_array_layers,
        ];
        unsafe { imports::copy_texture_to_texture(self.handle(), record.as_ptr()) };
    }

    pub fn clear_buffer(&mut self, buffer: &Buffer, at: u64, size: Option<u64>) {
        unsafe {
            imports::clear_buffer(
                self.handle(),
                buffer.handle(),
                at as f64,
                size.unwrap_or(0) as f64,
            )
        };
    }

    pub fn push_debug_group(&mut self, _label: &str) {}

    pub fn pop_debug_group(&mut self) {}

    pub fn resolve_query_set(
        &mut self,
        set: &QuerySet,
        queries: Range<u32>,
        to: &Buffer,
        offset: u64,
    ) {
        unsafe {
            imports::resolve_query_set(
                self.handle(),
                set.0 .0,
                queries.start,
                queries.end - queries.start,
                to.handle(),
                offset as f64,
            )
        };
    }
}

impl Drop for RenderPass<'_> {
    fn drop(&mut self) {
        unsafe { imports::pass_end(self.pass) };
        CURRENT.store(0, Relaxed);
    }
}

impl Drop for ComputePass<'_> {
    fn drop(&mut self) {
        unsafe { imports::pass_end(self.pass) };
        CURRENT.store(0, Relaxed);
    }
}

#[inline(always)]
fn bind(pass: u32, index: u32, group: Option<&BindGroup>, offsets: &[u32]) {
    let Some(group) = group else { return };
    select(pass);
    match offsets.is_empty() {
        true => unsafe { imports::set_bind_group(index, group.handle()) },
        false => unsafe {
            imports::set_bind_group_offsets(
                index,
                group.handle(),
                offsets.as_ptr(),
                offsets.len() as u32,
            )
        },
    }
}

impl RenderPass<'_> {
    #[inline(always)]
    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        bind(self.pass, index, group.into(), offsets);
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        select(self.pass);
        unsafe { imports::set_pipeline(pipeline.handle()) };
    }

    #[inline(always)]
    pub fn set_vertex_buffer(&mut self, slot: u32, part: BufferSlice<'_>) {
        select(self.pass);
        unsafe {
            imports::set_vertex_buffer(
                slot,
                part.buffer.handle(),
                part.offset as f64,
                part.size as f64,
            )
        };
    }

    #[inline(always)]
    pub fn set_index_buffer(&mut self, part: BufferSlice<'_>, format: IndexFormat) {
        select(self.pass);
        unsafe {
            imports::set_index_buffer(
                part.buffer.handle(),
                names::index_format(format),
                part.offset as f64,
                part.size as f64,
            )
        };
    }

    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, near: f32, far: f32) {
        select(self.pass);
        unsafe { imports::set_viewport(x, y, w, h, near, far) };
    }

    pub fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        select(self.pass);
        unsafe { imports::set_scissor(x, y, w, h) };
    }

    pub fn set_stencil_reference(&mut self, reference: u32) {
        select(self.pass);
        unsafe { imports::set_stencil_reference(reference) };
    }

    pub fn begin_occlusion_query(&mut self, index: u32) {
        select(self.pass);
        unsafe { imports::begin_occlusion_query(index) };
    }

    pub fn end_occlusion_query(&mut self) {
        select(self.pass);
        unsafe { imports::end_occlusion_query() };
    }

    pub fn set_blend_constant(&mut self, color: crate::gpu::Color) {
        select(self.pass);
        unsafe { imports::set_blend_constant(color.r, color.g, color.b, color.a) };
    }

    #[inline(always)]
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        select(self.pass);
        self.drawn.draw(&vertices, &instances);
        unsafe {
            imports::draw(
                vertices.len() as u32,
                instances.len() as u32,
                vertices.start,
                instances.start,
            )
        };
    }

    #[inline(always)]
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        select(self.pass);
        self.drawn.draw(&indices, &instances);
        unsafe {
            imports::draw_indexed(
                indices.len() as u32,
                instances.len() as u32,
                indices.start,
                base_vertex,
                instances.start,
            )
        };
    }

    pub fn draw_indirect(&mut self, arguments: &Buffer, at: u64) {
        select(self.pass);
        self.drawn.indirect();
        unsafe { imports::draw_indirect(arguments.handle(), at as f64) };
    }

    pub fn draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64) {
        select(self.pass);
        self.drawn.indirect();
        unsafe { imports::draw_indexed_indirect(arguments.handle(), at as f64) };
    }

    /// The browser draws one set of arguments a call: the others are further calls.
    pub fn multi_draw_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        for n in 0..count as u64 {
            self.draw_indirect(arguments, at + n * 16);
        }
    }

    pub fn multi_draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        for n in 0..count as u64 {
            self.draw_indexed_indirect(arguments, at + n * 20);
        }
    }

    pub fn multi_draw_indirect_count(&mut self, _: &Buffer, _: u64, _: &Buffer, _: u64, _: u32) {
        panic!("gpu: the browser takes no draw count from the GPU")
    }

    pub fn multi_draw_indexed_indirect_count(
        &mut self,
        _: &Buffer,
        _: u64,
        _: &Buffer,
        _: u64,
        _: u32,
    ) {
        panic!("gpu: the browser takes no draw count from the GPU")
    }
}

impl ComputePass<'_> {
    #[inline(always)]
    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        bind(self.pass, index, group.into(), offsets);
    }

    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        select(self.pass);
        unsafe { imports::set_pipeline(pipeline.handle()) };
    }

    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        select(self.pass);
        unsafe { imports::dispatch(x, y, z) };
    }

    pub fn dispatch_workgroups_indirect(&mut self, arguments: &Buffer, at: u64) {
        select(self.pass);
        unsafe { imports::dispatch_indirect(arguments.handle(), at as f64) };
    }
}
