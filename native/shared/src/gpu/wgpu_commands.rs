//! Recording: the encoder and its passes. Each is wgpu's object and nothing
//! else, each method is wgpu's call and nothing else. There is no `Deref`:
//! what is listed here is all a native backend has to record.

#![cfg_attr(bloom_hybrid, allow(dead_code))]

use super::targets::MAX_COLOR_TARGETS;
use super::Extent3d;
use super::{wgpu_textures, TexelCopyTextureInfo};
use super::{wgpu_vocab, BlasBuildEntry, Tlas};
use super::{
    BindGroup, Buffer, BufferSlice, ColorTarget, ComputePipeline, Device, LoadOp, RenderPipeline,
    RenderTargets, StoreOp,
};
use super::{CommandEncoderDescriptor, IndexFormat, TexelCopyBufferInfo};
use super::{ComputePassDescriptor, QuerySet};
use std::ops::Range;

#[derive(Debug)]
#[repr(transparent)]
pub struct CommandBuffer(pub(super) ::wgpu::CommandBuffer);

#[derive(Debug)]
#[repr(transparent)]
pub struct CommandEncoder(::wgpu::CommandEncoder);

/// Draws into targets until it is dropped.
#[derive(Debug)]
#[repr(transparent)]
pub struct RenderPass<'encoder>(::wgpu::RenderPass<'encoder>);

/// Dispatches until it is dropped.
#[derive(Debug)]
#[repr(transparent)]
pub struct ComputePass<'encoder>(::wgpu::ComputePass<'encoder>);

// Passes may be recorded on other threads. Not in a browser, whose objects stay
// on the thread that made them.
#[cfg(not(target_arch = "wasm32"))]
const _: () = {
    const fn movable<T: Send>() {}
    movable::<CommandEncoder>();
    movable::<RenderPass<'static>>();
    movable::<ComputePass<'static>>();
};

#[cfg(not(bloom_hybrid))]
impl Device {
    #[inline(always)]
    pub fn create_command_encoder(&self, desc: &CommandEncoderDescriptor<'_>) -> CommandEncoder {
        CommandEncoder::new(self, desc)
    }
}

/// Methods that are wgpu's of the same name.
macro_rules! forward {
    ($($(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),* $(,)?);)*) => {
        $($(#[$doc])*
        #[inline(always)]
        pub fn $name(&mut self, $($arg: $ty),*) {
            self.0.$name($($arg),*);
        })*
    };
}

#[inline(always)]
fn operations<V, W>(
    load: LoadOp<V>,
    store: StoreOp,
    clear: impl FnOnce(V) -> W,
) -> ::wgpu::Operations<W> {
    ::wgpu::Operations {
        load: match load {
            LoadOp::Clear(value) => ::wgpu::LoadOp::Clear(clear(value)),
            LoadOp::Load => ::wgpu::LoadOp::Load,
        },
        store: match store {
            StoreOp::Store => ::wgpu::StoreOp::Store,
            StoreOp::Discard => ::wgpu::StoreOp::Discard,
        },
    }
}

#[inline(always)]
fn color_attachment<'a>(target: &ColorTarget<'a>) -> ::wgpu::RenderPassColorAttachment<'a> {
    ::wgpu::RenderPassColorAttachment {
        view: &target.view.0,
        depth_slice: None,
        resolve_target: None,
        ops: operations(target.load, target.store, wgpu_vocab::color),
    }
}

impl CommandEncoder {
    #[inline(always)]
    pub(super) fn new(device: &Device, desc: &CommandEncoderDescriptor<'_>) -> Self {
        Self(
            device
                .wgpu()
                .create_command_encoder(&wgpu_vocab::encoder(desc)),
        )
    }

    /// Tells `graph_check` where a step begins.
    #[cfg(feature = "graph-check")]
    pub fn mark(&mut self, text: &str) {
        self.0.insert_debug_marker(text);
    }

    #[inline(always)]
    pub fn finish(self) -> CommandBuffer {
        CommandBuffer(self.0.finish())
    }

    #[inline]
    pub fn begin_render(&mut self, targets: &RenderTargets<'_>) -> RenderPass<'_> {
        let mut color = [const { None }; MAX_COLOR_TARGETS];
        for (slot, target) in color.iter_mut().zip(targets.color) {
            *slot = target.as_ref().map(color_attachment);
        }
        RenderPass(self.0.begin_render_pass(&::wgpu::RenderPassDescriptor {
            label: targets.label,
            color_attachments: &color[..targets.color.len()],
            depth_stencil_attachment: targets.depth.as_ref().map(|depth| {
                ::wgpu::RenderPassDepthStencilAttachment {
                    view: &depth.view.0,
                    depth_ops: Some(operations(depth.load, depth.store, |depth| depth)),
                    stencil_ops: None,
                }
            }),
            timestamp_writes: targets.timestamps.as_ref().map(|writes| {
                ::wgpu::RenderPassTimestampWrites {
                    query_set: &writes.query_set.0,
                    beginning_of_pass_write_index: writes.beginning_of_pass_write_index,
                    end_of_pass_write_index: writes.end_of_pass_write_index,
                }
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    #[inline(always)]
    pub fn begin_compute_pass(&mut self, desc: &ComputePassDescriptor<'_>) -> ComputePass<'_> {
        ComputePass(self.0.begin_compute_pass(&::wgpu::ComputePassDescriptor {
            label: desc.label,
            timestamp_writes: desc.timestamp_writes.as_ref().map(|writes| {
                ::wgpu::ComputePassTimestampWrites {
                    query_set: &writes.query_set.0,
                    beginning_of_pass_write_index: writes.beginning_of_pass_write_index,
                    end_of_pass_write_index: writes.end_of_pass_write_index,
                }
            }),
        }))
    }

    #[inline(always)]
    /// The meshes first, then the scene.
    pub fn build_acceleration_structures<'a>(
        &mut self,
        meshes: impl IntoIterator<Item = BlasBuildEntry<'a>>,
        scene: &Tlas,
    ) {
        let meshes: Vec<_> = meshes.into_iter().collect();
        let sizes: Vec<_> = meshes.iter().map(BlasBuildEntry::wgpu_sizes).collect();
        let meshes: Vec<_> = meshes.iter().zip(&sizes).map(|(m, s)| m.wgpu(s)).collect();
        self.0.build_acceleration_structures(&meshes, [&scene.0]);
    }

    #[inline(always)]
    pub fn copy_buffer_to_texture(
        &mut self,
        from: TexelCopyBufferInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        self.0.copy_buffer_to_texture(
            wgpu_vocab::buffer_copy(from),
            wgpu_textures::copy(to),
            wgpu_vocab::extent(size),
        );
    }

    #[inline(always)]
    pub fn copy_texture_to_buffer(
        &mut self,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyBufferInfo<'_>,
        size: Extent3d,
    ) {
        self.0.copy_texture_to_buffer(
            wgpu_textures::copy(from),
            wgpu_vocab::buffer_copy(to),
            wgpu_vocab::extent(size),
        );
    }

    #[inline(always)]
    pub fn copy_texture_to_texture(
        &mut self,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        self.0.copy_texture_to_texture(
            wgpu_textures::copy(from),
            wgpu_textures::copy(to),
            wgpu_vocab::extent(size),
        );
    }

    forward! {
        fn copy_buffer_to_buffer(from: &Buffer, from_at: u64, to: &Buffer, to_at: u64, size: u64);
        /// Fill with zeros, to the end if there is no size.
        fn clear_buffer(buffer: &Buffer, at: u64, size: Option<u64>);
        fn push_debug_group(label: &str);
        fn pop_debug_group();
    }

    #[inline(always)]
    pub fn resolve_query_set(
        &mut self,
        set: &QuerySet,
        queries: Range<u32>,
        to: &Buffer,
        to_at: u64,
    ) {
        self.0.resolve_query_set(&set.0, queries, to, to_at);
    }
}

impl<'encoder> RenderPass<'encoder> {
    #[inline(always)]
    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        let group = group.into().map(|group| &group.0);
        self.0.set_bind_group(index, group, offsets);
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        self.0.set_pipeline(&pipeline.0);
    }

    #[inline(always)]
    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: BufferSlice<'_>) {
        self.0.set_vertex_buffer(slot, buffer.0);
    }

    #[inline(always)]
    pub fn set_index_buffer(&mut self, buffer: BufferSlice<'_>, format: IndexFormat) {
        self.0
            .set_index_buffer(buffer.0, wgpu_vocab::index_format(format));
    }

    forward! {
        fn set_viewport(x: f32, y: f32, w: f32, h: f32, min_depth: f32, max_depth: f32);
        fn set_scissor_rect(x: u32, y: u32, w: u32, h: u32);
        fn draw(vertices: Range<u32>, instances: Range<u32>);
        fn draw_indexed(indices: Range<u32>, base_vertex: i32, instances: Range<u32>);
        fn draw_indirect(arguments: &Buffer, at: u64);
        fn draw_indexed_indirect(arguments: &Buffer, at: u64);
        fn multi_draw_indirect(arguments: &Buffer, at: u64, count: u32);
        fn multi_draw_indexed_indirect(arguments: &Buffer, at: u64, count: u32);
        /// As many draws as `counter` holds at `counter_at`, at most `max`.
        fn multi_draw_indirect_count(
            arguments: &Buffer,
            at: u64,
            counter: &Buffer,
            counter_at: u64,
            max: u32,
        );
        fn multi_draw_indexed_indirect_count(
            arguments: &Buffer,
            at: u64,
            counter: &Buffer,
            counter_at: u64,
            max: u32,
        );
    }
}

impl<'encoder> ComputePass<'encoder> {
    #[inline(always)]
    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        let group = group.into().map(|group| &group.0);
        self.0.set_bind_group(index, group, offsets);
    }

    /// Tells `graph_check` where a step begins.
    #[cfg(feature = "graph-check")]
    pub fn mark(&mut self, text: &str) {
        self.0.insert_debug_marker(text);
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        self.0.set_pipeline(&pipeline.0);
    }

    forward! {
        fn dispatch_workgroups(x: u32, y: u32, z: u32);
        fn dispatch_workgroups_indirect(arguments: &Buffer, at: u64);
    }
}
