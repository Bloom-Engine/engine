//! Recording: the encoder and its passes. Each is wgpu's object and nothing
//! else, each method is wgpu's call and nothing else. There is no `Deref`:
//! what is listed here is all a native backend has to record.

use super::targets::MAX_COLOR_TARGETS;
use super::{ColorTarget, Device, LoadOp, RenderTargets, StoreOp};
use ::wgpu::{
    BindGroup, BlasBuildEntry, Buffer, CommandBuffer, CommandEncoderDescriptor,
    ComputePassDescriptor, ComputePipeline, Extent3d, IndexFormat, QuerySet, RenderPipeline,
    TexelCopyBufferInfo, TexelCopyTextureInfo, Tlas,
};
use std::ops::Range;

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

impl Device {
    #[inline(always)]
    pub fn create_command_encoder(&self, desc: &CommandEncoderDescriptor<'_>) -> CommandEncoder {
        CommandEncoder(self.wgpu().create_command_encoder(desc))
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
fn operations<V>(load: LoadOp<V>, store: StoreOp) -> ::wgpu::Operations<V> {
    ::wgpu::Operations {
        load: match load {
            LoadOp::Clear(value) => ::wgpu::LoadOp::Clear(value),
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
        view: target.view,
        depth_slice: None,
        resolve_target: None,
        ops: operations(target.load, target.store),
    }
}

impl CommandEncoder {
    #[inline(always)]
    pub fn finish(self) -> CommandBuffer {
        self.0.finish()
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
                    view: depth.view,
                    depth_ops: Some(operations(depth.load, depth.store)),
                    stencil_ops: None,
                }
            }),
            timestamp_writes: targets.timestamps.clone(),
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    #[inline(always)]
    pub fn begin_compute_pass(&mut self, desc: &ComputePassDescriptor<'_>) -> ComputePass<'_> {
        ComputePass(self.0.begin_compute_pass(desc))
    }

    #[inline(always)]
    pub fn build_acceleration_structures<'a>(
        &mut self,
        blas: impl IntoIterator<Item = &'a BlasBuildEntry<'a>>,
        tlas: impl IntoIterator<Item = &'a Tlas>,
    ) {
        self.0.build_acceleration_structures(blas, tlas);
    }

    forward! {
        fn copy_buffer_to_buffer(from: &Buffer, from_at: u64, to: &Buffer, to_at: u64, size: u64);
        fn copy_buffer_to_texture(
            from: TexelCopyBufferInfo<'_>,
            to: TexelCopyTextureInfo<'_>,
            size: Extent3d,
        );
        fn copy_texture_to_buffer(
            from: TexelCopyTextureInfo<'_>,
            to: TexelCopyBufferInfo<'_>,
            size: Extent3d,
        );
        fn copy_texture_to_texture(
            from: TexelCopyTextureInfo<'_>,
            to: TexelCopyTextureInfo<'_>,
            size: Extent3d,
        );
        /// Fill with zeros, to the end if there is no size.
        fn clear_buffer(buffer: &Buffer, at: u64, size: Option<u64>);
        fn push_debug_group(label: &str);
        fn pop_debug_group();
        fn resolve_query_set(set: &QuerySet, queries: Range<u32>, to: &Buffer, to_at: u64);
    }
}

impl<'encoder> RenderPass<'encoder> {
    #[inline(always)]
    pub fn set_bind_group<'a, G>(&mut self, index: u32, group: G, offsets: &[u32])
    where
        Option<&'a BindGroup>: From<G>,
    {
        self.0.set_bind_group(index, group, offsets);
    }

    forward! {
        fn set_pipeline(pipeline: &RenderPipeline);
        fn set_vertex_buffer(slot: u32, buffer: ::wgpu::BufferSlice<'_>);
        fn set_index_buffer(buffer: ::wgpu::BufferSlice<'_>, format: IndexFormat);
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
    pub fn set_bind_group<'a, G>(&mut self, index: u32, group: G, offsets: &[u32])
    where
        Option<&'a BindGroup>: From<G>,
    {
        self.0.set_bind_group(index, group, offsets);
    }

    forward! {
        fn set_pipeline(pipeline: &ComputePipeline);
        fn dispatch_workgroups(x: u32, y: u32, z: u32);
        fn dispatch_workgroups_indirect(arguments: &Buffer, at: u64);
    }
}
