//! Recording: the encoder and its passes.

use super::copies::{TexelCopyBufferInfo, TexelCopyTextureInfo};
use super::device::{Open, Shared};
use super::objects::Group;
use super::recorder::{Recorded, Recorder};
use super::{
    BindGroup, Buffer, BufferSlice, ComputePipeline, Device, RenderPipeline,
};
use crate::gpu::targets::{LoadOp, RenderTargets, StoreOp};
use crate::gpu::vulkan::{convert, record};
use crate::gpu::Label;
use ::wgpu::{CommandEncoderDescriptor, Extent3d, IndexFormat, QuerySetDescriptor};
use ash::vk;
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

/// Commands to submit.
#[derive(Debug)]
pub struct CommandBuffer {
    recorded: Option<Recorded>,
    shared: Arc<Shared>,
    open: Open,
}

pub struct CommandEncoder {
    recorder: Option<Recorder>,
    shared: Arc<Shared>,
    open: Open,
}

impl std::fmt::Debug for CommandEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CommandEncoder({:?})", self.shared)
    }
}

impl std::fmt::Debug for Recorded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Recorded({:?})", self.pool.raw)
    }
}

/// Never submitted: its pool is for another.
impl Drop for CommandEncoder {
    fn drop(&mut self) {
        if let Some(recorder) = self.recorder.take() {
            self.shared.unused(recorder.finish());
        }
    }
}

impl Drop for CommandBuffer {
    fn drop(&mut self) {
        if let Some(recorded) = self.recorded.take() {
            self.shared.unused(recorded);
        }
    }
}

impl CommandBuffer {
    pub(super) fn into_parts(mut self) -> (Recorded, Open) {
        let recorded = self.recorded.take().expect("gpu: commands not yet submitted");
        let open = Open::new(&self.shared.core);
        (recorded, std::mem::replace(&mut self.open, open))
    }
}

/// One number per pass, so a bind group is asked for its images once in a pass.
static PASSES: AtomicU64 = AtomicU64::new(1);

pub struct RenderPass<'encoder> {
    pass: ManuallyDrop<record::RenderPass<'encoder>>,
    recorder: &'encoder mut Recorder,
    number: u64,
    /// The parts of images this pass draws to.
    #[cfg(feature = "vulkan-check")]
    attached: Vec<(vk::Image, std::ops::Range<u32>, std::ops::Range<u32>)>,
}

/// How often a pass had a texture bound to a shader that it also draws to (feature `vulkan-check`).
#[cfg(feature = "vulkan-check")]
pub static FEEDBACK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub struct ComputePass<'encoder> {
    pass: record::ComputePass<'encoder>,
    recorder: &'encoder mut Recorder,
    /// What is set, for the layouts each dispatch needs.
    groups: [Option<super::core::Kept<super::counts::Counted<Group>>>; record::MAX_GROUPS],
}

/// Timestamps: not yet.
#[derive(Clone, Debug)]
pub struct QuerySet(());

#[derive(Clone, Debug)]
pub struct RenderPassTimestampWrites<'a> {
    pub query_set: &'a QuerySet,
    pub beginning_of_pass_write_index: Option<u32>,
    pub end_of_pass_write_index: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct ComputePassTimestampWrites<'a> {
    pub query_set: &'a QuerySet,
    pub beginning_of_pass_write_index: Option<u32>,
    pub end_of_pass_write_index: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct ComputePassDescriptor<'a> {
    pub label: Label<'a>,
    pub timestamp_writes: Option<ComputePassTimestampWrites<'a>>,
}

impl Device {
    pub fn create_command_encoder(&self, _: &CommandEncoderDescriptor<'_>) -> CommandEncoder {
        CommandEncoder {
            recorder: Some(self.0.recorder()),
            shared: self.0.clone(),
            open: Open::new(&self.0.core),
        }
    }

    pub fn create_query_set(&self, _: &QuerySetDescriptor<'_>) -> QuerySet {
        panic!("gpu: no timestamps on Vulkan yet")
    }
}

impl CommandEncoder {
    pub(super) fn recorder(&mut self) -> &mut Recorder {
        self.recorder.as_mut().expect("gpu: an encoder not finished")
    }

    pub fn finish(mut self) -> CommandBuffer {
        let recorder = self.recorder.take().expect("gpu: an encoder not finished");
        let open = Open::new(&self.shared.core);
        CommandBuffer {
            recorded: Some(recorder.finish()),
            shared: self.shared.clone(),
            open: std::mem::replace(&mut self.open, open),
        }
    }

    #[inline]
    pub fn begin_render(&mut self, targets: &RenderTargets<'_>) -> RenderPass<'_> {
        let core = &self.shared.core;
        let recorder = self.recorder.as_mut().expect("gpu: an encoder not finished");
        let commands = recorder.begin_pass();
        let mut colors = [None; record::MAX_GROUPS];
        let mut extent = (0, 0, 0);
        let mut samples = 1;
        #[cfg(feature = "vulkan-check")]
        let mut attached = Vec::new();
        let mut target = |view: &super::TextureView, clear, store, layout| {
            let raw = view.raw();
            #[cfg(feature = "vulkan-check")]
            attached.push((view.state().raw, raw.mips.start..raw.mips.start + 1, raw.layers.clone()));
            recorder.require(view.state(), raw.mips.start..raw.mips.start + 1, raw.layers.clone(), layout);
            extent = (raw.width, raw.height, raw.layers.end - raw.layers.start);
            samples = view.texture().sample_count();
            record::Target {
                view: raw.raw,
                format: convert::format(raw.format),
                clear,
                store: store == StoreOp::Store,
            }
        };
        for (slot, color) in colors.iter_mut().zip(targets.color) {
            *slot = color.as_ref().map(|color| {
                let clear = match color.load {
                    LoadOp::Clear(c) => Some([c.r as f32, c.g as f32, c.b as f32, c.a as f32]),
                    LoadOp::Load => None,
                };
                let layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                target(color.view, clear, color.store, layout)
            });
        }
        let depth = targets.depth.as_ref().map(|depth| {
            let (clear, value) = match depth.load {
                LoadOp::Clear(value) => (Some([0.0; 4]), value),
                LoadOp::Load => (None, 0.0),
            };
            let layout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            (target(depth.view, clear, depth.store, layout), value)
        });
        let colors = &colors[..targets.color.len()];
        let mut passes = super::core::lock(&core.passes);
        let pass =
            record::RenderPass::begin(&core.raw, commands, &mut passes, colors, depth, extent, samples);
        RenderPass {
            pass: ManuallyDrop::new(pass),
            recorder,
            number: PASSES.fetch_add(1, Relaxed),
            #[cfg(feature = "vulkan-check")]
            attached,
        }
    }

    #[inline]
    pub fn begin_compute_pass(&mut self, _: &ComputePassDescriptor<'_>) -> ComputePass<'_> {
        let core = &self.shared.core;
        let recorder = self.recorder.as_mut().expect("gpu: an encoder not finished");
        let commands = recorder.commands_for_dispatches();
        ComputePass {
            pass: record::ComputePass::begin(&core.raw, commands),
            recorder,
            groups: [const { None }; record::MAX_GROUPS],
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
        if size == 0 {
            return;
        }
        let recorder = self.recorder();
        let commands = recorder.flush();
        let regions = [vk::BufferCopy::default()
            .src_offset(from_at)
            .dst_offset(to_at)
            .size(size)];
        let (from, to) = (from.raw().raw, to.raw().raw);
        unsafe { recorder.core.raw.cmd_copy_buffer(commands, from, to, &regions) };
    }

    pub fn copy_buffer_to_texture(
        &mut self,
        from: TexelCopyBufferInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        self.recorder().buffer_to_texture(from.buffer.raw().raw, from.layout, &to, size);
    }

    pub fn copy_texture_to_buffer(
        &mut self,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyBufferInfo<'_>,
        size: Extent3d,
    ) {
        self.recorder().texture_to_buffer(&from, to.buffer.raw().raw, to.layout, size);
    }

    pub fn copy_texture_to_texture(
        &mut self,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        self.recorder().texture_to_texture(&from, &to, size);
    }

    /// Fill with zeros, to the end if there is no size.
    pub fn clear_buffer(&mut self, buffer: &Buffer, at: u64, size: Option<u64>) {
        let size = size.unwrap_or(buffer.size() - at);
        let recorder = self.recorder();
        let commands = recorder.flush();
        unsafe { recorder.core.raw.cmd_fill_buffer(commands, buffer.raw().raw, at, size, 0) };
    }

    pub fn push_debug_group(&mut self, _label: &str) {}

    pub fn pop_debug_group(&mut self) {}

    pub fn resolve_query_set(&mut self, _: &QuerySet, _: Range<u32>, _: &Buffer, _: u64) {
        panic!("gpu: no timestamps on Vulkan yet")
    }
}

impl Drop for RenderPass<'_> {
    fn drop(&mut self) {
        // The pass ends first: the barriers go to the commands before it.
        unsafe { ManuallyDrop::drop(&mut self.pass) };
        self.recorder.end_pass();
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
        if let Some(group) = group.into() {
            let group: &Group = &group.0;
            if !group.shown.is_empty() && group.pass.load(Relaxed) != self.number {
                group.pass.store(self.number, Relaxed);
                for shown in &group.shown {
                    // wgpu refuses this (conflicting usages); here the layout asked for last
                    // wins and the driver may draw anything.
                    #[cfg(feature = "vulkan-check")]
                    for (image, mips, layers) in &self.attached {
                        let meet = |a: &std::ops::Range<u32>, b: &std::ops::Range<u32>| {
                            a.start < b.end && b.start < a.end
                        };
                        if *image == shown.image.raw && meet(mips, &shown.mips) && meet(layers, &shown.layers) {
                            FEEDBACK.fetch_add(1, Relaxed);
                            eprintln!(
                                "gpu check: a texture is bound to a shader ({:?}, mips {:?}, layers {:?}) \
                                 and attached (mip {}, layers {:?}) in one render pass, group {index}",
                                shown.layout, shown.mips, shown.layers, mips.start, layers,
                            );
                        }
                    }
                    if shown.whole {
                        self.recorder.require_whole(&shown.image, shown.layout);
                    } else {
                        let (mips, layers) = (shown.mips.clone(), shown.layers.clone());
                        self.recorder.require(&shown.image, mips, layers, shown.layout);
                    }
                }
            }
            self.pass.set_bind_group(index, &group.raw, offsets);
        }
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        self.pass.set_pipeline(pipeline.0.as_ref().expect("gpu: a pipeline that was made"));
    }

    #[inline(always)]
    pub fn set_vertex_buffer(&mut self, slot: u32, part: BufferSlice<'_>) {
        self.pass.set_vertex_buffer(slot, part.buffer.raw().raw, part.offset);
    }

    #[inline(always)]
    pub fn set_index_buffer(&mut self, part: BufferSlice<'_>, format: IndexFormat) {
        let wide = format == IndexFormat::Uint32;
        self.pass.set_index_buffer(part.buffer.raw().raw, part.offset, wide);
    }

    #[inline(always)]
    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, near: f32, far: f32) {
        self.pass.set_viewport(x, y, w, h, near, far);
    }

    #[inline(always)]
    pub fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        self.pass.set_scissor_rect(x, y, w, h);
    }

    #[inline(always)]
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.pass.draw(vertices, instances);
    }

    #[inline(always)]
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.pass.draw_indexed(indices, base_vertex, instances);
    }

    #[inline(always)]
    pub fn draw_indirect(&mut self, arguments: &Buffer, at: u64) {
        self.pass.draw_indirect(arguments.raw().raw, at, 1, 16);
    }

    #[inline(always)]
    pub fn draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64) {
        self.pass.draw_indexed_indirect(arguments.raw().raw, at, 1, 20);
    }

    #[inline(always)]
    pub fn multi_draw_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        self.pass.draw_indirect(arguments.raw().raw, at, count, 16);
    }

    #[inline(always)]
    pub fn multi_draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        self.pass.draw_indexed_indirect(arguments.raw().raw, at, count, 20);
    }

    pub fn multi_draw_indirect_count(&mut self, _: &Buffer, _: u64, _: &Buffer, _: u64, _: u32) {
        panic!("gpu: no draw count from the GPU on Vulkan yet")
    }

    pub fn multi_draw_indexed_indirect_count(
        &mut self,
        _: &Buffer,
        _: u64,
        _: &Buffer,
        _: u64,
        _: u32,
    ) {
        panic!("gpu: no draw count from the GPU on Vulkan yet")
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
        if let Some(group) = group.into() {
            self.pass.set_bind_group(index, &group.0.raw, offsets);
            self.groups[index as usize] = Some(group.0.clone());
        }
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        self.pass.set_pipeline(pipeline.0.as_ref().expect("gpu: a pipeline that was made"));
    }

    /// The layouts and the barrier this dispatch needs: one dispatch may read what the one
    /// before wrote.
    fn before_dispatch(&mut self) {
        for group in self.groups.iter().flatten() {
            for shown in &group.shown {
                let (mips, layers) = (shown.mips.clone(), shown.layers.clone());
                self.recorder.require(&shown.image, mips, layers, shown.layout);
            }
        }
        self.recorder.flush();
    }

    #[inline(always)]
    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        self.before_dispatch();
        self.pass.dispatch_workgroups(x, y, z);
    }

    #[inline(always)]
    pub fn dispatch_workgroups_indirect(&mut self, arguments: &Buffer, at: u64) {
        self.before_dispatch();
        self.pass.dispatch_workgroups_indirect(arguments.raw().raw, at);
    }
}
