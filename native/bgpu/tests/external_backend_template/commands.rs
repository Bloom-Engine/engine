//! Command encoders, render and compute passes, query sets.
#![allow(unused_variables)]

use super::buffer::{Buffer, BufferSlice};
use super::device::Device;
use super::objects::{BindGroup, ComputePipeline, RenderPipeline};
use crate::gpu::{
    Color, CommandEncoderDescriptor, ComputePassDescriptor, Extent3d, IndexFormat,
    QuerySetDescriptor, RenderTargets, TexelCopyBufferInfo, TexelCopyTextureInfo,
};
use std::marker::PhantomData;
use std::ops::Range;

#[derive(Debug)]
pub struct CommandEncoder {}

#[derive(Debug)]
pub struct CommandBuffer {}

#[derive(Debug)]
pub struct QuerySet {}

#[derive(Debug)]
pub struct RenderPass<'e> {
    encoder: PhantomData<&'e mut CommandEncoder>,
}

#[derive(Debug)]
pub struct ComputePass<'e> {
    encoder: PhantomData<&'e mut CommandEncoder>,
}

impl Device {
    pub fn create_command_encoder(&self, desc: &CommandEncoderDescriptor<'_>) -> CommandEncoder {
        todo!()
    }
    pub fn create_query_set(&self, desc: &QuerySetDescriptor<'_>) -> QuerySet {
        todo!()
    }
}

impl CommandEncoder {
    pub fn finish(self) -> CommandBuffer {
        todo!()
    }
    pub fn begin_render(&mut self, targets: &RenderTargets<'_>) -> RenderPass<'_> {
        todo!()
    }
    /// `begin_render`, with `queries` the pass's occlusion queries.
    pub fn begin_render_occluded(
        &mut self,
        targets: &RenderTargets<'_>,
        queries: &QuerySet,
    ) -> RenderPass<'_> {
        todo!()
    }
    pub fn begin_compute_pass(&mut self, desc: &ComputePassDescriptor<'_>) -> ComputePass<'_> {
        todo!()
    }
    pub fn copy_buffer_to_buffer(
        &mut self,
        from: &Buffer,
        from_at: u64,
        to: &Buffer,
        to_at: u64,
        size: impl Into<Option<u64>>,
    ) {
        todo!()
    }
    pub fn copy_buffer_to_texture(
        &mut self,
        from: TexelCopyBufferInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        todo!()
    }
    pub fn copy_texture_to_buffer(
        &mut self,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyBufferInfo<'_>,
        size: Extent3d,
    ) {
        todo!()
    }
    pub fn copy_texture_to_texture(
        &mut self,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        todo!()
    }
    pub fn clear_buffer(&mut self, buffer: &Buffer, at: u64, size: Option<u64>) {
        todo!()
    }
    pub fn push_debug_group(&mut self, label: &str) {
        todo!()
    }
    pub fn pop_debug_group(&mut self) {
        todo!()
    }
    pub fn resolve_query_set(&mut self, set: &QuerySet, queries: Range<u32>, to: &Buffer, at: u64) {
        todo!()
    }
}

impl QuerySet {
    pub fn destroy(&self) {
        todo!()
    }
}

impl RenderPass<'_> {
    pub fn begin_occlusion_query(&mut self, index: u32) {
        todo!()
    }
    pub fn end_occlusion_query(&mut self) {
        todo!()
    }
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        todo!()
    }
    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        todo!()
    }
    pub fn set_vertex_buffer(&mut self, slot: u32, part: BufferSlice<'_>) {
        todo!()
    }
    pub fn set_index_buffer(&mut self, part: BufferSlice<'_>, format: IndexFormat) {
        todo!()
    }
    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, near: f32, far: f32) {
        todo!()
    }
    pub fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        todo!()
    }
    pub fn set_stencil_reference(&mut self, reference: u32) {
        todo!()
    }
    pub fn set_blend_constant(&mut self, color: Color) {
        todo!()
    }
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        todo!()
    }
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        todo!()
    }
    pub fn draw_indirect(&mut self, arguments: &Buffer, at: u64) {
        todo!()
    }
    pub fn draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64) {
        todo!()
    }
    pub fn multi_draw_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        todo!()
    }
    pub fn multi_draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        todo!()
    }
    pub fn multi_draw_indirect_count(
        &mut self,
        arguments: &Buffer,
        at: u64,
        counter: &Buffer,
        counter_at: u64,
        max: u32,
    ) {
        todo!()
    }
    pub fn multi_draw_indexed_indirect_count(
        &mut self,
        arguments: &Buffer,
        at: u64,
        counter: &Buffer,
        counter_at: u64,
        max: u32,
    ) {
        todo!()
    }
}

impl ComputePass<'_> {
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        todo!()
    }
    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        todo!()
    }
    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        todo!()
    }
    pub fn dispatch_workgroups_indirect(&mut self, arguments: &Buffer, at: u64) {
        todo!()
    }
}
