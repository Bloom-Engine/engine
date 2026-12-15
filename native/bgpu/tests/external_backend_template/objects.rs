//! Shaders, samplers, bind groups and pipelines.
#![allow(unused_variables)]

use super::device::Device;
use crate::gpu::{
    BindGroupDescriptor, BindGroupLayoutDescriptor, ComputePipelineDescriptor,
    PipelineLayoutDescriptor, RenderPipelineDescriptor, SamplerDescriptor, ShaderModuleDescriptor,
};

#[derive(Clone, Debug)]
pub struct ShaderModule {}

#[derive(Clone, Debug)]
pub struct Sampler {}

#[derive(Clone, Debug)]
pub struct BindGroupLayout {}

#[derive(Clone, Debug)]
pub struct BindGroup {}

#[derive(Clone, Debug)]
pub struct PipelineLayout {}

#[derive(Clone, Debug)]
pub struct PipelineCache {}

#[derive(Clone, Debug)]
pub struct RenderPipeline {}

#[derive(Clone, Debug)]
pub struct ComputePipeline {}

impl RenderPipeline {
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        todo!()
    }
}

impl ComputePipeline {
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        todo!()
    }
}

impl Device {
    /// WGSL in; a backend cooks it (naga) or takes it from the pack of cooked shaders.
    pub fn create_shader_module(&self, desc: ShaderModuleDescriptor<'_>) -> ShaderModule {
        todo!()
    }
    pub fn create_sampler(&self, desc: &SamplerDescriptor<'_>) -> Sampler {
        todo!()
    }
    pub fn create_bind_group_layout(
        &self,
        desc: &BindGroupLayoutDescriptor<'_>,
    ) -> BindGroupLayout {
        todo!()
    }
    pub fn create_bind_group(&self, desc: &BindGroupDescriptor<'_>) -> BindGroup {
        todo!()
    }
    pub fn create_pipeline_layout(&self, desc: &PipelineLayoutDescriptor<'_>) -> PipelineLayout {
        todo!()
    }
    pub fn create_render_pipeline(&self, desc: &RenderPipelineDescriptor<'_>) -> RenderPipeline {
        todo!()
    }
    pub fn create_compute_pipeline(&self, desc: &ComputePipelineDescriptor<'_>) -> ComputePipeline {
        todo!()
    }
}
