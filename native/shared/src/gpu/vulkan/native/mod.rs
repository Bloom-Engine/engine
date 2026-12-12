//! Bloom on Vulkan with nothing of wgpu's running. wgpu's crate still lends the
//! plain data: formats, limits, descriptors without objects.
//!
//! This file is the list of names a backend has, the same as `wgpu_backend.rs`.

mod adapter;
mod buffer;
mod commands;
mod copies;
mod core;
mod counts;
mod device;
mod errors;
mod memory;
mod objects;
mod rays;
mod recorder;
mod surface;
mod texture;
mod uploads;

pub use ::naga;
pub use ::wgpu::{
    rwh, AddressMode, AstcBlock, AstcChannel, BindGroupLayoutEntry, BindingType, BlendComponent,
    BlendFactor, BlendOperation, BlendState, BufferBindingType, BufferSize, ColorTargetState,
    ColorWrites, CompareFunction, CompositeAlphaMode, DepthBiasState, DepthStencilState,
    DeviceDescriptor, Error, ExperimentalFeatures, Extent3d, Features, FilterMode, Limits,
    MipmapFilterMode, Origin3d, PresentMode, SamplerBindingType, SamplerDescriptor, ShaderStages,
    StencilState, StorageTextureAccess, SurfaceConfiguration, TextureAspect, TextureDescriptor,
    TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureViewDescriptor,
    TextureViewDimension, Trace, COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT,
};

pub use adapter::{Adapter, Instance};
pub use buffer::{Buffer, BufferSlice};
pub use commands::{
    CommandBuffer, CommandEncoder, ComputePass, ComputePassDescriptor, ComputePassTimestampWrites,
    QuerySet, RenderPass, RenderPassTimestampWrites,
};
pub use copies::TexelCopyTextureInfo;
pub use device::{frame_ended, Device, PollType, Queue, SubmissionIndex};
pub use objects::{
    BindGroup, BindGroupLayout, ComputePipeline, PipelineCache, PipelineLayout, RenderPipeline,
    Sampler, ShaderModule,
};
pub use rays::{Blas, BlasBuildEntry, Tlas, TlasInstance};
pub use surface::{CurrentSurfaceTexture, Surface, SurfaceTexture};
pub use texture::{Texture, TextureView};

pub mod util {
    pub use super::super::super::types::BufferInitDescriptor;
    pub use super::super::super::vocab::util::{DrawIndexedIndirectArgs, TextureDataOrder};
    pub use super::uploads::DeviceExt;
}

/// The pack of cooked shaders the app ships, by its path (`gpu/cooked.rs`). Before the first
/// pipeline is made.
pub fn use_cooked_shaders(path: &std::path::Path) -> std::io::Result<()> {
    crate::gpu::cooked::use_pack(path)
}
