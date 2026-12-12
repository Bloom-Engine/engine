//! The wgpu backend: every wgpu name the engine may use, as an alias.
//!
//! The list is explicit, not a glob, because it is the inventory of what a
//! native backend has to provide. `python3 tools/gpu_facade.py --check`
//! compares it with what the code uses.

// Objects, descriptors, formats and usages.
pub use ::wgpu::{
    AddressMode, AstcBlock, AstcChannel, BindGroupLayoutEntry, BindingType, BlendComponent,
    BlendFactor, BlendOperation, BlendState, BufferBindingType, BufferSize, ColorTargetState,
    ColorWrites, CompareFunction, CompositeAlphaMode, ComputePassDescriptor,
    ComputePassTimestampWrites, DepthBiasState, DepthStencilState, DeviceDescriptor, Error,
    ExperimentalFeatures, Extent3d, Features, FilterMode, Limits, MipmapFilterMode, Origin3d,
    PollType, PresentMode, QuerySet, RenderPassTimestampWrites, SamplerBindingType,
    SamplerDescriptor, ShaderStages, StencilState, StorageTextureAccess, SubmissionIndex,
    SurfaceConfiguration, TextureAspect, TextureDescriptor, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureViewDescriptor, TextureViewDimension, Trace,
};

// Constants, the vertex attribute macro and window handles.
pub use ::wgpu::{rwh, COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT};

// The shader translator. The crate itself, not `wgpu::naga` (the same crate),
// which wgpu leaves out when it runs on the browser's WebGPU.
pub use ::naga;

// Created from Bloom's descriptors (`types.rs`).
pub use super::wgpu_device::{Adapter, Device, Instance, Queue};

// Textures and the surface.
pub use super::wgpu_textures::{
    CurrentSurfaceTexture, Surface, SurfaceTexture, TexelCopyTextureInfo, Texture, TextureView,
};

// What draws are made with.
pub use super::wgpu_objects::{
    BindGroup, BindGroupLayout, Buffer, BufferSlice, ComputePipeline, PipelineCache,
    PipelineLayout, RenderPipeline, Sampler, ShaderModule,
};

// What rays are traced through.
pub use super::wgpu_rays::{Blas, BlasBuildEntry, Tlas, TlasInstance};

// What commands are recorded with.
#[cfg(bloom_hybrid)]
pub use super::hybrid::{CommandBuffer, CommandEncoder, ComputePass, RenderPass};
#[cfg(not(bloom_hybrid))]
pub use super::wgpu_commands::{CommandBuffer, CommandEncoder, ComputePass, RenderPass};

// Tests only: what wgpu's usage tracking saw, for the render graph's check.
#[cfg(feature = "graph-check")]
pub mod graph_check {
    pub use super::super::wgpu_graph_check::*;
}
/// Tests only: what the Vulkan hybrid's native passes needed, for `renderer/graph/check_native.rs`.
#[cfg(feature = "vulkan-hybrid")]
pub mod native_check {
    pub use super::super::vulkan::hybrid::declared::*;
}

pub mod util {
    pub use super::super::types::BufferInitDescriptor;
    pub use super::super::vocab::util::{DrawIndexedIndirectArgs, TextureDataOrder};
    pub use super::super::wgpu_device::DeviceExt;
}
