//! The wgpu backend: every wgpu name the engine may use, as an alias.
//!
//! The list is explicit, not a glob, because it is the inventory of what a
//! native backend has to provide. `python3 tools/gpu_facade.py --check`
//! compares it with what the code uses.

// Objects, descriptors, formats and usages.
pub use ::wgpu::{
    AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, AddressMode, AstcBlock, AstcChannel, Backend, BackendOptions,
    Backends, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType, BlasGeometries,
    BlasGeometrySizeDescriptors, BlasTriangleGeometry, BlasTriangleGeometrySizeDescriptor,
    BlendComponent, BlendFactor, BlendOperation, BlendState, BufferAddress, BufferAsyncError,
    BufferBindingType, BufferSize, Color, ColorTargetState, ColorWrites, CommandEncoderDescriptor,
    CompareFunction, CompositeAlphaMode, ComputePassDescriptor, ComputePassTimestampWrites,
    CreateBlasDescriptor, CreateTlasDescriptor, CurrentSurfaceTexture, DepthBiasState,
    DepthStencilState, DeviceDescriptor, DeviceType, Dx12Compiler, Error, ErrorFilter,
    ExperimentalFeatures, Extent3d, Face, Features, FilterMode, FrontFace, IndexFormat,
    InstanceDescriptor, InstanceFlags, Limits, MapMode, MipmapFilterMode, MultisampleState,
    Origin3d, PipelineCache, PipelineCompilationOptions, PollType, PolygonMode, PowerPreference,
    PresentMode, PrimitiveState, PrimitiveTopology, QuerySet, QuerySetDescriptor, QueryType,
    RenderPassTimestampWrites, RequestAdapterOptions, SamplerBindingType, SamplerDescriptor,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, StencilState, StorageTextureAccess,
    SubmissionIndex, Surface, SurfaceConfiguration, SurfaceTarget, SurfaceTargetUnsafe,
    SurfaceTexture, TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture,
    TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension, Trace,
    VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
};

// Constants, the vertex attribute macro and window handles.
pub use ::wgpu::{rwh, vertex_attr_array, COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT};

// The shader translator. The crate itself, not `wgpu::naga` (the same crate),
// which wgpu leaves out when it runs on the browser's WebGPU.
pub use ::naga;

// Created from Bloom's descriptors (`types.rs`).
pub use super::wgpu_device::{Adapter, Device, Instance, Queue};

// What draws are made with.
pub use super::wgpu_objects::{
    BindGroup, BindGroupLayout, Buffer, BufferSlice, ComputePipeline, PipelineLayout,
    RenderPipeline, Sampler, ShaderModule,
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
    pub use super::super::wgpu_device::DeviceExt;
    pub use ::wgpu::util::{DrawIndexedIndirectArgs, TextureDataOrder};
}
