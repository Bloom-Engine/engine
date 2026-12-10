//! The wgpu backend: every wgpu name the engine may use, as an alias.
//!
//! The list is explicit, not a glob, because it is the inventory of what a
//! native backend has to provide. `python3 tools/gpu_facade.py --check`
//! compares it with what the code uses.

// Objects, descriptors, formats and usages.
pub use ::wgpu::{
    AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, AddressMode, AstcBlock, AstcChannel, Backend, BackendOptions,
    Backends, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource,
    BindingType, Blas, BlasBuildEntry, BlasGeometries, BlasGeometrySizeDescriptors,
    BlasTriangleGeometry, BlasTriangleGeometrySizeDescriptor, BlendComponent, BlendFactor,
    BlendOperation, BlendState, BufferAddress, BufferAsyncError, BufferBinding, BufferBindingType,
    BufferSize, Color, ColorTargetState, ColorWrites, CommandBuffer, CommandEncoderDescriptor,
    CompareFunction, CompositeAlphaMode, ComputePassDescriptor, ComputePassTimestampWrites,
    CreateBlasDescriptor, CreateTlasDescriptor, CurrentSurfaceTexture, DepthBiasState,
    DepthStencilState, DeviceDescriptor, DeviceType, Dx12Compiler, Error, ErrorFilter,
    ExperimentalFeatures, Extent3d, Face, Features, FilterMode, FrontFace, IndexFormat,
    InstanceDescriptor, InstanceFlags, Limits, MapMode, MipmapFilterMode, MultisampleState,
    Origin3d, PipelineCompilationOptions, PollType, PolygonMode, PowerPreference, PresentMode,
    PrimitiveState, PrimitiveTopology, QuerySet, QuerySetDescriptor, QueryType, Queue,
    RenderPassTimestampWrites, RequestAdapterOptions, Sampler, SamplerBindingType,
    SamplerDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages, StencilState,
    StorageTextureAccess, SubmissionIndex, Surface, SurfaceConfiguration, SurfaceTarget,
    SurfaceTargetUnsafe, SurfaceTexture, TexelCopyBufferInfo, TexelCopyBufferLayout,
    TexelCopyTextureInfo, Texture, TextureAspect, TextureDescriptor, TextureDimension,
    TextureFormat, TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor,
    TextureViewDimension, Tlas, TlasInstance, Trace, VertexAttribute, VertexBufferLayout,
    VertexFormat, VertexStepMode,
};

// Constants, the vertex attribute macro and window handles.
pub use ::wgpu::{rwh, vertex_attr_array, COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT};

// The shader translator. The crate itself, not `wgpu::naga` (the same crate),
// which wgpu leaves out when it runs on the browser's WebGPU.
pub use ::naga;

// Created from Bloom's descriptors (`types.rs`).
pub use super::wgpu_device::{Adapter, Device, Instance};

// What draws are made with.
pub use super::wgpu_objects::{
    BindGroup, BindGroupDescriptor, BindGroupLayout, Buffer, BufferSlice, ComputePipeline,
    ComputePipelineDescriptor, FragmentState, PipelineLayout, PipelineLayoutDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderModule, VertexState,
};

// What commands are recorded with.
pub use super::wgpu_commands::{CommandEncoder, ComputePass, RenderPass};

pub mod util {
    pub use super::super::types::BufferInitDescriptor;
    pub use super::super::wgpu_device::DeviceExt;
    pub use ::wgpu::util::{DrawIndexedIndirectArgs, TextureDataOrder};
}
