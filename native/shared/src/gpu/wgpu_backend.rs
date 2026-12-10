//! The wgpu backend: every wgpu name the engine may use, as an alias.
//!
//! The list is explicit, not a glob, because it is the inventory of what a
//! native backend has to provide. `python3 tools/gpu_facade.py --check`
//! compares it with what the code uses.

// Objects, descriptors, formats and usages.
pub use ::wgpu::{
    AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, AddressMode, AstcBlock, AstcChannel, Backend, BackendOptions,
    Backends, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Blas,
    BlasBuildEntry, BlasGeometries, BlasGeometrySizeDescriptors, BlasTriangleGeometry,
    BlasTriangleGeometrySizeDescriptor, BlendComponent, BlendFactor, BlendOperation, BlendState,
    Buffer, BufferAddress, BufferAsyncError, BufferBinding, BufferBindingType, BufferSize, Color,
    ColorTargetState, ColorWrites, CommandBuffer, CommandEncoderDescriptor, CompareFunction,
    CompositeAlphaMode, ComputePassDescriptor, ComputePassTimestampWrites, ComputePipeline,
    ComputePipelineDescriptor, CreateBlasDescriptor, CreateTlasDescriptor, CurrentSurfaceTexture,
    DepthBiasState, DepthStencilState, DeviceDescriptor, DeviceType, Dx12Compiler, Error,
    ErrorFilter, ExperimentalFeatures, Extent3d, Face, Features, FilterMode, FragmentState,
    FrontFace, IndexFormat, InstanceDescriptor, InstanceFlags, Limits, LoadOp, MapMode,
    MipmapFilterMode, MultisampleState, Operations, Origin3d, PipelineCompilationOptions,
    PipelineLayout, PipelineLayoutDescriptor, PollType, PolygonMode, PowerPreference, PresentMode,
    PrimitiveState, PrimitiveTopology, QuerySet, QuerySetDescriptor, QueryType, Queue,
    RenderPassColorAttachment, RenderPassDepthStencilAttachment, RenderPassDescriptor,
    RenderPassTimestampWrites, RenderPipeline, RenderPipelineDescriptor, RequestAdapterOptions,
    Sampler, SamplerBindingType, SamplerDescriptor, ShaderModule, ShaderModuleDescriptor,
    ShaderSource, ShaderStages, StencilState, StorageTextureAccess, StoreOp, SubmissionIndex,
    Surface, SurfaceConfiguration, SurfaceTarget, SurfaceTargetUnsafe, SurfaceTexture,
    TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor, TextureViewDimension, Tlas, TlasInstance, Trace,
    VertexAttribute, VertexBufferLayout, VertexFormat, VertexState, VertexStepMode,
};

// Constants, the vertex attribute macro and window handles.
pub use ::wgpu::{rwh, vertex_attr_array, COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT};

// The shader translator. The crate itself, not `wgpu::naga` (the same crate),
// which wgpu leaves out when it runs on the browser's WebGPU.
pub use ::naga;

// Created from Bloom's descriptors (`types.rs`).
pub use super::wgpu_device::{Adapter, Device, Instance};

// What commands are recorded with.
pub use super::wgpu_commands::{CommandEncoder, ComputePass, RenderPass};

pub mod util {
    pub use super::super::types::BufferInitDescriptor;
    pub use super::super::wgpu_device::DeviceExt;
    pub use ::wgpu::util::{DrawIndexedIndirectArgs, TextureDataOrder};
}
