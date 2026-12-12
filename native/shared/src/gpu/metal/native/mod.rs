//! Bloom on Metal with nothing of wgpu's running. wgpu's crate still lends the
//! plain data: formats, limits, descriptors without objects.
//!
//! This file is the list of names a backend has, the same as `wgpu_backend.rs`.

mod adapter;
mod commands;
mod copies;
mod counts;
mod errors;
mod fresh;
mod objects;
mod queue;
mod rays;
mod surface;
mod texture;
#[cfg(feature = "unwritten-check")]
mod unwritten;
mod uploads;

pub use ::naga;
pub use ::wgpu::{
    rwh, AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, AddressMode, AstcBlock, AstcChannel, Backend, BackendOptions,
    Backends, BindGroupLayoutEntry, BindingType, BlasGeometrySizeDescriptors,
    BlasTriangleGeometrySizeDescriptor, BlendComponent, BlendFactor, BlendOperation, BlendState,
    BufferAddress, BufferBindingType, BufferSize, Color, ColorTargetState, ColorWrites,
    CommandEncoderDescriptor, CompareFunction, CompositeAlphaMode, CreateBlasDescriptor,
    CreateTlasDescriptor, DepthBiasState, DepthStencilState, DeviceDescriptor, DeviceType,
    Dx12Compiler, Error, ExperimentalFeatures, Extent3d, Face, Features, FilterMode, FrontFace,
    IndexFormat, InstanceDescriptor, InstanceFlags, Limits, MipmapFilterMode, MultisampleState,
    Origin3d, PolygonMode, PowerPreference, PresentMode, PrimitiveState, PrimitiveTopology,
    QuerySetDescriptor, QueryType, SamplerBindingType, SamplerDescriptor, ShaderStages,
    StencilState, StorageTextureAccess, SurfaceConfiguration, TexelCopyBufferLayout, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureViewDescriptor, TextureViewDimension, Trace, VertexAttribute, VertexBufferLayout,
    VertexFormat, VertexStepMode, COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT,
};

pub use adapter::{Adapter, Instance, RequestAdapterOptions};
pub use commands::{
    CommandBuffer, CommandEncoder, ComputePass, ComputePassDescriptor, ComputePassTimestampWrites,
    QuerySet, RenderPass, RenderPassTimestampWrites,
};
pub use copies::{TexelCopyBufferInfo, TexelCopyTextureInfo};
pub use objects::{
    BindGroup, BindGroupLayout, Buffer, BufferSlice, ComputePipeline, PipelineCache,
    PipelineLayout, RenderPipeline, Sampler, ShaderModule,
};
pub use queue::{frame_ended, Device, PollType, Queue, SubmissionIndex};
pub use rays::{Blas, BlasBuildEntry, BlasGeometries, BlasTriangleGeometry, Tlas, TlasInstance};
pub use surface::{CurrentSurfaceTexture, Surface, SurfaceTexture};
pub use texture::{Texture, TextureView};

pub mod util {
    pub use super::super::super::types::BufferInitDescriptor;
    pub use super::super::super::vocab::util::{DrawIndexedIndirectArgs, TextureDataOrder};
    pub use super::uploads::DeviceExt;
}
