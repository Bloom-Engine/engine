//! Bloom in the browser with nothing of wgpu's running: the renderer's `gpu` names, each an
//! index into the table of `js/bloom_gpu.js`. No file here names wgpu (`tools/gpu_facade.py`).
//!
//! This file is the list of names a backend has, the same in every backend's `native/mod.rs`.

mod adapter;
mod buffer;
mod commands;
mod core;
mod device;
mod names;
mod objects;
mod rays;
mod surface;
mod texture;
mod uploads;
mod upscaler;

pub use adapter::{Adapter, Instance, RequestDeviceError};
pub use buffer::{Buffer, BufferSlice};
pub use commands::{CommandBuffer, CommandEncoder, ComputePass, QuerySet, RenderPass};
pub use device::{frame_ended, CarriedErrorScopes, Device, ErrorScope, Queue, SubmissionIndex};
pub use objects::{
    BindGroup, BindGroupLayout, ComputePipeline, PipelineCache, PipelineLayout, RenderPipeline,
    Sampler, ShaderModule,
};
pub use rays::{Blas, BlasBuildEntry, Tlas, TlasInstance};
pub use surface::{CurrentSurfaceTexture, Surface, SurfaceTexture};
pub use texture::{Texture, TextureView};
pub use upscaler::PlatformUpscaler;

// Bloom's own vocabulary (gpu/vocab.rs).
pub use super::super::vocab::{
    AdapterInfo, AddressMode, AstcBlock, AstcChannel, Backend, Backends, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, BlasGeometries, BlasGeometrySizeDescriptors, BlendFactor,
    BlendOperation, BufferAsyncError, BufferBindingType, CommandEncoderDescriptor, CompareFunction,
    CompositeAlphaMode, ComputePassDescriptor, CreateBlasDescriptor, CreateTlasDescriptor,
    DeviceDescriptor, DeviceType, Error, ErrorFilter, Extent3d, Face, Features, FilterMode,
    FrontFace, IndexFormat, InstanceDescriptor, InternalCounters, Limits, MapMode,
    MipmapFilterMode, Origin3d, PollError, PollStatus, PollType, PresentMode, PrimitiveTopology,
    QuerySetDescriptor, RequestAdapterError, RequestAdapterOptions, SamplerBindingType,
    SamplerDescriptor, ShaderModuleDescriptor, ShaderSource, StencilFaceState, StencilOperation,
    StorageTextureAccess, SurfaceCapabilities, SurfaceConfiguration, SurfaceTarget,
    SurfaceTargetUnsafe, TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo,
    TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureViewDescriptor, TextureViewDimension, UncapturedErrorHandler,
    VertexFormat, VertexStepMode,
};

pub mod util {
    pub use super::super::super::types::BufferInitDescriptor;
    pub use super::super::super::vocab::util::{DrawIndexedIndirectArgs, TextureDataOrder};
    pub use super::uploads::DeviceExt;
}
