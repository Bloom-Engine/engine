//! Bloom in the browser with nothing of wgpu's running: the renderer's `gpu` names, each an
//! index into the table of `js/bloom_gpu.js`. `borrowed.rs` is the plain data wgpu still lends.
//!
//! This file is the list of names a backend has, the same as `wgpu_backend.rs`.

mod adapter;
mod borrowed;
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

pub use adapter::{Adapter, Instance, RequestDeviceError};
pub use borrowed::*;
pub use buffer::{Buffer, BufferSlice};
pub use commands::{
    CommandBuffer, CommandEncoder, ComputePass, ComputePassDescriptor, ComputePassTimestampWrites,
    QuerySet, RenderPass, RenderPassTimestampWrites, TexelCopyTextureInfo,
};
pub use device::{frame_ended, Device, ErrorScope, PollType, Queue, SubmissionIndex};
pub use objects::{
    BindGroup, BindGroupLayout, ComputePipeline, PipelineCache, PipelineLayout, RenderPipeline,
    Sampler, ShaderModule,
};
pub use rays::{Blas, BlasBuildEntry, Tlas, TlasInstance};
pub use surface::{CurrentSurfaceTexture, Surface, SurfaceTexture};
pub use texture::{Texture, TextureView};

// Bloom's own vocabulary (gpu/vocab.rs).
pub use super::super::vocab::{
    AdapterInfo, Backend, Backends, BindGroupLayoutDescriptor, BlasGeometries,
    BlasGeometrySizeDescriptors, BufferAsyncError, CommandEncoderDescriptor, CreateBlasDescriptor,
    CreateTlasDescriptor, DeviceType, ErrorFilter, Face, FrontFace, IndexFormat,
    InstanceDescriptor, MapMode, PrimitiveTopology, QuerySetDescriptor, RequestAdapterOptions,
    ShaderModuleDescriptor, ShaderSource, SurfaceTarget, SurfaceTargetUnsafe, TexelCopyBufferInfo,
    TexelCopyBufferLayout, VertexFormat, VertexStepMode,
};

pub mod util {
    pub use super::super::super::types::BufferInitDescriptor;
    pub use super::super::super::vocab::util::{DrawIndexedIndirectArgs, TextureDataOrder};
    pub use super::uploads::DeviceExt;
}
