//! Bloom on Direct3D 12 with nothing of wgpu's running.
//!
//! This file is the list of names a backend has, the same as `wgpu_backend.rs` and the Vulkan
//! backend's.

pub(in crate::gpu) mod adapter;
pub(in crate::gpu) mod buffer;
pub(in crate::gpu) mod commands;
pub(in crate::gpu) mod convert;
pub(in crate::gpu) mod copies;
pub(in crate::gpu) mod core;
pub(in crate::gpu) mod counts;
pub(in crate::gpu) mod descriptors;
pub(in crate::gpu) mod device;
pub(in crate::gpu) mod errors;
pub(in crate::gpu) mod indirect;
pub(in crate::gpu) mod objects;
pub(in crate::gpu) mod rays;
pub(in crate::gpu) mod recorder;
pub(in crate::gpu) mod surface;
pub(in crate::gpu) mod tape;
pub(in crate::gpu) mod texture;
pub(in crate::gpu) mod uploads;
mod upscaler;

pub use ::naga;

pub use adapter::{Adapter, Instance};
pub use buffer::{Buffer, BufferSlice};
pub use commands::{CommandBuffer, CommandEncoder, ComputePass, QuerySet, RenderPass};
pub use device::{frame_ended, Device, Queue, SubmissionIndex};
pub use objects::{
    BindGroup, BindGroupLayout, ComputePipeline, PipelineCache, PipelineLayout, RenderPipeline,
    Sampler, ShaderModule,
};
pub use rays::{Blas, BlasBuildEntry, Tlas, TlasInstance};
pub use surface::{CurrentSurfaceTexture, Surface, SurfaceTexture};
pub use texture::{Texture, TextureView};
pub use upscaler::PlatformUpscaler;

pub mod util {
    pub use super::super::super::types::BufferInitDescriptor;
    pub use super::super::super::vocab::util::{DrawIndexedIndirectArgs, TextureDataOrder};
    pub use super::uploads::DeviceExt;
}
