//! Bloom on Direct3D 12 with nothing of wgpu's running.
//!
//! This file is the list of names a backend has, the same as `wgpu_backend.rs` and the Vulkan
//! backend's.

mod adapter;
mod buffer;
mod commands;
mod convert;
mod copies;
mod core;
mod counts;
mod descriptors;
mod device;
mod errors;
mod indirect;
mod objects;
mod rays;
mod recorder;
mod surface;
mod tape;
mod texture;
mod uploads;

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

pub mod util {
    pub use super::super::super::types::BufferInitDescriptor;
    pub use super::super::super::vocab::util::{DrawIndexedIndirectArgs, TextureDataOrder};
    pub use super::uploads::DeviceExt;
}
