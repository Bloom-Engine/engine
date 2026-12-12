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
    rwh, DeviceDescriptor, Error, ExperimentalFeatures, Features, Limits, Trace,
    COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT,
};

pub use adapter::{Adapter, Instance};
pub use commands::{
    CommandBuffer, CommandEncoder, ComputePass, ComputePassDescriptor, ComputePassTimestampWrites,
    QuerySet, RenderPass, RenderPassTimestampWrites,
};
pub use objects::{
    BindGroup, BindGroupLayout, Buffer, BufferSlice, ComputePipeline, PipelineCache,
    PipelineLayout, RenderPipeline, Sampler, ShaderModule,
};
pub use queue::{frame_ended, Device, PollType, Queue, SubmissionIndex};
pub use rays::{Blas, BlasBuildEntry, Tlas, TlasInstance};
pub use surface::{CurrentSurfaceTexture, Surface, SurfaceTexture};
pub use texture::{Texture, TextureView};

pub mod util {
    pub use super::super::super::types::BufferInitDescriptor;
    pub use super::super::super::vocab::util::{DrawIndexedIndirectArgs, TextureDataOrder};
    pub use super::uploads::DeviceExt;
}
