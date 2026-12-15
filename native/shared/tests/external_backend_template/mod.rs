//! The template of an external backend with no base: copy this folder to start one
//! (docs/gpu-interface.md, section 6a). Every type and method the engine uses is here, each body
//! `todo!()`: what a private backend fills in. CI builds bloom-shared through it
//! (`--features external-backend`, `BLOOM_EXTERNAL_BACKEND` naming this folder, `cargo check`),
//! so the template cannot fall behind the engine; nothing runs it.
//!
//! How it is compiled: build.rs makes this file `gpu::external`, and `gpu::` exports
//! `external::native::*`. The names in `native` below are the ones every backend has (the same as
//! a built-in backend's `native/mod.rs`); `native/bgpu/src/gpu/interface.rs` lists the methods the engine
//! calls on them, and a missing or mismatched one fails there first, under its own name.
//!
//! What a backend can use: bgpu's own items through `crate::` (the vocabulary through
//! `crate::gpu`, `crate::gpu::totals`, the cooked shader packs) and bgpu's dependencies
//! (naga among them); no crates of its own. It is compiled into bgpu (native/bgpu/build.rs). Libraries to link go in `link.txt` beside this file.
//!
//! One file per area: `adapter.rs` (instance, adapter, device and queue requests), `device.rs`
//! (device, queue, error scopes), `buffer.rs`, `texture.rs`, `objects.rs` (shaders, samplers,
//! bind groups, pipelines), `commands.rs` (encoders and passes), `rays.rs`, `surface.rs`,
//! `uploads.rs` (`util::DeviceExt`), `upscaler.rs` (the platform upscaler: none until it offers one).

mod adapter;
mod buffer;
mod commands;
mod device;
mod objects;
mod rays;
mod surface;
mod texture;
mod uploads;
mod upscaler;

pub mod native {
    pub use ::naga;

    pub use super::adapter::{Adapter, Instance, RequestDeviceError};
    pub use super::buffer::{Buffer, BufferSlice, Mapped};
    pub use super::commands::{CommandBuffer, CommandEncoder, ComputePass, QuerySet, RenderPass};
    pub use super::device::{frame_ended, Device, ErrorScope, Queue, SubmissionIndex};
    pub use super::objects::{
        BindGroup, BindGroupLayout, ComputePipeline, PipelineCache, PipelineLayout, RenderPipeline,
        Sampler, ShaderModule,
    };
    pub use super::rays::{Blas, BlasBuildEntry, Tlas, TlasInstance};
    pub use super::surface::{CurrentSurfaceTexture, Surface, SurfaceTexture};
    pub use super::texture::{Texture, TextureView};
    pub use super::upscaler::PlatformUpscaler;

    pub mod util {
        // `external::native::util` in `gpu`: three levels up is `gpu`.
        pub use super::super::super::types::BufferInitDescriptor;
        pub use super::super::super::vocab::util::{DrawIndexedIndirectArgs, TextureDataOrder};
        pub use super::super::uploads::DeviceExt;
    }
}
