//! Metal. So far what draws are made with and what records them; resources,
//! memory, submission and presentation are still wgpu's (`hybrid.rs`).
//!
//! **Binding.** Each bind group is one argument buffer, encoded when the group
//! is created and bound at the index of the group. What cannot be in one is
//! bound directly, at a slot that depends only on the group: a buffer with a
//! dynamic offset always, a writable texture because of argument buffers tier
//! 1 (A12). No slot depends on the pipeline, so a binding is recorded when it
//! is set and stays when the pipeline changes.

mod compute;
mod convert;
mod group;
mod keep;
mod pass;
mod pipeline;
mod resource;
mod scene;
mod shader;

pub use compute::{ComputePass, ComputePipeline};
pub use group::{BindGroup, GroupLayout, Resource};
pub use keep::{frame_ended, frame_uses, Kept};
pub use pass::{RenderPass, Target};
pub use pipeline::{RenderPipeline, RenderPipelineSource, Stage};
pub use resource::{create_buffer, create_texture, texture_type};
pub use scene::Scene;
pub use shader::ShaderSource;

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::*;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

macro_rules! objects {
    ($($name:ident: $protocol:ident;)*) => {$(
        #[derive(Clone, Debug)]
        pub struct $name(Retained<ProtocolObject<dyn $protocol>>);

        // Metal's objects may be used from any thread, all but the encoders.
        unsafe impl Send for $name {}
        unsafe impl Sync for $name {}

        impl Deref for $name {
            type Target = ProtocolObject<dyn $protocol>;
            #[inline(always)]
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }

        impl $name {
            #[allow(dead_code)]
            pub fn retained(&self) -> Retained<ProtocolObject<dyn $protocol>> {
                self.0.clone()
            }
        }

        impl From<Retained<ProtocolObject<dyn $protocol>>> for $name {
            fn from(object: Retained<ProtocolObject<dyn $protocol>>) -> Self {
                Self(object)
            }
        }
    )*};
}

objects! {
    Device: MTLDevice;
    Buffer: MTLBuffer;
    Texture: MTLTexture;
    Sampler: MTLSamplerState;
    CommandBuffer: MTLCommandBuffer;
    PipelineState: MTLRenderPipelineState;
    ComputeState: MTLComputePipelineState;
    Queue: MTLCommandQueue;
    AccelerationStructure: MTLAccelerationStructure;
    DepthState: MTLDepthStencilState;
}

/// A sampler that may be in an argument buffer.
pub fn create_sampler(device: &Device, desc: &wgpu::SamplerDescriptor<'_>) -> Sampler {
    use wgpu::{AddressMode, FilterMode, MipmapFilterMode};
    let address = |mode| match mode {
        AddressMode::ClampToEdge => MTLSamplerAddressMode::ClampToEdge,
        AddressMode::Repeat => MTLSamplerAddressMode::Repeat,
        AddressMode::MirrorRepeat => MTLSamplerAddressMode::MirrorRepeat,
        AddressMode::ClampToBorder => MTLSamplerAddressMode::ClampToZero,
    };
    let filter = |mode| match mode {
        FilterMode::Nearest => MTLSamplerMinMagFilter::Nearest,
        FilterMode::Linear => MTLSamplerMinMagFilter::Linear,
    };
    let out = MTLSamplerDescriptor::new();
    out.setMinFilter(filter(desc.min_filter));
    out.setMagFilter(filter(desc.mag_filter));
    out.setMipFilter(match desc.mipmap_filter {
        MipmapFilterMode::Nearest if desc.lod_min_clamp == 0.0 && desc.lod_max_clamp == 0.0 => {
            MTLSamplerMipFilter::NotMipmapped
        }
        MipmapFilterMode::Nearest => MTLSamplerMipFilter::Nearest,
        MipmapFilterMode::Linear => MTLSamplerMipFilter::Linear,
    });
    out.setSAddressMode(address(desc.address_mode_u));
    out.setTAddressMode(address(desc.address_mode_v));
    out.setRAddressMode(address(desc.address_mode_w));
    out.setMaxAnisotropy(desc.anisotropy_clamp.clamp(1, 16).into());
    out.setLodMinClamp(desc.lod_min_clamp);
    out.setLodMaxClamp(desc.lod_max_clamp);
    if let Some(function) = desc.compare {
        out.setCompareFunction(convert::compare(function));
    }
    out.setSupportArgumentBuffers(true);
    Sampler(
        device
            .newSamplerStateWithDescriptor(&out)
            .expect("gpu: a sampler"),
    )
}

/// A number of its own for every pass, by which a bind group knows whether the
/// pass has heard of its resources.
fn next_pass() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Relaxed)
}
