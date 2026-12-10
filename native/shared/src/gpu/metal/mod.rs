//! Metal. So far what draws are made with and what records them; resources,
//! memory, submission and presentation are still wgpu's (`hybrid.rs`).
//!
//! **Binding.** Each bind group is one argument buffer, encoded when the group
//! is created and bound at the index of the group. What cannot be in one is
//! bound directly, at a slot that depends only on the group: a buffer with a
//! dynamic offset always, a writable texture because of argument buffers tier
//! 1 (A12). No slot depends on the pipeline, so a binding is recorded when it
//! is set and stays when the pipeline changes.

mod convert;
mod group;
mod keep;
mod pass;
mod pipeline;
mod shader;

pub use group::{BindGroup, GroupLayout, Resource};
pub use keep::{frame_ended, frame_uses, Kept};
pub use pass::{RenderPass, Target};
pub use pipeline::{RenderPipeline, RenderPipelineSource, Stage};
pub use shader::ShaderSource;

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::*;
use std::ops::Deref;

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

/// Zeros in every mip and slice. wgpu promises them for what nobody has
/// written yet, and does it when a pass it knows of first reads the texture.
pub fn fill_with_zeros(texture: &Texture, texel_bytes: usize) {
    objc2::rc::autoreleasepool(|_| {
        let device = texture.device();
        let (width, height) = (texture.width(), texture.height());
        let row = (width * texel_bytes).next_multiple_of(256);
        let zeros = device
            .newBufferWithLength_options(row * height, MTLResourceOptions::StorageModeShared)
            .expect("gpu: memory for zeros");
        let queue = device.newCommandQueue().expect("gpu: a queue");
        let commands = queue.commandBuffer().expect("gpu: a command buffer");
        let blit = commands.blitCommandEncoder().expect("gpu: a blit encoder");
        let cube = matches!(
            texture.textureType(),
            MTLTextureType::TypeCube | MTLTextureType::TypeCubeArray
        );
        let slices = texture.arrayLength() * if cube { 6 } else { 1 };
        for level in 0..texture.mipmapLevelCount() {
            let size = MTLSize {
                width: (width >> level).max(1),
                height: (height >> level).max(1),
                depth: 1,
            };
            for slice in 0..slices {
                for z in 0..(texture.depth() >> level).max(1) {
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                            &zeros,
                            0,
                            row,
                            row * size.height,
                            size,
                            texture,
                            slice,
                            level,
                            MTLOrigin { x: 0, y: 0, z },
                        )
                    };
                }
            }
        }
        blit.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
    });
}
