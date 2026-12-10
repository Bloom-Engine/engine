//! Buffers and textures. Both read as zero until something is written: the
//! interface promises it, and Metal does not for private memory.

use super::{convert, Buffer, Device, Queue, Texture};
use crate::gpu::{BufferDescriptor, BufferUsages};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::*;
use wgpu::{TextureDescriptor, TextureDimension, TextureUsages};

pub fn create_buffer(device: &Device, queue: &Queue, desc: &BufferDescriptor<'_>) -> Buffer {
    let read = desc.usage.contains(BufferUsages::MAP_READ);
    let write = desc.usage.contains(BufferUsages::MAP_WRITE);
    let options = if write {
        MTLResourceOptions::StorageModeShared | MTLResourceOptions::CPUCacheModeWriteCombined
    } else if read {
        MTLResourceOptions::StorageModeShared
    } else {
        MTLResourceOptions::StorageModePrivate
    };
    objc2::rc::autoreleasepool(|_| {
        let out = device
            .newBufferWithLength_options(desc.size.max(4) as usize, options)
            .unwrap_or_else(|| panic!("gpu: no memory for {} bytes: {:?}", desc.size, desc.label));
        if let Some(label) = desc.label {
            out.setLabel(Some(&NSString::from_str(label)));
        }
        let commands = queue.commandBuffer().expect("gpu: a command buffer");
        let blit = commands.blitCommandEncoder().expect("gpu: a blit encoder");
        blit.fillBuffer_range_value(&out, NSRange::new(0, out.length()), 0);
        blit.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        out.into()
    })
}

pub fn texture_type(desc: &TextureDescriptor<'_>) -> MTLTextureType {
    match desc.dimension {
        TextureDimension::D1 => MTLTextureType::Type1D,
        TextureDimension::D3 => MTLTextureType::Type3D,
        TextureDimension::D2 if desc.sample_count > 1 => MTLTextureType::Type2DMultisample,
        TextureDimension::D2 if desc.size.depth_or_array_layers > 1 => MTLTextureType::Type2DArray,
        TextureDimension::D2 => MTLTextureType::Type2D,
    }
}

pub fn create_texture(device: &Device, queue: &Queue, desc: &TextureDescriptor<'_>) -> Texture {
    let mut usage = MTLTextureUsage::empty();
    if desc.usage.contains(TextureUsages::TEXTURE_BINDING) {
        usage |= MTLTextureUsage::ShaderRead;
    }
    if desc.usage.contains(TextureUsages::STORAGE_BINDING) {
        usage |= MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite;
    }
    // A multisampled texture can only be cleared as a target.
    if desc.usage.contains(TextureUsages::RENDER_ATTACHMENT) || desc.sample_count > 1 {
        usage |= MTLTextureUsage::RenderTarget;
    }
    if !desc.view_formats.is_empty() {
        usage |= MTLTextureUsage::PixelFormatView;
    }
    let ty = texture_type(desc);
    objc2::rc::autoreleasepool(|_| {
        let out = MTLTextureDescriptor::new();
        out.setTextureType(ty);
        out.setPixelFormat(convert::format(desc.format));
        out.setUsage(usage);
        out.setStorageMode(MTLStorageMode::Private);
        unsafe {
            out.setWidth(desc.size.width as usize);
            out.setHeight(desc.size.height as usize);
            out.setMipmapLevelCount(desc.mip_level_count as usize);
            if ty == MTLTextureType::Type3D {
                out.setDepth(desc.size.depth_or_array_layers as usize);
            } else if ty == MTLTextureType::Type2DArray {
                out.setArrayLength(desc.size.depth_or_array_layers as usize);
            } else if ty == MTLTextureType::Type2DMultisample {
                out.setSampleCount(desc.sample_count as usize);
            }
        }
        let texture = device
            .newTextureWithDescriptor(&out)
            .unwrap_or_else(|| panic!("gpu: no texture {:?}", desc.label));
        if let Some(label) = desc.label {
            texture.setLabel(Some(&NSString::from_str(label)));
        }
        let texture = Texture::from(texture);
        clear(queue, &texture, desc);
        texture
    })
}

/// Zeros in every mip and slice, done when this returns.
fn clear(queue: &Queue, texture: &Texture, desc: &TextureDescriptor<'_>) {
    let commands = queue.commandBuffer().expect("gpu: a command buffer");
    if desc.sample_count > 1 {
        let pass = MTLRenderPassDescriptor::new();
        if desc.format.is_depth_stencil_format() {
            let to = pass.depthAttachment();
            to.setTexture(Some(texture));
            to.setClearDepth(0.0);
            to.setLoadAction(MTLLoadAction::Clear);
            to.setStoreAction(MTLStoreAction::Store);
        } else {
            let to = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            to.setTexture(Some(texture));
            to.setLoadAction(MTLLoadAction::Clear);
            to.setStoreAction(MTLStoreAction::Store);
        }
        let encoder = commands.renderCommandEncoderWithDescriptor(&pass);
        encoder.expect("gpu: a render encoder").endEncoding();
    } else {
        blit_zeros(&commands, texture, desc);
    }
    commands.commit();
    commands.waitUntilCompleted();
}

fn blit_zeros(
    commands: &objc2::runtime::ProtocolObject<dyn MTLCommandBuffer>,
    texture: &Texture,
    desc: &TextureDescriptor<'_>,
) {
    const ZEROS: usize = 4 << 20;
    let (block_width, block_height) = desc.format.block_dimensions();
    let bytes = desc.format.block_copy_size(None).expect("a plain format") as usize;
    let row_of = |width: u32| (width.div_ceil(block_width) as usize * bytes).next_multiple_of(256);
    let size = desc.size;
    // Enough for the largest mip, or a band of its rows at a time.
    let rows = size.height.div_ceil(block_height) as usize;
    let length = (row_of(size.width) * rows).min(ZEROS.max(row_of(size.width)));
    let zeros = texture
        .device()
        .newBufferWithLength_options(length, MTLResourceOptions::StorageModeShared)
        .expect("gpu: memory for zeros");
    let blit = commands.blitCommandEncoder().expect("gpu: a blit encoder");
    let volume = desc.dimension == TextureDimension::D3;
    for level in 0..desc.mip_level_count {
        let (width, height) = ((size.width >> level).max(1), (size.height >> level).max(1));
        let (depth, slices) = if volume {
            ((size.depth_or_array_layers >> level).max(1), 1)
        } else {
            (1, size.depth_or_array_layers)
        };
        let row = row_of(width);
        let band = (length / row) as u32 * block_height;
        for (slice, z) in (0..slices).flat_map(|slice| (0..depth).map(move |z| (slice, z))) {
            for y in (0..height).step_by(band as usize) {
                let tall = band.min(height - y);
                unsafe {
                    blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        &zeros,
                        0,
                        row,
                        row * tall.div_ceil(block_height) as usize,
                        MTLSize { width: width as usize, height: tall as usize, depth: 1 },
                        texture,
                        slice as usize,
                        level as usize,
                        MTLOrigin { x: 0, y: y as usize, z: z as usize },
                    )
                };
            }
        }
    }
    blit.endEncoding();
}
