//! Buffers and textures. Both read as zero until something is written: the
//! interface promises it, and Metal does not for private memory. So each is
//! made here and filled with zeros by the commands given.

use super::{convert, Blit, Buffer, CommandBuffer, Device, Texture};
use crate::gpu::{BufferDescriptor, BufferUsages};
use crate::gpu::{TextureDescriptor, TextureDimension, TextureUsages};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::*;

pub fn new_buffer(device: &Device, desc: &BufferDescriptor<'_>) -> Buffer {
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
        out.into()
    })
}

/// A buffer the CPU sees is zeroed by it, at once.
pub fn zero_buffer(commands: &CommandBuffer, blit: &mut Option<Blit>, buffer: &Buffer) {
    if buffer.storageMode() == MTLStorageMode::Private {
        let blit = blit.get_or_insert_with(|| Blit::new(commands));
        blit.fillBuffer_range_value(buffer, NSRange::new(0, buffer.length()), 0);
    } else {
        zero_shared(buffer);
    }
}

pub fn zero_shared(buffer: &Buffer) {
    unsafe { std::ptr::write_bytes(buffer.contents().as_ptr().cast::<u8>(), 0, buffer.length()) };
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

pub fn new_texture(device: &Device, desc: &TextureDescriptor<'_>) -> Texture {
    try_new_texture(device, desc).unwrap_or_else(|| panic!("gpu: no texture {:?}", desc.label))
}

/// None where Metal makes none: a format, size or usage this device does not have.
pub fn try_new_texture(device: &Device, desc: &TextureDescriptor<'_>) -> Option<Texture> {
    let format = convert::try_format(desc.format)?;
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
        out.setPixelFormat(format);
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
        let texture = device.newTextureWithDescriptor(&out)?;
        if let Some(label) = desc.label {
            texture.setLabel(Some(&NSString::from_str(label)));
        }
        Some(texture.into())
    })
}

/// Bytes of the buffer of zeros `zero_texture` copies from.
pub const ZEROS: usize = 4 << 20;

/// Zeros in every mip and slice.
pub fn zero_texture(
    commands: &CommandBuffer,
    blit: &mut Option<Blit>,
    zeros: &Buffer,
    texture: &Texture,
    desc: &TextureDescriptor<'_>,
) {
    if desc.sample_count == 1 {
        let blit = blit.get_or_insert_with(|| Blit::new(commands));
        return blit_zeros(blit, zeros, texture, desc);
    }
    *blit = None;
    let pass = MTLRenderPassDescriptor::new();
    if desc.format.is_depth_stencil_format() {
        // Each aspect the format has: a stencil one too (its own attachment), cleared to 0.
        if desc.format.has_depth_aspect() {
            let to = pass.depthAttachment();
            to.setTexture(Some(texture));
            to.setClearDepth(0.0);
            to.setLoadAction(MTLLoadAction::Clear);
            to.setStoreAction(MTLStoreAction::Store);
        }
        if desc.format.has_stencil_aspect() {
            let to = pass.stencilAttachment();
            to.setTexture(Some(texture));
            to.setClearStencil(0);
            to.setLoadAction(MTLLoadAction::Clear);
            to.setStoreAction(MTLStoreAction::Store);
        }
    } else {
        let to = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        to.setTexture(Some(texture));
        to.setLoadAction(MTLLoadAction::Clear);
        to.setStoreAction(MTLStoreAction::Store);
    }
    let encoder = commands.renderCommandEncoderWithDescriptor(&pass);
    encoder.expect("gpu: a render encoder").endEncoding();
}

/// The planes a blit fills, as Metal lays out the texture's format (`convert.rs`): bytes per
/// texel, and which aspect of a depth-stencil texture. WebGPU has no bytes for the depth of the
/// "24plus" formats, but Metal makes them `Depth32Float` (and `Depth32Float_Stencil8`).
fn planes(format: crate::gpu::TextureFormat) -> Vec<(usize, MTLBlitOption)> {
    use crate::gpu::TextureFormat as F;
    match format {
        F::Depth16Unorm => vec![(2, MTLBlitOption::empty())],
        F::Depth24Plus | F::Depth32Float => vec![(4, MTLBlitOption::empty())],
        F::Stencil8 => vec![(1, MTLBlitOption::empty())],
        F::Depth24PlusStencil8 | F::Depth32FloatStencil8 => vec![
            (4, MTLBlitOption::DepthFromDepthStencil),
            (1, MTLBlitOption::StencilFromDepthStencil),
        ],
        _ => {
            let bytes = format.block_copy_size(None).expect("gpu: a plain format");
            vec![(bytes as usize, MTLBlitOption::empty())]
        }
    }
}

fn blit_zeros(blit: &Blit, zeros: &Buffer, texture: &Texture, desc: &TextureDescriptor<'_>) {
    for (bytes, options) in planes(desc.format) {
        blit_plane_zeros(blit, zeros, texture, desc, bytes, options);
    }
}

fn blit_plane_zeros(
    blit: &Blit,
    zeros: &Buffer,
    texture: &Texture,
    desc: &TextureDescriptor<'_>,
    bytes: usize,
    options: MTLBlitOption,
) {
    let (block_width, block_height) = desc.format.block_dimensions();
    let row_of = |width: u32| (width.div_ceil(block_width) as usize * bytes).next_multiple_of(256);
    let size = desc.size;
    let volume = desc.dimension == TextureDimension::D3;
    for level in 0..desc.mip_level_count {
        let (width, height) = ((size.width >> level).max(1), (size.height >> level).max(1));
        let (depth, slices) = if volume {
            ((size.depth_or_array_layers >> level).max(1), 1)
        } else {
            (1, size.depth_or_array_layers)
        };
        let row = row_of(width);
        let band = (ZEROS / row) as u32 * block_height;
        for (slice, z) in (0..slices).flat_map(|slice| (0..depth).map(move |z| (slice, z))) {
            for y in (0..height).step_by(band as usize) {
                let tall = band.min(height - y);
                unsafe {
                    blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                        zeros,
                        0,
                        row,
                        row * tall.div_ceil(block_height) as usize,
                        MTLSize { width: width as usize, height: tall as usize, depth: 1 },
                        texture,
                        slice as usize,
                        level as usize,
                        MTLOrigin { x: 0, y: y as usize, z: z as usize },
                        options,
                    )
                };
            }
        }
    }
}
