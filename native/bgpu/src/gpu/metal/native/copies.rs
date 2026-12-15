//! Copies between buffers and textures.

use super::Texture;
use crate::gpu::metal::{self, Blit};
use crate::gpu::TexelCopyBufferLayout;
use crate::gpu::TexelCopyTextureInfo;
use crate::gpu::{Extent3d, TextureAspect, TextureDimension};
use objc2_metal::*;

/// How texels of one aspect lie in a buffer.
pub struct Image {
    pub row: usize,
    pub layer: usize,
    /// Which aspect of a depth-stencil texture Metal copies (none for every other copy).
    pub options: MTLBlitOption,
}

impl Image {
    /// `aspect` of `texture`, which `copy_check::refused` let through: it has bytes in a buffer.
    pub fn new(
        texture: &Texture,
        aspect: TextureAspect,
        layout: TexelCopyBufferLayout,
        size: Extent3d,
    ) -> Self {
        let format = texture.format();
        let (width, height) = format.block_dimensions();
        let bytes = format.block_copy_size(Some(aspect));
        let bytes = bytes.expect("gpu: an aspect with bytes (copy_check::refused first)");
        // One aspect of a texture with both: Metal copies it only when told which.
        let options = match aspect {
            TextureAspect::DepthOnly if format.has_stencil_aspect() => {
                MTLBlitOption::DepthFromDepthStencil
            }
            TextureAspect::StencilOnly if format.has_depth_aspect() => {
                MTLBlitOption::StencilFromDepthStencil
            }
            _ => MTLBlitOption::empty(),
        };
        let row = layout
            .bytes_per_row
            .unwrap_or(size.width.div_ceil(width) * bytes);
        let rows = layout
            .rows_per_image
            .unwrap_or(size.height.div_ceil(height));
        Self {
            row: row as usize,
            layer: row as usize * rows as usize,
            options,
        }
    }
}

/// One copy as Metal has it: a volume, or one layer.
pub struct Part<'a> {
    pub texture: &'a metal::Texture,
    pub level: usize,
    pub slice: usize,
    pub origin: MTLOrigin,
    pub size: MTLSize,
    /// In the buffer, from the start of the copy.
    pub at: usize,
    pub row: usize,
    pub layer: usize,
    pub options: MTLBlitOption,
}

/// The parts of a texture that `size` covers from `info.origin`.
pub fn copy_extent(
    info: &TexelCopyTextureInfo<'_>,
    size: Extent3d,
    image: &Image,
    mut copy: impl FnMut(Part<'_>),
) {
    let mip = info.texture.mip_size(info.mip_level);
    let volume = info.texture.dimension() == TextureDimension::D3;
    let layers = if volume {
        1
    } else {
        size.depth_or_array_layers
    };
    // A copy of compressed blocks may reach over the edge of a small mip. Metal wants the edge.
    let size = MTLSize {
        width: size.width.min(mip.width - info.origin.x) as usize,
        height: size.height.min(mip.height - info.origin.y) as usize,
        depth: if volume {
            size.depth_or_array_layers as usize
        } else {
            1
        },
    };
    for layer in 0..layers {
        copy(Part {
            texture: info.texture.raw(),
            level: info.mip_level as usize,
            slice: if volume {
                0
            } else {
                (info.origin.z + layer) as usize
            },
            origin: MTLOrigin {
                x: info.origin.x as usize,
                y: info.origin.y as usize,
                z: if volume { info.origin.z as usize } else { 0 },
            },
            size,
            at: layer as usize * image.layer,
            row: image.row,
            layer: image.layer,
            options: image.options,
        });
    }
}

impl Blit {
    pub fn buffer_to_texture(&self, from: &metal::Buffer, from_at: usize, to: &Part<'_>) {
        unsafe {
            self.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                from,
                from_at + to.at,
                to.row,
                to.layer,
                to.size,
                to.texture,
                to.slice,
                to.level,
                to.origin,
                to.options,
            )
        };
    }

    pub fn texture_to_buffer(&self, from: &Part<'_>, to: &metal::Buffer, to_at: usize) {
        unsafe {
            self.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                from.texture,
                from.slice,
                from.level,
                from.origin,
                from.size,
                to,
                to_at + from.at,
                from.row,
                from.layer,
                from.options,
            )
        };
    }

    pub fn texture_to_texture(
        &self,
        from: &TexelCopyTextureInfo<'_>,
        to: &TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        let nowhere = || Image {
            row: 0,
            layer: 0,
            options: MTLBlitOption::empty(),
        };
        // A slice of a volume may go to a layer, so the copy goes one by one.
        let one = Extent3d {
            depth_or_array_layers: 1,
            ..size
        };
        for layer in 0..size.depth_or_array_layers {
            let (mut from, mut to) = (*from, *to);
            from.origin.z += layer;
            to.origin.z += layer;
            copy_extent(&from, one, &nowhere(), |from| {
                copy_extent(&to, one, &nowhere(), |to| unsafe {
                    self.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        from.texture,
                        from.slice,
                        from.level,
                        from.origin,
                        MTLSize {
                            width: from.size.width.min(to.size.width),
                            height: from.size.height.min(to.size.height),
                            depth: 1,
                        },
                        to.texture,
                        to.slice,
                        to.level,
                        to.origin,
                    )
                });
            });
        }
    }
}
