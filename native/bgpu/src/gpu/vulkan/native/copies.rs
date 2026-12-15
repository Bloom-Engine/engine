//! Copies between buffers and textures, for the encoder and for the queue's writes.

use super::recorder::Recorder;
use super::Texture;
use crate::gpu::TexelCopyBufferLayout;
use crate::gpu::TexelCopyTextureInfo;
use crate::gpu::{Extent3d, TextureAspect, TextureDimension};
use ash::vk;

fn aspect(texture: &Texture, aspect: TextureAspect) -> vk::ImageAspectFlags {
    match aspect {
        TextureAspect::DepthOnly => vk::ImageAspectFlags::DEPTH,
        TextureAspect::StencilOnly => vk::ImageAspectFlags::STENCIL,
        _ if texture.format().has_depth_aspect() => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// Why WebGPU refuses a copy between `at` and a buffer, if it does: `at`'s aspect has no bytes
/// in a buffer. The depth of the "24plus" formats (which are one Vulkan format on one device and
/// another on the next: `DepthFormats`), and both aspects of a depth-stencil format at once.
pub fn refused(at: &TexelCopyTextureInfo<'_>) -> Option<String> {
    let format = at.texture.format();
    format.block_copy_size(Some(at.aspect)).is_none().then(|| {
        format!(
            "a copy of the {:?} aspect of {format:?} to or from a buffer: WebGPU has no bytes \
             for it (copy one aspect, and not the depth of Depth24Plus formats)",
            at.aspect
        )
    })
}

/// The part of `at`'s mip that `size` names: layers of an array, depth of a 3D texture.
fn part(
    at: &TexelCopyTextureInfo<'_>,
    size: Extent3d,
) -> (vk::ImageSubresourceLayers, vk::Offset3D, vk::Extent3D) {
    let texture = at.texture;
    let volume = texture.dimension() == TextureDimension::D3;
    let mip = texture.mip_size(at.mip_level);
    let layers = vk::ImageSubresourceLayers::default()
        .aspect_mask(aspect(texture, at.aspect))
        .mip_level(at.mip_level)
        .base_array_layer(if volume { 0 } else { at.origin.z })
        .layer_count(if volume {
            1
        } else {
            size.depth_or_array_layers
        });
    let offset = vk::Offset3D {
        x: at.origin.x as i32,
        y: at.origin.y as i32,
        z: if volume { at.origin.z as i32 } else { 0 },
    };
    // Blocks of a compressed format reach past the edge of a small mip; Vulkan wants the texels.
    let extent = vk::Extent3D {
        width: size.width.min(mip.width - at.origin.x),
        height: size.height.min(mip.height - at.origin.y),
        depth: if volume {
            size.depth_or_array_layers
        } else {
            1
        },
    };
    (layers, offset, extent)
}

/// How the bytes of a buffer lie for a copy from or to `at`.
pub fn region(
    at: &TexelCopyTextureInfo<'_>,
    layout: TexelCopyBufferLayout,
    size: Extent3d,
) -> vk::BufferImageCopy {
    let format = at.texture.format();
    let (block_width, block_height) = format.block_dimensions();
    let block_bytes = format
        .block_copy_size(Some(at.aspect))
        .expect("gpu: a format to copy");
    let (layers, offset, extent) = part(at, size);
    vk::BufferImageCopy::default()
        .buffer_offset(layout.offset)
        .buffer_row_length(
            layout
                .bytes_per_row
                .map_or(0, |b| b / block_bytes * block_width),
        )
        .buffer_image_height(layout.rows_per_image.map_or(0, |rows| rows * block_height))
        .image_subresource(layers)
        .image_offset(offset)
        .image_extent(extent)
}

impl Recorder {
    /// Asks for the layout the copy needs of what `at` and `size` name.
    pub fn require_part(
        &mut self,
        at: &TexelCopyTextureInfo<'_>,
        size: Extent3d,
        layout: vk::ImageLayout,
    ) {
        let (layers, ..) = part(at, size);
        let first = layers.base_array_layer;
        self.require(
            &at.texture.raw().state,
            at.mip_level..at.mip_level + 1,
            first..first + layers.layer_count,
            layout,
        );
    }

    pub fn buffer_to_texture(
        &mut self,
        from: vk::Buffer,
        layout: TexelCopyBufferLayout,
        to: &TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        let to_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        self.require_part(to, size, to_layout);
        let commands = self.flush();
        let regions = [region(to, layout, size)];
        let image = to.texture.raw().raw;
        let device = &self.core.raw;
        unsafe { device.cmd_copy_buffer_to_image(commands, from, image, to_layout, &regions) };
    }

    pub fn texture_to_buffer(
        &mut self,
        from: &TexelCopyTextureInfo<'_>,
        to: vk::Buffer,
        layout: TexelCopyBufferLayout,
        size: Extent3d,
    ) {
        let from_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        self.require_part(from, size, from_layout);
        let commands = self.flush();
        let regions = [region(from, layout, size)];
        let image = from.texture.raw().raw;
        let device = &self.core.raw;
        unsafe { device.cmd_copy_image_to_buffer(commands, image, from_layout, to, &regions) };
    }

    pub fn texture_to_texture(
        &mut self,
        from: &TexelCopyTextureInfo<'_>,
        to: &TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        let from_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        let to_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        self.require_part(from, size, from_layout);
        self.require_part(to, size, to_layout);
        let commands = self.flush();
        let (from_layers, from_offset, extent) = part(from, size);
        let (to_layers, to_offset, _) = part(to, size);
        let regions = [vk::ImageCopy::default()
            .src_subresource(from_layers)
            .src_offset(from_offset)
            .dst_subresource(to_layers)
            .dst_offset(to_offset)
            .extent(extent)];
        let (from, to) = (from.texture.raw().raw, to.texture.raw().raw);
        let device = &self.core.raw;
        unsafe { device.cmd_copy_image(commands, from, from_layout, to, to_layout, &regions) };
    }
}
