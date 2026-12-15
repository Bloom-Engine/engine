//! Making buffers and textures, and writing into them through the queue.

use super::super::imports;
use super::names;
use super::{
    Buffer, Device, Extent3d, Origin3d, Queue, TexelCopyBufferLayout, TexelCopyTextureInfo,
    Texture, TextureAspect, TextureDescriptor, TextureDimension,
};
use crate::gpu::util::TextureDataOrder;
use crate::gpu::{BufferDescriptor, BufferInitDescriptor, BufferUsages};

impl Queue {
    pub fn write_buffer(&self, buffer: &Buffer, offset: u64, data: &[u8]) {
        crate::gpu::totals::uploaded(true, data.len());
        unsafe { imports::write_buffer(buffer.handle(), offset as f64, data.as_ptr(), data.len()) };
    }

    pub fn write_texture(
        &self,
        to: TexelCopyTextureInfo<'_>,
        data: &[u8],
        layout: TexelCopyBufferLayout,
        size: Extent3d,
    ) {
        if size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
            return;
        }
        crate::gpu::totals::uploaded(false, data.len());
        let data = &data[layout.offset as usize..];
        unsafe {
            imports::write_texture(
                to.texture.handle(),
                to.mip_level,
                to.origin.x,
                to.origin.y,
                to.origin.z,
                names::aspect(to.aspect),
                data.as_ptr(),
                data.len(),
                layout.bytes_per_row.unwrap_or(0),
                layout.rows_per_image.unwrap_or(0),
                size.width,
                size.height,
                size.depth_or_array_layers,
            )
        };
    }
}

impl Device {
    pub fn create_buffer(&self, desc: &BufferDescriptor<'_>) -> Buffer {
        Buffer::new(desc)
    }

    pub fn create_texture(&self, desc: &TextureDescriptor<'_>) -> Texture {
        Texture::new(desc)
    }
}

pub trait DeviceExt {
    fn create_buffer_init(&self, desc: &BufferInitDescriptor<'_>) -> Buffer;

    fn create_texture_with_data(
        &self,
        queue: &Queue,
        desc: &TextureDescriptor<'_>,
        order: TextureDataOrder,
        data: &[u8],
    ) -> Texture;
}

impl DeviceExt for Device {
    fn create_buffer_init(&self, desc: &BufferInitDescriptor<'_>) -> Buffer {
        let length = desc.contents.len();
        let size = length.next_multiple_of(4).max(4);
        let buffer = Buffer::new(&BufferDescriptor {
            label: desc.label,
            size: size as u64,
            usage: desc.usage | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let queue = Queue(self.clone());
        if length == size {
            queue.write_buffer(&buffer, 0, desc.contents);
        } else {
            let mut padded = vec![0; size];
            padded[..length].copy_from_slice(desc.contents);
            queue.write_buffer(&buffer, 0, &padded);
        }
        buffer
    }

    fn create_texture_with_data(
        &self,
        queue: &Queue,
        desc: &TextureDescriptor<'_>,
        order: TextureDataOrder,
        data: &[u8],
    ) -> Texture {
        // As wgpu does: the data is written through the queue, whatever the caller asked for.
        let mut desc = desc.clone();
        desc.usage |= super::TextureUsages::COPY_DST;
        let desc = &desc;
        let texture = Texture::new(desc);
        let layers = desc.array_layer_count();
        let (block_width, block_height) = desc.format.block_dimensions();
        let block_bytes = desc.format.block_copy_size(None).expect("a plain format");
        let mut at = 0;
        let mut write = |layer, mip: u32| {
            let mut size = desc.mip_level_size(mip).expect("a mip of the texture");
            if desc.dimension != TextureDimension::D3 {
                size.depth_or_array_layers = 1;
            }
            let row = size.width.div_ceil(block_width) * block_bytes;
            let rows = size.height.div_ceil(block_height);
            let bytes = (row * rows * size.depth_or_array_layers) as usize;
            // A block-compressed mip smaller than a block is still a whole block of data.
            let physical = Extent3d {
                width: size.width.div_ceil(block_width) * block_width,
                height: rows * block_height,
                depth_or_array_layers: size.depth_or_array_layers,
            };
            queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip,
                    origin: Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: TextureAspect::All,
                },
                &data[at..at + bytes],
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(rows),
                },
                physical,
            );
            at += bytes;
        };
        match order {
            TextureDataOrder::LayerMajor => {
                for layer in 0..layers {
                    for mip in 0..desc.mip_level_count {
                        write(layer, mip);
                    }
                }
            }
            TextureDataOrder::MipMajor => {
                for mip in 0..desc.mip_level_count {
                    for layer in 0..layers {
                        write(layer, mip);
                    }
                }
            }
        }
        texture
    }
}
