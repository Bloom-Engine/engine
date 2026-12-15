//! Writing to buffers and textures: the data is copied to memory both sides see,
//! and from there by commands that go ahead of the next submission.

use super::commands::first_of_copy;
use super::copies::{copy_extent, Image};
use super::queue::{Shared, State};
use super::{Buffer, Device, Queue, Texture};
use crate::gpu::metal::{self, Blit};
use crate::gpu::types::{BufferDescriptor, BufferInitDescriptor};
use crate::gpu::util::TextureDataOrder;
use crate::gpu::BufferUsages;
use crate::gpu::TexelCopyBufferLayout;
use crate::gpu::TexelCopyTextureInfo;
use crate::gpu::{Extent3d, TextureDescriptor};
use objc2_metal::*;

#[derive(Debug)]
pub struct Uploads {
    // Ended before the commands are committed.
    pub blit: Option<Blit>,
    pub commands: metal::CommandBuffer,
}

impl Uploads {
    pub fn finish(mut self) -> metal::CommandBuffer {
        self.blit = None;
        self.commands
    }
}

impl State {
    pub fn uploads(&mut self, shared: &Shared) -> &mut Uploads {
        self.uploads.get_or_insert_with(|| Uploads {
            blit: None,
            commands: shared.new_writes(),
        })
    }

    pub fn blit(&mut self, shared: &Shared) -> &Blit {
        let uploads = self.uploads(shared);
        let commands = &uploads.commands;
        uploads.blit.get_or_insert_with(|| Blit::new(commands))
    }
}

/// A staging block's bytes in or out of `gpu::memory`.
fn staging_memory(block: &metal::Buffer, sign: i64) {
    crate::gpu::memory::add(
        crate::gpu::memory::Kind::Staging,
        sign * block.length() as i64,
    );
}

/// Memory for writes, in blocks that a submission takes along and gives back.
#[derive(Default)]
pub struct Staging {
    free: Vec<metal::Buffer>,
    current: Option<(metal::Buffer, usize)>,
    full: Vec<metal::Buffer>,
}

const BLOCK: usize = 1 << 20;
/// Blocks kept for later. More than that were a loading screen's.
const FREE_BLOCKS: usize = 16;

impl Staging {
    /// `size` bytes at the returned offset.
    fn take(&mut self, device: &metal::Device, size: usize) -> (metal::Buffer, usize) {
        if let Some((block, used)) = &mut self.current {
            let at = used.next_multiple_of(16);
            if at + size <= block.length() {
                *used = at + size;
                return (block.clone(), at);
            }
        }
        let new = |size| {
            let options = MTLResourceOptions::StorageModeShared
                | MTLResourceOptions::CPUCacheModeWriteCombined;
            let block = device.newBufferWithLength_options(size, options);
            let block = metal::Buffer::from(
                block.unwrap_or_else(|| panic!("gpu: no memory to write {size} bytes")),
            );
            staging_memory(&block, 1);
            block
        };
        if size > BLOCK / 4 {
            let own = new(size);
            self.full.push(own.clone());
            return (own, 0);
        }
        let block = self.free.pop().unwrap_or_else(|| new(BLOCK));
        let before = self.current.replace((block.clone(), size));
        self.full.extend(before.map(|(block, _)| block));
        (block, 0)
    }

    pub fn submitted(&mut self) -> Vec<metal::Buffer> {
        self.full
            .extend(self.current.take().map(|(block, _)| block));
        std::mem::take(&mut self.full)
    }

    pub fn returned(&mut self, blocks: &mut Vec<metal::Buffer>) {
        for block in blocks.drain(..) {
            if block.length() == BLOCK && self.free.len() < FREE_BLOCKS {
                self.free.push(block);
            } else {
                staging_memory(&block, -1);
            }
        }
    }

    fn filled(&mut self, device: &metal::Device, data: &[u8]) -> (metal::Buffer, usize) {
        let (block, at) = self.take(device, data.len());
        unsafe {
            let to = block.contents().as_ptr().cast::<u8>().add(at);
            std::ptr::copy_nonoverlapping(data.as_ptr(), to, data.len());
        }
        (block, at)
    }
}

impl Drop for Staging {
    /// What the queue still holds (blocks a submission took along come back to it first).
    fn drop(&mut self) {
        let current = self.current.iter().map(|(block, _)| block);
        for block in self.free.iter().chain(current).chain(self.full.iter()) {
            staging_memory(block, -1);
        }
    }
}

impl Queue {
    pub fn write_buffer(&self, buffer: &Buffer, offset: u64, data: &[u8]) {
        // A destroyed or lost device writes nothing, and says nothing.
        if data.is_empty() || self.0.errors.is_lost() {
            return;
        }
        let size = data.len() as u64;
        // Its memory may be emptied (`life.rs`).
        if buffer.life().destroyed() {
            let message = format!("write_buffer: {} is destroyed", buffer.name());
            return self.0.errors.invalid(message);
        }
        if !crate::gpu::device_errors::fits(offset, size, buffer.size()) {
            let message = format!(
                "write_buffer: {size} bytes at {offset} of {}",
                buffer.name()
            );
            return self.0.errors.invalid(message);
        }
        let mut state = self.0.state();
        // Again under the lock: a destroy and a collect between the check above and here may have
        // emptied it, and none can once the write is pending (`Shared::unused`).
        if buffer.life().destroyed() {
            drop(state);
            let message = format!("write_buffer: {} is destroyed", buffer.name());
            return self.0.errors.invalid(message);
        }
        crate::gpu::totals::uploaded(true, data.len());
        state.zero_first(&self.0, buffer.raw().as_object());
        let (block, at) = state.staging.filled(&self.0.raw, data);
        let blit = state.blit(&self.0);
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &block,
                at,
                buffer.raw(),
                offset as usize,
                data.len(),
            )
        };
    }

    pub fn write_texture(
        &self,
        to: TexelCopyTextureInfo<'_>,
        data: &[u8],
        layout: TexelCopyBufferLayout,
        size: Extent3d,
    ) {
        let empty = size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0;
        if empty || self.0.errors.is_lost() {
            return;
        }
        if let Some(why) = crate::gpu::copy_check::refused(to.texture.format(), to.aspect) {
            return self.0.errors.invalid(format!("write_texture: {why}"));
        }
        // Its memory may be emptied (`life.rs`).
        if to.texture.life().destroyed() {
            let message = format!("write_texture: the texture {}", to.texture.life().why());
            return self.0.errors.invalid(message);
        }
        let mut state = self.0.state();
        // Again under the lock, as in `write_buffer`.
        if to.texture.life().destroyed() {
            drop(state);
            let message = format!("write_texture: the texture {}", to.texture.life().why());
            return self.0.errors.invalid(message);
        }
        crate::gpu::totals::uploaded(false, data.len());
        #[cfg(feature = "unwritten-check")]
        super::unwritten::written(to.texture.raw());
        state.settle_one(&self.0, to.texture, first_of_copy(&to, size));
        let data = &data[layout.offset as usize..];
        let (block, at) = state.staging.filled(&self.0.raw, data);
        let image = Image::new(to.texture, to.aspect, layout, size);
        copy_extent(&to, size, &image, |part| {
            state.blit(&self.0).buffer_to_texture(&block, at, &part)
        });
    }
}

impl Device {
    pub fn create_buffer(&self, desc: &BufferDescriptor<'_>) -> Buffer {
        let buffer = Buffer::new(&self.0, desc);
        // A destroyed device zeroes nothing: it runs nothing more.
        if self.0.errors.is_lost() {
            return buffer;
        }
        if buffer.raw().storageMode() == MTLStorageMode::Private {
            self.0.zero_later(buffer.raw());
            self.0.made(desc.size as usize);
        } else {
            metal::zero_shared(buffer.raw());
        }
        buffer
    }

    /// Why `desc` may not be made. A format this backend has none of: always (never a panic). With
    /// `Validation::Full`, a format of a feature the device was not asked for.
    fn refused(&self, desc: &TextureDescriptor<'_>) -> Option<String> {
        let has = |format| super::adapter::has_format(&self.0.raw, format);
        let size = || crate::gpu::feature_check::size(&self.0.limits, desc);
        crate::gpu::feature_check::unmapped(has, desc)
            .or_else(size)
            .or_else(|| {
                let full = self.0.errors.full();
                full.then(|| crate::gpu::feature_check::texture(self.0.features, desc))?
            })
    }

    pub fn create_texture(&self, desc: &TextureDescriptor<'_>) -> Texture {
        use crate::gpu::feature_check::instead;
        // One that may not be made: an error, and an invalid texture of a plain format.
        let refused = self.refused(desc);
        let fits = refused.as_ref().map(|why| {
            self.0.errors.invalid(why.clone());
            instead(&self.0.limits, desc, false)
        });
        let wanted = fits.as_ref().unwrap_or(desc);
        // One Metal does not make, even with the feature (`try_new`): an error unless one was
        // said above, and an invalid texture of a plain format, small if Metal makes none even
        // at this size.
        let (texture, unmade) = match Texture::try_new(&self.0, wanted) {
            Some(texture) => (texture, false),
            None => {
                if refused.is_none() {
                    let label = desc.label.unwrap_or("(unlabeled)");
                    let format = desc.format;
                    let why = format!(
                        "texture {label:?}: Metal made no {format:?} texture of this size and usage"
                    );
                    self.0.errors.invalid(why);
                }
                let texture = Texture::try_new(&self.0, &instead(&self.0.limits, desc, false))
                    .unwrap_or_else(|| Texture::new(&self.0, &instead(&self.0.limits, desc, true)));
                (texture, true)
            }
        };
        texture.reads_as_zero();
        #[cfg(feature = "unwritten-check")]
        {
            super::unwritten::made(&texture, desc.label);
            self.0.spoil(&texture);
        }
        self.0.made(MTLAllocation::allocatedSize(&**texture.raw()));
        // Refused, unmade, or made by a destroyed device (`Device::destroy`, no error says so).
        if refused.is_some() || unmade || self.0.errors.is_lost() {
            texture.life().invalidate();
        }
        texture
    }
}

/// `device.create_buffer_init` and `device.create_texture_with_data`.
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
        let buffer = Buffer::new(
            &self.0,
            &BufferDescriptor {
                label: desc.label,
                size: size as u64,
                usage: desc.usage | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        );
        let queue = Queue(self.0.clone());
        queue.write_buffer(&buffer, 0, &desc.contents[..length / 4 * 4]);
        if length < size {
            let mut tail = [0; 4];
            let rest = &desc.contents[length / 4 * 4..];
            tail[..rest.len()].copy_from_slice(rest);
            queue.write_buffer(&buffer, (size - 4) as u64, &tail);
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
        // Data that cannot be written: an error, and an invalid texture, unwritten.
        if let Some(why) = crate::gpu::feature_check::with_data(desc, data.len()) {
            self.0.errors.invalid(why);
            let texture = self.create_texture(&crate::gpu::feature_check::instead(
                &self.0.limits,
                desc,
                false,
            ));
            texture.life().invalidate();
            return texture;
        }
        // A texture that may not be made: what `create_texture` makes of it, unwritten.
        if self.refused(desc).is_some() {
            return self.create_texture(desc);
        }
        // Every texel is written, so none is zeroed.
        let Some(texture) = Texture::try_new(&self.0, desc) else {
            return self.create_texture(desc);
        };
        let layers = desc.array_layer_count();
        let (block_width, block_height) = desc.format.block_dimensions();
        let block_bytes = desc.format.block_copy_size(None).expect("a plain format");
        let mut at = 0;
        let mut write = |layer, mip: u32| {
            let mut size = desc.mip_level_size(mip).expect("a mip of the texture");
            if desc.dimension != crate::gpu::TextureDimension::D3 {
                size.depth_or_array_layers = 1;
            }
            let row = size.width.div_ceil(block_width) * block_bytes;
            let rows = size.height.div_ceil(block_height);
            let bytes = (row * rows * size.depth_or_array_layers) as usize;
            queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip,
                    origin: crate::gpu::Origin3d {
                        z: layer,
                        ..Default::default()
                    },
                    aspect: crate::gpu::TextureAspect::All,
                },
                &data[at..at + bytes],
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(rows),
                },
                size,
            );
            at += bytes;
        };
        match order {
            TextureDataOrder::LayerMajor => {
                (0..layers).for_each(|l| (0..desc.mip_level_count).for_each(|m| write(l, m)))
            }
            TextureDataOrder::MipMajor => {
                (0..desc.mip_level_count).for_each(|m| (0..layers).for_each(|l| write(l, m)))
            }
        }
        texture
    }
}
