//! Creating buffers and textures, and what the queue writes into them.
//!
//! New memory is zeroed, as wgpu's is. Not at once: that keeps every target a resize
//! replaces alive together. It is zeroed by the next submission, or before the first write,
//! and what was dropped by then is skipped.

use super::buffer::{self, RawBuffer};
use super::core::Core;
use super::device::{Shared, State};
use super::recorder::ImageState;
use super::{texture, Buffer, Device, Queue, Texture};
use crate::gpu::types::{BufferDescriptor, BufferInitDescriptor, BufferUsages};
use crate::gpu::util::TextureDataOrder;
use crate::gpu::TexelCopyBufferLayout;
use crate::gpu::TexelCopyTextureInfo;
use crate::gpu::{Extent3d, TextureDescriptor};
use ash::vk;
use std::sync::{Arc, Weak};

/// Something made and not yet zeroed.
pub enum Zero {
    Buffer(Weak<buffer::Info>, vk::Buffer),
    Texture(Weak<texture::Info>, Arc<ImageState>),
}

/// Memory the CPU fills and the GPU copies from. A block is used by one submission, then again.
pub type Block = RawBuffer;

const BLOCK: u64 = 4 << 20;
/// Free blocks kept for the next writes.
const KEPT: usize = 4;

#[derive(Default)]
pub struct Staging {
    current: Option<(Block, u64)>,
    used: Vec<Block>,
    free: Vec<Block>,
}

impl Staging {
    /// `size` bytes: the buffer, where in it, and the address.
    fn take(&mut self, core: &Arc<Core>, size: u64) -> (vk::Buffer, u64, *mut u8) {
        // Texel blocks are at most 16 bytes, and a copy starts at a multiple of them.
        let fits =
            |(block, at): &(Block, u64)| at.next_multiple_of(16) + size <= block.allocation.size;
        if !self.current.as_ref().is_some_and(fits) {
            let block = match self.free.iter().position(|b| b.allocation.size >= size) {
                Some(at) => self.free.swap_remove(at),
                None => {
                    let usage = vk::BufferUsageFlags::TRANSFER_SRC;
                    RawBuffer::new(core, size.max(BLOCK), usage, true)
                }
            };
            if let Some((full, _)) = self.current.replace((block, 0)) {
                self.used.push(full);
            }
        }
        let (block, at) = self.current.as_mut().expect("set above");
        let start = at.next_multiple_of(16);
        *at = start + size;
        (block.raw, start, unsafe {
            block.allocation.mapped.add(start as usize)
        })
    }

    fn filled(&mut self, core: &Arc<Core>, data: &[u8]) -> (vk::Buffer, u64) {
        let (buffer, at, address) = self.take(core, data.len() as u64);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), address, data.len()) };
        (buffer, at)
    }

    /// The blocks the submission being made reads.
    pub fn submitted(&mut self) -> Vec<Block> {
        self.used
            .extend(self.current.take().map(|(block, _)| block));
        std::mem::take(&mut self.used)
    }

    /// Their submission is done.
    pub fn returned(&mut self, blocks: &mut Vec<Block>) {
        for block in blocks.drain(..) {
            if self.free.len() < KEPT && block.allocation.size == BLOCK {
                self.free.push(block);
            }
        }
    }

    pub fn destroy(&mut self) {
        *self = Self::default();
    }
}

impl State {
    /// Zeroes what was made since the last submission and still lives.
    pub fn zero_all(&mut self, shared: &Shared) {
        for zero in std::mem::take(&mut self.zeros) {
            match zero {
                Zero::Buffer(info, raw) => {
                    if info.upgrade().is_some_and(|info| info.take_unzeroed()) {
                        self.zero_buffer(shared, raw);
                    }
                }
                Zero::Texture(info, image) => {
                    if info.upgrade().is_some_and(|info| info.take_unzeroed()) {
                        self.zero_texture(shared, &image);
                    }
                }
            }
        }
    }

    fn zero_buffer(&mut self, shared: &Shared, raw: vk::Buffer) {
        let writes = self.writes(&shared.core);
        let commands = writes.commands();
        unsafe {
            shared
                .core
                .raw
                .cmd_fill_buffer(commands, raw, 0, vk::WHOLE_SIZE, 0)
        };
        // A write to it may follow in these commands.
        writes.flush();
    }

    fn zero_texture(&mut self, shared: &Shared, image: &Arc<ImageState>) {
        let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let writes = self.writes(&shared.core);
        writes.require(image, 0..image.mips, 0..image.layers, layout);
        let commands = writes.flush();
        let ranges = [vk::ImageSubresourceRange::default()
            .aspect_mask(image.aspect)
            .level_count(image.mips)
            .layer_count(image.layers)];
        let device = &shared.core.raw;
        let depth = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        unsafe {
            if image.aspect.intersects(depth) {
                let zero = vk::ClearDepthStencilValue::default();
                device.cmd_clear_depth_stencil_image(commands, image.raw, layout, &zero, &ranges);
            } else {
                let zero = vk::ClearColorValue::default();
                device.cmd_clear_color_image(commands, image.raw, layout, &zero, &ranges);
            }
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
        // Its memory may be freed (`life.rs`).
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
        crate::gpu::totals::uploaded(true, data.len());
        let shared = &*self.0;
        let core = &shared.core;
        let mut state = shared.state();
        if buffer.take_unzeroed() && (offset != 0 || size < buffer.size()) {
            state.zero_buffer(shared, buffer.raw().raw);
        }
        let (from, from_at) = state.staging.filled(core, data);
        let to = buffer.raw().raw;
        let commands = state
            .writes(core)
            .commands_for_copy_into(to, offset..offset + size);
        let regions = [vk::BufferCopy::default()
            .src_offset(from_at)
            .dst_offset(offset)
            .size(size)];
        unsafe { core.raw.cmd_copy_buffer(commands, from, to, &regions) };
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
        // Its memory may be freed (`life.rs`).
        if to.texture.life().destroyed() {
            let message = format!("write_texture: the texture {}", to.texture.life().why());
            return self.0.errors.invalid(message);
        }
        if let Some(why) = crate::gpu::copy_check::refused(to.texture.format(), to.aspect) {
            return self.0.errors.invalid(format!("write_texture: {why}"));
        }
        crate::gpu::totals::uploaded(false, data.len());
        let shared = &*self.0;
        let core = &shared.core;
        let mut state = shared.state();
        let texture = to.texture;
        let all = texture.mip_level_count() == 1 && size == texture.size();
        if texture.take_unzeroed() && !all {
            state.zero_texture(shared, &texture.raw().state);
        }
        let from = &data[layout.offset as usize..];
        let (from, from_at) = state.staging.filled(core, from);
        let layout = TexelCopyBufferLayout {
            offset: from_at,
            ..layout
        };
        state
            .writes(core)
            .buffer_to_texture(from, layout, &to, size);
    }
}

impl Device {
    pub fn create_buffer(&self, desc: &BufferDescriptor<'_>) -> Buffer {
        let buffer = Buffer::new(&self.0, desc);
        // A destroyed device zeroes nothing: it runs nothing more.
        if buffer.unzeroed() && !self.0.errors.is_lost() {
            let zero = Zero::Buffer(buffer.info(), buffer.raw().raw);
            self.0.state().zeros.push(zero);
        }
        buffer
    }

    /// Why `desc` may not be made. A format this backend has none of: always (never a panic). With
    /// `Validation::Full`, a format of a feature the device was not asked for, and one the device
    /// cannot make even with it (its format properties).
    fn refused(&self, desc: &TextureDescriptor<'_>) -> Option<String> {
        let has = |format| crate::gpu::vulkan::convert::try_format(format).is_some();
        let size = || crate::gpu::feature_check::size(&self.0.limits, desc);
        crate::gpu::feature_check::unmapped(has, desc)
            .or_else(size)
            .or_else(|| {
                let full = self.0.errors.full();
                let lacks = || crate::gpu::feature_check::texture(self.0.features, desc);
                full.then(|| lacks().or_else(|| Texture::unmakeable(&self.0.core, desc)))?
            })
    }

    pub fn create_texture(&self, desc: &TextureDescriptor<'_>) -> Texture {
        // One that may not be made: an error, and an invalid texture of a plain format, small if
        // the device cannot make even that at this size.
        let refused = self.refused(desc);
        let instead = refused.as_ref().map(|why| {
            use crate::gpu::feature_check::instead;
            self.0.errors.invalid(why.clone());
            let fits = instead(&self.0.limits, desc, false);
            match Texture::unmakeable(&self.0.core, &fits) {
                None => fits,
                Some(_) => instead(&self.0.limits, desc, true),
            }
        });
        let desc = instead.as_ref().unwrap_or(desc);
        let texture = Texture::new(&self.0.core, desc);
        // A compressed format cannot be cleared, and is made to be written all over.
        // A destroyed device zeroes nothing: it runs nothing more.
        if desc.format.is_compressed() || self.0.errors.is_lost() {
            texture.take_unzeroed();
        } else {
            let zero = Zero::Texture(texture.info(), texture.raw().state.clone());
            self.0.state().zeros.push(zero);
        }
        // Refused, or made by a destroyed device (`Device::destroy`, which no error reports).
        if refused.is_some() || self.0.errors.is_lost() {
            texture.life().invalidate();
        }
        texture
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
        if length == size {
            // Every byte is written, so none is zeroed.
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
        // A texture that may not be made, or one of a destroyed device: what `create_texture`
        // makes of it, unwritten.
        if self.refused(desc).is_some() || self.0.errors.is_lost() {
            return self.create_texture(desc);
        }
        // Every texel is written, so none is zeroed.
        let texture = Texture::new(&self.0.core, desc);
        texture.take_unzeroed();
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
