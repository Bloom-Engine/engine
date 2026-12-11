//! Writing to buffers and textures: the data is copied to memory both sides see,
//! and from there by commands that go ahead of the next submission.

use super::copies::{copy_extent, Image};
use super::queue::{Shared, State};
use super::{Buffer, Device, Queue, TexelCopyTextureInfo, Texture};
use crate::gpu::metal::{self, Blit};
use crate::gpu::types::{BufferDescriptor, BufferInitDescriptor};
use crate::gpu::BufferUsages;
use ::wgpu::{util::TextureDataOrder, Extent3d, TexelCopyBufferLayout, TextureDescriptor};
use objc2::rc::{Retained, Weak};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::*;

/// Something new that must read as zero. Zeroed only when it is first written to or
/// something is submitted: what is gone by then costs nothing, and is not kept.
pub struct Zero {
    object: Weak<AnyObject>,
    /// What it points to, to be found by.
    at: *const AnyObject,
    /// None for a buffer.
    texture: Option<::wgpu::wgt::TextureDescriptor<(), Vec<::wgpu::TextureFormat>>>,
}
// Metal's objects may be used from any thread.
unsafe impl Send for Zero {}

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

    /// All that is new and was not written to reads as zero from here on.
    pub fn zero_all(&mut self, shared: &Shared) {
        for zero in std::mem::take(&mut self.zeros) {
            self.zero(shared, zero);
        }
    }

    /// Before something is written to `object`.
    fn zero_first(&mut self, shared: &Shared, object: *const AnyObject) {
        // What is written to at once was made last.
        if let Some(found) = self.zeros.iter().rposition(|zero| zero.at == object) {
            let zero = self.zeros.remove(found);
            self.zero(shared, zero);
        }
    }

    fn zero(&mut self, shared: &Shared, zero: Zero) {
        let Some(object) = zero.object.load() else {
            return;
        };
        let uploads = self.uploads(shared);
        let (commands, blit) = (&uploads.commands, &mut uploads.blit);
        // It is what it was made as.
        match &zero.texture {
            None => {
                let buffer: Retained<ProtocolObject<dyn MTLBuffer>> =
                    unsafe { Retained::cast_unchecked(object) };
                metal::zero_buffer(commands, blit, &buffer.into());
            }
            Some(desc) => {
                let texture: Retained<ProtocolObject<dyn MTLTexture>> =
                    unsafe { Retained::cast_unchecked(object) };
                let desc = desc.map_label_and_view_formats(|_| None, |_| &[][..]);
                metal::zero_texture(commands, blit, &shared.zeros, &texture.into(), &desc);
            }
        }
    }

    pub fn blit(&mut self, shared: &Shared) -> &Blit {
        let uploads = self.uploads(shared);
        let commands = &uploads.commands;
        uploads.blit.get_or_insert_with(|| Blit::new(commands))
    }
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
            metal::Buffer::from(
                block.unwrap_or_else(|| panic!("gpu: no memory to write {size} bytes")),
            )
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

impl Queue {
    pub fn write_buffer(&self, buffer: &Buffer, offset: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        assert!(
            offset + data.len() as u64 <= buffer.size(),
            "gpu: writing {} bytes at {offset} of a buffer of {}",
            data.len(),
            buffer.size()
        );
        let mut state = self.0.state();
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
        if size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
            return;
        }
        let mut state = self.0.state();
        #[cfg(feature = "unwritten-check")]
        super::unwritten::written(to.texture.raw());
        state.zero_first(&self.0, to.texture.raw().as_object());
        let data = &data[layout.offset as usize..];
        let (block, at) = state.staging.filled(&self.0.raw, data);
        let image = Image::new(to.texture, layout, size);
        copy_extent(&to, size, &image, |part| {
            state.blit(&self.0).buffer_to_texture(&block, at, &part)
        });
    }
}

/// Bytes of new memory after which what was dropped meanwhile is freed if it can be.
const SWEEP: usize = 16 << 20;

impl Shared {
    fn zero_later(
        &self,
        object: &AnyObject,
        bytes: usize,
        texture: Option<::wgpu::wgt::TextureDescriptor<(), Vec<::wgpu::TextureFormat>>>,
    ) {
        let mut state = self.state();
        state.zeros.push(Zero {
            object: Weak::new(object),
            at: object,
            texture,
        });
        state.made += bytes;
        // A renderer that replaces its targets before it draws should not hold both.
        if state.made > SWEEP {
            state.made = 0;
            drop(state);
            self.sweep();
        }
    }
}

impl Device {
    pub fn create_buffer(&self, desc: &BufferDescriptor<'_>) -> Buffer {
        assert!(!desc.mapped_at_creation, "gpu: nothing maps a new buffer");
        let buffer = Buffer::new(&self.0, desc);
        if buffer.raw().storageMode() == MTLStorageMode::Private {
            self.0
                .zero_later(buffer.raw().as_object(), desc.size as usize, None);
        } else {
            metal::zero_shared(buffer.raw());
        }
        buffer
    }

    pub fn create_texture(&self, desc: &TextureDescriptor<'_>) -> Texture {
        let texture = Texture::new(&self.0, desc);
        #[cfg(feature = "unwritten-check")]
        super::unwritten::made(&texture, desc.label);
        let bytes = MTLAllocation::allocatedSize(&**texture.raw());
        let desc = desc.map_label_and_view_formats(|_| (), |_| Vec::new());
        self.0
            .zero_later(texture.raw().as_object(), bytes, Some(desc));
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
        // Every texel is written, so none is zeroed.
        let texture = Texture::new(&self.0, desc);
        let layers = desc.array_layer_count();
        let (block_width, block_height) = desc.format.block_dimensions();
        let block_bytes = desc.format.block_copy_size(None).expect("a plain format");
        let mut at = 0;
        let mut write = |layer, mip: u32| {
            let mut size = desc.mip_level_size(mip).expect("a mip of the texture");
            if desc.dimension != ::wgpu::TextureDimension::D3 {
                size.depth_or_array_layers = 1;
            }
            let row = size.width.div_ceil(block_width) * block_bytes;
            let rows = size.height.div_ceil(block_height);
            let bytes = (row * rows * size.depth_or_array_layers) as usize;
            queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: mip,
                    origin: ::wgpu::Origin3d {
                        z: layer,
                        ..Default::default()
                    },
                    aspect: ::wgpu::TextureAspect::All,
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
