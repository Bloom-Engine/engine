//! Creating buffers and textures, and what the queue writes into them.
//!
//! New memory is zeroed, as wgpu's is, and as Direct3D 12 does not do with
//! `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`. Not at once: that keeps every target a resize replaces
//! alive together. It is zeroed by the next submission, or before the first write, and what
//! was dropped by then is skipped. A render target is cleared, a depth target too; any other
//! texture, and a buffer, is copied over from a buffer of zeros.
//!
//! With the feature `d3d12-garbage`, new memory is filled with a pattern when it is made, by
//! the commands that go first in the next submission: a texture or buffer that is used before
//! it is zeroed or written shows the pattern, and the golden frames say so. The proof that
//! zeroing is complete. That it would show: with `BGPU_MEASURE_SKIP_ZEROING=1` as well, no
//! zero is written, on purpose.

use super::buffer::{self, Heap, RawBuffer};
use super::core::Core;
use super::device::{Shared, State, Written};
use super::recorder::{self, ImageState};
use super::{texture, Buffer, Device, Queue, Texture};
use crate::gpu::types::{BufferDescriptor, BufferInitDescriptor, BufferUsages};
use crate::gpu::util::TextureDataOrder;
use crate::gpu::TexelCopyTextureInfo;
use crate::gpu::{
    Extent3d, TexelCopyBufferLayout, TextureAspect, TextureDescriptor, TextureDimension,
    TextureFormat, TextureUsages,
};
use std::sync::{Arc, Weak};
use windows::Win32::Graphics::Direct3D12::*;

/// Something made and not yet zeroed.
pub enum Zero {
    /// The buffer is named, not counted: it is used only while its `Info` lives, and the
    /// buffer with it.
    Buffer(Weak<buffer::Info>, Unowned, u64),
    Texture(Weak<texture::Info>, Arc<ImageState>, Plain),
}

/// A resource named and not counted.
pub struct Unowned(std::mem::ManuallyDrop<ID3D12Resource>);
// SAFETY: a free-threaded object.
unsafe impl Send for Unowned {}

impl Unowned {
    pub fn new(resource: &ID3D12Resource) -> Self {
        Self(unsafe { std::mem::transmute_copy(resource) })
    }
}

/// What a texture is, for zeroing it.
#[derive(Clone, Copy)]
pub struct Plain {
    pub format: TextureFormat,
    pub size: Extent3d,
    pub dimension: TextureDimension,
    pub target: bool,
}

/// Memory the CPU fills and the GPU copies from. A block is used by one submission, then
/// again.
pub type Block = RawBuffer;

const BLOCK: u64 = 4 << 20;
const KEPT: usize = 4;
/// The buffer of zeros memory is copied from.
pub const ZEROS: u64 = 1 << 20;

#[derive(Default)]
pub struct Staging {
    current: Option<(Block, u64)>,
    used: Vec<Block>,
    free: Vec<Block>,
    /// Zeros (with `d3d12-garbage`, after them the pattern), never written again.
    zeros: Option<RawBuffer>,
}

impl Staging {
    /// `size` bytes at a multiple of `align`: the buffer, where in it, and the address.
    fn take(&mut self, core: &Arc<Core>, size: u64, align: u64) -> (ID3D12Resource, u64, *mut u8) {
        let fits = |(block, at): &(Block, u64)| at.next_multiple_of(align) + size <= block.size;
        if !self.current.as_ref().is_some_and(fits) {
            let block = match self.free.iter().position(|b| b.size >= size) {
                Some(at) => self.free.swap_remove(at),
                None => RawBuffer::new(core, size.max(BLOCK), Heap::Upload, false),
            };
            if let Some((full, _)) = self.current.replace((block, 0)) {
                self.used.push(full);
            }
        }
        let (block, at) = self.current.as_mut().expect("set above");
        let start = at.next_multiple_of(align);
        *at = start + size;
        (block.raw.0.clone(), start, unsafe {
            block.mapped.0.add(start as usize)
        })
    }

    fn filled(&mut self, core: &Arc<Core>, data: &[u8]) -> (ID3D12Resource, u64) {
        let (buffer, at, address) = self.take(core, data.len() as u64, 16);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), address, data.len()) };
        (buffer, at)
    }

    fn zeros(&mut self, core: &Arc<Core>) -> ID3D12Resource {
        let made = self.zeros.get_or_insert_with(|| {
            let size = ZEROS
                * if cfg!(feature = "d3d12-garbage") {
                    2
                } else {
                    1
                };
            let made = RawBuffer::new(core, size, Heap::Upload, false);
            unsafe {
                std::ptr::write_bytes(made.mapped.0, 0, ZEROS as usize);
                if cfg!(feature = "d3d12-garbage") {
                    std::ptr::write_bytes(made.mapped.0.add(ZEROS as usize), 0xA5, ZEROS as usize);
                }
            }
            made
        });
        made.raw.0.clone()
    }

    pub fn submitted(&mut self) -> Vec<Block> {
        self.used
            .extend(self.current.take().map(|(block, _)| block));
        std::mem::take(&mut self.used)
    }

    pub fn returned(&mut self, blocks: &mut Vec<Block>) {
        for block in blocks.drain(..) {
            if self.free.len() < KEPT && block.size == BLOCK {
                self.free.push(block);
            }
        }
    }

    pub fn destroy(&mut self) {
        *self = Self::default();
    }
}

/// With `d3d12-garbage` and `BGPU_MEASURE_SKIP_ZEROING=1`: zeros are not written, so the
/// garbage shows wherever zeroing was needed.
fn skipping_zeros() -> bool {
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(feature = "d3d12-garbage")
        && *SKIP.get_or_init(|| crate::gpu::measure::var("SKIP_ZEROING").as_deref() == Some("1"))
}

/// Where in the buffer of zeros a fill copies from: the zeros, or with `d3d12-garbage` the
/// pattern.
fn source(garbage: bool) -> u64 {
    match garbage {
        true => ZEROS,
        false => 0,
    }
}

impl State {
    /// The buffer of zeros, for `CommandEncoder::clear_buffer`.
    pub fn zeros_buffer(&mut self, core: &Arc<Core>) -> ID3D12Resource {
        self.staging.zeros(core)
    }

    /// Zeroes what was made since the last submission and still lives.
    pub fn zero_all(&mut self, shared: &Shared) {
        let zeros = std::mem::take(&mut self.zeros);
        for zero in zeros {
            match zero {
                Zero::Buffer(info, raw, size) => {
                    if info.upgrade().is_some_and(|info| info.take_unzeroed()) {
                        self.fill_buffer(shared, &raw.0, size, false);
                    }
                }
                Zero::Texture(info, image, plain) => {
                    if info.upgrade().is_some_and(|info| info.take_unzeroed()) {
                        self.fill_texture(shared, &image, plain, false);
                    }
                }
            }
        }
    }

    pub fn fill_buffer(&mut self, shared: &Shared, raw: &ID3D12Resource, size: u64, garbage: bool) {
        if !garbage && skipping_zeros() {
            return;
        }
        let zeros = self.staging.zeros(&shared.core);
        let list = self.writes(&shared.core).flush();
        let mut at = 0;
        while at < size {
            let part = (size - at).min(ZEROS);
            unsafe { list.CopyBufferRegion(raw, at, &zeros, source(garbage), part) };
            at += part;
        }
    }

    pub fn fill_texture(
        &mut self,
        shared: &Shared,
        image: &Arc<ImageState>,
        plain: Plain,
        garbage: bool,
    ) {
        if !garbage && skipping_zeros() {
            return;
        }
        let core = shared.core.clone();
        let depth = plain.format.is_depth_stencil_format();
        if plain.target || depth {
            let layout = match depth {
                true => recorder::DEPTH,
                false => recorder::COLOR,
            };
            let writes = self.writes(&core);
            writes.require(image, 0..image.mips, 0..image.layers, layout);
            let list = writes.flush();
            // The pattern of a target is a clear to a colour that is not black.
            let value = if garbage { 0.65 } else { 0.0 };
            // A multisampled target is cleared through a multisampled view.
            let multisampled = unsafe { image.raw.0.GetDesc() }.SampleDesc.Count > 1;
            for mip in 0..image.mips {
                let size = plain.size.mip_level_size(mip, plain.dimension);
                let layers = match plain.dimension {
                    TextureDimension::D3 => size.depth_or_array_layers,
                    _ => image.layers,
                };
                if depth {
                    let slot = core.dsv.take();
                    let mut desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                        Format: super::convert::format(plain.format),
                        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                        Flags: D3D12_DSV_FLAG_NONE,
                        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                            Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                                MipSlice: mip,
                                FirstArraySlice: 0,
                                ArraySize: layers,
                            },
                        },
                    };
                    if multisampled {
                        desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
                        desc.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_DSV {
                            FirstArraySlice: 0,
                            ArraySize: layers,
                        };
                    }
                    let flags = match plain.format.has_stencil_aspect() {
                        true => D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                        false => D3D12_CLEAR_FLAG_DEPTH,
                    };
                    unsafe {
                        core.raw
                            .CreateDepthStencilView(&image.raw.0, Some(&desc), slot.handle);
                        list.ClearDepthStencilView(slot.handle, flags, value, 0, None);
                    }
                    core.dsv.give_back(slot);
                } else {
                    let slot = core.rtv.take();
                    let mut desc = D3D12_RENDER_TARGET_VIEW_DESC {
                        Format: super::convert::format(plain.format),
                        ..Default::default()
                    };
                    if plain.dimension == TextureDimension::D3 {
                        desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                        desc.Anonymous.Texture3D = D3D12_TEX3D_RTV {
                            MipSlice: mip,
                            FirstWSlice: 0,
                            WSize: layers,
                        };
                    } else if multisampled {
                        desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
                        desc.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_RTV {
                            FirstArraySlice: 0,
                            ArraySize: layers,
                        };
                    } else {
                        desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                        desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_RTV {
                            MipSlice: mip,
                            FirstArraySlice: 0,
                            ArraySize: layers,
                            PlaneSlice: 0,
                        };
                    }
                    unsafe {
                        core.raw
                            .CreateRenderTargetView(&image.raw.0, Some(&desc), slot.handle);
                        list.ClearRenderTargetView(slot.handle, &[value; 4], None);
                    }
                    core.rtv.give_back(slot);
                }
            }
            return;
        }
        let zeros = self.staging.zeros(&core);
        let writes = self.writes(&core);
        writes.require(image, 0..image.mips, 0..image.layers, recorder::COPY_TO);
        let list = writes.flush();
        let (block_width, block_height) = plain.format.block_dimensions();
        let block_bytes = plain.format.block_copy_size(None).expect("a plain format");
        let format = super::convert::copy_format(plain.format, false);
        for mip in 0..image.mips {
            let size = plain.size.mip_level_size(mip, plain.dimension);
            let width = size.width.next_multiple_of(block_width);
            let rows = size.height.div_ceil(block_height);
            let pitch = (width / block_width * block_bytes).next_multiple_of(256);
            let band = (ZEROS / pitch as u64).max(1) as u32;
            let (layers, depth) = match plain.dimension {
                TextureDimension::D3 => (1, size.depth_or_array_layers),
                _ => (image.layers, 1),
            };
            for layer in 0..layers {
                let index = mip + layer * image.mips;
                let target = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: unsafe { std::mem::transmute_copy(&image.raw.0) },
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: index,
                    },
                };
                for z in 0..depth {
                    let mut row = 0;
                    while row < rows {
                        let count = band.min(rows - row);
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: unsafe { std::mem::transmute_copy(&zeros) },
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                    Offset: source(garbage),
                                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                        Format: format,
                                        Width: width,
                                        Height: count * block_height,
                                        Depth: 1,
                                        RowPitch: pitch,
                                    },
                                },
                            },
                        };
                        let y = row * block_height;
                        unsafe { list.CopyTextureRegion(&target, 0, y, z, &from, None) };
                        row += count;
                    }
                }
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
        let raw = buffer.raw();
        state.hold(Written::Buffer(raw.clone()));
        if buffer.take_unzeroed() && (offset != 0 || size < buffer.size()) {
            state.fill_buffer(shared, &raw.raw, raw.size, false);
        }
        let (from, from_at) = state.staging.filled(core, data);
        let list = state
            .writes(core)
            .commands_for_copy_into(&raw.raw, offset..offset + size);
        unsafe { list.CopyBufferRegion(&raw.raw.0, offset, &from, from_at, size) };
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
        state.hold(Written::Texture(texture.raw().clone()));
        // All of it: every mip, every texel and every plane (one aspect of depth and stencil
        // leaves the other unwritten).
        let all = texture.mip_level_count() == 1
            && size == texture.size()
            && (to.aspect == TextureAspect::All || super::texture::planes(texture.format()) == 1);
        if texture.take_unzeroed() && !all {
            let plain = plain(
                texture.format(),
                texture.size(),
                texture.dimension(),
                texture.usage(),
            );
            state.fill_texture(shared, &texture.raw().state, plain, false);
        }
        // Rows 256 bytes apart, from a multiple of 512: as Direct3D 12 wants them.
        let format = texture.format();
        let (block_width, block_height) = format.block_dimensions();
        let block_bytes = format
            .block_copy_size(Some(to.aspect))
            .expect("gpu: a format to copy");
        let row = size.width.div_ceil(block_width) * block_bytes;
        let rows = size.height.div_ceil(block_height);
        let pitch = row.next_multiple_of(256);
        let from_pitch = layout.bytes_per_row.unwrap_or(row) as usize;
        let from_rows = layout.rows_per_image.unwrap_or(rows) as usize;
        let layers = size.depth_or_array_layers;
        let bytes = pitch as u64 * rows as u64 * layers as u64;
        let (buffer, at, address) = state.staging.take(core, bytes, 512);
        for layer in 0..layers as usize {
            for r in 0..rows as usize {
                let from = layout.offset as usize + (layer * from_rows + r) * from_pitch;
                let to_at = (layer * rows as usize + r) * pitch as usize;
                let source = &data[from..from + row as usize];
                unsafe {
                    std::ptr::copy_nonoverlapping(source.as_ptr(), address.add(to_at), row as usize)
                };
            }
        }
        let layout = TexelCopyBufferLayout {
            offset: at,
            bytes_per_row: Some(pitch),
            rows_per_image: Some(rows),
        };
        state
            .writes(core)
            .buffer_to_texture(&buffer, layout, &to, size);
    }
}

/// With `d3d12-garbage`: the pattern into new memory the GPU alone sees.
fn garbage_buffer(shared: &Shared, buffer: &Buffer) {
    if cfg!(feature = "d3d12-garbage") && buffer.unzeroed() {
        let raw = buffer.raw();
        let mut state = shared.state();
        state.hold(Written::Buffer(raw.clone()));
        state.fill_buffer(shared, &raw.raw, raw.size, true);
    }
}

fn garbage_texture(shared: &Shared, texture: &Texture) {
    if cfg!(feature = "d3d12-garbage") && !texture.format().is_compressed() {
        let plain = plain(
            texture.format(),
            texture.size(),
            texture.dimension(),
            texture.usage(),
        );
        let mut state = shared.state();
        state.hold(Written::Texture(texture.raw().clone()));
        state.fill_texture(shared, &texture.raw().state, plain, true);
    }
}

pub fn plain(
    format: TextureFormat,
    size: Extent3d,
    dimension: TextureDimension,
    usage: TextureUsages,
) -> Plain {
    Plain {
        format,
        size,
        dimension,
        target: usage.contains(TextureUsages::RENDER_ATTACHMENT),
    }
}

impl Device {
    pub fn create_buffer(&self, desc: &BufferDescriptor<'_>) -> Buffer {
        self.0.sweep();
        let buffer = Buffer::new(&self.0, desc);
        garbage_buffer(&self.0, &buffer);
        // A destroyed device zeroes nothing: it runs nothing more.
        if buffer.unzeroed() && !self.0.errors.is_lost() {
            let raw = buffer.raw();
            let zero = Zero::Buffer(buffer.info(), Unowned::new(&raw.raw), raw.size);
            self.0.state().zeros.push(zero);
        }
        buffer
    }

    /// Why `desc` may not be made. A format this backend has none of: always (never a panic). With
    /// `Validation::Full`, a format of a feature the device was not asked for.
    fn refused(&self, desc: &TextureDescriptor<'_>) -> Option<String> {
        let has = |format| super::convert::try_format(format).is_some();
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
        self.0.sweep();
        // One that may not be made: an error, and an invalid texture of a plain format.
        let refused = self.refused(desc);
        if let Some(why) = &refused {
            self.0.errors.invalid(why.clone());
        }
        let wanted = match refused {
            Some(_) => instead(&self.0.limits, desc, false),
            None => desc.clone(),
        };
        // One the runtime does not make: an error unless one was said above, and an invalid
        // texture of a plain format, small if it makes none even at this size.
        let core = &self.0.core;
        let (texture, unmade, desc) = match Texture::try_new(core, &wanted) {
            Ok(texture) => (texture, false, wanted),
            Err(error) => {
                if refused.is_none() {
                    let label = desc.label.unwrap_or("(unlabeled)");
                    let format = desc.format;
                    let why = format!("texture {label:?}: Direct3D 12 made no {format:?}: {error}");
                    self.0.errors.invalid(why);
                }
                let fits = instead(&self.0.limits, desc, false);
                match Texture::try_new(core, &fits) {
                    Ok(texture) => (texture, true, fits),
                    Err(_) => {
                        let small = instead(&self.0.limits, desc, true);
                        (Texture::new(core, &small), true, small)
                    }
                }
            }
        };
        let desc = &desc;
        garbage_texture(&self.0, &texture);
        // A compressed format is zeroed by copies too (`fill_texture`), unless the first write
        // covers it all.
        let plain = plain(desc.format, desc.size, desc.dimension, desc.usage);
        let zero = Zero::Texture(texture.info(), texture.raw().state.clone(), plain);
        // A destroyed device zeroes nothing, and what it makes is invalid without an error.
        let destroyed = self.0.errors.is_lost();
        if !destroyed {
            self.0.state().zeros.push(zero);
        }
        if refused.is_some() || unmade || destroyed {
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
        garbage_buffer(&self.0, &buffer);
        // The buffer is 256 bytes at least: what is past the contents is zeroed with them.
        let whole = buffer.raw().size as usize;
        let mut padded = vec![0; whole];
        padded[..length].copy_from_slice(desc.contents);
        buffer.take_unzeroed();
        let shared = &*self.0;
        let mut state = shared.state();
        let raw = buffer.raw();
        state.hold(Written::Buffer(raw.clone()));
        let (from, from_at) = state.staging.filled(&shared.core, &padded);
        let list = state
            .writes(&shared.core)
            .commands_for_copy_into(&raw.raw, 0..whole as u64);
        unsafe { list.CopyBufferRegion(&raw.raw.0, 0, &from, from_at, whole as u64) };
        drop(state);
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
        let Ok(texture) = Texture::try_new(&self.0.core, desc) else {
            return self.create_texture(desc);
        };
        garbage_texture(&self.0, &texture);
        texture.take_unzeroed();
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
