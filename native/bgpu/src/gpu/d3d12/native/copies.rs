//! Copies between buffers and textures, for the encoder and for the queue's writes.
//!
//! Direct3D 12 wants a buffer's rows 256 bytes apart (as wgpu does) and its first byte at a
//! multiple of 512 (wgpu wants 4). A copy whose start is not at 512 starts at the multiple
//! before and moves the texels to where they are in it: right by the bytes left over in the
//! row, down by the rows. Each layer, and each slice of a 3D texture, is a copy of its own.

use super::convert;
use super::recorder::{self, Recorder};
use super::Texture;
use crate::gpu::TexelCopyTextureInfo;
use crate::gpu::{Extent3d, TexelCopyBufferLayout, TextureAspect, TextureDimension};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

fn stencil(texture: &Texture, aspect: TextureAspect) -> bool {
    aspect == TextureAspect::StencilOnly
        || (aspect == TextureAspect::All
            && !texture.format().has_depth_aspect()
            && texture.format().has_stencil_aspect())
}

/// The subresource of `at`'s mip in `layer`.
pub fn subresource(texture: &Texture, mip: u32, layer: u32, stencil: bool) -> u32 {
    let (mips, layers) = (texture.mip_level_count(), texture.layers());
    let plane = stencil as u32 * (super::texture::planes(texture.format()) - 1);
    mip + layer * mips + plane * mips * layers
}

/// A location that names a resource without counting it: the resource outlives its commands.
fn location(resource: &ID3D12Resource) -> std::mem::ManuallyDrop<Option<ID3D12Resource>> {
    unsafe { std::mem::transmute_copy(resource) }
}

fn texture_location(texture: &Texture, subresource: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: location(texture.resource()),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: subresource,
        },
    }
}

/// One layer or slice of a copy: where in the buffer, and the box of texels.
struct Piece {
    subresource: u32,
    /// The texels' corner in the texture.
    x: u32,
    y: u32,
    z: u32,
    /// Texels, whole blocks.
    width: u32,
    height: u32,
    /// The buffer's bytes for it.
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    /// Where the texels are in the footprint.
    at: (u32, u32),
}

/// The pieces of a copy between `layout` of a buffer and `at` of a texture.
fn pieces(
    at: &TexelCopyTextureInfo<'_>,
    layout: TexelCopyBufferLayout,
    size: Extent3d,
) -> Vec<Piece> {
    let texture = at.texture;
    let format = texture.format();
    let stencil = stencil(texture, at.aspect);
    let (block_width, block_height) = format.block_dimensions();
    let block_bytes = format
        .block_copy_size(Some(at.aspect))
        .expect("gpu: a format to copy");
    let width = size.width.next_multiple_of(block_width);
    let height = size.height.next_multiple_of(block_height);
    let rows = height / block_height;
    let pitch = layout
        .bytes_per_row
        .unwrap_or(width / block_width * block_bytes);
    assert!(
        pitch.is_multiple_of(256) || (rows == 1 && size.depth_or_array_layers == 1),
        "gpu: rows {pitch} bytes apart, not a multiple of 256"
    );
    let pitch = pitch.next_multiple_of(256);
    let rows_per_image = layout.rows_per_image.unwrap_or(rows);
    let volume = texture.dimension() == TextureDimension::D3;
    (0..size.depth_or_array_layers)
        .map(|n| {
            let offset =
                layout.offset + u64::from(n) * u64::from(rows_per_image) * u64::from(pitch);
            let start = offset & !(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64 - 1);
            let over = (offset - start) as u32;
            let (down, right) = (over / pitch, over % pitch);
            assert!(
                right % block_bytes == 0,
                "gpu: a copy at {offset}, not at a texel"
            );
            let at_x = right / block_bytes * block_width;
            let at_y = down * block_height;
            let (layer, z) = match volume {
                true => (0, at.origin.z + n),
                false => (at.origin.z + n, 0),
            };
            Piece {
                subresource: subresource(texture, at.mip_level, layer, stencil),
                x: at.origin.x,
                y: at.origin.y,
                z,
                width,
                height,
                footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: start,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: convert::copy_format(format, stencil),
                        Width: at_x + width,
                        Height: at_y + height,
                        Depth: 1,
                        RowPitch: pitch,
                    },
                },
                at: (at_x, at_y),
            }
        })
        .collect()
}

impl Recorder {
    /// Asks for the layout the copy needs of what `at` and `size` name.
    pub fn require_part(
        &mut self,
        at: &TexelCopyTextureInfo<'_>,
        size: Extent3d,
        layout: recorder::Layout,
    ) {
        let texture = at.texture;
        let (first, count) = match texture.dimension() {
            TextureDimension::D3 => (0, 1),
            _ => (at.origin.z, size.depth_or_array_layers),
        };
        self.require(
            &texture.raw().state,
            at.mip_level..at.mip_level + 1,
            first..first + count,
            layout,
        );
    }

    pub fn buffer_to_texture(
        &mut self,
        from: &ID3D12Resource,
        layout: TexelCopyBufferLayout,
        to: &TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        self.require_part(to, size, recorder::COPY_TO);
        let list = self.flush_for(&[(from.as_raw() as usize, false), (image(to), true)]);
        for piece in pieces(to, layout, size) {
            let source = D3D12_TEXTURE_COPY_LOCATION {
                pResource: location(from),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: piece.footprint,
                },
            };
            let (x, y) = piece.at;
            let area = D3D12_BOX {
                left: x,
                top: y,
                front: 0,
                right: x + piece.width,
                bottom: y + piece.height,
                back: 1,
            };
            let target = texture_location(to.texture, piece.subresource);
            unsafe {
                list.CopyTextureRegion(&target, piece.x, piece.y, piece.z, &source, Some(&area))
            };
        }
    }

    pub fn texture_to_buffer(
        &mut self,
        from: &TexelCopyTextureInfo<'_>,
        to: &ID3D12Resource,
        layout: TexelCopyBufferLayout,
        size: Extent3d,
    ) {
        self.require_part(from, size, recorder::COPY_FROM);
        let list = self.flush_for(&[(image(from), false), (to.as_raw() as usize, true)]);
        for piece in pieces(from, layout, size) {
            let target = D3D12_TEXTURE_COPY_LOCATION {
                pResource: location(to),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: piece.footprint,
                },
            };
            let area = D3D12_BOX {
                left: piece.x,
                top: piece.y,
                front: piece.z,
                right: piece.x + piece.width,
                bottom: piece.y + piece.height,
                back: piece.z + 1,
            };
            let source = texture_location(from.texture, piece.subresource);
            let (x, y) = piece.at;
            unsafe { list.CopyTextureRegion(&target, x, y, 0, &source, Some(&area)) };
        }
    }

    pub fn texture_to_texture(
        &mut self,
        from: &TexelCopyTextureInfo<'_>,
        to: &TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        self.require_part(from, size, recorder::COPY_FROM);
        self.require_part(to, size, recorder::COPY_TO);
        let list = self.flush_for(&[(image(from), false), (image(to), true)]);
        let (block_width, block_height) = from.texture.format().block_dimensions();
        let width = size.width.next_multiple_of(block_width);
        let height = size.height.next_multiple_of(block_height);
        let volume = |t: &TexelCopyTextureInfo<'_>| t.texture.dimension() == TextureDimension::D3;
        // `All` of a format with depth and stencil is both planes, a copy each.
        let both = |t: &TexelCopyTextureInfo<'_>| {
            t.aspect == TextureAspect::All
                && t.texture.format().has_depth_aspect()
                && t.texture.format().has_stencil_aspect()
        };
        let planes: &[(bool, bool)] = match both(from) && both(to) {
            true => &[(false, false), (true, true)],
            false => &[(
                stencil(from.texture, from.aspect),
                stencil(to.texture, to.aspect),
            )],
        };
        // A 3D copy is one; layers are a copy each.
        let (count, depth) = match volume(from) && volume(to) {
            true => (1, size.depth_or_array_layers),
            false => (size.depth_or_array_layers, 1),
        };
        for (n, &(from_stencil, to_stencil)) in
            (0..count).flat_map(|n| planes.iter().map(move |plane| (n, plane)))
        {
            let (from_layer, from_z) = match volume(from) {
                true => (0, from.origin.z + n),
                false => (from.origin.z + n, 0),
            };
            let (to_layer, to_z) = match volume(to) {
                true => (0, to.origin.z + n),
                false => (to.origin.z + n, 0),
            };
            let source = texture_location(
                from.texture,
                subresource(from.texture, from.mip_level, from_layer, from_stencil),
            );
            let target = texture_location(
                to.texture,
                subresource(to.texture, to.mip_level, to_layer, to_stencil),
            );
            let area = D3D12_BOX {
                left: from.origin.x,
                top: from.origin.y,
                front: from_z,
                right: from.origin.x + width,
                bottom: from.origin.y + height,
                back: from_z + depth,
            };
            unsafe {
                list.CopyTextureRegion(
                    &target,
                    to.origin.x,
                    to.origin.y,
                    to_z,
                    &source,
                    Some(&area),
                )
            };
        }
    }
}

/// A texture as `recorder::hazard` names it.
fn image(copy: &TexelCopyTextureInfo<'_>) -> usize {
    std::sync::Arc::as_ptr(&copy.texture.raw().state) as usize
}
