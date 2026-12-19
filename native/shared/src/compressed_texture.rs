//! Block-compressed textures that arrive ready for the GPU.
//!
//! A glTF image may be a KTX2 container holding ASTC or BC7 blocks with a
//! complete mip chain (`bloom-cook glb-compress` writes them). On a device
//! with the matching feature the blocks upload untouched: a 4096² texture
//! costs 22 MB (ASTC 4×4 / BC7) or 10 MB (ASTC 6×6) instead of the 85 MB of
//! RGBA8 plus mips, and nothing is decoded or filtered at load. Everywhere
//! else level zero is decoded on the CPU and the image takes the ordinary
//! RGBA8 path, so a compressed asset still renders on every adapter.
//!
//! Mips are authored, never derived: the cooker stores the same chains the
//! runtime builds for RGBA8 uploads (variance in normal-map alpha, sRGB-aware
//! colour averaging), so both paths shade alike.

use crate::gpu;

/// KTX2 file identifier.
pub const KTX2_MAGIC: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

/// True when `bytes` starts with the KTX2 identifier.
pub fn is_ktx2(bytes: &[u8]) -> bool {
    bytes.len() >= KTX2_MAGIC.len() && bytes[..KTX2_MAGIC.len()] == KTX2_MAGIC
}

/// Block encodings the renderer uploads directly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BlockFormat {
    /// ASTC LDR with the given block footprint in texels.
    Astc { width: u8, height: u8 },
    /// BC7 (4×4 blocks).
    Bc7,
    /// BC5: red and green only (4×4 blocks).
    Bc5,
}

/// Vulkan format numbers of the supported ASTC footprints (UNORM; +1 = sRGB).
const ASTC_VK_FORMATS: [(u32, u8, u8); 14] = [
    (157, 4, 4),
    (159, 5, 4),
    (161, 5, 5),
    (163, 6, 5),
    (165, 6, 6),
    (167, 8, 5),
    (169, 8, 6),
    (171, 8, 8),
    (173, 10, 5),
    (175, 10, 6),
    (177, 10, 8),
    (179, 10, 10),
    (181, 12, 10),
    (183, 12, 12),
];
const BC5_VK_FORMAT: u32 = 141;
const BC7_VK_FORMAT: u32 = 145;

impl BlockFormat {
    /// `(format, container says sRGB)` for a Vulkan format number.
    pub fn from_vk_format(value: u32) -> Option<(Self, bool)> {
        if value == BC7_VK_FORMAT || value == BC7_VK_FORMAT + 1 {
            return Some((Self::Bc7, value != BC7_VK_FORMAT));
        }
        if value == BC5_VK_FORMAT {
            return Some((Self::Bc5, false));
        }
        ASTC_VK_FORMATS
            .iter()
            .find(|(vk, _, _)| value == *vk || value == *vk + 1)
            .map(|(vk, width, height)| {
                (
                    Self::Astc {
                        width: *width,
                        height: *height,
                    },
                    value != *vk,
                )
            })
    }

    /// The Vulkan format number, in its UNORM or sRGB flavour. BC5 has no sRGB one.
    pub fn vk_format(self, srgb: bool) -> Option<u32> {
        let base = match self {
            Self::Bc7 => BC7_VK_FORMAT,
            Self::Bc5 if !srgb => BC5_VK_FORMAT,
            Self::Bc5 => return None,
            Self::Astc { width, height } => {
                ASTC_VK_FORMATS
                    .iter()
                    .find(|(_, w, h)| *w == width && *h == height)?
                    .0
            }
        };
        Some(base + u32::from(srgb))
    }

    /// Block footprint in texels.
    pub fn block_size(self) -> (u32, u32) {
        match self {
            Self::Astc { width, height } => (u32::from(width), u32::from(height)),
            Self::Bc7 | Self::Bc5 => (4, 4),
        }
    }

    /// Bytes one mip level of `width`×`height` texels occupies (16 per block).
    pub fn level_bytes(self, width: u32, height: u32) -> usize {
        let (block_width, block_height) = self.block_size();
        width.div_ceil(block_width) as usize * height.div_ceil(block_height) as usize * 16
    }

    /// The device feature a direct upload needs.
    pub fn required_feature(self) -> gpu::Features {
        match self {
            Self::Astc { .. } => gpu::Features::TEXTURE_COMPRESSION_ASTC,
            Self::Bc7 | Self::Bc5 => gpu::Features::TEXTURE_COMPRESSION_BC,
        }
    }

    /// The texture format, always UNORM: game textures bind without hardware
    /// sRGB decode because the shaders apply the transfer themselves.
    pub fn texture_format(self) -> Option<gpu::TextureFormat> {
        let block = match self {
            Self::Bc7 => return Some(gpu::TextureFormat::Bc7RgbaUnorm),
            Self::Bc5 => return Some(gpu::TextureFormat::Bc5RgUnorm),
            Self::Astc { width, height } => match (width, height) {
                (4, 4) => gpu::AstcBlock::B4x4,
                (5, 4) => gpu::AstcBlock::B5x4,
                (5, 5) => gpu::AstcBlock::B5x5,
                (6, 5) => gpu::AstcBlock::B6x5,
                (6, 6) => gpu::AstcBlock::B6x6,
                (8, 5) => gpu::AstcBlock::B8x5,
                (8, 6) => gpu::AstcBlock::B8x6,
                (8, 8) => gpu::AstcBlock::B8x8,
                (10, 5) => gpu::AstcBlock::B10x5,
                (10, 6) => gpu::AstcBlock::B10x6,
                (10, 8) => gpu::AstcBlock::B10x8,
                (10, 10) => gpu::AstcBlock::B10x10,
                (12, 10) => gpu::AstcBlock::B12x10,
                (12, 12) => gpu::AstcBlock::B12x12,
                _ => return None,
            },
        };
        Some(gpu::TextureFormat::Astc {
            block,
            channel: gpu::AstcChannel::Unorm,
        })
    }

    /// The format of a material's texture array: the hardware decodes sRGB colour there, as it does
    /// for the RGBA8 arrays (`Rgba8UnormSrgb`), so `srgb` picks the sRGB variant.
    pub fn array_texture_format(self, srgb: bool) -> Option<gpu::TextureFormat> {
        Some(match self.texture_format()? {
            gpu::TextureFormat::Bc7RgbaUnorm if srgb => gpu::TextureFormat::Bc7RgbaUnormSrgb,
            gpu::TextureFormat::Astc { block, .. } if srgb => gpu::TextureFormat::Astc {
                block,
                channel: gpu::AstcChannel::UnormSrgb,
            },
            linear => linear,
        })
    }

    /// How the file of a cooked array of this family ends, after the name the game gives.
    pub fn file_suffix(self) -> &'static str {
        match self {
            Self::Bc7 | Self::Bc5 => ".bc.ktx2",
            Self::Astc { .. } => ".astc.ktx2",
        }
    }
}

/// A parsed block-compressed 2D texture: level zero first.
#[derive(Clone, Debug)]
pub struct CompressedImage {
    pub format: BlockFormat,
    pub width: u32,
    pub height: u32,
    /// What the container declares. The glTF material decides how the texture
    /// is used; this only records authoring intent.
    pub srgb: bool,
    pub levels: Vec<Vec<u8>>,
}

impl CompressedImage {
    /// Parse a KTX2 file. `None` for anything that is not a plain 2D ASTC or
    /// BC7 texture without supercompression, or whose levels are truncated.
    pub fn from_ktx2(bytes: &[u8]) -> Option<Self> {
        Self::from_ktx2_from(bytes, 0)
    }

    /// As [`Self::from_ktx2`], but only the levels from `first_level` down are
    /// copied: the image is the same texture with its largest levels left
    /// out (`width`, `height` those of `first_level`, clamped to the last
    /// level). Every level is still checked. `u32::MAX` copies none and keeps
    /// the full size: the shape only, with one empty level per level.
    pub fn from_ktx2_from(bytes: &[u8], first_level: u32) -> Option<Self> {
        let file = read_ktx2(bytes)?;
        // BC5 has two channels: the readers of a 2D texture want four.
        if file.layers > 1 || file.format == BlockFormat::Bc5 {
            return None;
        }
        let shape_only = first_level == u32::MAX;
        let first = (first_level as usize).min(file.levels.len() - 1);
        let (levels, shift) = if shape_only {
            (vec![Vec::new(); file.levels.len()], 0)
        } else {
            let kept = file.levels[first..].iter().map(|level| level.to_vec());
            (kept.collect(), first)
        };
        Some(Self {
            format: file.format,
            width: (file.width >> shift).max(1),
            height: (file.height >> shift).max(1),
            srgb: file.srgb,
            levels,
        })
    }

    /// Serialise as KTX2 (no supercompression, smallest level stored first as
    /// the format requires). Inverse of [`Self::from_ktx2`].
    pub fn to_ktx2(&self) -> Option<Vec<u8>> {
        write_ktx2(
            self.format,
            self.srgb,
            (self.width, self.height),
            0,
            &self.levels,
        )
    }

    /// Decode level zero to RGBA8 for adapters without the block format.
    #[cfg(any(feature = "image-extras", feature = "models3d"))]
    pub fn decode_rgba8(&self) -> Option<Vec<u8>> {
        decode_blocks(self.format, self.width, self.height, self.levels.first()?)
    }
}

/// What a KTX2 file holds: every level checked, and borrowed, largest first. A level holds its layers
/// one after another.
struct Ktx2<'a> {
    format: BlockFormat,
    srgb: bool,
    width: u32,
    height: u32,
    /// The header's count: 0 for a texture that is not an array.
    layers: u32,
    levels: Vec<&'a [u8]>,
}

/// `None` for anything that is not a 2D texture of a [`BlockFormat`], or an array of them, without
/// supercompression, or whose levels are truncated.
fn read_ktx2(bytes: &[u8]) -> Option<Ktx2<'_>> {
    if !is_ktx2(bytes) {
        return None;
    }
    let word = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
    };
    let long = |at: usize| -> Option<usize> {
        let value = u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?);
        usize::try_from(value).ok()
    };
    let (format, srgb) = BlockFormat::from_vk_format(word(12)?)?;
    let (width, height) = (word(20)?, word(24)?);
    let (depth, layers, faces) = (word(28)?, word(32)?, word(36)?);
    let level_count = word(40)?.max(1);
    let supercompression = word(44)?;
    if width == 0 || height == 0 || depth != 0 || faces != 1 {
        return None;
    }
    if supercompression != 0 || level_count > u32::BITS - width.max(height).leading_zeros() {
        return None;
    }
    let mut levels = Vec::with_capacity(level_count as usize);
    for index in 0..level_count as usize {
        let entry = 80 + index * 24;
        let (offset, length) = (long(entry)?, long(entry + 8)?);
        let layer = format.level_bytes((width >> index).max(1), (height >> index).max(1));
        if length != layer.checked_mul(layers.max(1) as usize)? {
            return None;
        }
        levels.push(bytes.get(offset..offset.checked_add(length)?)?);
    }
    Some(Ktx2 {
        format,
        srgb,
        width,
        height,
        layers,
        levels,
    })
}

/// A KTX2 file of `levels`, largest first, each with its layers one after another (`layers` 0: not
/// an array). No supercompression; the smallest level is stored first, as the format requires.
fn write_ktx2(
    format: BlockFormat,
    srgb: bool,
    (width, height): (u32, u32),
    layers: u32,
    levels: &[Vec<u8>],
) -> Option<Vec<u8>> {
    let vk_format = format.vk_format(srgb)?;
    let (block_width, block_height) = format.block_size();
    let level_count = levels.len();
    if level_count == 0 {
        return None;
    }
    // Data format descriptor: one basic block, a sample per coded part: (bit offset, bits, channel).
    let (model, samples): (u8, &[(u16, u8, u8)]) = match format {
        BlockFormat::Astc { .. } => (162, &[(0, 128, 0)]),
        BlockFormat::Bc7 => (134, &[(0, 128, 0)]),
        BlockFormat::Bc5 => (132, &[(0, 64, 0), (64, 64, 1)]),
    };
    let basic_bytes = 24 + 16 * samples.len() as u16;
    let mut dfd = Vec::with_capacity(60);
    dfd.extend_from_slice(&(4 + u32::from(basic_bytes)).to_le_bytes());
    dfd.extend_from_slice(&0u32.to_le_bytes()); // Khronos vendor, basic descriptor
    dfd.extend_from_slice(&2u16.to_le_bytes()); // KDF 1.3
    dfd.extend_from_slice(&basic_bytes.to_le_bytes());
    dfd.push(model);
    dfd.push(1); // BT.709 primaries
    dfd.push(if srgb { 2 } else { 1 });
    dfd.push(0); // straight alpha
    dfd.extend_from_slice(&[(block_width - 1) as u8, (block_height - 1) as u8, 0, 0]);
    dfd.extend_from_slice(&[16, 0, 0, 0, 0, 0, 0, 0]); // bytes per plane
    for (offset, bits, channel) in samples {
        dfd.extend_from_slice(&offset.to_le_bytes());
        dfd.push(bits - 1);
        dfd.push(*channel);
        dfd.extend_from_slice(&[0, 0, 0, 0]); // sample position
        dfd.extend_from_slice(&0u32.to_le_bytes());
        dfd.extend_from_slice(&u32::MAX.to_le_bytes());
    }

    let level_index_offset = 80usize;
    let dfd_offset = level_index_offset + level_count * 24;
    let mut cursor = (dfd_offset + dfd.len()).next_multiple_of(16);
    let mut offsets = vec![0usize; level_count];
    for index in (0..level_count).rev() {
        offsets[index] = cursor;
        cursor = (cursor + levels[index].len()).next_multiple_of(16);
    }
    let total = offsets[0] + levels[0].len();

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&KTX2_MAGIC);
    for value in [
        vk_format,
        1, // type size
        width,
        height,
        0, // depth
        layers,
        1, // faces
        level_count as u32,
        0, // no supercompression
        dfd_offset as u32,
        dfd.len() as u32,
        0, // key/value offset
        0, // key/value length
    ] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&0u64.to_le_bytes()); // supercompression global data
    out.extend_from_slice(&0u64.to_le_bytes());
    for index in 0..level_count {
        let length = levels[index].len() as u64;
        out.extend_from_slice(&(offsets[index] as u64).to_le_bytes());
        out.extend_from_slice(&length.to_le_bytes());
        out.extend_from_slice(&length.to_le_bytes());
    }
    out.extend_from_slice(&dfd);
    for index in (0..level_count).rev() {
        out.resize(offsets[index], 0);
        out.extend_from_slice(&levels[index]);
    }
    Some(out)
}

/// A block-compressed 2D array with authored mips: the layers of a terrain, say. `bloom-cook
/// texture-array` writes one file per block family ([`BlockFormat::file_suffix`]).
#[derive(Clone, Debug)]
pub struct CompressedArray {
    pub format: BlockFormat,
    pub width: u32,
    pub height: u32,
    /// Whether the layers are sRGB colour. A material's arrays are sampled through a format that
    /// decodes it ([`BlockFormat::array_texture_format`]), unlike the 2D textures of a model.
    pub srgb: bool,
    pub layers: u32,
    /// Level zero first; each level holds every layer's blocks, one layer after another.
    pub levels: Vec<Vec<u8>>,
}

impl CompressedArray {
    /// Parse a KTX2 file. A file that is no array is an array of one layer. `None` as for
    /// [`CompressedImage::from_ktx2`].
    pub fn from_ktx2(bytes: &[u8]) -> Option<Self> {
        let file = read_ktx2(bytes)?;
        Some(Self {
            format: file.format,
            width: file.width,
            height: file.height,
            srgb: file.srgb,
            layers: file.layers.max(1),
            levels: file.levels.iter().map(|level| level.to_vec()).collect(),
        })
    }

    /// Serialise as KTX2. `None` without a layer or a level, or when a level is not the size its
    /// layers need.
    pub fn to_ktx2(&self) -> Option<Vec<u8>> {
        let whole = self.levels.iter().enumerate().all(|(level, data)| {
            let width = (self.width >> level).max(1);
            let height = (self.height >> level).max(1);
            data.len() == self.format.level_bytes(width, height) * self.layers as usize
        });
        if self.layers == 0 || !whole {
            return None;
        }
        write_ktx2(
            self.format,
            self.srgb,
            (self.width, self.height),
            self.layers,
            &self.levels,
        )
    }

    /// The blocks of one layer of one level.
    pub fn layer(&self, level: usize, layer: u32) -> Option<&[u8]> {
        if layer >= self.layers {
            return None;
        }
        let data = self.levels.get(level)?;
        let size = data.len() / self.layers as usize;
        data.get(layer as usize * size..(layer as usize + 1) * size)
    }

    /// One layer of one level as RGBA8, for a device without the block format.
    #[cfg(any(feature = "image-extras", feature = "models3d"))]
    pub fn decode_rgba8(&self, level: usize, layer: u32) -> Option<Vec<u8>> {
        let width = (self.width >> level).max(1);
        let height = (self.height >> level).max(1);
        decode_blocks(self.format, width, height, self.layer(level, layer)?)
    }
}

/// The blocks of one image as RGBA8, with what a GPU gives for the channels BC5 lacks: no blue,
/// opaque.
#[cfg(any(feature = "image-extras", feature = "models3d"))]
fn decode_blocks(format: BlockFormat, width: u32, height: u32, blocks: &[u8]) -> Option<Vec<u8>> {
    let bc = |image_format| {
        image_dds::Surface {
            width,
            height,
            depth: 1,
            layers: 1,
            mipmaps: 1,
            image_format,
            data: blocks,
        }
        .decode_rgba8()
        .ok()
        .map(|surface| surface.data)
    };
    match format {
        BlockFormat::Bc7 => bc(image_dds::ImageFormat::BC7RgbaUnorm),
        BlockFormat::Bc5 => bc(image_dds::ImageFormat::BC5RgUnorm),
        BlockFormat::Astc {
            width: block_width,
            height: block_height,
        } => {
            let mut rgba = vec![0u8; width as usize * height as usize * 4];
            let row = width as usize * 4;
            astc_decode::astc_decode(
                blocks,
                width,
                height,
                astc_decode::Footprint::new(u32::from(block_width), u32::from(block_height)),
                |x, y, texel| {
                    let at = y as usize * row + x as usize * 4;
                    rgba[at..at + 4].copy_from_slice(&texel);
                },
            )
            .ok()?;
            Some(rgba)
        }
    }
}

#[cfg(all(test, feature = "image-extras"))]
mod tests {
    use super::*;

    fn sample(format: BlockFormat, srgb: bool) -> CompressedImage {
        let (width, height) = (20u32, 12u32);
        let levels = (0..5)
            .map(|level| {
                let size = format.level_bytes((width >> level).max(1), (height >> level).max(1));
                (0..size).map(|byte| (byte as u8) ^ (level as u8)).collect()
            })
            .collect();
        CompressedImage {
            format,
            width,
            height,
            srgb,
            levels,
        }
    }

    #[test]
    fn ktx2_round_trip_keeps_every_level() {
        for (format, srgb) in [
            (
                BlockFormat::Astc {
                    width: 4,
                    height: 4,
                },
                true,
            ),
            (
                BlockFormat::Astc {
                    width: 6,
                    height: 6,
                },
                false,
            ),
            (
                BlockFormat::Astc {
                    width: 8,
                    height: 5,
                },
                false,
            ),
            (BlockFormat::Bc7, true),
        ] {
            let image = sample(format, srgb);
            let bytes = image.to_ktx2().expect("serialises");
            let parsed = CompressedImage::from_ktx2(&bytes).expect("parses");
            assert_eq!(parsed.format, format);
            assert_eq!(parsed.srgb, srgb);
            assert_eq!((parsed.width, parsed.height), (image.width, image.height));
            assert_eq!(parsed.levels, image.levels);
        }
    }

    #[test]
    fn reading_from_a_level_equals_trimming_the_whole_read() {
        let format = BlockFormat::Astc {
            width: 4,
            height: 4,
        };
        let image = sample(format, true);
        let bytes = image.to_ktx2().expect("serialises");
        let whole = CompressedImage::from_ktx2(&bytes).expect("parses");
        for level in 0..whole.levels.len() as u32 + 2 {
            let part = CompressedImage::from_ktx2_from(&bytes, level).expect("parses");
            let trimmed = crate::renderer::texture_streaming::sub_image(&whole, level);
            assert_eq!((part.width, part.height), (trimmed.width, trimmed.height));
            assert_eq!(part.levels, trimmed.levels, "level {level}");
        }
        let shape = CompressedImage::from_ktx2_from(&bytes, u32::MAX).expect("parses");
        assert_eq!((shape.width, shape.height), (whole.width, whole.height));
        assert_eq!(shape.levels.len(), whole.levels.len());
        assert!(shape.levels.iter().all(Vec::is_empty));
        assert!(CompressedImage::from_ktx2_from(&bytes[..bytes.len() - 1], 3).is_none());
    }

    #[test]
    fn an_array_round_trips_and_is_no_single_image() {
        for format in [
            BlockFormat::Bc7,
            BlockFormat::Astc {
                width: 4,
                height: 4,
            },
        ] {
            // Every byte says its layer, so a layer out of place is seen.
            let levels = (0..5u32)
                .map(|level| {
                    let size = format.level_bytes((20 >> level).max(1), (12 >> level).max(1));
                    (0..3u8)
                        .flat_map(|layer| vec![layer * 16 + level as u8; size])
                        .collect()
                })
                .collect();
            let array = CompressedArray {
                format,
                width: 20,
                height: 12,
                srgb: true,
                layers: 3,
                levels,
            };
            let bytes = array.to_ktx2().expect("serialises");
            let parsed = CompressedArray::from_ktx2(&bytes).expect("parses");
            assert_eq!((parsed.format, parsed.srgb), (format, true));
            assert_eq!((parsed.width, parsed.height, parsed.layers), (20, 12, 3));
            assert_eq!(parsed.levels, array.levels);
            for level in 0..5 {
                for layer in 0..3 {
                    let blocks = parsed.layer(level, layer).expect("a layer");
                    let value = (layer * 16) as u8 + level as u8;
                    assert!(blocks.iter().all(|byte| *byte == value));
                }
                assert!(parsed.layer(level, 3).is_none());
            }
            assert!(CompressedImage::from_ktx2(&bytes).is_none());
            assert!(CompressedArray::from_ktx2(&bytes[..bytes.len() - 1]).is_none());

            let mut short = array.clone();
            short.levels[0].pop();
            assert!(short.to_ktx2().is_none());
        }
        let single = sample(BlockFormat::Bc7, false);
        let parsed = CompressedArray::from_ktx2(&single.to_ktx2().unwrap()).expect("parses");
        assert_eq!((parsed.layers, parsed.levels), (1, single.levels));
    }

    #[test]
    fn an_array_of_colour_is_sampled_through_an_srgb_format() {
        let astc = BlockFormat::Astc {
            width: 4,
            height: 4,
        };
        for format in [BlockFormat::Bc7, astc] {
            let colour = format.array_texture_format(true).expect("a format");
            assert!(colour.is_srgb(), "{colour:?}");
            assert_eq!(format.array_texture_format(false), format.texture_format());
            assert_ne!(format.texture_format(), Some(colour));
        }
    }

    #[test]
    fn truncated_or_foreign_files_are_rejected() {
        let bytes = sample(
            BlockFormat::Astc {
                width: 4,
                height: 4,
            },
            false,
        )
        .to_ktx2()
        .unwrap();
        assert!(CompressedImage::from_ktx2(&bytes[..bytes.len() - 1]).is_none());
        assert!(CompressedImage::from_ktx2(b"\x89PNG\r\n\x1a\n").is_none());
        let mut wrong_format = bytes.clone();
        wrong_format[12..16].copy_from_slice(&37u32.to_le_bytes()); // R8G8B8A8_UNORM
        assert!(CompressedImage::from_ktx2(&wrong_format).is_none());
    }

    #[test]
    fn block_formats_map_to_vulkan_numbers_both_ways() {
        for (vk, width, height) in ASTC_VK_FORMATS {
            let format = BlockFormat::Astc { width, height };
            assert_eq!(BlockFormat::from_vk_format(vk), Some((format, false)));
            assert_eq!(BlockFormat::from_vk_format(vk + 1), Some((format, true)));
            assert_eq!(format.vk_format(true), Some(vk + 1));
            assert!(format.texture_format().is_some());
        }
        assert_eq!(
            BlockFormat::from_vk_format(146),
            Some((BlockFormat::Bc7, true))
        );
        assert_eq!(BlockFormat::from_vk_format(37), None);
    }

    #[test]
    fn a_two_channel_array_has_no_blue_and_is_no_2d_texture() {
        // Both ends of red 200, of green 60, and every texel takes the first.
        let block = vec![200, 200, 0, 0, 0, 0, 0, 0, 60, 60, 0, 0, 0, 0, 0, 0];
        assert_eq!(
            BlockFormat::from_vk_format(141),
            Some((BlockFormat::Bc5, false))
        );
        let mut array = CompressedArray {
            format: BlockFormat::Bc5,
            width: 4,
            height: 4,
            srgb: false,
            layers: 1,
            levels: vec![block; 3],
        };
        let bytes = array.to_ktx2().expect("serialises");
        assert!(CompressedImage::from_ktx2(&bytes).is_none());
        let parsed = CompressedArray::from_ktx2(&bytes).expect("parses");
        assert_eq!(parsed.levels, array.levels);
        for (level, texels) in [(0, 16), (1, 4), (2, 1)] {
            let rgba = parsed.decode_rgba8(level, 0).expect("decodes");
            assert_eq!(rgba, [200, 60, 0, 255].repeat(texels), "level {level}");
        }
        array.srgb = true;
        assert!(array.to_ktx2().is_none(), "there is no sRGB BC5");
    }

    #[test]
    fn a_flat_astc_block_decodes_to_its_colour() {
        // A void-extent block: every texel is the stored 16-bit RGBA colour.
        let mut block = vec![0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
        for channel in [0xFFFFu16, 0x8080, 0x0000, 0xFFFF] {
            block.extend_from_slice(&channel.to_le_bytes());
        }
        let image = CompressedImage {
            format: BlockFormat::Astc {
                width: 4,
                height: 4,
            },
            width: 4,
            height: 4,
            srgb: false,
            levels: vec![block],
        };
        let rgba = image.decode_rgba8().expect("decodes");
        assert_eq!(rgba.len(), 64);
        assert!(rgba.chunks(4).all(|texel| texel == [255, 128, 0, 255]));
    }
}
