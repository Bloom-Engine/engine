//! Cooked fabrics: the files `bloom-cook fabric` writes, one per block family. They hold what
//! `register_fabric` would build at start (fabric_build.rs), every level of the three maps, with
//! those that compress well as 4x4 blocks of 16 bytes, a quarter of RGBA8, and the whole tile's
//! facts. The normal map's file format says for itself whether it is blocks or RGBA8.
//!
//! A game names a fabric's file without the ending, and the device decides which one is read. A
//! device that samples none of the shipped families gets the blocks decoded on the CPU, from the
//! second level down, as a cooked texture array does: the memory of the blocks, softer yarns close
//! up. Without a decoder in the build the fabric is refused.
//!
//! The device's texture array detail (`texture_array_detail.rs`) leaves out top levels here too.
//!
//! The file, all little-endian: 8 bytes `MAGIC`; 8 bytes a hash of everything after it; then
//! `WORDS` 32-bit words (version, edge, levels, the three maps' Vulkan formats, the facts in the
//! order of `Words`); then the maps' levels, map by map, largest first, nothing between them.

use super::build::LABELS;
use super::*;
use crate::compressed_texture::{BlockFormat, CompressedArray};
use crate::texture_array_detail::{levels_to_drop, ArrayDetail};
use std::borrow::Cow;

const MAGIC: [u8; 8] = *b"BLMFABRC";
/// Raise it when the file's layout changes, and when anything `build_fabric` works out does: the
/// maps' levels and `VisibleYarns` go with the shader that reads them.
const VERSION: u32 = 1;
const WORDS: usize = 184;
const HEADER: usize = 16 + WORDS * 4;
/// The largest edge a file may claim.
const LARGEST: u32 = 16384;

/// The endings of a fabric's two files, in the order a device that samples both takes them
/// (`wantedAssets` in native/web/bloom_glue.js has the same one).
pub const COOKED_SUFFIXES: [&str; 2] = [".bc.fabric", ".astc.fabric"];

const ASTC_4X4: BlockFormat = BlockFormat::Astc {
    width: 4,
    height: 4,
};

/// How a map's texels are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapFormat {
    Rgba8,
    /// BC7 or ASTC 4x4.
    Blocks(BlockFormat),
}

impl MapFormat {
    fn code(self, srgb: bool) -> Option<u32> {
        match self {
            Self::Rgba8 => Some(37 + 6 * u32::from(srgb)),
            Self::Blocks(format @ (BlockFormat::Bc7 | ASTC_4X4)) => format.vk_format(srgb),
            Self::Blocks(_) => None,
        }
    }

    fn from_code(code: u32, srgb: bool) -> Option<Self> {
        [
            Self::Rgba8,
            Self::Blocks(BlockFormat::Bc7),
            Self::Blocks(ASTC_4X4),
        ]
        .into_iter()
        .find(|format| format.code(srgb) == Some(code))
    }

    /// The bytes of a level of `edge` texels a side.
    pub fn level_bytes(self, edge: u32) -> usize {
        match self {
            Self::Rgba8 => edge as usize * edge as usize * 4,
            Self::Blocks(format) => format.level_bytes(edge, edge),
        }
    }

    fn texture_format(self, srgb: bool) -> Option<gpu::TextureFormat> {
        match self {
            Self::Rgba8 if srgb => Some(gpu::TextureFormat::Rgba8UnormSrgb),
            Self::Rgba8 => Some(gpu::TextureFormat::Rgba8Unorm),
            Self::Blocks(format) => format.array_texture_format(srgb),
        }
    }

    fn sampled_by(self, features: gpu::Features) -> bool {
        match self {
            Self::Rgba8 => true,
            Self::Blocks(format) => {
                crate::renderer::texture_store::block_format_supported(features, format)
            }
        }
    }
}

/// One map of a cooked fabric: every level, largest first.
#[derive(Clone, Debug)]
pub struct CookedMap<'a> {
    pub format: MapFormat,
    pub levels: Vec<Cow<'a, [u8]>>,
}

/// A cooked fabric's file.
#[derive(Clone, Debug)]
pub struct CookedFabric<'a> {
    pub facts: FabricFacts,
    pub size: u32,
    /// Colour (sRGB), packed and normal moments.
    pub maps: [CookedMap<'a>; 3],
}

/// The header's words, written or read in one order.
struct Words<'a> {
    bytes: &'a [u8],
}

impl Words<'_> {
    fn int(&mut self) -> u32 {
        let (word, rest) = self.bytes.split_at(4);
        self.bytes = rest;
        u32::from_le_bytes(word.try_into().expect("four bytes"))
    }

    fn ints<const N: usize>(&mut self) -> [u32; N] {
        std::array::from_fn(|_| self.int())
    }

    fn float(&mut self) -> f32 {
        f32::from_bits(self.int())
    }

    fn floats<const N: usize>(&mut self) -> [f32; N] {
        std::array::from_fn(|_| self.float())
    }

    fn table<const N: usize, const M: usize>(&mut self) -> [[f32; N]; M] {
        std::array::from_fn(|_| self.floats())
    }

    fn facts(&mut self) -> FabricFacts {
        FabricFacts {
            desc: FabricDesc {
                tile_m: self.float(),
                yarns: self.ints(),
                weave_repeat: self.ints(),
                range: self.floats(),
                sheen: self.floats(),
                sheen_roughness: self.float(),
                sheen_fit: Some(self.table()),
            },
            mean_roughness: self.float(),
            mean_occlusion: self.float(),
            mean: self.floats(),
            relief: self.floats(),
            seen: VisibleYarns {
                base: [self.table(), self.table()],
                fuzz: [self.table(), self.table()],
                sky: self.floats(),
            },
        }
    }
}

/// The facts as `Words::facts` reads them.
fn fact_words(facts: &FabricFacts) -> Vec<u32> {
    let desc = &facts.desc;
    let fit = desc
        .sheen_fit
        .unwrap_or_else(|| fuzz_fit(desc.sheen_roughness));
    let mut words = vec![desc.tile_m.to_bits()];
    words.extend(desc.yarns);
    words.extend(desc.weave_repeat);
    let tables = [&facts.seen.base, &facts.seen.fuzz];
    let floats = desc
        .range
        .into_iter()
        .chain(desc.sheen)
        .chain([desc.sheen_roughness])
        .chain(fit.into_iter().flatten())
        .chain([facts.mean_roughness, facts.mean_occlusion])
        .chain(facts.mean)
        .chain(facts.relief)
        .chain(tables.into_iter().flatten().flatten().flatten().copied())
        .chain(facts.seen.sky);
    words.extend(floats.map(f32::to_bits));
    words
}

/// Tells a damaged file from a whole one (FNV-1a over 64-bit words: a file is tens of megabytes).
fn hash(bytes: &[u8]) -> u64 {
    let (words, rest) = bytes.as_chunks::<8>();
    let step = |hash: u64, word: u64| (hash ^ word).wrapping_mul(0x0000_0100_0000_01B3);
    let hash = words.iter().fold(0xCBF2_9CE4_8422_2325, |h, w| {
        step(h, u64::from_le_bytes(*w)).rotate_left(23)
    });
    rest.iter().fold(hash, |h, b| step(h, u64::from(*b)))
}

impl<'a> CookedFabric<'a> {
    /// The file's bytes. `None` when a map is not a full chain of its format.
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        let count = self.size.checked_ilog2()? + 1;
        let mut words = vec![VERSION, self.size, count];
        for (map, texels) in self.maps.iter().enumerate() {
            words.push(texels.format.code(map == 0)?);
            let whole = texels.levels.len() == count as usize
                && (0..count)
                    .zip(&texels.levels)
                    .all(|(l, level)| level.len() == texels.format.level_bytes(self.size >> l));
            if !whole {
                return None;
            }
        }
        words.extend(fact_words(&self.facts));
        debug_assert_eq!(words.len(), WORDS);
        let mut out = MAGIC.to_vec();
        out.extend([0; 8]);
        out.extend(words.iter().flat_map(|word| word.to_le_bytes()));
        for level in self.maps.iter().flat_map(|map| &map.levels) {
            out.extend_from_slice(level);
        }
        let hash = hash(&out[16..]);
        out[8..16].copy_from_slice(&hash.to_le_bytes());
        Some(out)
    }

    /// Read a file. Anything cut short, changed or not a fabric is `FabricError::Cooked`.
    pub fn from_bytes(file: &'a [u8]) -> Result<Self, FabricError> {
        if file.len() < HEADER || file[..8] != MAGIC {
            return Err(FabricError::Cooked);
        }
        let mut words = Words {
            bytes: &file[16..HEADER],
        };
        if words.int() != VERSION {
            return Err(FabricError::CookedVersion);
        }
        if hash(&file[16..]).to_le_bytes() != file[8..16] {
            return Err(FabricError::Cooked);
        }
        let (size, count) = (words.int(), words.int());
        if !size.is_power_of_two() || size > LARGEST || count != size.ilog2() + 1 {
            return Err(FabricError::Cooked);
        }
        let mut rest = &file[HEADER..];
        let mut maps = Vec::with_capacity(3);
        for map in 0..3 {
            let format = MapFormat::from_code(words.int(), map == 0).ok_or(FabricError::Cooked)?;
            // (blocks need a side of whole blocks: Direct3D 12 and WebGPU take no other)
            if format != MapFormat::Rgba8 && size < 4 {
                return Err(FabricError::Cooked);
            }
            let mut levels = Vec::with_capacity(count as usize);
            for level in 0..count {
                let (texels, after) = rest
                    .split_at_checked(format.level_bytes(size >> level))
                    .ok_or(FabricError::Cooked)?;
                levels.push(Cow::Borrowed(texels));
                rest = after;
            }
            maps.push(CookedMap { format, levels });
        }
        let facts = words.facts();
        let finite = fact_words(&facts)[5..]
            .iter()
            .all(|word| f32::from_bits(*word).is_finite());
        if !rest.is_empty() || !finite {
            return Err(FabricError::Cooked);
        }
        checked(&facts.desc)?;
        Ok(Self {
            facts,
            size,
            maps: maps.try_into().expect("three maps"),
        })
    }

    /// What a device with `features` keeps under `detail`: whether it had to be decoded, which
    /// starts at the second level.
    fn for_device(
        mut self,
        features: gpu::Features,
        detail: ArrayDetail,
    ) -> Result<(Self, bool), FabricError> {
        let count = self.maps[0].levels.len() as u32;
        let decode = !self.maps.iter().all(|map| map.format.sampled_by(features));
        let block = if decode || self.maps.iter().all(|map| map.format == MapFormat::Rgba8) {
            (1, 1)
        } else {
            (4, 4)
        };
        let dropped = levels_to_drop(self.size, self.size, count, block, detail);
        let first = (dropped + u32::from(decode)).min(count - 1);
        for (index, map) in self.maps.iter_mut().enumerate() {
            let levels = map.levels.split_off(first as usize);
            map.levels = levels;
            let MapFormat::Blocks(format) = map.format else {
                continue;
            };
            if decode {
                for (level, blocks) in map.levels.iter_mut().enumerate() {
                    let edge = (self.size >> first >> level).max(1);
                    *blocks = Cow::Owned(decoded(format, index == 0, edge, blocks)?);
                }
                map.format = MapFormat::Rgba8;
            }
        }
        self.size >>= first;
        Ok((self, decode))
    }
}

/// A level's blocks as RGBA8.
#[cfg(any(feature = "image-extras", feature = "models3d"))]
fn decoded(
    format: BlockFormat,
    srgb: bool,
    edge: u32,
    blocks: &[u8],
) -> Result<Vec<u8>, FabricError> {
    let level = CompressedArray {
        format,
        width: edge,
        height: edge,
        srgb,
        layers: 1,
        levels: vec![blocks.to_vec()],
    };
    level.decode_rgba8(0, 0).ok_or(FabricError::CookedFormat)
}

#[cfg(not(any(feature = "image-extras", feature = "models3d")))]
fn decoded(_: BlockFormat, _: bool, _: u32, _: &[u8]) -> Result<Vec<u8>, FabricError> {
    Err(FabricError::CookedFormat)
}

impl Renderer {
    /// The files of the cooked fabric `prefix`, in the order this device wants them: the first
    /// that exists is the one for [`Self::register_cooked_fabric`].
    pub fn cooked_fabric_files(&self, prefix: &str) -> [String; 2] {
        cooked_files(self.device.features(), prefix)
    }

    /// `register_fabric` from a file of `bloom-cook fabric`, which describes the fabric whole.
    /// Returns a note when the device samples neither of its formats and the blocks were decoded,
    /// at half the size.
    pub fn register_cooked_fabric(
        &mut self,
        name: &str,
        file: &[u8],
    ) -> Result<Option<String>, FabricError> {
        let detail = crate::texture_array_detail::current();
        self.register_cooked_fabric_with(name, file, detail)
    }

    /// [`Self::register_cooked_fabric`] under a given `detail`.
    pub fn register_cooked_fabric_with(
        &mut self,
        name: &str,
        file: &[u8],
        detail: ArrayDetail,
    ) -> Result<Option<String>, FabricError> {
        if name.is_empty() {
            return Err(FabricError::Name);
        }
        let (cooked, was_decoded) =
            CookedFabric::from_bytes(file)?.for_device(self.device.features(), detail)?;
        let size = cooked.size;
        if size > self.device.limits().max_texture_dimension_2d {
            return Err(FabricError::CookedFormat);
        }
        let mut formats = [gpu::TextureFormat::Rgba8Unorm; 3];
        for (index, map) in cooked.maps.iter().enumerate() {
            formats[index] = map
                .format
                .texture_format(index == 0)
                .ok_or(FabricError::CookedFormat)?;
        }
        let views = [0, 1, 2].map(|map| {
            let levels: Vec<&[u8]> = cooked.maps[map].levels.iter().map(|l| &l[..]).collect();
            let (device, queue) = (&self.device, &self.queue);
            upload(device, queue, LABELS[map], formats[map], [size; 2], &levels)
        });
        self.insert_fabric(name, cooked.facts, views)?;
        Ok(was_decoded.then(|| {
            format!(
                "fabric {name:?}: this device does not sample the file's blocks (is the other of \
                 {} missing?); decoded on the CPU at {size}x{size}",
                COOKED_SUFFIXES.join(" and ")
            )
        }))
    }

    /// `register_cooked_fabric` from `<prefix>.bc.fabric` or `<prefix>.astc.fabric`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn register_cooked_fabric_prefix(
        &mut self,
        name: &str,
        prefix: &str,
    ) -> Result<Option<String>, FabricError> {
        let file = self
            .cooked_fabric_files(prefix)
            .iter()
            .find_map(|path| std::fs::read(path).ok())
            .ok_or(FabricError::Cooked)?;
        self.register_cooked_fabric(name, &file)
    }
}

fn cooked_files(features: gpu::Features, prefix: &str) -> [String; 2] {
    let bc = MapFormat::Blocks(BlockFormat::Bc7).sampled_by(features);
    let astc = MapFormat::Blocks(ASTC_4X4).sampled_by(features);
    let [first, second] = COOKED_SUFFIXES.map(|suffix| format!("{prefix}{suffix}"));
    if astc && !bc {
        [second, first]
    } else {
        [first, second]
    }
}

#[cfg(test)]
#[path = "fabric_cooked_tests.rs"]
mod tests;
