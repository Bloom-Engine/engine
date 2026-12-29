//! Texture streaming, stage 1: a texture slot can hold part of its mip chain.
//!
//! A block-compressed model texture (a KTX2 image inside a `.glb`) used to be
//! uploaded whole and kept whole for the life of the model. A large world
//! carries far more texels than it shows: a 2048² ASTC texture is 5.6 MB, and
//! a prop two hundred metres away samples its 64² level. On a tablet the
//! textures of everything loaded were what ran the device out of memory.
//!
//! With streaming on, such a texture is created from its small levels only
//! (`FLOOR_DIM` and below, a sixty-fourth of a 2048² chain) and the renderer
//! remembers where the image's bytes are in its file. [`Renderer::
//! set_texture_resident_level`] reads the levels it needs from that file,
//! builds a larger or smaller texture and puts it in the same slot. The
//! slot index and the global texture id do not change, so nothing that
//! refers to the texture has to be told.
//!
//! Stage 2 decides the level. Everything drawn says how sharp its textures
//! have to be: a mesh's texture coordinates per metre and its distance from
//! the camera give the texels one screen pixel covers, and so the level
//! (`needed_level`). A texture takes the sharpest level asked of it. Once a
//! frame the scheduler raises the textures furthest below what was asked of
//! them and, when the budget is full, shares it: room comes from the ones out
//! of sight and from those that hold more than their part
//! (`texture_streaming_plan.rs`). A texture nothing asked for gives levels
//! back only under that pressure, so looking away costs nothing.
//! A game can ask for a model's textures before anything shows them
//! (`texture_raise.rs`).
//!
//! Stage 3 takes the file off the frame: the scheduler only asks, a worker
//! thread reads and parses the levels, and a later frame uploads them. Where
//! threads cannot be started (the web) the read stays on the frame.
//!
//! Streaming is off until the game turns it on with a budget
//! (`setTextureStreaming(megabytes)`, before it loads its models): how much
//! memory there is to spend is the game's knowledge, not the engine's. For
//! tests, `BLOOM_TEXTURE_STREAM=1` turns it on without the game and
//! `BLOOM_TEXTURE_STREAM_MB` sets the budget (default 384).
//! A budget over all of the game's textures (`setTextureBudget`) turns it on
//! too: the streamed ones then share what the others leave of it
//! (`texture_streaming/memory.rs`).
//! `BLOOM_TEXTURE_STREAM_RAISE=1` is a test driver: it ignores demand and
//! raises every streamed texture to full size, a few a frame.
//!
//! Bind groups hold texture views, so a swap also rebuilds the material bind
//! groups that show the slot: those of cached models here, those of scene
//! nodes when the scene next prepares its materials. Materials with
//! transmission or layered-PBR extensions have further bind groups; their
//! textures are made whole and not streamed (`pin_special_material_textures`).

mod budget;
mod cut_shadows;
#[cfg(all(test, feature = "models3d", not(target_arch = "wasm32")))]
mod cut_shadows_tests;
pub(super) mod draws;
#[cfg(all(test, feature = "models3d", not(target_arch = "wasm32")))]
pub(super) mod draws_tests;
pub(super) mod memory;
#[cfg(all(test, feature = "models3d", not(target_arch = "wasm32")))]
mod memory_tests;
mod pressure;
#[cfg(all(test, feature = "models3d", not(target_arch = "wasm32")))]
mod shadow_tests;
mod view;

use super::texture_streaming_plan as plan;
use crate::gpu;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::material_indirection::{ResidentTexture, TextureColorSpace, TextureSemantic};
use super::Renderer;
use crate::compressed_texture::CompressedImage;

/// Levels this size and smaller stay resident always; a small `setTextureBudget` keeps fewer
/// (budget.rs, `floor_dim`).
pub(crate) const FLOOR_DIM: u32 = 256;
/// How many textures the test driver raises in one frame.
const RAISES_PER_FRAME: usize = 2;
/// Bytes of finished reads uploaded in one frame: the one that crosses it is
/// the last. While the scene is covered nobody sees a long frame.
const UPLOAD_BYTES_PER_FRAME: u64 = 8 << 20;
const COVERED_UPLOAD_BYTES_PER_FRAME: u64 = 32 << 20;
/// And as many chains at most: each one also rebuilds bind groups.
const MOST_UPLOADS_PER_FRAME: usize = 16;
/// What `set_texture_streaming_uploads_per_frame` calls the default.
const UPLOADS_PER_FRAME: usize = 2;
/// Bytes of reads in flight: more would only queue behind the disk and commit
/// the budget to demand that may have moved on. They are in memory until
/// they are uploaded.
const READ_BYTES_IN_FLIGHT: u64 = 32 << 20;
const COVERED_READ_BYTES_IN_FLIGHT: u64 = 64 << 20;
/// Default budget for streamed textures, in megabytes.
const DEFAULT_BUDGET_MB: u64 = 384;
/// Levels of margin: ask for one level sharper than the estimate, which
/// covers surfaces seen at a slant and the estimate's own roughness.
const LEVEL_BIAS: f32 = 1.0;

fn budget_bytes() -> u64 {
    static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("BLOOM_TEXTURE_STREAM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_BUDGET_MB)
            * 1024
            * 1024
    })
}

/// Texture coordinates per metre of a mesh: the square root of its area in
/// texture space over its area in model space. 0 when either is empty (no
/// texture coordinates, or a degenerate mesh): unknown.
pub(crate) fn uv_density(vertices: &[super::Vertex3D], indices: &[u32]) -> f32 {
    let (mut uv_area, mut area) = (0.0f64, 0.0f64);
    for tri in indices.chunks_exact(3) {
        let (Some(a), Some(b), Some(c)) = (
            vertices.get(tri[0] as usize),
            vertices.get(tri[1] as usize),
            vertices.get(tri[2] as usize),
        ) else {
            continue;
        };
        let e1 = [
            b.position[0] - a.position[0],
            b.position[1] - a.position[1],
            b.position[2] - a.position[2],
        ];
        let e2 = [
            c.position[0] - a.position[0],
            c.position[1] - a.position[1],
            c.position[2] - a.position[2],
        ];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        area += f64::from((cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt());
        let (u1, v1) = (b.uv[0] - a.uv[0], b.uv[1] - a.uv[1]);
        let (u2, v2) = (c.uv[0] - a.uv[0], c.uv[1] - a.uv[1]);
        uv_area += f64::from((u1 * v2 - u2 * v1).abs());
    }
    if area <= 0.0 || uv_area <= 0.0 {
        return 0.0;
    }
    (uv_area / area).sqrt() as f32
}

/// The level a texture `full_dim` texels across has to hold for a surface
/// with `density` texture coordinates per metre, `distance` metres away, when
/// one screen pixel covers `pixel_metres` metres at one metre. 0 (everything)
/// when the density is unknown.
pub(crate) fn needed_level(full_dim: u32, density: f32, distance: f32, pixel_metres: f32) -> u32 {
    if !(density > 0.0) || !(pixel_metres > 0.0) {
        return 0;
    }
    let texels_per_pixel = distance.max(0.05) * pixel_metres * density * full_dim as f32;
    (texels_per_pixel.log2() - LEVEL_BIAS).floor().max(0.0) as u32
}

/// The footprint that decides the level of each of a material's textures (in
/// the order of [`StandardMaterialTextureSlot`]) when a pixel covers
/// `pixel_metres` and the temporal mip offset is `offset`: a negative offset has
/// the shaders read the base colour and the normal map at finer levels; the
/// others are sampled without a bias.
///
/// [`StandardMaterialTextureSlot`]: crate::models::StandardMaterialTextureSlot
fn slot_pixel_metres(pixel_metres: f32, offset: f32) -> [f32; 5] {
    let biased = pixel_metres * offset.min(0.0).exp2();
    [biased, biased, pixel_metres, pixel_metres, pixel_metres]
}

/// The first level of a texture `full_dim` texels across that is no larger
/// than `ceiling` (0: no ceiling, level 0).
pub(crate) fn ceiling_level(full_dim: u32, ceiling: u32) -> u32 {
    if ceiling == 0 || full_dim <= ceiling {
        return 0;
    }
    (full_dim as f32 / ceiling as f32).log2().ceil() as u32
}

/// Distance from `point` to the box `lo`..`hi` (0 inside it).
fn distance_to_box(point: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> f32 {
    let mut sum = 0.0;
    for a in 0..3 {
        let d = (lo[a] - point[a]).max(point[a] - hi[a]).max(0.0);
        sum += d * d;
    }
    sum.sqrt()
}

/// Where a streamed texture's KTX2 bytes are: a byte range of a file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct StreamSource {
    pub path: PathBuf,
    pub offset: u64,
    pub length: u64,
    /// The file's level that is level 0 of the texture: the levels above it
    /// are over the model texture size cap the texture was loaded under
    /// (`setMaxTextureSize`). Every level number, size and byte count the
    /// streamer works with starts there, so nothing it does brings them in.
    pub top_level: u32,
}

pub(super) struct StreamedTexture {
    source: StreamSource,
    /// The largest level resident now (0 = the whole chain).
    pub(super) resident_level: u32,
    /// The level the texture was created at and never goes below.
    pub(super) floor_level: u32,
    is_normal: bool,
    srgb: bool,
    /// Bytes of the chain from each level down (`chain_bytes[0]` = all of it).
    pub(super) chain_bytes: Vec<u64>,
    /// The larger side of level 0, in texels.
    pub(super) full_dim: u32,
    /// The sharpest level anything on screen asked for since the last tick;
    /// `u32::MAX` when nothing did.
    wanted: u32,
    /// A skinned figure was among those that asked since the last tick.
    figure: bool,
    /// What the last tick took it to be there for.
    kind: plan::Kind,
    /// What the last tick settled on for it.
    planned: u32,
    /// The sharpest of those lately.
    peak: plan::Peak,
    /// The level a read in flight will give it; the scheduler leaves the
    /// texture alone until that read has come back.
    pub(super) pending: Option<u32>,
    /// Ticks in a row the texture has held more than was asked for.
    surplus_ticks: u32,
    /// Ticks since something on screen asked for it.
    unseen_ticks: u32,
    /// The level the game asked for (texture_raise.rs), shown or not.
    pub(super) asked: Option<u32>,
}

/// The bytes of `image`'s chain from each level down.
/// The bytes of each level and all smaller ones, of the image whose shape
/// `image` is (its levels may be empty): they follow from the format and size.
fn chain_bytes(image: &CompressedImage) -> Vec<u64> {
    let mut sizes: Vec<u64> = (0..image.levels.len() as u32)
        .map(|l| {
            let (w, h) = ((image.width >> l).max(1), (image.height >> l).max(1));
            image.format.level_bytes(w, h) as u64
        })
        .collect();
    for at in (0..sizes.len().saturating_sub(1)).rev() {
        sizes[at] += sizes[at + 1];
    }
    sizes
}

/// One renderer's streamed textures. Slot indices mean nothing outside the
/// renderer that handed them out, so this is a field of it, not process state.
/// What the level uploads of the frame cost (bytes handed to the GPU,
/// microseconds on the frame), for the profiler's hitch line.
pub(crate) static UPLOAD_DETAIL: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

#[derive(Default)]
pub(crate) struct TextureStreaming {
    /// The file being imported, set by the model loader round its work.
    current_source: Option<PathBuf>,
    pub(super) entries: HashMap<u32, StreamedTexture>,
    /// Slots given another texture since the scene last rebuilt its material
    /// bind groups (`take_replaced_textures`).
    replaced: Vec<u32>,
    /// Which cached shadows the raised ones make stale.
    cut_shadows: cut_shadows::CutShadows,
    /// What the game asked for (`set_texture_streaming`); `None` leaves it
    /// to the environment.
    enabled: Option<bool>,
    budget: Option<u64>,
    /// Texture coordinates per metre of each mesh seen, by the address of its
    /// vertices (shared model primitives are measured once).
    uv_density: HashMap<usize, f32>,
    /// The worker that reads levels from disk, started with the first read.
    reader: Option<LevelReader>,
    /// Ticks after which a texture holding more than anything asked for is
    /// lowered even when the budget has room (0: only under pressure, the
    /// default). A streamed world sets it, so that the textures of the land
    /// left behind go back to their small levels and memory follows the
    /// player rather than the high-water mark.
    trim_ticks: u32,
    /// The largest side a streamed texture is ever raised to, in texels (0:
    /// its full size). The device's ceiling: the source may be authored far
    /// larger than a phone has memory or pixels for.
    pub(super) ceiling_dim: u32,
    /// Bytes of texture data handed to the GPU in one frame (0: each level
    /// chain whole on the frame its read comes back, the default). An 8K
    /// chain is 40 MB; written in one frame it is a stall. With a limit the
    /// new texture is filled a band of block rows at a time over as many
    /// frames as it takes and put in its slot when it is whole.
    upload_bytes: usize,
    /// Level chains put in their slots a frame without an upload limit (0, the
    /// default: by bytes, `UPLOAD_BYTES_PER_FRAME`). Set while the scene is
    /// covered (`set_cover_budgets`).
    uploads_per_frame: usize,
    /// The texture being filled (`upload_bytes`).
    uploading: Option<Upload>,
    /// How the budget is shared now (texture_streaming_plan.rs).
    plan_state: plan::State,
    /// The view the game says comes next (`hintTextureView`).
    hint: Option<view::Hint>,
    /// Ticks until a new hint has been asked for by a whole frame.
    unasked_ticks: u32,
    /// The budget over all textures, and what the others take (texture_streaming/memory.rs).
    pub(super) memory: memory::Memory,
    /// What the game asked to be raised (texture_raise.rs).
    pub(super) raises: super::texture_raise::Raises,
    /// Bytes of level chains handed to the GPU since launch (the hitch line
    /// reports a frame's share).
    uploaded_total: u64,
}

impl TextureStreaming {
    /// Bytes of the streamed textures' levels resident now, and of those the levels they never go
    /// below (`BLOOM_MEM_STATS`). Textures that are not streamed are not in either.
    pub(crate) fn resident_bytes(&self) -> (u64, u64) {
        self.entries.values().fold((0, 0), |(now, floor), texture| {
            let at = |level: u32| {
                texture
                    .chain_bytes
                    .get(level as usize)
                    .copied()
                    .unwrap_or(0)
            };
            (
                now + at(texture.resident_level),
                floor + at(texture.floor_level),
            )
        })
    }
}

/// A level chain on its way to the GPU a band at a time.
struct Upload {
    slot: u32,
    level: u32,
    image: CompressedImage,
    texture: gpu::Texture,
    /// The level being written and the first block row of it not yet written.
    mip: usize,
    row: u32,
}

/// A level chain read from a file on a worker thread: the read and the parse
/// are milliseconds for a large texture and do not belong on a frame.
/// Dropping it (with the renderer) closes the channel and ends the thread.
struct LevelReader {
    requests: std::sync::mpsc::Sender<(u32, StreamSource, u32)>,
    results: std::sync::mpsc::Receiver<(u32, u32, Option<CompressedImage>)>,
}

/// The texture in `source` from `level` down (moved to the nearest larger
/// level that is whole blocks), with the level it starts at.
fn load_levels(source: &StreamSource, level: u32) -> Option<(u32, CompressedImage)> {
    let mut file = std::fs::File::open(&source.path).ok()?;
    // The image's header and level index first, in a zeroed buffer of the
    // image's size (pages never written cost nothing), then only the bytes of
    // the levels kept: KTX2 stores the smallest level first, so those are one
    // range. The whole chain was read for every raise and every lowering.
    let length = usize::try_from(source.length).ok()?;
    let mut bytes = vec![0u8; length];
    let read_at = |file: &mut std::fs::File, bytes: &mut [u8], from: usize, to: usize| {
        file.seek(SeekFrom::Start(source.offset + from as u64))
            .ok()?;
        file.read_exact(bytes.get_mut(from..to)?).ok()
    };
    read_at(&mut file, &mut bytes, 0, 80.min(length))?;
    let count = u32::from_le_bytes(bytes.get(40..44)?.try_into().ok()?).max(1) as usize;
    let index_end = 80usize.checked_add(count.checked_mul(24)?)?;
    read_at(&mut file, &mut bytes, 80, index_end)?;
    let shape =
        CompressedImage::from_ktx2_from(&bytes, u32::MAX)?.without_top_levels(source.top_level);
    let level = block_aligned_level(&shape, level)?;
    let first = source.top_level + level; // in the file
    let range = |at: usize| -> Option<usize> {
        usize::try_from(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?)).ok()
    };
    let (mut from, mut to) = (usize::MAX, 0usize);
    for l in first as usize..count {
        let (offset, len) = (range(80 + l * 24)?, range(88 + l * 24)?);
        from = from.min(offset);
        to = to.max(offset.checked_add(len)?);
    }
    read_at(&mut file, &mut bytes, from, to)?;
    Some((level, CompressedImage::from_ktx2_from(&bytes, first)?))
}

/// The shape of the whole image at `source` (one empty level per level, those
/// above `top_level` too): its header and level index are read, nothing else.
fn read_shape(source: &StreamSource) -> Option<CompressedImage> {
    let mut file = std::fs::File::open(&source.path).ok()?;
    let length = usize::try_from(source.length).ok()?;
    let mut bytes = vec![0u8; length];
    let mut read_at = |bytes: &mut [u8], from: usize, to: usize| {
        file.seek(SeekFrom::Start(source.offset + from as u64))
            .ok()?;
        file.read_exact(bytes.get_mut(from..to)?).ok()
    };
    read_at(&mut bytes, 0, 80.min(length))?;
    let count = u32::from_le_bytes(bytes.get(40..44)?.try_into().ok()?).max(1) as usize;
    let index_end = 80usize.checked_add(count.checked_mul(24)?)?;
    read_at(&mut bytes, 80, index_end)?;
    CompressedImage::from_ktx2_from(&bytes, u32::MAX)
}

impl LevelReader {
    /// `None` where threads cannot be started (the web): reads then stay on
    /// the frame.
    fn start() -> Option<Self> {
        if cfg!(target_arch = "wasm32") {
            return None;
        }
        let (requests, inbox) = std::sync::mpsc::channel::<(u32, StreamSource, u32)>();
        let (outbox, results) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("bloom-texture-stream".into())
            .spawn(move || {
                for (slot, source, level) in inbox {
                    let loaded = load_levels(&source, level);
                    let (level, image) = match loaded {
                        Some((level, image)) => (level, Some(image)),
                        None => (level, None),
                    };
                    if outbox.send((slot, level, image)).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self { requests, results })
    }
}

fn env_flag(name: &str) -> Option<bool> {
    let value = std::env::var(name).ok()?;
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" => Some(true),
        "0" | "false" | "off" => Some(false),
        _ => None,
    }
}

/// Whether textures are streamed when the game has not said: only when
/// `BLOOM_TEXTURE_STREAM=1` asks for it.
fn enabled_by_environment() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("BLOOM_TEXTURE_STREAM").unwrap_or(false))
}

/// The file range of an image that is `view_length` bytes at `view_offset` in
/// the binary chunk of the GLB `file`, or `None` when `file` is not a GLB with
/// a JSON chunk followed by a binary chunk that holds the range.
pub(crate) fn glb_view_file_range(
    file: &[u8],
    view_offset: usize,
    view_length: usize,
) -> Option<(u64, u64)> {
    let word = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?))
    };
    if file.get(0..4)? != b"glTF" || word(16)? != 0x4E4F_534A {
        return None;
    }
    let json_length = word(12)? as usize;
    let bin_header = 20usize.checked_add(json_length)?;
    if word(bin_header + 4)? != 0x004E_4942 {
        return None;
    }
    let bin_length = word(bin_header)? as usize;
    let bin_start = bin_header + 8;
    if view_offset.checked_add(view_length)? > bin_length
        || bin_start.checked_add(bin_length)? > file.len()
    {
        return None;
    }
    Some(((bin_start + view_offset) as u64, view_length as u64))
}

/// The level a texture is created at: the first whose larger side is at most
/// `floor_dim`. 0 when the image is already that small.
pub(crate) fn floor_level(width: u32, height: u32, level_count: u32, floor_dim: u32) -> u32 {
    let mut level = 0;
    while level + 1 < level_count && (width.max(height) >> level) > floor_dim {
        level += 1;
    }
    level
}

/// The nearest level at or above `level` in size (so at or below it in
/// number) whose width and height are whole blocks, which a compressed
/// texture's base level has to be. `None` when not even level 0 is: such an
/// image is not streamed.
pub(crate) fn block_aligned_level(image: &CompressedImage, level: u32) -> Option<u32> {
    let (block_width, block_height) = image.format.block_size();
    let whole = |l: u32| {
        (image.width >> l).max(1) % block_width == 0
            && (image.height >> l).max(1) % block_height == 0
    };
    if !whole(0) {
        return None; // it could never be raised to its full size
    }
    (0..=level).rev().find(|&l| whole(l))
}

/// Whether every level from 0 to `floor` is whole blocks. Only such a texture
/// is streamed: the scheduler budgets a level by its bytes, and a level that
/// had to be moved to a larger one on loading would cost more than planned.
pub(crate) fn every_level_is_whole_blocks(image: &CompressedImage, floor: u32) -> bool {
    (0..=floor).all(|level| block_aligned_level(image, level) == Some(level))
}

/// `image` from `level` down: the same texture with its largest levels left out.
#[cfg(test)]
pub(crate) fn sub_image(image: &CompressedImage, level: u32) -> CompressedImage {
    let level = (level as usize).min(image.levels.len().saturating_sub(1));
    CompressedImage {
        format: image.format,
        width: (image.width >> level).max(1),
        height: (image.height >> level).max(1),
        srgb: image.srgb,
        levels: image.levels[level..].to_vec(),
    }
}

/// A KTX2 image read off the frame, ready to be registered: the levels that
/// will be resident and, when the image is to be streamed, what the scheduler
/// needs to know about the rest.
pub(crate) struct PreparedCompressed {
    source: StreamSource,
    /// The levels to upload (from `level` down, or the whole chain).
    resident: CompressedImage,
    /// The level `resident` starts at; 0 with `chain_bytes` empty when the
    /// image is not streamed.
    level: u32,
    chain_bytes: Vec<u64>,
    full_dim: u32,
    streamed: bool,
}

impl PreparedCompressed {
    /// Bytes this registration uploads.
    /// The image's block encoding.
    pub(crate) fn format(&self) -> crate::compressed_texture::BlockFormat {
        self.resident.format
    }

    pub(crate) fn upload_bytes(&self) -> usize {
        self.resident.levels.iter().map(Vec::len).sum()
    }
}

/// Read the KTX2 image at `source` for registration: with `streaming` only its
/// small levels (that many texels and below, `texture_streaming_floor`), else all of it; either way
/// nothing above the model texture size cap `cap` (0: none). `None` when the
/// bytes are not a KTX2 image the engine uploads as blocks (the caller then
/// decodes it). Touches no renderer: the world streamer calls it on a worker.
pub(crate) fn prepare_compressed(
    source: &StreamSource,
    streaming: Option<u32>,
    cap: u32,
) -> Option<PreparedCompressed> {
    let shape = read_shape(source)?;
    let source = &StreamSource {
        top_level: crate::models::capped_ktx2_level(&shape, cap),
        ..source.clone()
    };
    let shape = shape.without_top_levels(source.top_level);
    let level = block_aligned_level(
        &shape,
        floor_level(
            shape.width,
            shape.height,
            shape.levels.len() as u32,
            streaming.unwrap_or(FLOOR_DIM),
        ),
    )
    .unwrap_or(0);
    let streamed = streaming.is_some() && level > 0 && every_level_is_whole_blocks(&shape, level);
    let (level, resident) = load_levels(source, if streamed { level } else { 0 })?;
    Some(PreparedCompressed {
        source: source.clone(),
        resident,
        level: if streamed { level } else { 0 },
        chain_bytes: chain_bytes(&shape),
        full_dim: shape.width.max(shape.height),
        streamed,
    })
}

impl Renderer {
    /// Whether textures loaded now are streamed (the game's
    /// `setTextureStreaming`, else its `setTextureBudget`, else the environment).
    pub fn texture_streaming_on(&self) -> bool {
        self.texture_streaming_floor().is_some()
    }

    /// The larger side of the levels a texture loaded now always keeps; `None`
    /// when it is not streamed. A loader thread is given it with its job.
    pub(crate) fn texture_streaming_floor(&self) -> Option<u32> {
        self.texture_streaming.floor_dim()
    }

    /// Register an image read by [`prepare_compressed`]. `None` when the
    /// adapter lacks the block format.
    pub(crate) fn register_prepared_compressed(
        &mut self,
        prepared: PreparedCompressed,
        is_normal: bool,
        srgb: bool,
    ) -> Option<u32> {
        let index = self.register_texture_compressed(&prepared.resident, is_normal, srgb)?;
        if prepared.streamed {
            self.texture_streaming.entries.insert(
                index,
                StreamedTexture {
                    source: prepared.source,
                    resident_level: prepared.level,
                    floor_level: prepared.level,
                    is_normal,
                    srgb,
                    chain_bytes: prepared.chain_bytes,
                    full_dim: prepared.full_dim,
                    wanted: u32::MAX,
                    figure: false,
                    kind: plan::Kind::Unseen,
                    planned: prepared.level,
                    peak: plan::Peak::default(),
                    pending: None,
                    surplus_ticks: 0,
                    unseen_ticks: 0,
                    asked: None,
                },
            );
        }
        Some(index)
    }

    /// Register the KTX2 image `ktx2` found at `file_range` (offset, length)
    /// of the file being imported. With streaming on and the image larger
    /// than the floor, only its small levels are uploaded and the rest stays
    /// on disk: only those levels are copied out of `ktx2` (the larger ones
    /// were copied and thrown away, most of a model's bytes). Levels above
    /// the model texture size cap are left out, streaming or not.
    pub(crate) fn register_compressed_streamed(
        &mut self,
        ktx2: &[u8],
        is_normal: bool,
        srgb: bool,
        file_range: Option<(u64, u64)>,
    ) -> Option<u32> {
        // the shape only (one empty level per level): no level is copied yet
        let file = CompressedImage::from_ktx2_from(ktx2, u32::MAX)?;
        let cap = crate::models::max_model_texture_size();
        let top_level = crate::models::capped_ktx2_level(&file, cap);
        let image = &file.without_top_levels(top_level);
        let floor_dim = self.texture_streaming_floor();
        let source = if floor_dim.is_some() {
            let path = self.texture_streaming.current_source.clone();
            path.zip(file_range)
                .map(|(path, (offset, length))| StreamSource {
                    path,
                    offset,
                    length,
                    top_level,
                })
        } else {
            None
        };
        let level = block_aligned_level(
            image,
            floor_level(
                image.width,
                image.height,
                image.levels.len() as u32,
                floor_dim.unwrap_or(FLOOR_DIM),
            ),
        )
        .unwrap_or(0);
        let streamable = level > 0 && every_level_is_whole_blocks(image, level);
        let Some(source) = source.filter(|_| streamable) else {
            let whole = CompressedImage::from_ktx2_from(ktx2, top_level)?;
            return self.register_texture_compressed(&whole, is_normal, srgb);
        };
        let resident = CompressedImage::from_ktx2_from(ktx2, top_level + level)?;
        let index = self.register_texture_compressed(&resident, is_normal, srgb)?;
        self.texture_streaming.entries.insert(
            index,
            StreamedTexture {
                source,
                resident_level: level,
                floor_level: level,
                is_normal,
                srgb,
                chain_bytes: chain_bytes(image),
                full_dim: image.width.max(image.height),
                wanted: u32::MAX,
                figure: false,
                kind: plan::Kind::Unseen,
                planned: level,
                peak: plan::Peak::default(),
                pending: None,
                surplus_ticks: 0,
                unseen_ticks: 0,
                asked: None,
            },
        );
        Some(index)
    }

    /// Give the streamed texture in slot `idx` the levels from `level` down
    /// (0 = all of them; clamped to the level it was created at). Reads the
    /// image from its file. False when the slot is not streamed, the file can
    /// no longer be read, or the texture could not be made; the slot then
    /// keeps what it has.
    pub(crate) fn set_texture_resident_level(&mut self, idx: u32, level: u32) -> bool {
        let (source, level, is_normal, srgb) = {
            let Some(entry) = self.texture_streaming.entries.get(&idx) else {
                return false;
            };
            let level = level.min(entry.floor_level);
            if level == entry.resident_level {
                return true;
            }
            (entry.source.clone(), level, entry.is_normal, entry.srgb)
        };
        let Some((level, image)) = load_levels(&source, level) else {
            return false;
        };
        if !self.replace_texture_compressed(idx, &image, is_normal, srgb) {
            return false;
        }
        if let Some(entry) = self.texture_streaming.entries.get_mut(&idx) {
            entry.resident_level = level;
            entry.pending = None;
        }
        true
    }

    /// Ask for the levels of slot `idx` from `level` down without waiting:
    /// the worker reads them and `finish_level_reads` puts them in the slot
    /// on a later frame. Falls back to reading here and now where there is
    /// no worker. False when the slot is not streamed or the read failed.
    fn request_texture_resident_level(&mut self, idx: u32, level: u32) -> bool {
        let Some(entry) = self.texture_streaming.entries.get(&idx) else {
            return false;
        };
        let level = level.min(entry.floor_level);
        if level == entry.resident_level || entry.pending.is_some() {
            return true;
        }
        let source = entry.source.clone();
        if self.texture_streaming.reader.is_none() {
            self.texture_streaming.reader = LevelReader::start();
        }
        let sent = self
            .texture_streaming
            .reader
            .as_ref()
            .is_some_and(|reader| reader.requests.send((idx, source, level)).is_ok());
        if !sent {
            return self.set_texture_resident_level(idx, level);
        }
        if let Some(entry) = self.texture_streaming.entries.get_mut(&idx) {
            entry.pending = Some(level);
        }
        true
    }

    /// Put the level chains the worker has finished reading into their slots, up
    /// to the frame's bytes (or the chains a game set): the upload is on the
    /// frame. With
    /// an upload limit (`set_texture_streaming_upload_bytes`) instead that
    /// many bytes a frame, a chain larger than it over several frames.
    fn finish_level_reads(&mut self) {
        let budget = self.texture_streaming.upload_bytes;
        if budget > 0 {
            self.finish_level_reads_sliced(budget);
            return;
        }
        let covered = self.scene_covered();
        let (chains, bytes) = match self.texture_streaming.uploads_per_frame {
            0 if covered => (MOST_UPLOADS_PER_FRAME, COVERED_UPLOAD_BYTES_PER_FRAME),
            0 => (MOST_UPLOADS_PER_FRAME, UPLOAD_BYTES_PER_FRAME),
            chains => (chains, u64::MAX),
        };
        let before = self.texture_streaming.uploaded_total;
        for _ in 0..chains {
            if self.texture_streaming.uploaded_total - before >= bytes {
                return;
            }
            let Some(done) = self
                .texture_streaming
                .reader
                .as_ref()
                .and_then(|reader| reader.results.try_recv().ok())
            else {
                return;
            };
            let (slot, level, image) = done;
            // The slot may have been unloaded or pinned while the read ran.
            let Some(entry) = self.texture_streaming.entries.get_mut(&slot) else {
                continue;
            };
            if entry.pending.take().is_none() {
                continue;
            }
            let (is_normal, srgb) = (entry.is_normal, entry.srgb);
            let swapped = image.is_some_and(|image| {
                self.replace_texture_compressed(slot, &image, is_normal, srgb)
            });
            if !swapped {
                self.forget_streamed_texture(slot); // unreadable: leave it as it is
            } else if let Some(entry) = self.texture_streaming.entries.get_mut(&slot) {
                entry.resident_level = level;
            }
        }
    }

    /// `finish_level_reads` under an upload limit of `budget` bytes a frame.
    fn finish_level_reads_sliced(&mut self, budget: usize) {
        let mut left = budget;
        loop {
            if let Some(mut upload) = self.texture_streaming.uploading.take() {
                // The slot may have been unloaded or pinned while it filled.
                let wanted = self
                    .texture_streaming
                    .entries
                    .get(&upload.slot)
                    .is_some_and(|entry| entry.pending.is_some());
                if !wanted {
                    continue;
                }
                let (_, block_height) = upload.image.format.block_size();
                while left > 0 && upload.mip < upload.image.levels.len() {
                    let height = (upload.image.height >> upload.mip).max(1);
                    let block_rows = height.div_ceil(block_height);
                    let level_bytes = upload.image.levels[upload.mip].len();
                    let row_bytes = (level_bytes / block_rows.max(1) as usize).max(16);
                    let rows = ((left / row_bytes) as u32).max(1);
                    let written = self.write_compressed_rows(
                        &upload.texture,
                        &upload.image,
                        upload.mip,
                        upload.row,
                        rows,
                    );
                    left = left.saturating_sub(written.max(1));
                    self.texture_streaming.uploaded_total += written as u64;
                    upload.row = upload.row.saturating_add(rows);
                    if written == 0 || upload.row >= block_rows {
                        upload.mip += 1;
                        upload.row = 0;
                    }
                }
                if upload.mip < upload.image.levels.len() {
                    self.texture_streaming.uploading = Some(upload);
                    return;
                }
                let (is_normal, srgb) = self
                    .texture_streaming
                    .entries
                    .get(&upload.slot)
                    .map_or((false, false), |entry| (entry.is_normal, entry.srgb));
                let (view, bind_group) = self.finish_compressed_texture(&upload.texture);
                let swapped = self.install_compressed_texture(
                    upload.slot,
                    upload.texture,
                    view,
                    bind_group,
                    &upload.image,
                    is_normal,
                    srgb,
                );
                if !swapped {
                    self.forget_streamed_texture(upload.slot);
                } else if let Some(entry) = self.texture_streaming.entries.get_mut(&upload.slot) {
                    entry.resident_level = upload.level;
                    entry.pending = None;
                }
            }
            if left == 0 {
                return;
            }
            let Some((slot, level, image)) = self
                .texture_streaming
                .reader
                .as_ref()
                .and_then(|reader| reader.results.try_recv().ok())
            else {
                return;
            };
            let pending = self
                .texture_streaming
                .entries
                .get(&slot)
                .is_some_and(|entry| entry.pending.is_some());
            if !pending {
                continue;
            }
            let made = image.and_then(|image| {
                self.create_compressed_texture_empty(&image)
                    .map(|texture| (image, texture))
            });
            match made {
                Some((image, texture)) => {
                    self.texture_streaming.uploading = Some(Upload {
                        slot,
                        level,
                        image,
                        texture,
                        mip: 0,
                        row: 0,
                    });
                }
                None => self.forget_streamed_texture(slot), // unreadable: leave it as it is
            }
        }
    }

    /// Put another block-compressed texture in an existing slot. The slot's
    /// index and its global texture id stay as they are.
    fn replace_texture_compressed(
        &mut self,
        idx: u32,
        image: &CompressedImage,
        is_normal: bool,
        srgb_rgb: bool,
    ) -> bool {
        let i = idx as usize;
        if i == 0 || i >= self.textures.len() {
            return false;
        }
        let Some((texture, view, bind_group)) = self.create_compressed_texture(image) else {
            return false;
        };
        self.texture_streaming.uploaded_total += image
            .levels
            .iter()
            .map(|level| level.len() as u64)
            .sum::<u64>();
        self.install_compressed_texture(idx, texture, view, bind_group, image, is_normal, srgb_rgb)
    }

    /// Put `texture` (which holds `image`) in slot `idx`.
    #[allow(clippy::too_many_arguments)]
    fn install_compressed_texture(
        &mut self,
        idx: u32,
        texture: gpu::Texture,
        view: gpu::TextureView,
        bind_group: gpu::BindGroup,
        image: &CompressedImage,
        is_normal: bool,
        srgb_rgb: bool,
    ) -> bool {
        let i = idx as usize;
        if i == 0 || i >= self.textures.len() {
            return false;
        }
        let srgb = srgb_rgb && !is_normal;
        let resident = ResidentTexture {
            view,
            width: image.width,
            height: image.height,
            mip_count: image.levels.len() as u32,
            color_space: if srgb {
                TextureColorSpace::Srgb
            } else {
                TextureColorSpace::Linear
            },
            semantic: if is_normal {
                TextureSemantic::Normal
            } else if srgb {
                TextureSemantic::BaseColor
            } else {
                TextureSemantic::MetallicRoughness
            },
            hardware_srgb_decode: false,
            global_2d: true,
        };
        let id = self.global_texture_ids[i];
        if !self
            .material_system
            .indirection
            .replace_texture(id, resident)
        {
            return false;
        }
        self.textures[i] = texture;
        self.texture_bind_groups[i] = bind_group;
        if image.width > self.texture_sizes[i].0 {
            self.texture_streaming.cut_shadows.raised(idx);
        }
        self.texture_sizes[i] = (image.width, image.height);
        self.refresh_cached_model_materials(idx);
        self.material_texture_changed(idx);
        self.texture_streaming.replaced.push(idx);
        // The path tracer binds every texture view in one group; it is made
        // again from the slots as they are now.
        self.pt_tex_bg = None;
        true
    }

    /// Turn streaming on with a budget of `budget_mb` megabytes for the
    /// streamed textures, or off with 0. It applies to textures loaded from
    /// here on: call it before loading models. Textures already streamed
    /// stay streamed (and keep being scheduled) when it is turned off.
    pub fn set_texture_streaming(&mut self, budget_mb: f32) {
        let on = budget_mb > 0.0;
        self.texture_streaming.enabled = Some(on);
        if on {
            self.texture_streaming.budget = Some((f64::from(budget_mb) * 1024.0 * 1024.0) as u64);
        }
    }

    /// The texture coordinates per metre of the mesh at `key` (a node's
    /// `geometry_identity`), measured by whoever loaded it off the frame, so
    /// that the first frame it is on screen does not measure it.
    pub(crate) fn note_uv_density(&mut self, key: usize, density: f32) {
        self.texture_streaming.uv_density.insert(key, density);
    }

    /// The mesh at `key` is gone (another may be allocated at its address).
    pub(crate) fn forget_uv_density(&mut self, key: usize) {
        self.texture_streaming.uv_density.remove(&key);
    }

    /// Lower textures that have held more than was asked for `ticks` frames
    /// even when the budget has room (0: only under pressure).
    pub fn set_texture_streaming_trim(&mut self, ticks: u32) {
        self.texture_streaming.trim_ticks = ticks;
    }

    /// Never raise a streamed texture above `dim` texels a side (0: no
    /// ceiling). Textures already larger come down as the trim or the budget
    /// reaches them.
    pub fn set_texture_streaming_ceiling(&mut self, dim: u32) {
        self.texture_streaming.ceiling_dim = dim;
    }

    /// Bytes of streamed texture data handed to the GPU in one frame (0, the
    /// default: each level chain whole on the frame its read comes back).
    /// With large sources (4K, 8K) a chain is tens of megabytes; with a limit
    /// it is written over several frames and shown when it is whole.
    pub fn set_texture_streaming_upload_bytes(&mut self, bytes: usize) {
        self.texture_streaming.upload_bytes = bytes;
    }

    pub(crate) fn texture_streaming_upload_bytes(&self) -> usize {
        self.texture_streaming.upload_bytes
    }

    /// Level chains put in their slots a frame without an upload limit (2 by
    /// default; 0 restores the default).
    pub(crate) fn set_texture_streaming_uploads_per_frame(&mut self, chains: usize) {
        self.texture_streaming.uploads_per_frame = if chains == UPLOADS_PER_FRAME {
            0
        } else {
            chains
        };
    }

    pub(crate) fn texture_streaming_uploads_per_frame(&self) -> usize {
        match self.texture_streaming.uploads_per_frame {
            0 => UPLOADS_PER_FRAME,
            chains => chains,
        }
    }

    /// Bytes of the streamed textures resident now, and what they would be
    /// whole.
    pub fn texture_streaming_bytes(&self) -> (u64, u64) {
        let mut resident = 0;
        let mut whole = 0;
        for entry in self.texture_streaming.entries.values() {
            let at = |level: u32| entry.chain_bytes.get(level as usize).copied().unwrap_or(0);
            resident += at(entry.resident_level);
            whole += at(0);
        }
        (resident, whole)
    }

    /// The model loader names the file it is importing (and `None` when
    /// done), so images found inside it can be streamed from it later.
    pub(crate) fn set_streaming_source(&mut self, path: Option<&Path>) {
        self.texture_streaming.current_source = path.map(Path::to_path_buf);
    }

    /// The slot was unloaded: it is no longer streamed.
    pub(crate) fn forget_streamed_texture(&mut self, idx: u32) {
        self.texture_streaming.entries.remove(&idx);
    }

    /// Streamed textures, and how many of them are not whole.
    pub(crate) fn streamed_texture_counts(&self) -> (usize, usize) {
        let entries = &self.texture_streaming.entries;
        let partial = entries.values().filter(|e| e.resident_level > 0).count();
        (entries.len(), partial)
    }

    /// The slots given another texture since the last call. The scene rebuilds
    /// the material bind groups of the nodes that show one of them.
    pub(crate) fn take_replaced_textures(&mut self) -> Vec<u32> {
        self.texture_streaming.cut_shadows.rebound();
        std::mem::take(&mut self.texture_streaming.replaced)
    }

    /// Cached models bind their textures through bind groups made when the
    /// model was first drawn; they hold the old views. Make those again.
    fn refresh_cached_model_materials(&mut self, idx: u32) {
        let mut rebuilt = Vec::new();
        for (&key, meshes) in &self.model_gpu_cache {
            for (at, mesh) in meshes.iter().flatten().enumerate() {
                let t = mesh.material_textures;
                if t.contains(&idx) {
                    let bg = self.create_scene_material_bg(
                        t[0],
                        t[1],
                        t[2],
                        t[3],
                        t[4],
                        &mesh._material_uniform,
                    );
                    // (the shadow of an alpha-cut mesh is cut by the base colour's alpha)
                    let shadow = (mesh.shadow_cutout_uniform.as_ref())
                        .filter(|_| t[0] == idx)
                        .map(|uniform| self.shadow_cutout_bind_group(t[0], uniform));
                    rebuilt.push((key, at, bg, shadow));
                }
            }
        }
        for (key, at, bg, shadow) in rebuilt {
            if let Some(Some(meshes)) = self.model_gpu_cache.get_mut(&key) {
                meshes[at].material_bg = bg;
                if shadow.is_some() {
                    meshes[at].shadow_cutout_bg = shadow;
                }
            }
        }
        self.rebind_fabrics(Some(idx));
    }

    /// A material with transmission or layered-PBR extensions binds its
    /// textures through bind groups of its own, which a swap does not
    /// remake. Its textures are therefore not streamed: each is made whole
    /// and left alone from here on. Call it before the material's bind groups
    /// are built.
    pub(crate) fn pin_special_material_textures(
        &mut self,
        standard: [u32; 5],
        transmission: &crate::models::MaterialTransmission,
        layered: &crate::models::MaterialLayeredPbr,
    ) {
        if self.texture_streaming.entries.is_empty()
            || !(transmission.is_active() || layered.is_active())
        {
            return;
        }
        let bindings = [
            transmission.texture,
            transmission.thickness_texture,
            layered.clearcoat_texture,
            layered.clearcoat_roughness_texture,
            layered.clearcoat_normal_texture,
            layered.specular_texture,
            layered.specular_color_texture,
            layered.sheen_color_texture,
            layered.sheen_roughness_texture,
            layered.anisotropy_texture,
            layered.iridescence_texture,
            layered.iridescence_thickness_texture,
        ];
        let slots = standard.into_iter().chain(
            bindings
                .into_iter()
                .flatten()
                .filter_map(|binding| binding.runtime_texture_idx),
        );
        for slot in slots.collect::<Vec<u32>>() {
            if self.texture_streaming.entries.contains_key(&slot) {
                self.set_texture_resident_level(slot, 0);
                self.forget_streamed_texture(slot);
            }
        }
    }

    /// Something drawn asks for its textures: `slots` are the texture slots
    /// of its material, `density` its texture coordinates per metre in world
    /// space, `seen` from how far it is looked at and how closely
    /// (`sharpest_view`), `figure` whether it is a skinned figure. A texture in
    /// more than one place gets the sharpest level asked of it.
    fn want_textures(
        &mut self,
        slots: [u32; 5],
        density: f32,
        (distance, pixel_metres): view::Seen,
        figure: bool,
    ) {
        let footprints = slot_pixel_metres(pixel_metres, self.temporal_mip_offset());
        for (slot, pixel_metres) in slots.into_iter().zip(footprints) {
            if slot == 0 {
                continue;
            }
            let ceiling = self.texture_streaming.ceiling_dim;
            if let Some(entry) = self.texture_streaming.entries.get_mut(&slot) {
                let level = needed_level(entry.full_dim, density, distance, pixel_metres)
                    .max(ceiling_level(entry.full_dim, ceiling));
                entry.wanted = entry.wanted.min(level);
                entry.figure |= figure;
            }
        }
    }

    /// Metres one output pixel covers at one metre from the camera, and
    /// whether the projection is orthographic: a pixel then covers that many
    /// metres at any distance.
    fn streaming_pixel_metres(&self) -> (f32, bool) {
        let focal = self.current_proj_matrix[1][1].abs().max(1e-3);
        let orthographic = self.current_proj_matrix[3][3].abs() > 0.5;
        (
            2.0 / focal / self.pipeline_size().1.max(1) as f32,
            orthographic,
        )
    }

    /// Every scene node on screen asks for its textures, and for a hinted
    /// view every visible one.
    pub(crate) fn texture_streaming_observe_scene(&mut self, scene: &crate::scene::SceneGraph) {
        if self.texture_streaming.entries.is_empty() {
            return;
        }
        let camera = self.current_camera_pos;
        let hinted = self.texture_view_hinted();
        for (_, node) in scene.nodes.iter() {
            // what is out of this view may be in the hinted one
            let shown = node.shown_on_screen();
            if !(shown || hinted && node.visible) || node.index_count() == 0 {
                continue;
            }
            let material = &node.material;
            let slots = [
                material.texture_idx,
                material.normal_texture_idx,
                material.metallic_roughness_texture_idx,
                material.emissive_texture_idx,
                material.occlusion_texture_idx,
            ];
            if !slots
                .iter()
                .any(|slot| self.texture_streaming.entries.contains_key(slot))
            {
                continue;
            }
            let key = node.geometry_identity();
            let local = *self
                .texture_streaming
                .uv_density
                .entry(key)
                .or_insert_with(|| match node.gpu_only() {
                    Some(geometry) => geometry.uv_density,
                    None => uv_density(&node.vertices(), node.indices()),
                });
            let scale = draws::largest_stretch(&node.world_transform());
            let (lo, hi) = (node.world_bounds_min, node.world_bounds_max);
            let bounds = (lo[0] <= hi[0]).then_some((lo, hi));
            let distance = bounds.map_or(0.0, |(lo, hi)| distance_to_box(camera, lo, hi));
            let seen = self.sharpest_view(shown.then_some(distance), bounds);
            self.want_textures(slots, local / scale, seen, false);
        }
    }

    /// Once a frame: turn what was asked for into at most a few swaps.
    fn texture_streaming_schedule(&mut self) {
        let began = crate::Instant::now();
        let before = self.texture_streaming.uploaded_total;
        self.finish_level_reads();
        {
            use std::sync::atomic::Ordering::Relaxed;
            UPLOAD_DETAIL[0].fetch_add(self.texture_streaming.uploaded_total - before, Relaxed);
            UPLOAD_DETAIL[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        }
        self.count_down_hinted_view();
        let limit = self.streamed_texture_limit();
        if self.texture_streaming.entries.is_empty() {
            // the next ones share the budget from the start
            self.texture_streaming.plan_state = plan::State::default();
            return;
        }
        let streaming = &mut self.texture_streaming;
        streaming.raises.ask(&mut streaming.entries);
        for entry in streaming.entries.values_mut() {
            entry.unseen_ticks = if entry.wanted == u32::MAX {
                entry.unseen_ticks.saturating_add(1)
            } else {
                0
            };
            entry.kind = match (entry.asked, entry.unseen_ticks) {
                (Some(_), _) => plan::Kind::Held,
                (None, 0) if entry.figure => plan::Kind::Figure,
                (None, 0) => plan::Kind::Scene,
                _ => plan::Kind::Unseen,
            };
            entry.figure = false;
            // Nothing showed it: it could go back to its floor.
            let mut wanted = entry.wanted.min(entry.floor_level);
            entry.wanted = u32::MAX;
            if let Some(asked) = entry.asked {
                wanted = wanted.min(asked);
            }
            if wanted > entry.resident_level {
                entry.surplus_ticks = entry.surplus_ticks.saturating_add(1);
            } else {
                entry.surplus_ticks = 0;
            }
            entry.planned = wanted;
            entry.peak.note(wanted, entry.kind);
        }
        let in_flight: u64 = streaming
            .entries
            .values()
            .filter_map(|e| e.chain_bytes.get(e.pending? as usize))
            .sum();
        // Short of memory, less at once: a lowered texture has both sizes in memory for a moment.
        let short_of_memory = streaming.memory.pressed();
        let most = if self.scene_cover.covered() && !short_of_memory {
            COVERED_READ_BYTES_IN_FLIGHT
        } else {
            READ_BYTES_IN_FLIGHT
        };
        let plan = {
            let entries: Vec<plan::Entry<'_>> = streaming
                .entries
                .iter()
                .map(|(&slot, e)| plan::Entry {
                    slot,
                    kind: e.kind,
                    // A texture with a read in flight counts as what it will be, and is left
                    // alone until the read is back.
                    level: e.pending.unwrap_or(e.resident_level),
                    wanted: e.planned,
                    peak: e.peak.level,
                    floor: e.floor_level,
                    surplus: e.surplus_ticks,
                    unseen: e.unseen_ticks,
                    busy: e.pending.is_some(),
                    chain: &e.chain_bytes,
                })
                .collect();
            plan::plan(
                &entries,
                plan::Limits {
                    budget: limit,
                    read: most.saturating_sub(in_flight),
                    idle: in_flight == 0,
                    trim: streaming.trim_ticks,
                },
                &mut streaming.plan_state,
            )
        };
        let settled = streaming.plan_state.held_ready;
        streaming.raises.settle(settled, &streaming.entries);
        for (slot, level) in plan {
            if !self.request_texture_resident_level(slot, level) {
                self.forget_streamed_texture(slot); // unreadable: leave it as it is
            }
        }
    }

    /// Once a frame.
    pub(crate) fn texture_streaming_tick(&mut self) {
        static RAISE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*RAISE.get_or_init(|| env_flag("BLOOM_TEXTURE_STREAM_RAISE").unwrap_or(false)) {
            self.texture_streaming_schedule();
            return;
        }
        let pending: Vec<u32> = self
            .texture_streaming
            .entries
            .iter()
            .filter(|(_, entry)| entry.resident_level > 0)
            .map(|(&idx, _)| idx)
            .take(RAISES_PER_FRAME)
            .collect();
        let last = !pending.is_empty();
        for idx in pending {
            if !self.set_texture_resident_level(idx, 0) {
                self.forget_streamed_texture(idx); // unreadable: leave it small and stop trying
            }
        }
        let (streamed, partial) = self.streamed_texture_counts();
        if last && partial == 0 {
            crate::ffi::log_error(&format!(
                "bloom: texture streaming test driver: all {streamed} streamed textures are whole"
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compressed_texture::BlockFormat;

    fn image(size: u32) -> CompressedImage {
        let format = BlockFormat::Astc {
            width: 4,
            height: 4,
        };
        let mut levels = Vec::new();
        let mut dim = size;
        loop {
            levels.push(vec![levels.len() as u8; format.level_bytes(dim, dim)]);
            if dim == 1 {
                break;
            }
            dim /= 2;
        }
        CompressedImage {
            format,
            width: size,
            height: size,
            srgb: true,
            levels,
        }
    }

    #[test]
    fn the_floor_is_the_first_level_that_fits() {
        assert_eq!(floor_level(2048, 2048, 12, 256), 3);
        assert_eq!(floor_level(4096, 2048, 13, 256), 4);
        assert_eq!(floor_level(256, 256, 9, 256), 0);
        assert_eq!(floor_level(64, 64, 7, 256), 0);
        // a chain that stops early cannot go below its last level
        assert_eq!(floor_level(2048, 2048, 2, 256), 1);
    }

    #[test]
    fn the_needed_level_follows_distance_and_density() {
        // 2048 texels over one metre, a 1080-line screen with a 90 degree view:
        // one pixel covers 2/1080 m at 1 m. At 4 m that is 15 texels a pixel:
        // level 3 would do, and the margin of one level makes it 2.
        let pixel = 2.0 / 1080.0;
        assert_eq!(needed_level(2048, 1.0, 0.5, pixel), 0, "close: everything");
        assert_eq!(needed_level(2048, 1.0, 4.0, pixel), 2);
        assert_eq!(needed_level(2048, 1.0, 64.0, pixel), 6);
        // the same texture tiled four times a metre needs it four times as far
        assert_eq!(needed_level(2048, 4.0, 16.0, pixel), 6);
        assert_eq!(
            needed_level(2048, 0.0, 500.0, pixel),
            0,
            "unknown density: everything"
        );
    }

    #[test]
    fn a_temporal_offset_sharpens_only_the_maps_sampled_with_it() {
        let pixel = 2.0 / 1080.0;
        let levels = |offset| {
            slot_pixel_metres(pixel, offset).map(|pixel| needed_level(2048, 1.0, 4.0, pixel))
        };
        assert_eq!(levels(0.0), [2; 5]);
        assert_eq!(levels(-1.0), [1, 1, 2, 2, 2]);
        assert_eq!(levels(1.0), [2; 5], "a coarser offset asks for no less");
    }

    #[test]
    fn uv_density_is_texture_coordinates_per_metre() {
        let v = |x: f32, y: f32, u: f32, w: f32| super::super::Vertex3D {
            position: [x, y, 0.0],
            uv: [u, w],
            ..Default::default()
        };
        // a 2 m square showing the texture once: half a coordinate per metre
        let quad = [
            v(0., 0., 0., 0.),
            v(2., 0., 1., 0.),
            v(2., 2., 1., 1.),
            v(0., 2., 0., 1.),
        ];
        let indices = [0, 1, 2, 0, 2, 3];
        assert!((uv_density(&quad, &indices) - 0.5).abs() < 1e-5);
        let flat = [
            v(0., 0., 0., 0.),
            v(2., 0., 0., 0.),
            v(2., 2., 0., 0.),
            v(0., 2., 0., 0.),
        ];
        assert_eq!(uv_density(&flat, &indices), 0.0);
    }

    #[test]
    fn a_ceiling_caps_the_level() {
        assert_eq!(ceiling_level(8192, 0), 0);
        assert_eq!(ceiling_level(8192, 2048), 2);
        assert_eq!(ceiling_level(1024, 2048), 0);
        assert_eq!(ceiling_level(4096, 1000), 3);
    }

    #[test]
    fn the_worker_reads_a_level_chain_from_its_place_in_a_file() {
        let whole = image(1024);
        let ktx2 = whole.to_ktx2().unwrap();
        let path = std::env::temp_dir().join(format!(
            "bloom_stream_test_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        // the image sits after other bytes, as inside a GLB
        let mut file = vec![0xEEu8; 37];
        file.extend_from_slice(&ktx2);
        file.extend_from_slice(&[0xEE; 11]);
        std::fs::write(&path, &file).unwrap();
        let source = StreamSource {
            path: path.clone(),
            offset: 37,
            length: ktx2.len() as u64,
            top_level: 0,
        };
        let (level, tail) = load_levels(&source, 2).unwrap();
        assert_eq!((level, tail.width, tail.height), (2, 256, 256));
        assert_eq!(tail.levels[0], whole.levels[2]);
        // under a size cap level 0 is the first level that fits
        let capped = StreamSource {
            top_level: 1,
            ..source.clone()
        };
        for (asked, dim) in [(0, 512), (2, 128)] {
            let (level, tail) = load_levels(&capped, asked).unwrap();
            assert_eq!((level, tail.width), (asked, dim));
            assert_eq!(tail.levels[..], whole.levels[1 + asked as usize..]);
        }

        let reader = LevelReader::start().expect("threads on native targets");
        reader.requests.send((9, source.clone(), 1)).unwrap();
        let missing = StreamSource {
            path: path.with_extension("gone"),
            ..source
        };
        reader.requests.send((10, missing, 0)).unwrap();
        let wait = std::time::Duration::from_secs(20);
        let (slot, level, image) = reader.results.recv_timeout(wait).unwrap();
        assert_eq!((slot, level, image.map(|i| i.width)), (9, 1, Some(512)));
        let (slot, _, image) = reader.results.recv_timeout(wait).unwrap();
        assert_eq!(
            (slot, image.is_none()),
            (10, true),
            "an unreadable file is reported"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_streamed_base_level_is_whole_blocks() {
        assert_eq!(block_aligned_level(&image(2048), 3), Some(3));
        // 1032 px: level 3 would be 129 px, not whole 4 px blocks; level 1 (516) is
        let mut odd = image(1024);
        odd.width = 1032;
        odd.height = 1032;
        assert_eq!(block_aligned_level(&odd, 3), Some(1));
        // 1030 px: level 3 (128 px) is whole blocks, but level 0 is not
        odd.width = 1030;
        odd.height = 1030;
        assert_eq!(block_aligned_level(&odd, 3), None);
    }

    #[test]
    fn only_a_texture_whose_levels_are_all_whole_blocks_is_streamed() {
        assert!(every_level_is_whole_blocks(&image(2048), 3));
        // 4100 px: level 0 is whole blocks, level 1 (2050 px) is not
        let mut odd = image(4096);
        odd.width = 4100;
        odd.height = 4100;
        assert!(!every_level_is_whole_blocks(&odd, 4));
    }

    #[test]
    fn a_sub_image_is_the_tail_of_the_chain() {
        let whole = image(2048);
        let small = sub_image(&whole, 3);
        assert_eq!((small.width, small.height), (256, 256));
        assert_eq!(small.levels.len(), whole.levels.len() - 3);
        assert_eq!(small.levels[0], whole.levels[3]);
        // and it survives a trip through the container, as a re-read does
        let again = CompressedImage::from_ktx2(&small.to_ktx2().unwrap()).unwrap();
        assert_eq!(again.levels, small.levels);
        // the floor chain of a 2048² texture is a sixty-fourth of the whole
        let bytes = |i: &CompressedImage| i.levels.iter().map(Vec::len).sum::<usize>();
        assert!(bytes(&small) * 60 < bytes(&whole));
    }

    #[test]
    fn a_glb_view_maps_to_its_place_in_the_file() {
        let json = b"{\"a\":1}  "; // 8 bytes, as chunks are padded to 4
        let json = &json[..8];
        let bin = [7u8; 16];
        let mut file = Vec::new();
        file.extend_from_slice(b"glTF");
        file.extend_from_slice(&2u32.to_le_bytes());
        file.extend_from_slice(&((12 + 8 + json.len() + 8 + bin.len()) as u32).to_le_bytes());
        file.extend_from_slice(&(json.len() as u32).to_le_bytes());
        file.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        file.extend_from_slice(json);
        file.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        file.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        file.extend_from_slice(&bin);
        assert_eq!(glb_view_file_range(&file, 4, 8), Some((40, 8)));
        assert_eq!(glb_view_file_range(&file, 12, 8), None, "past the chunk");
        assert_eq!(glb_view_file_range(b"not a glb at all....", 0, 4), None);
    }
}

#[cfg(all(test, feature = "models3d", not(target_arch = "wasm32")))]
impl StreamedTexture {
    pub(super) fn test_entry() -> Self {
        Self {
            source: StreamSource {
                path: PathBuf::new(),
                offset: 0,
                length: 0,
                top_level: 0,
            },
            resident_level: 3,
            floor_level: 3,
            is_normal: false,
            srgb: true,
            chain_bytes: vec![4096, 1024, 256, 64],
            full_dim: 2048,
            wanted: u32::MAX,
            figure: false,
            kind: plan::Kind::Unseen,
            planned: 3,
            peak: plan::Peak::default(),
            pending: None,
            surplus_ticks: 0,
            unseen_ticks: 0,
            asked: None,
        }
    }

    pub(super) fn was_requested(&self) -> bool {
        self.wanted != u32::MAX
    }
}
