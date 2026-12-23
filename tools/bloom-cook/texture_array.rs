//! `texture-array`: the layers of a 2D array (a terrain's ground textures, say), block-compressed
//! with every mip, one KTX2 file per block family: `<out>.bc.ktx2` and `<out>.astc.ktx2`.
//!
//! The game names `<out>`, and the engine takes the file its device can sample. A package for one
//! platform needs only that platform's family. A web package must ship both, since the browser's
//! device decides.
//!
//! Both families are 4x4 blocks of 16 bytes, a quarter of RGBA8.
//! Normals are best cooked as x and y alone (`--normal-xy`): four channels share a block's bits.
//!
//! Normals are made length 1 before anything else.
//!
//! Colour mips are averaged in linear light, normal mips are renormalised, and alpha is averaged by
//! itself, so a height or a roughness kept there survives.
//!
//! `--hdr` cooks layers with values past 1 as half floats instead (`texture_array_hdr.rs`): BC6H in
//! the BC file, `<out>.astc-hdr.ktx2` and `<out>.rgba16f.ktx2`. The arrays the engine builds from raw
//! images average the stored bytes, so a distant surface looks slightly different, colour a little
//! brighter.

use crate::geometry_cook::write_atomically;
use bloom_shared::compressed_texture::{BlockFormat, CompressedArray};
use bloom_shared::renderer::material_system::MAX_TEXTURE_ARRAY_LAYERS;
use image::RgbaImage;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

const BLOCK: u32 = 4;
pub(crate) const BC7: BlockFormat = BlockFormat::Bc7;
pub(crate) const ASTC: BlockFormat = BlockFormat::Astc {
    width: BLOCK as u8,
    height: BLOCK as u8,
};

/// The smallest x of a normal in ASTC's two-channel layout, of 255.
const LOWEST_X: u8 = 2;
/// Normals shorter than this on average were not made by a tool that keeps them at 1.
const SHORT_NORMALS: f64 = 0.98;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind {
    /// sRGB colour.
    Color,
    /// Linear data.
    Data,
    /// Directions, linear, and whatever is in alpha.
    Normal,
    /// x and y of directions, linear. A shader rebuilds z.
    NormalXy,
}

#[derive(Clone, Copy)]
pub(crate) struct Quality {
    bc: image_dds::Quality,
    astc: ctt_astcenc::Preset,
}

impl Quality {
    pub(crate) fn named(name: &str) -> Option<Self> {
        use ctt_astcenc::Preset;
        use image_dds::Quality as Bc;
        let (bc, astc) = match name {
            "fast" => (Bc::Fast, Preset::Fast),
            "medium" => (Bc::Normal, Preset::Medium),
            "thorough" => (Bc::Slow, Preset::Thorough),
            "exhaustive" => (Bc::Slow, Preset::Exhaustive),
            _ => return None,
        };
        Some(Self { bc, astc })
    }
}

struct Options {
    layers: Vec<PathBuf>,
    kind: Kind,
    /// Values past 1, as half floats (`--hdr`).
    hdr: bool,
    /// Named with `--family`; else every family of the kind.
    families: Option<Vec<BlockFormat>>,
    quality: Quality,
}

/// `rgba16f`, a family of HDR arrays only.
use crate::texture_array_hdr::RGBA16F;

impl Options {
    /// The formats to write: `bc` and `astc` are BC7 and ASTC 4x4, or with `--hdr` BC6H and ASTC
    /// HDR 4x4; `rgba16f` is for `--hdr` only.
    fn formats(&self) -> Result<Vec<BlockFormat>, String> {
        use crate::texture_array_hdr::{ASTC_HDR, BC6H};
        let named = self.families.clone();
        if !self.hdr {
            let families = named.unwrap_or_else(|| vec![BC7, ASTC]);
            if families.contains(&RGBA16F) {
                return Err("--family rgba16f is for --hdr arrays".to_string());
            }
            return Ok(families);
        }
        let families = named.unwrap_or_else(|| vec![BC7, ASTC, RGBA16F]);
        Ok(families
            .into_iter()
            .map(|family| match family {
                BC7 => BC6H,
                ASTC => ASTC_HDR,
                other => other,
            })
            .collect())
    }
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        layers: Vec::new(),
        kind: Kind::Color,
        hdr: false,
        families: None,
        quality: Quality::named("thorough").expect("a name of the list"),
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--linear" | "--normal" | "--normal-xy" | "--hdr"
                if options.kind != Kind::Color || options.hdr =>
            {
                return Err("--linear, --normal, --normal-xy and --hdr: one, once".to_string());
            }
            "--hdr" => options.hdr = true,
            "--linear" => options.kind = Kind::Data,
            "--normal" => options.kind = Kind::Normal,
            "--normal-xy" => options.kind = Kind::NormalXy,
            "--family" => {
                let families = value()?
                    .split(',')
                    .map(|name| match name {
                        "bc" => Ok(BC7),
                        "astc" => Ok(ASTC),
                        "rgba16f" => Ok(RGBA16F),
                        other => Err(format!(
                            "unknown --family {other:?}: bc, astc, and with --hdr rgba16f"
                        )),
                    })
                    .collect::<Result<_, _>>()?;
                options.families = Some(families);
            }
            "--quality" => {
                let name = value()?;
                options.quality =
                    Quality::named(name).ok_or_else(|| format!("unknown --quality {name:?}"))?;
            }
            flag if flag.starts_with("--") => {
                return Err(format!("unknown texture-array flag {flag:?}"));
            }
            path => options.layers.push(PathBuf::from(path)),
        }
    }
    Ok(options)
}

pub(crate) fn texture_array_command(output: &Path, args: &[String]) -> Result<String, String> {
    if output.extension().is_some_and(|ending| ending == "ktx2") {
        return Err("the output is a name without an ending: each family's is added".to_string());
    }
    let options = parse(args)?;
    let families = options.formats()?;
    if options.hdr {
        let quality = (options.quality.bc, options.quality.astc);
        return crate::texture_array_hdr::command(output, &options.layers, &families, quality);
    }
    let mut layers = Vec::with_capacity(options.layers.len());
    for path in &options.layers {
        let bytes =
            std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
        let image = image::load_from_memory(&bytes)
            .map_err(|error| format!("decode {}: {error}", path.display()))?;
        layers.push(image.to_rgba8());
    }
    let mut report = Vec::new();
    for &family in &families {
        let cooked = cook(&layers, options.kind, family, options.quality)?;
        let mut path = output.as_os_str().to_owned();
        path.push(family.file_suffix());
        let path = PathBuf::from(path);
        let file = cooked
            .array
            .to_ktx2()
            .ok_or_else(|| format!("{}: cannot serialise KTX2", path.display()))?;
        write_atomically(&path, &file)?;
        let bytes: usize = cooked.array.levels.iter().map(Vec::len).sum();
        report.push(format!(
            "{}: {} layers of {}x{}, {} mips, {} in {}, {:.1} MiB on the GPU",
            path.display(),
            cooked.array.layers,
            cooked.array.width,
            cooked.array.height,
            cooked.array.levels.len(),
            match options.kind {
                Kind::Color => "sRGB colour",
                Kind::Data => "linear data",
                Kind::Normal => "normals",
                Kind::NormalXy => "normals as x and y",
            },
            match cooked.array.format {
                BlockFormat::Bc5 => "BC5",
                BlockFormat::Astc { .. } => "ASTC 4x4",
                _ => "BC7",
            },
            bytes as f64 / f64::from(1 << 20),
        ));
        for (path, error) in options.layers.iter().zip(&cooked.errors) {
            report.push(format!("  {}: {error}", path.display()));
        }
    }
    Ok(report.join("\n"))
}

struct Cooked {
    array: CompressedArray,
    /// Each layer's error at level zero, against its source.
    errors: Vec<String>,
}

fn cook(
    layers: &[RgbaImage],
    kind: Kind,
    family: BlockFormat,
    quality: Quality,
) -> Result<Cooked, String> {
    let first = layers.first().ok_or("a texture array needs a layer")?;
    let (width, height) = first.dimensions();
    if layers.len() > MAX_TEXTURE_ARRAY_LAYERS as usize {
        return Err(format!(
            "{} layers, and an array has at most {MAX_TEXTURE_ARRAY_LAYERS}",
            layers.len()
        ));
    }
    for (index, layer) in layers.iter().enumerate() {
        if layer.dimensions() != (width, height) {
            let (other_width, other_height) = layer.dimensions();
            return Err(format!(
                "layer {index} is {other_width}x{other_height}, and layer 0 {width}x{height}: \
                 all layers have one size"
            ));
        }
    }
    // Direct3D 12 and WebGPU make no compressed texture of another size.
    if width == 0 || height == 0 || width % BLOCK != 0 || height % BLOCK != 0 {
        return Err(format!(
            "layers of {width}x{height}: a compressed array's sides are multiples of {BLOCK}"
        ));
    }
    let format = self::format(kind, family);
    let mut levels: Vec<Vec<u8>> = Vec::new();
    let mut errors = Vec::with_capacity(layers.len());
    for layer in layers {
        let (layer, length) = match kind {
            Kind::Normal | Kind::NormalXy => {
                let (layer, length) = unit_normals(layer);
                (Cow::Owned(layer), length)
            }
            _ => (Cow::Borrowed(layer), 1.0),
        };
        let (mut blocks_made, mut blocks_again) = (0, 0);
        for (level, (texels, (width, height))) in mips(&layer, kind).into_iter().enumerate() {
            let (blocks, again) = encode(&texels, width, height, kind, format, quality)?;
            blocks_made += blocks.len() / 16;
            blocks_again += again;
            if level == 0 {
                let decoded = decode(&blocks, width, height, format)?;
                errors.push(error(&texels, &decoded, kind));
            }
            if levels.len() == level {
                levels.push(Vec::with_capacity(blocks.len() * layers.len()));
            }
            levels[level].extend_from_slice(&blocks);
        }
        let report = errors.last_mut().expect("level zero was there");
        if blocks_again > 0 {
            *report += &format!(
                "; {blocks_again} of {blocks_made} blocks encoded again to keep their smallest x \
                 above 0"
            );
        }
        if length < SHORT_NORMALS {
            *report += &format!(
                "; WARNING: its normals are {length:.2} long on average, not 1, and were made 1. \
                 Were they scaled down or blended? Their slopes may be wrong"
            );
        }
    }
    Ok(Cooked {
        array: CompressedArray {
            format,
            width,
            height,
            srgb: kind == Kind::Color,
            layers: layers.len() as u32,
            levels,
        },
        errors,
    })
}

/// The layer with every normal at length 1, and how long they were on average. A map that was scaled
/// down without this holds shorter ones, and a z rebuilt from such an x and y is too large.
fn unit_normals(layer: &RgbaImage) -> (RgbaImage, f64) {
    let mut out = layer.clone();
    let mut sum = 0.0;
    for texel in out.pixels_mut() {
        let normal = [0, 1, 2].map(|c| f64::from(texel[c]) * 2.0 / 255.0 - 1.0);
        let length = normal.iter().map(|c| c * c).sum::<f64>().sqrt();
        sum += length;
        // Grey is no direction: straight up.
        let normal = if length < 0.1 {
            [0.0, 0.0, 1.0]
        } else {
            normal.map(|c| c / length)
        };
        for (to, c) in texel.0.iter_mut().zip(normal) {
            *to = ((c * 0.5 + 0.5) * 255.0).round() as u8;
        }
    }
    let count = f64::from(layer.width()) * f64::from(layer.height());
    (out, sum / count)
}

/// Every level of one layer, RGBA8, with its size.
fn mips(layer: &RgbaImage, kind: Kind) -> Vec<(Vec<u8>, (u32, u32))> {
    let (width, height) = layer.dimensions();
    let (mut chain, count) = bloom_shared::renderer::build_cooked_color_mip_chain(
        width,
        height,
        layer.as_raw(),
        None,
        kind == Kind::Color,
    );
    if matches!(kind, Kind::Normal | Kind::NormalXy) {
        // The directions of the normal chain, and the alpha of the plain one: the normal chain
        // keeps its variance there, which no reader of an array asks for.
        let (directions, _) = crate::texture_cook::build_normal_mip_chain(layer);
        for (texel, direction) in chain
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(directions.as_chunks::<4>().0)
        {
            texel[..3].copy_from_slice(&direction[..3]);
        }
    }
    let mut at = 0;
    (0..count)
        .map(|level| {
            let size = ((width >> level).max(1), (height >> level).max(1));
            let bytes = size.0 as usize * size.1 as usize * 4;
            let texels = chain[at..at + bytes].to_vec();
            at += bytes;
            (texels, size)
        })
        .collect()
}

/// What a block family stores `kind` as.
fn format(kind: Kind, family: BlockFormat) -> BlockFormat {
    match (kind, family) {
        (Kind::NormalXy, BC7) => BlockFormat::Bc5,
        _ => family,
    }
}

/// Impostor levels carry visibility, so the rasterizer owns the mip chain.
/// Stack block-aligned layers to amortize ASTC context creation. Padding
/// each layer separately keeps even the 1x1 tail independent.
pub(crate) fn encode_views(
    rgba: &[u8],
    size: u32,
    layers: u32,
    srgb: bool,
    format: BlockFormat,
) -> Result<CompressedArray, String> {
    let kind = if srgb { Kind::Color } else { Kind::Data };
    let quality = Quality::named("medium").unwrap();
    let mut levels = Vec::new();
    let stride = rgba.len() / layers as usize;
    let mut offset = 0;
    for mip in 0..=size.ilog2() {
        let w = size >> mip;
        let width = w.next_multiple_of(BLOCK);
        let len = (w * w * 4) as usize;
        let mut slab = Vec::with_capacity((layers * width * width * 4) as usize);
        for layer in rgba.chunks_exact(stride) {
            let view = &layer[offset..offset + len];
            if w == width {
                slab.extend_from_slice(view);
            } else {
                slab.extend(whole_blocks(view, w, w).0);
            }
        }
        // The ASTC context already distributes blocks. The BC encoder
        // is single-threaded, so give each worker whole rows of layers.
        let workers = if format == BC7 && w >= 32 {
            std::thread::available_parallelism().map_or(1, |n| n.get().min(8) as u32)
        } else {
            1
        };
        let batch = (layers.div_ceil(workers) * width * width * 4) as usize;
        let blocks = std::thread::scope(|scope| {
            let jobs: Vec<_> = slab
                .chunks(batch)
                .map(|part| {
                    scope.spawn(move || {
                        let height = part.len() as u32 / (width * 4);
                        encode(part, width, height, kind, format, quality)
                    })
                })
                .collect();
            let mut level = Vec::new();
            for job in jobs {
                level.extend(job.join().map_err(|_| "array encoder failed")??.0);
            }
            Ok::<_, String>(level)
        })?;
        levels.push(blocks);
        offset += len;
    }
    Ok(CompressedArray {
        format,
        width: size,
        height: size,
        layers,
        srgb,
        levels,
    })
}

/// The blocks, and how many of them had to be encoded again (`encode_astc_xy`).
fn encode(
    texels: &[u8],
    width: u32,
    height: u32,
    kind: Kind,
    format: BlockFormat,
    quality: Quality,
) -> Result<(Vec<u8>, usize), String> {
    let image_format = match format {
        BlockFormat::Astc { .. } => {
            let profile = match kind {
                Kind::NormalXy => return encode_astc_xy(texels, width, height, quality.astc),
                Kind::Color => ctt_astcenc::Profile::LdrSrgb,
                Kind::Data | Kind::Normal => ctt_astcenc::Profile::Ldr,
            };
            let block = (BLOCK as u8, BLOCK as u8);
            return crate::glb_compress::encode_level(
                texels,
                width,
                height,
                block,
                quality.astc,
                profile,
                false,
            )
            .map(|blocks| (blocks, 0));
        }
        // The blocks are the same bytes for the sRGB format: the container says which it is.
        BlockFormat::Bc7 => image_dds::ImageFormat::BC7RgbaUnorm,
        BlockFormat::Bc5 => image_dds::ImageFormat::BC5RgUnorm,
        other => return Err(format!("{other:?}: HDR formats are cooked with --hdr")),
    };
    let (padded, width, height) = whole_blocks(texels, width, height);
    image_dds::SurfaceRgba8 {
        width,
        height,
        depth: 1,
        layers: 1,
        mipmaps: 1,
        data: padded,
    }
    .encode(image_format, quality.bc, image_dds::Mipmaps::Disabled)
    .map(|surface| (surface.data, 0))
    .map_err(|error| format!("{image_format:?} encoder: {error}"))
}

/// One square level of colour or data as 4x4 blocks. The BC7 encoder runs on one thread, so rows of
/// blocks are shared out.
pub(crate) fn encode_square(
    texels: &[u8],
    edge: u32,
    srgb: bool,
    format: BlockFormat,
    quality: Quality,
) -> Result<Vec<u8>, String> {
    let kind = if srgb { Kind::Color } else { Kind::Data };
    if format != BC7 || edge < 64 {
        return Ok(encode(texels, edge, edge, kind, format, quality)?.0);
    }
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(8) as u32);
    let rows = (edge / BLOCK).div_ceil(workers) * BLOCK;
    std::thread::scope(|scope| {
        let bands: Vec<_> = texels
            .chunks((rows * edge * 4) as usize)
            .map(|band| {
                let height = band.len() as u32 / (edge * 4);
                scope.spawn(move || encode(band, edge, height, kind, format, quality))
            })
            .collect();
        let mut blocks = Vec::with_capacity(format.level_bytes(edge, edge));
        for band in bands {
            blocks.extend(band.join().map_err(|_| "the encoder stopped")??.0);
        }
        Ok(blocks)
    })
}

/// x in red, green and blue, and y in alpha. A shader knows this layout from BC5's by its blue, which
/// is never 0 here (shaders/common/normal_xy.wgsl): x starts a little above 0, and a block where the
/// encoder rounded one away is encoded again with a larger smallest x of its own.
fn encode_astc_xy(
    texels: &[u8],
    width: u32,
    height: u32,
    preset: ctt_astcenc::Preset,
) -> Result<(Vec<u8>, usize), String> {
    const TEXELS: usize = (BLOCK * BLOCK) as usize;
    let encode = |texels: &[[u8; 4]], width, height| {
        crate::glb_compress::encode_level(
            texels.as_flattened(),
            width,
            height,
            (BLOCK as u8, BLOCK as u8),
            preset,
            ctt_astcenc::Profile::Ldr,
            true,
        )
    };
    // The texels that fill the last blocks count too.
    let (padded, width, height) = whole_blocks(texels, width, height);
    let source: Vec<[u8; 4]> = padded
        .as_chunks::<4>()
        .0
        .iter()
        .map(|[x, y, _, _]| {
            let x = *x.max(&LOWEST_X);
            [x, x, x, *y]
        })
        .collect();
    let mut blocks = encode(&source, width, height)?;
    let decoded = decode(&blocks, width, height, ASTC)?;
    let decoded = decoded.as_chunks::<4>().0;
    let place = |block: usize, texel: usize| {
        let (across, side) = ((width / BLOCK) as usize, BLOCK as usize);
        let (x, y) = (block % across, block / across);
        (y * side + texel / side) * width as usize + x * side + texel % side
    };
    let has_zero = |texels: &[[u8; 4]]| texels.iter().any(|texel| texel[2] == 0);
    let again: Vec<usize> = (0..blocks.len() / 16)
        .filter(|block| {
            has_zero(&std::array::from_fn::<_, TEXELS, _>(|i| {
                decoded[place(*block, i)]
            }))
        })
        .collect();
    if again.is_empty() {
        return Ok((blocks, 0));
    }
    // Only those, one below the other, so that a block's texels follow each other.
    let mut column = Vec::with_capacity(again.len() * TEXELS);
    for &block in &again {
        column.extend((0..TEXELS).map(|texel| source[place(block, texel)]));
    }
    let wanted = column.as_chunks::<TEXELS>().0;
    let off = |a: &[[u8; 4]; TEXELS], b: &[[u8; 4]; TEXELS]| -> u32 {
        let squared = |a: u8, b: u8| u32::from(a.abs_diff(b)).pow(2);
        let texels = a.iter().zip(b);
        texels
            .map(|(a, b)| squared(a[0], b[0]) + squared(a[3], b[3]))
            .sum()
    };
    // One colour for the whole block cannot fail.
    let mut best: Vec<([u8; 16], u32)> = wanted
        .iter()
        .map(|texels| {
            let mean = [0, 1, 2, 3].map(|c| {
                let sum: usize = texels.iter().map(|texel| usize::from(texel[c])).sum();
                ((sum + TEXELS / 2) / TEXELS) as u8
            });
            (one_colour(mean), off(&[mean; TEXELS], texels))
        })
        .collect();
    let column_height = BLOCK * again.len() as u32;
    for lowest in [4, 8, 16, 32, 64] {
        let raised: Vec<[u8; 4]> = column
            .iter()
            .map(|[x, _, _, y]| {
                let x = *x.max(&lowest);
                [x, x, x, *y]
            })
            .collect();
        let tried = encode(&raised, BLOCK, column_height)?;
        let decoded = decode(&tried, BLOCK, column_height, ASTC)?;
        let decoded = decoded.as_chunks::<4>().0.as_chunks::<TEXELS>().0;
        let tried = tried.as_chunks::<16>().0.iter().zip(decoded);
        for ((block, texels), (wanted, best)) in tried.zip(wanted.iter().zip(&mut best)) {
            let difference = off(texels, wanted);
            if difference < best.1 && !has_zero(texels) {
                *best = (*block, difference);
            }
        }
    }
    for (block, (bytes, _)) in again.iter().zip(&best) {
        blocks[block * 16..][..16].copy_from_slice(bytes);
    }
    Ok((blocks, again.len()))
}

/// The ASTC block of one colour: a void extent, 8 bits a channel widened to its 16.
fn one_colour(texel: [u8; 4]) -> [u8; 16] {
    let mut block = [0xFF; 16];
    (block[0], block[1]) = (0xFC, 0xFD);
    for (at, channel) in texel.into_iter().enumerate() {
        block[8 + at * 2..][..2].copy_from_slice(&[channel; 2]);
    }
    block
}

/// `texels` with its last column and row repeated up to whole blocks. The BC7 encoder pads a mip
/// smaller than a block with black, which its colours would then be fitted to.
fn whole_blocks(texels: &[u8], width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    let (to_width, to_height) = (
        width.next_multiple_of(BLOCK),
        height.next_multiple_of(BLOCK),
    );
    if (to_width, to_height) == (width, height) {
        return (texels.to_vec(), width, height);
    }
    let mut out = Vec::with_capacity(to_width as usize * to_height as usize * 4);
    for y in 0..to_height {
        for x in 0..to_width {
            let (x, y) = (x.min(width - 1) as usize, y.min(height - 1) as usize);
            let at = (y * width as usize + x) * 4;
            out.extend_from_slice(&texels[at..at + 4]);
        }
    }
    (out, to_width, to_height)
}

pub(crate) fn decode(
    blocks: &[u8],
    width: u32,
    height: u32,
    format: BlockFormat,
) -> Result<Vec<u8>, String> {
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
        .map(|surface| surface.data)
        .map_err(|error| format!("{image_format:?} decoder: {error}"))
    };
    match format {
        BlockFormat::Bc7 => bc(image_dds::ImageFormat::BC7RgbaUnorm),
        BlockFormat::Bc5 => bc(image_dds::ImageFormat::BC5RgUnorm),
        BlockFormat::Bc6hUfloat | BlockFormat::AstcHdr { .. } | BlockFormat::Rgba16Float => Err(
            format!("{format:?}: HDR formats are decoded by texture_array_hdr.rs"),
        ),
        BlockFormat::Astc {
            width: w,
            height: h,
        } => {
            let row = width as usize * 4;
            let mut out = vec![0u8; row * height as usize];
            astc_decode::astc_decode(
                blocks,
                width,
                height,
                astc_decode::Footprint::new(u32::from(w), u32::from(h)),
                |x, y, texel| {
                    let at = y as usize * row + x as usize * 4;
                    out[at..at + 4].copy_from_slice(&texel);
                },
            )
            .map_err(|error| format!("ASTC decoder: {error}"))?;
            Ok(out)
        }
    }
}

/// How far `decoded` is from `source`: an angle for normals, a ratio of signal to noise for the rest.
fn error(source: &[u8], decoded: &[u8], kind: Kind) -> String {
    let pairs = || {
        source
            .as_chunks::<4>()
            .0
            .iter()
            .zip(decoded.as_chunks::<4>().0)
    };
    let alpha = source
        .as_chunks::<4>()
        .0
        .iter()
        .any(|texel| texel[3] != 255);
    let psnr = |channels: std::ops::Range<usize>| {
        let count = (source.len() / 4 * channels.len()) as f64;
        let squared: f64 = pairs()
            .flat_map(|(a, b)| channels.clone().map(move |c| (a[c], b[c])))
            .map(|(a, b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        10.0 * (255.0 * 255.0 * count / squared).log10()
    };
    let mut out = match kind {
        Kind::Color | Kind::Data => format!("PSNR {:.1} dB", psnr(0..3)),
        Kind::Normal | Kind::NormalXy => {
            let stored = |texel| match kind {
                Kind::NormalXy => rebuilt(texel),
                _ => direction(texel),
            };
            let mut angles: Vec<f64> = pairs()
                .map(|(a, b)| angle(direction(a), stored(b)))
                .collect();
            angles.sort_by(f64::total_cmp);
            let mean = angles.iter().sum::<f64>() / angles.len() as f64;
            format!(
                "normals off by {mean:.2} degrees on average, {:.2} for the worst hundredth, \
                 {:.2} at most",
                angles[angles.len() * 99 / 100],
                angles[angles.len() - 1],
            )
        }
    };
    if alpha && kind == Kind::NormalXy {
        out += "; its alpha is dropped";
    } else if alpha {
        out += &format!(", alpha PSNR {:.1} dB", psnr(3..4));
    }
    out
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let length = v.iter().map(|c| c * c).sum::<f64>().sqrt().max(1e-6);
    v.map(|c| c / length)
}

/// The direction a normal map's texel stores.
fn direction(texel: &[u8; 4]) -> [f64; 3] {
    unit([0, 1, 2].map(|c| f64::from(texel[c]) * 2.0 / 255.0 - 1.0))
}

/// `normal_from_xy` of shaders/common/normal_xy.wgsl.
fn rebuilt(texel: &[u8; 4]) -> [f64; 3] {
    let y = if texel[2] == 0 { texel[1] } else { texel[3] };
    let [x, y] = [texel[0], y].map(|c| f64::from(c) * 2.0 / 255.0 - 1.0);
    unit([x, y, (1.0 - x * x - y * y).max(0.0).sqrt()])
}

/// The angle between two directions, in degrees.
fn angle(a: [f64; 3], b: [f64; 3]) -> f64 {
    // From the chord: an arc cosine loses the small angles.
    let chord = (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>().sqrt();
    2.0 * (chord / 2.0).min(1.0).asin().to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fast() -> Quality {
        Quality::named("fast").unwrap()
    }

    fn flat(width: u32, height: u32, color: [u8; 4]) -> RgbaImage {
        RgbaImage::from_pixel(width, height, image::Rgba(color))
    }

    /// Every texel of a layer of a level, decoded.
    fn texels(array: &CompressedArray, level: usize, layer: u32) -> Vec<u8> {
        let (width, height) = (
            (array.width >> level).max(1),
            (array.height >> level).max(1),
        );
        let blocks = array.layer(level, layer).unwrap();
        decode(blocks, width, height, array.format).unwrap()
    }

    #[test]
    fn every_layer_keeps_its_colour_down_to_one_texel() {
        let colors = [[200, 40, 90, 255], [30, 180, 60, 255], [90, 90, 220, 128]];
        let layers = colors.map(|color| flat(16, 8, color));
        for family in [BC7, ASTC] {
            let cooked = cook(&layers, Kind::Color, family, fast()).unwrap();
            let file = cooked.array.to_ktx2().expect("serialises");
            let array = CompressedArray::from_ktx2(&file).expect("parses");
            assert_eq!((array.width, array.height, array.layers), (16, 8, 3));
            assert_eq!(array.levels.len(), 5, "16x8 down to 1x1");
            assert!(array.srgb);
            for level in 0..5 {
                for (layer, color) in colors.iter().enumerate() {
                    for texel in texels(&array, level, layer as u32).chunks_exact(4) {
                        let off = texel.iter().zip(color).map(|(a, b)| a.abs_diff(*b)).max();
                        assert!(
                            off <= Some(2),
                            "{family:?}, level {level}, layer {layer}: {texel:?}, not {color:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn normal_mips_are_directions_and_keep_the_alpha() {
        // Two directions side by side, 45 degrees to either side of z; alpha 64 and 192.
        let layer = RgbaImage::from_fn(8, 8, |x, _| match x % 2 {
            0 => image::Rgba([218, 128, 218, 64]),
            _ => image::Rgba([37, 128, 218, 192]),
        });
        let levels = mips(&layer, Kind::Normal);
        assert_eq!(levels.len(), 4);
        for (texels, size) in &levels[1..] {
            for texel in texels.as_chunks::<4>().0 {
                assert!(
                    angle(direction(texel), [0.0, 0.0, 1.0]) < 1.0,
                    "{size:?}: {texel:?} is not straight up at full length"
                );
                assert!(texel[2] >= 254, "{size:?}: {texel:?} was not renormalised");
                assert!(texel[3].abs_diff(128) <= 1, "{size:?}: alpha of {texel:?}");
            }
        }
        for family in [BC7, ASTC] {
            let cooked = cook(std::slice::from_ref(&layer), Kind::Normal, family, fast()).unwrap();
            assert!(!cooked.array.srgb);
            assert!(cooked.errors[0].contains("degrees"), "{:?}", cooked.errors);
        }
    }

    #[test]
    fn two_channel_normals_come_back_from_both_layouts() {
        // Slopes to every side, and the smallest x there is beside the largest.
        let layer = RgbaImage::from_fn(16, 16, |x, y| {
            let (x, y) = match (x / 4, y / 4) {
                (0, 0) => (-1.0, 0.0),
                (1, 0) => (1.0, 0.0),
                (x, y) => (f64::from(x) * 0.4 - 0.6, f64::from(y) * 0.4 - 0.6),
            };
            let z = (1.0 - x * x - y * y).max(0.0).sqrt();
            let [x, y, z] = unit([x, y, z]).map(|c| ((c * 0.5 + 0.5) * 255.0).round() as u8);
            image::Rgba([x, y, z, 77])
        });
        for (family, stored) in [(BC7, BlockFormat::Bc5), (ASTC, ASTC)] {
            let cooked =
                cook(std::slice::from_ref(&layer), Kind::NormalXy, family, fast()).unwrap();
            assert!(!cooked.array.srgb);
            assert_eq!(cooked.array.format, stored);
            assert!(
                cooked.errors[0].contains("alpha is dropped"),
                "{:?}",
                cooked.errors
            );
            let decoded = texels(&cooked.array, 0, 0);
            let pairs = layer.as_raw().as_chunks::<4>().0.iter();
            for (source, texel) in pairs.zip(decoded.as_chunks::<4>().0) {
                assert_eq!(
                    texel[2] == 0,
                    family == BC7,
                    "{family:?}: blue of {texel:?}"
                );
                // At x of -1 or 1, a step of x is 7 degrees.
                let off = angle(direction(source), rebuilt(texel));
                assert!(
                    off < 12.0,
                    "{family:?}: {texel:?} for {source:?}, {off} degrees"
                );
            }
            for level in 0..cooked.array.levels.len() {
                let blue = texels(&cooked.array, level, 0);
                let zero = blue.as_chunks::<4>().0.iter().any(|texel| texel[2] == 0);
                assert_eq!(zero, family == BC7, "{family:?}, level {level}");
            }
        }
    }

    /// Steep slopes with a lot of noise: half of them lean to -x, where the stored x is near 0.
    fn noisy_slopes(size: u32) -> RgbaImage {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f64 / f64::from(1 << 24)
        };
        RgbaImage::from_fn(size, size, |x, _| {
            let angle = if x % 8 < 4 {
                std::f64::consts::PI + (random() - 0.5) * 0.6
            } else {
                random() * std::f64::consts::TAU
            };
            let slope = 1.0 - 0.6 * random().powi(2);
            let (x, y) = (slope * angle.cos(), slope * angle.sin());
            let z = (1.0 - slope * slope).sqrt();
            image::Rgba([x, y, z, 1.0].map(|c| ((c * 0.5 + 0.5) * 255.0).round() as u8))
        })
    }

    #[test]
    fn noisy_steep_normals_keep_a_blue_and_only_their_own_blocks_pay() {
        let layer = noisy_slopes(64);
        let levels = mips(&layer, Kind::NormalXy);
        let mut again_in_all = 0;
        for (texels, (width, height)) in levels {
            let (blocks, again) =
                encode(&texels, width, height, Kind::NormalXy, ASTC, fast()).unwrap();
            again_in_all += again;
            let decoded = decode(&blocks, width, height, ASTC).unwrap();
            let zeros = decoded.as_chunks::<4>().0.iter().filter(|t| t[2] == 0);
            assert_eq!(zeros.count(), 0, "{width}x{height}");
        }
        println!("{again_in_all} blocks encoded again");
        assert!(again_in_all > 0, "this does not test the second encoding");
        let cooked = cook(&[layer], Kind::NormalXy, ASTC, fast()).unwrap();
        assert!(
            cooked.errors[0].contains("blocks encoded again"),
            "{:?}",
            cooked.errors
        );
    }

    #[test]
    fn a_block_of_one_colour_is_that_colour() {
        for color in [[2, 2, 2, 0], [2, 2, 2, 255], [131, 131, 131, 77]] {
            let decoded = decode(&one_colour(color), 4, 4, ASTC).unwrap();
            assert_eq!(decoded.as_chunks::<4>().0, [color; 16]);
        }
    }

    #[test]
    fn short_normals_are_made_whole_and_named() {
        // 30 degrees to the side, at 0.6 of its length, beside a grey that points nowhere.
        let short = [0.5 * 0.6, 0.0, 0.75f64.sqrt() * 0.6];
        let [x, y, z] = short.map(|c| ((c * 0.5 + 0.5) * 255.0).round() as u8);
        let layer = RgbaImage::from_fn(8, 8, |at, _| match at {
            0..4 => image::Rgba([x, y, z, 90]),
            _ => image::Rgba([128, 128, 128, 90]),
        });
        let (whole, length) = unit_normals(&layer);
        assert!((length - 0.3).abs() < 0.01, "{length}");
        assert_eq!(whole.get_pixel(7, 0).0[2..], [255, 90]);
        for family in [BC7, ASTC] {
            for kind in [Kind::Normal, Kind::NormalXy] {
                let cooked = cook(std::slice::from_ref(&layer), kind, family, fast()).unwrap();
                let texel = texels(&cooked.array, 0, 0).as_chunks::<4>().0[0];
                let stored = match kind {
                    Kind::NormalXy => rebuilt(&texel),
                    _ => direction(&texel),
                };
                let off = angle(stored, unit(short));
                assert!(off < 2.0, "{family:?}, {kind:?}: {texel:?}, {off} degrees");
                assert!(cooked.errors[0].contains("WARNING"), "{:?}", cooked.errors);
            }
        }
        let (_, length) = unit_normals(&noisy_slopes(16));
        assert!(length > 0.99, "whole normals count as short: {length}");
    }

    #[test]
    fn colour_mips_are_averaged_in_linear_light() {
        let layer = RgbaImage::from_fn(4, 4, |x, _| match x % 2 {
            0 => image::Rgba([0, 0, 0, 255]),
            _ => image::Rgba([255, 255, 255, 255]),
        });
        // Half the light is 188 as sRGB; as data, the bytes' own middle.
        assert!(mips(&layer, Kind::Color)[1].0[0].abs_diff(188) <= 1);
        assert!(mips(&layer, Kind::Data)[1].0[0].abs_diff(128) <= 1);
    }

    #[test]
    fn what_is_no_array_is_refused() {
        let refused = |layers: &[RgbaImage]| {
            cook(layers, Kind::Color, BC7, fast())
                .err()
                .expect("refused")
        };
        let grey = |width, height| flat(width, height, [128; 4]);
        assert!(refused(&[]).contains("needs a layer"));
        assert!(refused(&[grey(8, 8), grey(8, 4)]).contains("layer 1 is 8x4"));
        assert!(refused(&[grey(6, 8)]).contains("multiples of 4"));
        let many = vec![grey(4, 4); MAX_TEXTURE_ARRAY_LAYERS as usize + 1];
        assert!(refused(&many).contains("at most"));
    }

    #[test]
    fn flags_and_layers_are_told_apart() {
        let strings = |args: &[&str]| args.iter().map(|arg| arg.to_string()).collect::<Vec<_>>();
        let options = parse(&strings(&[
            "a.png", "--normal", "b.png", "--family", "astc",
        ]))
        .unwrap();
        assert_eq!(options.layers, [Path::new("a.png"), Path::new("b.png")]);
        assert_eq!(options.kind, Kind::Normal);
        assert_eq!(options.formats(), Ok(vec![ASTC]));
        assert_eq!(
            parse(&strings(&["a.png"])).unwrap().formats(),
            Ok(vec![BC7, ASTC])
        );
        // --hdr: BC6H, ASTC HDR and RGBA16F, or those named.
        use crate::texture_array_hdr::{ASTC_HDR, BC6H};
        let hdr = parse(&strings(&["a.exr", "--hdr"])).unwrap();
        assert_eq!(hdr.formats(), Ok(vec![BC6H, ASTC_HDR, RGBA16F]));
        let hdr = parse(&strings(&["--hdr", "--family", "bc,rgba16f"])).unwrap();
        assert_eq!(hdr.formats(), Ok(vec![BC6H, RGBA16F]));
        let ldr = parse(&strings(&["--family", "rgba16f"])).unwrap();
        assert!(ldr.formats().is_err());
        let kind = |args: &[&str]| parse(&strings(args)).map(|options| options.kind);
        assert_eq!(kind(&["--normal-xy"]), Ok(Kind::NormalXy));
        for wrong in [
            &["--normal", "--linear"][..],
            &["--normal", "--normal-xy"],
            &["--hdr", "--linear"],
            &["--normal", "--hdr"],
            &["--hdr", "--hdr"],
            &["--family", "etc"],
            &["--family"],
            &["--quality", "best"],
            &["--srgb"],
        ] {
            assert!(parse(&strings(wrong)).is_err(), "{wrong:?}");
        }
        assert!(texture_array_command(Path::new("ground.ktx2"), &strings(&["a.png"])).is_err());
    }
}
