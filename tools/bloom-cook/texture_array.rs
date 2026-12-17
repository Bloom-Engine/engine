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
//! Colour mips are averaged in linear light, normal mips are renormalised, and alpha is averaged by
//! itself, so a height or a roughness kept there survives. The arrays the engine builds from raw
//! images average the stored bytes, so a distant surface looks slightly different, colour a little
//! brighter.

use crate::geometry_cook::write_atomically;
use bloom_shared::compressed_texture::{BlockFormat, CompressedArray};
use bloom_shared::renderer::material_system::MAX_TEXTURE_ARRAY_LAYERS;
use image::RgbaImage;
use std::path::{Path, PathBuf};

const BLOCK: u32 = 4;
const BC7: BlockFormat = BlockFormat::Bc7;
const ASTC: BlockFormat = BlockFormat::Astc {
    width: BLOCK as u8,
    height: BLOCK as u8,
};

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
struct Quality {
    bc: image_dds::Quality,
    astc: ctt_astcenc::Preset,
}

impl Quality {
    fn named(name: &str) -> Option<Self> {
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
    families: Vec<BlockFormat>,
    quality: Quality,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        layers: Vec::new(),
        kind: Kind::Color,
        families: vec![BC7, ASTC],
        quality: Quality::named("thorough").expect("a name of the list"),
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--linear" | "--normal" | "--normal-xy" if options.kind != Kind::Color => {
                return Err("--linear, --normal and --normal-xy: one, once".to_string());
            }
            "--linear" => options.kind = Kind::Data,
            "--normal" => options.kind = Kind::Normal,
            "--normal-xy" => options.kind = Kind::NormalXy,
            "--family" => {
                options.families = value()?
                    .split(',')
                    .map(|name| match name {
                        "bc" => Ok(BC7),
                        "astc" => Ok(ASTC),
                        other => Err(format!("unknown --family {other:?}: bc, astc or bc,astc")),
                    })
                    .collect::<Result<_, _>>()?;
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
    let mut layers = Vec::with_capacity(options.layers.len());
    for path in &options.layers {
        let bytes =
            std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
        let image = image::load_from_memory(&bytes)
            .map_err(|error| format!("decode {}: {error}", path.display()))?;
        layers.push(image.to_rgba8());
    }
    let mut report = Vec::new();
    for &family in &options.families {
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
                BlockFormat::Bc7 => "BC7",
                BlockFormat::Astc { .. } => "ASTC 4x4",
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
        for (level, (texels, (width, height))) in mips(layer, kind).into_iter().enumerate() {
            let blocks = encode(&texels, width, height, kind, format, quality)?;
            if level == 0 {
                let decoded = decode(&blocks, width, height, format)?;
                errors.push(error(&texels, &decoded, kind));
            }
            if levels.len() == level {
                levels.push(Vec::with_capacity(blocks.len() * layers.len()));
            }
            levels[level].extend_from_slice(&blocks);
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

fn encode(
    texels: &[u8],
    width: u32,
    height: u32,
    kind: Kind,
    format: BlockFormat,
    quality: Quality,
) -> Result<Vec<u8>, String> {
    let image_format = match format {
        BlockFormat::Astc { .. } => {
            return encode_astc(texels, width, height, kind, quality.astc);
        }
        // The blocks are the same bytes for the sRGB format: the container says which it is.
        BlockFormat::Bc7 => image_dds::ImageFormat::BC7RgbaUnorm,
        BlockFormat::Bc5 => image_dds::ImageFormat::BC5RgUnorm,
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
    .map(|surface| surface.data)
    .map_err(|error| format!("{image_format:?} encoder: {error}"))
}

fn encode_astc(
    texels: &[u8],
    width: u32,
    height: u32,
    kind: Kind,
    preset: ctt_astcenc::Preset,
) -> Result<Vec<u8>, String> {
    let profile = match kind {
        Kind::Color => ctt_astcenc::Profile::LdrSrgb,
        _ => ctt_astcenc::Profile::Ldr,
    };
    let block = (BLOCK as u8, BLOCK as u8);
    if kind != Kind::NormalXy {
        return crate::glb_compress::encode_level(
            texels, width, height, block, preset, profile, false,
        );
    }
    // x in red, green and blue, and y in alpha. A shader knows this layout from BC5's by its blue,
    // which is never 0 here (shaders/common/normal_xy.wgsl): x starts a little above 0, and at more
    // if the encoder rounded one away.
    for lowest in [2, 4, 8, 16] {
        let swizzled: Vec<u8> = texels
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|[x, y, _, _]| {
                let x = *x.max(&lowest);
                [x, x, x, *y]
            })
            .collect();
        let blocks = crate::glb_compress::encode_level(
            &swizzled, width, height, block, preset, profile, true,
        )?;
        let decoded = decode(&blocks, width, height, ASTC)?;
        if decoded.as_chunks::<4>().0.iter().all(|texel| texel[2] > 0) {
            return Ok(blocks);
        }
    }
    Err("the ASTC encoder rounds the smallest x of a normal to 0".to_string())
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

fn decode(blocks: &[u8], width: u32, height: u32, format: BlockFormat) -> Result<Vec<u8>, String> {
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
            let cooked = cook(&[layer.clone()], Kind::Normal, family, fast()).unwrap();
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
            let cooked = cook(&[layer.clone()], Kind::NormalXy, family, fast()).unwrap();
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
        assert_eq!(options.families, [ASTC]);
        assert_eq!(parse(&strings(&["a.png"])).unwrap().families, [BC7, ASTC]);
        let kind = |args: &[&str]| parse(&strings(args)).map(|options| options.kind);
        assert_eq!(kind(&["--normal-xy"]), Ok(Kind::NormalXy));
        for wrong in [
            &["--normal", "--linear"][..],
            &["--normal", "--normal-xy"],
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
