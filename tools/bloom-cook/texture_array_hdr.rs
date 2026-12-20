//! `texture-array --hdr`: layers whose values go past 1, such as the lit rooms behind a building's
//! windows or a lightmap, as half floats with every mip (issue #837). One KTX2 file per family:
//!
//! - `<out>.bc.ktx2`: BC6H with unsigned half floats, 4x4 blocks of 16 bytes (desktop GPUs);
//! - `<out>.astc-hdr.ktx2`: ASTC HDR 4x4 (Apple6 GPUs and later, Android with the extension);
//! - `<out>.rgba16f.ktx2`: RGBA half floats, 8 bytes a texel, which every device samples.
//!
//! The engine takes the first its device samples, in that order. Ship RGBA16F for phones and TVs
//! without ASTC HDR, and for a web package (no browser has ASTC HDR).
//!
//! Sources: OpenEXR and Radiance HDR, read as linear values. An 8- or 16-bit image (PNG and the
//! rest) holds no value past 1, and is read as sRGB colour made linear: PNG has no float format.
//!
//! The layers are colour only: BC6H has no alpha, so every family stores 1 there, and the report
//! says when a source's alpha was not. Values below 0 (BC6H is unsigned) and past the largest half
//! float, 65504, are clamped; a NaN is 0. Mips are averaged in linear light.
//!
//! Both encoders are the ones the cooker already has: image_dds's (Intel's ISPC texture
//! compressor) for BC6H, and ARM's astcenc for ASTC HDR. The runtime only uploads, or decodes BC6H
//! on the CPU for a device without BC that was given no RGBA16F file.

use crate::geometry_cook::write_atomically;
use bloom_shared::compressed_texture::{BlockFormat, CompressedArray};
use bloom_shared::renderer::material_system::MAX_TEXTURE_ARRAY_LAYERS;
use half::f16;
use image::Rgba32FImage;
use std::path::{Path, PathBuf};

const BLOCK: u32 = 4;
pub(crate) const BC6H: BlockFormat = BlockFormat::Bc6hUfloat;
pub(crate) const ASTC_HDR: BlockFormat = BlockFormat::AstcHdr {
    width: BLOCK as u8,
    height: BLOCK as u8,
};
pub(crate) const RGBA16F: BlockFormat = BlockFormat::Rgba16Float;
/// The largest half float.
const HALF_MAX: f32 = 65504.0;

/// A source layer as linear RGBA floats, and whether it had an alpha below 1.
pub(crate) fn load(path: &Path) -> Result<(Rgba32FImage, bool), String> {
    let image = image::open(path).map_err(|error| format!("decode {}: {error}", path.display()))?;
    let float = matches!(
        image,
        image::DynamicImage::ImageRgb32F(_) | image::DynamicImage::ImageRgba32F(_)
    );
    let mut layer = image.to_rgba32f();
    if !float {
        for texel in layer.pixels_mut() {
            for c in &mut texel.0[..3] {
                *c = srgb_to_linear(*c);
            }
        }
    }
    let alpha = layer.pixels().any(|texel| texel[3] < 1.0);
    Ok((layer, alpha))
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// What BC6H unsigned can hold, for every family alike: 0 to the largest half, alpha 1.
fn stored(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, HALF_MAX)
    }
}

/// Every level of one layer, RGBA floats, with its size: 2x2 averages in linear light.
fn mips(layer: &Rgba32FImage) -> Vec<(Vec<f32>, (u32, u32))> {
    let (mut width, mut height) = layer.dimensions();
    let mut level: Vec<f32> = layer
        .as_raw()
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|texel| [stored(texel[0]), stored(texel[1]), stored(texel[2]), 1.0])
        .collect();
    let mut out = vec![(level.clone(), (width, height))];
    while width > 1 || height > 1 {
        let (w, h) = (width as usize, height as usize);
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let mut next = vec![0.0f32; nw * nh * 4];
        for y in 0..nh {
            let ys = [(y * 2).min(h - 1), (y * 2 + 1).min(h - 1)];
            for x in 0..nw {
                let xs = [(x * 2).min(w - 1), (x * 2 + 1).min(w - 1)];
                for c in 0..4 {
                    let sum: f32 = ys
                        .iter()
                        .flat_map(|y| xs.iter().map(move |x| (y * w + x) * 4 + c))
                        .map(|at| level[at])
                        .sum();
                    next[(y * nw + x) * 4 + c] = sum / 4.0;
                }
            }
        }
        (width, height) = (nw as u32, nh as u32);
        level = next;
        out.push((level.clone(), (width, height)));
    }
    out
}

/// `texels` with its last column and row repeated up to whole blocks.
fn whole_blocks(texels: &[f32], width: u32, height: u32) -> (Vec<f32>, u32, u32) {
    let (to_width, to_height) = (
        width.next_multiple_of(BLOCK),
        height.next_multiple_of(BLOCK),
    );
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

/// One level of one layer in `format`.
pub(crate) fn encode(
    texels: &[f32],
    width: u32,
    height: u32,
    format: BlockFormat,
    quality: (image_dds::Quality, ctt_astcenc::Preset),
) -> Result<Vec<u8>, String> {
    match format {
        BlockFormat::Rgba16Float => Ok(texels
            .iter()
            .flat_map(|value| f16::from_f32(*value).to_le_bytes())
            .collect()),
        BlockFormat::Bc6hUfloat => {
            let (padded, width, height) = whole_blocks(texels, width, height);
            image_dds::SurfaceRgba32Float {
                width,
                height,
                depth: 1,
                layers: 1,
                mipmaps: 1,
                data: &padded[..],
            }
            .encode(
                image_dds::ImageFormat::BC6hRgbUfloat,
                quality.0,
                image_dds::Mipmaps::Disabled,
            )
            .map(|surface| surface.data)
            .map_err(|error| format!("BC6H encoder: {error}"))
        }
        BlockFormat::AstcHdr { .. } => encode_astc_hdr(texels, width, height, quality.1),
        other => Err(format!("{other:?} is no HDR format")),
    }
}

/// ASTC HDR 4x4: HDR colour, LDR alpha (which is 1), as ARM recommends for HDR colour.
fn encode_astc_hdr(
    texels: &[f32],
    width: u32,
    height: u32,
    preset: ctt_astcenc::Preset,
) -> Result<Vec<u8>, String> {
    use ctt_astcenc::bindings::{astcenc_image, astcenc_type_ASTCENC_TYPE_F32};
    let failed = |error: ctt_astcenc::Error| format!("ASTC HDR encoder: {error:?}");
    let profile = ctt_astcenc::Profile::HdrRgbLdrA;
    let flags = ctt_astcenc::Flags::empty();
    let config =
        ctt_astcenc::config_init(profile, BLOCK, BLOCK, 1, preset, flags).map_err(failed)?;
    let mut context = ctt_astcenc::Context::new_parallel(&config).map_err(failed)?;
    let mut texels = texels.to_vec();
    let mut slices = [texels.as_mut_ptr().cast::<std::ffi::c_void>()];
    let mut image = astcenc_image {
        dim_x: width,
        dim_y: height,
        dim_z: 1,
        data_type: astcenc_type_ASTCENC_TYPE_F32,
        data: slices.as_mut_ptr(),
    };
    let mut blocks = vec![0u8; ASTC_HDR.level_bytes(width, height)];
    context
        .compress(&mut image, ctt_astcenc::Swizzle::IDENTITY, &mut blocks)
        .map_err(failed)?;
    Ok(blocks)
}

/// One level of one layer back to RGBA floats, to measure what was stored.
pub(crate) fn decode(
    bytes: &[u8],
    width: u32,
    height: u32,
    format: BlockFormat,
) -> Result<Vec<f32>, String> {
    match format {
        BlockFormat::Rgba16Float => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&half| f16::from_le_bytes(half).to_f32())
            .collect()),
        BlockFormat::Bc6hUfloat => image_dds::Surface {
            width,
            height,
            depth: 1,
            layers: 1,
            mipmaps: 1,
            image_format: image_dds::ImageFormat::BC6hRgbUfloat,
            data: bytes,
        }
        .decode_rgbaf32()
        .map(|surface| surface.data)
        .map_err(|error| format!("BC6H decoder: {error}")),
        BlockFormat::AstcHdr { .. } => {
            use ctt_astcenc::bindings::{astcenc_image, astcenc_type_ASTCENC_TYPE_F32};
            let failed = |error: ctt_astcenc::Error| format!("ASTC HDR decoder: {error:?}");
            let config = ctt_astcenc::config_init(
                ctt_astcenc::Profile::HdrRgbLdrA,
                BLOCK,
                BLOCK,
                1,
                ctt_astcenc::Preset::Fast,
                ctt_astcenc::Flags::DECOMPRESS_ONLY,
            )
            .map_err(failed)?;
            let mut context = ctt_astcenc::Context::new(&config).map_err(failed)?;
            let mut out = vec![0f32; width as usize * height as usize * 4];
            let mut slices = [out.as_mut_ptr().cast::<std::ffi::c_void>()];
            let mut image = astcenc_image {
                dim_x: width,
                dim_y: height,
                dim_z: 1,
                data_type: astcenc_type_ASTCENC_TYPE_F32,
                data: slices.as_mut_ptr(),
            };
            context
                .decompress(bytes, &mut image, ctt_astcenc::Swizzle::IDENTITY)
                .map_err(failed)?;
            Ok(out)
        }
        other => Err(format!("{other:?} is no HDR format")),
    }
}

/// How far the colour of `decoded` is from `source`: the relative error of each channel, against
/// the larger of the value and 1/64, so that near-black noise does not dominate. Mean, the worst
/// hundredth, and the largest.
pub(crate) fn error(source: &[f32], decoded: &[f32]) -> (f64, f64, f64) {
    let mut errors: Vec<f64> = source
        .as_chunks::<4>()
        .0
        .iter()
        .zip(decoded.as_chunks::<4>().0)
        .flat_map(|(a, b)| (0..3).map(move |c| (a[c], b[c])))
        .map(|(a, b)| f64::from((a - b).abs() / a.abs().max(1.0 / 64.0)))
        .collect();
    errors.sort_by(f64::total_cmp);
    let mean = errors.iter().sum::<f64>() / errors.len().max(1) as f64;
    let worst = errors[errors.len() * 99 / 100];
    (mean, worst, errors[errors.len() - 1])
}

pub(crate) struct Cooked {
    pub(crate) array: CompressedArray,
    /// Each layer's error at level zero, against its source.
    pub(crate) errors: Vec<String>,
}

/// The HDR array of `layers` in `format`.
pub(crate) fn cook(
    layers: &[Rgba32FImage],
    format: BlockFormat,
    quality: (image_dds::Quality, ctt_astcenc::Preset),
) -> Result<Cooked, String> {
    let first = layers.first().ok_or("a texture array needs a layer")?;
    let (width, height) = first.dimensions();
    if layers.len() > MAX_TEXTURE_ARRAY_LAYERS as usize {
        return Err(format!(
            "{} layers, and an array has at most {MAX_TEXTURE_ARRAY_LAYERS}",
            layers.len()
        ));
    }
    if let Some((index, layer)) = layers
        .iter()
        .enumerate()
        .find(|(_, layer)| layer.dimensions() != (width, height))
    {
        let (other_width, other_height) = layer.dimensions();
        return Err(format!(
            "layer {index} is {other_width}x{other_height}, and layer 0 {width}x{height}: \
             all layers have one size"
        ));
    }
    // Direct3D 12 and WebGPU make no compressed texture of another size; one format for all.
    if width == 0 || height == 0 || width % BLOCK != 0 || height % BLOCK != 0 {
        return Err(format!(
            "layers of {width}x{height}: a compressed array's sides are multiples of {BLOCK}"
        ));
    }
    let mut levels: Vec<Vec<u8>> = Vec::new();
    let mut errors = Vec::with_capacity(layers.len());
    for layer in layers {
        for (level, (texels, (w, h))) in mips(layer).into_iter().enumerate() {
            let bytes = encode(&texels, w, h, format, quality)?;
            if level == 0 {
                let back = decode(&bytes, w, h, format)?;
                let (mean, worst, most) = error(&texels, &back);
                let largest = texels.iter().copied().fold(0.0f32, f32::max);
                errors.push(format!(
                    "off by {:.2}% on average, {:.2}% for the worst hundredth, {:.1}% at most; \
                     values up to {largest}",
                    mean * 100.0,
                    worst * 100.0,
                    most * 100.0
                ));
            }
            if levels.len() == level {
                levels.push(Vec::with_capacity(bytes.len() * layers.len()));
            }
            levels[level].extend_from_slice(&bytes);
        }
    }
    Ok(Cooked {
        array: CompressedArray {
            format,
            width,
            height,
            srgb: false,
            layers: layers.len() as u32,
            levels,
        },
        errors,
    })
}

/// The name a report gives `format`.
fn label(format: BlockFormat) -> &'static str {
    match format {
        BlockFormat::Bc6hUfloat => "BC6H",
        BlockFormat::AstcHdr { .. } => "ASTC HDR 4x4",
        _ => "RGBA16F",
    }
}

/// `texture-array --hdr`: every family of `families` written, with a report.
pub(crate) fn command(
    output: &Path,
    paths: &[PathBuf],
    families: &[BlockFormat],
    quality: (image_dds::Quality, ctt_astcenc::Preset),
) -> Result<String, String> {
    let mut layers = Vec::with_capacity(paths.len());
    let mut notes = Vec::new();
    for path in paths {
        let (layer, alpha) = load(path)?;
        if alpha {
            notes.push(format!(
                "  {}: its alpha is dropped (stored as 1)",
                path.display()
            ));
        }
        layers.push(layer);
    }
    let mut report = Vec::new();
    for &format in families {
        let cooked = cook(&layers, format, quality)?;
        let mut path = output.as_os_str().to_owned();
        path.push(format.file_suffix());
        let path = PathBuf::from(path);
        let file = cooked
            .array
            .to_ktx2()
            .ok_or_else(|| format!("{}: cannot serialise KTX2", path.display()))?;
        write_atomically(&path, &file)?;
        let bytes: usize = cooked.array.levels.iter().map(Vec::len).sum();
        report.push(format!(
            "{}: {} layers of {}x{}, {} mips, HDR in {}, {:.1} MiB on the GPU",
            path.display(),
            cooked.array.layers,
            cooked.array.width,
            cooked.array.height,
            cooked.array.levels.len(),
            label(format),
            bytes as f64 / f64::from(1 << 20),
        ));
        for (path, error) in paths.iter().zip(&cooked.errors) {
            report.push(format!("  {}: {error}", path.display()));
        }
    }
    report.extend(notes);
    Ok(report.join("\n"))
}

#[cfg(test)]
#[path = "texture_array_hdr_tests.rs"]
mod tests;
