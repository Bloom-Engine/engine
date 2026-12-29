//! Texture-byte and URI helpers for the glTF loader.

use crate::compressed_texture::CompressedImage;
use std::borrow::Cow;

/// The bytes of a buffer view. `None` where it runs past the end of its buffer.
pub(super) fn view_bytes<'a>(
    buffers: &'a [Cow<'_, [u8]>],
    view: &gltf::buffer::View<'_>,
) -> Option<&'a [u8]> {
    // (cut twice: offset and length of a broken file may add up to more than a usize)
    let buffer = buffers.get(view.buffer().index())?;
    buffer.get(view.offset()..)?.get(..view.length())
}

/// Where a buffer view is in `file`, the GLB it belongs to: only for one in the GLB's own binary
/// chunk, not in a buffer beside the file or in a `data:` URI.
pub(super) fn view_file_range(file: &[u8], view: &gltf::buffer::View<'_>) -> Option<(u64, u64)> {
    let gltf::buffer::Source::Bin = view.buffer().source() else {
        return None;
    };
    crate::renderer::texture_streaming::glb_view_file_range(file, view.offset(), view.length())
}

/// Upload a KTX2 image (ASTC / BC7 blocks with authored mips) without
/// decoding it. `None` when the bytes are something else, the adapter lacks
/// the block format, or the image feeds an alpha-MASK material: coverage
/// mips are baked per cutoff from the decoded texels, so those images take
/// the RGBA8 path.
pub(super) fn register_compressed_image(
    renderer: &mut crate::renderer::Renderer,
    bytes: &[u8],
    is_normal: bool,
    is_srgb: bool,
    feeds_alpha_mask: bool,
    file_range: Option<(u64, u64)>,
) -> Option<u32> {
    if feeds_alpha_mask {
        return None;
    }
    // `file_range`: where these bytes are in the file being imported, when
    // known. The renderer may then keep only the small levels resident.
    renderer.register_compressed_streamed(bytes, is_normal, is_srgb, file_range)
}

/// Staged (no renderer yet) counterpart of [`decode_texture_bytes`]: a KTX2
/// image stays compressed (from its first level under the model texture size
/// cap), with no texels, unless it feeds an alpha-MASK material. Whether it uploads as blocks is decided at commit.
pub(super) fn stage_texture_bytes(
    bytes: &[u8],
    uri: &str,
    feeds_alpha_mask: bool,
) -> Option<(Vec<u8>, u32, u32, Option<CompressedImage>)> {
    if !feeds_alpha_mask {
        let cap = crate::models::max_model_texture_size();
        if let Some(image) = CompressedImage::from_ktx2_capped(bytes, cap) {
            return Some((Vec::new(), image.width, image.height, Some(image)));
        }
    }
    decode_texture_bytes(bytes, uri).map(|(rgba, width, height)| (rgba, width, height, None))
}

/// Replace the extension on a URI (keeps directories / query strings
/// untouched). Used to fall back from `foo.png` → `foo.dds` when a
/// glTF references a PNG URI that isn't on disk but the DDS sibling is.
pub(super) fn swap_extension(uri: &str, new_ext: &str) -> String {
    let q = uri.find('?').unwrap_or(uri.len());
    let (path, query) = uri.split_at(q);
    let new_path = match path.rfind('.') {
        Some(dot) if dot > path.rfind('/').unwrap_or(0) => {
            format!("{}.{}", &path[..dot], new_ext)
        }
        _ => format!("{}.{}", path, new_ext),
    };
    format!("{}{}", new_path, query)
}

/// Decode a texture byte slice into RGBA8 pixels + dimensions. Tries
/// DDS first when the URI extension suggests it (for asset packs like
/// Lumberyard Bistro that ship BC-compressed textures), falling back
/// to the `image` crate for PNG/JPEG/etc. Returns None on failure.
pub(super) fn decode_texture_bytes(bytes: &[u8], uri: &str) -> Option<(Vec<u8>, u32, u32)> {
    decode_texture_bytes_capped(bytes, uri, crate::models::max_model_texture_size())
}

/// [`decode_texture_bytes`] under a cap taken earlier (when the load was asked).
pub(super) fn decode_texture_bytes_capped(
    bytes: &[u8],
    uri: &str,
    cap: u32,
) -> Option<(Vec<u8>, u32, u32)> {
    let _turn = LargeDecode::wait(bytes);
    decode_texture_bytes_uncapped(bytes, uri).map(|(rgba, w, h)| cap_rgba(rgba, w, h, cap))
}

/// How many large images may be unpacked at one time. A game stages its models on as many threads
/// as it has models, and a 4K image takes 110 MB while it is unpacked: nine characters at once took
/// two gigabytes for a second, and a PC short of memory ended the game there.
const LARGE_DECODES: u32 = 3;
/// Encoded size from which an image counts as large; the smaller ones need no turn.
const LARGE_ENCODED: usize = 1 << 20;
static LARGE_RUNNING: std::sync::Mutex<u32> = std::sync::Mutex::new(0);
static LARGE_DONE: std::sync::Condvar = std::sync::Condvar::new();

/// A turn at unpacking a large image, given back when dropped.
struct LargeDecode;

impl LargeDecode {
    fn wait(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < LARGE_ENCODED || cfg!(target_arch = "wasm32") {
            return None;
        }
        let mut running = LARGE_RUNNING.lock().unwrap_or_else(|e| e.into_inner());
        while *running >= LARGE_DECODES {
            running = LARGE_DONE.wait(running).unwrap_or_else(|e| e.into_inner());
        }
        *running += 1;
        Some(Self)
    }
}

impl Drop for LargeDecode {
    fn drop(&mut self) {
        *LARGE_RUNNING.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        LARGE_DONE.notify_one();
    }
}

/// Half the size each way with the triangle filter's own weights (1 3 3 1). `image`'s resize gives
/// the same picture out of a float buffer eight times as large as the result.
fn halve_rgba(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let (tw, th, stride) = (w / 2, h / 2, w * 4);
    let mut out = Vec::with_capacity(tw * th * 4);
    let mut sums = vec![0u16; stride];
    let row = |y: usize| &src[y * stride..(y + 1) * stride];
    for y in 0..th {
        let (a, b) = (row((2 * y).saturating_sub(1)), row(2 * y));
        let (c, d) = (row(2 * y + 1), row((2 * y + 2).min(h - 1)));
        for (i, sum) in sums.iter_mut().enumerate() {
            *sum = a[i] as u16 + 3 * (b[i] as u16 + c[i] as u16) + d[i] as u16;
        }
        for x in 0..tw {
            let (a, d) = ((2 * x).saturating_sub(1) * 4, (2 * x + 2).min(w - 1) * 4);
            let b = 2 * x * 4;
            for k in 0..4 {
                let sum = sums[a + k] + 3 * (sums[b + k] + sums[b + 4 + k]) + sums[d + k];
                out.push(((sum + 32) >> 6) as u8);
            }
        }
    }
    out
}

/// Downscale decoded texels to `cap` (`crate::models::max_model_texture_size()`). Triangle filtering widens with the ratio, so a 4:1 step
/// averages the texels it drops instead of skipping them.
fn cap_rgba(rgba: Vec<u8>, w: u32, h: u32, cap: u32) -> (Vec<u8>, u32, u32) {
    let (tw, th) = crate::models::capped_texture_size(w, h, cap);
    if (tw, th) == (w, h) {
        return (rgba, w, h);
    }
    if rgba.len() != (w as usize) * (h as usize) * 4 {
        return (rgba, w, h);
    }
    let steps = (w / tw.max(1)).max(1);
    if steps.is_power_of_two() && tw * steps == w && th * steps == h {
        let (mut rgba, mut w, mut h) = (rgba, w, h);
        while w > tw {
            rgba = halve_rgba(&rgba, w as usize, h as usize);
            (w, h) = (w / 2, h / 2);
        }
        return (rgba, w, h);
    }
    let Some(img) = image::RgbaImage::from_raw(w, h, rgba) else {
        return (Vec::new(), 0, 0);
    };
    let small = image::imageops::resize(&img, tw, th, image::imageops::FilterType::Triangle);
    (small.into_raw(), tw, th)
}

fn decode_texture_bytes_uncapped(bytes: &[u8], uri: &str) -> Option<(Vec<u8>, u32, u32)> {
    #[cfg(feature = "image-extras")]
    if crate::compressed_texture::is_ktx2(bytes) {
        let image = CompressedImage::from_ktx2(bytes)?;
        return Some((image.decode_rgba8()?, image.width, image.height));
    }
    let is_dds =
        uri.to_ascii_lowercase().ends_with(".dds") || bytes.len() >= 4 && &bytes[..4] == b"DDS ";
    if is_dds {
        if let Ok(dds) = image_dds::ddsfile::Dds::read(bytes) {
            // Decode mip 0 → RGBA8. image_from_dds handles the common
            // BC1–BC7 formats; anything it can't decode falls through
            // to the image crate which will almost certainly fail too.
            if let Ok(rgba) = image_dds::image_from_dds(&dds, 0) {
                let (w, h) = (rgba.width(), rgba.height());
                return Some((rgba.into_raw(), w, h));
            }
        }
    }
    let img = image::load_from_memory(bytes).ok()?;
    let rgba = img.into_rgba8();
    let (w, h) = (rgba.width(), rgba.height());
    Some((rgba.into_raw(), w, h))
}

pub(super) fn base64_decode(input: &str, output: &mut Vec<u8>) {
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in input.as_bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' => continue,
            _ => continue,
        };
        buf = (buf << 6) | val as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            output.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
}

#[cfg(test)]
mod halving_tests {
    use super::*;

    #[test]
    fn halving_matches_the_triangle_filter() {
        let (w, h) = (64u32, 32u32);
        let texels: Vec<u8> = (0..w * h * 4).map(|i| (i * 7919 % 251) as u8).collect();
        let ours = halve_rgba(&texels, w as usize, h as usize);
        let img = image::RgbaImage::from_raw(w, h, texels).unwrap();
        let filter = image::imageops::FilterType::Triangle;
        let theirs = image::imageops::resize(&img, w / 2, h / 2, filter).into_raw();
        assert_eq!(ours.len(), theirs.len());
        // The outermost texels differ: the filter leaves out what lies beyond the edge.
        for y in 1..(h / 2 - 1) as usize {
            for x in 1..(w / 2 - 1) as usize {
                for k in 0..4 {
                    let i = (y * (w / 2) as usize + x) * 4 + k;
                    assert!(ours[i].abs_diff(theirs[i]) <= 1, "{x} {y} {k}");
                }
            }
        }
    }

    #[test]
    fn a_4k_image_reaches_the_cap_by_halving() {
        let (rgba, w, h) = cap_rgba(vec![200; 256 * 128 * 4], 256, 128, 64);
        assert_eq!((w, h, rgba.len()), (64, 32, 64 * 32 * 4));
        assert!(rgba.iter().all(|&v| v == 200));
    }
}
