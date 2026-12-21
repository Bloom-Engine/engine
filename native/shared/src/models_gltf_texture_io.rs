//! Texture-byte and URI helpers for the glTF loader.

use crate::compressed_texture::CompressedImage;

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
    decode_texture_bytes_uncapped(bytes, uri).map(|(rgba, w, h)| cap_rgba(rgba, w, h, cap))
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
    let rgba = img.to_rgba8();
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
