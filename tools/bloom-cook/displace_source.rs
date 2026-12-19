//! Where displacement height comes from (#821 step 1): a material's
//! `extras.BLOOM_displacement` or `--height-map`, the image's bytes (a file, a
//! buffer view or a base64 data URI), its UV transform, and the content key a
//! store build is cached under.

use crate::displace::{HeightField, Wrap};
use crate::geometry_format::{hex_hash, sha256};
use serde_json::json;
use std::path::{Path, PathBuf};

/// The material extras key that names a height source.
pub(crate) const MATERIAL_EXTRAS_KEY: &str = "BLOOM_displacement";

/// Where a height map's bytes come from.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum HeightImage {
    File(PathBuf),
    /// An image embedded in a glTF buffer view or a data URI.
    Bytes {
        label: String,
        bytes: Vec<u8>,
    },
}

impl HeightImage {
    pub fn label(&self) -> String {
        match self {
            Self::File(path) => path.display().to_string(),
            Self::Bytes { label, .. } => label.clone(),
        }
    }

    /// The image's SHA-256, from its bytes.
    fn content_sha256(&self) -> Result<[u8; 32], String> {
        Ok(match self {
            Self::File(path) => sha256(
                &std::fs::read(path)
                    .map_err(|error| format!("read height map {}: {error}", path.display()))?,
            ),
            Self::Bytes { bytes, .. } => sha256(bytes),
        })
    }
}

/// `KHR_texture_transform` on a height texture: the UV the map is read at is
/// `T * R * S * uv`, as the engine applies it to the standard slots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct UvTransform {
    pub offset: [f32; 2],
    pub rotation: f32,
    pub scale: [f32; 2],
}

impl UvTransform {
    pub fn apply(&self, uv: [f32; 2]) -> [f32; 2] {
        let (sin, cos) = self.rotation.sin_cos();
        let [u, v] = [uv[0] * self.scale[0], uv[1] * self.scale[1]];
        [
            cos * u + sin * v + self.offset[0],
            -sin * u + cos * v + self.offset[1],
        ]
    }
}

/// A height map and how a material reads it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeightSource {
    pub image: HeightImage,
    pub wrap: [Wrap; 2],
    /// 0 reads TEXCOORD_0, 1 reads TEXCOORD_1.
    pub tex_coord: u32,
    /// Applied to the texture coordinate before the map is read.
    pub transform: Option<UvTransform>,
    /// Offset in mesh units for a height of 1 above the midpoint.
    pub scale: f32,
    /// The height (0 to 1) that leaves the surface where it is.
    pub midpoint: f32,
}

impl HeightSource {
    /// The texture coordinate this source reads for a vertex.
    pub fn uv(&self, uv0: [f32; 2], uv1: [f32; 2]) -> [f32; 2] {
        let uv = if self.tex_coord == 0 { uv0 } else { uv1 };
        self.transform.map_or(uv, |transform| transform.apply(uv))
    }

    /// Everything that decides what this source does to a mesh, for a store's
    /// build key: the image's content hash (not its path), scale, midpoint,
    /// wrap, UV set and transform.
    pub fn key_json(&self, material: Option<u32>) -> Result<serde_json::Value, String> {
        Ok(json!({
            "material": material,
            "image_sha256": hex_hash(self.image.content_sha256()?),
            "scale": self.scale,
            "midpoint": self.midpoint,
            "wrap": [self.wrap[0].label(), self.wrap[1].label()],
            "tex_coord": self.tex_coord,
            "transform": self.transform.map(|t| json!({
                "offset": t.offset,
                "rotation": t.rotation,
                "scale": t.scale,
            })),
        }))
    }
}

/// The height source a material names in `extras.BLOOM_displacement`:
///
/// ```json
/// "extras": { "BLOOM_displacement": {
///     "heightTexture": { "index": 3, "texCoord": 0 },
///     "scale": 0.02, "midpoint": 0.5 } }
/// ```
///
/// `index` is a glTF texture (its image and sampler wrap are used),
/// `texCoord` defaults to 0, `scale` is required and is in mesh units,
/// `midpoint` defaults to 0.5. `heightTexture` may carry
/// `extensions.KHR_texture_transform`, as a glTF texture info does. glTF has no
/// standard height field, so this is Bloom's own, beside `extras.cloth`.
pub(crate) fn material_height_source(
    document: &gltf::Document,
    material: &gltf::Material<'_>,
    buffers: &[gltf::buffer::Data],
    base: Option<&Path>,
) -> Result<Option<HeightSource>, String> {
    let Some(raw) = material.extras().as_ref() else {
        return Ok(None);
    };
    let extras: serde_json::Value = serde_json::from_str(raw.get())
        .map_err(|error| format!("material extras are not JSON: {error}"))?;
    let Some(spec) = extras.get(MATERIAL_EXTRAS_KEY) else {
        return Ok(None);
    };
    let name = format!(
        "material {} {MATERIAL_EXTRAS_KEY}",
        material.index().map_or(-1, |index| index as i64)
    );
    let number = |key: &str| spec.get(key).and_then(serde_json::Value::as_f64);
    let scale = number("scale").ok_or_else(|| format!("{name} needs a number \"scale\""))?;
    let midpoint = match spec.get("midpoint") {
        None => 0.5,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| format!("{name} \"midpoint\" must be a number"))?,
    };
    let texture_info = spec
        .get("heightTexture")
        .ok_or_else(|| format!("{name} needs \"heightTexture\": {{\"index\": N}}"))?;
    let index = texture_info
        .get("index")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| format!("{name} heightTexture needs an integer \"index\""))?;
    let set = |value: &serde_json::Value, what: &str| {
        value
            .as_u64()
            .filter(|value| *value <= 1)
            .map(|value| value as u32)
            .ok_or_else(|| format!("{name} {what} must be 0 or 1"))
    };
    let mut tex_coord = match texture_info.get("texCoord") {
        None => 0,
        Some(value) => set(value, "heightTexture texCoord")?,
    };
    let mut transform = None;
    if let Some(authored) = texture_info
        .get("extensions")
        .and_then(|extensions| extensions.get("KHR_texture_transform"))
    {
        let (parsed, set_override) = texture_transform(authored, &name)?;
        transform = Some(parsed);
        if let Some(value) = set_override {
            tex_coord = set(value, "KHR_texture_transform texCoord")?;
        }
    }
    let texture = document
        .textures()
        .nth(index as usize)
        .ok_or_else(|| format!("{name} names texture {index}, which does not exist"))?;
    let sampler = texture.sampler();
    let wrap = [
        Wrap::from_gltf(sampler.wrap_s()),
        Wrap::from_gltf(sampler.wrap_t()),
    ];
    let image = match texture.source().source() {
        gltf::image::Source::View { view, .. } => {
            let buffer = buffers
                .get(view.buffer().index())
                .ok_or_else(|| format!("{name}: buffer {} is missing", view.buffer().index()))?;
            let bytes = buffer
                .0
                .get(view.offset()..view.offset() + view.length())
                .ok_or_else(|| format!("{name}: the image's buffer view is out of range"))?;
            HeightImage::Bytes {
                label: format!("texture {index}"),
                bytes: bytes.to_vec(),
            }
        }
        gltf::image::Source::Uri { uri, .. } if uri.starts_with("data:") => HeightImage::Bytes {
            label: format!("texture {index} (data URI)"),
            bytes: decode_data_uri(uri).map_err(|error| format!("{name}: {error}"))?,
        },
        gltf::image::Source::Uri { uri, .. } => {
            let path = base.map_or_else(|| PathBuf::from(uri), |base| base.join(uri));
            HeightImage::File(path)
        }
    };
    let source = HeightSource {
        image,
        wrap,
        tex_coord,
        transform,
        scale: scale as f32,
        midpoint: midpoint as f32,
    };
    validate_height_params(&source, &name)?;
    Ok(Some(source))
}

/// `KHR_texture_transform`'s offset, rotation and scale (defaults 0, 0, 1),
/// and its `texCoord`, which overrides the texture info's when present.
fn texture_transform<'a>(
    authored: &'a serde_json::Value,
    name: &str,
) -> Result<(UvTransform, Option<&'a serde_json::Value>), String> {
    let field = format!("{name} heightTexture KHR_texture_transform");
    if !authored.is_object() {
        return Err(format!("{field} must be an object"));
    }
    let vec2 = |key: &str, fallback: [f32; 2]| -> Result<[f32; 2], String> {
        let Some(value) = authored.get(key) else {
            return Ok(fallback);
        };
        let pair = value
            .as_array()
            .filter(|values| values.len() == 2)
            .and_then(|values| Some([values[0].as_f64()? as f32, values[1].as_f64()? as f32]))
            .filter(|pair| pair.iter().all(|value| value.is_finite()))
            .ok_or_else(|| format!("{field} {key} must be two finite numbers"))?;
        Ok(pair)
    };
    let rotation = match authored.get("rotation") {
        None => 0.0,
        Some(value) => value
            .as_f64()
            .map(|value| value as f32)
            .filter(|value| value.is_finite())
            .ok_or_else(|| format!("{field} rotation must be a finite number"))?,
    };
    Ok((
        UvTransform {
            offset: vec2("offset", [0.0; 2])?,
            rotation,
            scale: vec2("scale", [1.0; 2])?,
        },
        authored.get("texCoord"),
    ))
}

/// The bytes of a base64 `data:` URI (`data:image/png;base64,...`).
pub(crate) fn decode_data_uri(uri: &str) -> Result<Vec<u8>, String> {
    let rest = uri
        .strip_prefix("data:")
        .ok_or("the height map URI is not a data: URI")?;
    let (header, data) = rest
        .split_once(',')
        .ok_or("the height map data: URI has no ',' before its data")?;
    if !header.split(';').any(|part| part == "base64") {
        return Err("the height map data: URI is not base64".to_string());
    }
    decode_base64(data).ok_or_else(|| "the height map data: URI is not valid base64".to_string())
}

/// Standard base64 (RFC 4648), padding optional, no whitespace.
fn decode_base64(text: &str) -> Option<Vec<u8>> {
    let digit = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let body = text.trim_end_matches('=');
    if text.len() - body.len() > 2 || body.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(body.len() / 4 * 3 + 2);
    for chunk in body.as_bytes().chunks(4) {
        let mut bits = 0u32;
        for &c in chunk {
            bits = bits << 6 | digit(c)?;
        }
        bits <<= 6 * (4 - chunk.len() as u32);
        let bytes = bits.to_be_bytes();
        out.extend_from_slice(&bytes[1..chunk.len()]);
    }
    Some(out)
}

pub(crate) fn validate_height_params(source: &HeightSource, name: &str) -> Result<(), String> {
    if !source.scale.is_finite() {
        return Err(format!("{name}: scale must be finite"));
    }
    if !source.midpoint.is_finite() {
        return Err(format!("{name}: midpoint must be finite"));
    }
    if source.tex_coord > 1 {
        return Err(format!("{name}: texture coordinate set must be 0 or 1"));
    }
    Ok(())
}

pub(crate) fn load_height_field(source: &HeightSource) -> Result<HeightField, String> {
    let label = source.image.label();
    let field = match &source.image {
        HeightImage::File(path) => {
            let bytes = std::fs::read(path)
                .map_err(|error| format!("read height map {}: {error}", path.display()))?;
            HeightField::decode(&bytes, source.wrap)
        }
        HeightImage::Bytes { bytes, .. } => HeightField::decode(bytes, source.wrap),
    };
    field.map_err(|error| format!("decode height map {label}: {error}"))
}
