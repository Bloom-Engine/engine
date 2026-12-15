//! WebGPU's feature checks at creation, made with `Validation::Full` only: a texture format, a
//! query type or a pipeline state the device was not asked for (`DeviceDescriptor`'s
//! `required_features`) is a validation error, as in WebGPU, and not work the driver may refuse.
//! What is made then is invalid: a texture of a plain format whose every later use is an error
//! (`life.rs`), a pipeline that did not build (`DeviceErrors::unbuilt`), or a query set made all
//! the same. Without `Full`, nothing here runs, and the renderer pays nothing.
//!
//! Shader features (`SHADER_F16`, `DUAL_SOURCE_BLENDING`) are later work: they need naga's
//! capabilities per device. Ray queries are not WebGPU's and stay panics without their feature.

use crate::gpu::{
    Features, QuerySetDescriptor, QueryType, RenderPipelineDescriptor, TextureDescriptor,
    TextureFormat,
};

/// The feature `format` needs, if it needs one.
fn needs(format: TextureFormat) -> Option<Features> {
    use TextureFormat as F;
    Some(match format {
        F::Bc1RgbaUnorm
        | F::Bc1RgbaUnormSrgb
        | F::Bc2RgbaUnorm
        | F::Bc2RgbaUnormSrgb
        | F::Bc3RgbaUnorm
        | F::Bc3RgbaUnormSrgb
        | F::Bc4RUnorm
        | F::Bc4RSnorm
        | F::Bc5RgUnorm
        | F::Bc5RgSnorm
        | F::Bc6hRgbUfloat
        | F::Bc6hRgbFloat
        | F::Bc7RgbaUnorm
        | F::Bc7RgbaUnormSrgb => Features::TEXTURE_COMPRESSION_BC,
        F::Etc2Rgb8Unorm
        | F::Etc2Rgb8UnormSrgb
        | F::Etc2Rgb8A1Unorm
        | F::Etc2Rgb8A1UnormSrgb
        | F::Etc2Rgba8Unorm
        | F::Etc2Rgba8UnormSrgb
        | F::EacR11Unorm
        | F::EacR11Snorm
        | F::EacRg11Unorm
        | F::EacRg11Snorm => Features::TEXTURE_COMPRESSION_ETC2,
        F::Astc { .. } => Features::TEXTURE_COMPRESSION_ASTC,
        F::Depth32FloatStencil8 => Features::DEPTH32FLOAT_STENCIL8,
        _ => return None,
    })
}

/// Why `desc` may not be made on a device with `features`; then the texture is made of
/// `INSTEAD`, invalid.
pub(crate) fn texture(features: Features, desc: &TextureDescriptor<'_>) -> Option<String> {
    let formats = std::iter::once(&desc.format).chain(desc.view_formats);
    let (format, feature) = formats
        .filter_map(|format| Some((format, needs(*format)?)))
        .find(|(_, feature)| !features.contains(*feature))?;
    let label = desc.label.unwrap_or("(unlabeled)");
    Some(format!(
        "texture {label:?}: {format:?} needs {feature:?}, which the device was not asked for"
    ))
}

/// What a texture that may not be made is made of: every usage allows it.
pub(crate) const INSTEAD: TextureFormat = TextureFormat::Rgba8Unorm;

/// Why `desc` may not be made on a device with `features`; the set is made all the same.
pub(crate) fn query_set(features: Features, desc: &QuerySetDescriptor<'_>) -> Option<String> {
    if !matches!(desc.ty, QueryType::Timestamp) || features.contains(Features::TIMESTAMP_QUERY) {
        return None;
    }
    let label = desc.label.unwrap_or("(unlabeled)");
    Some(format!(
        "query set {label:?}: timestamps need TIMESTAMP_QUERY, which the device was not asked for"
    ))
}

/// Why `desc` may not be made on a device with `features`; then it is not built.
pub(crate) fn render_pipeline(
    features: Features,
    desc: &RenderPipelineDescriptor<'_>,
) -> Option<String> {
    if !desc.primitive.unclipped_depth || features.contains(Features::DEPTH_CLIP_CONTROL) {
        return None;
    }
    Some("unclipped_depth needs DEPTH_CLIP_CONTROL, which the device was not asked for".to_string())
}
