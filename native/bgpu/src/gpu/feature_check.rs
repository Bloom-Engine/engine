//! WebGPU's feature checks at creation, made with `Validation::Full` only: a texture format, a
//! query type or a pipeline state the device was not asked for (`DeviceDescriptor`'s
//! `required_features`) is a validation error, as in WebGPU, and not work the driver may refuse.
//! What is made then is invalid: a texture of a plain format whose every later use is an error
//! (`life.rs`), a pipeline that did not build (`DeviceErrors::unbuilt`), or a query set made all
//! the same. Without `Full`, nothing here runs, and the renderer pays nothing.
//!
//! A surface configuration is held to the surface's capabilities the same way (`surface`).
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

/// Why a texture of `desc` is past the device's `limits` or WebGPU's rules on sizes: a side of 0
/// or past the dimension's limit, more layers than the limit, more mips than the size has, or a
/// sample count other than 1 or 4. Checked always, before the driver, which may end the program on
/// such a texture (Metal does on a side of 0).
pub(crate) fn size(limits: &crate::gpu::Limits, desc: &TextureDescriptor<'_>) -> Option<String> {
    use crate::gpu::TextureDimension as D;
    let label = desc.label.unwrap_or("(unlabeled)");
    let size = desc.size;
    let (width, height, depth) = (size.width, size.height, size.depth_or_array_layers);
    let (side, sides, layers) = match desc.dimension {
        D::D1 => (limits.max_texture_dimension_1d, [width, 1, 1], depth),
        D::D2 => (limits.max_texture_dimension_2d, [width, height, 1], depth),
        D::D3 => (limits.max_texture_dimension_3d, [width, height, depth], 1),
    };
    let wrong = if width == 0 || height == 0 || depth == 0 {
        format!("a size of 0 ({width}x{height}x{depth})")
    } else if sides.iter().any(|&n| n > side) {
        format!("{width}x{height}x{depth}, past the side of {side}")
    } else if layers > limits.max_texture_array_layers {
        let most = limits.max_texture_array_layers;
        format!("{layers} layers, past {most}")
    } else if desc.mip_level_count == 0 || desc.mip_level_count > size.max_mips(desc.dimension) {
        format!("{} mips, which its size has not", desc.mip_level_count)
    } else if !matches!(desc.sample_count, 1 | 4) {
        format!("{} samples, not 1 or 4", desc.sample_count)
    } else {
        return None;
    };
    Some(format!("texture {label:?}: {wrong}"))
}

/// Why `desc` may not be made by a backend that has no format for one of its formats (`has`
/// says which it has): checked always, not only with `Validation::Full`, as the texture could not
/// be made at all. Then the texture is made of `INSTEAD`, invalid.
pub(crate) fn unmapped(
    has: impl Fn(TextureFormat) -> bool,
    desc: &TextureDescriptor<'_>,
) -> Option<String> {
    let formats = std::iter::once(&desc.format).chain(desc.view_formats);
    let format = formats.copied().find(|format| !has(*format))?;
    let label = desc.label.unwrap_or("(unlabeled)");
    Some(format!("texture {label:?}: this backend has no {format:?}"))
}

/// What a texture that may not be made is made of: every usage allows it.
pub(crate) const INSTEAD: TextureFormat = TextureFormat::Rgba8Unorm;

/// What stands for a depth or stencil texture that may not be made: every backend has it, with a
/// depth view, so a pass that attaches it as depth still begins.
pub(crate) const INSTEAD_DEPTH: TextureFormat = TextureFormat::Depth32Float;

/// What stands for a texture that may not be made: `INSTEAD` (`INSTEAD_DEPTH` for depth and
/// stencil), at `desc`'s size so that views of it stay in range; or one texel of one mip and one
/// sample, when `small` (the device refused even that) or when `desc`'s size breaks `size`'s rules,
/// which a driver may answer by ending the program (Metal does on a side of 0). Either is made
/// invalid.
pub(crate) fn instead<'a>(
    limits: &crate::gpu::Limits,
    desc: &TextureDescriptor<'a>,
    small: bool,
) -> TextureDescriptor<'a> {
    let small = small || size(limits, desc).is_some();
    let format = match desc.format.is_depth_stencil_format() {
        true => INSTEAD_DEPTH,
        false => INSTEAD,
    };
    let fits = TextureDescriptor {
        format,
        view_formats: &[],
        ..*desc
    };
    if !small {
        return fits;
    }
    let layers = match desc.dimension {
        crate::gpu::TextureDimension::D2 => desc.size.depth_or_array_layers.clamp(1, 6),
        _ => 1,
    };
    TextureDescriptor {
        size: crate::gpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        ..fits
    }
}

/// Why `create_texture_with_data` may not write `data` to a texture of `desc`: a format with no
/// one copy size (both aspects of depth and stencil, or two planes), mips the size has not, or
/// fewer bytes than the texture has. Then the texture is made of `INSTEAD`, invalid, unwritten.
pub(crate) fn with_data(desc: &TextureDescriptor<'_>, data: usize) -> Option<String> {
    let label = desc.label.unwrap_or("(unlabeled)");
    let format = desc.format;
    let Some(block_bytes) = format.block_copy_size(None) else {
        return Some(format!(
            "texture {label:?}: {format:?} cannot be written whole; write each aspect"
        ));
    };
    let mips = desc.mip_level_count;
    if mips == 0 || mips > desc.size.max_mips(desc.dimension) {
        return Some(format!(
            "texture {label:?}: {mips} mips, more than its size has"
        ));
    }
    let (block_width, block_height) = format.block_dimensions();
    let mut needs = 0u64;
    for mip in 0..mips {
        let size = desc.size.mip_level_size(mip, desc.dimension);
        let row = u64::from(size.width.div_ceil(block_width)) * u64::from(block_bytes);
        let rows = u64::from(size.height.div_ceil(block_height));
        // A 2D mip's size counts its layers as depth, so this is every layer's.
        needs += row * rows * u64::from(size.depth_or_array_layers);
    }
    (needs > data as u64)
        .then(|| format!("texture {label:?}: {data} bytes of data, and the texture has {needs}"))
}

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

/// Why `config` may not configure a surface with `has`, WebGPU's rules (`Validation::Full`):
/// a format the surface does not offer, a usage it does not allow, or a view format other than
/// the format and its sRGB twin. The surface is then left unconfigured.
pub(crate) fn surface(
    has: &crate::gpu::SurfaceCapabilities,
    config: &crate::gpu::SurfaceConfiguration,
) -> Option<String> {
    let format = config.format;
    if !has.formats.contains(&format) {
        let offered = &has.formats;
        return Some(format!(
            "configure: {format:?} is not a format of this surface, which offers {offered:?}"
        ));
    }
    if !has.usages.contains(config.usage) {
        let (usage, allowed) = (config.usage, has.usages);
        return Some(format!(
            "configure: {usage:?} is not a usage of this surface, which allows {allowed:?}"
        ));
    }
    let plain = format.remove_srgb_suffix();
    let other = config
        .view_formats
        .iter()
        .find(|view| view.remove_srgb_suffix() != plain);
    if let Some(view) = other {
        return Some(format!(
            "configure: a view format {view:?} that is not {format:?} or its sRGB twin"
        ));
    }
    None
}

#[cfg(test)]
mod tests {
    use crate::gpu::{
        CompositeAlphaMode, PresentMode, SurfaceCapabilities, SurfaceConfiguration,
        TextureFormat as F, TextureUsages as U,
    };

    fn config(format: F, usage: U, view_formats: Vec<F>) -> SurfaceConfiguration {
        SurfaceConfiguration {
            usage,
            format,
            width: 64,
            height: 64,
            present_mode: PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: CompositeAlphaMode::Auto,
            view_formats,
        }
    }

    /// A surface configuration held to the surface's capabilities: the format, the usage, and
    /// view formats, which may be the format's sRGB twin only.
    #[test]
    fn a_surface_configuration_is_held_to_the_capabilities() {
        let has = SurfaceCapabilities {
            formats: vec![F::Bgra8Unorm, F::Bgra8UnormSrgb],
            present_modes: vec![PresentMode::Fifo],
            alpha_modes: vec![CompositeAlphaMode::Opaque],
            usages: U::RENDER_ATTACHMENT | U::COPY_SRC,
        };
        let check = |config: &SurfaceConfiguration| super::surface(&has, config);
        let attach = U::RENDER_ATTACHMENT;
        assert_eq!(check(&config(F::Bgra8Unorm, attach, vec![])), None);
        let twin = vec![F::Bgra8UnormSrgb];
        assert_eq!(
            check(&config(F::Bgra8Unorm, attach | U::COPY_SRC, twin)),
            None
        );

        let format = check(&config(F::Rgba16Float, attach, vec![])).unwrap();
        assert!(format.contains("not a format of this surface"), "{format}");
        let usage = check(&config(F::Bgra8Unorm, attach | U::STORAGE_BINDING, vec![])).unwrap();
        assert!(usage.contains("not a usage of this surface"), "{usage}");
        let view = check(&config(F::Bgra8Unorm, attach, vec![F::Rgba8Unorm])).unwrap();
        assert!(view.contains("sRGB twin"), "{view}");
    }
}
