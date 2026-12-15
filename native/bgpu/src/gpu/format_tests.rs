//! Every texture format, on a device asked for every texture feature its adapter reports, with
//! `Validation::Full`: each is made, and none panics. A format whose feature the adapter reports
//! makes a texture without an error (`R64Uint`, `NV12`, `P010` and HDR ASTC, whose features bgpu
//! does not name, may be errors); one it does not report is skipped. A panic here would end a
//! program that cannot catch one (`panic = "abort"`).
//!
//! Not on Direct3D 12 yet, where a texture the driver refuses still panics (RFC 0004, section 6).

use crate::gpu;
use gpu::{AstcBlock as B, AstcChannel as C, Features, TextureFormat as F};

fn every_format() -> Vec<F> {
    let mut formats = vec![
        F::R8Unorm,
        F::R8Snorm,
        F::R8Uint,
        F::R8Sint,
        F::R16Uint,
        F::R16Sint,
        F::R16Unorm,
        F::R16Snorm,
        F::R16Float,
        F::Rg8Unorm,
        F::Rg8Snorm,
        F::Rg8Uint,
        F::Rg8Sint,
        F::R32Uint,
        F::R32Sint,
        F::R32Float,
        F::Rg16Uint,
        F::Rg16Sint,
        F::Rg16Unorm,
        F::Rg16Snorm,
        F::Rg16Float,
        F::Rgba8Unorm,
        F::Rgba8UnormSrgb,
        F::Rgba8Snorm,
        F::Rgba8Uint,
        F::Rgba8Sint,
        F::Bgra8Unorm,
        F::Bgra8UnormSrgb,
        F::Rgb9e5Ufloat,
        F::Rgb10a2Uint,
        F::Rgb10a2Unorm,
        F::Rg11b10Ufloat,
        F::R64Uint,
        F::Rg32Uint,
        F::Rg32Sint,
        F::Rg32Float,
        F::Rgba16Uint,
        F::Rgba16Sint,
        F::Rgba16Unorm,
        F::Rgba16Snorm,
        F::Rgba16Float,
        F::Rgba32Uint,
        F::Rgba32Sint,
        F::Rgba32Float,
        F::Stencil8,
        F::Depth16Unorm,
        F::Depth24Plus,
        F::Depth24PlusStencil8,
        F::Depth32Float,
        F::Depth32FloatStencil8,
        F::NV12,
        F::P010,
        F::Bc1RgbaUnorm,
        F::Bc1RgbaUnormSrgb,
        F::Bc2RgbaUnorm,
        F::Bc2RgbaUnormSrgb,
        F::Bc3RgbaUnorm,
        F::Bc3RgbaUnormSrgb,
        F::Bc4RUnorm,
        F::Bc4RSnorm,
        F::Bc5RgUnorm,
        F::Bc5RgSnorm,
        F::Bc6hRgbUfloat,
        F::Bc6hRgbFloat,
        F::Bc7RgbaUnorm,
        F::Bc7RgbaUnormSrgb,
        F::Etc2Rgb8Unorm,
        F::Etc2Rgb8UnormSrgb,
        F::Etc2Rgb8A1Unorm,
        F::Etc2Rgb8A1UnormSrgb,
        F::Etc2Rgba8Unorm,
        F::Etc2Rgba8UnormSrgb,
        F::EacR11Unorm,
        F::EacR11Snorm,
        F::EacRg11Unorm,
        F::EacRg11Snorm,
    ];
    let blocks = [
        B::B4x4,
        B::B5x4,
        B::B5x5,
        B::B6x5,
        B::B6x6,
        B::B8x5,
        B::B8x6,
        B::B8x8,
        B::B10x5,
        B::B10x6,
        B::B10x8,
        B::B10x10,
        B::B12x10,
        B::B12x12,
    ];
    for block in blocks {
        for channel in [C::Unorm, C::UnormSrgb, C::Hdr] {
            formats.push(F::Astc { block, channel });
        }
    }
    formats
}

/// The feature `format` needs, of those bgpu names.
fn needs(format: F) -> Option<Features> {
    let name = format!("{format:?}");
    Some(match () {
        _ if name.starts_with("Bc") => Features::TEXTURE_COMPRESSION_BC,
        _ if name.starts_with("Etc2") || name.starts_with("Eac") => {
            Features::TEXTURE_COMPRESSION_ETC2
        }
        _ if name.starts_with("Astc") => Features::TEXTURE_COMPRESSION_ASTC,
        _ if format == F::Depth32FloatStencil8 => Features::DEPTH32FLOAT_STENCIL8,
        _ => return None,
    })
}

/// Formats whose features bgpu does not name: an error is allowed.
fn may_fail(format: F) -> bool {
    matches!(
        format,
        F::R64Uint
            | F::NV12
            | F::P010
            | F::Astc {
                channel: C::Hdr,
                ..
            }
    )
}

#[test]
fn every_format_is_made_or_an_error_and_never_a_panic() {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
    });
    let options = gpu::RequestAdapterOptions::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
        crate::test_device::proved_nothing("formats: no adapter");
        return;
    };
    let textures = [
        Features::TEXTURE_COMPRESSION_BC,
        Features::TEXTURE_COMPRESSION_ETC2,
        Features::TEXTURE_COMPRESSION_ASTC,
        Features::DEPTH32FLOAT_STENCIL8,
    ];
    let reported = adapter.features();
    let mut asked = Features::empty();
    for feature in textures.into_iter().filter(|f| reported.contains(*f)) {
        asked = asked | feature;
    }
    eprintln!("formats: asked for {asked:?}");
    let desc = gpu::DeviceDescriptor {
        required_features: asked,
        ..Default::default()
    };
    let (device, _queue) =
        pollster::block_on(adapter.request_device(&desc)).expect("formats: a device");
    device.set_validation(gpu::Validation::Full);

    let (mut made, mut refused) = (0, Vec::new());
    for format in every_format() {
        if needs(format).is_some_and(|feature| !asked.contains(feature)) {
            continue;
        }
        let (width, height) = format.block_dimensions();
        let usage = match format.is_depth_stencil_format() {
            true => gpu::TextureUsages::TEXTURE_BINDING,
            false => gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
        };
        let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
        let _texture = device.create_texture(&gpu::TextureDescriptor {
            label: Some("every format"),
            size: gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        match pollster::block_on(scope.pop()) {
            None => made += 1,
            Some(error) => refused.push((format, error.to_string())),
        }
    }
    for (format, error) in &refused {
        eprintln!("formats: {format:?} refused: {error}");
    }
    let wrong: Vec<_> = refused
        .iter()
        .filter(|(format, _)| !may_fail(*format))
        .collect();
    assert!(
        wrong.is_empty(),
        "formats the adapter promised were refused: {wrong:?}"
    );
    eprintln!("formats: {made} made, {} refused", refused.len());
    eprintln!("every format: ok");
}
