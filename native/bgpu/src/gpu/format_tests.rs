//! Every texture format, on a device asked for every texture feature its adapter reports, with
//! `Validation::Full`: each is made, and none panics. A format whose feature the adapter reports
//! makes a texture without an error (`R64Uint`, `NV12`, `P010` and HDR ASTC, whose features bgpu
//! does not name, may be errors); one it does not report is skipped. A panic here would end a
//! program that cannot catch one (`panic = "abort"`).
//!
//! The tests after it: textures that may not be made or written, and uncaught errors, under `Full`
//! are errors, and never panics.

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

fn texture_desc(format: F, width: u32, height: u32) -> gpu::TextureDescriptor<'static> {
    gpu::TextureDescriptor {
        label: Some("refused"),
        size: gpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format,
        usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
        view_formats: &[],
    }
}

/// Whether `make` reports a validation error on `device`.
fn refuses<T>(device: &gpu::Device, make: impl FnOnce() -> T) -> bool {
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    let _made = make();
    pollster::block_on(scope.pop()).is_some()
}

#[test]
fn a_texture_past_the_limits_is_an_error_and_never_a_panic() {
    let Some((device, _queue)) = super::resolve_tests::device() else {
        return;
    };
    device.set_validation(gpu::Validation::Full);
    let side = device.limits().max_texture_dimension_2d;
    let past = texture_desc(F::Rgba8Unorm, side + 1, 1);
    assert!(
        refuses(&device, || device.create_texture(&past)),
        "a side past the limit"
    );
    let empty = texture_desc(F::Rgba8Unorm, 0, 1);
    assert!(
        refuses(&device, || device.create_texture(&empty)),
        "a side of 0"
    );
    let samples = gpu::TextureDescriptor {
        sample_count: 2,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT,
        ..texture_desc(F::Rgba8Unorm, 4, 4)
    };
    assert!(
        refuses(&device, || device.create_texture(&samples)),
        "2 samples"
    );
    // WebGPU: 4 samples only for a render attachment (Direct3D 12 cannot make one without).
    let sampled_only = gpu::TextureDescriptor {
        sample_count: 4,
        usage: gpu::TextureUsages::TEXTURE_BINDING,
        ..texture_desc(F::Rgba8Unorm, 4, 4)
    };
    let refused = refuses(&device, || device.create_texture(&sampled_only));
    assert!(refused, "4 samples without RENDER_ATTACHMENT");
    let mips = gpu::TextureDescriptor {
        mip_level_count: 4,
        ..texture_desc(F::Rgba8Unorm, 4, 4)
    };
    assert!(
        refuses(&device, || device.create_texture(&mips)),
        "more mips than 4x4 has"
    );
    let fine = texture_desc(F::Rgba8Unorm, side, 1);
    assert!(
        !refuses(&device, || device.create_texture(&fine)),
        "a side at the limit"
    );
    eprintln!("texture limits: ok");
}

#[test]
fn texture_data_that_cannot_be_written_is_an_error_and_never_a_panic() {
    use gpu::util::{DeviceExt, TextureDataOrder};
    let Some((device, queue)) = super::resolve_tests::device() else {
        return;
    };
    device.set_validation(gpu::Validation::Full);
    let order = TextureDataOrder::LayerMajor;
    let with = |desc: &gpu::TextureDescriptor<'_>, data: &[u8]| {
        refuses(&device, || {
            device.create_texture_with_data(&queue, desc, order, data)
        })
    };
    let plain = texture_desc(F::Rgba8Unorm, 2, 2);
    assert!(!with(&plain, &[0; 16]), "16 bytes of a 2x2 rgba8");
    assert!(with(&plain, &[0; 15]), "15 bytes of a 2x2 rgba8");
    let both = gpu::TextureDescriptor {
        usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::RENDER_ATTACHMENT,
        ..texture_desc(F::Depth24PlusStencil8, 2, 2)
    };
    assert!(with(&both, &[0; 64]), "depth and stencil at once");
    let unmapped = texture_desc(F::NV12, 2, 2);
    assert!(with(&unmapped, &[0; 64]), "NV12");
    let mips = gpu::TextureDescriptor {
        mip_level_count: 3,
        ..plain.clone()
    };
    assert!(with(&mips, &[0; 64]), "3 mips of 2x2");
    let past = texture_desc(
        F::Rgba8Unorm,
        device.limits().max_texture_dimension_2d + 1,
        1,
    );
    assert!(with(&past, &[]), "a side past the limit");
    eprintln!("texture data: ok");
}

#[test]
fn a_refused_depth_texture_still_begins_a_pass_as_depth() {
    let Some((device, queue)) = super::resolve_tests::device() else {
        return;
    };
    device.set_validation(gpu::Validation::Full);
    // Asked for without the feature: refused, and made of a depth format all the same.
    let depth = gpu::TextureDescriptor {
        usage: gpu::TextureUsages::RENDER_ATTACHMENT,
        ..texture_desc(F::Depth32FloatStencil8, 4, 4)
    };
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    let depth = device.create_texture(&depth);
    let colour = device.create_texture(&gpu::TextureDescriptor {
        usage: gpu::TextureUsages::RENDER_ATTACHMENT,
        ..texture_desc(F::Rgba8Unorm, 4, 4)
    });
    let (colour_view, depth_view) = (
        colour.create_view(&Default::default()),
        depth.create_view(&Default::default()),
    );
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("refused depth"),
    });
    {
        let color = [Some(gpu::ColorTarget::new(
            &colour_view,
            gpu::LoadOp::Clear(gpu::Color::BLACK),
            gpu::StoreOp::Store,
        ))];
        let depth =
            gpu::DepthTarget::new(&depth_view, gpu::LoadOp::Clear(1.0), gpu::StoreOp::Discard);
        let _pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("refused depth"),
            color: &color,
            depth: Some(depth),
            timestamps: None,
        });
    }
    queue.submit([encoder.finish()]);
    let error = pollster::block_on(scope.pop());
    assert!(
        error.is_some(),
        "a depth texture of a feature not asked for"
    );
    eprintln!("refused depth: ok");
}

#[test]
fn an_uncaught_error_under_full_is_printed_and_never_a_panic() {
    let Some((device, _queue)) = super::resolve_tests::device() else {
        return;
    };
    device.set_validation(gpu::Validation::Full);
    // No scope and no handler: printed once, and the program goes on.
    for _ in 0..3 {
        let _texture = device.create_texture(&texture_desc(F::NV12, 2, 2));
    }
    // The device still reports to a scope.
    let nv12 = texture_desc(F::NV12, 2, 2);
    assert!(refuses(&device, || device.create_texture(&nv12)));
    eprintln!("uncaught: ok");
}

#[test]
fn a_copy_into_an_invalid_texture_is_an_error_at_any_validation() {
    let Some((device, queue)) = super::resolve_tests::device() else {
        return;
    };
    // At `Default`, with a scope: the copy is an error and is not recorded, as what stands for the
    // texture has another format, and the copy could reach past it.
    let made = device.push_error_scope(gpu::ErrorFilter::Validation);
    let texture = device.create_texture(&texture_desc(F::NV12, 4, 4));
    assert!(pollster::block_on(made.pop()).is_some(), "NV12 is refused");
    let buffer = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("copied from"),
        size: 256 * 4,
        usage: gpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let copied = device.push_error_scope(gpu::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("into an invalid texture"),
    });
    encoder.copy_buffer_to_texture(
        gpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(4),
            },
        },
        gpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: gpu::Origin3d::ZERO,
            aspect: gpu::TextureAspect::All,
        },
        gpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    assert!(
        pollster::block_on(copied.pop()).is_some(),
        "the copy is refused"
    );
    eprintln!("invalid copy: ok");
}

#[test]
fn timestamps_without_the_feature_are_an_error_and_never_a_panic() {
    let Some((device, _queue)) = super::resolve_tests::device() else {
        return;
    };
    device.set_validation(gpu::Validation::Full);
    let set = gpu::QuerySetDescriptor {
        label: Some("timestamps"),
        ty: gpu::QueryType::Timestamp,
        count: 2,
    };
    assert!(refuses(&device, || device.create_query_set(&set)));
    eprintln!("timestamps refused: ok");
}

/// A copy WebGPU has no bytes for (`copy_check`): the depth of `Depth24PlusStencil8`, and both of
/// its aspects at once, to a buffer. An error, and never a panic; the stencil alone is copied.
/// Not yet Metal, whose copies are sized without the aspect.
#[cfg(any(bloom_vulkan, bloom_d3d12))]
#[test]
fn a_copy_of_an_aspect_without_bytes_is_an_error_and_never_a_panic() {
    let Some((device, queue)) = super::resolve_tests::device() else {
        return;
    };
    let texture = device.create_texture(&gpu::TextureDescriptor {
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        ..texture_desc(F::Depth24PlusStencil8, 4, 4)
    });
    let buffer = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("copied to"),
        size: 256 * 4,
        usage: gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    for (aspect, refused) in [
        (gpu::TextureAspect::DepthOnly, true),
        (gpu::TextureAspect::All, true),
        (gpu::TextureAspect::StencilOnly, false),
    ] {
        let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("an aspect copied"),
        });
        encoder.copy_texture_to_buffer(
            gpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect,
            },
            gpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(4),
                },
            },
            gpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let error = pollster::block_on(scope.pop());
        assert_eq!(error.is_some(), refused, "{aspect:?}: {error:?}");
    }
    eprintln!("aspect copies: ok");
}
