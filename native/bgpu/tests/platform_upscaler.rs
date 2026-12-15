//! The platform upscaler (docs/rfc/0003-platform-upscaler.md), at the gpu interface: no renderer.
//!
//! Where the build's backend has none (every backend but Bloom's Metal), `platform_upscaler_limits`
//! is `None` and no upscaler is made. On Bloom's Metal with MetalFX's temporal scaler, a still
//! frame at 0.75 of the output (a smooth gradient with a sharp bar, no jitter, zero motion, depth
//! cleared to far) is upscaled for 8 frames: the output must be the output size, finite, not
//! black, and close to a bilinear upscale of the same frame (PSNR floor below). A Metal device
//! without the scaler (MetalFX missing, or `supportsDevice:` says no) skips with a line saying so.

use bgpu::gpu;

const OUT: (u32, u32) = (128, 72);
const IN: (u32, u32) = (96, 54);
/// PSNR of the platform output against a bilinear upscale, in dB. Set from the first runs (M1 Max,
/// macOS 27.2, 15 December 2026): 48.68 dB in each of six runs; the floor leaves 8.7 dB for other
/// GPUs and system versions, and still fails a frame with its inputs mixed up.
const PSNR_FLOOR: f64 = 40.0;

fn device() -> Option<(gpu::Adapter, gpu::Device, gpu::Queue)> {
    let mut descriptor = gpu::InstanceDescriptor::new_without_display_handle_from_env();
    descriptor.flags = descriptor.flags.with_env();
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..descriptor
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        label: Some("platform upscaler test"),
        required_features: gpu::Features::empty(),
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    Some((adapter, device, queue))
}

fn texture(
    device: &gpu::Device,
    label: &str,
    (width, height): (u32, u32),
    format: gpu::TextureFormat,
    usage: gpu::TextureUsages,
) -> gpu::Texture {
    device.create_texture(&gpu::TextureDescriptor {
        label: Some(label),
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
    })
}

/// The source frame, linear RGB at input size: a diagonal gradient with a bright vertical bar.
fn source(x: u32, y: u32) -> [f32; 3] {
    let u = x as f32 / (IN.0 - 1) as f32;
    let v = y as f32 / (IN.1 - 1) as f32;
    if (40..44).contains(&x) {
        return [1.0, 1.0, 1.0];
    }
    [0.1 + 0.6 * u, 0.1 + 0.6 * v, 0.2 + 0.3 * (1.0 - u)]
}

/// The source's alpha, a ramp: the renderer's colour carries a weight in alpha, so whether the
/// upscaler keeps it is measured (`mean alpha` and its error in the output line). MetalFX on an M1
/// Max, macOS 27.2, writes 1.0 everywhere; the renderer carries the weight around it
/// (src/renderer/platform_upscale.rs), so this is reported, not asserted.
fn alpha(x: u32) -> f32 {
    0.25 + 0.5 * x as f32 / (IN.0 - 1) as f32
}

/// Bilinear sample of the source at output pixel centres.
fn bilinear(x: u32, y: u32) -> [f32; 3] {
    let sx = ((x as f32 + 0.5) * IN.0 as f32 / OUT.0 as f32 - 0.5).clamp(0.0, (IN.0 - 1) as f32);
    let sy = ((y as f32 + 0.5) * IN.1 as f32 / OUT.1 as f32 - 0.5).clamp(0.0, (IN.1 - 1) as f32);
    let (x0, y0) = (sx.floor() as u32, sy.floor() as u32);
    let (x1, y1) = ((x0 + 1).min(IN.0 - 1), (y0 + 1).min(IN.1 - 1));
    let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
    let (a, b, c, d) = (
        source(x0, y0),
        source(x1, y0),
        source(x0, y1),
        source(x1, y1),
    );
    std::array::from_fn(|i| {
        let top = a[i] + (b[i] - a[i]) * fx;
        let bottom = c[i] + (d[i] - c[i]) * fx;
        top + (bottom - top) * fy
    })
}

fn clear(
    encoder: &mut gpu::CommandEncoder,
    color: Option<&gpu::TextureView>,
    depth: Option<&gpu::TextureView>,
) {
    let color = color.map(|view| {
        gpu::ColorTarget::new(
            view,
            gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
            gpu::StoreOp::Store,
        )
    });
    encoder.begin_render(&gpu::RenderTargets {
        label: Some("platform upscaler test clear"),
        color: &[color],
        depth: depth
            .map(|view| gpu::DepthTarget::new(view, gpu::LoadOp::Clear(1.0), gpu::StoreOp::Store)),
        timestamps: None,
    });
}

#[test]
fn platform_upscaler_upscales_a_still_frame() {
    let Some((adapter, device, queue)) = device() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let backend = adapter.get_info().backend;
    let limits = adapter.platform_upscaler_limits();
    if backend != gpu::Backend::Metal {
        assert!(
            limits.is_none(),
            "only Bloom's Metal has a platform upscaler, not {backend:?}"
        );
        return;
    }
    let Some(limits) = limits else {
        eprintln!("skip: no MetalFX temporal scaler on this Metal device");
        return;
    };
    eprintln!("platform upscaler limits: {limits:?}");
    let scale = IN.0 as f32 / OUT.0 as f32;
    assert!(
        limits.min_scale <= scale && scale <= limits.max_scale,
        "scale {scale} outside the device's range {limits:?}"
    );
    let desc = gpu::PlatformUpscalerDescriptor {
        max_input: gpu::Extent2d {
            width: IN.0,
            height: IN.1,
        },
        output: gpu::Extent2d {
            width: OUT.0,
            height: OUT.1,
        },
        color: gpu::TextureFormat::Rgba16Float,
        depth: gpu::TextureFormat::Depth32Float,
        motion: gpu::TextureFormat::Rg16Float,
        output_format: gpu::TextureFormat::Rgba16Float,
        reactive: None,
        dynamic_scale: None,
    };
    let mut upscaler = device
        .create_platform_upscaler(&desc)
        .expect("limits said there is a scaler, so it is made");
    let input = limits.input_usage | gpu::TextureUsages::RENDER_ATTACHMENT;
    let color = texture(
        &device,
        "colour",
        IN,
        gpu::TextureFormat::Rgba16Float,
        input | gpu::TextureUsages::COPY_DST,
    );
    let depth = texture(
        &device,
        "depth",
        IN,
        gpu::TextureFormat::Depth32Float,
        input,
    );
    let motion = texture(&device, "motion", IN, gpu::TextureFormat::Rg16Float, input);
    let output = texture(
        &device,
        "output",
        OUT,
        gpu::TextureFormat::Rgba16Float,
        limits.output_usage | gpu::TextureUsages::COPY_SRC,
    );
    let mut pixels = Vec::with_capacity((IN.0 * IN.1 * 4) as usize);
    for y in 0..IN.1 {
        for x in 0..IN.0 {
            let [r, g, b] = source(x, y);
            for c in [r, g, b, alpha(x)] {
                pixels.extend_from_slice(&f16_bits(c).to_le_bytes());
            }
        }
    }
    queue.write_texture(
        color.as_image_copy(),
        &pixels,
        gpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(IN.0 * 8),
            rows_per_image: Some(IN.1),
        },
        color.size(),
    );
    let view = |t: &gpu::Texture| t.create_view(&gpu::TextureViewDescriptor::default());
    let (depth_view, motion_view) = (view(&depth), view(&motion));
    for frame in 0..8 {
        let mut encoder =
            device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
        if frame == 0 {
            clear(&mut encoder, Some(&motion_view), Some(&depth_view));
        }
        encoder.platform_upscale(
            &mut upscaler,
            &gpu::PlatformUpscaleInputs {
                color: &color,
                depth: &depth,
                motion: &motion,
                reactive: None,
                exposure: None,
                output: &output,
                input_size: desc.max_input,
                jitter_px: [0.0, 0.0],
                motion_scale: [-(IN.0 as f32), IN.1 as f32],
                depth_reversed: false,
                reset: frame == 0,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));
    }
    let row = (OUT.0 * 8).next_multiple_of(256);
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("platform upscaler readback"),
        size: (row * OUT.1) as u64,
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    encoder.copy_texture_to_buffer(
        output.as_image_copy(),
        gpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(OUT.1),
            },
        },
        output.size(),
    );
    queue.submit(std::iter::once(encoder.finish()));
    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(gpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().expect("map callback").expect("map ok");
    let data = slice.get_mapped_range();
    let (mut squared, mut lit, mut count) = (0.0f64, 0usize, 0usize);
    let (mut alpha_error, mut alpha_sum) = (0.0f64, 0.0f64);
    for y in 0..OUT.1 {
        for x in 0..OUT.0 {
            let at = (y * row + x * 8) as usize;
            let want = bilinear(x, y);
            for (c, want) in want.iter().enumerate() {
                let bytes = [data[at + 2 * c], data[at + 2 * c + 1]];
                let got = f32_of(u16::from_le_bytes(bytes));
                assert!(
                    got.is_finite(),
                    "output pixel ({x}, {y}) channel {c} is {got}"
                );
                if got > 0.01 {
                    lit += 1;
                }
                let d = (got - want) as f64;
                squared += d * d;
                count += 1;
            }
            let got = f32_of(u16::from_le_bytes([data[at + 6], data[at + 7]]));
            let sx = ((x as f32 + 0.5) * IN.0 as f32 / OUT.0 as f32 - 0.5).max(0.0);
            alpha_sum += got as f64;
            alpha_error += (got - (0.25 + 0.5 * (sx / (IN.0 - 1) as f32).min(1.0))).abs() as f64;
        }
    }
    drop(data);
    let mse = squared / count as f64;
    let psnr = if mse > 0.0 {
        10.0 * (1.0 / mse).log10()
    } else {
        f64::INFINITY
    };
    eprintln!(
        "platform upscaler: {}x{} -> {}x{}, PSNR against bilinear {psnr:.2} dB (floor {PSNR_FLOOR}), \
         {lit} of {count} channels lit, mean alpha {:.4}, error {:.4}",
        IN.0,
        IN.1,
        OUT.0,
        OUT.1,
        alpha_sum / (OUT.0 * OUT.1) as f64,
        alpha_error / (OUT.0 * OUT.1) as f64
    );
    assert!(
        lit > count / 2,
        "the output is mostly black: {lit} of {count} channels lit"
    );
    assert!(
        psnr >= PSNR_FLOOR,
        "PSNR {psnr:.2} dB under the floor {PSNR_FLOOR} dB"
    );
}

/// A half float's bits, rounded to the nearest (ties to even), as `half::f16::from_f32`: bgpu has
/// no `half` crate.
fn f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let e = exponent - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    // Rounds `value >> shift` to the nearest, ties to even.
    let round = |value: u32, shift: u32| {
        let kept = value >> shift;
        let rest = value & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        kept + u32::from(rest > halfway || (rest == halfway && kept & 1 == 1))
    };
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        return sign | round(mantissa | 0x80_0000, (14 - e) as u32) as u16;
    }
    // A carry out of the mantissa raises the exponent, as it should.
    sign | round(((e as u32) << 23) | mantissa, 13) as u16
}

/// A half float's value, as `half::f16::to_f32`.
fn f32_of(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        0x1f if mantissa == 0.0 => sign * f32::INFINITY,
        0x1f => f32::NAN,
        _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}
