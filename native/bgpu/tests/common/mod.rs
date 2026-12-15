//! What bgpu's integration tests share: a device, a picture read back, and the golden comparison.
//! Only bgpu's public API (docs/rfc/0004-bgpu.md, step 5): no engine crate, path or asset.
#![allow(dead_code)]

pub mod png;

use bgpu::gpu;
use std::path::PathBuf;

/// The pictures' size.
pub const SIZE: u32 = 64;
/// The pictures' format.
pub const FORMAT: gpu::TextureFormat = gpu::TextureFormat::Rgba8Unorm;

/// The rule the engine's golden suite judges by (docs/rfc/0004-bgpu.md, section 5), bgpu's own
/// copy: the mean of every channel's difference at most 2 of 255, and at most 1 % of the
/// channels more than 32 apart.
pub const MEAN_TOLERANCE: f64 = 2.0;
pub const OUTLIER_FRACTION: f64 = 0.01;
const OUTLIER_DIFFERENCE: u8 = 32;

/// `BGPU_TESTS_REQUIRED=1`: a test without its device fails.
pub fn required() -> bool {
    std::env::var("BGPU_TESTS_REQUIRED").as_deref() == Ok("1")
}

/// A test that cannot run for want of `what`: a "skip:" line, or a failure when required.
pub fn proved_nothing(what: &str) {
    if required() {
        panic!("{what}, and BGPU_TESTS_REQUIRED=1");
    }
    eprintln!("skip: {what}; the test proved nothing");
}

/// The adapter on the backend the build and `BGPU_BACKEND` choose, its instance made from the
/// environment and then `edit`. None after `proved_nothing` without one; on a macOS CI runner,
/// which always has Metal, a failure.
pub fn adapter_with(edit: impl FnOnce(&mut gpu::InstanceDescriptor)) -> Option<gpu::Adapter> {
    let mut descriptor = gpu::InstanceDescriptor::new_without_display_handle_from_env();
    descriptor.flags = descriptor.flags.with_env();
    descriptor.backends = gpu::Backends::from_env().unwrap_or(gpu::Backends::all());
    edit(&mut descriptor);
    let instance = gpu::Instance::new(descriptor);
    let options = gpu::RequestAdapterOptions::default();
    match pollster::block_on(instance.request_adapter(&options)) {
        Ok(adapter) => Some(adapter),
        Err(_) => {
            assert!(
                std::env::var_os("CI").is_none() || !cfg!(target_os = "macos"),
                "no device on a macOS CI runner"
            );
            proved_nothing("no GPU adapter");
            None
        }
    }
}

/// `adapter_with` the instance as the environment makes it.
pub fn adapter() -> Option<gpu::Adapter> {
    adapter_with(|_| {})
}

/// The adapter and its device, on the backend the build and `BGPU_BACKEND` choose, with
/// `features` where the adapter has them. None after `proved_nothing` without an adapter.
pub fn device(features: gpu::Features) -> Option<(gpu::Adapter, gpu::Device, gpu::Queue)> {
    let adapter = self::adapter()?;
    let info = adapter.get_info();
    eprintln!(
        "adapter: {} ({:?}), driver {}",
        info.name, info.backend, info.driver_info
    );
    let desc = gpu::DeviceDescriptor {
        required_features: features & adapter.features(),
        ..Default::default()
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&desc)).expect("a device");
    Some((adapter, device, queue))
}

/// A colour target of the pictures' size and format that can be read back.
pub fn target(device: &gpu::Device, layers: u32) -> gpu::Texture {
    device.create_texture(&gpu::TextureDescriptor {
        label: Some("picture"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: FORMAT,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// The RGBA bytes of `layer` of `texture`, tightly packed, after the commands of `encoder`.
pub fn read(
    device: &gpu::Device,
    queue: &gpu::Queue,
    mut encoder: gpu::CommandEncoder,
    texture: &gpu::Texture,
    layer: u32,
) -> Vec<u8> {
    let row = (SIZE * 4).next_multiple_of(gpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("readback"),
        size: (row * SIZE) as u64,
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        gpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: gpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: gpu::TextureAspect::All,
        },
        gpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(SIZE),
            },
        },
        gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));
    let (send, receive) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(gpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
    let _ = device.poll(gpu::PollType::wait_indefinitely());
    receive.recv().expect("the callback").expect("mapped");
    let padded = readback.slice(..).get_mapped_range().to_vec();
    let mut rgba = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for line in padded.chunks_exact(row as usize) {
        rgba.extend_from_slice(&line[..(SIZE * 4) as usize]);
    }
    rgba
}

/// How far two pictures are apart: the mean of every channel's difference, and the fraction of
/// channels more than 32 apart.
pub fn difference(expected: &[u8], actual: &[u8]) -> (f64, f64) {
    assert_eq!(expected.len(), actual.len(), "pictures of one size");
    let (mut sum, mut outliers) = (0u64, 0usize);
    for (a, b) in expected.iter().zip(actual) {
        let diff = a.abs_diff(*b);
        sum += diff as u64;
        if diff > OUTLIER_DIFFERENCE {
            outliers += 1;
        }
    }
    let channels = actual.len() as f64;
    (sum as f64 / channels, outliers as f64 / channels)
}

fn folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

/// The expected-failure list of the adapter's platform, if it has one: lines of
/// `<picture>  <why>`, `#` for comments. Lavapipe by its name; the Android emulator and the
/// browser have their lists, which nothing runs yet.
pub fn expected_failures(adapter: &gpu::Adapter) -> Vec<String> {
    let name = adapter.get_info().name.to_lowercase();
    let list = if name.contains("llvmpipe") {
        "golden_lavapipe_expected.txt"
    } else {
        return Vec::new();
    };
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(list);
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .filter_map(|line| line.split_whitespace().next().map(str::to_string))
        .collect()
}

/// Judges `actual` against `tests/golden/<name>.png`: None when it matches, else why not, with
/// `<name>.actual.png` written beside it for the evidence. `BGPU_UPDATE_GOLDEN=1` writes the
/// golden instead. A missing golden is a failure that writes the actual picture: a new picture
/// is looked at before it becomes the golden.
pub fn judge(name: &str, actual: &[u8]) -> Option<String> {
    let golden = folder().join(format!("{name}.png"));
    let written = folder().join(format!("{name}.actual.png"));
    let encoded = png::encode(SIZE, SIZE, actual);
    if std::env::var("BGPU_UPDATE_GOLDEN").as_deref() == Ok("1") {
        std::fs::create_dir_all(folder()).expect("the golden folder");
        std::fs::write(&golden, &encoded).expect("the golden written");
        let _ = std::fs::remove_file(&written);
        return None;
    }
    let keep = || {
        let _ = std::fs::create_dir_all(folder());
        let _ = std::fs::write(&written, &encoded);
    };
    let bytes = match std::fs::read(&golden) {
        Ok(bytes) => bytes,
        Err(_) => {
            keep();
            return Some(format!(
                "no golden {}: {} written; look at it, then BGPU_UPDATE_GOLDEN=1",
                golden.display(),
                written.display()
            ));
        }
    };
    let expected = match png::decode(&bytes) {
        Ok((w, h, rgba)) if (w, h) == (SIZE, SIZE) => rgba,
        Ok((w, h, _)) => return Some(format!("the golden is {w} x {h}, not {SIZE} x {SIZE}")),
        Err(why) => return Some(format!("the golden does not read: {why}")),
    };
    let (mean, outliers) = difference(&expected, actual);
    let line = format!("mean {mean:.3}, outliers {:.3} %", outliers * 100.0);
    if mean <= MEAN_TOLERANCE && outliers <= OUTLIER_FRACTION {
        let _ = std::fs::remove_file(&written);
        eprintln!("golden {name}: ok ({line})");
        return None;
    }
    keep();
    Some(format!("{line}; {} written", written.display()))
}
