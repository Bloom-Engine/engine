//! Mapping on the build's backend, through the facade only (`mapping.rs`): a buffer mapped when made
//! in memory the CPU does not see, one in memory it does, and write mapping by `map_async`. Each
//! writes a pattern, copies it into a readback buffer and compares the bytes; each checks the
//! states WebGPU names on the way.
//!
//! Without an adapter it says so on a "skip:" line and proves nothing; with
//! `BLOOM_GPU_TESTS_REQUIRED=1` (the vulkan-lavapipe job), or on a macOS CI runner, that is a
//! failure, as in `clear_tests.rs`.

use crate::gpu::{self, BufferMapState, BufferUsages};

const SIZE: u64 = 256;

fn device() -> Option<(gpu::Device, gpu::Queue)> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..gpu::InstanceDescriptor::new_without_display_handle_from_env()
    });
    let found =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()
            .and_then(|adapter| {
                let info = adapter.get_info();
                eprintln!("mapping: {} ({:?})", info.name, info.backend);
                pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default())).ok()
            });
    if found.is_none() {
        // A macOS CI runner always has a GPU (Metal), so none there is a failure.
        assert!(
            std::env::var_os("CI").is_none() || !cfg!(target_os = "macos"),
            "mapping: no device on a macOS CI runner"
        );
        crate::test_device::proved_nothing("mapping: no device");
    }
    found
}

fn pattern(seed: u8) -> Vec<u8> {
    (0..SIZE as usize)
        .map(|at| (at as u8).wrapping_mul(7).wrapping_add(seed))
        .collect()
}

fn wait(device: &gpu::Device) {
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
}

/// Maps `buffer` for `mode` and waits, checking the state goes `Pending`, then `Mapped`.
fn map(device: &gpu::Device, buffer: &gpu::Buffer, mode: gpu::MapMode) {
    let (send, receive) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(mode, move |result| {
        let _ = send.send(result);
    });
    assert_eq!(buffer.map_state(), BufferMapState::Pending);
    wait(device);
    receive
        .recv()
        .expect("the map callback ran")
        .expect("the buffer mapped");
    assert_eq!(buffer.map_state(), BufferMapState::Mapped);
    assert_eq!(
        buffer.clone().map_state(),
        BufferMapState::Mapped,
        "a clone sees the same state"
    );
}

/// `from`'s bytes, copied by the GPU into a readback buffer.
fn read_back(device: &gpu::Device, queue: &gpu::Queue, from: &gpu::Buffer) -> Vec<u8> {
    let readback = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("mapping readback"),
        size: SIZE,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("mapping readback"),
    });
    encoder.copy_buffer_to_buffer(from, 0, &readback, 0, SIZE);
    queue.submit(Some(encoder.finish()));
    map(device, &readback, gpu::MapMode::Read);
    let bytes = readback.slice(..).get_mapped_range().to_vec();
    readback.unmap();
    assert_eq!(readback.map_state(), BufferMapState::Unmapped);
    bytes
}

fn mapped_when_made(device: &gpu::Device, usage: BufferUsages) -> gpu::Buffer {
    let buffer = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("mapped when made"),
        size: SIZE,
        usage,
        mapped_at_creation: true,
    });
    assert_eq!(buffer.map_state(), BufferMapState::Mapped);
    buffer
}

#[test]
fn a_buffer_mapped_when_made_holds_what_was_written() {
    let Some((device, queue)) = device() else {
        return;
    };
    // GPU memory (written at `unmap` through the queue), then memory the CPU sees.
    let cases = [
        ("gpu memory", BufferUsages::STORAGE | BufferUsages::COPY_SRC),
        // No MAP_* usage, as a uniform buffer filled once (review of pull request 457).
        ("uniform", BufferUsages::UNIFORM | BufferUsages::COPY_SRC),
        (
            "cpu memory",
            BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
        ),
    ];
    for (seed, (what, usage)) in cases.into_iter().enumerate() {
        let buffer = mapped_when_made(&device, usage);
        {
            let mut range = buffer.slice(..).get_mapped_range_mut();
            assert!(
                range.iter().all(|&byte| byte == 0),
                "{what}: zeroed when made"
            );
            range.copy_from_slice(&pattern(seed as u8));
        }
        buffer.unmap();
        assert_eq!(buffer.map_state(), BufferMapState::Unmapped);
        assert_eq!(
            read_back(&device, &queue, &buffer),
            pattern(seed as u8),
            "{what}"
        );
        eprintln!("mapping: mapped when made, {what}: ok");
    }
}

#[test]
fn map_async_for_writing_reaches_the_gpu() {
    let Some((device, queue)) = device() else {
        return;
    };
    let buffer = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("mapped to write"),
        size: SIZE,
        usage: BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    assert_eq!(buffer.map_state(), BufferMapState::Unmapped);
    for seed in [3, 9] {
        map(&device, &buffer, gpu::MapMode::Write);
        // Half a range at a time: the second half starts where the first ends.
        let all = pattern(seed);
        let half = SIZE / 2;
        buffer
            .slice(..half)
            .get_mapped_range_mut()
            .copy_from_slice(&all[..half as usize]);
        buffer
            .slice(half..)
            .get_mapped_range_mut()
            .copy_from_slice(&all[half as usize..]);
        buffer.unmap();
        assert_eq!(buffer.map_state(), BufferMapState::Unmapped);
        assert_eq!(read_back(&device, &queue, &buffer), all, "seed {seed}");
    }
    eprintln!("mapping: map_async to write: ok");
}
