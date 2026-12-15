//! A second device in one process, after the first is gone, on whichever backend the build has.
//!
//! Android makes a second device when the Activity is made anew, so no backend may hand a new
//! device anything of an old one (staging memory, pools, caches). It was found on wgpu (gone,
//! issue 402): the patched wgpu-core pooled the staging buffers of `queue.write_buffer`, and that
//! pool once outlived its device, so a later device that the allocator put at the same address
//! was handed the dead device's buffers: on Vulkan an invalid `VkBuffer` in the copy, and a crash
//! in MoltenVK. Bloom's backends stage their writes too.
//!
//! The test makes devices one after another; each writes buffers of the pooled
//! sizes and waits for the writes, so that its staging buffers are back in the
//! pool when it goes. With `BGPU_VALIDATION=1 BGPU_DEBUG=1` on Vulkan the
//! validation layer must stay silent about buffers and about what is left when
//! a device is destroyed; without the layer the test still fails by crashing.

use bgpu::gpu;
use std::sync::Mutex;

static MESSAGES: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Messages;

impl log::Log for Messages {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Warn
    }
    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            MESSAGES.lock().unwrap().push(record.args().to_string());
        }
    }
    fn flush(&self) {}
}

#[test]
fn a_second_device_gets_no_buffer_of_the_first() {
    if log::set_logger(&Messages).is_ok() {
        log::set_max_level(log::LevelFilter::Warn);
    }
    let mut devices = 0;
    for round in 0..8u64 {
        let mut descriptor = gpu::InstanceDescriptor::new_without_display_handle_from_env();
        descriptor.flags = descriptor.flags.with_env();
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
            ..descriptor
        });
        let adapter =
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()));
        let Ok(adapter) = adapter else {
            assert!(
                std::env::var_os("BGPU_BACKEND").is_none(),
                "BGPU_BACKEND is set, and no adapter of that backend was found"
            );
            eprintln!("skip: no GPU adapter");
            return;
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default()))
                .expect("a device");
        if round == 0 {
            let info = adapter.get_info();
            eprintln!("second_device adapter: {} ({:?})", info.name, info.backend);
        }
        // Sizes in several of the pool's classes, a few of each, over several submits.
        for submit in 0..3u64 {
            for size in [256u64, 1024, 4096, 65536] {
                for copy in 0..3u64 {
                    let buffer = device.create_buffer(&gpu::BufferDescriptor {
                        label: Some("second_device"),
                        size,
                        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    });
                    let byte = (round + submit + copy) as u8;
                    queue.write_buffer(&buffer, 0, &vec![byte; size as usize]);
                }
            }
            let encoder =
                device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
            queue.submit(std::iter::once(encoder.finish()));
            device
                .poll(gpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("the device, idle");
        }
        devices += 1;
    }
    let messages = MESSAGES.lock().unwrap();
    let bad: Vec<&String> = messages
        .iter()
        .filter(|message| {
            ["Buffer", "vkDestroyDevice", "Threading"]
                .iter()
                .any(|word| message.contains(word))
        })
        .collect();
    eprintln!(
        "second_device: {devices} devices, {} messages, {} of them bad",
        messages.len(),
        bad.len()
    );
    assert!(
        bad.is_empty(),
        "the validation layer, about buffers or devices: {:#?}",
        &bad[..bad.len().min(3)]
    );
}
