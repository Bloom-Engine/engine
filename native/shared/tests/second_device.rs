//! A second device in one process, after the first is gone.
//!
//! The patched wgpu-core pools the staging buffers of `queue.write_buffer`
//! (`third_party/wgpu-core-patched/BLOOM_PATCH.md`). That pool once outlived
//! its device, and a later device that the allocator put at the same address
//! was handed the dead device's buffers: on Vulkan an invalid `VkBuffer` in the
//! copy, and a crash in MoltenVK. Android makes a second device when the
//! Activity is made anew.
//!
//! The test makes devices one after another; each writes buffers of the pooled
//! sizes and waits for the writes, so that its staging buffers are back in the
//! pool when it goes. With `WGPU_VALIDATION=1 WGPU_DEBUG=1` on Vulkan the
//! validation layer must stay silent about buffers and about what is left when
//! a device is destroyed; without the layer the test still fails by crashing.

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
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::all()),
            flags: wgpu::InstanceFlags::default().with_env(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()));
        let Ok(adapter) = adapter else {
            assert!(
                std::env::var_os("WGPU_BACKEND").is_none(),
                "WGPU_BACKEND is set, and no adapter of that backend was found"
            );
            eprintln!("skip: no GPU adapter");
            return;
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("a device");
        if round == 0 {
            let info = adapter.get_info();
            eprintln!("second_device adapter: {} ({:?})", info.name, info.backend);
        }
        // Sizes in several of the pool's classes, a few of each, over several submits.
        for submit in 0..3u64 {
            for size in [256u64, 1024, 4096, 65536] {
                for copy in 0..3u64 {
                    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("second_device"),
                        size,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    });
                    let byte = (round + submit + copy) as u8;
                    queue.write_buffer(&buffer, 0, &vec![byte; size as usize]);
                }
            }
            queue.submit([]);
            device
                .poll(wgpu::PollType::wait_indefinitely())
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
