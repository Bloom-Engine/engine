//! A Vulkan device for this folder's tests, without wgpu, with the validation
//! layer on and its messages kept. A test ends with `Rig::finish`, which fails
//! on any message.
//!
//! Without a Vulkan loader or a device (a Windows CI runner has the loader alone),
//! `Rig::try_new` says why on a "skip:" line and the test passes having proved nothing. With a
//! device and no validation layer the test runs without it, and a line says the layer's silence
//! proves nothing. `BLOOM_VULKAN_RIG_REQUIRED=1` makes either a failure: the lavapipe job sets
//! it, so it fails if it loses the layer or the device.

use ash::vk;
use std::ffi::{c_void, CStr};
use std::sync::Mutex;

static MESSAGES: Mutex<Vec<String>> = Mutex::new(Vec::new());

unsafe extern "system" fn heard(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    let text = unsafe { CStr::from_ptr((*data).p_message) }
        .to_string_lossy()
        .into_owned();
    MESSAGES
        .lock()
        .unwrap()
        .push(format!("{severity:?}: {text}"));
    vk::FALSE
}

pub struct Rig {
    _entry: ash::Entry,
    instance: ash::Instance,
    /// The validation layer's messenger, when the layer is there.
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub family: u32,
    pool: vk::CommandPool,
}

fn required() -> bool {
    std::env::var("BLOOM_VULKAN_RIG_REQUIRED").as_deref() == Ok("1")
}

/// What a rig cannot do without: `None` and a "skip:" line, or a failure when
/// `BLOOM_VULKAN_RIG_REQUIRED=1`.
fn missing(what: &str) -> Option<Rig> {
    if required() {
        panic!("{what}, and BLOOM_VULKAN_RIG_REQUIRED=1");
    }
    eprintln!("skip: the Vulkan test rig: {what}; the test proved nothing");
    None
}

impl Rig {
    /// The rig, or `None` after a "skip:" line where this computer cannot have one (see the
    /// file's comment).
    pub fn try_new() -> Option<Self> {
        unsafe {
            let Ok(entry) = ash::Entry::load() else {
                return missing("no Vulkan loader");
            };
            let layer = c"VK_LAYER_KHRONOS_validation";
            let layers = entry
                .enumerate_instance_layer_properties()
                .unwrap_or_default();
            let validated = layers.iter().any(|l| l.layer_name_as_c_str() == Ok(layer));
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
            let layer_names: Vec<_> = validated.then(|| layer.as_ptr()).into_iter().collect();
            let offered = entry
                .enumerate_instance_extension_properties(None)
                .unwrap_or_default();
            let has = |name: &std::ffi::CStr| {
                offered
                    .iter()
                    .any(|e| e.extension_name_as_c_str() == Ok(name))
            };
            let mut extensions = Vec::new();
            // The layer brings the messenger's extension.
            if validated {
                extensions.push(ash::ext::debug_utils::NAME.as_ptr());
            }
            // MoltenVK is a portability driver: the loader hides it unless asked.
            let mut flags = vk::InstanceCreateFlags::empty();
            if has(ash::khr::portability_enumeration::NAME) {
                extensions.push(ash::khr::portability_enumeration::NAME.as_ptr());
                flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
            }
            let Ok(instance) = entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&app)
                    .enabled_layer_names(&layer_names)
                    .enabled_extension_names(&extensions)
                    .flags(flags),
                None,
            ) else {
                return missing("no Vulkan 1.1 instance");
            };
            let devices = instance.enumerate_physical_devices().unwrap_or_default();
            let Some(&physical) = devices.first() else {
                instance.destroy_instance(None);
                return missing("no Vulkan device");
            };
            if !validated {
                if required() {
                    instance.destroy_instance(None);
                    panic!("VK_LAYER_KHRONOS_validation is not installed where the loader looks, and BLOOM_VULKAN_RIG_REQUIRED=1");
                }
                eprintln!("skip: the Vulkan test rig runs without the validation layer (not installed where the loader looks); its silence proves nothing");
            }
            let debug = validated.then(|| {
                let debug = ash::ext::debug_utils::Instance::new(&entry, &instance);
                let messenger = debug
                    .create_debug_utils_messenger(
                        &vk::DebugUtilsMessengerCreateInfoEXT::default()
                            .message_severity(
                                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                            )
                            .message_type(
                                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                            )
                            .pfn_user_callback(Some(heard)),
                        None,
                    )
                    .expect("a messenger");
                (debug, messenger)
            });
            let families = instance.get_physical_device_queue_family_properties(physical);
            let family = families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .expect("a graphics queue") as u32;
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities)];
            let available = instance
                .enumerate_device_extension_properties(physical)
                .expect("extensions");
            let subset = c"VK_KHR_portability_subset";
            let mut device_extensions = Vec::new();
            if available
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(subset))
            {
                device_extensions.push(subset.as_ptr());
            }
            let device = instance
                .create_device(
                    physical,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&queues)
                        .enabled_extension_names(&device_extensions),
                    None,
                )
                .expect("a device");
            let queue = device.get_device_queue(family, 0);
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .expect("a command pool");
            MESSAGES.lock().unwrap().clear();
            Some(Self {
                _entry: entry,
                instance,
                debug,
                physical,
                device,
                queue,
                family,
                pool,
            })
        }
    }

    /// Memory of a type that has all of `wanted`, bound by the caller.
    pub fn allocate(
        &self,
        needs: vk::MemoryRequirements,
        wanted: vk::MemoryPropertyFlags,
    ) -> vk::DeviceMemory {
        unsafe {
            let memory = self
                .instance
                .get_physical_device_memory_properties(self.physical);
            let index = (0..memory.memory_type_count)
                .find(|i| {
                    needs.memory_type_bits & (1 << i) != 0
                        && memory.memory_types[*i as usize]
                            .property_flags
                            .contains(wanted)
                })
                .expect("a memory type");
            self.device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(needs.size)
                        .memory_type_index(index),
                    None,
                )
                .expect("memory")
        }
    }

    /// A 2D image with memory, and a view of all of it.
    pub fn image(
        &self,
        format: vk::Format,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
    ) -> (vk::Image, vk::DeviceMemory, vk::ImageView) {
        unsafe {
            let image = self
                .device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(vk::Extent3D {
                            width,
                            height,
                            depth: 1,
                        })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .usage(usage),
                    None,
                )
                .expect("an image");
            let memory = self.allocate(
                self.device.get_image_memory_requirements(image),
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            );
            self.device
                .bind_image_memory(image, memory, 0)
                .expect("bound");
            let aspect = if super::convert::is_depth(format) {
                vk::ImageAspectFlags::DEPTH
            } else {
                vk::ImageAspectFlags::COLOR
            };
            let view = self
                .device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(aspect)
                                .level_count(1)
                                .layer_count(1),
                        ),
                    None,
                )
                .expect("a view");
            (image, memory, view)
        }
    }

    /// A buffer the test can read, with its memory.
    pub fn buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> (vk::Buffer, vk::DeviceMemory) {
        unsafe {
            let buffer = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(usage),
                    None,
                )
                .expect("a buffer");
            let memory = self.allocate(
                self.device.get_buffer_memory_requirements(buffer),
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            );
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .expect("bound");
            (buffer, memory)
        }
    }

    pub fn read(&self, memory: vk::DeviceMemory, size: usize) -> Vec<u8> {
        unsafe {
            let at = self
                .device
                .map_memory(memory, 0, size as u64, vk::MemoryMapFlags::empty())
                .expect("mapped");
            let bytes = std::slice::from_raw_parts(at.cast::<u8>(), size).to_vec();
            self.device.unmap_memory(memory);
            bytes
        }
    }

    /// Records with `record`, submits and waits.
    pub fn run(&self, record: impl FnOnce(vk::CommandBuffer)) {
        unsafe {
            let commands = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .expect("a command buffer")[0];
            self.device
                .begin_command_buffer(commands, &vk::CommandBufferBeginInfo::default())
                .expect("begun");
            record(commands);
            self.device.end_command_buffer(commands).expect("ended");
            let list = [commands];
            let submit = [vk::SubmitInfo::default().command_buffers(&list)];
            self.device
                .queue_submit(self.queue, &submit, vk::Fence::null())
                .expect("submitted");
            self.device.queue_wait_idle(self.queue).expect("finished");
            self.device.free_command_buffers(self.pool, &list);
        }
    }

    /// A change of layout of all of a colour or depth image.
    pub fn turn(
        &self,
        commands: vk::CommandBuffer,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) {
        let barrier = [vk::ImageMemoryBarrier::default()
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .level_count(1)
                    .layer_count(1),
            )
            .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .old_layout(from)
            .new_layout(to)];
        unsafe {
            self.device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barrier,
            );
        }
    }

    /// Ends the test: destroys the device and fails if the validation layer said anything.
    pub fn finish(self) {
        unsafe {
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            if let Some((debug, messenger)) = &self.debug {
                debug.destroy_debug_utils_messenger(*messenger, None);
            }
            self.instance.destroy_instance(None);
        }
        let messages = std::mem::take(&mut *MESSAGES.lock().unwrap());
        assert!(
            messages.is_empty(),
            "the validation layer:\n{}",
            messages.join("\n")
        );
    }
}
