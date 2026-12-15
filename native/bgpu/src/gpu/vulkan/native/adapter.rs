//! The Vulkan loader, the GPUs it lists, and what each can do.

use super::core::{Core, Loaded};
use super::device::Shared;
use super::{Device, Queue};
use crate::gpu::vulkan::cook::{Checks, Zeroing};
use crate::gpu::AdapterInfo;
use crate::gpu::{Backends, InstanceDescriptor, InstanceFlags, RequestAdapterOptions};
use crate::gpu::{DeviceDescriptor, Features, Limits, RequestAdapterError};
use ash::vk;
use std::ffi::{c_void, CStr};
use std::future::{ready, Ready};
use std::sync::Arc;

/// None where there is no Vulkan loader or it lists no instance.
#[derive(Clone)]
pub struct Instance(Option<Arc<Loaded>>);

impl std::fmt::Debug for Instance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Instance({})", self.0.is_some())
    }
}

#[derive(Clone)]
pub struct Adapter {
    pub(super) loaded: Arc<Loaded>,
    pub(super) physical: vk::PhysicalDevice,
}

impl std::fmt::Debug for Adapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Adapter({:?})", self.physical)
    }
}

#[derive(Clone, Debug)]
pub struct RequestDeviceError(String);

impl std::fmt::Display for RequestDeviceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for RequestDeviceError {}

/// What the validation layer says goes to the log, as wgpu's does.
unsafe extern "system" fn heard(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    let text = unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy();
    // naga's stride on workgroup arrays (wgpu issue 7696). wgpu drops the message too.
    if text.contains("VUID-StandaloneSpirv-None-10684") {
        super::core::HIDDEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return vk::FALSE;
    }
    eprintln!("gpu validation: {severity:?}: {text}");
    vk::FALSE
}

/// The Vulkan loader: where the system's search finds it, else, on a Mac, where Homebrew puts
/// it (`/opt/homebrew/lib` on Apple's chips, `/usr/local/lib` on Intel), which dyld does not
/// search by itself; MoltenVK is found through it (portability, below). No loader: said, and
/// no Vulkan adapter.
fn entry() -> Option<ash::Entry> {
    let error = match unsafe { ash::Entry::load() } {
        Ok(entry) => return Some(entry),
        Err(error) => error,
    };
    #[cfg(target_os = "macos")]
    for path in [
        "/opt/homebrew/lib/libvulkan.1.dylib",
        "/usr/local/lib/libvulkan.1.dylib",
    ] {
        if let Ok(entry) = unsafe { ash::Entry::load_from(path) } {
            return Some(entry);
        }
    }
    log::warn!("bloom vulkan: no Vulkan loader ({error}), so no Vulkan adapter");
    None
}

fn load(flags: InstanceFlags, options: crate::gpu::Options) -> Option<Loaded> {
    unsafe {
        let entry = entry()?;
        let has = |list: &[vk::ExtensionProperties], name: &CStr| {
            list.iter().any(|e| e.extension_name_as_c_str() == Ok(name))
        };
        let extensions = entry.enumerate_instance_extension_properties(None).ok()?;
        let layers = entry.enumerate_instance_layer_properties().ok()?;
        let validation = c"VK_LAYER_KHRONOS_validation";
        let mut validate = flags.contains(InstanceFlags::VALIDATION)
            && layers
                .iter()
                .any(|l| l.layer_name_as_c_str() == Ok(validation));
        let debug = (validate || flags.contains(InstanceFlags::DEBUG))
            && has(&extensions, ash::ext::debug_utils::NAME);
        let mut names = Vec::new();
        let mut create = vk::InstanceCreateFlags::empty();
        // MoltenVK is a portability driver: the loader hides it unless asked.
        if has(&extensions, ash::khr::portability_enumeration::NAME) {
            names.push(ash::khr::portability_enumeration::NAME.as_ptr());
            create |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        if debug {
            names.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        // A surface needs the general extension and the one of the window system.
        let wanted = super::surface::instance_extensions();
        let surfaces = has(&extensions, ash::khr::surface::NAME)
            && wanted.iter().any(|name| has(&extensions, name));
        if surfaces {
            names.push(ash::khr::surface::NAME.as_ptr());
            for name in wanted.iter().filter(|name| has(&extensions, name)) {
                names.push(name.as_ptr());
            }
        }
        let app = vk::ApplicationInfo::default()
            .application_name(c"bloom")
            .api_version(vk::API_VERSION_1_1);
        let instance = |validate: bool| {
            let layers: Vec<_> = validate.then(|| validation.as_ptr()).into_iter().collect();
            let info = vk::InstanceCreateInfo::default()
                .application_info(&app)
                .enabled_layer_names(&layers)
                .enabled_extension_names(&names)
                .flags(create);
            entry.create_instance(&info, None)
        };
        // A layer listed that does not load: Homebrew's manifest names its library without a
        // folder, which only DYLD_FALLBACK_LIBRARY_PATH finds. Without it, not without Vulkan.
        let raw = match instance(validate) {
            Err(vk::Result::ERROR_LAYER_NOT_PRESENT) if validate => {
                log::warn!("bloom vulkan: the validation layer is listed and does not load");
                validate = false;
                instance(false)
            }
            raw => raw,
        };
        let raw = match raw {
            Ok(raw) => raw,
            Err(error) => {
                log::warn!("bloom vulkan: no instance ({error:?}), so no Vulkan adapter");
                return None;
            }
        };
        // Once per process, so a run that asked for validation shows whether it got it: zero
        // messages mean nothing when the layer is not there (tools/vulkan_run.py reads the line).
        if flags.contains(InstanceFlags::VALIDATION) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| match validate {
                true => eprintln!("bloom vulkan: validation layer on"),
                false => eprintln!("bloom vulkan: validation layer asked for and not found"),
            });
        }
        let debug = debug.then(|| {
            let debug = ash::ext::debug_utils::Instance::new(&entry, &raw);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                        | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                )
                .pfn_user_callback(Some(heard));
            let messenger = debug.create_debug_utils_messenger(&info, None);
            (debug, messenger.expect("gpu: a debug messenger"))
        });
        Some(Loaded {
            entry,
            raw,
            surfaces,
            debug,
            options,
        })
    }
}

fn not_found() -> RequestAdapterError {
    RequestAdapterError::NotFound {
        active_backends: crate::gpu::Backends::VULKAN,
        requested_backends: crate::gpu::Backends::VULKAN,
        supported_backends: crate::gpu::Backends::VULKAN,
        no_fallback_backends: crate::gpu::Backends::empty(),
        no_adapter_backends: crate::gpu::Backends::VULKAN,
        incompatible_surface_backends: crate::gpu::Backends::empty(),
    }
}

impl Instance {
    pub fn new(desc: InstanceDescriptor) -> Self {
        let vulkan = desc.backends.contains(Backends::VULKAN);
        let loaded = vulkan.then(|| load(desc.flags, desc.options));
        Self(loaded.flatten().map(Arc::new))
    }

    pub(super) fn loaded(&self) -> Option<&Arc<Loaded>> {
        self.0.as_ref()
    }

    /// Discrete GPUs first, then integrated ones, software last. `Options::adapter` (part of a
    /// name) puts the GPUs of that name before all others: a
    /// comparison with another backend on a computer with two GPUs must be on one of them.
    fn adapters(&self) -> Vec<Adapter> {
        let Some(loaded) = &self.0 else {
            return Vec::new();
        };
        let mut devices = unsafe { loaded.raw.enumerate_physical_devices() }.unwrap_or_default();
        // Below Vulkan 1.1 a device is not offered: the backend calls 1.1 functions on it. Without
        // a device the app says it is below Bloom's minimum (bloom-shared's `minimum`) instead of failing.
        devices.retain(|physical| {
            let properties = unsafe { loaded.raw.get_physical_device_properties(*physical) };
            let offered = offered(properties.api_version);
            if !offered {
                eprintln!(
                    "bloom vulkan: {} offers Vulkan {}.{}, below 1.1: not used",
                    properties
                        .device_name_as_c_str()
                        .unwrap_or_default()
                        .to_string_lossy(),
                    vk::api_version_major(properties.api_version),
                    vk::api_version_minor(properties.api_version),
                );
            }
            offered
        });
        let wanted = loaded.options.adapter.clone();
        devices.sort_by_key(|physical| {
            let properties = unsafe { loaded.raw.get_physical_device_properties(*physical) };
            let name = properties
                .device_name_as_c_str()
                .unwrap_or_default()
                .to_string_lossy();
            let named = wanted
                .as_ref()
                .is_some_and(|wanted| name.contains(wanted.as_str()));
            let kind = match properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                _ => 3,
            };
            (!named, kind)
        });
        let adapter = |physical| Adapter {
            loaded: loaded.clone(),
            physical,
        };
        devices.into_iter().map(adapter).collect()
    }

    pub fn request_adapter(
        &self,
        _: &RequestAdapterOptions<'_, '_>,
    ) -> Ready<Result<Adapter, RequestAdapterError>> {
        ready(self.adapters().into_iter().next().ok_or_else(not_found))
    }

    pub fn enumerate_adapters(&self, backends: Backends) -> Ready<Vec<Adapter>> {
        ready(match backends.contains(Backends::VULKAN) {
            true => self.adapters(),
            false => Vec::new(),
        })
    }
}

impl Adapter {
    fn properties(&self) -> vk::PhysicalDeviceProperties {
        unsafe {
            self.loaded
                .raw
                .get_physical_device_properties(self.physical)
        }
    }

    /// The formats of WebGPU's "24plus" depth formats here (`DepthFormats`): 32-bit where the
    /// device draws into it, else the 24-bit format Vulkan then promises.
    pub(super) fn depth_formats(&self) -> crate::gpu::vulkan::convert::DepthFormats {
        #[cfg(test)]
        if DEPTH_24.with(|on| on.get()) {
            return crate::gpu::vulkan::convert::DepthFormats {
                depth24plus: vk::Format::X8_D24_UNORM_PACK32,
                depth24plus_stencil8: vk::Format::D24_UNORM_S8_UINT,
            };
        }
        let pick = |preferred, other| {
            if self.depth_stencil_target(preferred) {
                preferred
            } else {
                other
            }
        };
        crate::gpu::vulkan::convert::DepthFormats {
            depth24plus: pick(vk::Format::D32_SFLOAT, vk::Format::X8_D24_UNORM_PACK32),
            depth24plus_stencil8: pick(
                vk::Format::D32_SFLOAT_S8_UINT,
                vk::Format::D24_UNORM_S8_UINT,
            ),
        }
    }

    /// Whether `format` can be a depth-stencil target, in optimal tiling (as textures are made).
    pub(super) fn depth_stencil_target(&self, format: vk::Format) -> bool {
        let properties = unsafe {
            self.loaded
                .raw
                .get_physical_device_format_properties(self.physical, format)
        };
        properties
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
    }

    fn supported(&self) -> vk::PhysicalDeviceFeatures {
        unsafe { self.loaded.raw.get_physical_device_features(self.physical) }
    }

    /// What the device can do with arrays of textures, if it has the extension for them.
    fn indexing(&self) -> Option<vk::PhysicalDeviceDescriptorIndexingFeatures<'static>> {
        let name = ash::ext::descriptor_indexing::NAME;
        let extensions = self.extensions();
        if !extensions
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(name))
        {
            return None;
        }
        let mut indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default();
        let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut indexing);
        unsafe {
            self.loaded
                .raw
                .get_physical_device_features2(self.physical, &mut all)
        };
        Some(vk::PhysicalDeviceDescriptorIndexingFeatures {
            p_next: std::ptr::null_mut(),
            ..indexing
        })
    }

    /// Whether the driver can zero workgroup memory (`VK_KHR_zero_initialize_workgroup_memory`,
    /// core in Vulkan 1.3), as wgpu-hal has it do. The shader's own zeroing is a loop of
    /// stores and a barrier in every dispatch that has workgroup memory, which costs time
    /// (`cook::Zeroing`). `BGPU_MEASURE_ZERO_IN_SHADER=1` keeps the shader's, to compare.
    fn zero_by_device(&self) -> bool {
        if crate::gpu::measure::var("ZERO_IN_SHADER").as_deref() == Some("1") {
            return false;
        }
        let name = ash::khr::zero_initialize_workgroup_memory::NAME;
        if !self
            .extensions()
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(name))
        {
            return false;
        }
        let mut zero = vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures::default();
        let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut zero);
        unsafe {
            self.loaded
                .raw
                .get_physical_device_features2(self.physical, &mut all)
        };
        zero.shader_zero_initialize_workgroup_memory == vk::TRUE
    }

    /// Whether the device checks the shaders' buffer and image accesses itself, as wgpu-hal
    /// relies on when it can: `robustBufferAccess2` (`VK_EXT_robustness2`) and robust image
    /// access (`robustImageAccess2`, or `VK_EXT_image_robustness`). The shaders are then cooked
    /// without clamps of their own (`cook::Checks::ByDevice`): on a Radeon 760M (RADV) the
    /// clamps cost the shadow and TAA passes 2 to 5 %. `Some(true)` if image access comes from
    /// `VK_EXT_image_robustness` rather than robustness2. The option
    /// `debug.shader_checks` keeps the shaders' clamps, to compare.
    fn robust(&self) -> Option<bool> {
        if crate::gpu::vocab::SHADER_CHECKS.get() == Some(true)
            || self.supported().robust_buffer_access != vk::TRUE
        {
            return None;
        }
        let extensions = self.extensions();
        let has = |name: &CStr| {
            extensions
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(name))
        };
        if !has(ash::ext::robustness2::NAME) {
            return None;
        }
        let image_extension = has(ash::ext::image_robustness::NAME);
        let mut robustness2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut image = vk::PhysicalDeviceImageRobustnessFeatures::default();
        let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut robustness2);
        if image_extension {
            all = all.push_next(&mut image);
        }
        unsafe {
            self.loaded
                .raw
                .get_physical_device_features2(self.physical, &mut all)
        };
        if robustness2.robust_buffer_access2 != vk::TRUE {
            None
        } else if robustness2.robust_image_access2 == vk::TRUE {
            Some(false)
        } else if image.robust_image_access == vk::TRUE {
            Some(true)
        } else {
            None
        }
    }

    /// Arrays of textures and samplers indexed by any value, as wgpu-hal asks: every kind of
    /// binding at once, or none.
    fn arrays(&self) -> bool {
        self.supported().shader_sampled_image_array_dynamic_indexing == vk::TRUE
            && self.indexing().is_some_and(|has| {
                has.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
                    && has.descriptor_binding_sampled_image_update_after_bind == vk::TRUE
                    && has.shader_storage_image_array_non_uniform_indexing == vk::TRUE
                    && has.descriptor_binding_storage_image_update_after_bind == vk::TRUE
                    && has.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE
                    && has.descriptor_binding_storage_buffer_update_after_bind == vk::TRUE
            })
    }

    /// Ray queries: the extensions and the features they need, all of them. `Lacking::rays`
    /// decides; else off on Android, where this
    /// backend is the default and no device has run them yet, and on elsewhere, where it is not
    /// the default.
    fn rays(&self) -> bool {
        let wanted = match self.loaded.options.lacking.rays {
            Some(lacking) => !lacking,
            None => !cfg!(target_os = "android"),
        };
        if !wanted {
            return false;
        }
        let available = self.extensions();
        let all = RAYS.iter().all(|name| {
            available
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(*name))
        });
        if !all {
            return false;
        }
        let mut structures = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut queries = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut addresses = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut structures)
            .push_next(&mut queries)
            .push_next(&mut addresses);
        unsafe {
            self.loaded
                .raw
                .get_physical_device_features2(self.physical, &mut features)
        };
        structures.acceleration_structure == vk::TRUE
            && queries.ray_query == vk::TRUE
            && addresses.buffer_device_address == vk::TRUE
    }

    /// The device's numbers for acceleration structures: scratch alignment, then the counts
    /// `limits` reports (primitives and geometries of a mesh, instances of a scene, structures
    /// a stage binds).
    fn structure_properties(&self) -> (u64, [u32; 4]) {
        let mut structures = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut structures);
        unsafe {
            self.loaded
                .raw
                .get_physical_device_properties2(self.physical, &mut all)
        };
        let count = |n: u64| n.min(u64::from(u32::MAX)) as u32;
        (
            u64::from(structures.min_acceleration_structure_scratch_offset_alignment).max(1),
            [
                count(structures.max_primitive_count),
                count(structures.max_geometry_count),
                count(structures.max_instance_count),
                structures.max_per_stage_descriptor_acceleration_structures,
            ],
        )
    }

    /// The queue family the device will use: the first that draws and computes.
    pub(super) fn family(&self) -> Option<u32> {
        let instance = &self.loaded.raw;
        let families =
            unsafe { instance.get_physical_device_queue_family_properties(self.physical) };
        let both = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let found = families.iter().position(|f| f.queue_flags.contains(both));
        found.map(|family| family as u32)
    }

    pub(super) fn extensions(&self) -> Vec<vk::ExtensionProperties> {
        unsafe {
            self.loaded
                .raw
                .enumerate_device_extension_properties(self.physical)
        }
        .unwrap_or_default()
    }

    pub fn get_info(&self) -> AdapterInfo {
        info(&self.loaded, self.physical)
    }

    /// Ray queries only when asked for (`rays`). Timestamps at the ends of passes only
    /// (wgpu's `TIMESTAMP_QUERY`), which is all the engine asks for.
    pub fn features(&self) -> Features {
        let supported = self.supported();
        let mut out = Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        let arrays = Features::TEXTURE_BINDING_ARRAY
            | Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
        // `Lacking::arrays` is a device without them, a
        // Pixel 4a, on a desktop.
        let lacking = self.loaded.options.lacking.arrays;
        let wanted = !lacking.unwrap_or(false);
        out.set(arrays, wanted && self.arrays());
        out.set(
            Features::INDIRECT_FIRST_INSTANCE,
            supported.draw_indirect_first_instance == vk::TRUE,
        );
        out.set(
            Features::TEXTURE_COMPRESSION_BC,
            supported.texture_compression_bc == vk::TRUE,
        );
        out.set(
            Features::TEXTURE_COMPRESSION_ASTC,
            supported.texture_compression_astc_ldr == vk::TRUE,
        );
        out.set(
            Features::TIMESTAMP_QUERY,
            self.properties().limits.timestamp_compute_and_graphics == vk::TRUE,
        );
        // A fragment shader may read which triangle it is in (`@builtin(primitive_index)`) where
        // the device has geometry shaders: that is the feature Vulkan ties the built-in to. The
        // device is made with every feature the GPU has, and the cooker allows every capability.
        out.set(
            Features::PRIMITIVE_INDEX,
            supported.geometry_shader == vk::TRUE,
        );
        // The number of draws read from a buffer: the extension, and several draws from one call.
        out.set(
            Features::MULTI_DRAW_INDIRECT_COUNT,
            supported.multi_draw_indirect == vk::TRUE
                && self.extensions().iter().any(|e| {
                    e.extension_name_as_c_str() == Ok(ash::khr::draw_indirect_count::NAME)
                }),
        );
        // Depth32FloatStencil8 is D32_SFLOAT_S8_UINT, which Vulkan makes optional (it promises
        // it or D24_UNORM_S8_UINT): where the device can draw into it.
        out.set(
            Features::DEPTH32FLOAT_STENCIL8,
            self.depth_stencil_target(vk::Format::D32_SFLOAT_S8_UINT),
        );
        out.set(Features::EXPERIMENTAL_RAY_QUERY, self.rays());
        out
    }

    pub fn limits(&self) -> Limits {
        let has = self.properties().limits;
        // As wgpu-hal counts them.
        let (mut array_elements, mut array_samplers) = (0, 0);
        if self.features().contains(Features::TEXTURE_BINDING_ARRAY) {
            let mut indexing = vk::PhysicalDeviceDescriptorIndexingProperties::default();
            let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut indexing);
            unsafe {
                self.loaded
                    .raw
                    .get_physical_device_properties2(self.physical, &mut all)
            };
            array_elements = indexing
                .max_descriptor_set_update_after_bind_sampled_images
                .min(indexing.max_descriptor_set_update_after_bind_storage_images)
                .min(indexing.max_descriptor_set_update_after_bind_storage_buffers)
                .min(indexing.max_per_stage_descriptor_update_after_bind_sampled_images)
                .min(indexing.max_per_stage_descriptor_update_after_bind_storage_images)
                .min(indexing.max_per_stage_descriptor_update_after_bind_storage_buffers);
            array_samplers = indexing
                .max_descriptor_set_update_after_bind_samplers
                .min(indexing.max_per_stage_descriptor_update_after_bind_samplers);
        }
        // With ray queries the renderer asks for these too (`device_negotiation.rs`): left at
        // zero, its request fails and it falls back to a device without them.
        let [primitives, geometries, instances, structures] =
            match self.features().contains(Features::EXPERIMENTAL_RAY_QUERY) {
                true => self.structure_properties().1,
                false => [0; 4],
            };
        Limits {
            max_blas_primitive_count: primitives,
            max_blas_geometry_count: geometries,
            max_tlas_instance_count: instances,
            max_acceleration_structures_per_shader_stage: structures,
            max_binding_array_elements_per_shader_stage: array_elements,
            max_binding_array_sampler_elements_per_shader_stage: array_samplers,
            max_texture_dimension_1d: has.max_image_dimension1_d,
            max_texture_dimension_2d: has.max_image_dimension2_d,
            max_texture_dimension_3d: has.max_image_dimension3_d,
            max_texture_array_layers: has.max_image_array_layers,
            max_bind_groups: has.max_bound_descriptor_sets.min(8),
            max_bindings_per_bind_group: 1000,
            max_dynamic_uniform_buffers_per_pipeline_layout: has
                .max_descriptor_set_uniform_buffers_dynamic,
            max_dynamic_storage_buffers_per_pipeline_layout: has
                .max_descriptor_set_storage_buffers_dynamic,
            max_sampled_textures_per_shader_stage: has.max_per_stage_descriptor_sampled_images,
            max_samplers_per_shader_stage: has.max_per_stage_descriptor_samplers,
            max_storage_buffers_per_shader_stage: has.max_per_stage_descriptor_storage_buffers,
            max_storage_textures_per_shader_stage: has.max_per_stage_descriptor_storage_images,
            max_uniform_buffers_per_shader_stage: has.max_per_stage_descriptor_uniform_buffers,
            max_uniform_buffer_binding_size: has.max_uniform_buffer_range as u64,
            max_storage_buffer_binding_size: has.max_storage_buffer_range as u64,
            max_vertex_buffers: has.max_vertex_input_bindings.min(16),
            max_buffer_size: 1 << 32,
            max_vertex_attributes: has.max_vertex_input_attributes.min(32),
            max_vertex_buffer_array_stride: has.max_vertex_input_binding_stride.min(2048),
            min_uniform_buffer_offset_alignment: has.min_uniform_buffer_offset_alignment as u32,
            min_storage_buffer_offset_alignment: has.min_storage_buffer_offset_alignment as u32,
            max_inter_stage_shader_variables: has.max_vertex_output_components.min(64) / 4,
            max_color_attachments: has.max_color_attachments.min(8),
            max_compute_workgroup_storage_size: has.max_compute_shared_memory_size,
            max_compute_invocations_per_workgroup: has.max_compute_work_group_invocations,
            max_compute_workgroup_size_x: has.max_compute_work_group_size[0],
            max_compute_workgroup_size_y: has.max_compute_work_group_size[1],
            max_compute_workgroup_size_z: has.max_compute_work_group_size[2],
            max_compute_workgroups_per_dimension: has.max_compute_work_group_count[0]
                .min(has.max_compute_work_group_count[1])
                .min(has.max_compute_work_group_count[2]),
            ..Limits::default()
        }
    }

    pub fn request_device(
        &self,
        desc: &DeviceDescriptor<'_>,
    ) -> Ready<Result<(Device, Queue), RequestDeviceError>> {
        let missing = desc.required_features - self.features();
        if !missing.is_empty() {
            return ready(Err(RequestDeviceError(format!(
                "the GPU lacks {missing:?}"
            ))));
        }
        let limits = self.limits();
        if !desc.required_limits.check_limits(&limits) {
            return ready(Err(RequestDeviceError(format!(
                "the GPU has {limits:?}, asked for were {:?}",
                desc.required_limits
            ))));
        }
        let instance = &self.loaded.raw;
        let families =
            unsafe { instance.get_physical_device_queue_family_properties(self.physical) };
        let both = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let Some(family) = families.iter().position(|f| f.queue_flags.contains(both)) else {
            return ready(Err(RequestDeviceError(
                "no queue draws and computes".into(),
            )));
        };
        let available = self.extensions();
        let mut extensions = Vec::new();
        // The swapchain's extension comes with the surface (`surface.rs`).
        let arrays = desc
            .required_features
            .contains(Features::TEXTURE_BINDING_ARRAY);
        let indexing = ash::ext::descriptor_indexing::NAME;
        let surfaces = self.loaded.surfaces;
        let counted = desc
            .required_features
            .contains(Features::MULTI_DRAW_INDIRECT_COUNT);
        let rays = desc
            .required_features
            .contains(Features::EXPERIMENTAL_RAY_QUERY);
        let wanted = [
            (c"VK_KHR_portability_subset", true),
            (indexing, arrays || rays),
            (ash::khr::swapchain::NAME, surfaces),
            (ash::khr::draw_indirect_count::NAME, counted),
        ];
        // `features` offered them only when every one is there.
        let wanted = wanted.into_iter().chain(
            RAYS.iter()
                .filter(|name| **name != indexing)
                .map(|name| (*name, rays)),
        );
        // Views of a swapchain's images in another format: all three or none.
        let mutable = super::surface::MUTABLE;
        let mutable_too = surfaces
            && mutable.iter().all(|name| {
                available
                    .iter()
                    .any(|e| e.extension_name_as_c_str() == Ok(*name))
            });
        let wanted = wanted
            .into_iter()
            .chain(mutable.iter().map(|name| (*name, mutable_too)));
        for (name, wanted) in wanted {
            if wanted
                && available
                    .iter()
                    .any(|e| e.extension_name_as_c_str() == Ok(name))
            {
                extensions.push(name.as_ptr());
            }
        }
        let zero_by_device = !cfg!(target_vendor = "apple") && self.zero_by_device();
        if zero_by_device {
            extensions.push(ash::khr::zero_initialize_workgroup_memory::NAME.as_ptr());
        }
        let mut zero = vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures::default()
            .shader_zero_initialize_workgroup_memory(true);
        let robust = self.robust();
        if let Some(image_extension) = robust {
            extensions.push(ash::ext::robustness2::NAME.as_ptr());
            if image_extension {
                extensions.push(ash::ext::image_robustness::NAME.as_ptr());
            }
        }
        let mut robustness2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .robust_buffer_access2(true)
            .robust_image_access2(robust == Some(false));
        let mut image_robustness =
            vk::PhysicalDeviceImageRobustnessFeatures::default().robust_image_access(true);
        let mut indexing = self.indexing().filter(|_| arrays).unwrap_or_default();
        // Everything the GPU has. Robust buffer access only where the device makes the checks
        // the shaders would otherwise make for themselves (`robust`).
        let mut features = self.supported();
        features.robust_buffer_access = vk::Bool32::from(robust.is_some());
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family as u32)
            .queue_priorities(&priorities)];
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .enabled_features(&features);
        if arrays {
            info = info.push_next(&mut indexing);
        }
        if zero_by_device {
            info = info.push_next(&mut zero);
        }
        if let Some(image_extension) = robust {
            info = info.push_next(&mut robustness2);
            if image_extension {
                info = info.push_next(&mut image_robustness);
            }
        }
        let mut structures = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true);
        let mut queries = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let mut addresses =
            vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
        if rays {
            info = info
                .push_next(&mut structures)
                .push_next(&mut queries)
                .push_next(&mut addresses);
        }
        let raw = match unsafe { instance.create_device(self.physical, &info, None) } {
            Ok(raw) => raw,
            Err(error) => return ready(Err(RequestDeviceError(format!("no device: {error}")))),
        };
        // MoltenVK cannot translate the shader's zeroing (docs/vulkan-backend-known-issues.md).
        let zeroing = match (cfg!(target_vendor = "apple"), zero_by_device) {
            (true, _) => Zeroing::None,
            (false, true) => Zeroing::ByDevice,
            (false, false) => Zeroing::Polyfill,
        };
        let checks = match robust {
            Some(_) => Checks::ByDevice,
            None => Checks::InShader,
        };
        let info = self.loaded.options.debug.info;
        if info.unwrap_or(false) {
            eprintln!("bloom vulkan: zeroing {zeroing:?}, checks {checks:?}, arrays {arrays}");
            // What the optional paths need, whether or not this device was made with them.
            let has = |name: &std::ffi::CStr| {
                available
                    .iter()
                    .any(|e| e.extension_name_as_c_str() == Ok(name))
            };
            eprintln!(
                "bloom vulkan: the driver has: draw count {}, ray queries {}, acceleration structures {}, geometry shaders {}",
                has(ash::khr::draw_indirect_count::NAME),
                has(ash::khr::ray_query::NAME),
                has(ash::khr::acceleration_structure::NAME),
                features.geometry_shader == vk::TRUE,
            );
        }
        let mut core = Core::new(
            self.loaded.clone(),
            self.physical,
            raw,
            family as u32,
            zeroing,
            checks,
        );
        core.depth = self.depth_formats();
        // Asked for only when `features` offered it, so the extension is there and enabled.
        if counted {
            core.draw_count = Some(ash::khr::draw_indirect_count::Device::new(
                &self.loaded.raw,
                &core.raw,
            ));
        }
        if rays {
            let instance = &self.loaded.raw;
            core.rays = Some(super::core::Rays {
                structures: ash::khr::acceleration_structure::Device::new(instance, &core.raw),
                addresses: ash::khr::buffer_device_address::Device::new(instance, &core.raw),
                scratch_alignment: self.structure_properties().0,
            });
            // Before anything is allocated: a build reads buffers by their addresses.
            super::core::lock(&core.memory).addresses = true;
        }
        let shared = Arc::new(Shared::new(
            Arc::new(core),
            desc.required_features,
            desc.required_limits.clone(),
            self.get_info(),
        ));
        ready(Ok((Device(shared.clone()), Queue(shared))))
    }
}

/// Whether a device of this Vulkan version is offered: 1.1 or later.
fn offered(api_version: u32) -> bool {
    api_version >= vk::API_VERSION_1_1
}

#[cfg(test)]
mod tests {
    use super::{offered, vk};

    #[test]
    fn a_device_below_vulkan_1_1_is_not_offered() {
        assert!(!offered(vk::make_api_version(0, 1, 0, 0)));
        assert!(
            !offered(vk::make_api_version(0, 1, 0, 61)),
            "1.0 with a high patch"
        );
        assert!(offered(vk::make_api_version(0, 1, 1, 0)));
        assert!(offered(vk::make_api_version(0, 1, 3, 280)));
    }
}

/// The device extensions ray queries need, with the ones they need in turn (Vulkan 1.1).
const RAYS: [&std::ffi::CStr; 7] = [
    ash::khr::acceleration_structure::NAME,
    ash::khr::ray_query::NAME,
    ash::khr::deferred_host_operations::NAME,
    ash::khr::buffer_device_address::NAME,
    ash::ext::descriptor_indexing::NAME,
    ash::khr::spirv_1_4::NAME,
    ash::khr::shader_float_controls::NAME,
];

fn info(loaded: &Loaded, physical: vk::PhysicalDevice) -> AdapterInfo {
    let properties = unsafe { loaded.raw.get_physical_device_properties(physical) };
    let text = |chars: &[std::ffi::c_char]| {
        unsafe { CStr::from_ptr(chars.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    };
    // The driver's name and version, from Vulkan 1.2 on.
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    if properties.api_version >= vk::API_VERSION_1_2 {
        let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        unsafe {
            loaded
                .raw
                .get_physical_device_properties2(physical, &mut all)
        };
    }
    AdapterInfo {
        name: text(&properties.device_name),
        vendor: properties.vendor_id,
        device: properties.device_id,
        device_type: match properties.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => crate::gpu::DeviceType::DiscreteGpu,
            vk::PhysicalDeviceType::INTEGRATED_GPU => crate::gpu::DeviceType::IntegratedGpu,
            vk::PhysicalDeviceType::VIRTUAL_GPU => crate::gpu::DeviceType::VirtualGpu,
            vk::PhysicalDeviceType::CPU => crate::gpu::DeviceType::Cpu,
            _ => crate::gpu::DeviceType::Other,
        },
        device_pci_bus_id: String::new(),
        driver: text(&driver.driver_name),
        driver_info: text(&driver.driver_info),
        backend: crate::gpu::Backend::Vulkan,
        subgroup_min_size: 4,
        subgroup_max_size: 64,
        transient_saves_memory: false,
    }
}

impl Device {
    pub fn adapter_info(&self) -> AdapterInfo {
        self.0.info.clone()
    }
}

#[cfg(test)]
thread_local! {
    /// A device made on this thread takes the 24-bit "24plus" formats (`depth_formats`), as one
    /// without the 32-bit formats does: for `depth_format_tests`, on GPUs that have both.
    pub(super) static DEPTH_24: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(all(test, not(bloom_external)))]
#[path = "depth_format_tests.rs"]
mod depth_format_tests;
