//! The system's GPU and what it can do.

use super::queue::Shared;
use super::{Device, Queue};
use crate::gpu::metal;
use crate::gpu::AdapterInfo;
use crate::gpu::{Backends, InstanceDescriptor, RequestAdapterOptions};
use crate::gpu::{DeviceDescriptor, Features, Limits, RequestAdapterError};
use objc2::available;
use objc2_foundation::ns_string;
use objc2_metal::*;
use std::future::{ready, Ready};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Instance;

#[derive(Clone, Debug)]
pub struct Adapter(metal::Device);

#[derive(Clone, Debug)]
pub struct RequestDeviceError(String);

impl std::fmt::Display for RequestDeviceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for RequestDeviceError {}

impl Instance {
    pub fn new(desc: InstanceDescriptor) -> Self {
        crate::gpu::vocab::apply_options(&desc.options);
        Self
    }

    pub fn request_adapter(
        &self,
        _: &RequestAdapterOptions<'_, '_>,
    ) -> Ready<Result<Adapter, RequestAdapterError>> {
        let device = MTLCreateSystemDefaultDevice();
        ready(match device {
            Some(device) => Ok(Adapter(device.into())),
            None => Err(RequestAdapterError::NotFound {
                active_backends: crate::gpu::Backends::METAL,
                requested_backends: crate::gpu::Backends::METAL,
                supported_backends: crate::gpu::Backends::METAL,
                no_fallback_backends: crate::gpu::Backends::empty(),
                no_adapter_backends: crate::gpu::Backends::METAL,
                incompatible_surface_backends: crate::gpu::Backends::empty(),
            }),
        })
    }

    pub fn enumerate_adapters(&self, backends: Backends) -> Ready<Vec<Adapter>> {
        let device = MTLCreateSystemDefaultDevice().filter(|_| backends.contains(Backends::METAL));
        ready(
            device
                .into_iter()
                .map(|device| Adapter(device.into()))
                .collect(),
        )
    }
}

/// The families of the Macs, or an iPhone's from the given chip on.
/// Whether arrays of textures and samplers in argument buffers are offered: tier 2, and not
/// on a simulator, whose argument buffers are not known to hold them (`shader::FEW_SLOTS`).
fn arrays(device: &metal::Device) -> bool {
    !super::super::shader::FEW_SLOTS
        && device.argumentBuffersSupport() == MTLArgumentBuffersTier::Tier2
}

fn family(device: &metal::Device, apple: MTLGPUFamily) -> bool {
    device.supportsFamily(apple)
}

/// Whether the GPU has `format` at all: Metal ends the program on a texture of one it has not, so
/// `create_texture` refuses it first, with or without `Validation::Full`. HDR ASTC needs an
/// Apple6 GPU; ASTC, ETC2 and EAC an Apple GPU; BC the device's word.
pub(super) fn has_format(device: &metal::Device, format: crate::gpu::TextureFormat) -> bool {
    use crate::gpu::{AstcChannel, TextureFormat as F};
    if crate::gpu::metal::convert::try_format(format).is_none() {
        return false;
    }
    match format {
        F::Astc {
            channel: AstcChannel::Hdr,
            ..
        } => family(device, MTLGPUFamily::Apple6),
        F::Astc { .. }
        | F::Etc2Rgb8Unorm
        | F::Etc2Rgb8UnormSrgb
        | F::Etc2Rgb8A1Unorm
        | F::Etc2Rgb8A1UnormSrgb
        | F::Etc2Rgba8Unorm
        | F::Etc2Rgba8UnormSrgb
        | F::EacR11Unorm
        | F::EacR11Snorm
        | F::EacRg11Unorm
        | F::EacRg11Snorm => family(device, MTLGPUFamily::Apple2),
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
        | F::Bc7RgbaUnormSrgb => device.supportsBCTextureCompression(),
        _ => true,
    }
}

impl Adapter {
    pub(super) fn raw(&self) -> &metal::Device {
        &self.0
    }

    pub fn get_info(&self) -> AdapterInfo {
        info(&self.0)
    }

    /// Those the engine asks for. A device has no others.
    pub fn features(&self) -> Features {
        let device = &self.0;
        let mac = family(device, MTLGPUFamily::Mac2);
        let mut out = Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        out.set(
            Features::INDIRECT_FIRST_INSTANCE,
            mac || family(device, MTLGPUFamily::Apple3),
        );
        out.set(Features::TIMESTAMP_QUERY, timestamps(device));
        out.set(
            Features::TEXTURE_COMPRESSION_BC,
            device.supportsBCTextureCompression(),
        );
        out.set(
            Features::TEXTURE_COMPRESSION_ASTC,
            family(device, MTLGPUFamily::Apple2),
        );
        // Every Metal GPU has `Depth32Float_Stencil8`, which `Depth24PlusStencil8` is already.
        out.set(Features::DEPTH32FLOAT_STENCIL8, true);
        // Every Apple GPU has ETC2 and EAC; Macs with other GPUs have none.
        out.set(
            Features::TEXTURE_COMPRESSION_ETC2,
            family(device, MTLGPUFamily::Apple2),
        );
        out.set(
            Features::PRIMITIVE_INDEX,
            mac || family(device, MTLGPUFamily::Apple7),
        );
        out.set(
            Features::TEXTURE_BINDING_ARRAY
                | Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            arrays(device),
        );
        out.set(
            Features::EXPERIMENTAL_RAY_QUERY,
            available!(macos = 15.0, ios = 18.0, tvos = 18.0, visionos = 2.0)
                && device.supportsRaytracing(),
        );
        out
    }

    pub fn limits(&self) -> Limits {
        let device = &self.0;
        let mac = cfg!(target_os = "macos");
        let from = |apple| family(device, apple);
        // A simulator: 31 slots a stage, and tier 1's 31 textures a stage from argument buffers.
        let textures = if super::super::shader::FEW_SLOTS {
            31
        } else if mac || from(MTLGPUFamily::Apple6) {
            128
        } else if from(MTLGPUFamily::Apple4) {
            96
        } else {
            31
        };
        let tier2 = arrays(device);
        let threads = if mac || from(MTLGPUFamily::Apple4) {
            1024
        } else {
            512
        };
        let alignment = if mac || cfg!(target_os = "visionos") {
            256
        } else {
            64
        };
        let buffer = device.maxBufferLength() as u64;
        let side = if mac || from(MTLGPUFamily::Apple3) {
            16384
        } else {
            8192
        };
        Limits {
            max_texture_dimension_1d: side,
            max_texture_dimension_2d: side,
            max_texture_dimension_3d: 2048,
            max_texture_array_layers: 2048,
            max_bind_groups: crate::gpu::descriptors::MAX_BIND_GROUPS as u32,
            max_bindings_per_bind_group: 65535,
            max_sampled_textures_per_shader_stage: textures,
            max_samplers_per_shader_stage: 16,
            max_storage_buffers_per_shader_stage: 31,
            max_storage_textures_per_shader_stage: textures,
            max_uniform_buffers_per_shader_stage: 31,
            max_binding_array_elements_per_shader_stage: match tier2 {
                true => 1_000_000,
                false => textures.min(96),
            },
            max_binding_array_sampler_elements_per_shader_stage: if from(MTLGPUFamily::Apple9) {
                500_000
            } else if from(MTLGPUFamily::Apple7) || from(MTLGPUFamily::Mac2) {
                1000
            } else if from(MTLGPUFamily::Apple6) {
                128
            } else {
                16
            },
            max_uniform_buffer_binding_size: buffer.min(u32::MAX.into()) as _,
            max_storage_buffer_binding_size: (buffer.min(u32::MAX.into()) & !3) as _,
            max_vertex_buffers: 16,
            max_vertex_attributes: 31,
            max_inter_stage_shader_variables: if mac || from(MTLGPUFamily::Apple4) {
                31
            } else {
                15
            },
            min_uniform_buffer_offset_alignment: alignment,
            min_storage_buffer_offset_alignment: alignment,
            max_color_attachments: 8,
            max_color_attachment_bytes_per_sample: if from(MTLGPUFamily::Apple7) {
                128
            } else if from(MTLGPUFamily::Apple4) {
                64
            } else {
                32
            },
            max_compute_workgroup_storage_size: 32 << 10,
            max_compute_invocations_per_workgroup: threads,
            max_compute_workgroup_size_x: threads,
            max_compute_workgroup_size_y: threads,
            max_compute_workgroup_size_z: threads,
            max_compute_workgroups_per_dimension: 0xFFFF,
            max_buffer_size: buffer,
            max_blas_primitive_count: 1 << 28,
            max_blas_geometry_count: 1 << 24,
            max_tlas_instance_count: 1 << 24,
            max_acceleration_structures_per_shader_stage: 31,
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
        let (features, limits) = (desc.required_features, desc.required_limits.clone());
        let shared = Arc::new(Shared::new(self.0.clone(), features, limits));
        ready(Ok((Device(shared.clone()), Queue(shared))))
    }
}

fn timestamps(device: &metal::Device) -> bool {
    device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary)
        && device.counterSets().is_some_and(|sets| {
            sets.iter()
                .any(|set| &*set.name() == ns_string!("timestamp"))
        })
}

fn info(device: &metal::Device) -> AdapterInfo {
    AdapterInfo {
        name: device.name().to_string(),
        vendor: 0,
        device: 0,
        device_type: if device.hasUnifiedMemory() {
            crate::gpu::DeviceType::IntegratedGpu
        } else {
            crate::gpu::DeviceType::DiscreteGpu
        },
        device_pci_bus_id: String::new(),
        driver: String::new(),
        driver_info: String::new(),
        backend: crate::gpu::Backend::Metal,
        subgroup_min_size: 4,
        subgroup_max_size: 64,
        transient_saves_memory: family(device, MTLGPUFamily::Apple1),
    }
}

impl Device {
    pub fn adapter_info(&self) -> AdapterInfo {
        info(&self.0.raw)
    }
}
