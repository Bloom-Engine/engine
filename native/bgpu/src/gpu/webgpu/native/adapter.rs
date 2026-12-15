//! The adapter and the device. The page makes the browser's device before the engine starts
//! (`js/bloom_gpu.js` is given it), because a browser hands it over as a promise and the engine
//! does not wait. So an "adapter" here describes that device, and a request for a device
//! answers at once.

use super::super::imports;
use super::device::{Device, Queue};
use super::{
    AdapterInfo, Backend, Backends, DeviceDescriptor, DeviceType, Features, InstanceDescriptor,
    Limits, RequestAdapterOptions,
};
use std::future::{ready, Ready};

#[derive(Debug, Default)]
pub struct Instance(());

#[derive(Debug, Clone)]
pub struct Adapter(());

#[derive(Debug)]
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
        Self(())
    }

    pub fn request_adapter(
        &self,
        _: &RequestAdapterOptions<'_, '_>,
    ) -> Ready<Result<Adapter, super::RequestAdapterError>> {
        ready(Ok(Adapter(())))
    }

    pub fn enumerate_adapters(&self, _: Backends) -> Ready<Vec<Adapter>> {
        ready(vec![Adapter(())])
    }
}

/// The limits the backend passes on, by their names in the browser. `of` reads one.
fn limits(of: impl Fn(&str) -> f64) -> Limits {
    let n = |name: &str| of(name) as u32;
    Limits {
        max_texture_dimension_1d: n("maxTextureDimension1D"),
        max_texture_dimension_2d: n("maxTextureDimension2D"),
        max_texture_dimension_3d: n("maxTextureDimension3D"),
        max_texture_array_layers: n("maxTextureArrayLayers"),
        max_bind_groups: n("maxBindGroups"),
        max_bindings_per_bind_group: n("maxBindingsPerBindGroup"),
        max_dynamic_uniform_buffers_per_pipeline_layout: n(
            "maxDynamicUniformBuffersPerPipelineLayout",
        ),
        max_dynamic_storage_buffers_per_pipeline_layout: n(
            "maxDynamicStorageBuffersPerPipelineLayout",
        ),
        max_sampled_textures_per_shader_stage: n("maxSampledTexturesPerShaderStage"),
        max_samplers_per_shader_stage: n("maxSamplersPerShaderStage"),
        max_storage_buffers_per_shader_stage: n("maxStorageBuffersPerShaderStage"),
        max_storage_textures_per_shader_stage: n("maxStorageTexturesPerShaderStage"),
        max_uniform_buffers_per_shader_stage: n("maxUniformBuffersPerShaderStage"),
        max_uniform_buffer_binding_size: of("maxUniformBufferBindingSize") as _,
        max_storage_buffer_binding_size: of("maxStorageBufferBindingSize") as _,
        max_vertex_buffers: n("maxVertexBuffers"),
        max_buffer_size: of("maxBufferSize") as u64,
        max_vertex_attributes: n("maxVertexAttributes"),
        max_vertex_buffer_array_stride: n("maxVertexBufferArrayStride"),
        min_uniform_buffer_offset_alignment: n("minUniformBufferOffsetAlignment"),
        min_storage_buffer_offset_alignment: n("minStorageBufferOffsetAlignment"),
        max_inter_stage_shader_variables: n("maxInterStageShaderVariables"),
        max_color_attachments: n("maxColorAttachments"),
        max_color_attachment_bytes_per_sample: n("maxColorAttachmentBytesPerSample"),
        max_compute_workgroup_storage_size: n("maxComputeWorkgroupStorageSize"),
        max_compute_invocations_per_workgroup: n("maxComputeInvocationsPerWorkgroup"),
        max_compute_workgroup_size_x: n("maxComputeWorkgroupSizeX"),
        max_compute_workgroup_size_y: n("maxComputeWorkgroupSizeY"),
        max_compute_workgroup_size_z: n("maxComputeWorkgroupSizeZ"),
        max_compute_workgroups_per_dimension: n("maxComputeWorkgroupsPerDimension"),
        ..Limits::downlevel_defaults()
    }
}

/// Where the device the page made is not the device the engine asks for: the limits that differ.
fn differing(asked: &Limits, has: &Limits) -> Vec<String> {
    let mut out = Vec::new();
    macro_rules! compare {
        ($($field:ident),*) => {$(
            if asked.$field as u64 != has.$field as u64 {
                out.push(format!("{} asked {} has {}", stringify!($field), asked.$field, has.$field));
            }
        )*};
    }
    compare!(
        max_texture_dimension_1d,
        max_texture_dimension_2d,
        max_texture_dimension_3d,
        max_texture_array_layers,
        max_bind_groups,
        max_bindings_per_bind_group,
        max_dynamic_uniform_buffers_per_pipeline_layout,
        max_dynamic_storage_buffers_per_pipeline_layout,
        max_sampled_textures_per_shader_stage,
        max_samplers_per_shader_stage,
        max_storage_buffers_per_shader_stage,
        max_storage_textures_per_shader_stage,
        max_uniform_buffers_per_shader_stage,
        max_uniform_buffer_binding_size,
        max_storage_buffer_binding_size,
        max_vertex_buffers,
        max_buffer_size,
        max_vertex_attributes,
        max_vertex_buffer_array_stride,
        min_uniform_buffer_offset_alignment,
        min_storage_buffer_offset_alignment,
        max_inter_stage_shader_variables,
        max_color_attachments,
        max_color_attachment_bytes_per_sample,
        max_compute_workgroup_storage_size,
        max_compute_invocations_per_workgroup,
        max_compute_workgroup_size_x,
        max_compute_workgroup_size_y,
        max_compute_workgroup_size_z,
        max_compute_workgroups_per_dimension
    );
    out
}

impl Adapter {
    pub fn get_info(&self) -> AdapterInfo {
        AdapterInfo {
            name: "the browser's WebGPU".into(),
            vendor: 0,
            device: 0,
            device_type: DeviceType::Other,
            device_pci_bus_id: String::new(),
            driver: String::new(),
            driver_info: String::new(),
            backend: Backend::BrowserWebGpu,
            subgroup_min_size: 4,
            subgroup_max_size: 64,
            transient_saves_memory: false,
        }
    }

    /// What the page's device has, of what the engine asks about. Timestamps when the page asked
    /// for "timestamp-query": the renderer reads them a frame or more later (docs/webgpu-backend.md).
    pub fn features(&self) -> Features {
        let bits = unsafe { imports::features() };
        // The order of FEATURES in bloom_gpu.js.
        let names = [
            Features::TEXTURE_COMPRESSION_BC,
            Features::TEXTURE_COMPRESSION_ETC2,
            Features::TEXTURE_COMPRESSION_ASTC,
            Features::FLOAT32_FILTERABLE,
            Features::DEPTH32FLOAT_STENCIL8,
            Features::DEPTH_CLIP_CONTROL,
            Features::INDIRECT_FIRST_INSTANCE,
            Features::RG11B10UFLOAT_RENDERABLE,
            Features::BGRA8UNORM_STORAGE,
            Features::SHADER_F16,
            Features::DUAL_SOURCE_BLENDING,
        ];
        let mut out = Features::empty();
        for (bit, name) in names.into_iter().enumerate() {
            out.set(name, bits & (1 << bit) != 0);
        }
        // Bits 11 and 12 (float32-blendable, clip-distances) have no name in the engine yet.
        out.set(Features::TIMESTAMP_QUERY, bits & (1 << 13) != 0);
        out
    }

    /// What the adapter the page's device came from could give.
    pub fn limits(&self) -> Limits {
        limits(|name| unsafe { imports::adapter_limit(name.as_ptr(), name.len()) })
    }

    pub fn request_device(
        &self,
        desc: &DeviceDescriptor<'_>,
    ) -> Ready<Result<(Device, Queue), RequestDeviceError>> {
        // The page made the device before this was asked. It must be the device asked for here and
        // no looser, or an overrun that the browser would report passes unseen.
        let has = self.features();
        if has != desc.required_features {
            let (asked, has) = (desc.required_features, has);
            return ready(Err(RequestDeviceError(format!(
                "the page's device has the features {has:?}, the engine asks {asked:?}"
            ))));
        }
        let has = limits(|name| unsafe { imports::limit(name.as_ptr(), name.len()) });
        let differ = differing(&desc.required_limits, &has);
        if !differ.is_empty() {
            return ready(Err(RequestDeviceError(format!(
                "the page's device is not the one the engine asks for: {}",
                differ.join("; ")
            ))));
        }
        let device = Device::new(
            desc.required_features,
            desc.required_limits.clone(),
            self.get_info(),
        );
        ready(Ok((device.clone(), Queue(device))))
    }
}
