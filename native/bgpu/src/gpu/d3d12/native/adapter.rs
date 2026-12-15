//! DXGI's factory, the GPUs it lists, and what each can do.

use super::core::{must, Com, Core, Loaded, Signatures};
use super::device::Shared;
use super::{Device, Queue};
use crate::gpu::d3d12::cook::ShaderModel;
use crate::gpu::AdapterInfo;
use crate::gpu::RequestAdapterOptions;
use crate::gpu::{
    Backends, DeviceDescriptor, Features, InstanceDescriptor, InstanceFlags, Limits,
    RequestAdapterError,
};
use std::future::{ready, Ready};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;

/// None where DXGI cannot be had.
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
    pub(super) raw: Com<IDXGIAdapter1>,
    desc: DXGI_ADAPTER_DESC1,
    /// What a device on it can do, found once; None if it cannot be used.
    found: Option<Has>,
}

impl std::fmt::Debug for Adapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Adapter({})", name(&self.desc))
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

/// Messages of the debug layer, warnings and errors, since the program began.
pub static HEARD: AtomicU64 = AtomicU64::new(0);

/// What the debug layer says goes to stderr, as the Vulkan backend's validation does.
unsafe extern "system" fn heard(
    _category: D3D12_MESSAGE_CATEGORY,
    severity: D3D12_MESSAGE_SEVERITY,
    id: D3D12_MESSAGE_ID,
    text: windows::core::PCSTR,
    _context: *mut core::ffi::c_void,
) {
    if severity.0 > D3D12_MESSAGE_SEVERITY_WARNING.0 {
        return;
    }
    // A clear of a target made without a clear value: the interface has no clear value when
    // a texture is made, so every clear says so. wgpu's DX12 drops the same two.
    if id == D3D12_MESSAGE_ID_CLEARRENDERTARGETVIEW_MISMATCHINGCLEARVALUE
        || id == D3D12_MESSAGE_ID_CLEARDEPTHSTENCILVIEW_MISMATCHINGCLEARVALUE
    {
        return;
    }
    HEARD.fetch_add(1, Relaxed);
    let text = unsafe { text.to_string() }.unwrap_or_default();
    let kind = match severity {
        D3D12_MESSAGE_SEVERITY_CORRUPTION => "corruption",
        D3D12_MESSAGE_SEVERITY_ERROR => "error",
        _ => "warning",
    };
    eprintln!("gpu validation: {kind} {}: {text}", id.0);
}

fn name(desc: &DXGI_ADAPTER_DESC1) -> String {
    let length = desc.Description.iter().position(|c| *c == 0);
    String::from_utf16_lossy(&desc.Description[..length.unwrap_or(desc.Description.len())])
}

/// WARP, Windows' software Direct3D 12. By the flag, and by WARP's ids (Microsoft's vendor 0x1414,
/// device 0x8c): on a machine without a GPU, such as a CI runner's VM, DXGI lists WARP as
/// "Microsoft Basic Render Driver" without the flag. It is a CPU device all the same: told as one,
/// a GPU is picked before it and the golden suite leaves it out, as it leaves out every CPU adapter.
fn software(desc: &DXGI_ADAPTER_DESC1) -> bool {
    desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0
        || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c)
        || name(desc) == "Microsoft Basic Render Driver"
}

/// The debug layer, when validation is asked for: `InstanceFlags::VALIDATION` (as wgpu reads
/// `WGPU_VALIDATION`), or `Diagnostics::layer` (unsaid, `BLOOM_D3D12_DEBUG=1`).
/// `Diagnostics::gpu_validation` (unsaid, `BLOOM_D3D12_GPU_VALIDATION=1`) adds the GPU-based
/// validation. Needs `d3d12SDKLayers.dll`: the Windows feature "Graphics Tools", or an Agility
/// SDK (`Options::agility`, unsaid `BLOOM_D3D12_AGILITY` and `BLOOM_D3D12_AGILITY_VERSION`);
/// devices are then made by that SDK. Without either the run goes on and says so. Returns (on,
/// the factory of devices).
fn debug_layer(
    flags: InstanceFlags,
    options: &crate::gpu::Options,
) -> (bool, Option<Com<ID3D12DeviceFactory>>) {
    let said = options.debug.layer;
    let asked = flags.contains(InstanceFlags::VALIDATION)
        || said.unwrap_or_else(|| std::env::var("BLOOM_D3D12_DEBUG").as_deref() == Ok("1"));
    let agility = options.agility.clone().or_else(|| {
        let folder = std::env::var("BLOOM_D3D12_AGILITY").ok();
        let mut agility = crate::gpu::Agility::new(folder.filter(|f| !f.is_empty())?);
        let version = std::env::var("BLOOM_D3D12_AGILITY_VERSION").ok();
        if let Some(version) = version.and_then(|v| v.parse().ok()) {
            agility.version = version;
        }
        Some(agility)
    });
    let factory = agility.and_then(|agility| {
        let (folder, version) = (
            agility.folder.to_string_lossy().into_owned(),
            agility.version,
        );
        let mut configuration: Option<ID3D12SDKConfiguration1> = None;
        let found = unsafe { D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut configuration) };
        if let Err(error) = found {
            eprintln!("gpu validation: no SDK configuration for the Agility SDK: {error}");
            return None;
        }
        let folder = folder.replace('/', "\\");
        let folder = format!("{}\\", folder.trim_end_matches('\\'));
        let path = std::ffi::CString::new(folder).ok()?;
        let made = unsafe {
            configuration?.CreateDeviceFactory::<_, ID3D12DeviceFactory>(
                version,
                windows::core::PCSTR(path.as_ptr().cast()),
            )
        };
        match made {
            Ok(factory) => Some(Com(factory)),
            Err(error) => {
                eprintln!("gpu validation: no device factory from the Agility SDK: {error}");
                None
            }
        }
    });
    if !asked {
        return (false, factory);
    }
    let debug: Option<ID3D12Debug1> = match &factory {
        Some(factory) => {
            unsafe { factory.GetConfigurationInterface::<ID3D12Debug>(&CLSID_D3D12Debug) }
                .and_then(|debug| debug.cast())
                .inspect_err(|e| eprintln!("gpu validation: the SDK's debug layer: {e}"))
                .ok()
        }
        None => {
            let mut debug = None;
            unsafe { D3D12GetDebugInterface(&mut debug) }
                .ok()
                .and(debug)
        }
    };
    let Some(debug) = debug else {
        eprintln!("gpu validation: no Direct3D 12 debug layer on this computer (Graphics Tools)");
        return (false, factory);
    };
    unsafe { debug.EnableDebugLayer() };
    let gpu = options.debug.gpu_validation;
    if gpu.unwrap_or_else(|| std::env::var("BLOOM_D3D12_GPU_VALIDATION").as_deref() == Ok("1")) {
        unsafe { debug.SetEnableGPUBasedValidation(true) };
    }
    (true, factory)
}

fn not_found() -> RequestAdapterError {
    RequestAdapterError::NotFound {
        active_backends: Backends::DX12,
        requested_backends: Backends::DX12,
        supported_backends: Backends::DX12,
        no_fallback_backends: Backends::empty(),
        no_adapter_backends: Backends::DX12,
        incompatible_surface_backends: Backends::empty(),
    }
}

impl Instance {
    pub fn new(desc: InstanceDescriptor) -> Self {
        if !desc.backends.contains(Backends::DX12) {
            return Self(None);
        }
        crate::gpu::vocab::apply_options(&desc.options);
        let (debug, devices) = debug_layer(desc.flags, &desc.options);
        let flags = match debug {
            true => DXGI_CREATE_FACTORY_DEBUG,
            false => DXGI_CREATE_FACTORY_FLAGS(0),
        };
        let factory: Option<IDXGIFactory6> = unsafe { CreateDXGIFactory2(flags) }.ok();
        Self(factory.map(|factory| {
            Arc::new(Loaded {
                factory: Com(factory),
                debug,
                devices: devices.clone(),
                options: desc.options.clone(),
            })
        }))
    }

    pub(super) fn loaded(&self) -> Option<&Arc<Loaded>> {
        self.0.as_ref()
    }

    /// In the system's order for speed, software (WARP) last. `BLOOM_D3D12_ADAPTER=<part of a
    /// name>` puts the GPUs of that name before all others: a comparison with another backend
    /// on a computer with two GPUs must be on one of them.
    fn adapters(&self, software_first: bool) -> Vec<Adapter> {
        let Some(loaded) = &self.0 else {
            return Vec::new();
        };
        let mut all = Vec::new();
        for index in 0.. {
            let preference = DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE;
            let found = unsafe {
                loaded
                    .factory
                    .EnumAdapterByGpuPreference::<IDXGIAdapter1>(index, preference)
            };
            let Ok(raw) = found else {
                break;
            };
            let Ok(desc) = (unsafe { raw.GetDesc1() }) else {
                continue;
            };
            let found = create(loaded, &raw).as_ref().and_then(has);
            all.push(Adapter {
                loaded: loaded.clone(),
                raw: Com(raw),
                desc,
                found,
            });
        }
        let wanted = loaded.options.adapter.clone().or_else(|| {
            let name = std::env::var("BLOOM_D3D12_ADAPTER").ok();
            name.filter(|name| !name.is_empty())
        });
        all.sort_by_key(|adapter| {
            let named = wanted
                .as_ref()
                .is_some_and(|wanted| name(&adapter.desc).contains(wanted.as_str()));
            (!named, software(&adapter.desc) != software_first)
        });
        all
    }

    pub fn request_adapter(
        &self,
        options: &RequestAdapterOptions<'_, '_>,
    ) -> Ready<Result<Adapter, RequestAdapterError>> {
        let adapters = self.adapters(options.force_fallback_adapter);
        let usable = adapters.into_iter().find(Adapter::usable);
        ready(usable.ok_or_else(not_found))
    }

    pub fn enumerate_adapters(&self, backends: Backends) -> Ready<Vec<Adapter>> {
        ready(match backends.contains(Backends::DX12) {
            true => self
                .adapters(false)
                .into_iter()
                .filter(Adapter::usable)
                .collect(),
            false => Vec::new(),
        })
    }
}

/// What the backend needs of a device, and the device's shader model.
#[derive(Clone, Copy)]
struct Has {
    shader_model: u8,
    binding_tier: D3D12_RESOURCE_BINDING_TIER,
    uma: bool,
    /// Raytracing tier 1.1: `RayQuery` in any shader.
    rays: bool,
}

fn feature<T: Default>(device: &ID3D12Device, kind: D3D12_FEATURE) -> Option<T> {
    let mut data = T::default();
    let size = std::mem::size_of::<T>() as u32;
    let found = unsafe { device.CheckFeatureSupport(kind, &mut data as *mut T as *mut _, size) };
    found.ok().map(|_| data)
}

fn create(loaded: &Loaded, adapter: &IDXGIAdapter1) -> Option<ID3D12Device> {
    #[cfg(any(test, feature = "test-support"))]
    if unsafe { adapter.GetDesc1() }.is_ok_and(|desc| software(&desc)) {
        crate::test_device::warp_turn();
    }
    let mut device: Option<ID3D12Device> = None;
    match &loaded.devices {
        Some(factory) => {
            unsafe { factory.CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }.ok()?
        }
        None => unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }.ok()?,
    }
    device
}

fn has(device: &ID3D12Device) -> Option<Has> {
    // Enhanced barriers: buffers have no state to follow (`recorder.rs`). In every driver for
    // Windows 11 24H2 and in the Xbox's.
    let options12: D3D12_FEATURE_DATA_D3D12_OPTIONS12 =
        feature(device, D3D12_FEATURE_D3D12_OPTIONS12)?;
    if !options12.EnhancedBarriersSupported.as_bool() {
        return None;
    }
    device.cast::<ID3D12Device10>().ok()?;
    let options: D3D12_FEATURE_DATA_D3D12_OPTIONS = feature(device, D3D12_FEATURE_D3D12_OPTIONS)?;
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL(0x69),
    };
    let size = std::mem::size_of_val(&model) as u32;
    while unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_SHADER_MODEL,
            &mut model as *mut _ as *mut _,
            size,
        )
    }
    .is_err()
    {
        model.HighestShaderModel.0 -= 1;
        if model.HighestShaderModel.0 < 0x60 {
            return None;
        }
    }
    let architecture: D3D12_FEATURE_DATA_ARCHITECTURE =
        feature(device, D3D12_FEATURE_ARCHITECTURE).unwrap_or_default();
    let options5: D3D12_FEATURE_DATA_D3D12_OPTIONS5 =
        feature(device, D3D12_FEATURE_D3D12_OPTIONS5).unwrap_or_default();
    Some(Has {
        rays: options5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0,
        shader_model: (model.HighestShaderModel.0 & 0xf) as u8,
        binding_tier: options.ResourceBindingTier,
        uma: architecture.UMA.as_bool(),
    })
}

impl Adapter {
    /// A device can be made on it, with what the backend needs.
    fn usable(&self) -> bool {
        self.found.is_some()
    }

    fn has(&self) -> Has {
        self.found.expect("gpu: an adapter the backend can use")
    }

    /// The model shaders are cooked for: 6.8 where the device has it, else 6.0.
    /// `BLOOM_D3D12_SHADER_MODEL=6.0` asks for 6.0 anyway, to test that variant.
    fn shader_model(&self) -> ShaderModel {
        let lowest = self
            .loaded
            .options
            .lacking
            .shader_model_6
            .unwrap_or_else(|| std::env::var("BLOOM_D3D12_SHADER_MODEL").as_deref() == Ok("6.0"));
        match self.has().shader_model >= ShaderModel::HIGHEST.0 && !lowest {
            true => ShaderModel::HIGHEST,
            false => ShaderModel::LOWEST,
        }
    }

    pub fn get_info(&self) -> AdapterInfo {
        let has = self.has();
        let desc = &self.desc;
        let driver = unsafe { self.raw.CheckInterfaceSupport(&IDXGIDevice::IID) }
            .map(|version| {
                let v = version as u64;
                format!(
                    "{}.{}.{}.{}",
                    v >> 48,
                    (v >> 32) & 0xffff,
                    (v >> 16) & 0xffff,
                    v & 0xffff
                )
            })
            .unwrap_or_default();
        AdapterInfo {
            name: name(desc),
            vendor: desc.VendorId,
            device: desc.DeviceId,
            device_type: match (software(desc), has.uma) {
                (true, _) => crate::gpu::DeviceType::Cpu,
                (false, true) => crate::gpu::DeviceType::IntegratedGpu,
                (false, false) => crate::gpu::DeviceType::DiscreteGpu,
            },
            device_pci_bus_id: String::new(),
            driver,
            driver_info: format!("shader model 6.{}", has.shader_model),
            backend: crate::gpu::Backend::Dx12,
            subgroup_min_size: 4,
            subgroup_max_size: 128,
            transient_saves_memory: false,
        }
    }

    /// Ray queries only when asked for (`rays`). Timestamps at the ends of passes only, which is all the engine asks for. First vertex
    /// and first instance reach the shaders of indirect draws too (`commands.rs`), those
    /// whose count the GPU gives as well.
    pub fn features(&self) -> Features {
        let has = self.has();
        let mut out = Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
            | Features::TEXTURE_COMPRESSION_BC
            | Features::TIMESTAMP_QUERY
            | Features::INDIRECT_FIRST_INSTANCE
            | Features::MULTI_DRAW_INDIRECT_COUNT
            // `SV_PrimitiveID` in a pixel shader: every device of feature level 11 has it.
            | Features::PRIMITIVE_INDEX;
        let arrays = Features::TEXTURE_BINDING_ARRAY
            | Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
        // BLOOM_D3D12_NO_ARRAYS=1 is a device without them, to run that path.
        let lacking = self.loaded.options.lacking.arrays;
        let wanted =
            !lacking.unwrap_or_else(|| std::env::var_os("BLOOM_D3D12_NO_ARRAYS").is_some());
        out.set(
            arrays,
            wanted && has.binding_tier.0 >= D3D12_RESOURCE_BINDING_TIER_3.0,
        );
        out.set(Features::EXPERIMENTAL_RAY_QUERY, self.rays());
        out
    }

    /// Ray queries (`rays.rs`): raytracing tier 1.1, and shaders cooked for 6.5 or later, which
    /// `RayQuery` needs (so not in the 6.0 variant). On by default since the renderer's ray-query
    /// paths ran in a game on this backend (issue 329, A3), as on Vulkan; `BLOOM_D3D12_RAYS=0`
    /// turns them off.
    fn rays(&self) -> bool {
        let lacking = self.loaded.options.lacking.rays;
        !lacking.unwrap_or_else(|| std::env::var("BLOOM_D3D12_RAYS").as_deref() == Ok("0"))
            && self.has().rays
            && self.shader_model().0 >= 5
    }

    /// As wgpu's Direct3D 12 backend reports them for binding tier 3, which every adapter
    /// with enhanced barriers has.
    pub fn limits(&self) -> Limits {
        let heap = 1_000_000;
        // 1 where ray queries are offered, else 0: their counts are 0 without them.
        let rays = u32::from(self.rays());
        Limits {
            max_texture_dimension_1d: D3D12_REQ_TEXTURE1D_U_DIMENSION,
            max_texture_dimension_2d: D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION
                .min(D3D12_REQ_TEXTURECUBE_DIMENSION),
            max_texture_dimension_3d: D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION,
            max_texture_array_layers: D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION,
            max_bind_groups: 8,
            max_bindings_per_bind_group: 1000,
            max_binding_array_elements_per_shader_stage: 500_000,
            max_binding_array_sampler_elements_per_shader_stage: 2048,
            max_dynamic_uniform_buffers_per_pipeline_layout: 8,
            max_dynamic_storage_buffers_per_pipeline_layout: 4,
            max_sampled_textures_per_shader_stage: heap,
            max_samplers_per_shader_stage: 2048,
            max_storage_buffers_per_shader_stage: heap / 4,
            max_storage_textures_per_shader_stage: heap / 4,
            max_uniform_buffers_per_shader_stage: 14,
            max_uniform_buffer_binding_size: D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT as u64 * 16,
            max_storage_buffer_binding_size: (1 << 31) - 4,
            max_vertex_buffers: 16,
            max_buffer_size: i32::MAX as u64,
            max_vertex_attributes: D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT,
            max_vertex_buffer_array_stride: D3D12_SO_BUFFER_MAX_STRIDE_IN_BYTES,
            min_uniform_buffer_offset_alignment: D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT,
            min_storage_buffer_offset_alignment: D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT,
            max_inter_stage_shader_variables: D3D12_VS_OUTPUT_REGISTER_COUNT
                .min(D3D12_PS_INPUT_REGISTER_COUNT)
                - 1,
            max_color_attachments: D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT,
            max_compute_workgroup_storage_size: 32768,
            max_compute_invocations_per_workgroup: D3D12_CS_THREAD_GROUP_MAX_THREADS_PER_GROUP,
            max_compute_workgroup_size_x: D3D12_CS_THREAD_GROUP_MAX_X,
            max_compute_workgroup_size_y: D3D12_CS_THREAD_GROUP_MAX_Y,
            max_compute_workgroup_size_z: D3D12_CS_THREAD_GROUP_MAX_Z,
            max_compute_workgroups_per_dimension: D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION,
            // With ray queries the renderer asks for these too (`device_negotiation.rs`): left
            // at zero, its request fails and it falls back to a device without them (issue 329,
            // A3). Direct3D 12's own maxima; a stage binds as many scenes as the heap holds.
            max_blas_primitive_count: rays
                * D3D12_RAYTRACING_MAX_PRIMITIVES_PER_BOTTOM_LEVEL_ACCELERATION_STRUCTURE,
            max_blas_geometry_count: rays
                * D3D12_RAYTRACING_MAX_GEOMETRIES_PER_BOTTOM_LEVEL_ACCELERATION_STRUCTURE,
            max_tlas_instance_count: rays
                * D3D12_RAYTRACING_MAX_INSTANCES_PER_TOP_LEVEL_ACCELERATION_STRUCTURE,
            max_acceleration_structures_per_shader_stage: rays * heap,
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
        let Some(device) = create(&self.loaded, &self.raw) else {
            return ready(Err(RequestDeviceError("no device".into())));
        };
        let raw: ID3D12Device10 = must(device.cast(), "a device of Direct3D 12 with barriers");
        let listener = if self.loaded.debug {
            listen(&raw)
        } else {
            None
        };
        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        let queue: ID3D12CommandQueue =
            must(unsafe { raw.CreateCommandQueue(&queue_desc) }, "a queue");
        let fence: ID3D12Fence = must(
            unsafe { raw.CreateFence(0, D3D12_FENCE_FLAG_NONE) },
            "a fence",
        );
        let signature = |kind, stride| {
            let argument = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &argument,
                NodeMask: 0,
            };
            let mut made: Option<ID3D12CommandSignature> = None;
            must(
                unsafe { raw.CreateCommandSignature(&desc, None, &mut made) },
                "a command signature",
            );
            Com(made.expect("made"))
        };
        let signatures = Signatures {
            draw: signature(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 16),
            draw_indexed: signature(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, 20),
            dispatch: signature(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12),
        };
        let shader_model = self.shader_model();
        let info = self.loaded.options.debug.info;
        if info.unwrap_or_else(|| std::env::var_os("BLOOM_D3D12_INFO").is_some()) {
            eprintln!(
                "bloom d3d12: {}, shaders {}, DXC {:?}, debug layer {}",
                name(&self.desc),
                shader_model.name(),
                super::super::cook::version(),
                self.loaded.debug
            );
        }
        let mut core = Core::new(
            self.loaded.clone(),
            raw,
            queue,
            fence,
            signatures,
            shader_model,
        );
        core.listener = listener;
        let shared = Arc::new(Shared::new(
            Arc::new(core),
            desc.required_features,
            desc.required_limits.clone(),
            self.get_info(),
        ));
        let device = Device(shared.clone());
        // Below 6.8 every indirect draw needs the fix-up: a device without it is no device.
        if !shared.core.shader_model.has_start_locations() {
            match super::indirect::Fixup::new(&device) {
                Some(fixup) => {
                    let _ = shared.core.indirect.set(fixup);
                }
                None => {
                    return ready(Err(RequestDeviceError(
                        "the first-instance fix-up of indirect draws was not made".into(),
                    )))
                }
            }
        }
        ready(Ok((device, Queue(shared))))
    }
}

/// Sends the debug layer's messages to `heard`, until the device is dropped (`Core`'s drop takes
/// the callback back).
fn listen(device: &ID3D12Device10) -> Option<(Com<ID3D12InfoQueue1>, u32)> {
    let Ok(queue) = device.cast::<ID3D12InfoQueue1>() else {
        eprintln!("gpu validation: the debug layer has no message callback here");
        return None;
    };
    let mut cookie = 0;
    let registered = unsafe {
        queue.RegisterMessageCallback(
            Some(heard),
            D3D12_MESSAGE_CALLBACK_FLAG_NONE,
            std::ptr::null_mut(),
            &mut cookie,
        )
    };
    match registered {
        Ok(()) => Some((Com(queue), cookie)),
        Err(error) => {
            eprintln!("gpu validation: no message callback: {error}");
            None
        }
    }
}

impl Device {
    pub fn adapter_info(&self) -> AdapterInfo {
        self.0.info.clone()
    }
}
