//! What an instance is made from, and what an adapter says it is (slice 2). The fields are
//! wgpu's (wgpu-types 29); the environment variables wgpu read are `BGPU_*` here
//! (`BGPU_BACKEND`, `BGPU_VALIDATION`, `BGPU_DEBUG`, `BGPU_DX12_COMPILER`, `BGPU_POWER_PREF` and
//! the rest), read only by the `*from_env` and `with_env` functions.

use super::super::types::flags;

/// The graphics API a backend drives.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    Noop = 0,
    Vulkan = 1,
    Metal = 2,
    Dx12 = 3,
    Gl = 4,
    BrowserWebGpu = 5,
}

impl Backend {
    pub const fn to_str(self) -> &'static str {
        match self {
            Backend::Noop => "noop",
            Backend::Vulkan => "vulkan",
            Backend::Metal => "metal",
            Backend::Dx12 => "dx12",
            Backend::Gl => "gl",
            Backend::BrowserWebGpu => "webgpu",
        }
    }
}

impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.to_str())
    }
}

flags! {
    /// The graphics APIs an instance may use.
    Backends:
    NOOP = Backend::Noop as u32;
    VULKAN = Backend::Vulkan as u32;
    METAL = Backend::Metal as u32;
    DX12 = Backend::Dx12 as u32;
    GL = Backend::Gl as u32;
    BROWSER_WEBGPU = Backend::BrowserWebGpu as u32;
}

impl Backends {
    /// Vulkan, Metal, Direct3D 12 and the browser's WebGPU.
    pub const PRIMARY: Self = Self::VULKAN
        .union(Self::METAL)
        .union(Self::DX12)
        .union(Self::BROWSER_WEBGPU);
    /// OpenGL.
    pub const SECONDARY: Self = Self::GL;

    /// `BGPU_BACKEND`, a comma-separated list, if it is set.
    pub fn from_env() -> Option<Self> {
        Some(Self::from_comma_list(&std::env::var("BGPU_BACKEND").ok()?))
    }

    /// `BGPU_BACKEND` if it is set, else these.
    pub fn with_env(&self) -> Self {
        Self::from_env().unwrap_or(*self)
    }

    pub fn from_comma_list(list: &str) -> Self {
        let mut backends = Self::empty();
        for backend in list.to_lowercase().split(',') {
            backends |= match backend.trim() {
                "vulkan" | "vk" => Self::VULKAN,
                "dx12" | "d3d12" => Self::DX12,
                "metal" | "mtl" => Self::METAL,
                "opengl" | "gles" | "gl" => Self::GL,
                "webgpu" => Self::BROWSER_WEBGPU,
                "noop" => Self::NOOP,
                other => {
                    log::warn!("unknown backend string '{other}'");
                    continue;
                }
            }
        }
        if backends.is_empty() {
            log::warn!("no valid backend strings found!");
        }
        backends
    }
}

impl Default for Backends {
    fn default() -> Self {
        Self::all()
    }
}

flags! {
    /// How an instance checks and labels what it is asked to do.
    InstanceFlags:
    DEBUG = 0;
    VALIDATION = 1;
    DISCARD_HAL_LABELS = 2;
    ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER = 3;
    GPU_BASED_VALIDATION = 4;
    VALIDATION_INDIRECT_CALL = 5;
    AUTOMATIC_TIMESTAMP_NORMALIZATION = 6;
}

impl InstanceFlags {
    pub fn debugging() -> Self {
        Self::DEBUG | Self::VALIDATION | Self::VALIDATION_INDIRECT_CALL
    }

    pub fn advanced_debugging() -> Self {
        Self::debugging() | Self::GPU_BASED_VALIDATION
    }

    /// Debugging in a debug build, else only indirect-call validation.
    pub fn from_build_config() -> Self {
        if cfg!(debug_assertions) {
            return Self::debugging();
        }
        Self::VALIDATION_INDIRECT_CALL
    }

    pub fn from_env_or_default() -> Self {
        Self::default().with_env()
    }

    /// Each flag from its `BGPU_*` variable where that is set ("0" clears it).
    pub fn with_env(mut self) -> Self {
        let env = |key: &str| std::env::var(key).ok().map(|value| value != "0");
        for (key, flag) in [
            ("BGPU_VALIDATION", Self::VALIDATION),
            ("BGPU_DEBUG", Self::DEBUG),
            ("BGPU_DISCARD_HAL_LABELS", Self::DISCARD_HAL_LABELS),
            (
                "BGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER",
                Self::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER,
            ),
            ("BGPU_GPU_BASED_VALIDATION", Self::GPU_BASED_VALIDATION),
            (
                "BGPU_VALIDATION_INDIRECT_CALL",
                Self::VALIDATION_INDIRECT_CALL,
            ),
        ] {
            if let Some(on) = env(key) {
                self.set(flag, on);
            }
        }
        self
    }
}

impl Default for InstanceFlags {
    fn default() -> Self {
        Self::from_build_config()
    }
}

/// Which compiler turns shaders into Direct3D 12's bytecode.
#[derive(Clone, Debug, Default)]
pub enum Dx12Compiler {
    Fxc,
    DynamicDxc {
        dxc_path: String,
    },
    StaticDxc,
    #[default]
    Auto,
}

impl Dx12Compiler {
    pub fn default_dynamic_dxc() -> Self {
        Self::DynamicDxc {
            dxc_path: String::from("dxcompiler.dll"),
        }
    }

    /// `BGPU_DX12_COMPILER`, if it is set and known.
    pub fn from_env() -> Option<Self> {
        let value = std::env::var("BGPU_DX12_COMPILER").ok()?;
        match value.to_lowercase().as_str() {
            "dxc" | "dynamicdxc" => Some(Self::default_dynamic_dxc()),
            "staticdxc" => Some(Self::StaticDxc),
            "fxc" => Some(Self::Fxc),
            "auto" => Some(Self::Auto),
            _ => {
                log::warn!("Unknown value `{value:?}` for `BGPU_DX12_COMPILER` environment variable. Expected `dynamicdxc` (alias `dxc`), `staticdxc`, `fxc`, or `auto`.");
                None
            }
        }
    }

    pub fn with_env(self) -> Self {
        Self::from_env().unwrap_or(self)
    }
}

/// Direct3D 12's options: the shader compiler (the one Bloom sets).
#[derive(Clone, Debug, Default)]
pub struct Dx12BackendOptions {
    pub shader_compiler: Dx12Compiler,
}

impl Dx12BackendOptions {
    pub fn from_env_or_default() -> Self {
        Self {
            shader_compiler: Dx12Compiler::from_env().unwrap_or_default(),
        }
    }

    pub fn with_env(self) -> Self {
        Self {
            shader_compiler: self.shader_compiler.with_env(),
        }
    }
}

/// Options for a particular graphics API.
#[derive(Clone, Debug, Default)]
pub struct BackendOptions {
    pub dx12: Dx12BackendOptions,
}

impl BackendOptions {
    pub fn from_env_or_default() -> Self {
        Self {
            dx12: Dx12BackendOptions::from_env_or_default(),
        }
    }

    pub fn with_env(self) -> Self {
        Self {
            dx12: self.dx12.with_env(),
        }
    }
}

/// A display handle an instance keeps (the web's, and Wayland's or X11's where they need one).
pub trait DisplayHandle:
    raw_window_handle::HasDisplayHandle + std::fmt::Debug + Send + Sync + 'static
{
}

impl<T> DisplayHandle for T where
    T: raw_window_handle::HasDisplayHandle + std::fmt::Debug + Send + Sync + 'static
{
}

/// What an instance is made from.
#[derive(Debug)]
pub struct InstanceDescriptor {
    pub backends: Backends,
    pub flags: InstanceFlags,
    pub backend_options: BackendOptions,
    pub display: Option<Box<dyn DisplayHandle>>,
    /// What the program says to bgpu (`Options`): which adapter, what to do without, what to
    /// check and print.
    pub options: super::Options,
}

impl InstanceDescriptor {
    pub fn new_without_display_handle() -> Self {
        Self {
            backends: Backends::default(),
            flags: InstanceFlags::default(),
            backend_options: BackendOptions::default(),
            display: None,
            options: super::Options::default(),
        }
    }

    pub fn new_with_display_handle(display: Box<dyn DisplayHandle>) -> Self {
        Self {
            display: Some(display),
            ..Self::new_without_display_handle()
        }
    }

    pub fn new_without_display_handle_from_env() -> Self {
        Self::new_without_display_handle().with_env()
    }

    pub fn new_with_display_handle_from_env(display: Box<dyn DisplayHandle>) -> Self {
        Self::new_with_display_handle(display).with_env()
    }

    pub fn with_env(self) -> Self {
        Self {
            backends: self.backends.with_env(),
            flags: self.flags.with_env(),
            backend_options: self.backend_options.with_env(),
            // What the program said, then the `BGPU_*` variables.
            options: self.options.or(super::Options::from_env()),
            ..self
        }
    }
}

/// Which adapter is preferred where there are several.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum PowerPreference {
    #[default]
    None = 0,
    LowPower = 1,
    HighPerformance = 2,
}

impl PowerPreference {
    /// `BGPU_POWER_PREF`: `low`, `high` or `none`.
    pub fn from_env() -> Option<Self> {
        match std::env::var("BGPU_POWER_PREF")
            .ok()?
            .to_lowercase()
            .as_str()
        {
            "low" => Some(Self::LowPower),
            "high" => Some(Self::HighPerformance),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

/// The kind of device an adapter is.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DeviceType {
    Other,
    IntegratedGpu,
    DiscreteGpu,
    VirtualGpu,
    Cpu,
}

/// What an adapter says it is.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct AdapterInfo {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub device_type: DeviceType,
    pub device_pci_bus_id: String,
    pub driver: String,
    pub driver_info: String,
    pub backend: Backend,
    pub subgroup_min_size: u32,
    pub subgroup_max_size: u32,
    pub transient_saves_memory: bool,
}

/// Which adapter to ask for.
#[derive(Clone, Copy, Debug)]
pub struct RequestAdapterOptions<'a, 'window> {
    pub power_preference: PowerPreference,
    pub force_fallback_adapter: bool,
    /// An adapter that can present to this surface.
    pub compatible_surface: Option<&'a super::super::Surface<'window>>,
}

impl Default for RequestAdapterOptions<'_, '_> {
    fn default() -> Self {
        Self {
            power_preference: PowerPreference::default(),
            force_fallback_adapter: false,
            compatible_surface: None,
        }
    }
}
