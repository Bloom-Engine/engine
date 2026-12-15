//! Bloom's render backend layer: the one way from the renderer to a graphics API.
//!
//! The backend is chosen at compile time and this module's types are that
//! backend's types: no trait objects, no function tables, no id lookups, so
//! the layer costs nothing. Which backend a build has: `build.rs` (`backend`). Bloom's Metal
//! on Apple's systems, Bloom's Vulkan on Android and Linux, Bloom's Direct3D 12 on Windows and
//! Bloom's WebGPU in the browser; an external backend (`external-backend`) for the consoles.
//! wgpu is not a backend any more (issue 402). `types.rs` and `descriptors.rs` hold what they
//! share.
//!
//! No code outside this folder names a graphics API crate. CI runs
//! `python3 tools/gpu_facade.py --check`; without `--check` the script rewrites
//! `wgpu::` to `gpu::`, which is how renderer work written against wgpu is brought over.

#[cfg(all(feature = "metal-native", not(target_vendor = "apple")))]
compile_error!("metal-native is for Apple's systems");

#[cfg(all(feature = "vulkan-backend", feature = "metal-native"))]
compile_error!("one backend: vulkan-backend or metal-native");

#[cfg(all(feature = "d3d12-backend", not(windows)))]
compile_error!("d3d12-backend is for Windows");
#[cfg(all(
    feature = "d3d12-backend",
    any(feature = "vulkan-backend", feature = "metal-native")
))]
compile_error!("one backend: d3d12-backend, vulkan-backend or metal-native");
#[cfg(all(feature = "d3d12-backend", feature = "webgpu-backend"))]
compile_error!("one backend: d3d12-backend or webgpu-backend");
#[cfg(all(feature = "d3d12-backend", feature = "frame-buffer-check"))]
compile_error!("d3d12-backend does not run frame-buffer-check (its frame_ended does not call it)");
#[cfg(all(feature = "webgpu-backend", not(target_arch = "wasm32")))]
compile_error!("webgpu-backend is for the browser");
#[cfg(all(
    feature = "webgpu-backend",
    any(feature = "vulkan-backend", feature = "metal-native")
))]
compile_error!("one backend: webgpu-backend, vulkan-backend or metal-native");
// No backend: a target build.rs has no row for (`default_backend`), with no backend named.
#[cfg(not(bloom_native))]
compile_error!(
    "no GPU backend for this target: build.rs (`default_backend`) has no row for it, and no \
     backend feature is named; a wasm32 build takes `web`"
);
#[cfg(all(
    feature = "external-backend",
    any(
        feature = "metal-native",
        feature = "webgpu-backend"
    )
))]
compile_error!("external-backend has no base, or one: d3d12-backend or vulkan-backend");
#[cfg(all(
    feature = "external-backend",
    feature = "d3d12-backend",
    feature = "vulkan-backend"
))]
compile_error!("external-backend has one base: d3d12-backend or vulkan-backend");

#[cfg(all(test, not(target_arch = "wasm32")))]
mod blend_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod clear_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod mapping_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod occlusion_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod error_scope_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod layout_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod owned_pass_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod read_only_depth_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod resolve_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod stencil_tests;
// Not through an external backend: `gpu::Validation` is the backend's own there.
#[cfg(all(test, not(target_arch = "wasm32"), not(bloom_external)))]
mod validation_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod format_tests;
#[cfg(all(test, not(target_arch = "wasm32"), not(bloom_d3d12)))]
mod destroy_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod device_destroy_tests;
// Shaders cooked before the game runs, for every backend of Bloom's own.
mod cooked;
// Packs of cooked shaders made offline: the API over `cooked` (RFC 0004, section 4).
pub mod cook;
#[cfg(any(
    feature = "d3d12-backend",
    bloom_d3d12,
    all(windows, feature = "d3d12-cook")
))]
mod d3d12;
mod descriptors;
mod frame_buffer;
// The instance of every backend, with the options set first.
mod instance;
pub use instance::Instance;
// Layouts checked against the limits the device was opened with, by Bloom's own backends.
#[cfg_attr(
    not(any(bloom_metal, bloom_vulkan, feature = "d3d12-backend")),
    allow(dead_code)
)]
mod limit_check;
mod measure;
// A buffer's mapping state, and mapping when made, on the native backends.
#[cfg_attr(not(any(bloom_metal, bloom_vulkan, bloom_d3d12)), allow(dead_code))]
mod mapping;
// Which occlusion queries have been written, on Vulkan and Direct3D 12.
#[cfg(any(bloom_vulkan, bloom_d3d12))]
mod queries;
// A device's error scopes, its handler and its loss, on the native backends; on the web, its loss.
#[cfg(any(bloom_metal, bloom_vulkan, bloom_d3d12, bloom_webgpu))]
#[cfg_attr(bloom_webgpu, allow(dead_code))]
mod device_errors;
// An external backend has its own.
#[cfg(all(any(bloom_metal, bloom_vulkan, bloom_d3d12), not(bloom_external)))]
pub use device_errors::{CarriedErrorScopes, ErrorScope};
#[cfg(all(
    any(bloom_metal, bloom_vulkan, bloom_d3d12, bloom_webgpu),
    not(bloom_external)
))]
pub use device_errors::Validation;
/// Live GPU memory by kind (Bloom's Metal counts it).
pub mod memory;
#[cfg(bloom_metal)]
mod metal;
mod owned;
// Destroyed buffers and textures, where the device has errors (`device_errors`).
#[cfg(any(bloom_metal, bloom_vulkan, bloom_d3d12, bloom_webgpu))]
#[cfg_attr(any(bloom_webgpu, bloom_d3d12, bloom_external), allow(dead_code))]
mod life;
// WebGPU's rule for the aspect of a copy between a texture and a buffer, on every native backend.
// Used by Metal, Vulkan and Direct3D 12 (compiled as a base too, with `d3d12-backend`).
#[cfg(any(bloom_native, feature = "d3d12-backend"))]
#[cfg_attr(
    not(any(bloom_metal, bloom_vulkan, feature = "d3d12-backend")),
    allow(dead_code)
)]
mod copy_check;
// WebGPU's feature checks at creation, with `Validation::Full`.
#[cfg(any(bloom_metal, bloom_vulkan, bloom_d3d12))]
#[cfg_attr(bloom_external, allow(dead_code))]
mod feature_check;
pub use owned::{OwnedComputePass, OwnedRenderPass};
mod targets;
mod totals;
mod types;
#[cfg_attr(
    not(any(bloom_metal, bloom_vulkan, feature = "d3d12-backend")),
    allow(dead_code)
)]
mod usage_check;
mod vocab;
#[cfg(any(feature = "vulkan-native", bloom_vulkan))]
mod vulkan;
#[cfg(bloom_webgpu)]
mod webgpu;
pub use descriptors::*;
pub use mapping::BufferMapState;
// A backend whose source is outside this repository (feature `external-backend`): build.rs writes
// `#[path = "<folder>/mod.rs"] mod external;` here, and its `native` is the build's backend. A base
// it has (d3d12-backend or vulkan-backend) is compiled above, but not exported. docs/gpu-interface.md.
#[cfg(bloom_external)]
include!(concat!(env!("OUT_DIR"), "/external_backend.rs"));
// bgpu's API, what every backend provides: compiled in every build, never called. The engine
// keeps its own subset, of what its renderer calls (native/shared/src/gpu_interface.rs).
mod api;

/// The pack of cooked shaders the app ships (`cooked.rs`), by its path: called before the
/// first pipeline is made. The number of modules if it is used. No file there: nothing, not
/// even a line. A pack that cannot be read, or that is for another build or device, is said
/// in one line on stderr and not used: the shaders are cooked in the process as without one.
pub fn use_cooked_shaders(path: &std::path::Path) -> Option<usize> {
    cooked::use_pack_if_there(path)
}

/// How many shaders came from the pack and how many were cooked in the process, in one line
/// on stderr, if a pack is in use: said when a prewarm ends, for a proof run to read.
pub fn say_cooked_counts() {
    cooked::say_counts();
}

/// The pack in the app's own resources, for Bloom's Metal: `shaders/metal.pack` in
/// `Contents/Resources` of a Mac app, or beside the executable of an iPhone, iPad, Apple TV
/// or Vision Pro app. Says in one line whether one is used. A program outside an app, or a
/// run with a pack in use already (`shaders.pack`, `Instance::use_shader_pack`): nothing. The
/// other backends: nothing.
pub fn use_bundled_cooked_shaders() -> Option<usize> {
    use_bundled_shader_pack(&CookedShaders::default())
}

/// `use_bundled_cooked_shaders` for a program that calls it before it makes its instance, with
/// the options it will make it with: nothing if they name a pack (`pack`), and a bundled pack
/// that cannot be read stops the run if they are strict (`strict`, which is set here as
/// `Instance::new` would).
pub fn use_bundled_shader_pack(options: &CookedShaders) -> Option<usize> {
    if options.pack.is_some() {
        return None;
    }
    if let Some(strict) = options.strict {
        vocab::SHADERS_STRICT.put(strict);
    }
    if !cfg!(bloom_metal) || cooked::counts().is_some() {
        return None;
    }
    let exe = std::env::current_exe().ok()?;
    let folder = exe.parent()?;
    let resources = if cfg!(target_os = "macos") {
        // .app/Contents/MacOS/<exe>
        let contents = folder.parent()?;
        let app = contents.parent()?;
        if folder.file_name()? != "MacOS" || contents.file_name()? != "Contents" {
            return None;
        }
        if app.extension()? != "app" {
            return None;
        }
        contents.join("Resources")
    } else {
        // .app/<exe>
        if folder.extension()? != "app" {
            return None;
        }
        folder.to_owned()
    };
    let pack = resources.join("shaders").join("metal.pack");
    let used = use_cooked_shaders(&pack);
    // A pack that is there but not used has said why already.
    if !pack.is_file() {
        eprintln!(
            "gpu shaders: no pack of cooked shaders in the app; they are cooked in the process"
        );
    }
    used
}
#[cfg(all(bloom_d3d12, not(bloom_external)))]
pub use d3d12::native::*;
#[cfg(bloom_external)]
pub use external::native::*;
pub use frame_buffer::FrameBuffer;
#[cfg(bloom_metal)]
pub use metal::native::*;
pub use targets::*;
pub use totals::{build_totals, pass_totals, totals, uploaded_bytes, BuildTotals};
pub use types::*;
pub use vocab::{
    rwh, vertex_attr_array, AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, AdapterInfo, AddressMode, Agility, AstcBlock, AstcChannel,
    Backend, BackendOptions, Backends, BindGroupLayoutDescriptor, BindGroupLayoutEntry,
    BindingType, BlasGeometries, BlasGeometrySizeDescriptors, BlasTriangleGeometry,
    BlasTriangleGeometrySizeDescriptor, BlendComponent, BlendFactor, BlendOperation, BlendState,
    BufferAddress, BufferAsyncError, BufferBindingType, BufferSize, Color, ColorTargetState,
    ColorWrites, CommandEncoderDescriptor, CompareFunction, CompositeAlphaMode,
    ComputePassDescriptor, ComputePassTimestampWrites, CookedShaders, CoreCounters,
    CreateBlasDescriptor, CreateTlasDescriptor, DepthBiasState, DepthStencilState,
    DeviceDescriptor, DeviceLostReason, DeviceType, Diagnostics, DisplayHandle, Dx12BackendOptions,
    Dx12Compiler, Error, ErrorFilter, ErrorSource, ExperimentalFeatures, Extent2d, Extent3d, Face,
    Features, FilterMode, FrontFace, HalCounters, IndexFormat, InstanceDescriptor, InstanceFlags,
    InternalCounter, InternalCounters, Lacking, Limits, MapMode, MemoryHints, MipmapFilterMode,
    MultisampleState, Options, Origin3d, PipelineCompilationOptions, PipelineStatisticsTypes,
    PlatformUpscaleInputs, PlatformUpscalerDescriptor, PlatformUpscalerLimits, PollError,
    PollStatus, PollType, PolygonMode, PowerPreference, PresentMode, PrimitiveState,
    PrimitiveTopology, QuerySetDescriptor, QueryType, RenderPassTimestampWrites,
    RequestAdapterError, RequestAdapterOptions, SamplerBindingType, SamplerBorderColor,
    SamplerDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages, StencilFaceState,
    StencilOperation, StencilState, StorageTextureAccess, SurfaceCapabilities,
    SurfaceConfiguration, SurfaceTarget, SurfaceTargetUnsafe, TexelCopyBufferInfo,
    TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect, TextureChannel, TextureDescriptor,
    TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureViewDescriptor,
    TextureViewDimension, UncapturedErrorHandler, VertexAttribute, VertexBufferLayout,
    VertexFormat, VertexStepMode, COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT,
};
#[cfg(all(bloom_vulkan, not(bloom_external)))]
pub use vulkan::native::*;
#[cfg(bloom_webgpu)]
pub use webgpu::native::*;
