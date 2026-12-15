//! Bloom's render backend layer: the one way from the renderer to a graphics API.
//!
//! The backend is chosen at compile time and this module's types are that
//! backend's types: no trait objects, no function tables, no id lookups, so
//! the layer costs nothing. Which backend a build has: `build.rs` (`backend`). Bloom's Metal
//! on Macs with Apple's chips, iPhones and iPads; Bloom's Vulkan on Android; wgpu everywhere
//! else, and anywhere with `wgpu-backend`. `d3d12-backend` is Direct3D 12 without wgpu, on
//! Windows. `types.rs` and `descriptors.rs` hold what they share.
//!
//! No code outside this folder names a graphics API crate. CI runs
//! `python3 tools/gpu_facade.py --check`; without `--check` the script rewrites
//! `wgpu::` to `gpu::`, which is how later renderer work is brought over.

#[cfg(all(feature = "metal-native", not(target_vendor = "apple")))]
compile_error!("metal-native is for Apple's systems");
#[cfg(all(
    feature = "metal-native",
    any(feature = "vulkan-hybrid", feature = "graph-check")
))]
compile_error!("metal-native has no wgpu for the checks and the hybrid to work on");
#[cfg(all(feature = "vulkan-hybrid", feature = "graph-check"))]
compile_error!("graph-check reads wgpu's tracking, which does not see vulkan-hybrid's passes");

#[cfg(all(feature = "vulkan-backend", feature = "metal-native"))]
compile_error!("one backend: vulkan-backend or metal-native");
#[cfg(all(
    feature = "vulkan-backend",
    any(feature = "vulkan-hybrid", feature = "graph-check")
))]
compile_error!("vulkan-backend has no wgpu for the checks and the hybrid to work on");

#[cfg(all(feature = "d3d12-backend", not(windows)))]
compile_error!("d3d12-backend is for Windows");
#[cfg(all(
    feature = "d3d12-backend",
    any(feature = "vulkan-backend", feature = "metal-native")
))]
compile_error!("one backend: d3d12-backend, vulkan-backend or metal-native");
#[cfg(all(feature = "d3d12-backend", feature = "webgpu-backend"))]
compile_error!("one backend: d3d12-backend or webgpu-backend");
#[cfg(all(
    feature = "d3d12-backend",
    any(
        feature = "vulkan-hybrid",
        feature = "graph-check",
        feature = "frame-buffer-check"
    )
))]
compile_error!("d3d12-backend has no wgpu for the checks and the hybrid to work on");
#[cfg(all(feature = "webgpu-backend", not(target_arch = "wasm32")))]
compile_error!("webgpu-backend is for the browser");
#[cfg(all(
    feature = "webgpu-backend",
    any(feature = "vulkan-backend", feature = "metal-native")
))]
compile_error!("one backend: webgpu-backend, vulkan-backend or metal-native");
#[cfg(all(
    feature = "wgpu-backend",
    any(
        feature = "metal-native",
        feature = "vulkan-backend",
        feature = "d3d12-backend",
        feature = "webgpu-backend"
    )
))]
compile_error!(
    "one backend: wgpu-backend (named, or implied by graph-check, vulkan-hybrid or \
     vulkan-reference), or one of Bloom's own"
);

#[cfg(all(
    feature = "external-backend",
    any(
        feature = "metal-native",
        feature = "webgpu-backend",
        feature = "wgpu-backend"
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
mod clear_tests;
// Shaders cooked before the game runs, for every backend of Bloom's own.
#[cfg(any(bloom_native, feature = "shader-cook", feature = "d3d12-cook"))]
mod cooked;
#[cfg(any(
    feature = "d3d12-backend",
    bloom_d3d12,
    all(windows, feature = "d3d12-cook")
))]
mod d3d12;
mod descriptors;
mod frame_buffer;
// Layouts checked against the limits the device was opened with, by Bloom's own backends.
#[cfg_attr(
    not(any(bloom_metal, bloom_vulkan, feature = "d3d12-backend")),
    allow(dead_code)
)]
mod limit_check;
/// Live GPU memory by kind (Bloom's Metal counts it).
pub mod memory;
#[cfg(bloom_metal)]
mod metal;
mod targets;
#[cfg(bloom_native)]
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
#[cfg(feature = "vulkan-hybrid")]
use vulkan::{halves as metal, hybrid};
#[cfg(bloom_webgpu)]
mod webgpu;
#[cfg(not(bloom_native))]
mod wgpu_backend;
#[cfg(not(bloom_native))]
mod wgpu_commands;
#[cfg(not(bloom_native))]
mod wgpu_device;
#[cfg(feature = "graph-check")]
mod wgpu_graph_check;
#[cfg(not(bloom_native))]
mod wgpu_objects;
#[cfg(not(bloom_native))]
mod wgpu_rays;
#[cfg(not(bloom_native))]
mod wgpu_textures;
#[cfg(not(bloom_native))]
mod wgpu_upscaler;
#[cfg(not(bloom_native))]
mod wgpu_vocab;
pub use descriptors::*;
// A backend whose source is outside this repository (feature `external-backend`): build.rs writes
// `#[path = "<folder>/mod.rs"] mod external;` here, and its `native` is the build's backend. A base
// it has (d3d12-backend or vulkan-backend) is compiled above, but not exported. docs/gpu-interface.md.
#[cfg(bloom_external)]
include!(concat!(env!("OUT_DIR"), "/external_backend.rs"));
// What every backend provides: compiled in every build, never called.
mod interface;

/// The pack of cooked shaders the app ships (`cooked.rs`), by its path: called before the
/// first pipeline is made. The number of modules if it is used. No file there: nothing, not
/// even a line. A pack that cannot be read, or that is for another build or device, is said
/// in one line on stderr and not used: the shaders are cooked in the process as without one.
/// The wgpu backend has no packs and uses none.
pub fn use_cooked_shaders(path: &std::path::Path) -> Option<usize> {
    #[cfg(bloom_native)]
    return cooked::use_pack_if_there(path);
    #[cfg(not(bloom_native))]
    {
        let _ = path;
        None
    }
}

/// How many shaders came from the pack and how many were cooked in the process, in one line
/// on stderr, if a pack is in use: said when a prewarm ends, for a proof run to read.
pub fn say_cooked_counts() {
    #[cfg(bloom_native)]
    cooked::say_counts();
}

/// The pack in the app's own resources, for Bloom's Metal: `shaders/metal.pack` in
/// `Contents/Resources` of a Mac app, or beside the executable of an iPhone, iPad, Apple TV
/// or Vision Pro app. Says in one line whether one is used. A program outside an app, or a
/// run with `BLOOM_COOKED_SHADERS`, which names its own: nothing. The other backends: nothing.
pub fn use_bundled_cooked_shaders() -> Option<usize> {
    if !cfg!(bloom_metal) || std::env::var_os("BLOOM_COOKED_SHADERS").is_some() {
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
#[cfg(not(bloom_native))]
pub use frame_buffer::frame_ended;
pub use frame_buffer::FrameBuffer;
#[cfg(bloom_metal)]
pub use metal::native::*;
pub use targets::*;
#[cfg(bloom_native)]
pub use totals::{build_totals, pass_totals, totals, BuildTotals};
pub use types::*;
pub use vocab::{
    rwh, vertex_attr_array, AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, AdapterInfo, AddressMode, AstcBlock, AstcChannel, Backend,
    BackendOptions, Backends, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType,
    BlasGeometries, BlasGeometrySizeDescriptors, BlasTriangleGeometry,
    BlasTriangleGeometrySizeDescriptor, BlendComponent, BlendFactor, BlendOperation, BlendState,
    BufferAddress, BufferAsyncError, BufferBindingType, BufferSize, Color, ColorTargetState,
    ColorWrites, CommandEncoderDescriptor, CompareFunction, CompositeAlphaMode,
    ComputePassDescriptor, ComputePassTimestampWrites, CoreCounters, CreateBlasDescriptor,
    CreateTlasDescriptor, DepthBiasState, DepthStencilState, DeviceDescriptor, DeviceType,
    DisplayHandle, Dx12BackendOptions, Dx12Compiler, Error, ErrorFilter, ErrorSource,
    ExperimentalFeatures, Extent2d, Extent3d, Face, Features, FilterMode, FrontFace, HalCounters,
    IndexFormat, InstanceDescriptor, InstanceFlags, InternalCounter, InternalCounters, Limits,
    MapMode, MemoryHints, MipmapFilterMode, MultisampleState, Origin3d, PipelineCompilationOptions,
    PipelineStatisticsTypes, PlatformUpscaleInputs, PlatformUpscalerDescriptor,
    PlatformUpscalerLimits, PollError, PollStatus, PollType, PolygonMode, PowerPreference,
    PresentMode, PrimitiveState, PrimitiveTopology, QuerySetDescriptor, QueryType,
    RenderPassTimestampWrites, RequestAdapterError, RequestAdapterOptions, SamplerBindingType,
    SamplerBorderColor, SamplerDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages,
    StencilFaceState, StencilOperation, StencilState, StorageTextureAccess, SurfaceCapabilities,
    SurfaceConfiguration, SurfaceTarget, SurfaceTargetUnsafe, TexelCopyBufferInfo,
    TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect, TextureChannel, TextureDescriptor,
    TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureViewDescriptor,
    TextureViewDimension, Trace, UncapturedErrorHandler, VertexAttribute, VertexBufferLayout,
    VertexFormat, VertexStepMode, COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT,
};
#[cfg(all(bloom_vulkan, not(bloom_external)))]
pub use vulkan::native::*;
#[cfg(bloom_webgpu)]
pub use webgpu::native::*;
#[cfg(not(bloom_native))]
pub use wgpu_backend::*;
