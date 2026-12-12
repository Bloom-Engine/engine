//! Bloom's render backend layer: the one way from the renderer to a graphics API.
//!
//! The backend is chosen at compile time and this module's types are that
//! backend's types: no trait objects, no function tables, no id lookups, so
//! the layer costs nothing. Which backend a build has: `build.rs` (`backend`). Bloom's Metal
//! on Macs with Apple's chips, iPhones and iPads; wgpu everywhere else, and anywhere with `wgpu-backend`. `types.rs` and `descriptors.rs` hold what they share.
//!
//! No code outside this folder names a graphics API crate. CI runs
//! `python3 tools/gpu_facade.py --check`; without `--check` the script rewrites
//! `wgpu::` to `gpu::`, which is how later renderer work is brought over.

#[cfg(all(feature = "metal-native", not(target_vendor = "apple")))]
compile_error!("metal-native is for Apple's systems");
#[cfg(all(
    feature = "metal-native",
    any(
        feature = "vulkan-hybrid",
        feature = "graph-check",
        feature = "frame-buffer-check"
    )
))]
compile_error!("metal-native has no wgpu for the checks and the hybrid to work on");
#[cfg(all(feature = "vulkan-hybrid", feature = "graph-check"))]
compile_error!("graph-check reads wgpu's tracking, which does not see vulkan-hybrid's passes");

#[cfg(all(feature = "vulkan-backend", feature = "metal-native"))]
compile_error!("one backend: vulkan-backend or metal-native");
#[cfg(all(
    feature = "vulkan-backend",
    any(
        feature = "vulkan-hybrid",
        feature = "graph-check",
        feature = "frame-buffer-check"
    )
))]
compile_error!("vulkan-backend has no wgpu for the checks and the hybrid to work on");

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
        feature = "webgpu-backend"
    )
))]
compile_error!(
    "one backend: wgpu-backend (named, or implied by graph-check, frame-buffer-check, \
     vulkan-hybrid or vulkan-reference), or one of Bloom's own"
);

// Shaders cooked before the game runs, for every backend of Bloom's own.
#[cfg(any(bloom_native, feature = "shader-cook"))]
mod cooked;
mod descriptors;
mod frame_buffer;
#[cfg(bloom_metal)]
mod metal;
mod targets;
#[cfg(bloom_native)]
mod totals;
mod types;
mod vocab;
#[cfg(feature = "vulkan-native")]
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
mod wgpu_vocab;
pub use descriptors::*;
#[cfg(not(bloom_native))]
pub use frame_buffer::frame_ended;
pub use frame_buffer::FrameBuffer;
#[cfg(bloom_metal)]
pub use metal::native::*;
pub use targets::*;
#[cfg(bloom_native)]
pub use totals::totals;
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
    ExperimentalFeatures, Extent3d, Face, Features, FilterMode, FrontFace, HalCounters,
    IndexFormat, InstanceDescriptor, InstanceFlags, InternalCounter, InternalCounters, Limits,
    MapMode, MemoryHints, MipmapFilterMode, MultisampleState, Origin3d, PipelineCompilationOptions,
    PipelineStatisticsTypes, PollError, PollStatus, PollType, PolygonMode, PowerPreference,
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
#[cfg(bloom_vulkan)]
pub use vulkan::native::*;
#[cfg(bloom_webgpu)]
pub use webgpu::native::*;
#[cfg(not(bloom_native))]
pub use wgpu_backend::*;
