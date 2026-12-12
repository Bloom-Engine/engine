//! Debt, and the only file in `gpu/webgpu` that may name wgpu. The plain data the renderer and
//! this backend share (formats, limits, descriptors without objects) is still wgpu's, lent to
//! every backend of Bloom's own. Bloom's own types replace it slice by slice; each slice deletes
//! names here. The backend cannot pass its gate or become the browser's default while this file
//! has a name in it (`tools/gpu_facade.py` counts them).

pub use ::wgpu::util::{DrawIndexedIndirectArgs, TextureDataOrder};
pub use ::wgpu::wgt::{
    InternalCounters, PollError, PollStatus, PollType as PollTypeOf,
    RequestAdapterOptions as RequestAdapterOptionsOf, TexelCopyBufferInfo as TexelCopyBufferInfoOf,
    TexelCopyTextureInfo as TexelCopyTextureInfoOf,
};
pub use ::wgpu::{
    rwh, vertex_attr_array, AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, AdapterInfo, AddressMode, AstcBlock, AstcChannel, Backend,
    BackendOptions, Backends, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType,
    BlasGeometrySizeDescriptors, BlasTriangleGeometrySizeDescriptor, BlendComponent, BlendFactor,
    BlendOperation, BlendState, BufferAddress, BufferAsyncError, BufferBindingType, BufferSize,
    Color, ColorTargetState, ColorWrites, CommandEncoderDescriptor, CompareFunction,
    CompositeAlphaMode, CreateBlasDescriptor, CreateTlasDescriptor, DepthBiasState,
    DepthStencilState, DeviceDescriptor, DeviceType, Dx12Compiler, Error, ErrorFilter,
    ExperimentalFeatures, Extent3d, Face, Features, FilterMode, FrontFace, IndexFormat,
    InstanceDescriptor, InstanceFlags, Limits, MapMode, MipmapFilterMode, MultisampleState,
    Origin3d, PipelineCache, PipelineCompilationOptions, PolygonMode, PowerPreference, PresentMode,
    PrimitiveState, PrimitiveTopology, QuerySetDescriptor, QueryType, SamplerBindingType,
    SamplerDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages, StencilState,
    StorageTextureAccess, SurfaceConfiguration, SurfaceTarget, SurfaceTargetUnsafe,
    TexelCopyBufferLayout, TextureAspect, TextureDescriptor, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureViewDescriptor, TextureViewDimension, Trace,
    VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode, COPY_BUFFER_ALIGNMENT,
    COPY_BYTES_PER_ROW_ALIGNMENT,
};
pub use ::wgpu::{
    RequestAdapterError, StencilFaceState, StencilOperation, SurfaceCapabilities,
    UncapturedErrorHandler,
};
