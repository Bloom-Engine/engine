//! Debt, and the only file in `gpu/webgpu` that may name wgpu. The plain data the renderer and
//! this backend share (formats, limits, descriptors without objects) is still wgpu's, lent to
//! every backend of Bloom's own. Bloom's own types replace it slice by slice; each slice deletes
//! names here. The backend cannot pass its gate or become the browser's default while this file
//! has a name in it (`tools/gpu_facade.py` counts them).

pub use ::wgpu::wgt::{
    InternalCounters, PollError, PollStatus, PollType as PollTypeOf,
    TexelCopyTextureInfo as TexelCopyTextureInfoOf,
};
pub use ::wgpu::{
    rwh, AddressMode, AstcBlock, AstcChannel, BindGroupLayoutEntry, BindingType, BlendComponent,
    BlendFactor, BlendOperation, BlendState, BufferBindingType, BufferSize, ColorTargetState,
    ColorWrites, CompareFunction, CompositeAlphaMode, DepthBiasState, DepthStencilState,
    DeviceDescriptor, Error, ExperimentalFeatures, Extent3d, Features, FilterMode, Limits,
    MipmapFilterMode, Origin3d, PresentMode, SamplerBindingType, SamplerDescriptor, ShaderStages,
    StencilState, StorageTextureAccess, SurfaceConfiguration, TextureAspect, TextureDescriptor,
    TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureViewDescriptor,
    TextureViewDimension, Trace, COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT,
};
pub use ::wgpu::{
    RequestAdapterError, StencilFaceState, StencilOperation, SurfaceCapabilities,
    UncapturedErrorHandler,
};
