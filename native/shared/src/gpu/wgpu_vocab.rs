//! The wgpu backend's boundary for Bloom's vocabulary (`vocab.rs`): each of Bloom's names to
//! wgpu's, on the stack, where a call hands it to wgpu. Nothing here allocates on a per-frame path:
//! the WGSL is a `Cow` as in wgpu (borrowed stays borrowed); a pipeline's vertex layouts and a
//! structure's geometry sizes are copied when the pipeline or structure is made or built.

#[cfg(target_arch = "wasm32")]
use super::vocab::SurfaceTarget;
use super::vocab::{
    util::TextureDataOrder, BindGroupLayoutDescriptor, BufferAsyncError, ErrorFilter, MapMode,
    PipelineCompilationOptions, ShaderModuleDescriptor, ShaderSource, SurfaceTargetUnsafe,
};

#[inline]
pub(super) fn shader_module(
    desc: ShaderModuleDescriptor<'_>,
) -> ::wgpu::ShaderModuleDescriptor<'_> {
    ::wgpu::ShaderModuleDescriptor {
        label: desc.label,
        source: match desc.source {
            ShaderSource::Wgsl(source) => ::wgpu::ShaderSource::Wgsl(source),
        },
    }
}

#[inline]
pub(super) fn bind_group_layout<'a>(
    desc: &BindGroupLayoutDescriptor<'a>,
    entries: &'a [::wgpu::BindGroupLayoutEntry],
) -> ::wgpu::BindGroupLayoutDescriptor<'a> {
    ::wgpu::BindGroupLayoutDescriptor {
        label: desc.label,
        entries,
    }
}

#[inline]
pub(super) fn compilation_options<'a>(
    options: &PipelineCompilationOptions<'a>,
) -> ::wgpu::PipelineCompilationOptions<'a> {
    ::wgpu::PipelineCompilationOptions {
        constants: options.constants,
        zero_initialize_workgroup_memory: options.zero_initialize_workgroup_memory,
    }
}

#[inline]
pub(super) fn map_mode(mode: MapMode) -> ::wgpu::MapMode {
    match mode {
        MapMode::Read => ::wgpu::MapMode::Read,
        MapMode::Write => ::wgpu::MapMode::Write,
    }
}

#[inline]
pub(super) fn error_filter(filter: ErrorFilter) -> ::wgpu::ErrorFilter {
    match filter {
        ErrorFilter::Validation => ::wgpu::ErrorFilter::Validation,
        ErrorFilter::OutOfMemory => ::wgpu::ErrorFilter::OutOfMemory,
        ErrorFilter::Internal => ::wgpu::ErrorFilter::Internal,
    }
}

#[inline]
pub(super) fn map_result(
    result: Result<(), ::wgpu::BufferAsyncError>,
) -> Result<(), BufferAsyncError> {
    result.map_err(|_| BufferAsyncError)
}

#[inline]
pub(super) fn texture_data_order(order: TextureDataOrder) -> ::wgpu::util::TextureDataOrder {
    match order {
        TextureDataOrder::LayerMajor => ::wgpu::util::TextureDataOrder::LayerMajor,
        TextureDataOrder::MipMajor => ::wgpu::util::TextureDataOrder::MipMajor,
    }
}

#[inline]
pub(super) fn surface_target_unsafe(target: SurfaceTargetUnsafe) -> ::wgpu::SurfaceTargetUnsafe {
    match target {
        SurfaceTargetUnsafe::RawHandle {
            raw_display_handle,
            raw_window_handle,
        } => ::wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle,
            raw_window_handle,
        },
        #[cfg(target_vendor = "apple")]
        SurfaceTargetUnsafe::CoreAnimationLayer(layer) => {
            ::wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(layer)
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline]
pub(super) fn surface_target(target: SurfaceTarget<'_>) -> ::wgpu::SurfaceTarget<'_> {
    match target {
        SurfaceTarget::Canvas(canvas) => ::wgpu::SurfaceTarget::Canvas(canvas),
        SurfaceTarget::_Window(_, never) => match never {},
    }
}

// Slice 2: enums of the same variants, one to one.
macro_rules! same {
    ($($name:ident: $from:ty => $to:ty { $($variant:ident),* $(,)? })*) => {$(
        #[inline(always)]
        pub(super) fn $name(value: $from) -> $to {
            match value { $(<$from>::$variant => <$to>::$variant,)* }
        }
    )*};
}

same! {
    backend_of: ::wgpu::Backend => super::Backend { Noop, Vulkan, Metal, Dx12, Gl, BrowserWebGpu }
    device_type_of: ::wgpu::DeviceType => super::DeviceType {
        Other, IntegratedGpu, DiscreteGpu, VirtualGpu, Cpu
    }
    power_preference: super::PowerPreference => ::wgpu::PowerPreference {
        None, LowPower, HighPerformance
    }
    update_mode: super::AccelerationStructureUpdateMode => ::wgpu::AccelerationStructureUpdateMode {
        Build, PreferUpdate
    }
    vertex_step_mode: super::VertexStepMode => ::wgpu::VertexStepMode { Vertex, Instance }
    topology: super::PrimitiveTopology => ::wgpu::PrimitiveTopology {
        PointList, LineList, LineStrip, TriangleList, TriangleStrip
    }
    index_format: super::IndexFormat => ::wgpu::IndexFormat { Uint16, Uint32 }
    front_face: super::FrontFace => ::wgpu::FrontFace { Ccw, Cw }
    face: super::Face => ::wgpu::Face { Front, Back }
    polygon_mode: super::PolygonMode => ::wgpu::PolygonMode { Fill, Line, Point }
    vertex_format: super::VertexFormat => ::wgpu::VertexFormat {
        Uint8, Uint8x2, Uint8x4, Sint8, Sint8x2, Sint8x4, Unorm8, Unorm8x2, Unorm8x4, Snorm8,
        Snorm8x2, Snorm8x4, Uint16, Uint16x2, Uint16x4, Sint16, Sint16x2, Sint16x4, Unorm16,
        Unorm16x2, Unorm16x4, Snorm16, Snorm16x2, Snorm16x4, Float16, Float16x2, Float16x4,
        Float32, Float32x2, Float32x3, Float32x4, Uint32, Uint32x2, Uint32x3, Uint32x4, Sint32,
        Sint32x2, Sint32x3, Sint32x4, Float64, Float64x2, Float64x3, Float64x4, Unorm10_10_10_2,
        Unorm8x4Bgra,
    }
}

/// Flags of the same bits (Bloom's flags are the same bit for the same name as wgpu's).
macro_rules! same_bits {
    ($($name:ident: $from:ty => $to:ty as $bits:ty;)*) => {$(
        #[inline(always)]
        pub(super) fn $name(value: $from) -> $to {
            <$to>::from_bits_truncate(value.bits() as $bits)
        }
    )*};
}

same_bits! {
    backends: super::Backends => ::wgpu::Backends as u32;
    backends_of: ::wgpu::Backends => super::Backends as u32;
    instance_flags: super::InstanceFlags => ::wgpu::InstanceFlags as u32;
    structure_flags: super::AccelerationStructureFlags => ::wgpu::AccelerationStructureFlags as u8;
    geometry_flags: super::AccelerationStructureGeometryFlags
        => ::wgpu::AccelerationStructureGeometryFlags as u8;
    statistics: super::PipelineStatisticsTypes => ::wgpu::PipelineStatisticsTypes as u8;
}

/// The display handle an instance keeps, handed on to wgpu.
#[derive(Debug)]
struct Display(Box<dyn super::DisplayHandle>);

impl ::wgpu::rwh::HasDisplayHandle for Display {
    fn display_handle(&self) -> Result<::wgpu::rwh::DisplayHandle<'_>, ::wgpu::rwh::HandleError> {
        self.0.display_handle()
    }
}

pub(super) fn instance(desc: super::InstanceDescriptor) -> ::wgpu::InstanceDescriptor {
    let mut out = ::wgpu::InstanceDescriptor::new_without_display_handle();
    out.backends = backends(desc.backends);
    out.flags = instance_flags(desc.flags);
    out.backend_options.dx12.shader_compiler = match desc.backend_options.dx12.shader_compiler {
        super::Dx12Compiler::Fxc => ::wgpu::Dx12Compiler::Fxc,
        super::Dx12Compiler::DynamicDxc { dxc_path } => {
            ::wgpu::Dx12Compiler::DynamicDxc { dxc_path }
        }
        super::Dx12Compiler::StaticDxc => ::wgpu::Dx12Compiler::StaticDxc,
        super::Dx12Compiler::Auto => ::wgpu::Dx12Compiler::Auto,
    };
    out.display = desc
        .display
        .map(|display| Box::new(Display(display)) as Box<dyn ::wgpu::wgt::WgpuHasDisplayHandle>);
    out
}

pub(super) fn request_adapter<'a, 'w>(
    options: &super::RequestAdapterOptions<'a, 'w>,
) -> ::wgpu::RequestAdapterOptions<'a, 'w> {
    ::wgpu::RequestAdapterOptions {
        power_preference: power_preference(options.power_preference),
        force_fallback_adapter: options.force_fallback_adapter,
        compatible_surface: options.compatible_surface.map(|surface| &surface.0),
    }
}

pub(super) fn adapter_info(info: ::wgpu::AdapterInfo) -> super::AdapterInfo {
    super::AdapterInfo {
        name: info.name,
        vendor: info.vendor,
        device: info.device,
        device_type: device_type_of(info.device_type),
        device_pci_bus_id: info.device_pci_bus_id,
        driver: info.driver,
        driver_info: info.driver_info,
        backend: backend_of(info.backend),
        subgroup_min_size: info.subgroup_min_size,
        subgroup_max_size: info.subgroup_max_size,
        transient_saves_memory: info.transient_saves_memory,
    }
}

#[inline(always)]
pub(super) fn color(color: super::Color) -> ::wgpu::Color {
    let super::Color { r, g, b, a } = color;
    ::wgpu::Color { r, g, b, a }
}

#[inline(always)]
pub(super) fn buffer_layout(layout: super::TexelCopyBufferLayout) -> ::wgpu::TexelCopyBufferLayout {
    ::wgpu::TexelCopyBufferLayout {
        offset: layout.offset,
        bytes_per_row: layout.bytes_per_row,
        rows_per_image: layout.rows_per_image,
    }
}

#[inline(always)]
pub(super) fn buffer_copy(info: super::TexelCopyBufferInfo<'_>) -> ::wgpu::TexelCopyBufferInfo<'_> {
    ::wgpu::TexelCopyBufferInfo {
        buffer: info.buffer,
        layout: buffer_layout(info.layout),
    }
}

#[inline(always)]
pub(super) fn encoder<'a>(
    desc: &super::CommandEncoderDescriptor<'a>,
) -> ::wgpu::CommandEncoderDescriptor<'a> {
    ::wgpu::CommandEncoderDescriptor { label: desc.label }
}

pub(super) fn query_set<'a>(
    desc: &super::QuerySetDescriptor<'a>,
) -> ::wgpu::QuerySetDescriptor<'a> {
    ::wgpu::QuerySetDescriptor {
        label: desc.label,
        ty: match desc.ty {
            super::QueryType::Occlusion => ::wgpu::QueryType::Occlusion,
            super::QueryType::Timestamp => ::wgpu::QueryType::Timestamp,
            super::QueryType::PipelineStatistics(types) => {
                ::wgpu::QueryType::PipelineStatistics(statistics(types))
            }
        },
        count: desc.count,
    }
}

pub(super) fn primitive(state: super::PrimitiveState) -> ::wgpu::PrimitiveState {
    ::wgpu::PrimitiveState {
        topology: topology(state.topology),
        strip_index_format: state.strip_index_format.map(index_format),
        front_face: front_face(state.front_face),
        cull_mode: state.cull_mode.map(face),
        unclipped_depth: state.unclipped_depth,
        polygon_mode: polygon_mode(state.polygon_mode),
        conservative: state.conservative,
    }
}

pub(super) fn multisample(state: super::MultisampleState) -> ::wgpu::MultisampleState {
    ::wgpu::MultisampleState {
        count: state.count,
        mask: state.mask,
        alpha_to_coverage_enabled: state.alpha_to_coverage_enabled,
    }
}

/// A pipeline's vertex attributes in wgpu's terms, one list per buffer, kept while the
/// pipeline is made.
pub(super) fn vertex_attributes(
    layouts: &[super::VertexBufferLayout<'_>],
) -> Vec<Vec<::wgpu::VertexAttribute>> {
    let attribute = |a: &super::VertexAttribute| ::wgpu::VertexAttribute {
        format: vertex_format(a.format),
        offset: a.offset,
        shader_location: a.shader_location,
    };
    layouts
        .iter()
        .map(|layout| layout.attributes.iter().map(attribute).collect())
        .collect()
}

pub(super) fn vertex_buffers<'a>(
    layouts: &[super::VertexBufferLayout<'_>],
    attributes: &'a [Vec<::wgpu::VertexAttribute>],
) -> Vec<::wgpu::VertexBufferLayout<'a>> {
    layouts
        .iter()
        .zip(attributes)
        .map(|(layout, attributes)| ::wgpu::VertexBufferLayout {
            array_stride: layout.array_stride,
            step_mode: vertex_step_mode(layout.step_mode),
            attributes,
        })
        .collect()
}

pub(super) fn blas<'a>(desc: &super::CreateBlasDescriptor<'a>) -> ::wgpu::CreateBlasDescriptor<'a> {
    ::wgpu::CreateBlasDescriptor {
        label: desc.label,
        flags: structure_flags(desc.flags),
        update_mode: update_mode(desc.update_mode),
    }
}

pub(super) fn tlas<'a>(desc: &super::CreateTlasDescriptor<'a>) -> ::wgpu::CreateTlasDescriptor<'a> {
    ::wgpu::CreateTlasDescriptor {
        label: desc.label,
        max_instances: desc.max_instances,
        flags: structure_flags(desc.flags),
        update_mode: update_mode(desc.update_mode),
    }
}

pub(super) fn geometry_size(
    size: &super::BlasTriangleGeometrySizeDescriptor,
) -> ::wgpu::BlasTriangleGeometrySizeDescriptor {
    ::wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: vertex_format(size.vertex_format),
        vertex_count: size.vertex_count,
        index_format: size.index_format.map(index_format),
        index_count: size.index_count,
        flags: geometry_flags(size.flags),
    }
}

pub(super) fn geometry_sizes(
    sizes: super::BlasGeometrySizeDescriptors,
) -> ::wgpu::BlasGeometrySizeDescriptors {
    let super::BlasGeometrySizeDescriptors::Triangles { descriptors } = sizes;
    ::wgpu::BlasGeometrySizeDescriptors::Triangles {
        descriptors: descriptors.iter().map(geometry_size).collect(),
    }
}

// Slice 3: textures, surfaces, pipeline state, bindings, samplers.

/// Formats: the same variants, and ASTC's block and channel.
macro_rules! formats {
    ($($variant:ident),* $(,)?) => {
        #[inline(always)]
        pub(super) fn format(value: super::TextureFormat) -> ::wgpu::TextureFormat {
            use super::TextureFormat as F;
            match value {
                $(F::$variant => ::wgpu::TextureFormat::$variant,)*
                F::Astc { block, channel } => ::wgpu::TextureFormat::Astc {
                    block: astc_block(block),
                    channel: astc_channel(channel),
                },
            }
        }

        #[inline(always)]
        pub(super) fn format_of(value: ::wgpu::TextureFormat) -> super::TextureFormat {
            use ::wgpu::TextureFormat as F;
            match value {
                $(F::$variant => super::TextureFormat::$variant,)*
                F::Astc { block, channel } => super::TextureFormat::Astc {
                    block: astc_block_of(block),
                    channel: astc_channel_of(channel),
                },
            }
        }
    };
}

formats! { R8Unorm, R8Snorm, R8Uint, R8Sint, R16Uint, R16Sint, R16Unorm, R16Snorm, R16Float, Rg8Unorm, Rg8Snorm, Rg8Uint, Rg8Sint, R32Uint, R32Sint, R32Float, Rg16Uint, Rg16Sint, Rg16Unorm, Rg16Snorm, Rg16Float, Rgba8Unorm, Rgba8UnormSrgb, Rgba8Snorm, Rgba8Uint, Rgba8Sint, Bgra8Unorm, Bgra8UnormSrgb, Rgb9e5Ufloat, Rgb10a2Uint, Rgb10a2Unorm, Rg11b10Ufloat, R64Uint, Rg32Uint, Rg32Sint, Rg32Float, Rgba16Uint, Rgba16Sint, Rgba16Unorm, Rgba16Snorm, Rgba16Float, Rgba32Uint, Rgba32Sint, Rgba32Float, Stencil8, Depth16Unorm, Depth24Plus, Depth24PlusStencil8, Depth32Float, Depth32FloatStencil8, NV12, P010, Bc1RgbaUnorm, Bc1RgbaUnormSrgb, Bc2RgbaUnorm, Bc2RgbaUnormSrgb, Bc3RgbaUnorm, Bc3RgbaUnormSrgb, Bc4RUnorm, Bc4RSnorm, Bc5RgUnorm, Bc5RgSnorm, Bc6hRgbUfloat, Bc6hRgbFloat, Bc7RgbaUnorm, Bc7RgbaUnormSrgb, Etc2Rgb8Unorm, Etc2Rgb8UnormSrgb, Etc2Rgb8A1Unorm, Etc2Rgb8A1UnormSrgb, Etc2Rgba8Unorm, Etc2Rgba8UnormSrgb, EacR11Unorm, EacR11Snorm, EacRg11Unorm, EacRg11Snorm }

same! {
    astc_block: super::AstcBlock => ::wgpu::AstcBlock { B4x4, B5x4, B5x5, B6x5, B6x6, B8x5, B8x6, B8x8, B10x5, B10x6, B10x8, B10x10, B12x10, B12x12 }
    astc_block_of: ::wgpu::AstcBlock => super::AstcBlock { B4x4, B5x4, B5x5, B6x5, B6x6, B8x5, B8x6, B8x8, B10x5, B10x6, B10x8, B10x10, B12x10, B12x12 }
    astc_channel: super::AstcChannel => ::wgpu::AstcChannel { Unorm, UnormSrgb, Hdr }
    astc_channel_of: ::wgpu::AstcChannel => super::AstcChannel { Unorm, UnormSrgb, Hdr }
    dimension: super::TextureDimension => ::wgpu::TextureDimension { D1, D2, D3 }
    dimension_of: ::wgpu::TextureDimension => super::TextureDimension { D1, D2, D3 }
    view_dimension: super::TextureViewDimension => ::wgpu::TextureViewDimension {
        D1, D2, D2Array, Cube, CubeArray, D3
    }
    aspect: super::TextureAspect => ::wgpu::TextureAspect {
        All, StencilOnly, DepthOnly, Plane0, Plane1, Plane2
    }
    present_mode: super::PresentMode => ::wgpu::PresentMode {
        AutoVsync, AutoNoVsync, Fifo, FifoRelaxed, Immediate, Mailbox
    }
    present_mode_of: ::wgpu::PresentMode => super::PresentMode {
        AutoVsync, AutoNoVsync, Fifo, FifoRelaxed, Immediate, Mailbox
    }
    alpha_mode: super::CompositeAlphaMode => ::wgpu::CompositeAlphaMode {
        Auto, Opaque, PreMultiplied, PostMultiplied, Inherit
    }
    alpha_mode_of: ::wgpu::CompositeAlphaMode => super::CompositeAlphaMode {
        Auto, Opaque, PreMultiplied, PostMultiplied, Inherit
    }
    blend_factor: super::BlendFactor => ::wgpu::BlendFactor {
        Zero, One, Src, OneMinusSrc, SrcAlpha, OneMinusSrcAlpha, Dst, OneMinusDst, DstAlpha,
        OneMinusDstAlpha, SrcAlphaSaturated, Constant, OneMinusConstant, Src1, OneMinusSrc1,
        Src1Alpha, OneMinusSrc1Alpha
    }
    blend_operation: super::BlendOperation => ::wgpu::BlendOperation {
        Add, Subtract, ReverseSubtract, Min, Max
    }
    stencil_operation: super::StencilOperation => ::wgpu::StencilOperation {
        Keep, Zero, Replace, Invert, IncrementClamp, DecrementClamp, IncrementWrap, DecrementWrap
    }
    compare: super::CompareFunction => ::wgpu::CompareFunction {
        Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always
    }
    sampler_binding: super::SamplerBindingType => ::wgpu::SamplerBindingType {
        Filtering, NonFiltering, Comparison
    }
    storage_access: super::StorageTextureAccess => ::wgpu::StorageTextureAccess {
        WriteOnly, ReadOnly, ReadWrite, Atomic
    }
    address_mode: super::AddressMode => ::wgpu::AddressMode {
        ClampToEdge, Repeat, MirrorRepeat, ClampToBorder
    }
    filter_mode: super::FilterMode => ::wgpu::FilterMode { Nearest, Linear }
    mipmap_filter: super::MipmapFilterMode => ::wgpu::MipmapFilterMode { Nearest, Linear }
    border_color: super::SamplerBorderColor => ::wgpu::SamplerBorderColor {
        TransparentBlack, OpaqueBlack, OpaqueWhite, Zero
    }
}

same_bits! {
    texture_usages: super::TextureUsages => ::wgpu::TextureUsages as u32;
    texture_usages_of: ::wgpu::TextureUsages => super::TextureUsages as u32;
    color_writes: super::ColorWrites => ::wgpu::ColorWrites as u32;
    shader_stages: super::ShaderStages => ::wgpu::ShaderStages as u32;
}

#[inline(always)]
pub(super) fn extent(size: super::Extent3d) -> ::wgpu::Extent3d {
    ::wgpu::Extent3d {
        width: size.width,
        height: size.height,
        depth_or_array_layers: size.depth_or_array_layers,
    }
}

#[inline(always)]
pub(super) fn extent_of(size: ::wgpu::Extent3d) -> super::Extent3d {
    super::Extent3d {
        width: size.width,
        height: size.height,
        depth_or_array_layers: size.depth_or_array_layers,
    }
}

#[inline(always)]
pub(super) fn origin(at: super::Origin3d) -> ::wgpu::Origin3d {
    ::wgpu::Origin3d {
        x: at.x,
        y: at.y,
        z: at.z,
    }
}

/// A list of formats in wgpu's terms. Made with a texture or a configuration, not per frame;
/// most are empty and allocate nothing.
pub(super) fn formats(formats: &[super::TextureFormat]) -> Vec<::wgpu::TextureFormat> {
    formats.iter().map(|f| format(*f)).collect()
}

pub(super) fn texture<'a>(
    desc: &super::TextureDescriptor<'a>,
    view_formats: &'a [::wgpu::TextureFormat],
) -> ::wgpu::TextureDescriptor<'a> {
    ::wgpu::TextureDescriptor {
        label: desc.label,
        size: extent(desc.size),
        mip_level_count: desc.mip_level_count,
        sample_count: desc.sample_count,
        dimension: dimension(desc.dimension),
        format: format(desc.format),
        usage: texture_usages(desc.usage),
        view_formats,
    }
}

#[inline(always)]
pub(super) fn view<'a>(
    desc: &super::TextureViewDescriptor<'a>,
) -> ::wgpu::TextureViewDescriptor<'a> {
    ::wgpu::TextureViewDescriptor {
        label: desc.label,
        format: desc.format.map(format),
        dimension: desc.dimension.map(view_dimension),
        usage: desc.usage.map(texture_usages),
        aspect: aspect(desc.aspect),
        base_mip_level: desc.base_mip_level,
        mip_level_count: desc.mip_level_count,
        base_array_layer: desc.base_array_layer,
        array_layer_count: desc.array_layer_count,
    }
}

pub(super) fn sampler<'a>(desc: &super::SamplerDescriptor<'a>) -> ::wgpu::SamplerDescriptor<'a> {
    ::wgpu::SamplerDescriptor {
        label: desc.label,
        address_mode_u: address_mode(desc.address_mode_u),
        address_mode_v: address_mode(desc.address_mode_v),
        address_mode_w: address_mode(desc.address_mode_w),
        mag_filter: filter_mode(desc.mag_filter),
        min_filter: filter_mode(desc.min_filter),
        mipmap_filter: mipmap_filter(desc.mipmap_filter),
        lod_min_clamp: desc.lod_min_clamp,
        lod_max_clamp: desc.lod_max_clamp,
        compare: desc.compare.map(compare),
        anisotropy_clamp: desc.anisotropy_clamp,
        border_color: desc.border_color.map(border_color),
    }
}

pub(super) fn surface_configuration(
    config: &super::SurfaceConfiguration,
) -> ::wgpu::SurfaceConfiguration {
    ::wgpu::SurfaceConfiguration {
        usage: texture_usages(config.usage),
        format: format(config.format),
        width: config.width,
        height: config.height,
        present_mode: present_mode(config.present_mode),
        desired_maximum_frame_latency: config.desired_maximum_frame_latency,
        alpha_mode: alpha_mode(config.alpha_mode),
        view_formats: formats(&config.view_formats),
    }
}

pub(super) fn surface_configuration_of(
    config: ::wgpu::SurfaceConfiguration,
) -> super::SurfaceConfiguration {
    super::SurfaceConfiguration {
        usage: texture_usages_of(config.usage),
        format: format_of(config.format),
        width: config.width,
        height: config.height,
        present_mode: present_mode_of(config.present_mode),
        desired_maximum_frame_latency: config.desired_maximum_frame_latency,
        alpha_mode: alpha_mode_of(config.alpha_mode),
        view_formats: config.view_formats.into_iter().map(format_of).collect(),
    }
}

pub(super) fn surface_capabilities_of(
    caps: ::wgpu::SurfaceCapabilities,
) -> super::SurfaceCapabilities {
    super::SurfaceCapabilities {
        formats: caps.formats.into_iter().map(format_of).collect(),
        present_modes: caps
            .present_modes
            .into_iter()
            .map(present_mode_of)
            .collect(),
        alpha_modes: caps.alpha_modes.into_iter().map(alpha_mode_of).collect(),
        usages: texture_usages_of(caps.usages),
    }
}

fn blend_component(c: super::BlendComponent) -> ::wgpu::BlendComponent {
    ::wgpu::BlendComponent {
        src_factor: blend_factor(c.src_factor),
        dst_factor: blend_factor(c.dst_factor),
        operation: blend_operation(c.operation),
    }
}

/// A pipeline's colour targets in wgpu's terms, kept while the pipeline is made.
pub(super) fn color_targets(
    targets: &[Option<super::ColorTargetState>],
) -> Vec<Option<::wgpu::ColorTargetState>> {
    targets
        .iter()
        .map(|target| {
            target.as_ref().map(|t| ::wgpu::ColorTargetState {
                format: format(t.format),
                blend: t.blend.map(|b| ::wgpu::BlendState {
                    color: blend_component(b.color),
                    alpha: blend_component(b.alpha),
                }),
                write_mask: color_writes(t.write_mask),
            })
        })
        .collect()
}

fn stencil_face(face: super::StencilFaceState) -> ::wgpu::StencilFaceState {
    ::wgpu::StencilFaceState {
        compare: compare(face.compare),
        fail_op: stencil_operation(face.fail_op),
        depth_fail_op: stencil_operation(face.depth_fail_op),
        pass_op: stencil_operation(face.pass_op),
    }
}

pub(super) fn depth_stencil(state: &super::DepthStencilState) -> ::wgpu::DepthStencilState {
    ::wgpu::DepthStencilState {
        format: format(state.format),
        depth_write_enabled: state.depth_write_enabled,
        depth_compare: state.depth_compare.map(compare),
        stencil: ::wgpu::StencilState {
            front: stencil_face(state.stencil.front),
            back: stencil_face(state.stencil.back),
            read_mask: state.stencil.read_mask,
            write_mask: state.stencil.write_mask,
        },
        bias: ::wgpu::DepthBiasState {
            constant: state.bias.constant,
            slope_scale: state.bias.slope_scale,
            clamp: state.bias.clamp,
        },
    }
}

fn binding_type(ty: super::BindingType) -> ::wgpu::BindingType {
    use super::BindingType as B;
    match ty {
        B::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size,
        } => ::wgpu::BindingType::Buffer {
            ty: match ty {
                super::BufferBindingType::Uniform => ::wgpu::BufferBindingType::Uniform,
                super::BufferBindingType::Storage { read_only } => {
                    ::wgpu::BufferBindingType::Storage { read_only }
                }
            },
            has_dynamic_offset,
            min_binding_size,
        },
        B::Sampler(ty) => ::wgpu::BindingType::Sampler(sampler_binding(ty)),
        B::Texture {
            sample_type,
            view_dimension: dim,
            multisampled,
        } => ::wgpu::BindingType::Texture {
            sample_type: match sample_type {
                super::TextureSampleType::Float { filterable } => {
                    ::wgpu::TextureSampleType::Float { filterable }
                }
                super::TextureSampleType::Depth => ::wgpu::TextureSampleType::Depth,
                super::TextureSampleType::Sint => ::wgpu::TextureSampleType::Sint,
                super::TextureSampleType::Uint => ::wgpu::TextureSampleType::Uint,
            },
            view_dimension: view_dimension(dim),
            multisampled,
        },
        B::StorageTexture {
            access,
            format: f,
            view_dimension: dim,
        } => ::wgpu::BindingType::StorageTexture {
            access: storage_access(access),
            format: format(f),
            view_dimension: view_dimension(dim),
        },
        B::AccelerationStructure { vertex_return } => {
            ::wgpu::BindingType::AccelerationStructure { vertex_return }
        }
        B::ExternalTexture => ::wgpu::BindingType::ExternalTexture,
    }
}

/// A layout's entries in wgpu's terms, kept while the layout is made.
pub(super) fn layout_entries(
    entries: &[super::BindGroupLayoutEntry],
) -> Vec<::wgpu::BindGroupLayoutEntry> {
    entries
        .iter()
        .map(|e| ::wgpu::BindGroupLayoutEntry {
            binding: e.binding,
            visibility: shader_stages(e.visibility),
            ty: binding_type(e.ty),
            count: e.count,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bloom's flags have wgpu's bits, name for name: the conversions copy bits, and the Vulkan
    /// and browser backends hand the bits on as they are.
    #[test]
    fn flags_have_wgpus_bits() {
        macro_rules! check {
            ($($ours:ty => $theirs:ty),* $(,)?) => {$(
                for (name, flag) in <$ours>::FLAGS {
                    let theirs = <$theirs>::from_name(name)
                        .unwrap_or_else(|| panic!("wgpu has no {}::{name}", stringify!($theirs)));
                    assert_eq!(flag.bits() as u64, theirs.bits() as u64, "{name}");
                }
                for (name, _) in <$theirs>::all().iter_names() {
                    assert!(
                        <$ours>::FLAGS.iter().any(|(ours, _)| *ours == name),
                        "{} has no {name}",
                        stringify!($ours)
                    );
                }
            )*};
        }
        check! {
            super::super::Backends => ::wgpu::Backends,
            super::super::InstanceFlags => ::wgpu::InstanceFlags,
            super::super::BufferUsages => ::wgpu::BufferUsages,
            super::super::AccelerationStructureFlags => ::wgpu::AccelerationStructureFlags,
            super::super::AccelerationStructureGeometryFlags => ::wgpu::AccelerationStructureGeometryFlags,
            super::super::PipelineStatisticsTypes => ::wgpu::PipelineStatisticsTypes,
            super::super::TextureUsages => ::wgpu::TextureUsages,
            super::super::ColorWrites => ::wgpu::ColorWrites,
            super::super::ShaderStages => ::wgpu::ShaderStages,
        }
    }

    /// Every format converts to the same wgpu format and back, and answers block questions as
    /// wgpu does.
    #[test]
    fn formats_match_wgpus() {
        use ::wgpu::TextureFormat as W;
        let mut all: Vec<W> = vec![];
        for f in [
            W::R8Unorm,
            W::Rg16Float,
            W::Rgba8UnormSrgb,
            W::Bgra8Unorm,
            W::Rgb10a2Unorm,
            W::Rg11b10Ufloat,
            W::Rgba16Float,
            W::Rgba32Float,
            W::Depth32Float,
            W::Depth24PlusStencil8,
            W::Depth32FloatStencil8,
            W::Stencil8,
            W::Depth16Unorm,
            W::Bc1RgbaUnorm,
            W::Bc7RgbaUnormSrgb,
            W::Etc2Rgb8Unorm,
            W::EacRg11Snorm,
            W::NV12,
            W::P010,
        ] {
            all.push(f);
        }
        for block in [
            ::wgpu::AstcBlock::B4x4,
            ::wgpu::AstcBlock::B10x6,
            ::wgpu::AstcBlock::B12x12,
        ] {
            for channel in [
                ::wgpu::AstcChannel::Unorm,
                ::wgpu::AstcChannel::UnormSrgb,
                ::wgpu::AstcChannel::Hdr,
            ] {
                all.push(W::Astc { block, channel });
            }
        }
        for theirs in all {
            let ours = format_of(theirs);
            assert_eq!(format(ours), theirs);
            assert_eq!(
                ours.block_dimensions(),
                theirs.block_dimensions(),
                "{theirs:?}"
            );
            assert_eq!(
                ours.block_copy_size(None),
                theirs.block_copy_size(None),
                "{theirs:?}"
            );
            assert_eq!(
                ours.has_depth_aspect(),
                theirs.has_depth_aspect(),
                "{theirs:?}"
            );
            assert_eq!(
                ours.has_stencil_aspect(),
                theirs.has_stencil_aspect(),
                "{theirs:?}"
            );
            assert_eq!(ours.is_srgb(), theirs.is_srgb(), "{theirs:?}");
            assert_eq!(ours.is_compressed(), theirs.is_compressed(), "{theirs:?}");
            assert_eq!(ours.is_bcn(), theirs.is_bcn(), "{theirs:?}");
            assert_eq!(ours.is_astc(), theirs.is_astc(), "{theirs:?}");
            assert_eq!(
                format(ours.remove_srgb_suffix()),
                theirs.remove_srgb_suffix()
            );
            assert_eq!(format(ours.add_srgb_suffix()), theirs.add_srgb_suffix());
        }
    }

    /// Each of Bloom's features is wgpu's of the same name, alone, and comes back as itself.
    #[test]
    fn features_keep_their_names() {
        for (name, flag) in super::super::Features::FLAGS {
            let theirs = features(*flag);
            assert_eq!(Some(theirs), ::wgpu::Features::from_name(name), "{name}");
            assert_eq!(features_of(theirs), *flag, "{name}");
        }
        assert_eq!(
            features_of(::wgpu::Features::all()),
            super::super::Features::all()
        );
        assert!(features(super::super::Features::empty()).is_empty());
    }

    /// Bloom's limits are wgpu's, field for field, from every constructor and method they share.
    #[test]
    fn limits_match_wgpus() {
        use super::super::Limits as L;
        use ::wgpu::Limits as W;
        let pairs = [
            (L::default(), W::default()),
            (L::defaults(), W::defaults()),
            (L::downlevel_defaults(), W::downlevel_defaults()),
            (
                L::downlevel_webgl2_defaults(),
                W::downlevel_webgl2_defaults(),
            ),
            (
                L::downlevel_defaults().using_resolution(L::default()),
                W::downlevel_defaults().using_resolution(W::default()),
            ),
            (
                L::downlevel_defaults().using_alignment(L::default()),
                W::downlevel_defaults().using_alignment(W::default()),
            ),
            (
                L::default().using_minimum_supported_acceleration_structure_values(),
                W::default().using_minimum_supported_acceleration_structure_values(),
            ),
        ];
        for (ours, theirs) in pairs {
            assert_eq!(limits(&ours), theirs);
            assert_eq!(limits_of(&theirs), ours);
            assert_eq!(
                format!("{ours:?}"),
                format!("{theirs:?}").replace("Limits", "Limits")
            );
        }
        let low = L::downlevel_webgl2_defaults();
        assert_eq!(
            low.check_limits(&L::default()),
            limits(&low).check_limits(&W::default())
        );
        assert_eq!(
            L::default().check_limits(&low),
            W::default().check_limits(&limits(&low))
        );
    }

    /// An error keeps its kind and words; a poll's answer its meaning; counters their counts.
    #[test]
    fn answers_keep_their_meaning() {
        let error = error_of(::wgpu::Error::Validation {
            source: "why".into(),
            description: "what".to_owned(),
        });
        assert!(matches!(error, super::super::Error::Validation { .. }));
        assert_eq!(error.to_string(), "what");
        assert_eq!(
            error_of(::wgpu::Error::OutOfMemory { source: "x".into() }).to_string(),
            "Out of Memory"
        );
        assert_eq!(
            poll_of(Ok(::wgpu::PollStatus::QueueEmpty)).unwrap(),
            super::super::PollStatus::QueueEmpty
        );
        assert!(matches!(
            poll_of(Err(::wgpu::PollError::WrongSubmissionIndex(3, 2))),
            Err(super::super::PollError::WrongSubmissionIndex(3, 2))
        ));
        let theirs = ::wgpu::wgt::InternalCounters::default();
        theirs.hal.textures.set(7);
        theirs.hal.memory_allocations.set(-2);
        let ours = counters_of(theirs);
        assert_eq!(ours.hal.textures.read(), 7);
        assert_eq!(ours.hal.memory_allocations.read(), -2);
        assert_eq!(ours.hal.buffers.read(), 0);
        let not_found = ::wgpu::RequestAdapterError::NotFound {
            active_backends: ::wgpu::Backends::METAL,
            requested_backends: ::wgpu::Backends::all(),
            supported_backends: ::wgpu::Backends::METAL | ::wgpu::Backends::VULKAN,
            no_fallback_backends: ::wgpu::Backends::empty(),
            no_adapter_backends: ::wgpu::Backends::METAL,
            incompatible_surface_backends: ::wgpu::Backends::empty(),
        };
        assert_eq!(
            adapter_error_of(not_found.clone()).to_string(),
            not_found.to_string()
        );
    }

    /// The renderer's TAA history format needs no features to be rendered to and sampled.
    #[test]
    fn rg16float_renders_and_samples_without_features() {
        let features =
            ::wgpu::TextureFormat::Rg16Float.guaranteed_format_features(::wgpu::Features::empty());
        let required =
            ::wgpu::TextureUsages::RENDER_ATTACHMENT | ::wgpu::TextureUsages::TEXTURE_BINDING;
        assert!(features.allowed_usages.contains(required));
    }
}

// Slice 4: the device group and the answers.

/// Bloom's features and wgpu's of the same name.
macro_rules! features {
    ($($name:ident),* $(,)?) => {
        /// Each of Bloom's features as wgpu's of the same name. Made when a device is asked for.
        pub(super) fn features(features: super::Features) -> ::wgpu::Features {
            let mut out = ::wgpu::Features::empty();
            $(if features.contains(super::Features::$name) {
                out |= ::wgpu::Features::$name;
            })*
            out
        }

        /// What an adapter or device reports, in the features Bloom names; others are dropped.
        pub(super) fn features_of(features: ::wgpu::Features) -> super::Features {
            let mut out = super::Features::empty();
            $(if features.contains(::wgpu::Features::$name) {
                out |= super::Features::$name;
            })*
            out
        }
    };
}

features! {
    TEXTURE_COMPRESSION_BC, TEXTURE_COMPRESSION_ETC2, TEXTURE_COMPRESSION_ASTC, TIMESTAMP_QUERY,
    INDIRECT_FIRST_INSTANCE, SHADER_F16, RG11B10UFLOAT_RENDERABLE, BGRA8UNORM_STORAGE,
    FLOAT32_FILTERABLE, DUAL_SOURCE_BLENDING, DEPTH32FLOAT_STENCIL8, DEPTH_CLIP_CONTROL,
    TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES, MULTI_DRAW_INDIRECT_COUNT, PRIMITIVE_INDEX,
    TEXTURE_BINDING_ARRAY, SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
    EXPERIMENTAL_RAY_QUERY,
}

/// Bloom's limits as wgpu's, field by field.
pub(super) fn limits(limits: &super::Limits) -> ::wgpu::Limits {
    let mut out = ::wgpu::Limits::default();
    macro_rules! copy {
        ($($name:ident),* $(,)?) => {
            $(out.$name = limits.$name;)*
        };
    }
    super::vocab::limit_fields!(copy);
    out
}

/// wgpu's limits as Bloom's, field by field.
pub(super) fn limits_of(limits: &::wgpu::Limits) -> super::Limits {
    let mut out = super::Limits::default();
    macro_rules! copy {
        ($($name:ident),* $(,)?) => {
            $(out.$name = limits.$name;)*
        };
    }
    super::vocab::limit_fields!(copy);
    out
}

pub(super) fn device<'a>(desc: &super::DeviceDescriptor<'a>) -> ::wgpu::DeviceDescriptor<'a> {
    ::wgpu::DeviceDescriptor {
        label: desc.label,
        required_features: features(desc.required_features),
        required_limits: limits(&desc.required_limits),
        experimental_features: if desc.experimental_features.is_enabled() {
            // SAFETY: the caller made `enabled()`, which is unsafe for the same reason.
            unsafe { ::wgpu::ExperimentalFeatures::enabled() }
        } else {
            ::wgpu::ExperimentalFeatures::disabled()
        },
        memory_hints: match &desc.memory_hints {
            super::MemoryHints::Performance => ::wgpu::MemoryHints::Performance,
            super::MemoryHints::MemoryUsage => ::wgpu::MemoryHints::MemoryUsage,
            super::MemoryHints::Manual {
                suballocated_device_memory_block_size,
            } => ::wgpu::MemoryHints::Manual {
                suballocated_device_memory_block_size: suballocated_device_memory_block_size
                    .clone(),
            },
        },
        trace: match &desc.trace {
            super::Trace::Off => ::wgpu::Trace::Off,
            #[cfg(feature = "trace")]
            super::Trace::Directory(path) => ::wgpu::Trace::Directory(path.clone()),
            #[cfg(feature = "trace")]
            super::Trace::Memory => ::wgpu::Trace::Memory,
        },
    }
}

pub(super) fn error_of(error: ::wgpu::Error) -> super::Error {
    match error {
        ::wgpu::Error::OutOfMemory { source } => super::Error::OutOfMemory { source },
        ::wgpu::Error::Validation {
            source,
            description,
        } => super::Error::Validation {
            source,
            description,
        },
        ::wgpu::Error::Internal {
            source,
            description,
        } => super::Error::Internal {
            source,
            description,
        },
    }
}

#[inline(always)]
pub(super) fn poll_of(
    result: Result<::wgpu::PollStatus, ::wgpu::PollError>,
) -> Result<super::PollStatus, super::PollError> {
    match result {
        Ok(::wgpu::PollStatus::QueueEmpty) => Ok(super::PollStatus::QueueEmpty),
        Ok(::wgpu::PollStatus::WaitSucceeded) => Ok(super::PollStatus::WaitSucceeded),
        Ok(::wgpu::PollStatus::Poll) => Ok(super::PollStatus::Poll),
        Err(::wgpu::PollError::Timeout) => Err(super::PollError::Timeout),
        Err(::wgpu::PollError::WrongSubmissionIndex(asked, done)) => {
            Err(super::PollError::WrongSubmissionIndex(asked, done))
        }
    }
}

pub(super) fn counters_of(counters: ::wgpu::wgt::InternalCounters) -> super::InternalCounters {
    let out = super::InternalCounters::default();
    macro_rules! copy {
        ($($name:ident),*) => {
            $(out.hal.$name.set(counters.hal.$name.read());)*
        };
    }
    super::vocab::with_hal_counters!(copy);
    out
}

pub(super) fn adapter_error_of(error: ::wgpu::RequestAdapterError) -> super::RequestAdapterError {
    match error {
        ::wgpu::RequestAdapterError::NotFound {
            active_backends,
            requested_backends,
            supported_backends,
            no_fallback_backends,
            no_adapter_backends,
            incompatible_surface_backends,
        } => super::RequestAdapterError::NotFound {
            active_backends: backends_of(active_backends),
            requested_backends: backends_of(requested_backends),
            supported_backends: backends_of(supported_backends),
            no_fallback_backends: backends_of(no_fallback_backends),
            no_adapter_backends: backends_of(no_adapter_backends),
            incompatible_surface_backends: backends_of(incompatible_surface_backends),
        },
        ::wgpu::RequestAdapterError::EnvNotSet => super::RequestAdapterError::EnvNotSet,
        // wgpu 29 has no other: the enum is only non-exhaustive.
        _ => super::RequestAdapterError::EnvNotSet,
    }
}
