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
) -> ::wgpu::BindGroupLayoutDescriptor<'a> {
    ::wgpu::BindGroupLayoutDescriptor {
        label: desc.label,
        entries: desc.entries,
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
