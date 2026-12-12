//! The wgpu backend's boundary for Bloom's vocabulary (`vocab.rs`): each of Bloom's names to
//! wgpu's, on the stack, where a call hands it to wgpu. Nothing here allocates except the WGSL,
//! which wgpu takes by `Cow` as Bloom does (borrowed stays borrowed).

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
