//! bgpu's API: one entry per type and method that every backend provides, each a function that
//! calls it with its real arguments and result. Compiled in every build and never called, so it
//! costs nothing; a backend that lacks a method or has it in another shape fails here, under the
//! entry's name. It is the work list of a backend written from scratch (an external one:
//! docs/gpu-interface.md, and its template in native/bgpu/tests/external_backend_template), and
//! the API a program written against bgpu may count on, whatever the backend.
//!
//! It cannot drift: Rust compiles it against every backend, and `tools/gpu_interface.py --check`
//! (CI, the gpu-facade job) holds its `mod <type>` blocks to the public methods of the backends'
//! types: plainly the ones every native backend has, under a `#[cfg]` the ones only some have,
//! and the script's `API_EXCLUDED` says why any is left out (a test hook, a type not every backend
//! exports by name). A result type that not every backend exports by name (a future, a mapped
//! range, an error scope) is checked by using it as a program does.
//!
//! The engine keeps its own list, of what its renderer calls (native/shared/src/gpu_interface.rs):
//! a subset of this one, held to the engine's calls.
#![allow(dead_code)]

use super::*;
use std::ops::Range;

/// What a future gives, without running it.
fn gives<F: std::future::IntoFuture>(_: F) -> Option<F::Output> {
    None
}

/// Free functions.
fn frame_ended_(device: &Device, queue: &Queue) {
    super::frame_ended(device, queue)
}
fn create_buffer_init(device: &Device, desc: &util::BufferInitDescriptor<'_>) -> Buffer {
    use util::DeviceExt;
    device.create_buffer_init(desc)
}

mod instance {
    use super::*;
    fn new(desc: InstanceDescriptor) -> Instance {
        Instance::new(desc)
    }
    fn request_adapter(
        instance: &Instance,
        options: &RequestAdapterOptions<'_, '_>,
    ) -> Option<Result<Adapter, RequestAdapterError>> {
        gives(instance.request_adapter(options))
    }
    fn enumerate_adapters(instance: &Instance, backends: Backends) -> Option<Vec<Adapter>> {
        gives(instance.enumerate_adapters(backends))
    }
    /// A canvas: the browser's two backends.
    #[cfg(target_arch = "wasm32")]
    fn create_surface<'w>(instance: &Instance, target: SurfaceTarget<'w>) -> Option<Surface<'w>> {
        instance.create_surface(target).ok()
    }
    fn create_surface_unsafe<'w>(
        instance: &Instance,
        target: SurfaceTargetUnsafe,
    ) -> Option<Surface<'w>> {
        // SAFETY: never called.
        unsafe { instance.create_surface_unsafe(target) }.ok()
    }
}

mod adapter {
    use super::*;
    fn features(adapter: &Adapter) -> Features {
        adapter.features()
    }
    fn limits(adapter: &Adapter) -> Limits {
        adapter.limits()
    }
    fn get_info(adapter: &Adapter) -> AdapterInfo {
        adapter.get_info()
    }
    fn platform_upscaler_limits(adapter: &Adapter) -> Option<PlatformUpscalerLimits> {
        adapter.platform_upscaler_limits()
    }
    /// Every backend but Metal's, which presents to whatever surface it is given.
    #[cfg(not(bloom_metal))]
    fn is_surface_supported(adapter: &Adapter, surface: &Surface<'_>) -> bool {
        adapter.is_surface_supported(surface)
    }
    fn request_device(
        adapter: &Adapter,
        desc: &DeviceDescriptor<'_>,
    ) -> Option<Option<(Device, Queue)>> {
        gives(adapter.request_device(desc)).map(Result::ok)
    }
}

mod device {
    use super::*;
    fn features(device: &Device) -> Features {
        device.features()
    }
    fn limits(device: &Device) -> Limits {
        device.limits()
    }
    fn adapter_info(device: &Device) -> AdapterInfo {
        device.adapter_info()
    }
    fn destroy(device: &Device) {
        device.destroy()
    }
    fn create_buffer(device: &Device, desc: &BufferDescriptor<'_>) -> Buffer {
        device.create_buffer(desc)
    }
    fn platform_upscaler_limits(device: &Device) -> Option<PlatformUpscalerLimits> {
        device.platform_upscaler_limits()
    }
    fn create_platform_upscaler(
        device: &Device,
        desc: &PlatformUpscalerDescriptor,
    ) -> Option<PlatformUpscaler> {
        device.create_platform_upscaler(desc)
    }
    fn create_texture(device: &Device, desc: &TextureDescriptor<'_>) -> Texture {
        device.create_texture(desc)
    }
    fn create_sampler(device: &Device, desc: &SamplerDescriptor<'_>) -> Sampler {
        device.create_sampler(desc)
    }
    fn create_shader_module(device: &Device, desc: ShaderModuleDescriptor<'_>) -> ShaderModule {
        device.create_shader_module(desc)
    }
    fn create_bind_group_layout(
        device: &Device,
        desc: &BindGroupLayoutDescriptor<'_>,
    ) -> BindGroupLayout {
        device.create_bind_group_layout(desc)
    }
    fn create_bind_group(device: &Device, desc: &BindGroupDescriptor<'_>) -> BindGroup {
        device.create_bind_group(desc)
    }
    fn create_pipeline_layout(
        device: &Device,
        desc: &PipelineLayoutDescriptor<'_>,
    ) -> PipelineLayout {
        device.create_pipeline_layout(desc)
    }
    fn create_render_pipeline(
        device: &Device,
        desc: &RenderPipelineDescriptor<'_>,
    ) -> RenderPipeline {
        device.create_render_pipeline(desc)
    }
    fn create_compute_pipeline(
        device: &Device,
        desc: &ComputePipelineDescriptor<'_>,
    ) -> ComputePipeline {
        device.create_compute_pipeline(desc)
    }
    fn create_command_encoder(
        device: &Device,
        desc: &CommandEncoderDescriptor<'_>,
    ) -> CommandEncoder {
        device.create_command_encoder(desc)
    }
    fn create_query_set(device: &Device, desc: &QuerySetDescriptor<'_>) -> QuerySet {
        device.create_query_set(desc)
    }
    fn create_blas(
        device: &Device,
        desc: &CreateBlasDescriptor<'_>,
        sizes: BlasGeometrySizeDescriptors,
    ) -> Blas {
        device.create_blas(desc, sizes)
    }
    fn create_tlas(device: &Device, desc: &CreateTlasDescriptor<'_>) -> Tlas {
        device.create_tlas(desc)
    }
    fn poll(device: &Device, until: PollType) -> Result<PollStatus, PollError> {
        device.poll(until)
    }
    fn push_error_scope(device: &Device, filter: ErrorFilter) -> Option<Option<Error>> {
        gives(device.push_error_scope(filter).pop())
    }
    fn on_uncaptured_error(device: &Device, handler: std::sync::Arc<dyn UncapturedErrorHandler>) {
        device.on_uncaptured_error(handler)
    }
    fn get_internal_counters(device: &Device) -> InternalCounters {
        device.get_internal_counters()
    }
    fn set_device_lost_callback(device: &Device) {
        device.set_device_lost_callback(|_: DeviceLostReason, _: String| {})
    }
    /// Every backend but the browser's, whose errors are the browser's.
    #[cfg(not(bloom_webgpu))]
    fn report_validation_error(device: &Device, description: String) {
        device.report_validation_error(description)
    }
    /// Every backend but Direct3D 12's.
    #[cfg(not(bloom_d3d12))]
    fn same(device: &Device, other: &Device) -> bool {
        device.same(other)
    }
    /// Not through an external backend, which has its own `Validation` (`gpu/mod.rs`).
    #[cfg(not(bloom_external))]
    fn set_validation(device: &Device, validation: Validation) {
        device.set_validation(validation)
    }
    /// Not through an external backend, which has its own `CarriedErrorScopes` (`gpu/mod.rs`).
    #[cfg(not(bloom_external))]
    fn carry_error_scopes(device: &Device) -> u32 {
        device.carry_error_scopes().run(|| 0)
    }
}

mod queue {
    use super::*;
    fn submit(queue: &Queue, commands: CommandBuffer) -> SubmissionIndex {
        queue.submit([commands])
    }
    fn write_buffer(queue: &Queue, buffer: &Buffer, at: u64, data: &[u8]) {
        queue.write_buffer(buffer, at, data)
    }
    fn write_texture(
        queue: &Queue,
        to: TexelCopyTextureInfo<'_>,
        data: &[u8],
        layout: TexelCopyBufferLayout,
        size: Extent3d,
    ) {
        queue.write_texture(to, data, layout, size)
    }
    fn on_submitted_work_done(queue: &Queue) {
        queue.on_submitted_work_done(|| {})
    }
    fn get_timestamp_period(queue: &Queue) -> f32 {
        queue.get_timestamp_period()
    }
}

mod buffer {
    use super::*;
    fn size(buffer: &Buffer) -> u64 {
        buffer.size()
    }
    fn usage(buffer: &Buffer) -> BufferUsages {
        buffer.usage()
    }
    fn slice(buffer: &Buffer, range: Range<u64>) -> BufferSlice<'_> {
        buffer.slice(range)
    }
    fn as_entire_binding(buffer: &Buffer) -> BindingResource<'_> {
        buffer.as_entire_binding()
    }
    fn unmap(buffer: &Buffer) {
        buffer.unmap()
    }
    fn map_state(buffer: &Buffer) -> BufferMapState {
        buffer.map_state()
    }
    fn destroy(buffer: &Buffer) {
        buffer.destroy()
    }
}

mod buffer_slice {
    use super::*;
    fn map_async(slice: &BufferSlice<'_>, mode: MapMode) {
        slice.map_async(mode, |_: Result<(), BufferAsyncError>| {})
    }
    fn get_mapped_range(slice: &BufferSlice<'_>) -> usize {
        let mapped = slice.get_mapped_range();
        let bytes: &[u8] = &mapped;
        bytes.len()
    }
    fn get_mapped_range_mut(slice: &BufferSlice<'_>) -> usize {
        let mut mapped = slice.get_mapped_range_mut();
        let bytes: &mut [u8] = &mut mapped;
        bytes.len()
    }
}

mod texture {
    use super::*;
    fn destroy(texture: &Texture) {
        texture.destroy()
    }
    fn depth_or_array_layers(texture: &Texture) -> u32 {
        texture.depth_or_array_layers()
    }
    fn dimension(texture: &Texture) -> TextureDimension {
        texture.dimension()
    }
    fn sample_count(texture: &Texture) -> u32 {
        texture.sample_count()
    }
    fn create_view(texture: &Texture, desc: &TextureViewDescriptor<'_>) -> TextureView {
        texture.create_view(desc)
    }
    fn as_image_copy(texture: &Texture) -> TexelCopyTextureInfo<'_> {
        texture.as_image_copy()
    }
    fn size(texture: &Texture) -> Extent3d {
        texture.size()
    }
    fn width(texture: &Texture) -> u32 {
        texture.width()
    }
    fn height(texture: &Texture) -> u32 {
        texture.height()
    }
    fn mip_level_count(texture: &Texture) -> u32 {
        texture.mip_level_count()
    }
    fn format(texture: &Texture) -> TextureFormat {
        texture.format()
    }
    fn usage(texture: &Texture) -> TextureUsages {
        texture.usage()
    }
}

mod texture_view {
    use super::*;
    fn texture(view: &TextureView) -> &Texture {
        view.texture()
    }
}

mod compute_pipeline {
    use super::*;
    fn get_bind_group_layout(pipeline: &ComputePipeline, index: u32) -> BindGroupLayout {
        pipeline.get_bind_group_layout(index)
    }
}

mod command_encoder {
    use super::*;
    fn begin_render_occluded<'e>(
        encoder: &'e mut CommandEncoder,
        targets: &RenderTargets<'_>,
        queries: &QuerySet,
    ) -> RenderPass<'e> {
        encoder.begin_render_occluded(targets, queries)
    }
    fn platform_upscale(
        encoder: &mut CommandEncoder,
        upscaler: &mut PlatformUpscaler,
        inputs: &PlatformUpscaleInputs<'_>,
    ) {
        encoder.platform_upscale(upscaler, inputs)
    }
    fn begin_render<'e>(
        encoder: &'e mut CommandEncoder,
        targets: &RenderTargets<'_>,
    ) -> RenderPass<'e> {
        encoder.begin_render(targets)
    }
    fn begin_compute_pass<'e>(
        encoder: &'e mut CommandEncoder,
        desc: &ComputePassDescriptor<'_>,
    ) -> ComputePass<'e> {
        encoder.begin_compute_pass(desc)
    }
    fn clear_buffer(encoder: &mut CommandEncoder, buffer: &Buffer, at: u64, size: Option<u64>) {
        encoder.clear_buffer(buffer, at, size)
    }
    fn copy_buffer_to_buffer(
        encoder: &mut CommandEncoder,
        from: &Buffer,
        from_at: u64,
        to: &Buffer,
        to_at: u64,
        size: u64,
    ) {
        encoder.copy_buffer_to_buffer(from, from_at, to, to_at, size)
    }
    fn copy_buffer_to_texture(
        encoder: &mut CommandEncoder,
        from: TexelCopyBufferInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        encoder.copy_buffer_to_texture(from, to, size)
    }
    fn copy_texture_to_buffer(
        encoder: &mut CommandEncoder,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyBufferInfo<'_>,
        size: Extent3d,
    ) {
        encoder.copy_texture_to_buffer(from, to, size)
    }
    fn copy_texture_to_texture(
        encoder: &mut CommandEncoder,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        encoder.copy_texture_to_texture(from, to, size)
    }
    fn resolve_query_set(
        encoder: &mut CommandEncoder,
        set: &QuerySet,
        queries: Range<u32>,
        to: &Buffer,
        at: u64,
    ) {
        encoder.resolve_query_set(set, queries, to, at)
    }
    fn build_acceleration_structures<'a>(
        encoder: &mut CommandEncoder,
        meshes: Vec<BlasBuildEntry<'a>>,
        scene: &Tlas,
    ) {
        encoder.build_acceleration_structures(meshes, scene)
    }
    fn push_debug_group(encoder: &mut CommandEncoder, label: &str) {
        encoder.push_debug_group(label)
    }
    fn pop_debug_group(encoder: &mut CommandEncoder) {
        encoder.pop_debug_group()
    }
    fn finish(encoder: CommandEncoder) -> CommandBuffer {
        encoder.finish()
    }
}

mod render_pass {
    use super::*;
    fn set_pipeline(pass: &mut RenderPass<'_>, pipeline: &RenderPipeline) {
        pass.set_pipeline(pipeline)
    }
    fn set_bind_group(pass: &mut RenderPass<'_>, index: u32, group: &BindGroup, offsets: &[u32]) {
        pass.set_bind_group(index, Some(group), offsets)
    }
    fn set_vertex_buffer(pass: &mut RenderPass<'_>, slot: u32, part: BufferSlice<'_>) {
        pass.set_vertex_buffer(slot, part)
    }
    fn set_index_buffer(pass: &mut RenderPass<'_>, part: BufferSlice<'_>, format: IndexFormat) {
        pass.set_index_buffer(part, format)
    }
    fn set_viewport(
        pass: &mut RenderPass<'_>,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        near: f32,
        far: f32,
    ) {
        pass.set_viewport(x, y, w, h, near, far)
    }
    fn set_scissor_rect(pass: &mut RenderPass<'_>, x: u32, y: u32, w: u32, h: u32) {
        pass.set_scissor_rect(x, y, w, h)
    }
    fn begin_occlusion_query(pass: &mut RenderPass<'_>, index: u32) {
        pass.begin_occlusion_query(index)
    }
    fn end_occlusion_query(pass: &mut RenderPass<'_>) {
        pass.end_occlusion_query()
    }
    fn set_stencil_reference(pass: &mut RenderPass<'_>, reference: u32) {
        pass.set_stencil_reference(reference)
    }
    fn set_blend_constant(pass: &mut RenderPass<'_>, color: Color) {
        pass.set_blend_constant(color)
    }
    fn draw(pass: &mut RenderPass<'_>, vertices: Range<u32>, instances: Range<u32>) {
        pass.draw(vertices, instances)
    }
    fn draw_indexed(
        pass: &mut RenderPass<'_>,
        indices: Range<u32>,
        base: i32,
        instances: Range<u32>,
    ) {
        pass.draw_indexed(indices, base, instances)
    }
    fn draw_indirect(pass: &mut RenderPass<'_>, arguments: &Buffer, at: u64) {
        pass.draw_indirect(arguments, at)
    }
    fn draw_indexed_indirect(pass: &mut RenderPass<'_>, arguments: &Buffer, at: u64) {
        pass.draw_indexed_indirect(arguments, at)
    }
    fn multi_draw_indirect(pass: &mut RenderPass<'_>, arguments: &Buffer, at: u64, count: u32) {
        pass.multi_draw_indirect(arguments, at, count)
    }
    fn multi_draw_indexed_indirect(
        pass: &mut RenderPass<'_>,
        arguments: &Buffer,
        at: u64,
        count: u32,
    ) {
        pass.multi_draw_indexed_indirect(arguments, at, count)
    }
    fn multi_draw_indirect_count(
        pass: &mut RenderPass<'_>,
        arguments: &Buffer,
        at: u64,
        counter: &Buffer,
        counter_at: u64,
        max: u32,
    ) {
        pass.multi_draw_indirect_count(arguments, at, counter, counter_at, max)
    }
    fn multi_draw_indexed_indirect_count(
        pass: &mut RenderPass<'_>,
        arguments: &Buffer,
        at: u64,
        counter: &Buffer,
        counter_at: u64,
        max: u32,
    ) {
        pass.multi_draw_indexed_indirect_count(arguments, at, counter, counter_at, max)
    }
}

mod compute_pass {
    use super::*;
    fn set_pipeline(pass: &mut ComputePass<'_>, pipeline: &ComputePipeline) {
        pass.set_pipeline(pipeline)
    }
    fn set_bind_group(pass: &mut ComputePass<'_>, index: u32, group: &BindGroup, offsets: &[u32]) {
        pass.set_bind_group(index, Some(group), offsets)
    }
    fn dispatch_workgroups(pass: &mut ComputePass<'_>, x: u32, y: u32, z: u32) {
        pass.dispatch_workgroups(x, y, z)
    }
    fn dispatch_workgroups_indirect(pass: &mut ComputePass<'_>, arguments: &Buffer, at: u64) {
        pass.dispatch_workgroups_indirect(arguments, at)
    }
}

mod surface {
    use super::*;
    fn get_capabilities(surface: &Surface<'_>, adapter: &Adapter) -> SurfaceCapabilities {
        surface.get_capabilities(adapter)
    }
    fn get_default_config(
        surface: &Surface<'_>,
        adapter: &Adapter,
        width: u32,
        height: u32,
    ) -> Option<SurfaceConfiguration> {
        surface.get_default_config(adapter, width, height)
    }
    fn configure(surface: &Surface<'_>, device: &Device, config: &SurfaceConfiguration) {
        surface.configure(device, config)
    }
    fn get_current_texture(surface: &Surface<'_>) -> CurrentSurfaceTexture {
        surface.get_current_texture()
    }
}

mod surface_texture {
    use super::*;
    fn present(texture: SurfaceTexture) {
        texture.present()
    }
}

mod tlas {
    use super::*;
    fn set(tlas: &mut Tlas, index: usize, instance: Option<TlasInstance>) {
        tlas.set(index, instance)
    }
    fn is_set(tlas: &Tlas, index: usize) -> bool {
        tlas.is_set(index)
    }
}

mod tlas_instance {
    use super::*;
    fn new(blas: &Blas, transform: [f32; 12], custom_data: u32, mask: u8) -> TlasInstance {
        TlasInstance::new(blas, transform, custom_data, mask)
    }
}

mod query_set {
    use super::*;
    fn destroy(set: &QuerySet) {
        set.destroy()
    }
}

mod render_pipeline {
    use super::*;
    fn get_bind_group_layout(pipeline: &RenderPipeline, index: u32) -> BindGroupLayout {
        pipeline.get_bind_group_layout(index)
    }
}
