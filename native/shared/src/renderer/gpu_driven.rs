//! GPU-driven static opaque submission (#28).
//!
//! The compatibility renderer remains the oracle. This path is selected only
//! when the device exposes indirect first-instance and Tier-A global material
//! tables. Static cached meshes live in one geometry arena; a compute pass
//! writes one ordered indirect command per submitted draw and zeros
//! `instance_count` for culled draws. Keeping command slots ordered avoids the
//! alpha/cutout ordering changes caused by atomic append compaction.

use super::lazy_pipeline::{LazyComputePipeline, LazyRenderPipeline};
use super::{
    MeshDrawRef, Renderer, Uniforms3D, Vertex3D, DEPTH_FORMAT, HDR_FORMAT, MATERIAL_FORMAT,
    VELOCITY_FORMAT,
};
use crate::gpu;
use std::sync::OnceLock;

#[path = "geometry_arena.rs"]
mod geometry_arena;
use geometry_arena::GeometryArena;

pub const GPU_DRIVEN_FEATURES: gpu::Features = gpu::Features::INDIRECT_FIRST_INSTANCE;
pub(crate) const DRAW_FLAG_DOUBLE_SIDED: u32 = 1 << 0;
pub(crate) const DRAW_FLAG_VISIBILITY_ELIGIBLE: u32 = 1 << 1;
/// A cut-out material's draw: drawn after the others, with the leaf pipeline (`BLOOM_LEAF`).
pub(crate) const DRAW_FLAG_LEAF: u32 = 1 << 2;

/// `DRAW_FLAG_LEAF` for a cut-out material, else nothing.
pub(crate) fn leaf_flag(alpha_mode: crate::models::MaterialAlphaMode) -> u32 {
    if alpha_mode == crate::models::MaterialAlphaMode::Mask {
        DRAW_FLAG_LEAF
    } else {
        0
    }
}

pub(crate) const fn draw_flags(double_sided: bool, visibility_eligible: bool) -> u32 {
    (if double_sided {
        DRAW_FLAG_DOUBLE_SIDED
    } else {
        0
    }) | if visibility_eligible {
        DRAW_FLAG_VISIBILITY_ELIGIBLE
    } else {
        0
    }
}
/// Below this count, compute/indirect setup costs more than the CPU loop on
/// current Metal hardware. Keep small scenes on the lower-overhead oracle.
pub const GPU_DRIVEN_MIN_DRAWS: usize = 32;

/// Request only portable GPU-driven features the adapter actually exposes.
///
/// `MULTI_DRAW_INDIRECT_COUNT` is optional and is currently absent on Metal;
/// fixed-count multi-draw remains a one-call GPU submission there.
pub fn request_features_if_supported(supported: gpu::Features, required: &mut gpu::Features) {
    if supported.contains(gpu::Features::INDIRECT_FIRST_INSTANCE) {
        *required |= gpu::Features::INDIRECT_FIRST_INSTANCE;
    }
    if supported.contains(gpu::Features::MULTI_DRAW_INDIRECT_COUNT) {
        *required |= gpu::Features::MULTI_DRAW_INDIRECT_COUNT;
    }
    super::visibility_buffer::request_feature_if_supported(supported, required);
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct GeometrySlice {
    pub vertex_offset: u64,
    pub vertex_size: u64,
    pub index_offset: u64,
    pub index_size: u64,
    pub first_index: u32,
    pub base_vertex: i32,
}

pub enum MeshGeometry {
    /// A slice of the arena, in the arena's format (`arena_layout()`).
    Shared(GeometrySlice),
    Dedicated {
        vertex: gpu::Buffer,
        index: super::IndexBuffer,
        /// The format `vertex` holds.
        layout: super::VertexLayout,
    },
}

impl super::GpuMesh {
    /// The arena slice of a cached mesh the GPU-driven path can draw, `None` for one the per-mesh
    /// loops keep: skinned, blended, refractive, layered (their pipelines are not the batches'), or
    /// with buffers of its own. The one test for both sides: `prepare_gpu_driven_camera` submits by
    /// it and the loops skip by it (`Renderer::gpu_driven_draws`), so each mesh is drawn once.
    #[inline]
    pub(super) fn gpu_driven_slice(
        &self,
        skinned: bool,
        imported_refraction_enabled: bool,
    ) -> Option<&GeometrySlice> {
        let MeshGeometry::Shared(slice) = &self.geometry else {
            return None;
        };
        (!skinned
            && self.alpha_mode != crate::models::MaterialAlphaMode::Blend
            && !(imported_refraction_enabled && self.transmission.is_active())
            && !self.layered_pbr.is_active())
        .then_some(slice)
    }
}

impl Renderer {
    /// Whether this frame's GPU-driven batches draw the command's mesh, so a per-mesh loop skips it.
    #[inline]
    pub(super) fn gpu_driven_draws(
        &self,
        command: &super::CachedModelDraw,
        mesh: &super::GpuMesh,
    ) -> bool {
        self.gpu_driven.submitting()
            && mesh
                .gpu_driven_slice(command.skinned, self.imported_refraction_enabled)
                .is_some()
            && !(self.model_cost.left_out()).is_some_and(|models| models.has(command))
    }
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuDrawRecord {
    pub(crate) uniforms: Uniforms3D,
    pub(crate) bounds_min: [f32; 4],
    pub(crate) bounds_max: [f32; 4],
    /// x=index count, y=first index, z=bitcast base vertex, w=material ID.
    pub(crate) draw: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct CullParams {
    planes: [[f32; 4]; 6],
    meta: [u32; 4],
}

#[derive(Copy, Clone, Debug, Default)]
pub struct SubmissionStats {
    pub submitted: u32,
    pub compatibility: u32,
    pub indirect_calls: u32,
    pub frustum_visible_oracle: u32,
    pub frustum_culled_oracle: u32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum IndirectRoute {
    All,
    Compatibility,
}

pub struct GpuDrivenRenderer {
    arena: GeometryArena,
    enabled: bool,
    count_supported: bool,
    draw_capacity: usize,
    draw_buffer: gpu::Buffer,
    indirect_buffer: gpu::Buffer,
    compatibility_indirect_buffer: Option<gpu::Buffer>,
    cull_params: gpu::FrameBuffer<CullParams>,
    counter_buffer: gpu::Buffer,
    cull_layout: gpu::BindGroupLayout,
    cull_bind_group: gpu::BindGroup,
    draw_layout: gpu::BindGroupLayout,
    draw_bind_group: gpu::BindGroup,
    cull_pipeline: Option<LazyComputePipeline>,
    depth_pipeline: Option<LazyRenderPipeline>,
    main_pipeline: Option<[LazyRenderPipeline; 2]>,
    main_prepassed_pipeline: Option<[LazyRenderPipeline; 2]>,
    main_visibility_compat_pipeline: Option<[LazyRenderPipeline; 2]>,
    main_visibility_compat_prepassed_pipeline: Option<[LazyRenderPipeline; 2]>,
    /// Where the leaves begin in `draw_scratch` (`prepare` puts them last).
    leaf_start: usize,
    visibility: super::visibility_buffer::VisibilityBufferRuntime,
    /// Zero joints/weights for static draws (`vertex_formats.rs`).
    skin_zero: gpu::Buffer,
    pub(super) draw_scratch: Vec<GpuDrawRecord>,
    pub stats: SubmissionStats,
}

impl GpuDrivenRenderer {
    /// The pipelines a frame with GPU-driven draws uses, for `Renderer::prewarm_pipelines`.
    pub(crate) fn warm_handles(&self) -> Vec<super::lazy_pipeline::WarmHandle> {
        let main = [&self.main_pipeline, &self.main_prepassed_pipeline];
        main.into_iter()
            .flatten()
            .flatten()
            .chain(self.depth_pipeline.as_ref())
            .map(|p| p.warm_handle())
            .chain(self.cull_pipeline.as_ref().map(|p| p.warm_handle()))
            .collect()
    }
}

impl GpuDrivenRenderer {
    pub fn new(
        device: &gpu::Device,
        lighting_layout: &gpu::BindGroupLayout,
        joint_layout: &gpu::BindGroupLayout,
        global_material_layout: Option<&gpu::BindGroupLayout>,
        scene_source: &str,
        bucket_materials_fit: bool,
    ) -> Self {
        let forced_off = gpu_driven_forced_off();
        let feature_ready = device
            .features()
            .contains(gpu::Features::INDIRECT_FIRST_INSTANCE);
        let tier_ready = global_material_layout.is_some();
        let enabled =
            cfg!(not(target_arch = "wasm32")) && feature_ready && tier_ready && !forced_off;
        let count_supported = device
            .features()
            .contains(gpu::Features::MULTI_DRAW_INDIRECT_COUNT);
        let routed_visibility = super::visibility_buffer::requested_mode().shades()
            && enabled
            && super::visibility_buffer::shading_device_supported(device);
        let draw_capacity = 64;
        let draw_buffer = create_draw_buffer(device, draw_capacity);
        let indirect_buffer =
            create_indirect_buffer(device, draw_capacity, "gpu_driven_indirect_commands");
        let compatibility_indirect_buffer = routed_visibility.then(|| {
            create_indirect_buffer(
                device,
                draw_capacity,
                "gpu_driven_compatibility_indirect_commands",
            )
        });
        let cull_params = device.create_frame_buffer::<CullParams>("gpu_driven_cull_params");
        let counter_buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("gpu_driven_counters"),
            size: 16,
            usage: gpu::BufferUsages::STORAGE
                | indirect_usage(device)
                | gpu::BufferUsages::COPY_DST
                | gpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let cull_layout = create_cull_layout(device, routed_visibility);
        let cull_bind_group = create_cull_bind_group(
            device,
            &cull_layout,
            &draw_buffer,
            &indirect_buffer,
            compatibility_indirect_buffer.as_ref(),
            &cull_params,
            &counter_buffer,
        );
        let draw_layout = create_draw_layout(device);
        let draw_bind_group = create_draw_bind_group(device, &draw_layout, &draw_buffer);
        let (
            cull_pipeline,
            depth_pipeline,
            main_pipeline,
            main_prepassed_pipeline,
            main_visibility_compat_pipeline,
            main_visibility_compat_prepassed_pipeline,
        ) = if let Some(global_layout) = global_material_layout.filter(|_| enabled) {
            let cull_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("gpu_driven_cull_shader"),
                source: gpu::ShaderSource::Wgsl(cull_shader_source(routed_visibility)),
            });
            let cull_pipeline_layout =
                device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                    label: Some("gpu_driven_cull_pipeline_layout"),
                    bind_group_layouts: &[Some(&cull_layout)],
                    immediate_size: 0,
                });
            let cull_pipeline = LazyComputePipeline::new(
                device,
                &gpu::ComputePipelineDescriptor {
                    label: Some("gpu_driven_cull_pipeline"),
                    layout: Some(&cull_pipeline_layout),
                    module: &cull_shader,
                    entry_point: Some("cs_cull"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            );

            let shader_source = make_gpu_scene_shader(scene_source);
            let prepassed_source = strip_prepass_discard(&shader_source);
            let visibility_compat_source = routed_visibility.then(|| {
                super::visibility_shading::make_forward_compatibility_shader(&shader_source)
            });
            let visibility_compat_prepassed_source = visibility_compat_source
                .as_deref()
                .map(strip_prepass_discard);
            let visibility_depth_shader = routed_visibility.then(|| {
                device.create_shader_module(gpu::ShaderModuleDescriptor {
                    label: Some("gpu_driven_visibility_depth_shader"),
                    source: gpu::ShaderSource::Wgsl(
                        super::visibility_shading::make_visibility_depth_shader(&shader_source)
                            .into(),
                    ),
                })
            });
            let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("gpu_driven_scene_shader"),
                source: gpu::ShaderSource::Wgsl(shader_source.into()),
            });
            let prepassed_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("gpu_driven_scene_prepassed_shader"),
                source: gpu::ShaderSource::Wgsl(prepassed_source.into()),
            });
            let visibility_compat_shader = visibility_compat_source.as_deref().map(|source| {
                device.create_shader_module(gpu::ShaderModuleDescriptor {
                    label: Some("gpu_driven_visibility_compat_shader"),
                    source: gpu::ShaderSource::Wgsl(source.into()),
                })
            });
            let visibility_compat_prepassed_shader =
                visibility_compat_prepassed_source.as_deref().map(|source| {
                    device.create_shader_module(gpu::ShaderModuleDescriptor {
                        label: Some("gpu_driven_visibility_compat_prepassed_shader"),
                        source: gpu::ShaderSource::Wgsl(source.into()),
                    })
                });
            let render_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("gpu_driven_scene_pipeline_layout"),
                bind_group_layouts: &[
                    Some(&draw_layout),
                    Some(lighting_layout),
                    Some(global_layout),
                    Some(joint_layout),
                ],
                immediate_size: 0,
            });
            let visibility_compat_pipeline = visibility_compat_shader
                .as_ref()
                .map(|fragment| main_pipelines(device, &render_layout, &shader, fragment, false));
            let visibility_compat_prepassed_pipeline = visibility_compat_prepassed_shader
                .as_ref()
                .map(|fragment| main_pipelines(device, &render_layout, &shader, fragment, true));
            (
                Some(cull_pipeline),
                Some(create_depth_pipeline(
                    device,
                    &render_layout,
                    visibility_depth_shader.as_ref().unwrap_or(&shader),
                    routed_visibility,
                )),
                Some(main_pipelines(
                    device,
                    &render_layout,
                    &shader,
                    &shader,
                    false,
                )),
                Some(main_pipelines(
                    device,
                    &render_layout,
                    &shader,
                    &prepassed_shader,
                    true,
                )),
                visibility_compat_pipeline,
                visibility_compat_prepassed_pipeline,
            )
        } else {
            (None, None, None, None, None, None)
        };

        let visibility_source = (super::visibility_buffer::requested_mode().requested() && enabled)
            .then(|| make_gpu_scene_shader(scene_source));
        let visibility = super::visibility_buffer::VisibilityBufferRuntime::new(
            device,
            enabled,
            &draw_layout,
            lighting_layout,
            global_material_layout,
            joint_layout,
            visibility_source.as_deref(),
            bucket_materials_fit,
        );

        let renderer = Self {
            arena: GeometryArena::new(device),
            skin_zero: super::vertex_formats::create_skin_zero_buffer(device),
            enabled,
            count_supported,
            draw_capacity,
            draw_buffer,
            indirect_buffer,
            compatibility_indirect_buffer,
            cull_params,
            counter_buffer,
            cull_layout,
            cull_bind_group,
            draw_layout,
            draw_bind_group,
            cull_pipeline,
            depth_pipeline,
            main_pipeline,
            main_prepassed_pipeline,
            main_visibility_compat_pipeline,
            main_visibility_compat_prepassed_pipeline,
            leaf_start: 0,
            visibility,
            draw_scratch: Vec::with_capacity(draw_capacity),
            stats: SubmissionStats::default(),
        };
        log::info!(
            "bloom: gpu-driven submission enabled={} indirect_count={} tier_a={} first_instance={}",
            renderer.enabled,
            renderer.count_supported,
            tier_ready,
            feature_ready,
        );
        renderer
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn submitting(&self) -> bool {
        self.enabled && !self.draw_scratch.is_empty()
    }

    pub(crate) fn visibility_routing_enabled(&self) -> bool {
        self.compatibility_indirect_buffer.is_some()
    }

    #[cfg(feature = "models3d")]
    pub(super) fn draw_layout(&self) -> &gpu::BindGroupLayout {
        &self.draw_layout
    }

    #[cfg(feature = "models3d")]
    pub(super) fn draw_bind_group(&self) -> &gpu::BindGroup {
        &self.draw_bind_group
    }

    pub(super) fn shared_geometry(&self) -> (&gpu::Buffer, &gpu::Buffer) {
        (&self.arena.vertex, &*self.arena.index)
    }

    /// The format of every vertex in the shared arena.
    pub(crate) fn arena_layout(&self) -> super::VertexLayout {
        self.arena.layout
    }

    /// The shared zero joints/weights that static draws bind.
    pub(crate) fn skin_zero(&self) -> &gpu::Buffer {
        &self.skin_zero
    }

    pub fn upload_static(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        vertices: &[Vertex3D],
        indices: &[u32],
    ) -> Option<GeometrySlice> {
        self.arena.upload(device, queue, vertices, indices)
    }

    /// Static geometry for a cached model draw: a slice of the shared arena,
    /// or buffers of its own when the arena refuses it (full, or values it can't pack).
    pub fn upload_static_or_dedicated(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        vertices: &[Vertex3D],
        indices: &[u32],
    ) -> MeshGeometry {
        use crate::gpu::util::DeviceExt;
        match self.arena.upload(device, queue, vertices, indices) {
            Some(slice) => MeshGeometry::Shared(slice),
            None => {
                let layout = super::VertexLayout::for_vertices(vertices);
                MeshGeometry::Dedicated {
                    layout,
                    vertex: device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                        label: Some("cached_static_model_vb"),
                        contents: &layout.encode(vertices),
                        usage: gpu::BufferUsages::VERTEX,
                    }),
                    index: super::IndexBuffer::new(
                        device,
                        "cached_static_model_ib",
                        indices,
                        gpu::BufferUsages::INDEX,
                    ),
                }
            }
        }
    }

    pub fn retire_shared(
        &mut self,
        queue: &gpu::Queue,
        slices: impl IntoIterator<Item = GeometrySlice>,
    ) {
        self.arena.retire_many(queue, slices);
    }

    pub(super) fn mesh_draw<'a>(
        &'a self,
        geometry: &'a MeshGeometry,
        index_count: u32,
    ) -> MeshDrawRef<'a> {
        match geometry {
            MeshGeometry::Shared(slice) => MeshDrawRef {
                vertex: &self.arena.vertex,
                index: &self.arena.index,
                first_index: slice.first_index,
                index_count,
                base_vertex: slice.base_vertex,
                layout: self.arena.layout,
            },
            MeshGeometry::Dedicated {
                vertex,
                index,
                layout,
            } => MeshDrawRef {
                vertex,
                index,
                first_index: 0,
                index_count,
                base_vertex: 0,
                layout: *layout,
            },
        }
    }

    /// Mesh-local binding window for passes that pair the shared primary
    /// arena with a per-mesh sidecar stream. The index values remain
    /// primitive-local, so slicing both arena buffers lets every vertex stream
    /// use base vertex zero.
    pub(super) fn mesh_draw_localized<'a>(
        &'a self,
        geometry: &'a MeshGeometry,
        index_count: u32,
    ) -> (MeshDrawRef<'a>, u64, u64) {
        match geometry {
            MeshGeometry::Shared(slice) => (
                MeshDrawRef {
                    vertex: &self.arena.vertex,
                    index: &self.arena.index,
                    first_index: 0,
                    index_count,
                    base_vertex: 0,
                    layout: self.arena.layout,
                },
                slice.vertex_offset,
                slice.index_offset,
            ),
            MeshGeometry::Dedicated {
                vertex,
                index,
                layout,
            } => (
                MeshDrawRef {
                    vertex,
                    index,
                    first_index: 0,
                    index_count,
                    base_vertex: 0,
                    layout: *layout,
                },
                0,
                0,
            ),
        }
    }

    pub fn prepare(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        planes: [[f32; 4]; 6],
        compatibility_count: u32,
        frustum_visible_oracle: u32,
        frustum_culled_oracle: u32,
    ) {
        self.visibility.begin_frame();
        self.stats = SubmissionStats {
            submitted: self.draw_scratch.len() as u32,
            compatibility: compatibility_count,
            indirect_calls: u32::from(!self.draw_scratch.is_empty()),
            frustum_visible_oracle,
            frustum_culled_oracle,
        };
        draw_stats_log(&self.stats);
        if !self.enabled || self.draw_scratch.is_empty() {
            return;
        }
        self.ensure_draw_capacity(device, self.draw_scratch.len());
        // The leaves last (a stable sort keeps each part's order, which the commands follow), so
        // `draw_main` draws them apart with the pipeline that carries the leaf terms.
        let leaf = |draw: &GpuDrawRecord| bitcast_draw_flags(draw.bounds_min[3]) & DRAW_FLAG_LEAF;
        self.draw_scratch.sort_by_key(leaf);
        self.leaf_start = self.draw_scratch.partition_point(|draw| leaf(draw) == 0);
        queue.write_buffer(
            &self.draw_buffer,
            0,
            bytemuck::cast_slice(&self.draw_scratch),
        );
        let params = CullParams {
            planes,
            meta: [self.draw_scratch.len() as u32, 0, 0, 0],
        };
        self.cull_params.write(queue, &params);
        // x is the ordered command count consumed by the count API; y/z are
        // visible/culled telemetry atomics written by compute.
        queue.write_buffer(
            &self.counter_buffer,
            0,
            bytemuck::cast_slice(&[self.draw_scratch.len() as u32, 0u32, 0, 0]),
        );
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("gpu_driven_frustum_cull"),
            timestamp_writes: None,
        });
        pass.set_pipeline(
            self.cull_pipeline
                .as_ref()
                .expect("enabled gpu-driven path owns cull pipeline"),
        );
        pass.set_bind_group(0, &self.cull_bind_group, &[]);
        pass.dispatch_workgroups((self.draw_scratch.len() as u32).div_ceil(64), 1, 1);
    }

    pub fn report_json(&self) -> String {
        let classified = self.stats.frustum_visible_oracle + self.stats.frustum_culled_oracle;
        let culled_ratio = if classified == 0 {
            0.0
        } else {
            self.stats.frustum_culled_oracle as f64 / classified as f64
        };
        let routed_streams = self.compatibility_indirect_buffer.is_some();
        let routed_indirect_bytes = if routed_streams {
            (self.draw_capacity * std::mem::size_of::<gpu::util::DrawIndexedIndirectArgs>()) as u64
        } else {
            0
        };
        format!(
            concat!(
                "{{\"enabled\":{},\"indirect_count_supported\":{},",
                "\"submitted\":{},\"compatibility\":{},\"indirect_calls\":{},",
                "\"frustum_visible_oracle\":{},\"frustum_culled_oracle\":{},",
                "\"frustum_culled_ratio\":{:.6},",
                "\"visibility_routed_indirect_streams\":{},",
                "\"visibility_routed_indirect_bytes\":{},",
                "\"classification_source\":\"retained-scene conservative CPU oracle\",",
                "\"visibility_buffer_contract\":{},",
                "\"visibility_buffer_runtime\":{}}}"
            ),
            self.enabled,
            self.count_supported,
            self.stats.submitted,
            self.stats.compatibility,
            self.stats.indirect_calls,
            self.stats.frustum_visible_oracle,
            self.stats.frustum_culled_oracle,
            culled_ratio,
            routed_streams,
            routed_indirect_bytes,
            super::visibility_buffer::contract_json(),
            self.visibility.report_json(),
        )
    }

    pub fn draw_depth<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        lighting: &'a gpu::BindGroup,
        global_materials: &'a gpu::BindGroup,
        joints: &'a gpu::BindGroup,
    ) -> bool {
        let Some(pipeline) = self.depth_pipeline.as_ref() else {
            return false;
        };
        if self.draw_scratch.is_empty() {
            return false;
        }
        pass.set_pipeline(pipeline);
        let all = 0..self.draw_scratch.len();
        self.bind_and_draw(
            pass,
            lighting,
            global_materials,
            joints,
            IndirectRoute::All,
            all,
            true,
        );
        self.visibility.shading_requested()
    }

    pub fn draw_main<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        lighting: &'a gpu::BindGroup,
        global_materials: &'a gpu::BindGroup,
        joints: &'a gpu::BindGroup,
        prepassed: bool,
    ) {
        // Ordinary draws are split between the visibility target and forward
        // only where routing is on (not in virtual-only shade mode).
        let routed = self.visibility.shading_active() && self.visibility_routing_enabled();
        let pipeline = match (prepassed, routed) {
            (true, true) => self.main_visibility_compat_prepassed_pipeline.as_ref(),
            (false, true) => self.main_visibility_compat_pipeline.as_ref(),
            (true, false) => self.main_prepassed_pipeline.as_ref(),
            (false, false) => self.main_pipeline.as_ref(),
        };
        let Some([plain, leaf]) = pipeline else {
            return;
        };
        if self.draw_scratch.is_empty() {
            return;
        }
        let route = if routed {
            IndirectRoute::Compatibility
        } else {
            IndirectRoute::All
        };
        // The draws without a cut-out material, then the leaves (`prepare` sorted them so): only
        // the leaves' pipeline carries the leaf terms, which cost the others a fifth of the pass.
        let all = self.draw_scratch.len();
        let split = self.leaf_start.min(all);
        for (pipeline, range) in [(plain, 0..split), (leaf, split..all)] {
            if range.is_empty() {
                continue;
            }
            pass.set_pipeline(pipeline);
            let whole = range.len() == all;
            self.bind_and_draw(
                pass,
                lighting,
                global_materials,
                joints,
                route,
                range,
                whole,
            );
        }
    }

    pub(crate) fn visibility_diagnostic_enabled(&self) -> bool {
        self.visibility.enabled()
    }

    #[cfg(feature = "models3d")]
    pub(crate) const fn visibility_shading_requested(&self) -> bool {
        self.visibility.shading_requested()
    }

    fn update_visibility_draw_counts(&mut self) -> u32 {
        // Virtual-only shade mode routes no ordinary draw to the target.
        if self.visibility.virtual_only() {
            let forward = self
                .stats
                .compatibility
                .saturating_add(self.draw_scratch.len() as u32);
            self.visibility.set_draw_counts(0, forward);
            return 0;
        }
        let eligible = self
            .draw_scratch
            .iter()
            .filter(|draw| {
                bitcast_draw_flags(draw.bounds_min[3]) & DRAW_FLAG_VISIBILITY_ELIGIBLE != 0
            })
            .count() as u32;
        let compatibility = self
            .stats
            .compatibility
            .saturating_add(self.draw_scratch.len() as u32 - eligible);
        self.visibility.set_draw_counts(eligible, compatibility);
        eligible
    }

    #[cfg(feature = "models3d")]
    pub(crate) fn prepare_visibility_shading(
        &mut self,
        device: &gpu::Device,
        extent: (u32, u32),
        force_target: bool,
    ) -> super::visibility_buffer::ResourceCreations {
        if !self.visibility.shading_requested() {
            return super::visibility_buffer::ResourceCreations::default();
        }
        let eligible = self.update_visibility_draw_counts();
        if eligible == 0 && !force_target {
            return super::visibility_buffer::ResourceCreations::default();
        }
        self.visibility.ensure_resources(
            device,
            extent,
            &self.arena.vertex,
            self.arena.vertex_end,
            &self.arena.index,
            &self.draw_buffer,
            self.draw_capacity,
            self.arena.generation,
        )
    }

    #[cfg(not(feature = "models3d"))]
    pub(crate) fn prepare_visibility_shading(
        &mut self,
        device: &gpu::Device,
        extent: (u32, u32),
    ) -> super::visibility_buffer::ResourceCreations {
        if !self.visibility.shading_requested() || self.draw_scratch.is_empty() {
            return super::visibility_buffer::ResourceCreations::default();
        }
        if self.update_visibility_draw_counts() == 0 {
            return super::visibility_buffer::ResourceCreations::default();
        }
        self.visibility.ensure_resources(
            device,
            extent,
            &self.arena.vertex,
            self.arena.vertex_end,
            &self.arena.index,
            &self.draw_buffer,
            self.draw_capacity,
            self.arena.generation,
        )
    }

    pub(crate) fn visibility_raster_attachment(&self) -> Option<gpu::ColorTarget<'_>> {
        // Without a primitive index the prepass pipelines write no IDs: the
        // virtual raster gets its own pass (`virtual_visibility_attachment`).
        (self.visibility.shading_requested() && !self.visibility.virtual_only())
            .then(|| self.visibility.raster_attachment())
            .flatten()
    }

    /// The visibility target for virtual geometry's own raster pass, in shade
    /// mode without a primitive index.
    #[cfg(feature = "models3d")]
    pub(crate) fn virtual_visibility_attachment(&self) -> Option<gpu::ColorTarget<'_>> {
        self.visibility
            .virtual_only()
            .then(|| self.visibility.raster_attachment())
            .flatten()
    }

    /// Shade mode for virtual geometry alone: no primitive index here.
    pub(crate) const fn visibility_virtual_only(&self) -> bool {
        self.visibility.virtual_only()
    }

    #[cfg(feature = "models3d")]
    pub(crate) fn visibility_texture(&self) -> Option<&gpu::Texture> {
        self.visibility.visibility_texture()
    }

    pub(crate) fn finish_visibility_raster_inline(&mut self, recorded: bool) {
        if recorded {
            self.visibility.mark_raster_recorded();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_visibility_diagnostic(
        &mut self,
        device: &gpu::Device,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
        depth_view: &gpu::TextureView,
        lighting: &gpu::BindGroup,
        global_materials: &gpu::BindGroup,
        joints: &gpu::BindGroup,
        extent: (u32, u32),
    ) -> super::visibility_buffer::ResourceCreations {
        if !self.visibility.enabled() {
            return super::visibility_buffer::ResourceCreations::default();
        }
        if self.visibility.shading_requested() {
            return super::visibility_buffer::ResourceCreations::default();
        }
        if self.draw_scratch.is_empty() {
            self.visibility.set_draw_counts(0, self.stats.compatibility);
            return super::visibility_buffer::ResourceCreations::default();
        }
        let eligible = self.update_visibility_draw_counts();
        if eligible == 0 {
            return super::visibility_buffer::ResourceCreations::default();
        }
        let creations = self.visibility.ensure_resources(
            device,
            extent,
            &self.arena.vertex,
            self.arena.vertex_end,
            &self.arena.index,
            &self.draw_buffer,
            self.draw_capacity,
            self.arena.generation,
        );
        profiler.begin("visibility_raster_pass");
        {
            let timestamps = profiler.pass_timestamp_writes("visibility_raster_pass");
            self.visibility.record_raster(
                encoder,
                depth_view,
                &self.draw_bind_group,
                lighting,
                global_materials,
                joints,
                &self.arena.vertex,
                &self.arena.index,
                &self.indirect_buffer,
                &self.counter_buffer,
                self.draw_scratch.len() as u32,
                self.count_supported,
                timestamps,
            );
        }
        profiler.end("visibility_raster_pass");
        if self.visibility.reconstruction_enabled() {
            profiler.begin("visibility_reconstruct_pass");
            {
                let timestamps =
                    profiler.compute_pass_timestamp_writes("visibility_reconstruct_pass");
                self.visibility.record_reconstruct(encoder, timestamps);
            }
            profiler.end("visibility_reconstruct_pass");
        }
        creations
    }

    pub(crate) fn draw_visibility_shading<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        lighting: &'a gpu::BindGroup,
        global_materials: &'a gpu::BindGroup,
        joints: &'a gpu::BindGroup,
    ) {
        self.visibility.draw_shading(
            pass,
            &self.draw_bind_group,
            lighting,
            global_materials,
            joints,
        );
    }

    pub(crate) fn record_visibility_debug_overlay(
        &self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
        hdr_view: &gpu::TextureView,
    ) {
        if !self.visibility.debug_overlay_enabled() {
            return;
        }
        profiler.begin("visibility_debug_overlay");
        {
            let timestamps = profiler.pass_timestamp_writes("visibility_debug_overlay");
            self.visibility
                .record_debug_overlay(encoder, hdr_view, timestamps);
        }
        profiler.end("visibility_debug_overlay");
    }

    fn bind_and_draw<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        lighting: &'a gpu::BindGroup,
        global_materials: &'a gpu::BindGroup,
        joints: &'a gpu::BindGroup,
        route: IndirectRoute,
        range: std::ops::Range<usize>,
        whole: bool,
    ) {
        pass.set_bind_group(0, &self.draw_bind_group, &[]);
        pass.set_bind_group(1, lighting, &[]);
        pass.set_bind_group(2, global_materials, &[]);
        pass.set_bind_group(3, joints, &[]);
        pass.set_vertex_buffer(0, self.arena.vertex.slice(..));
        super::bind_skin_zero(pass, self.arena.layout, 1, &self.skin_zero);
        pass.set_index_buffer(self.arena.index.slice(..), self.arena.index.format());
        let indirect = match route {
            IndirectRoute::All => &self.indirect_buffer,
            IndirectRoute::Compatibility => self
                .compatibility_indirect_buffer
                .as_ref()
                .expect("active visibility shading owns a compatibility command stream"),
        };
        let count = range.len() as u32;
        if self.count_supported && whole {
            pass.multi_draw_indexed_indirect_count(indirect, 0, &self.counter_buffer, 0, count);
        } else {
            // (a part of the ordered commands: its own offset and count)
            let at =
                (range.start * std::mem::size_of::<gpu::util::DrawIndexedIndirectArgs>()) as u64;
            pass.multi_draw_indexed_indirect(indirect, at, count);
        }
    }

    fn ensure_draw_capacity(&mut self, device: &gpu::Device, required: usize) {
        if required <= self.draw_capacity {
            return;
        }
        self.draw_capacity = required.next_power_of_two();
        self.draw_buffer = create_draw_buffer(device, self.draw_capacity);
        self.indirect_buffer =
            create_indirect_buffer(device, self.draw_capacity, "gpu_driven_indirect_commands");
        if self.compatibility_indirect_buffer.is_some() {
            self.compatibility_indirect_buffer = Some(create_indirect_buffer(
                device,
                self.draw_capacity,
                "gpu_driven_compatibility_indirect_commands",
            ));
        }
        self.cull_bind_group = create_cull_bind_group(
            device,
            &self.cull_layout,
            &self.draw_buffer,
            &self.indirect_buffer,
            self.compatibility_indirect_buffer.as_ref(),
            &self.cull_params,
            &self.counter_buffer,
        );
        self.draw_bind_group = create_draw_bind_group(device, &self.draw_layout, &self.draw_buffer);
        self.draw_scratch.reserve(
            self.draw_capacity
                .saturating_sub(self.draw_scratch.capacity()),
        );
    }
}

fn bitcast_draw_flags(value: f32) -> u32 {
    value.to_bits()
}

impl Renderer {
    /// Prepare retained scene resources through both the compatibility and
    /// GPU-driven paths. Keeping this borrow split inside Renderer lets the
    /// scene use the shared geometry arena without exposing device internals.
    pub fn prepare_scene_graph(
        &mut self,
        scene: &mut crate::scene::SceneGraph,
        use_occlusion: bool,
    ) {
        if self.temporal_camera_cut_active {
            scene.reset_motion_history();
        }
        self.sync_ray_scene(scene);
        let vp = self.current_vp_matrix;
        let prev_vp = self.velocity_ref_vp;
        let occlusion = use_occlusion.then_some(&self.occlusion);
        let started = crate::Instant::now();
        scene.prepare_with_refraction(
            &self.device,
            &self.queue,
            &vp,
            &prev_vp,
            &self.uniform_3d_layout,
            occlusion,
            &mut self.gpu_driven,
            self.imported_refraction_enabled,
        );
        let nodes_done = crate::Instant::now();
        scene.prepare_materials(self);
        use std::sync::atomic::Ordering::Relaxed;
        crate::scene::PREPARE_DETAIL[3]
            .fetch_add((nodes_done - started).as_micros() as u64, Relaxed);
        crate::scene::PREPARE_DETAIL[4].fetch_add(nodes_done.elapsed().as_micros() as u64, Relaxed);
    }

    pub(crate) fn gpu_driven_enabled(&self) -> bool {
        self.gpu_driven.enabled()
    }

    pub(crate) fn allocate_scene_gpu_material(
        &mut self,
        material: &crate::scene::PbrMaterial,
    ) -> super::material_indirection::MaterialId {
        let texture_id = |index: u32| {
            self.global_texture_ids
                .get(index as usize)
                .copied()
                .unwrap_or(super::material_indirection::TextureId::FALLBACK)
        };
        let mut record = super::material_indirection::GpuMaterialRecord::default();
        // Per-node colour/opacity stay in Uniforms3D.model_tint, matching the
        // compatibility scene shader. The global record carries only factors
        // that were previously held by SceneMaterialUniforms.
        record.metal_rough = [
            material.metalness,
            material.roughness,
            if material.specular_glossiness_factor.is_some() {
                2.0
            } else {
                (material.metallic_roughness_texture_idx != 0) as u8 as f32
            },
            material
                .alpha_mode
                .shader_alpha_value(material.alpha_cutoff),
        ];
        record.emissive = [
            material.emissive[0],
            material.emissive[1],
            material.emissive[2],
            if material.alpha_coverage_mips {
                1.0
            } else {
                0.0
            },
        ];
        record.spec_gloss = material.specular_glossiness_factor.unwrap_or([1.0; 4]);
        record.texture_ids_0 = [
            texture_id(material.texture_idx).raw(),
            texture_id(material.normal_texture_idx).raw(),
            texture_id(material.metallic_roughness_texture_idx).raw(),
            texture_id(material.emissive_texture_idx).raw(),
        ];
        record.texture_ids_1[0] = texture_id(material.occlusion_texture_idx).raw();
        record.sampler_ids_0 = [self.global_linear_sampler_id.raw(); 4];
        record.sampler_ids_1[0] = self.global_linear_sampler_id.raw();
        for (slot, transform) in material.texture_transforms.iter().enumerate() {
            record.uv_transforms[slot * 2] = transform.row_0;
            record.uv_transforms[slot * 2 + 1] = transform.row_1;
        }
        record.uv_transforms[2][3] = material.normal_scale[0];
        record.uv_transforms[3][3] = material.normal_scale[1];
        record.uv_transforms[8][3] = material.occlusion_strength;
        let leaf = crate::models::MaterialTextureParams::leaf_lanes(material.leaf_through);
        (
            record.uv_transforms[4][3],
            record.uv_transforms[5][3],
            record.uv_transforms[6][3],
        ) = (leaf[0], leaf[1], leaf[2]);
        self.material_system
            .indirection
            .allocate_material(&self.device, record)
    }

    pub(crate) fn retire_scene_gpu_materials(
        &mut self,
        ids: impl IntoIterator<Item = super::material_indirection::MaterialId>,
    ) {
        self.material_system
            .indirection
            .retire_materials(&self.queue, ids);
    }
}

/// `BLOOM_DRAW_STATS=1`: one line every 120 frames with how many retained draws went GPU-driven and how many
/// took the compatibility path, to see where a scene's draw-call cost comes from.
fn draw_stats_log(stats: &SubmissionStats) {
    static ON: OnceLock<bool> = OnceLock::new();
    static FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if !*ON.get_or_init(|| std::env::var("BLOOM_DRAW_STATS").is_ok_and(|v| v != "0")) {
        return;
    }
    let f = FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if f % 120 == 0 {
        println!(
            "bloom draws: gpu-driven records {} (indirect calls {}), compatibility {}, frustum visible {} culled {}",
            stats.submitted, stats.indirect_calls, stats.compatibility, stats.frustum_visible_oracle, stats.frustum_culled_oracle
        );
    }
}

fn gpu_driven_forced_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let explicitly_disabled = std::env::var("BLOOM_GPU_DRIVEN")
            .map(|value| {
                matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "0" | "off" | "false" | "disabled"
                )
            })
            .unwrap_or(false);
        explicitly_disabled
            || !super::capabilities::RendererCapabilities::forced_path_allowed(
                super::capabilities::RendererCapabilityTier::HighEnd,
            )
    })
}

fn create_draw_buffer(device: &gpu::Device, capacity: usize) -> gpu::Buffer {
    device.create_buffer(&gpu::BufferDescriptor {
        label: Some("gpu_driven_draw_records"),
        size: (capacity * std::mem::size_of::<GpuDrawRecord>()) as u64,
        usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_indirect_buffer(
    device: &gpu::Device,
    capacity: usize,
    label: &'static str,
) -> gpu::Buffer {
    device.create_buffer(&gpu::BufferDescriptor {
        label: Some(label),
        size: (capacity * std::mem::size_of::<gpu::util::DrawIndexedIndirectArgs>()) as u64,
        usage: gpu::BufferUsages::STORAGE | indirect_usage(device),
        mapped_at_creation: false,
    })
}

/// `INDIRECT` when the device can execute indirect draws, empty otherwise.
///
/// wgpu rejects (and by default panics on) an `INDIRECT` buffer on devices
/// without `DownlevelFlags::INDIRECT_EXECUTION`, e.g. the A8 Apple TV HD
/// (Metal tvOS GPU family 1) and the iOS/tvOS simulators. Those devices never
/// enable the GPU-driven path (it needs `INDIRECT_FIRST_INSTANCE`, which Metal
/// reports for the same GPU families), so the buffers are only ever bound as
/// storage there.
fn indirect_usage(device: &gpu::Device) -> gpu::BufferUsages {
    if device
        .features()
        .contains(gpu::Features::INDIRECT_FIRST_INSTANCE)
    {
        gpu::BufferUsages::INDIRECT
    } else {
        gpu::BufferUsages::empty()
    }
}

fn create_cull_layout(device: &gpu::Device, routed_visibility: bool) -> gpu::BindGroupLayout {
    let storage = |binding, read_only, visibility| gpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let mut entries = vec![
        storage(
            0,
            true,
            gpu::ShaderStages::VERTEX | gpu::ShaderStages::COMPUTE,
        ),
        storage(1, false, gpu::ShaderStages::COMPUTE),
        gpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: gpu::ShaderStages::COMPUTE,
            ty: gpu::BindingType::Buffer {
                ty: gpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        storage(3, false, gpu::ShaderStages::COMPUTE),
    ];
    if routed_visibility {
        entries.push(storage(4, false, gpu::ShaderStages::COMPUTE));
    }
    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("gpu_driven_cull_layout"),
        entries: &entries,
    })
}

fn create_draw_layout(device: &gpu::Device) -> gpu::BindGroupLayout {
    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("gpu_driven_draw_layout"),
        entries: &[gpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: gpu::ShaderStages::VERTEX,
            ty: gpu::BindingType::Buffer {
                ty: gpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    })
}

fn create_draw_bind_group(
    device: &gpu::Device,
    layout: &gpu::BindGroupLayout,
    draws: &gpu::Buffer,
) -> gpu::BindGroup {
    device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("gpu_driven_draw_bind_group"),
        layout,
        entries: &[gpu::BindGroupEntry {
            binding: 0,
            resource: draws.as_entire_binding(),
        }],
    })
}

fn create_cull_bind_group(
    device: &gpu::Device,
    layout: &gpu::BindGroupLayout,
    draws: &gpu::Buffer,
    indirect: &gpu::Buffer,
    compatibility_indirect: Option<&gpu::Buffer>,
    params: &gpu::FrameBuffer<CullParams>,
    counters: &gpu::Buffer,
) -> gpu::BindGroup {
    let mut entries = vec![
        gpu::BindGroupEntry {
            binding: 0,
            resource: draws.as_entire_binding(),
        },
        gpu::BindGroupEntry {
            binding: 1,
            resource: indirect.as_entire_binding(),
        },
        gpu::BindGroupEntry {
            binding: 2,
            resource: params.as_entire_binding(),
        },
        gpu::BindGroupEntry {
            binding: 3,
            resource: counters.as_entire_binding(),
        },
    ];
    if let Some(compatibility) = compatibility_indirect {
        entries.push(gpu::BindGroupEntry {
            binding: 4,
            resource: compatibility.as_entire_binding(),
        });
    }
    device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("gpu_driven_cull_bind_group"),
        layout,
        entries: &entries,
    })
}

/// The vertex streams of a pipeline drawing the arena: its format, plus the
/// zero joints/weights at slot 1 when that is the static one.
pub(super) fn arena_buffers() -> Vec<gpu::VertexBufferLayout<'static>> {
    super::vertex_formats::layout_buffers(super::VertexLayout::arena(), &[Vertex3D::desc()])
}

fn create_depth_pipeline(
    device: &gpu::Device,
    layout: &gpu::PipelineLayout,
    shader: &gpu::ShaderModule,
    visibility_target: bool,
) -> LazyRenderPipeline {
    let targets = [visibility_target.then_some(gpu::ColorTargetState {
        format: super::visibility_buffer::VISIBILITY_FORMAT,
        blend: None,
        // Shade mode's specialized depth fragment writes packed IDs while
        // priming depth; the ordinary path has no color target at all.
        write_mask: gpu::ColorWrites::ALL,
    })];
    LazyRenderPipeline::new(
        device,
        &gpu::RenderPipelineDescriptor {
            label: Some("gpu_driven_depth_pipeline"),
            layout: Some(layout),
            vertex: gpu::VertexState {
                module: shader,
                entry_point: Some("vs_main_scene"),
                buffers: &arena_buffers(),
                compilation_options: Default::default(),
            },
            fragment: Some(gpu::FragmentState {
                module: shader,
                entry_point: Some("fs_depth_prepass"),
                // Slot zero is normally unattached. Shade mode declares the
                // packed-ID target so one traversal owns both depth and IDs.
                targets: &targets,
                compilation_options: Default::default(),
            }),
            primitive: gpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(gpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(gpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        },
    )
}

/// The main pipeline without the leaf terms and with them (`BLOOM_LEAF`), for the draws before
/// `leaf_start` and after it.
fn main_pipelines(
    device: &gpu::Device,
    layout: &gpu::PipelineLayout,
    vertex_shader: &gpu::ShaderModule,
    fragment_shader: &gpu::ShaderModule,
    prepassed: bool,
) -> [LazyRenderPipeline; 2] {
    [false, true].map(|leaf| {
        create_main_pipeline(
            device,
            layout,
            vertex_shader,
            fragment_shader,
            prepassed,
            leaf,
        )
    })
}

fn create_main_pipeline(
    device: &gpu::Device,
    layout: &gpu::PipelineLayout,
    vertex_shader: &gpu::ShaderModule,
    fragment_shader: &gpu::ShaderModule,
    prepassed: bool,
    leaf: bool,
) -> LazyRenderPipeline {
    #[cfg(lean_mrt)]
    let targets = &[
        Some(gpu::ColorTargetState {
            format: HDR_FORMAT,
            blend: Some(gpu::BlendState::ALPHA_BLENDING),
            write_mask: gpu::ColorWrites::ALL,
        }),
        None,
        Some(gpu::ColorTargetState {
            format: VELOCITY_FORMAT,
            blend: None,
            write_mask: gpu::ColorWrites::ALL,
        }),
        None,
    ];
    #[cfg(not(lean_mrt))]
    let targets = &[
        Some(gpu::ColorTargetState {
            format: HDR_FORMAT,
            blend: Some(gpu::BlendState::ALPHA_BLENDING),
            write_mask: gpu::ColorWrites::ALL,
        }),
        Some(gpu::ColorTargetState {
            format: MATERIAL_FORMAT,
            blend: None,
            write_mask: gpu::ColorWrites::ALL,
        }),
        Some(gpu::ColorTargetState {
            format: VELOCITY_FORMAT,
            blend: None,
            write_mask: gpu::ColorWrites::ALL,
        }),
        Some(gpu::ColorTargetState {
            format: gpu::TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: gpu::ColorWrites::ALL,
        }),
    ];
    LazyRenderPipeline::new(
        device,
        &gpu::RenderPipelineDescriptor {
            label: Some(match (prepassed, leaf) {
                (true, false) => "gpu_driven_main_prepassed_pipeline",
                (true, true) => "gpu_driven_main_prepassed_leaf_pipeline",
                (false, false) => "gpu_driven_main_pipeline",
                (false, true) => "gpu_driven_main_leaf_pipeline",
            }),
            layout: Some(layout),
            vertex: gpu::VertexState {
                module: vertex_shader,
                entry_point: Some("vs_main_scene"),
                buffers: &arena_buffers(),
                compilation_options: Default::default(),
            },
            fragment: Some(gpu::FragmentState {
                module: fragment_shader,
                entry_point: Some("fs_main_scene"),
                targets: &super::skin_scattering::main_targets(targets, false),
                // (the leaves' twin; `LeafPipelines` for the other paths)
                compilation_options: gpu::PipelineCompilationOptions {
                    constants: if leaf { &[("BLOOM_LEAF", 1.0)] } else { &[] },
                    ..Default::default()
                },
            }),
            primitive: gpu::PrimitiveState {
                // Match the canonical prepassed scene pipeline: the depth pass is
                // two-sided, so the Equal-test main pass must shade the same face
                // if overlapping geometry made a back face win depth.
                cull_mode: if prepassed {
                    None
                } else {
                    Some(gpu::Face::Back)
                },
                ..Default::default()
            },
            depth_stencil: Some(gpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(!prepassed),
                depth_compare: Some(if prepassed {
                    gpu::CompareFunction::Equal
                } else {
                    gpu::CompareFunction::Less
                }),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        },
    )
}

pub(super) fn make_gpu_scene_shader(source: &str) -> String {
    const LEGACY_MATERIALS: &str = r#"@group(2) @binding(0) var base_color_tex: texture_2d<f32>;
@group(2) @binding(1) var base_color_samp: sampler;
@group(2) @binding(2) var normal_tex: texture_2d<f32>;
@group(2) @binding(3) var normal_samp: sampler;
@group(2) @binding(4) var mr_tex: texture_2d<f32>;
@group(2) @binding(5) var mr_samp: sampler;
@group(2) @binding(6) var em_tex: texture_2d<f32>;
@group(2) @binding(7) var em_samp: sampler;
@group(2) @binding(8) var<uniform> material: MaterialFactors;
@group(2) @binding(9) var occ_tex: texture_2d<f32>;
@group(2) @binding(10) var occ_samp: sampler;"#;
    const GPU_DRAWS: &str = r#"struct GpuDrawRecord {
    uniforms: Uniforms3D,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    draw: vec4<u32>,
};
struct GpuDrawTable { records: array<GpuDrawRecord>, };
@group(0) @binding(0) var<storage, read> gpu_draws: GpuDrawTable;"#;
    let mut out = source
        .replace("@group(0) @binding(0) var<uniform> u: Uniforms3D;", GPU_DRAWS)
        .replace(
            LEGACY_MATERIALS,
            include_str!("../../shaders/material_indirection.wgsl"),
        )
        .replace(
            "    @location(6) prev_clip: vec4<f32>,\n};",
            "    @location(6) prev_clip: vec4<f32>,\n    @location(7) @interpolate(flat) material_id: u32,\n    @location(8) @interpolate(flat) draw_flags: u32,\n};",
        )
        .replace(
            "fn vs_main_scene(in: VertexInputScene) -> VertexOutputScene {",
            "fn vs_main_scene(in: VertexInputScene, @builtin(instance_index) draw_index: u32) -> VertexOutputScene {\n    let gpu_draw = gpu_draws.records[draw_index];\n    let u = gpu_draw.uniforms;\n    let material = bloom_material_record(gpu_draw.draw.w);",
        )
        .replace(
            "        return o;",
            "        o.material_id = gpu_draw.draw.w;\n        o.draw_flags = bitcast<u32>(gpu_draw.bounds_min.w);\n        return o;",
        )
        .replace(
            "    return out;\n}",
            "    out.material_id = gpu_draw.draw.w;\n    out.draw_flags = bitcast<u32>(gpu_draw.bounds_min.w);\n    return out;\n}",
        )
        .replace(
            "fn fs_depth_prepass(in: VertexOutputScene) {",
            "fn fs_depth_prepass(in: VertexOutputScene, @builtin(front_facing) front_facing: bool) {\n    let material = bloom_material_record(in.material_id);\n    if ((in.draw_flags & 1u) == 0u && !front_facing) { discard; }",
        )
        .replace(
            "fn shade_main_scene(in: VertexOutputScene, front_facing: bool) -> SceneOut {",
            "fn shade_main_scene(in: VertexOutputScene, front_facing: bool) -> SceneOut {\n    let material = bloom_material_record(in.material_id);",
        );
    out = out
        .replace(
            "textureSample(base_color_tex, base_color_samp, base_uv).a",
            "bloom_sample_raw(material.texture_ids_0.x, material.sampler_ids_0.x, base_uv).a",
        )
        .replace(
            "textureSampleBias(normal_tex, normal_samp, normal_uv, 0.25 + lod_bias)",
            "bloom_sample_normal_raw_bias(material, normal_uv, 0.25 + lod_bias)",
        )
        .replace(
            "textureSampleBias(base_color_tex, base_color_samp, base_uv, lod_bias)",
            "bloom_sample_raw_bias(material.texture_ids_0.x, material.sampler_ids_0.x, base_uv, lod_bias)",
        )
        .replace(
            "textureSampleLevel(base_color_tex, base_color_samp, base_uv, 0.0)",
            "bloom_sample_raw_level(material.texture_ids_0.x, material.sampler_ids_0.x, base_uv, 0.0)",
        )
        .replace(
            "textureSampleLevel(base_color_tex, base_color_samp, base_uv, mask_lod)",
            "bloom_sample_raw_level(material.texture_ids_0.x, material.sampler_ids_0.x, base_uv, mask_lod)",
        )
        .replace(
            "textureSampleLevel(base_color_tex, base_color_samp, base_uv, 1.0)",
            "bloom_sample_raw_level(material.texture_ids_0.x, material.sampler_ids_0.x, base_uv, 1.0)",
        )
        .replace(
            "textureDimensions(base_color_tex)",
            "bloom_base_color_dimensions(material)",
        )
        .replace(
            "textureSample(mr_tex, mr_samp, mr_uv)",
            "bloom_sample_raw(material.texture_ids_0.z, material.sampler_ids_0.z, mr_uv)",
        )
        .replace(
            "textureSample(em_tex, em_samp, emissive_uv)",
            "bloom_sample_raw_bias(material.texture_ids_0.w, material.sampler_ids_0.w, emissive_uv, 0.0)",
        )
        .replace(
            "textureSample(occ_tex, occ_samp, occlusion_uv)",
            "bloom_sample_raw(material.texture_ids_1.x, material.sampler_ids_1.x, occlusion_uv)",
        );
    assert!(
        out.contains("var<storage, read> gpu_draws"),
        "scene shader group-0 ABI changed"
    );
    assert!(
        !out.contains("base_color_tex"),
        "legacy material declarations or samples remain in GPU scene shader"
    );
    out
}

fn strip_prepass_discard(source: &str) -> String {
    match (
        source.find("//PREPASS_STRIP_BEGIN"),
        source.find("//PREPASS_STRIP_END"),
    ) {
        (Some(begin), Some(end)) if end > begin => {
            let suffix = end + "//PREPASS_STRIP_END".len();
            format!("{}{}", &source[..begin], &source[suffix..])
        }
        _ => source.to_string(),
    }
}

const CULL_SHADER: &str = r#"
struct Uniforms3D {
    mvp: mat4x4<f32>,
    model: mat4x4<f32>,
    prev_mvp: mat4x4<f32>,
    model_tint: vec4<f32>,
    misc: vec4<f32>,
    fade: vec4<f32>,
};
struct GpuDrawRecord {
    uniforms: Uniforms3D,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    draw: vec4<u32>,
};
struct GpuDrawTable { records: array<GpuDrawRecord>, };
struct DrawIndexedIndirect {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};
struct IndirectTable { commands: array<DrawIndexedIndirect>, };
struct CullParams {
    planes: array<vec4<f32>, 6>,
    draw_info: vec4<u32>,
};
struct Counters {
    draw_count: u32,
    visible: atomic<u32>,
    culled: atomic<u32>,
    padding: u32,
};
@group(0) @binding(0) var<storage, read> draws: GpuDrawTable;
@group(0) @binding(1) var<storage, read_write> indirect: IndirectTable;
@group(0) @binding(2) var<uniform> params: CullParams;
@group(0) @binding(3) var<storage, read_write> counters: Counters;

fn outside_frustum(bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
    if (bmin.x > bmax.x) {
        return false;
    }
    for (var i = 0u; i < 6u; i++) {
        let plane = params.planes[i];
        let p = vec3<f32>(
            select(bmin.x, bmax.x, plane.x >= 0.0),
            select(bmin.y, bmax.y, plane.y >= 0.0),
            select(bmin.z, bmax.z, plane.z >= 0.0)
        );
        if (dot(plane.xyz, p) + plane.w < 0.0) {
            return true;
        }
    }
    return false;
}

@compute @workgroup_size(64)
fn cs_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let draw_index = gid.x;
    if (draw_index >= params.draw_info.x) {
        return;
    }
    let draw = draws.records[draw_index];
    let visible = !outside_frustum(draw.bounds_min.xyz, draw.bounds_max.xyz);
    indirect.commands[draw_index] = DrawIndexedIndirect(
        draw.draw.x,
        select(0u, 1u, visible),
        draw.draw.y,
        bitcast<i32>(draw.draw.z),
        draw_index
    );
    if (visible) {
        atomicAdd(&counters.visible, 1u);
    } else {
        atomicAdd(&counters.culled, 1u);
    }
}
"#;

fn cull_shader_source(routed_visibility: bool) -> std::borrow::Cow<'static, str> {
    if !routed_visibility {
        return CULL_SHADER.into();
    }
    const BINDING_ANCHOR: &str =
        "@group(0) @binding(3) var<storage, read_write> counters: Counters;";
    const ROUTED_BINDINGS: &str = concat!(
        "@group(0) @binding(3) var<storage, read_write> counters: Counters;\n",
        "@group(0) @binding(4) var<storage, read_write> compatibility_indirect: IndirectTable;"
    );
    const COMMAND_ANCHOR: &str = r#"    indirect.commands[draw_index] = DrawIndexedIndirect(
        draw.draw.x,
        select(0u, 1u, visible),
        draw.draw.y,
        bitcast<i32>(draw.draw.z),
        draw_index
    );"#;
    const ROUTED_COMMANDS: &str = r#"    indirect.commands[draw_index] = DrawIndexedIndirect(
        draw.draw.x,
        select(0u, 1u, visible),
        draw.draw.y,
        bitcast<i32>(draw.draw.z),
        draw_index
    );
    let visibility_eligible = (bitcast<u32>(draw.bounds_min.w) & 2u) != 0u;
    compatibility_indirect.commands[draw_index] = DrawIndexedIndirect(
        draw.draw.x,
        select(0u, 1u, visible && !visibility_eligible),
        draw.draw.y,
        bitcast<i32>(draw.draw.z),
        draw_index
    );"#;
    assert_eq!(CULL_SHADER.matches(BINDING_ANCHOR).count(), 1);
    assert_eq!(CULL_SHADER.matches(COMMAND_ANCHOR).count(), 1);
    CULL_SHADER
        .replacen(BINDING_ANCHOR, ROUTED_BINDINGS, 1)
        .replacen(COMMAND_ANCHOR, ROUTED_COMMANDS, 1)
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_record_matches_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<Uniforms3D>(), 240);
        assert_eq!(std::mem::size_of::<GpuDrawRecord>(), 288);
        assert_eq!(
            std::mem::size_of::<gpu::util::DrawIndexedIndirectArgs>(),
            20
        );
        assert_eq!(draw_flags(false, false), 0);
        assert_eq!(draw_flags(true, false), DRAW_FLAG_DOUBLE_SIDED);
        assert_eq!(
            draw_flags(true, true),
            DRAW_FLAG_DOUBLE_SIDED | DRAW_FLAG_VISIBILITY_ELIGIBLE
        );
    }

    #[test]
    fn generated_scene_shader_preserves_legacy_color_decode() {
        let generated = make_gpu_scene_shader(super::super::SCENE_SHADER);
        gpu::naga::front::wgsl::parse_str(&generated)
            .unwrap_or_else(|error| panic!("GPU-driven scene WGSL failed to parse: {error:?}"));
        assert!(generated.contains("bloom_sample_raw_bias(material.texture_ids_0.x"));
        assert!(generated.contains("bloom_sample_raw_bias(material.texture_ids_0.w"));
        assert!(generated.contains("128.0 / 255.0, 128.0 / 255.0, 1.0, 0.0"));
        assert!(!generated.contains("bloom_sample_registered_color_bias(material.texture_ids_0"));
        assert!(generated.contains("@builtin(front_facing) front_facing: bool"));
        assert!(generated.contains("(in.draw_flags & 1u) == 0u"));
    }

    #[test]
    fn routed_cull_shader_is_opt_in_and_partitions_instance_counts() {
        let ordinary = cull_shader_source(false);
        let routed = cull_shader_source(true);
        gpu::naga::front::wgsl::parse_str(&ordinary)
            .unwrap_or_else(|error| panic!("ordinary cull WGSL failed: {error:?}"));
        gpu::naga::front::wgsl::parse_str(&routed)
            .unwrap_or_else(|error| panic!("routed cull WGSL failed: {error:?}"));
        assert!(!ordinary.contains("visibility_indirect"));
        assert!(!ordinary.contains("compatibility_indirect"));
        assert!(!routed.contains("visibility_indirect"));
        assert!(routed.contains("visible && !visibility_eligible"));
        assert_eq!(routed.matches("first_instance: u32").count(), 1);
        assert_eq!(routed.matches("draw_index\n    );").count(), 2);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn routed_cull_gpu_preserves_slots_and_excludes_cross_route_instances() {
        use crate::gpu::util::DeviceExt as _;
        use bytemuck::Zeroable as _;

        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..crate::gpu_env::descriptor()
        });
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
        else {
            crate::test_device::proved_nothing("no GPU adapter for the routed-cull oracle");
            return;
        };
        let mut required_limits = gpu::Limits::downlevel_defaults();
        required_limits.max_storage_buffers_per_shader_stage = 5;
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
                label: Some("gpu_driven_routed_cull_oracle_device"),
                required_limits,
                ..Default::default()
            }))
        else {
            crate::test_device::proved_nothing(
                "the adapter refused the routed-cull oracle's device",
            );
            return;
        };

        let make_draw = |index: u32, eligible: bool, outside: bool| {
            let mut draw = GpuDrawRecord::zeroed();
            draw.bounds_min = if outside {
                [
                    -2.0,
                    -0.1,
                    -0.1,
                    f32::from_bits(draw_flags(false, eligible)),
                ]
            } else {
                // Sentinel bounds (min.x > max.x) are conservatively visible.
                [1.0, 0.0, 0.0, f32::from_bits(draw_flags(false, eligible))]
            };
            draw.bounds_max = if outside {
                [-1.0, 0.1, 0.1, 0.0]
            } else {
                [0.0, 0.0, 0.0, 0.0]
            };
            draw.draw = [3, index * 3, 0, 0];
            draw
        };
        let draws = [
            make_draw(0, true, false),
            make_draw(1, false, false),
            make_draw(2, true, true),
        ];
        let mut planes = [[0.0, 0.0, 0.0, 1.0]; 6];
        planes[0] = [1.0, 0.0, 0.0, 0.0];
        let params = CullParams {
            planes,
            meta: [draws.len() as u32, 0, 0, 0],
        };
        let draws_buffer = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("routed_cull_oracle_draws"),
            contents: bytemuck::cast_slice(&draws),
            usage: gpu::BufferUsages::STORAGE,
        });
        let params_buffer = device.create_frame_buffer::<CullParams>("routed_cull_oracle_params");
        params_buffer.write(&queue, &params);
        let counters = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("routed_cull_oracle_counters"),
            contents: bytemuck::cast_slice(&[draws.len() as u32, 0, 0, 0]),
            usage: gpu::BufferUsages::STORAGE,
        });
        let command_bytes =
            (draws.len() * std::mem::size_of::<gpu::util::DrawIndexedIndirectArgs>()) as u64;
        let make_commands = |label| {
            device.create_buffer(&gpu::BufferDescriptor {
                label: Some(label),
                size: command_bytes,
                usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let all = make_commands("routed_cull_oracle_all");
        let compatibility = make_commands("routed_cull_oracle_compatibility");
        let layout = create_cull_layout(&device, true);
        let bind_group = create_cull_bind_group(
            &device,
            &layout,
            &draws_buffer,
            &all,
            Some(&compatibility),
            &params_buffer,
            &counters,
        );
        let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("routed_cull_oracle_shader"),
            source: gpu::ShaderSource::Wgsl(cull_shader_source(true)),
        });
        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("routed_cull_oracle_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
            label: Some("routed_cull_oracle_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_cull"),
            compilation_options: Default::default(),
            cache: None,
        });
        let readbacks = std::array::from_fn::<_, 2, _>(|index| {
            device.create_buffer(&gpu::BufferDescriptor {
                label: Some(match index {
                    0 => "routed_cull_oracle_all_readback",
                    _ => "routed_cull_oracle_compatibility_readback",
                }),
                size: command_bytes,
                usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("routed_cull_oracle_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("routed_cull_oracle_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        for (source, target) in [(&all, &readbacks[0]), (&compatibility, &readbacks[1])] {
            encoder.copy_buffer_to_buffer(source, 0, target, 0, command_bytes);
        }
        queue.submit(std::iter::once(encoder.finish()));

        let read = |buffer: &gpu::Buffer| {
            let slice = buffer.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(gpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            let _ = device.poll(gpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            receiver
                .recv()
                .expect("routed-cull readback callback dropped")
                .expect("routed-cull readback mapping failed");
            let mapped = slice.get_mapped_range();
            let words = bytemuck::cast_slice::<u8, u32>(&mapped).to_vec();
            drop(mapped);
            buffer.unmap();
            words
        };
        let all = read(&readbacks[0]);
        let compatibility = read(&readbacks[1]);
        let instance_counts = |words: &[u32]| [words[1], words[6], words[11]];
        let first_instances = |words: &[u32]| [words[4], words[9], words[14]];
        assert_eq!(instance_counts(&all), [1, 1, 0]);
        assert_eq!(instance_counts(&compatibility), [0, 1, 0]);
        assert_eq!(first_instances(&all), [0, 1, 2]);
        assert_eq!(first_instances(&compatibility), [0, 1, 2]);
    }
}
