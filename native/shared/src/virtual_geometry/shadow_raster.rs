//! Depth-only raster of selected virtual clusters into shadow maps.
//!
//! The selector picks a shadow view's clusters (`record_shadow_view`), the
//! emitter turns them into indirect draws, and this stage draws them into the
//! depth target of the shadow pass with the same depth state as the ordinary
//! shadow pipelines (no culling, constant bias 1, slope bias 1, `Less`). Each
//! view has its own transform slot, so all views of a frame can be set up
//! before any of them is drawn.

use super::{
    draw_emission::BINNED_FALLBACK_DRAW_COUNT, GpuVirtualDrawEmitter, GpuVirtualGeometryPool,
    GpuVirtualHierarchySelector, VirtualGeometrySubmissionMode, VirtualGeometryVisibilityError,
    VirtualShadowCasters, VIRTUAL_SHADOW_VIEW_SLOTS,
};
use crate::gpu;

const SHADOW_RASTER_WGSL: &str = include_str!("../../shaders/virtual_geometry/shadow_raster.wgsl");
const SHADOW_RASTER_BINNED_WGSL: &str =
    include_str!("../../shaders/virtual_geometry/shadow_raster_binned.wgsl");
const DECODE_WGSL: &str = include_str!("../../shaders/virtual_geometry/decode.wgsl");
const RENDER_ABI_WGSL: &str = include_str!("../../shaders/virtual_geometry/render_abi.wgsl");
const VIEW_BYTES: u64 = 80;
/// `VirtualShadowView::draw_filter.y`: draw one page of a page-grid selection...
const VIEW_PAGE: u32 = 1;
/// ...only the instances that hold still...
const VIEW_STILL_ONLY: u32 = 2;
/// ...or only those that move.
const VIEW_MOVING_ONLY: u32 = 4;

/// What a shadow view draws of the selection it shares with other views.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VirtualShadowRasterFilter {
    /// The face (0-5, +X -X +Y -Y +Z -Z) of a cube selected as a whole.
    pub face: Option<u32>,
    /// The page (column, row) of pages selected together.
    pub page: Option<[u32; 2]>,
    /// The instances drawn: all, those that hold still, or the movers.
    pub casters: VirtualShadowCasters,
}

/// Depth-only virtual-cluster raster for shadow maps.
pub struct GpuVirtualShadowRaster {
    selector_id: u64,
    draw_capacity: u32,
    count_supported: bool,
    view_slot_bytes: u64,
    view_buffer: gpu::Buffer,
    bind_group: gpu::BindGroup,
    pipeline: gpu::RenderPipeline,
}

fn whole(binding: u32, buffer: &gpu::Buffer) -> gpu::BindGroupEntry<'_> {
    gpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

impl GpuVirtualShadowRaster {
    pub fn new(
        device: &gpu::Device,
        pool: &GpuVirtualGeometryPool,
        selector: &GpuVirtualHierarchySelector,
        emitter: &GpuVirtualDrawEmitter,
        depth_format: gpu::TextureFormat,
    ) -> Result<Self, VirtualGeometryVisibilityError> {
        if selector.pool_id() != pool.id() {
            return Err(VirtualGeometryVisibilityError::PoolMismatch);
        }
        if emitter.selector_id() != selector.id() {
            return Err(VirtualGeometryVisibilityError::SelectorMismatch);
        }
        let features = device.features();
        let limits = device.limits();
        let binned = emitter.submission_mode() == VirtualGeometrySubmissionMode::BinnedFallback;
        if !features.contains(gpu::Features::INDIRECT_FIRST_INSTANCE)
            || limits.max_storage_buffers_per_shader_stage < if binned { 5 } else { 4 }
        {
            return Err(VirtualGeometryVisibilityError::DeviceUnsupported);
        }
        let view_slot_bytes = 256u64.max(u64::from(limits.min_uniform_buffer_offset_alignment));
        let view_buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("virtual_geometry_shadow_views"),
            size: view_slot_bytes * u64::from(VIRTUAL_SHADOW_VIEW_SLOTS),
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let storage = |binding| gpu::BindGroupLayoutEntry {
            binding,
            visibility: gpu::ShaderStages::VERTEX,
            ty: gpu::BindingType::Buffer {
                ty: gpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut layout_entries = vec![
            storage(0),
            storage(1),
            storage(2),
            storage(3),
            gpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: gpu::ShaderStages::VERTEX,
                ty: gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: gpu::BufferSize::new(VIEW_BYTES),
                },
                count: None,
            },
        ];
        if binned {
            layout_entries.push(storage(5));
        }
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("virtual_geometry_shadow_layout"),
            entries: &layout_entries,
        });
        let mut entries = vec![
            whole(0, pool.physical_buffer()),
            whole(1, pool.cluster_table_buffer()),
            whole(2, selector.selected_buffer()),
            whole(3, selector.instance_buffer()),
            gpu::BindGroupEntry {
                binding: 4,
                resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                    buffer: &view_buffer,
                    offset: 0,
                    size: gpu::BufferSize::new(VIEW_BYTES),
                }),
            },
        ];
        if binned {
            let (indices, _) = emitter
                .binned_buffers()
                .expect("binned emitter owns its selection indirection");
            entries.push(whole(5, indices));
        }
        let bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("virtual_geometry_shadow_bind_group"),
            layout: &layout,
            entries: &entries,
        });
        let mut source = format!("{RENDER_ABI_WGSL}\n{DECODE_WGSL}\n{SHADOW_RASTER_WGSL}");
        if binned {
            source.push('\n');
            source.push_str(SHADOW_RASTER_BINNED_WGSL);
        }
        let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("virtual_geometry_shadow_shader"),
            source: gpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("virtual_geometry_shadow_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some("virtual_geometry_shadow_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: gpu::VertexState {
                module: &shader,
                entry_point: Some(if binned {
                    "vs_virtual_shadow_binned"
                } else {
                    "vs_virtual_shadow"
                }),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: None,
            // The ordinary shadow pipelines' state (shadows.rs): both faces
            // cast, and the same bias, so the two kinds of caster agree.
            primitive: gpu::PrimitiveState {
                topology: gpu::PrimitiveTopology::TriangleList,
                front_face: gpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(gpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(gpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: gpu::DepthBiasState {
                    constant: 1,
                    slope_scale: 1.0,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        Ok(Self {
            selector_id: selector.id(),
            draw_capacity: emitter.draw_capacity(),
            count_supported: features.contains(gpu::Features::MULTI_DRAW_INDIRECT_COUNT),
            view_slot_bytes,
            view_buffer,
            bind_group,
            pipeline,
        })
    }

    /// Write shadow view `slot`'s world-to-clip transform. Slots are
    /// independent, so every view of a frame can be written up front.
    pub fn prepare_view(
        &self,
        queue: &gpu::Queue,
        slot: u32,
        view_projection: [[f32; 4]; 4],
    ) -> Result<(), VirtualGeometryVisibilityError> {
        self.prepare_view_of_face(queue, slot, view_projection, None)
    }

    /// [`Self::prepare_view`] for face `face` (0-5, +X -X +Y -Y +Z -Z) of a
    /// cube selected as a whole (`record_shadow_cube`): clusters that cannot
    /// reach the face are dropped before rasterization.
    pub fn prepare_view_of_face(
        &self,
        queue: &gpu::Queue,
        slot: u32,
        view_projection: [[f32; 4]; 4],
        face: Option<u32>,
    ) -> Result<(), VirtualGeometryVisibilityError> {
        self.prepare_view_filtered(
            queue,
            slot,
            view_projection,
            face.map_or(VirtualShadowRasterFilter::default(), |face| {
                VirtualShadowRasterFilter {
                    face: Some(face),
                    ..Default::default()
                }
            }),
        )
    }

    /// [`Self::prepare_view`] that draws only part of the selection: one
    /// face of a cube selected as a whole, one page of several selected
    /// together (`record_shadow_pages`), and only the instances that hold
    /// still or only those that move.
    pub fn prepare_view_filtered(
        &self,
        queue: &gpu::Queue,
        slot: u32,
        view_projection: [[f32; 4]; 4],
        filter: VirtualShadowRasterFilter,
    ) -> Result<(), VirtualGeometryVisibilityError> {
        if filter.face.is_some_and(|face| face >= 6)
            || filter
                .page
                .is_some_and(|page| page.iter().any(|&p| p >= super::VIRTUAL_PAGE_GRID_MAX))
            || (filter.face.is_some() && filter.page.is_some())
        {
            return Err(VirtualGeometryVisibilityError::InvalidFrame);
        }
        if slot >= VIRTUAL_SHADOW_VIEW_SLOTS
            || !view_projection.iter().flatten().all(|v| v.is_finite())
        {
            return Err(VirtualGeometryVisibilityError::InvalidFrame);
        }
        let face_bit = filter.face.map_or(0, |face| {
            1u32 << (super::VIRTUAL_CUBE_FACE_FLAG_SHIFT + face)
        });
        let page = filter.page.unwrap_or([0; 2]);
        let mode = u32::from(filter.page.is_some()) * VIEW_PAGE
            | match filter.casters {
                VirtualShadowCasters::All => 0,
                VirtualShadowCasters::Static => VIEW_STILL_ONLY,
                VirtualShadowCasters::Moving => VIEW_MOVING_ONLY,
            };
        let mut bytes = [0u8; VIEW_BYTES as usize];
        bytes[..64].copy_from_slice(bytemuck::bytes_of(&view_projection));
        bytes[64..80].copy_from_slice(bytemuck::bytes_of(&[face_bit, mode, page[0], page[1]]));
        queue.write_buffer(
            &self.view_buffer,
            u64::from(slot) * self.view_slot_bytes,
            &bytes,
        );
        Ok(())
    }

    /// Draw the emitter's current commands with shadow view `slot`.
    pub fn draw<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        emitter: &'a GpuVirtualDrawEmitter,
        slot: u32,
    ) -> Result<(), VirtualGeometryVisibilityError> {
        if emitter.selector_id() != self.selector_id
            || emitter.draw_capacity() != self.draw_capacity
        {
            return Err(VirtualGeometryVisibilityError::SelectorMismatch);
        }
        if slot >= VIRTUAL_SHADOW_VIEW_SLOTS {
            return Err(VirtualGeometryVisibilityError::InvalidFrame);
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(
            0,
            &self.bind_group,
            &[(u64::from(slot) * self.view_slot_bytes) as u32],
        );
        match emitter.submission_mode() {
            VirtualGeometrySubmissionMode::Counted => {
                if !self.count_supported {
                    return Err(VirtualGeometryVisibilityError::IndirectCountUnsupported);
                }
                pass.multi_draw_indirect_count(
                    emitter.command_buffer(),
                    0,
                    emitter.state_buffer(),
                    0,
                    self.draw_capacity,
                );
            }
            VirtualGeometrySubmissionMode::BinnedFallback => {
                let (_, commands) = emitter
                    .binned_buffers()
                    .expect("binned emitter owns fixed indirect commands");
                pass.multi_draw_indirect(commands, 0, BINNED_FALLBACK_DRAW_COUNT);
            }
        }
        Ok(())
    }
}
