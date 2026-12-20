use super::{
    GpuVirtualGeometryPool, GpuVirtualHierarchySelector, GpuVirtualVisibilityRaster,
    VirtualGeometryVisibilityError,
};
use crate::gpu;

#[derive(Copy, Clone)]
pub(crate) struct VirtualVisibilityPbrLayouts<'a> {
    pub draw: &'a gpu::BindGroupLayout,
    pub lighting: &'a gpu::BindGroupLayout,
    pub global_materials: &'a gpu::BindGroupLayout,
    pub joints: &'a gpu::BindGroupLayout,
}

/// Where the shading pass takes its material textures from.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum VirtualShadingMaterials {
    /// Tier A's global binding array: one fullscreen draw.
    BindingArray,
    /// Material buckets, for devices without binding arrays: one draw a
    /// bucket over the tiles its materials cover
    /// (`renderer/virtual_material_buckets.rs`).
    Buckets,
}

/// Explicit, unattached full-PBR consumer for namespaced virtual visibility
/// IDs. It owns only its pipeline and group-4 bindings; the caller retains all
/// scene-global bind groups and MRT/depth attachments.
pub struct GpuVirtualVisibilityShading {
    selector_id: u64,
    pipeline: gpu::RenderPipeline,
    /// Group 4, the virtual tables. Material buckets carry them in their own
    /// group 2 instead, so the pass needs no fifth group (WebGPU's default
    /// limit is four).
    bind_group: Option<gpu::BindGroup>,
}

impl GpuVirtualVisibilityShading {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &gpu::Device,
        pool: &GpuVirtualGeometryPool,
        selector: &GpuVirtualHierarchySelector,
        raster: &GpuVirtualVisibilityRaster,
        visibility: &gpu::Texture,
        layouts: VirtualVisibilityPbrLayouts<'_>,
        gpu_scene_source: &str,
        materials: VirtualShadingMaterials,
    ) -> Result<Self, VirtualGeometryVisibilityError> {
        if selector.pool_id() != pool.id() {
            return Err(VirtualGeometryVisibilityError::PoolMismatch);
        }
        if raster.selector_id() != selector.id() {
            return Err(VirtualGeometryVisibilityError::SelectorMismatch);
        }
        let limits = device.limits();
        let required_color_attachments = if cfg!(lean_mrt) { 2 } else { 4 };
        let groups = match materials {
            VirtualShadingMaterials::BindingArray => 5,
            VirtualShadingMaterials::Buckets => 4,
        };
        if limits.max_bind_groups < groups
            || limits.max_storage_buffers_per_shader_stage < 8
            || limits.max_color_attachments < required_color_attachments
        {
            return Err(VirtualGeometryVisibilityError::PbrDeviceUnsupported);
        }
        if visibility.format() != crate::renderer::visibility_buffer::VISIBILITY_FORMAT
            || !visibility
                .usage()
                .contains(gpu::TextureUsages::TEXTURE_BINDING)
        {
            return Err(VirtualGeometryVisibilityError::InvalidVisibilityTarget);
        }

        let layout = create_layout(device, 0);
        let visibility_view = visibility.create_view(&Default::default());
        let bind_group = (materials == VirtualShadingMaterials::BindingArray).then(|| {
            device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("virtual_geometry_visibility_pbr_bind_group"),
                layout: &layout,
                entries: &virtual_table_entries(0, &visibility_view, pool, selector, raster),
            })
        });
        let groups = [
            Some(layouts.draw),
            Some(layouts.lighting),
            Some(layouts.global_materials),
            Some(layouts.joints),
            Some(&layout),
        ];
        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("virtual_geometry_visibility_pbr_pipeline_layout"),
            bind_group_layouts: &groups[..if bind_group.is_some() { 5 } else { 4 }],
            immediate_size: 0,
        });
        let (source, vertex_entry) = match materials {
            VirtualShadingMaterials::BindingArray => (
                crate::renderer::visibility_shading::make_virtual_shader(gpu_scene_source),
                "vs_virtual_visibility_shade",
            ),
            VirtualShadingMaterials::Buckets => (
                crate::renderer::virtual_material_buckets::make_bucket_shader(gpu_scene_source),
                "vs_virtual_bucket_shade",
            ),
        };
        let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("virtual_geometry_visibility_pbr_shader"),
            source: gpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = crate::renderer::visibility_shading::create_virtual_pipeline(
            device,
            &pipeline_layout,
            &shader,
            vertex_entry,
        );
        Ok(Self {
            selector_id: selector.id(),
            pipeline,
            bind_group,
        })
    }

    pub(crate) fn draw<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        selector: &GpuVirtualHierarchySelector,
        draw: &'a gpu::BindGroup,
        lighting: &'a gpu::BindGroup,
        global_materials: &'a gpu::BindGroup,
        joints: &'a gpu::BindGroup,
    ) -> Result<(), VirtualGeometryVisibilityError> {
        self.bind(pass, selector, draw, lighting, joints)?;
        pass.set_bind_group(2, global_materials, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    /// Set the pipeline and every group but the materials' (group 2), for a
    /// caller that draws with its own material groups.
    pub(crate) fn bind<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        selector: &GpuVirtualHierarchySelector,
        draw: &'a gpu::BindGroup,
        lighting: &'a gpu::BindGroup,
        joints: &'a gpu::BindGroup,
    ) -> Result<(), VirtualGeometryVisibilityError> {
        if selector.id() != self.selector_id {
            return Err(VirtualGeometryVisibilityError::SelectorMismatch);
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, draw, &[]);
        pass.set_bind_group(1, lighting, &[]);
        pass.set_bind_group(3, joints, &[]);
        if let Some(bind_group) = self.bind_group.as_ref() {
            pass.set_bind_group(4, bind_group, &[]);
        }
        Ok(())
    }
}

fn binding(binding: u32, buffer: &gpu::Buffer) -> gpu::BindGroupEntry<'_> {
    gpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// The virtual tables' entries (visibility IDs, page words, clusters,
/// selection, instances, frame), at bindings `first` to `first + 5`: group 4's
/// 0-5, or a material bucket's.
pub(crate) fn virtual_table_entries<'a>(
    first: u32,
    visibility: &'a gpu::TextureView,
    pool: &'a GpuVirtualGeometryPool,
    selector: &'a GpuVirtualHierarchySelector,
    raster: &'a GpuVirtualVisibilityRaster,
) -> [gpu::BindGroupEntry<'a>; 6] {
    [
        gpu::BindGroupEntry {
            binding: first,
            resource: gpu::BindingResource::TextureView(visibility),
        },
        binding(first + 1, pool.physical_buffer()),
        binding(first + 2, pool.cluster_table_buffer()),
        binding(first + 3, selector.selected_buffer()),
        binding(first + 4, selector.instance_buffer()),
        gpu::BindGroupEntry {
            binding: first + 5,
            resource: raster.frame_buffer().as_entire_binding(),
        },
    ]
}

fn create_layout(device: &gpu::Device, first: u32) -> gpu::BindGroupLayout {
    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("virtual_geometry_visibility_pbr_layout"),
        entries: &virtual_table_layout_entries(first),
    })
}

/// Layout entries for [`virtual_table_entries`].
pub(crate) fn virtual_table_layout_entries(first: u32) -> [gpu::BindGroupLayoutEntry; 6] {
    let storage = |binding| gpu::BindGroupLayoutEntry {
        binding,
        visibility: gpu::ShaderStages::FRAGMENT,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    [
        gpu::BindGroupLayoutEntry {
            binding: first,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Uint,
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        storage(first + 1),
        storage(first + 2),
        storage(first + 3),
        storage(first + 4),
        gpu::BindGroupLayoutEntry {
            binding: first + 5,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Buffer {
                ty: gpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ]
}
