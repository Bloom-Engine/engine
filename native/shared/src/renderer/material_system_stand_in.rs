//! The material system's frame and view groups with stand-ins for what they bind besides the
//! uniforms.

use super::{MaterialAbiLayouts, MaterialSystem, PerFrameUniforms};
use crate::gpu;

/// A `PerView` group over `buffer` with stand-ins for everything else it binds (environment,
/// shadow maps): what a frame has before the real ones are there, and what a pass binds that
/// draws the shadow maps themselves.
pub(super) fn stand_in_view_group(
    device: &gpu::Device,
    layouts: &MaterialAbiLayouts,
    buffer: &gpu::Buffer,
    white_view: &gpu::TextureView,
    white_samp: &gpu::Sampler,
    impulse_views: &[gpu::TextureView; 2],
) -> super::ViewGroups {
    let cmp_sampler = device.create_sampler(&gpu::SamplerDescriptor {
        label: Some("material_default_cmp_samp"),
        compare: Some(gpu::CompareFunction::LessEqual),
        ..Default::default()
    });
    // PerView layout wants a depth texture for shadow bindings 6-8.
    // Use a 1×1 depth as a stub.
    let stub_depth = device.create_texture(&gpu::TextureDescriptor {
        label: Some("material_stub_depth"),
        size: gpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: gpu::TextureFormat::Depth32Float,
        usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let stub_depth_view = stub_depth.create_view(&Default::default());
    let stub_depth_array_view = stub_depth.create_view(&gpu::TextureViewDescriptor {
        label: Some("material_stub_depth_array"),
        dimension: Some(gpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let vsm_stub = crate::virtual_shadows::material_stub_resources(device);
    let local_shadow_stub = crate::renderer::local_light_shadows::stub_params_buffer(device);
    let mut per_view_entries = vec![
        gpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        },
        gpu::BindGroupEntry {
            binding: 1,
            resource: gpu::BindingResource::TextureView(white_view),
        },
        gpu::BindGroupEntry {
            binding: 2,
            resource: gpu::BindingResource::Sampler(white_samp),
        },
        gpu::BindGroupEntry {
            binding: 3,
            resource: gpu::BindingResource::TextureView(white_view),
        },
        gpu::BindGroupEntry {
            binding: 4,
            resource: gpu::BindingResource::TextureView(white_view),
        },
        gpu::BindGroupEntry {
            binding: 5,
            resource: gpu::BindingResource::Sampler(white_samp),
        },
        gpu::BindGroupEntry {
            binding: 6,
            resource: gpu::BindingResource::TextureView(&stub_depth_view),
        },
        gpu::BindGroupEntry {
            binding: 7,
            resource: gpu::BindingResource::TextureView(&stub_depth_view),
        },
        gpu::BindGroupEntry {
            binding: 8,
            resource: gpu::BindingResource::TextureView(&stub_depth_view),
        },
        gpu::BindGroupEntry {
            binding: 9,
            resource: gpu::BindingResource::Sampler(&cmp_sampler),
        },
    ];
    if let Some((_, page_table_view, params)) = vsm_stub.as_ref() {
        per_view_entries.extend([
            gpu::BindGroupEntry {
                binding: 10,
                resource: gpu::BindingResource::TextureView(page_table_view),
            },
            gpu::BindGroupEntry {
                binding: 11,
                resource: gpu::BindingResource::TextureView(&stub_depth_array_view),
            },
            gpu::BindGroupEntry {
                binding: 12,
                resource: params.as_entire_binding(),
            },
        ]);
    }
    crate::renderer::local_light_shadows::push_material_bind_entries(
        &mut per_view_entries,
        &stub_depth_array_view,
        &local_shadow_stub,
    );
    let group = layouts.view_groups(
        device,
        "material_per_view_bg",
        per_view_entries,
        impulse_views,
    );
    // The stub depth texture, its views and cmp_sampler stay alive for as
    // long as the bind group does (wgpu holds its own references), so the
    // handles are simply dropped here. They used to be `mem::forget`-ed:
    // a forgotten handle never releases its reference, and every handle
    // holds the device, so no renderer's device (and none of the memory
    // heaps it had allocated, ~580 MB on a Radeon 760M) was ever freed.
    // A process that built renderers in turn (the golden suite) ran out
    // of memory after about 30.
    drop(stub_depth);
    drop(stub_depth_view);
    drop(stub_depth_array_view);
    drop(cmp_sampler);
    group
}

impl MaterialSystem {
    /// See [`stand_in_view_group`].
    pub(in crate::renderer) fn stand_in_view(
        &self,
        device: &gpu::Device,
        buffer: &gpu::Buffer,
    ) -> super::ViewGroups {
        stand_in_view_group(
            device,
            &self.layouts,
            buffer,
            &self._default_white_view,
            &self._default_sampler,
            &self.impulse_views,
        )
    }

    /// A `PerFrame` group over `buffer`.
    pub(in crate::renderer) fn stand_in_frame(
        &self,
        device: &gpu::Device,
        buffer: &gpu::FrameBuffer<PerFrameUniforms>,
    ) -> gpu::BindGroup {
        // Where the scene inputs are folded into group 0, stand-ins for them as well.
        #[cfg(fold_scene_inputs)]
        return crate::renderer::material_system_wasm::build_per_frame_bg_wasm(
            device,
            &self.layouts.per_frame,
            buffer,
            &self._scene_stub_view,
            &self._scene_color_sampler,
            &self._scene_stub_depth_view,
            &self._scene_depth_sampler,
            &self._scene_stub_view,
            &self._scene_depth_sampler,
            &self._scene_stub_view,
        );
        #[cfg(not(fold_scene_inputs))]
        device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("material_stand_in_frame_bg"),
            layout: &self.layouts.per_frame,
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        })
    }
}
