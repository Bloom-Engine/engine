//! Only a material that asks for the field pays for its two texture slots.
use super::{MaterialAbiLayouts, MaterialHandle, MaterialSystem};
use crate::gpu;
use crate::renderer::{
    impulse_field::{ImpulseBindings, ImpulseField},
    material_pipeline::impulse_material_binding,
};

pub struct ViewGroups {
    pub ordinary: gpu::BindGroup,
    impulse: gpu::BindGroup,
}

impl MaterialAbiLayouts {
    pub(in crate::renderer) fn view_groups<'a>(
        &self,
        device: &gpu::Device,
        label: &str,
        mut entries: Vec<gpu::BindGroupEntry<'a>>,
        impulse: &'a ImpulseBindings,
    ) -> ViewGroups {
        let ordinary = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.per_view,
            entries: &entries,
        });
        // VSM already occupies 10 and 11 in the ordinary layout.
        for entry in &mut entries {
            if matches!(entry.binding, 10 | 11) {
                entry.binding += 5;
            }
        }
        for (binding, view) in [10, 11].into_iter().zip(&impulse.views) {
            entries.push(gpu::BindGroupEntry {
                binding,
                resource: gpu::BindingResource::TextureView(view),
            });
        }
        entries.push(gpu::BindGroupEntry {
            binding: 17,
            resource: impulse.interactors.as_entire_binding(),
        });
        entries.push(gpu::BindGroupEntry {
            binding: 18,
            resource: gpu::BindingResource::TextureView(&impulse.tiles),
        });
        let impulse = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("impulse_view"),
            layout: &self.impulse_view,
            entries: &entries,
        });
        ViewGroups { ordinary, impulse }
    }

    pub(super) fn material_group(
        &self,
        device: &gpu::Device,
        entries: &[gpu::BindGroupEntry<'_>],
        impulse: bool,
    ) -> gpu::BindGroup {
        let filtered;
        let (layout, entries) = if impulse {
            filtered = entries
                .iter()
                .filter(|entry| impulse_material_binding(entry.binding))
                .cloned()
                .collect::<Vec<_>>();
            (&self.impulse_material, filtered.as_slice())
        } else {
            (&self.per_material, entries)
        };
        device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("material_per_material_bg"),
            layout,
            entries,
        })
    }
}

impl MaterialSystem {
    pub(in crate::renderer) fn set_impulse_views(
        &mut self,
        device: &gpu::Device,
        field: &ImpulseField,
    ) {
        self.impulse = field.bindings.clone();
        self.per_view_bg = self.stand_in_view(device, &self.per_view_buffer);
        self.refresh_impulse_cascades(device);
        self.scene_inputs_cache = Default::default();
        self.update_scene_inputs(
            device,
            None,
            None,
            Some((field.front_view(), field.sampler())),
        );
    }

    pub(in crate::renderer) fn reads_impulse(&self, handle: MaterialHandle) -> bool {
        self.pipelines
            .get(handle.wrapping_sub(1) as usize)
            .and_then(Option::as_ref)
            .is_some_and(|p| p.reads_impulse)
    }

    pub(in crate::renderer) fn bind_view<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        groups: &'a ViewGroups,
        frame: &'a gpu::BindGroup,
        impulse: bool,
    ) {
        // Opaque field readers never need the four scene textures folded into group 0.
        #[cfg(fold_scene_inputs)]
        let frame = if impulse { &self.impulse_frame } else { frame };
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(
            1,
            if impulse {
                &groups.impulse
            } else {
                &groups.ordinary
            },
            &[],
        );
    }
}
