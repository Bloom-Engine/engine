//! Only a material that asks for the field pays for its two texture slots.
use super::{MaterialAbiLayouts, MaterialHandle, MaterialSystem};
use crate::gpu;
use crate::renderer::{
    impulse_field::{ImpulseBindings, ImpulseField},
    material_pipeline::{
        impulse_material_binding,
        indirect::{IndirectViews, LIGHTING_BINDING},
        ViewKind,
    },
};

pub struct ViewGroups {
    ordinary: gpu::BindGroup,
    impulse: gpu::BindGroup,
    /// The two with the lighting block, once a material reads it: ordinary, impulse.
    indirect: Option<[gpu::BindGroup; 2]>,
}

/// Whether a material reads the lighting block, and whether the renderer still holds view groups
/// from before it did.
#[derive(Default)]
pub(in crate::renderer) struct IndirectState {
    served: bool,
    pub(in crate::renderer) outdated: bool,
}

impl ViewGroups {
    pub(in crate::renderer) fn of(&self, kind: ViewKind) -> &gpu::BindGroup {
        if kind.indirect {
            let groups = self
                .indirect
                .as_ref()
                .expect("compiling the first such material refreshes the view groups");
            return &groups[usize::from(kind.impulse)];
        }
        if kind.impulse {
            &self.impulse
        } else {
            &self.ordinary
        }
    }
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
        let with_lighting = |entries: &[gpu::BindGroupEntry<'_>], layout| {
            let mut entries = entries.to_vec();
            entries.push(gpu::BindGroupEntry {
                binding: LIGHTING_BINDING,
                resource: self.lighting.as_ref()?.as_entire_binding(),
            });
            Some(device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("indirect_view"),
                layout,
                entries: &entries,
            }))
        };
        let indirect: Option<&IndirectViews> = self.indirect.get();
        let ordinary_indirect = indirect.and_then(|v| with_lighting(&entries, &v.ordinary));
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
        let impulse_indirect = indirect.and_then(|v| with_lighting(&entries, &v.impulse));
        let impulse = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("impulse_view"),
            layout: &self.impulse_view,
            entries: &entries,
        });
        ViewGroups {
            ordinary,
            impulse,
            indirect: ordinary_indirect.zip(impulse_indirect).map(Into::into),
        }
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
        self.view_kind(handle).impulse
    }

    /// The first material that reads the lighting block: the view groups made so far lack it.
    /// The renderer makes its own again before the next frame (`keep_material_views_live`).
    pub(super) fn serve_view(&mut self, device: &gpu::Device, kind: ViewKind) {
        if !kind.indirect || std::mem::replace(&mut self.indirect_views.served, true) {
            return;
        }
        self.per_view_bg = self.stand_in_view(device, &self.per_view_buffer);
        self.refresh_impulse_cascades(device);
        self.indirect_views.outdated = true;
    }

    /// The view group a material's draws bind.
    pub(in crate::renderer) fn view_kind(&self, handle: MaterialHandle) -> ViewKind {
        self.pipelines
            .get(handle.wrapping_sub(1) as usize)
            .and_then(Option::as_ref)
            .map(|p| p.view_kind())
            .unwrap_or_default()
    }

    pub(in crate::renderer) fn bind_view<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        groups: &'a ViewGroups,
        frame: &'a gpu::BindGroup,
        kind: ViewKind,
    ) {
        // Opaque field readers never need the four scene textures folded into group 0.
        #[cfg(fold_scene_inputs)]
        let frame = if kind.impulse {
            &self.impulse_frame
        } else {
            frame
        };
        pass.set_bind_group(0, frame, &[]);
        pass.set_bind_group(1, groups.of(kind), &[]);
    }
}
