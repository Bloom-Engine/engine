//! Group-1 lighting bind group — layout and construction.
//!
//! The scene + immediate-mode 3D pipelines share one bind-group layout
//! for lighting data: the Lighting UBO, env/IBL textures, the shadow
//! cascade, (on clustered devices) the froxel buffers at bindings
//! 10-12, and (on desktop) the local-light shadow maps at 16-17. The bind group is rebuilt whenever the env source changes
//! (HDR load, panorama, procedural sky); every rebuild goes through
//! [`Renderer::make_lighting_bind_group`] so the entry list exists in
//! exactly one place and cannot drift between call sites.

use super::{froxel, Renderer};
use crate::gpu;

/// Create the group-1 layout. `clustered` appends the froxel bindings —
/// set when [`froxel::FroxelPass::supported`] holds for the device.
/// Pipelines whose shaders don't reference bindings 10-12 (pipeline_3d)
/// share the layout unaffected; extra entries are legal as long as the
/// bind group provides them.
pub(super) fn create_lighting_layout(
    device: &gpu::Device,
    clustered: bool,
    virtual_shadows: bool,
) -> gpu::BindGroupLayout {
    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("lighting_layout"),
        entries: &lighting_layout_entries(device, clustered, virtual_shadows),
    })
}

/// Whether virtual geometry's material-bucket shading fits the device's
/// per-stage texture and sampler limits beside this lighting layout: its
/// fragment stage binds the lighting group, a bucket's six textures and six
/// samplers, and the visibility IDs (`renderer/virtual_material_buckets.rs`).
/// False without `models3d` (no virtual geometry).
pub(super) fn bucket_shading_fits_or_off(
    device: &gpu::Device,
    clustered: bool,
    virtual_shadows: bool,
) -> bool {
    #[cfg(not(feature = "models3d"))]
    {
        let _ = (device, clustered, virtual_shadows);
        false
    }
    #[cfg(feature = "models3d")]
    bucket_shading_fits(device, clustered, virtual_shadows)
}

#[cfg(feature = "models3d")]
fn bucket_shading_fits(device: &gpu::Device, clustered: bool, virtual_shadows: bool) -> bool {
    let entries = lighting_layout_entries(device, clustered, virtual_shadows);
    let fragment = entries
        .iter()
        .filter(|entry| entry.visibility.contains(gpu::ShaderStages::FRAGMENT));
    let textures = fragment
        .clone()
        .filter(|entry| matches!(entry.ty, gpu::BindingType::Texture { .. }))
        .count() as u32;
    let samplers = fragment
        .filter(|entry| matches!(entry.ty, gpu::BindingType::Sampler(_)))
        .count() as u32;
    let limits = device.limits();
    let bucket = super::virtual_material_buckets::BUCKET_ENTRIES as u32;
    textures + bucket + 1 <= limits.max_sampled_textures_per_shader_stage
        && samplers + bucket <= limits.max_samplers_per_shader_stage
}

fn lighting_layout_entries(
    device: &gpu::Device,
    clustered: bool,
    virtual_shadows: bool,
) -> Vec<gpu::BindGroupLayoutEntry> {
    let tex_float = gpu::BindingType::Texture {
        sample_type: gpu::TextureSampleType::Float { filterable: true },
        view_dimension: gpu::TextureViewDimension::D2,
        multisampled: false,
    };
    let frag = gpu::ShaderStages::FRAGMENT;
    let mut entries = vec![
        // 0: Lighting UBO. VERTEX_FRAGMENT so the scene vertex shader can read
        // `wind` (foliage sway); the fragment stage uses the full struct.
        gpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: gpu::ShaderStages::VERTEX_FRAGMENT,
            ty: gpu::BindingType::Buffer {
                ty: gpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        // 1/2: env (IBL specular) texture + sampler
        gpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: frag,
            ty: tex_float,
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: frag,
            ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
            count: None,
        },
        // 3/4: BRDF LUT + sampler
        gpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: frag,
            ty: tex_float,
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: frag,
            ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
            count: None,
        },
        // 5: the shadow cascades (one layer each), 8: comparison sampler
        gpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: frag,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Depth,
                view_dimension: gpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 8,
            visibility: frag,
            ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Comparison),
            count: None,
        },
        // The character shadow parameters use 7. Keep the two history views together.
        gpu::BindGroupLayoutEntry {
            binding: 18,
            visibility: frag,
            ty: tex_float,
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 19,
            visibility: frag,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Float { filterable: false },
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        // 9: env diffuse (IBL irradiance)
        gpu::BindGroupLayoutEntry {
            binding: 9,
            visibility: frag,
            ty: tex_float,
            count: None,
        },
    ];
    if clustered {
        entries.extend(froxel::extra_lighting_layout_entries());
    }
    if virtual_shadows {
        entries.extend([
            gpu::BindGroupLayoutEntry {
                binding: 13,
                visibility: frag,
                ty: gpu::BindingType::Texture {
                    sample_type: gpu::TextureSampleType::Uint,
                    view_dimension: gpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            gpu::BindGroupLayoutEntry {
                binding: 14,
                visibility: frag,
                ty: gpu::BindingType::Texture {
                    sample_type: gpu::TextureSampleType::Depth,
                    view_dimension: gpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            gpu::BindGroupLayoutEntry {
                binding: 15,
                visibility: frag,
                ty: gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(
                        crate::virtual_shadows::VSM_SAMPLING_PARAMS_BYTES,
                    ),
                },
                count: None,
            },
        ]);
    }
    // 20-23: the impulse field for the scene vertex stage's bend of flagged models
    // (common/impulse_bend.wgsl): the field this frame and last, the interactors and their tiles.
    let vertex = gpu::ShaderStages::VERTEX;
    let field = gpu::BindingType::Texture {
        sample_type: gpu::TextureSampleType::Float { filterable: false },
        view_dimension: gpu::TextureViewDimension::D2,
        multisampled: false,
    };
    entries.extend(super::impulse_interactors::bend_layout_entries(
        vertex, field,
    ));
    // 16/17: shadows from local lights for the scene shader's own point-light
    // loop (renderer/local_light_shadows.rs), where the device carries them.
    if crate::character_shadows::decide(device) > 0 {
        entries.push(crate::character_shadows::layout_entry());
    }
    if super::local_light_shadows::decide_scene_receivers(device) {
        entries.extend(super::local_light_shadows::scene_layout_entries());
    }
    entries
}

/// Everything a lighting bind group references besides the env views.
/// `Renderer::new` builds one from constructor locals (before `self`
/// exists); [`Renderer::make_lighting_bind_group`] from fields.
pub(super) struct LightingBindSources<'a> {
    pub lighting_buffer: &'a gpu::Buffer,
    pub env_sampler: &'a gpu::Sampler,
    pub brdf_lut_view: &'a gpu::TextureView,
    pub brdf_lut_sampler: &'a gpu::Sampler,
    pub gtao: &'a gpu::TextureView,
    pub linear_depth: &'a gpu::TextureView,
    pub shadow_map: &'a crate::shadows::ShadowMap,
    pub froxel: Option<&'a froxel::FroxelPass>,
    pub impulse: &'a super::impulse_field::ImpulseBindings,
}

/// The single source of truth for the group-1 entry list — every
/// lighting bind group the renderer ever creates goes through here.
pub(super) fn create_lighting_bind_group(
    device: &gpu::Device,
    layout: &gpu::BindGroupLayout,
    label: &str,
    src: &LightingBindSources<'_>,
    env_view: &gpu::TextureView,
    diffuse_view: &gpu::TextureView,
) -> gpu::BindGroup {
    let mut entries = vec![
        gpu::BindGroupEntry {
            binding: 0,
            resource: src.lighting_buffer.as_entire_binding(),
        },
        gpu::BindGroupEntry {
            binding: 1,
            resource: gpu::BindingResource::TextureView(env_view),
        },
        gpu::BindGroupEntry {
            binding: 2,
            resource: gpu::BindingResource::Sampler(src.env_sampler),
        },
        gpu::BindGroupEntry {
            binding: 3,
            resource: gpu::BindingResource::TextureView(src.brdf_lut_view),
        },
        gpu::BindGroupEntry {
            binding: 4,
            resource: gpu::BindingResource::Sampler(src.brdf_lut_sampler),
        },
        gpu::BindGroupEntry {
            binding: 5,
            resource: gpu::BindingResource::TextureView(&src.shadow_map.depth_array_view),
        },
        gpu::BindGroupEntry {
            binding: 18,
            resource: gpu::BindingResource::TextureView(src.gtao),
        },
        gpu::BindGroupEntry {
            binding: 19,
            resource: gpu::BindingResource::TextureView(src.linear_depth),
        },
        gpu::BindGroupEntry {
            binding: 8,
            resource: gpu::BindingResource::Sampler(&src.shadow_map.sampler),
        },
        gpu::BindGroupEntry {
            binding: 9,
            resource: gpu::BindingResource::TextureView(diffuse_view),
        },
    ];
    if let Some(f) = src.froxel {
        entries.extend(f.extra_lighting_bind_entries());
    }
    entries.extend(src.impulse.bend_entries());
    if src.shadow_map.virtual_map.requested() {
        entries.extend([
            gpu::BindGroupEntry {
                binding: 13,
                resource: gpu::BindingResource::TextureView(
                    src.shadow_map
                        .virtual_map
                        .page_table_view()
                        .expect("requested VSM requires a page table"),
                ),
            },
            gpu::BindGroupEntry {
                binding: 14,
                resource: gpu::BindingResource::TextureView(
                    src.shadow_map
                        .virtual_map
                        .physical_array_view()
                        .expect("requested VSM requires physical pages"),
                ),
            },
            gpu::BindGroupEntry {
                binding: 15,
                resource: src
                    .shadow_map
                    .virtual_map
                    .sampling_params_buffer()
                    .expect("requested VSM requires sampling parameters")
                    .as_entire_binding(),
            },
        ]);
    }
    if let Some(character) = src.shadow_map.character.as_ref() {
        entries.push(gpu::BindGroupEntry {
            binding: crate::character_shadows::PARAMS_BINDING,
            resource: character.params_buffer.as_entire_binding(),
        });
    }
    entries.extend(super::local_light_shadows::scene_bind_entries(
        &src.shadow_map.local_lights,
    ));
    device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

impl Renderer {
    pub(super) fn specular_ao_enabled(&self) -> bool {
        #[cfg(test)]
        if self.disable_specular_ao {
            return false;
        }
        self.ssao_enabled && !self.pt_owns_frame() && !super::low_tier::low_tier()
    }

    pub(super) fn prepare_specular_history(&mut self) {
        // Velocity uses today's jitter on both clips. Restore yesterday's for the lookup.
        let previous = self.gtao_jitter.take();
        self.lighting_uniforms.specular_history = [0.0; 4];
        if let Some([x, y]) = previous {
            if self.specular_ao_enabled()
                && self.ssao_history_frame != 0
                && (!self.taa_enabled || self.taa_history_valid)
                && !self.temporal_camera_cut_active
                && !self.split.active
            {
                let [jx, jy] = self.current_jitter_ndc;
                self.lighting_uniforms.specular_history = [jx - x, jy - y, 1.0, 0.0];
            }
        }
    }

    // Keep the jitter only when this frame produced a new AO/depth pair.
    // Hi-Z linearizes perspective depth, where clip w is the view distance.
    pub(super) fn finish_specular_history(&mut self, previous_frame: u32) {
        if self.ssao_history_frame != previous_frame
            && self.current_proj_matrix[2][3] == -1.0
            && !self.pt_owns_frame()
            && !self.split.active
            && !self.dbg_skip("ao_compute")
            && !self.dbg_skip("ao_blur")
        {
            self.gtao_jitter = Some(self.current_jitter_ndc);
        }
    }

    /// Build a group-1 lighting bind group for the given env-specular /
    /// env-diffuse views. Everything else (UBO, BRDF LUT, shadow
    /// cascade, froxel buffers when clustered) comes from `self`.
    pub(super) fn make_lighting_bind_group(
        &self,
        label: &str,
        env_view: &gpu::TextureView,
        diffuse_view: &gpu::TextureView,
    ) -> gpu::BindGroup {
        create_lighting_bind_group(
            &self.device,
            &self.lighting_layout,
            label,
            &LightingBindSources {
                lighting_buffer: &self.lighting_buffer,
                env_sampler: &self.env_sampler,
                brdf_lut_view: &self.brdf_lut_view,
                brdf_lut_sampler: &self.brdf_lut_sampler,
                gtao: &self.ssao_blur_rt_view,
                linear_depth: &self.hiz_views[0],
                shadow_map: &self.shadow_map,
                froxel: self.froxel.as_ref(),
                impulse: &self.impulse_field.bindings,
            },
            env_view,
            diffuse_view,
        )
    }
}
