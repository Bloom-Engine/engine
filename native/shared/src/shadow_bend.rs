//! The sun shadow of a model bent by the impulse field (`setModelImpulseBend`,
//! `common/impulse_bend.wgsl`): the opaque and cutout shadow shaders with the same bend as the
//! scene pass, and the group that binds the field for them (group 1 opaque, group 2 cutout).
//! Only the sun's cascades draw them; local lights and virtual shadow pages cast the model
//! unbent, as they do the wind.
use crate::gpu;
use crate::renderer::impulse_field::{bend_layout_entries, ImpulseBindings};
use crate::renderer::vertex_formats::MeshPipelines;
use crate::shadows::{SHADOW_SHADER, SHADOW_SHADER_CUTOUT};

const BEND: &str = include_str!("../shaders/common/impulse_bend.wgsl");

/// The world position after the bend: misc.y is the amount, misc.w the height (static casters).
const OPAQUE_FROM: &str = "    let world_pos = shadow_u.model * vec4<f32>(p, 1.0);\n    return shadow_u.light_vp * world_pos;";
const OPAQUE_TO: &str = "    let world = (shadow_u.model * vec4<f32>(p, 1.0)).xyz;\n    let bent = world + impulse_bend_world(world, shadow_u.model[3].y, shadow_u.misc.yw, false);\n    return shadow_u.light_vp * vec4<f32>(bent, 1.0);";
const CUTOUT_FROM: &str = "    let world_pos = shadow_u.model * vec4<f32>(p, 1.0);\n    o.pos = shadow_u.light_vp * world_pos;";
const CUTOUT_TO: &str = "    let world = (shadow_u.model * vec4<f32>(p, 1.0)).xyz;\n    let bent = world + impulse_bend_world(world, shadow_u.model[3].y, shadow_u.misc.yw, false);\n    o.pos = shadow_u.light_vp * vec4<f32>(bent, 1.0);";

/// The bent variants of the opaque and the cutout shadow shader.
pub(crate) fn sources() -> [String; 2] {
    assert!(SHADOW_SHADER.contains(OPAQUE_FROM) && SHADOW_SHADER_CUTOUT.contains(CUTOUT_FROM));
    let opaque = format!(
        "{BEND}{}",
        SHADOW_SHADER.replacen(OPAQUE_FROM, OPAQUE_TO, 1)
    );
    let mut cutout = format!(
        "{BEND}{}",
        SHADOW_SHADER_CUTOUT.replacen(CUTOUT_FROM, CUTOUT_TO, 1)
    );
    // The cutout caster's own textures are group 1.
    for binding in 20..=23 {
        cutout = cutout.replace(
            &format!("@group(1) @binding({binding})"),
            &format!("@group(2) @binding({binding})"),
        );
    }
    [opaque, cutout]
}

pub struct ShadowBend {
    layout: gpu::BindGroupLayout,
    /// The field this frame (rebuilt with the field).
    pub(crate) group: gpu::BindGroup,
    pub(crate) opaque: MeshPipelines,
    pub(crate) cutout: MeshPipelines,
}

impl ShadowBend {
    pub(crate) fn new(
        device: &gpu::Device,
        uniform_layout: &gpu::BindGroupLayout,
        cutout_tex_layout: &gpu::BindGroupLayout,
        impulse: &ImpulseBindings,
    ) -> Self {
        let entries = bend_layout_entries(
            gpu::ShaderStages::VERTEX,
            gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Float { filterable: false },
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
        );
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("shadow_bend_layout"),
            entries: &entries,
        });
        let [opaque_source, cutout_source] = sources();
        let vertex_layout = crate::renderer::Vertex3D::desc();
        let pipeline = |label, groups: &[Option<&gpu::BindGroupLayout>], source: String, cutout| {
            let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some(label),
                source: gpu::ShaderSource::Wgsl(source.into()),
            });
            let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: groups,
                immediate_size: 0,
            });
            MeshPipelines::lazy(
                device,
                &gpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: gpu::VertexState {
                        module: &module,
                        entry_point: Some(if cutout {
                            "vs_shadow_cutout"
                        } else {
                            "vs_shadow"
                        }),
                        buffers: &[vertex_layout.clone()],
                        compilation_options: Default::default(),
                    },
                    fragment: cutout.then(|| gpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_shadow_cutout"),
                        targets: &[],
                        compilation_options: Default::default(),
                    }),
                    // As the unbent shadow pipelines (`ShadowMap::new`).
                    primitive: gpu::PrimitiveState {
                        topology: gpu::PrimitiveTopology::TriangleList,
                        front_face: gpu::FrontFace::Ccw,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(gpu::DepthStencilState {
                        format: gpu::TextureFormat::Depth32Float,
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
                },
            )
        };
        let opaque = pipeline(
            "shadow_pipeline_bend",
            &[Some(uniform_layout), Some(&layout)],
            opaque_source,
            false,
        );
        let cutout = pipeline(
            "shadow_pipeline_cutout_bend",
            &[Some(uniform_layout), Some(cutout_tex_layout), Some(&layout)],
            cutout_source,
            true,
        );
        let group = Self::group_for(device, &layout, impulse);
        Self {
            layout,
            group,
            opaque,
            cutout,
        }
    }

    fn group_for(
        device: &gpu::Device,
        layout: &gpu::BindGroupLayout,
        impulse: &ImpulseBindings,
    ) -> gpu::BindGroup {
        device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("shadow_bend_group"),
            layout,
            entries: &impulse.bend_entries(),
        })
    }

    pub(crate) fn rebind(&mut self, device: &gpu::Device, impulse: &ImpulseBindings) {
        self.group = Self::group_for(device, &self.layout, impulse);
    }
}

impl crate::shadows::ShadowMap {
    /// Bind the impulse field for bent casters (with the renderer, and when the field changes).
    pub fn set_impulse(&mut self, device: &gpu::Device, impulse: &ImpulseBindings) {
        match &mut self.bend {
            Some(bend) => bend.rebind(device, impulse),
            None => {
                self.bend = Some(ShadowBend::new(
                    device,
                    &self.uniform_layout,
                    &self.cutout_tex_layout,
                    impulse,
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn bent_shadow_shaders_validate() {
        for source in super::sources() {
            let module = crate::gpu::naga::front::wgsl::parse_str(&source).expect("parses");
            crate::gpu::naga::valid::Validator::new(
                crate::gpu::naga::valid::ValidationFlags::all(),
                crate::gpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .expect("validates");
        }
    }
}
