//! Only a flagged draw regenerates the vertex stage. The ordinary fragment stays intact.
use super::{cor_shader::Kind, *};
use crate::gpu;
use std::ops::Deref;

#[derive(Clone, Copy)]
pub(crate) enum Vertex {
    Scene,
    Layered(bool),
    Refractive(bool),
    LayeredRefractive(bool),
    Fabric(bool),
    Skin,
    Light,
    Hair,
    Shadow(bool),
    Transmitted(bool),
    Material,
}

impl Vertex {
    pub(super) fn source(self) -> String {
        use Vertex::*;
        let (source, kind) = match self {
            Scene => (SCENE_SHADER.to_owned(), Kind::Scene),
            Layered(uv) => (
                layered_pbr_scene::scene_layered_shader_source(SCENE_SHADER, uv),
                Kind::Scene,
            ),
            Refractive(uv) => (
                shaders::scene_refractive_shader_source(
                    SCENE_SHADER,
                    cfg!(fold_scene_inputs),
                    false,
                    uv,
                ),
                Kind::Scene,
            ),
            LayeredRefractive(uv) => (
                layered_pbr_refraction::scene_layered_refractive_shader_source(
                    SCENE_SHADER,
                    cfg!(fold_scene_inputs),
                    false,
                    uv,
                    false,
                ),
                Kind::Scene,
            ),
            Fabric(blend) => {
                let source = fabric_layer::fabric_shader_source(
                    SCENE_SHADER,
                    false,
                    if blend { 2 } else { 0 },
                );
                let source = if blend {
                    fabric_layer::blended(&source)
                } else {
                    source
                };
                (source, Kind::Scene)
            }
            Skin => (skin_profile::skin_shader_source(SCENE_SHADER), Kind::Scene),
            Light => (strand_light::light_shader(SCENE_SHADER), Kind::Scene),
            Hair => (strand_light::hair_shader(SCENE_SHADER), Kind::Scene),
            Shadow(true) => (crate::shadows::skinned_cutout_shader(), Kind::Shadow),
            Shadow(false) => (
                crate::shadows::SHADOW_SHADER_SKINNED.to_owned(),
                Kind::Shadow,
            ),
            Transmitted(uv) => (
                transmitted_shadows::transmitted_shadow_caster_shader_source(uv),
                Kind::Transmitted,
            ),
            Material => unreachable!("materials supply their own vertex module"),
        };
        cor_shader::specialize(&source, kind)
    }

    pub(super) fn module(self, device: &gpu::Device) -> gpu::ShaderModule {
        device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("cor_vertex"),
            source: gpu::ShaderSource::Wgsl(self.source().into()),
        })
    }
}

pub(crate) struct Shader {
    plain: gpu::ShaderModule,
    pub(super) vertex: Option<Vertex>,
}

#[derive(Clone)]
pub(crate) struct Layout {
    plain: gpu::PipelineLayout,
    pub(super) count: u32,
}

impl Deref for Shader {
    type Target = gpu::ShaderModule;
    fn deref(&self) -> &Self::Target {
        &self.plain
    }
}

impl Deref for Layout {
    type Target = gpu::PipelineLayout;
    fn deref(&self) -> &Self::Target {
        &self.plain
    }
}

pub(crate) fn shader(
    device: &gpu::Device,
    vertex: Option<Vertex>,
    desc: gpu::ShaderModuleDescriptor<'_>,
) -> Shader {
    Shader {
        plain: device.create_shader_module(desc),
        vertex,
    }
}
pub(crate) fn layout(device: &gpu::Device, desc: &gpu::PipelineLayoutDescriptor<'_>) -> Layout {
    Layout {
        plain: device.create_pipeline_layout(desc),
        count: desc.bind_group_layouts.len() as u32,
    }
}

pub(super) fn extended(
    device: &gpu::Device,
    plain: &gpu::RenderPipeline,
    count: u32,
    material: bool,
) -> gpu::PipelineLayout {
    let index = if count <= 3 { 1 } else { 3 };
    let groups: Vec<_> = (0..count)
        .map(|i| {
            if i != index {
                plain.get_bind_group_layout(i)
            } else if material {
                material_pipeline::draw_layout(device, true)
            } else {
                joint_pages::joint_layout(device, true)
            }
        })
        .collect();
    device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
        label: Some("cor_layout"),
        bind_group_layouts: &groups.iter().map(Some).collect::<Vec<_>>(),
        immediate_size: 0,
    })
}

pub(super) fn storage(binding: u32, visibility: gpu::ShaderStages) -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
