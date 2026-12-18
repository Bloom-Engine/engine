//! Keep the ordinary modules and layouts. Only a CoR draw asks for their siblings.
use super::{cor_shader, lazy_pipeline::Lazy};
use crate::gpu;
use std::ops::Deref;

pub(crate) struct Variants<T> {
    plain: T,
    pub(super) cor: Lazy<T>,
}
pub(crate) type Shader = Variants<gpu::ShaderModule>;
pub(crate) type Layout = Variants<gpu::PipelineLayout>;

impl<T> Deref for Variants<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.plain
    }
}

pub(crate) fn shader(device: &gpu::Device, desc: gpu::ShaderModuleDescriptor<'_>) -> Shader {
    let source = match &desc.source {
        gpu::ShaderSource::Wgsl(source) => source.to_string(),
        #[allow(unreachable_patterns)]
        _ => unreachable!("skinning requires WGSL"),
    };
    let plain = device.create_shader_module(desc);
    let device = device.clone();
    let cor = Lazy::from_init(
        "cor_shader".into(),
        Box::new(move || {
            device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("cor_shader"),
                source: gpu::ShaderSource::Wgsl(cor_shader::specialize(&source).into()),
            })
        }),
    );
    Shader { plain, cor }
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

pub(crate) fn layout(device: &gpu::Device, desc: &gpu::PipelineLayoutDescriptor<'_>) -> Layout {
    make_layout(device, desc, false)
}

pub(super) fn make_layout(
    device: &gpu::Device,
    desc: &gpu::PipelineLayoutDescriptor<'_>,
    material: bool,
) -> Layout {
    let plain = device.create_pipeline_layout(desc);
    let mut groups: Vec<_> = desc.bind_group_layouts.iter().map(|g| g.cloned()).collect();
    let device = device.clone();
    let cor = Lazy::from_init(
        "cor_layout".into(),
        Box::new(move || {
            let index = if groups.len() == 2 { 1 } else { 3 };
            groups[index] = Some(if material {
                super::material_pipeline::draw_layout(&device, true)
            } else {
                super::joint_pages::joint_layout(&device, true)
            });
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("cor_layout"),
                bind_group_layouts: &groups.iter().map(Option::as_ref).collect::<Vec<_>>(),
                immediate_size: 0,
            })
        }),
    );
    Layout { plain, cor }
}
