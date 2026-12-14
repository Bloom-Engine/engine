//! Shaders, samplers, layouts, bind groups and pipelines: each a record of words the JavaScript
//! side reads once, when the object is made.

use super::super::imports;
use super::core::{self, Handle};
use super::names;
use super::{
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType, BufferBindingType, Device,
    SamplerBindingType, SamplerDescriptor, ShaderModuleDescriptor, ShaderSource,
};
use crate::gpu::{
    BindGroupDescriptor, BindingResource, ComputePipelineDescriptor, PipelineLayoutDescriptor,
    RenderPipelineDescriptor,
};
use std::sync::Arc;

macro_rules! object {
    ($($name:ident),*) => {$(
        #[derive(Debug, Clone, PartialEq, Eq, Hash)]
        pub struct $name(Arc<Handle>);

        impl $name {
            #[inline(always)]
            pub(super) fn handle(&self) -> u32 {
                self.0 .0
            }
        }
    )*};
}

object!(
    ShaderModule,
    Sampler,
    BindGroupLayout,
    BindGroup,
    PipelineLayout,
    RenderPipeline,
    ComputePipeline
);

fn made<T>(handle: u32, object: fn(Arc<Handle>) -> T) -> T {
    object(Arc::new(Handle(handle)))
}

/// A string for a record: where it is and how long.
fn push_text(record: &mut Vec<u32>, text: Option<&str>) {
    let text = text.unwrap_or("");
    record.extend([text.as_ptr() as u32, text.len() as u32]);
}

/// Pipeline constants for a record: how many, then each one's name and its value's two halves.
fn push_constants(record: &mut Vec<u32>, constants: &[(&str, f64)]) {
    record.push(constants.len() as u32);
    for (name, value) in constants {
        let bits = value.to_bits();
        record.extend([
            name.as_ptr() as u32,
            name.len() as u32,
            bits as u32,
            (bits >> 32) as u32,
        ]);
    }
}

impl ComputePipeline {
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        made(
            unsafe { imports::pipeline_bind_group_layout(self.handle(), index) },
            BindGroupLayout,
        )
    }
}

impl RenderPipeline {
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        made(
            unsafe { imports::pipeline_bind_group_layout(self.handle(), index) },
            BindGroupLayout,
        )
    }
}

fn layout_entry(entry: &BindGroupLayoutEntry) -> [u32; 8] {
    let (kind, a, b, c) = match entry.ty {
        BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size,
        } => {
            let ty = match ty {
                BufferBindingType::Uniform => 0,
                BufferBindingType::Storage { read_only: false } => 1,
                BufferBindingType::Storage { read_only: true } => 2,
            };
            (
                0,
                ty,
                has_dynamic_offset as u32,
                min_binding_size.map_or(0, |size| size.get() as u32),
            )
        }
        BindingType::Sampler(ty) => {
            let ty = match ty {
                SamplerBindingType::Filtering => 0,
                SamplerBindingType::NonFiltering => 1,
                SamplerBindingType::Comparison => 2,
            };
            (1, ty, 0, 0)
        }
        BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        } => (
            2,
            names::sample_type(sample_type),
            names::view_dimension(view_dimension),
            multisampled as u32,
        ),
        BindingType::StorageTexture {
            access,
            format,
            view_dimension,
        } => (
            3,
            names::storage_access(access),
            names::format(format),
            names::view_dimension(view_dimension),
        ),
        other => panic!("gpu: the browser has no binding of the kind {other:?}"),
    };
    assert!(
        entry.count.is_none(),
        "gpu: the browser has no arrays of bindings (binding {})",
        entry.binding
    );
    [entry.binding, entry.visibility.bits(), kind, a, b, c, 0, 0]
}

impl Device {
    pub fn create_shader_module(&self, desc: ShaderModuleDescriptor<'_>) -> ShaderModule {
        let ShaderSource::Wgsl(text) = desc.source;
        // Chrome refuses a derivative after a branch on a value that differs between pixels,
        // which the engine's shaders have; naga does not. The directive turns that check off.
        let text = match text.contains("derivative_uniformity") {
            true => text,
            false => format!("diagnostic(off,derivative_uniformity);{text}").into(),
        };
        let (label, label_len) = core::label(desc.label);
        made(
            unsafe { imports::shader_create(text.as_ptr(), text.len(), label, label_len) },
            ShaderModule,
        )
    }

    pub fn create_sampler(&self, desc: &SamplerDescriptor<'_>) -> Sampler {
        let handle = unsafe {
            imports::sampler_create(
                names::address(desc.address_mode_u),
                names::address(desc.address_mode_v),
                names::address(desc.address_mode_w),
                names::filter(desc.mag_filter),
                names::filter(desc.min_filter),
                names::mipmap_filter(desc.mipmap_filter),
                desc.lod_min_clamp,
                desc.lod_max_clamp,
                names::compare(desc.compare),
                desc.anisotropy_clamp as u32,
            )
        };
        made(handle, Sampler)
    }

    pub fn create_bind_group_layout(
        &self,
        desc: &BindGroupLayoutDescriptor<'_>,
    ) -> BindGroupLayout {
        let record: Vec<[u32; 8]> = desc.entries.iter().map(layout_entry).collect();
        made(
            unsafe {
                imports::bind_group_layout_create(record.as_ptr().cast(), record.len() as u32)
            },
            BindGroupLayout,
        )
    }

    pub fn create_bind_group(&self, desc: &BindGroupDescriptor<'_>) -> BindGroup {
        let record: Vec<[u32; 4]> = desc
            .entries
            .iter()
            .map(|entry| match &entry.resource {
                BindingResource::Buffer(part) => [
                    entry.binding,
                    part.buffer.handle(),
                    part.offset as u32,
                    part.size.map_or(0, |size| size.get() as u32),
                ],
                BindingResource::Sampler(sampler) => [entry.binding, sampler.handle(), 0, 0],
                BindingResource::TextureView(view) => [entry.binding, view.handle(), 0, 0],
                other => panic!("gpu: the browser has no binding of the kind {other:?}"),
            })
            .collect();
        made(
            unsafe {
                imports::bind_group_create(
                    desc.layout.handle(),
                    record.as_ptr().cast(),
                    record.len() as u32,
                )
            },
            BindGroup,
        )
    }

    pub fn create_pipeline_layout(&self, desc: &PipelineLayoutDescriptor<'_>) -> PipelineLayout {
        let record: Vec<u32> = desc
            .bind_group_layouts
            .iter()
            .map(|layout| layout.map_or(0, BindGroupLayout::handle))
            .collect();
        made(
            unsafe { imports::pipeline_layout_create(record.as_ptr(), record.len() as u32) },
            PipelineLayout,
        )
    }

    /// The record `render_pipeline_create` of bloom_gpu.js reads, in its order.
    pub fn create_render_pipeline(&self, desc: &RenderPipelineDescriptor<'_>) -> RenderPipeline {
        let mut r: Vec<u32> = Vec::with_capacity(96);
        push_text(&mut r, desc.label);
        r.push(desc.layout.map_or(0, PipelineLayout::handle));
        r.push(desc.vertex.module.handle());
        push_text(&mut r, desc.vertex.entry_point);
        r.push(
            desc.fragment
                .as_ref()
                .map_or(0, |fragment| fragment.module.handle()),
        );
        push_text(
            &mut r,
            desc.fragment
                .as_ref()
                .and_then(|fragment| fragment.entry_point),
        );
        let primitive = &desc.primitive;
        r.extend([
            names::topology(primitive.topology),
            names::front_face(primitive.front_face),
            names::cull(primitive.cull_mode),
            primitive
                .strip_index_format
                .map_or(0, |format| names::index_format(format) + 1),
            desc.multisample.count,
            desc.multisample.mask as u32,
            desc.multisample.alpha_to_coverage_enabled as u32,
        ]);
        r.push(desc.vertex.buffers.len() as u32);
        for buffer in desc.vertex.buffers {
            r.extend([
                buffer.array_stride as u32,
                names::step_mode(buffer.step_mode),
                buffer.attributes.len() as u32,
            ]);
            for attribute in buffer.attributes {
                r.extend([
                    names::vertex_format(attribute.format),
                    attribute.offset as u32,
                    attribute.shader_location,
                ]);
            }
        }
        let targets = desc
            .fragment
            .as_ref()
            .map_or(&[][..], |fragment| fragment.targets);
        r.push(targets.len() as u32);
        for target in targets {
            let Some(target) = target else {
                r.extend([0; 9]);
                continue;
            };
            r.extend([
                names::format(target.format) + 1,
                target.write_mask.bits(),
                target.blend.is_some() as u32,
            ]);
            match &target.blend {
                Some(blend) => r.extend([
                    names::blend_factor(blend.color.src_factor),
                    names::blend_factor(blend.color.dst_factor),
                    names::blend_operation(blend.color.operation),
                    names::blend_factor(blend.alpha.src_factor),
                    names::blend_factor(blend.alpha.dst_factor),
                    names::blend_operation(blend.alpha.operation),
                ]),
                None => r.extend([0; 6]),
            }
        }
        push_constants(&mut r, desc.vertex.compilation_options.constants);
        push_constants(
            &mut r,
            desc.fragment
                .as_ref()
                .map_or(&[], |fragment| fragment.compilation_options.constants),
        );
        match &desc.depth_stencil {
            None => r.push(0),
            Some(depth) => {
                let face = |face: &super::StencilFaceState| {
                    [
                        names::compare(Some(face.compare)),
                        names::stencil_operation(face.fail_op),
                        names::stencil_operation(face.depth_fail_op),
                        names::stencil_operation(face.pass_op),
                    ]
                };
                r.push(names::format(depth.format) + 1);
                r.push(depth.depth_write_enabled.unwrap_or(false) as u32);
                r.push(names::compare(depth.depth_compare));
                r.extend(face(&depth.stencil.front));
                r.extend(face(&depth.stencil.back));
                r.extend([
                    depth.stencil.read_mask,
                    depth.stencil.write_mask,
                    depth.bias.constant as u32,
                    depth.bias.slope_scale.to_bits(),
                    depth.bias.clamp.to_bits(),
                ]);
            }
        }
        made(
            unsafe { imports::render_pipeline_create(r.as_ptr()) },
            RenderPipeline,
        )
    }

    pub fn create_compute_pipeline(&self, desc: &ComputePipelineDescriptor<'_>) -> ComputePipeline {
        let mut constants = Vec::new();
        push_constants(&mut constants, desc.compilation_options.constants);
        let entry = desc.entry_point.unwrap_or("");
        let label = desc.label.unwrap_or("");
        let handle = unsafe {
            imports::compute_pipeline_create(
                desc.layout.map_or(0, PipelineLayout::handle),
                desc.module.handle(),
                entry.as_ptr(),
                entry.len(),
                constants.as_ptr(),
                label.as_ptr(),
                label.len(),
            )
        };
        made(handle, ComputePipeline)
    }
}

/// A pipeline cache. This backend keeps none yet: a descriptor's `cache` is `None`.
#[derive(Clone, Debug)]
pub struct PipelineCache(());
