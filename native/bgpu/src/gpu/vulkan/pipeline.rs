//! Pipeline layouts and pipelines, from cooked SPIR-V.
//!
//! The fixed state is mapped as wgpu-hal maps it, so that a pipeline draws what
//! wgpu's draws: viewport, scissor, blend constants and stencil reference are
//! dynamic; the viewport is set with a negative height (`pass` does that), so
//! clip space keeps its y up as in the WGSL.
//!
//! A render pipeline is made against a render pass object of its targets'
//! formats and sample count; it may then be used in any pass of the same
//! formats, whatever that pass loads and stores.

use super::convert;
use super::group::GroupLayout;
use super::pass::{Attachment, Load, PassShape, Passes, MAX_COLOR_TARGETS};
use ash::vk;
use std::ffi::CString;
use std::sync::Arc;

pub struct PipelineLayout {
    device: ash::Device,
    pub raw: vk::PipelineLayout,
    pub groups: Vec<Arc<GroupLayout>>,
}

impl PipelineLayout {
    pub fn new(device: ash::Device, groups: &[Arc<GroupLayout>]) -> Arc<Self> {
        let raws: Vec<_> = groups.iter().map(|group| group.raw).collect();
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&raws);
        let raw =
            unsafe { device.create_pipeline_layout(&info, None) }.expect("gpu: a pipeline layout");
        Arc::new(Self {
            device,
            raw,
            groups: groups.to_vec(),
        })
    }
}

impl Drop for PipelineLayout {
    fn drop(&mut self) {
        unsafe { self.device.destroy_pipeline_layout(self.raw, None) };
    }
}

/// One cooked entry point.
pub struct Stage<'a> {
    pub words: &'a [u32],
    pub entry_point: &'a str,
}

pub struct RenderPipelineSource<'a> {
    pub label: Option<&'a str>,
    pub layout: &'a Arc<PipelineLayout>,
    pub vertex: Stage<'a>,
    pub fragment: Option<Stage<'a>>,
    pub buffers: &'a [crate::gpu::VertexBufferLayout<'a>],
    pub primitive: crate::gpu::PrimitiveState,
    pub depth_stencil: Option<crate::gpu::DepthStencilState>,
    pub multisample: crate::gpu::MultisampleState,
    pub targets: &'a [Option<crate::gpu::ColorTargetState>],
}

pub struct RenderPipeline {
    device: ash::Device,
    pub raw: vk::Pipeline,
    pub layout: Arc<PipelineLayout>,
    /// It blends with the blend constant (`targets::uses_blend_constant`).
    pub blend_constant: bool,
    /// The aspects it writes (`targets::writes`).
    pub writes: [bool; 2],
}

fn module(device: &ash::Device, words: &[u32]) -> vk::ShaderModule {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    unsafe { device.create_shader_module(&info, None) }.expect("gpu: a shader module")
}

impl RenderPipeline {
    /// `pass_of` gives the pass object for a shape, from the cache. It is asked once and
    /// returns before the driver compiles: the cache's lock is not held over a compile. Held
    /// over it, pipelines compiled one after the other whatever the number of threads, and the
    /// render thread waited for a compile at its next pass.
    pub fn new(
        device: ash::Device,
        pass_of: impl FnOnce(&PassShape) -> vk::RenderPass,
        source: &RenderPipelineSource<'_>,
        depth_formats: convert::DepthFormats,
    ) -> Self {
        // Any pass of these formats will do for making it: this one loads and stores all.
        let compatible = |format| {
            Some(Attachment {
                format,
                load: Load::Load,
                store: true,
                stencil: None,
                depth_layout: None,
            })
        };
        let mut shape = PassShape {
            colors: [None; MAX_COLOR_TARGETS],
            depth: source
                .depth_stencil
                .as_ref()
                .and_then(|d| compatible(depth_formats.format(d.format))),
            samples: source.multisample.count,
        };
        for (slot, target) in shape.colors.iter_mut().zip(source.targets) {
            *slot = target
                .as_ref()
                .and_then(|target| compatible(convert::format(target.format)));
        }
        let pass = pass_of(&shape);

        let vertex_module = module(&device, source.vertex.words);
        let fragment_module = source
            .fragment
            .as_ref()
            .map(|stage| module(&device, stage.words));
        let vertex_name = CString::new(source.vertex.entry_point).expect("an entry point's name");
        let fragment_name = source
            .fragment
            .as_ref()
            .map(|stage| CString::new(stage.entry_point).expect("an entry point's name"));
        let mut stages = vec![vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vertex_module)
            .name(&vertex_name)];
        if let (Some(module), Some(name)) = (fragment_module, &fragment_name) {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(module)
                    .name(name),
            );
        }

        let mut bindings = Vec::with_capacity(source.buffers.len());
        let mut attributes = Vec::new();
        for (index, buffer) in source.buffers.iter().enumerate() {
            bindings.push(
                vk::VertexInputBindingDescription::default()
                    .binding(index as u32)
                    .stride(buffer.array_stride as u32)
                    .input_rate(match buffer.step_mode {
                        crate::gpu::VertexStepMode::Vertex => vk::VertexInputRate::VERTEX,
                        crate::gpu::VertexStepMode::Instance => vk::VertexInputRate::INSTANCE,
                    }),
            );
            for attribute in buffer.attributes {
                attributes.push(
                    vk::VertexInputAttributeDescription::default()
                        .location(attribute.shader_location)
                        .binding(index as u32)
                        .format(convert::vertex_format(attribute.format))
                        .offset(attribute.offset as u32),
                );
            }
        }
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let primitive = &source.primitive;
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(convert::topology(primitive.topology))
            .primitive_restart_enable(primitive.strip_index_format.is_some());
        let mut raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(match primitive.polygon_mode {
                crate::gpu::PolygonMode::Fill => vk::PolygonMode::FILL,
                crate::gpu::PolygonMode::Line => vk::PolygonMode::LINE,
                crate::gpu::PolygonMode::Point => vk::PolygonMode::POINT,
            })
            .front_face(match primitive.front_face {
                crate::gpu::FrontFace::Ccw => vk::FrontFace::COUNTER_CLOCKWISE,
                crate::gpu::FrontFace::Cw => vk::FrontFace::CLOCKWISE,
            })
            .cull_mode(match primitive.cull_mode {
                None => vk::CullModeFlags::NONE,
                Some(crate::gpu::Face::Front) => vk::CullModeFlags::FRONT,
                Some(crate::gpu::Face::Back) => vk::CullModeFlags::BACK,
            })
            .line_width(1.0)
            .depth_clamp_enable(primitive.unclipped_depth);
        let mut depth = vk::PipelineDepthStencilStateCreateInfo::default();
        if let Some(state) = &source.depth_stencil {
            if state.is_depth_enabled() {
                depth = depth
                    .depth_test_enable(true)
                    .depth_write_enable(state.depth_write_enabled.unwrap_or_default())
                    .depth_compare_op(convert::compare(state.depth_compare.unwrap_or_default()));
            }
            if state.stencil.is_enabled() {
                let stencil = &state.stencil;
                // The reference is dynamic (`RenderPass::set_stencil_reference`).
                let face = |face: &crate::gpu::StencilFaceState| {
                    vk::StencilOpState::default()
                        .compare_op(convert::compare(face.compare))
                        .fail_op(convert::stencil_operation(face.fail_op))
                        .depth_fail_op(convert::stencil_operation(face.depth_fail_op))
                        .pass_op(convert::stencil_operation(face.pass_op))
                        .compare_mask(stencil.read_mask)
                        .write_mask(stencil.write_mask)
                };
                depth = depth
                    .stencil_test_enable(true)
                    .front(face(&stencil.front))
                    .back(face(&stencil.back));
            }
            if state.bias.is_enabled() {
                raster = raster
                    .depth_bias_enable(true)
                    .depth_bias_constant_factor(state.bias.constant as f32)
                    .depth_bias_clamp(state.bias.clamp)
                    .depth_bias_slope_factor(state.bias.slope_scale);
            }
        }
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let mask = [
            source.multisample.mask as u32,
            (source.multisample.mask >> 32) as u32,
        ];
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(convert::samples(source.multisample.count))
            .alpha_to_coverage_enable(source.multisample.alpha_to_coverage_enabled)
            .sample_mask(&mask);
        let blends: Vec<_> = source
            .targets
            .iter()
            .map(|target| {
                let Some(target) = target else {
                    return vk::PipelineColorBlendAttachmentState::default();
                };
                let state = vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::from_raw(target.write_mask.bits()));
                match &target.blend {
                    None => state,
                    Some(blend) => state
                        .blend_enable(true)
                        .color_blend_op(convert::blend_operation(blend.color.operation))
                        .src_color_blend_factor(convert::blend_factor(blend.color.src_factor))
                        .dst_color_blend_factor(convert::blend_factor(blend.color.dst_factor))
                        .alpha_blend_op(convert::blend_operation(blend.alpha.operation))
                        .src_alpha_blend_factor(convert::blend_factor(blend.alpha.src_factor))
                        .dst_alpha_blend_factor(convert::blend_factor(blend.alpha.dst_factor)),
                }
            })
            .collect();
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        let dynamic_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .layout(source.layout.raw)
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .rasterization_state(&raster)
            .viewport_state(&viewport)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .render_pass(pass)];
        let made =
            unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) };
        unsafe {
            device.destroy_shader_module(vertex_module, None);
            if let Some(module) = fragment_module {
                device.destroy_shader_module(module, None);
            }
        }
        let raw = match made {
            Ok(pipelines) => pipelines[0],
            Err((_, error)) => panic!("gpu: the pipeline {:?}: {error}", source.label),
        };
        Self {
            device,
            raw,
            layout: source.layout.clone(),
            blend_constant: crate::gpu::targets::uses_blend_constant(source.targets),
            writes: crate::gpu::targets::writes(
                source.depth_stencil.as_ref(),
                source.primitive.cull_mode,
            ),
        }
    }
}

impl Drop for RenderPipeline {
    fn drop(&mut self) {
        unsafe { self.device.destroy_pipeline(self.raw, None) };
    }
}

pub struct ComputePipeline {
    device: ash::Device,
    pub raw: vk::Pipeline,
    pub layout: Arc<PipelineLayout>,
}

impl ComputePipeline {
    pub fn new(
        device: ash::Device,
        label: Option<&str>,
        layout: &Arc<PipelineLayout>,
        stage: &Stage<'_>,
    ) -> Self {
        let shader = module(&device, stage.words);
        let name = CString::new(stage.entry_point).expect("an entry point's name");
        let info = [vk::ComputePipelineCreateInfo::default()
            .layout(layout.raw)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(shader)
                    .name(&name),
            )];
        let made =
            unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &info, None) };
        unsafe { device.destroy_shader_module(shader, None) };
        let raw = match made {
            Ok(pipelines) => pipelines[0],
            Err((_, error)) => panic!("gpu: the compute pipeline {label:?}: {error}"),
        };
        Self {
            device,
            raw,
            layout: layout.clone(),
        }
    }
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        unsafe { self.device.destroy_pipeline(self.raw, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::super::group::{BindGroup, Resource};
    use super::super::pass::FramebufferShape;
    use super::super::record::{RenderPass, Target};
    use super::super::testing::Rig;
    use super::*;

    /// The probe's pass (`probe/probe.wgsl`) through the backend's own objects: a bind group
    /// with a texture and a sampler, a pipeline, a cached pass and framebuffer, the flipped
    /// viewport. The source holds one colour, so every texel of the result is known.
    #[test]
    fn a_pipeline_draws_with_a_bind_group_into_a_cached_pass() {
        let Some(rig) = Rig::try_new() else {
            return;
        };
        let device = &rig.device;
        let size = 8;
        let format = vk::Format::R8G8B8A8_UNORM;
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC;
        let (source, source_memory, source_view) = rig.image(format, size, size, usage);
        let (target, target_memory, target_view) = rig.image(format, size, size, usage);
        let bytes = u64::from(size * size * 4);
        let (out, out_memory) = rig.buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST);
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .expect("a sampler");

        let entry = |binding, ty| crate::gpu::BindGroupLayoutEntry {
            binding,
            visibility: crate::gpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let group_layout = GroupLayout::new(
            device.clone(),
            &[
                // out of order on purpose: the layout sorts
                entry(
                    1,
                    crate::gpu::BindingType::Sampler(crate::gpu::SamplerBindingType::Filtering),
                ),
                entry(
                    0,
                    crate::gpu::BindingType::Texture {
                        sample_type: crate::gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: crate::gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
            ],
        );
        let layout = PipelineLayout::new(device.clone(), &[group_layout.clone()]);
        let sampled = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let group = BindGroup::new(
            group_layout.clone(),
            &[
                (0, Resource::Texture(source_view, sampled)),
                (1, Resource::Sampler(sampler)),
            ],
        );
        let again = BindGroup::new(group_layout.clone(), &[(1, Resource::Sampler(sampler))]);
        assert_ne!(group.raw, again.raw);
        drop(again);

        let words: Vec<u32> = include_bytes!("probe/probe.spv")
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect();
        let mut passes = Passes::new(device.clone());
        let pipeline = RenderPipeline::new(
            device.clone(),
            |shape| passes.render_pass(shape),
            &RenderPipelineSource {
                label: Some("probe"),
                layout: &layout,
                vertex: Stage {
                    words: &words,
                    entry_point: "vs_main",
                },
                fragment: Some(Stage {
                    words: &words,
                    entry_point: "fs_main",
                }),
                buffers: &[],
                primitive: crate::gpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: crate::gpu::MultisampleState::default(),
                targets: &[Some(crate::gpu::TextureFormat::Rgba8Unorm.into())],
            },
            convert::DepthFormats::PREFERRED,
        );

        let mut shape = PassShape {
            colors: [None; MAX_COLOR_TARGETS],
            depth: None,
            samples: 1,
        };
        shape.colors[0] = Some(Attachment {
            format,
            load: Load::Clear,
            store: true,
            stencil: None,
            depth_layout: None,
        });
        let pass = passes.render_pass(&shape);
        let framebuffer_of = |passes: &mut Passes, view| {
            let mut views = [vk::ImageView::null(); MAX_COLOR_TARGETS + 1];
            views[0] = view;
            passes.framebuffer(&FramebufferShape {
                pass,
                views,
                width: size,
                height: size,
                layers: 1,
            })
        };
        let fill = framebuffer_of(&mut passes, source_view);
        // one pass object made for the pipeline (load), one for the passes here (clear)
        assert_eq!(passes.counts(), (2, 1));

        let color = vk::ImageAspectFlags::COLOR;
        let area = vk::Rect2D::default().extent(vk::Extent2D {
            width: size,
            height: size,
        });
        rig.run(|commands| unsafe {
            use vk::ImageLayout as L;
            let begin = |framebuffer, clear: [f32; 4]| {
                let clears = [vk::ClearValue {
                    color: vk::ClearColorValue { float32: clear },
                }];
                device.cmd_begin_render_pass(
                    commands,
                    &vk::RenderPassBeginInfo::default()
                        .render_pass(pass)
                        .framebuffer(framebuffer)
                        .render_area(area)
                        .clear_values(&clears),
                    vk::SubpassContents::INLINE,
                );
            };
            rig.turn(
                commands,
                source,
                color,
                L::UNDEFINED,
                L::COLOR_ATTACHMENT_OPTIMAL,
            );
            rig.turn(
                commands,
                target,
                color,
                L::UNDEFINED,
                L::COLOR_ATTACHMENT_OPTIMAL,
            );
            begin(fill, [0.4, 0.2, 0.8, 1.0]);
            device.cmd_end_render_pass(commands);
            rig.turn(
                commands,
                source,
                color,
                L::COLOR_ATTACHMENT_OPTIMAL,
                sampled,
            );
            {
                // the group before the pipeline, as the renderer may
                let colors = [Some(Target {
                    view: target_view,
                    format,
                    clear: Some(vk::ClearColorValue { float32: [0.0; 4] }),
                    store: true,
                })];
                let mut recorded = RenderPass::begin(
                    device,
                    commands,
                    &mut passes,
                    &colors,
                    None,
                    (size, size, 1),
                    1,
                );
                recorded.set_bind_group(0, &group, &[]);
                recorded.set_pipeline(&pipeline);
                recorded.draw(0..3, 0..1);
            }
            rig.turn(
                commands,
                target,
                color,
                L::COLOR_ATTACHMENT_OPTIMAL,
                L::TRANSFER_SRC_OPTIMAL,
            );
            let region = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(color)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: size,
                    height: size,
                    depth: 1,
                })];
            device.cmd_copy_image_to_buffer(
                commands,
                target,
                L::TRANSFER_SRC_OPTIMAL,
                out,
                &region,
            );
        });
        // rgb * (0.5, 1.75, 0.125) + alpha * 0.01 of (0.4, 0.2, 0.8, 1.0)
        let texels = rig.read(out_memory, bytes as usize);
        let want = [0.21f32, 0.36, 0.11].map(|v| (v * 255.0).round() as i32);
        for texel in texels.chunks(4) {
            for channel in 0..3 {
                let off = (i32::from(texel[channel]) - want[channel]).abs();
                assert!(off <= 1, "a texel is {texel:?}, wanted about {want:?}");
            }
            assert_eq!(texel[3], 255);
        }

        drop((pipeline, group, layout, group_layout));
        passes.destroy();
        unsafe {
            device.destroy_sampler(sampler, None);
            for view in [source_view, target_view] {
                device.destroy_image_view(view, None);
            }
            for image in [source, target] {
                device.destroy_image(image, None);
            }
            device.destroy_buffer(out, None);
            for memory in [source_memory, target_memory, out_memory] {
                device.free_memory(memory, None);
            }
        }
        rig.finish();
    }
}
