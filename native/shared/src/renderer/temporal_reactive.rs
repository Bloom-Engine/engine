//! Lazy temporal-reactive coverage for imported transparency, transmission,
//! and custom translucent materials that author an `fs_reactive` entry point.
//!
//! The established TAA, sorted-alpha, refraction, and weighted-OIT pipelines
//! remain untouched. These variants are compiled only after a TAA frame has a
//! visible imported draw whose current color depends on transparency coverage
//! or the current opaque scene behind it. Two are made ahead of that, in the
//! background, once a custom material with coverage is compiled: the TAA pass
//! and the custom materials' siblings (`Renderer::warm_reactive`).

use super::*;
use crate::gpu;

pub(super) const TEMPORAL_REACTIVE_FORMAT: gpu::TextureFormat = gpu::TextureFormat::R8Unorm;

pub(super) fn temporal_reactive_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("BLOOM_TEMPORAL_REACTIVE")
                .unwrap_or_else(|_| "on".to_owned())
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "off" | "false" | "disabled"
        )
    })
}

pub(super) fn temporal_reactive_selected(
    taa_enabled: bool,
    imported_transparency_draw_count: usize,
    custom_reactive_draw: impl FnOnce() -> bool,
    imported_refraction_draw_count: impl FnOnce() -> usize,
) -> bool {
    temporal_reactive_selected_for(
        temporal_reactive_enabled(),
        taa_enabled,
        imported_transparency_draw_count,
        custom_reactive_draw,
        imported_refraction_draw_count,
    )
}

fn temporal_reactive_selected_for(
    feature_enabled: bool,
    taa_enabled: bool,
    imported_transparency_draw_count: usize,
    custom_reactive_draw: impl FnOnce() -> bool,
    imported_refraction_draw_count: impl FnOnce() -> usize,
) -> bool {
    feature_enabled
        && taa_enabled
        && (imported_transparency_draw_count > 0
            || custom_reactive_draw()
            || imported_refraction_draw_count() > 0)
}

pub(super) fn reactive_union_blend() -> gpu::BlendState {
    let union = gpu::BlendComponent {
        src_factor: gpu::BlendFactor::One,
        dst_factor: gpu::BlendFactor::OneMinusSrc,
        operation: gpu::BlendOperation::Add,
    };
    gpu::BlendState {
        color: union,
        alpha: union,
    }
}

pub(super) fn create_taa_bind_group_layout(
    device: &gpu::Device,
    label: &'static str,
    reactive: bool,
) -> gpu::BindGroupLayout {
    let entries = [
        gpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Buffer {
                ty: gpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Float { filterable: true },
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Float { filterable: true },
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Depth,
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 6,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::NonFiltering),
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 7,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Float { filterable: true },
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 8,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
            count: None,
        },
        gpu::BindGroupLayoutEntry {
            binding: 9,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Float { filterable: false },
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
    ];
    if !reactive {
        return device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        });
    }
    let mut reactive_entries = entries.to_vec();
    reactive_entries.push(gpu::BindGroupLayoutEntry {
        binding: 10,
        visibility: gpu::ShaderStages::FRAGMENT,
        ty: gpu::BindingType::Texture {
            sample_type: gpu::TextureSampleType::Float { filterable: true },
            view_dimension: gpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    });
    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &reactive_entries,
    })
}

pub(super) fn taa_reactive_shader_source() -> String {
    let source = TAA_SHADER_WGSL.replacen(
        "@group(0) @binding(9) var history_depth_tex: texture_2d<f32>;",
        "@group(0) @binding(9) var history_depth_tex: texture_2d<f32>;\n\
         @group(0) @binding(10) var reactive_tex: texture_2d<f32>;",
        1,
    );
    assert_ne!(
        source, TAA_SHADER_WGSL,
        "TAA binding declarations changed; reactive injection must be updated"
    );
    let source = source.replacen(
        "    let preserve_reactive_history = false;",
        "    let preserve_reactive_history = true;",
        1,
    );
    let source = source.replacen(
        "    let current_reactive = 0.0;",
        "    // The mask follows the same unjittered current-frame coordinate as\n\
         // the color sample. Coverage is the minimum current-frame weight: a\n\
         // 20% glass layer rejects at least 20% stale history, while fully\n\
         // refractive pixels consume the current result immediately.\n\
         let current_reactive = textureSampleLevel(\n\
             reactive_tex,\n\
             composed_samp,\n\
             clamp(src_uv, vec2<f32>(0.0), vec2<f32>(1.0)),\n\
             0.0,\n\
         ).r;",
        1,
    );
    let source = source.replacen(
        "    let reactive = 0.0;",
        "    // Union current coverage with the prior footprint, both as\n\
         // fractions: a still 20% layer rejects 20% of the history each\n\
         // frame, not all of it. The footprint is rewritten from current\n\
         // coverage every frame, so it cannot extend a trail.\n\
         let reactive = max(current_reactive, history_reactive);",
        1,
    );
    let source = source.replacen(
        "pack_temporal_history(next_history_confidence, 0.0, next_feature_lock)",
        "pack_temporal_history(\n\
             next_history_confidence, current_reactive, next_feature_lock,\n\
         )",
        1,
    );
    assert!(
        source.contains("var reactive_tex")
            && source.contains("history_reactive = temporal_history.reactive")
            && source.contains("current_reactive, next_feature_lock"),
        "reactive TAA shader must declare and persist current/prior coverage"
    );
    source
}

pub(super) fn scene_transparent_reactive_shader_source(base_scene_shader: &str) -> String {
    let mut source = String::with_capacity(base_scene_shader.len() + 900);
    source.push_str(base_scene_shader);
    source.push_str(
        r#"

struct TransparentReactiveOut {
    @location(0) color: vec4<f32>,
    @location(1) reactive: f32,
};

@fragment
fn fs_transparent_scene_reactive(
    in: VertexOutputScene,
    @builtin(front_facing) front_facing: bool,
) -> TransparentReactiveOut {
    let color = shade_main_scene(in, front_facing).color;
    // A material the game marked (`set_material_reactive_profile`) scales its
    // coverage by 1 - cut; the cut is 0, the full alpha, by default.
    let cut = material.uv_transforms[7].w;
    return TransparentReactiveOut(color, clamp(color.a, 0.0, 1.0) * (1.0 - cut));
}
"#,
    );
    source
}

fn scene_refractive_reactive_shader_source(
    base_scene_shader: &str,
    folded_scene_inputs: bool,
    screen_space_reflections: bool,
    secondary_uv: bool,
) -> String {
    let source = scene_refractive_shader_source(
        base_scene_shader,
        folded_scene_inputs,
        screen_space_reflections,
        secondary_uv,
    )
    .replacen(
        "    @location(1) velocity: vec2<f32>,\n};",
        "    @location(1) velocity: vec2<f32>,\n\
         @location(2) reactive: f32,\n\
         };",
        1,
    );
    let source = source.replacen(
        "    return RefractiveSceneOut(vec4<f32>(hdr, 1.0), surface.velocity);",
        "    // Opaque transmission is reactive in proportion to the portion\n\
         // sourced through the current scene/environment. BLEND+transmission\n\
         // composites the complete material response by base alpha, so its\n\
         // full visible contribution is the correct temporal coverage.\n\
         let reactive = select(\n\
             transmission_weight,\n\
             clamp(base_alpha, 0.0, 1.0),\n\
             material.metal_rough.w < 0.0,\n\
         );\n\
         return RefractiveSceneOut(\n\
             vec4<f32>(hdr, 1.0), surface.velocity, reactive,\n\
         );",
        1,
    );
    assert!(
        source.contains("@location(2) reactive"),
        "refractive output changed; reactive injection must be updated"
    );
    source
}

const WEIGHTED_TRANSPARENCY_REACTIVE_RESOLVE_SHADER: &str = r#"
@group(0) @binding(0) var accumulation_tex: texture_2d<f32>;
@group(0) @binding(1) var revealage_tex: texture_2d<f32>;

@vertex
fn vs_weighted_transparency_resolve(
    @builtin(vertex_index) vertex_index: u32,
) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}

struct WeightedReactiveResolveOut {
    @location(0) color: vec4<f32>,
    @location(1) reactive: f32,
};

@fragment
fn fs_weighted_transparency_resolve(
    @builtin(position) position: vec4<f32>,
) -> WeightedReactiveResolveOut {
    let pixel = vec2<i32>(position.xy);
    let accumulation = textureLoad(accumulation_tex, pixel, 0);
    let revealage = clamp(textureLoad(revealage_tex, pixel, 0).r, 0.0, 1.0);
    let opacity = 1.0 - revealage;
    let color = accumulation.rgb / max(accumulation.a, 0.00001);
    let finite_color = select(vec3<f32>(0.0), color, color == color);
    return WeightedReactiveResolveOut(vec4<f32>(finite_color, opacity), opacity);
}
"#;

fn create_taa_reactive_pipeline(
    device: &gpu::Device,
    layout: &gpu::PipelineLayout,
) -> gpu::RenderPipeline {
    let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("taa_reactive_shader"),
        source: gpu::ShaderSource::Wgsl(taa_reactive_shader_source().into()),
    });
    let label = Some("taa_reactive_pipeline");
    lazy_pipeline::create_checked(device, label, || {
        device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label,
            layout: Some(layout),
            vertex: gpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(gpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[
                    Some(gpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    }),
                    Some(gpu::ColorTargetState {
                        format: TAA_DEPTH_HISTORY_FORMAT,
                        blend: None,
                        write_mask: gpu::ColorWrites::RED | gpu::ColorWrites::GREEN,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: gpu::PrimitiveState {
                topology: gpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: gpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: gpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: gpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    })
}

impl Renderer {
    /// Records the TAA pipeline that reads the coverage. The shader's source, its module and the
    /// pipeline are made by the thread that first asks for it: a prewarm thread
    /// (`Renderer::warm_reactive`), or `ensure_taa_reactive_resources` in the frame.
    pub(super) fn record_taa_reactive_resources(&mut self) -> &LazyRenderPipeline {
        let device = &self.device;
        let layout = &mut self.taa_reactive_layout;
        self.taa_reactive_pipeline.get_or_insert_with(|| {
            let group = create_taa_bind_group_layout(device, "taa_reactive_layout", true);
            let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("taa_reactive_pipeline_layout"),
                bind_group_layouts: &[Some(&group)],
                immediate_size: 0,
            });
            *layout = Some(group);
            let device = device.clone();
            LazyRenderPipeline::from_init(
                "taa_reactive_pipeline".to_owned(),
                Box::new(move || create_taa_reactive_pipeline(&device, &pipeline_layout)),
            )
        })
    }

    /// Before the TAA pass of a reactive frame: waits for the pipeline if it is not made yet.
    pub(super) fn ensure_taa_reactive_resources(
        &mut self,
        profiler: &mut crate::profiler::Profiler,
    ) {
        let pipeline = self.record_taa_reactive_resources();
        if !pipeline.is_built() {
            profiler.begin("taa_reactive_pipeline");
            let _ = pipeline.get();
            profiler.end("taa_reactive_pipeline");
            self.created_pipelines(1);
        }
    }

    pub(super) fn ensure_scene_transparent_reactive_resources(&mut self) {
        if self.scene_transparent_reactive_pipeline.is_some() {
            return;
        }
        let source = scene_transparent_reactive_shader_source(&specialized_scene_shader_source(
            self.froxel.is_some(),
            self.shadow_map.virtual_map.requested(),
        ));
        let shader = cor_pipeline::shader(
            &self.device,
            self.material_system
                .centers_enabled
                .then_some(cor_pipeline::Vertex::Scene),
            gpu::ShaderModuleDescriptor {
                label: Some("scene_transparent_reactive_shader"),
                source: gpu::ShaderSource::Wgsl(source.into()),
            },
        );
        let layout = cor_pipeline::layout(
            &self.device,
            &gpu::PipelineLayoutDescriptor {
                label: Some("scene_transparent_reactive_pipeline_layout"),
                bind_group_layouts: &[
                    Some(&self.uniform_3d_layout),
                    Some(&self.lighting_layout),
                    Some(&self.scene_material_layout),
                    Some(&self.joint_layout),
                ],
                immediate_size: 0,
            },
        );
        let create_pipeline = |label: &'static str, cull_mode: Option<gpu::Face>| {
            MeshPipelines::skinnable(
                &self.device,
                &shader,
                &layout,
                &gpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: gpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main_scene"),
                        buffers: &[Vertex3D::desc()],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(gpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_transparent_scene_reactive"),
                        targets: &[
                            Some(gpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: Some(gpu::BlendState::ALPHA_BLENDING),
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: TEMPORAL_REACTIVE_FORMAT,
                                blend: Some(reactive_union_blend()),
                                write_mask: gpu::ColorWrites::RED,
                            }),
                        ],
                        compilation_options: Default::default(),
                    }),
                    primitive: gpu::PrimitiveState {
                        topology: gpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: gpu::FrontFace::Ccw,
                        cull_mode,
                        polygon_mode: gpu::PolygonMode::Fill,
                        unclipped_depth: false,
                        conservative: false,
                    },
                    depth_stencil: Some(gpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(gpu::CompareFunction::LessEqual),
                        stencil: gpu::StencilState::default(),
                        bias: gpu::DepthBiasState::default(),
                    }),
                    multisample: gpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        self.scene_transparent_reactive_pipeline = Some(create_pipeline(
            "scene_transparent_reactive_pipeline",
            Some(gpu::Face::Back),
        ));
        self.scene_transparent_reactive_double_sided_pipeline = Some(create_pipeline(
            "scene_transparent_reactive_double_sided_pipeline",
            None,
        ));
        self.created_pipelines(2);
    }

    pub(super) fn ensure_scene_refraction_reactive_resources(&mut self) {
        if self.scene_refractive_reactive_pipeline.is_some() {
            return;
        }
        self.ensure_scene_refraction_resources();
        let material_layout = self
            .scene_refractive_material_layout
            .as_ref()
            .expect("ordinary imported-refraction resources initialize first");
        #[cfg(fold_scene_inputs)]
        let screen_space_reflections = false;
        #[cfg(not(fold_scene_inputs))]
        let screen_space_reflections = self.scene_refractive_inputs_layout.is_some();
        let source = scene_refractive_reactive_shader_source(
            &specialized_scene_shader_source(
                self.froxel.is_some(),
                self.shadow_map.virtual_map.requested(),
            ),
            cfg!(fold_scene_inputs),
            screen_space_reflections,
            false,
        );
        let shader = cor_pipeline::shader(
            &self.device,
            self.material_system
                .centers_enabled
                .then_some(cor_pipeline::Vertex::Refractive(false)),
            gpu::ShaderModuleDescriptor {
                label: Some("scene_refractive_reactive_shader"),
                source: gpu::ShaderSource::Wgsl(source.into()),
            },
        );
        #[cfg(fold_scene_inputs)]
        let bind_group_layouts = vec![
            Some(&self.uniform_3d_layout),
            Some(&self.lighting_layout),
            Some(material_layout),
            Some(&self.joint_layout),
        ];
        #[cfg(not(fold_scene_inputs))]
        let bind_group_layouts = vec![
            Some(&self.uniform_3d_layout),
            Some(&self.lighting_layout),
            Some(material_layout),
            Some(&self.joint_layout),
            Some(
                self.scene_refractive_inputs_layout
                    .as_ref()
                    .unwrap_or(&self.material_system.layouts.scene_inputs),
            ),
        ];
        let layout = cor_pipeline::layout(
            &self.device,
            &gpu::PipelineLayoutDescriptor {
                label: Some("scene_refractive_reactive_pipeline_layout"),
                bind_group_layouts: &bind_group_layouts,
                immediate_size: 0,
            },
        );
        let create_pipeline = |label: &'static str, cull_mode: Option<gpu::Face>| {
            MeshPipelines::skinnable(
                &self.device,
                &shader,
                &layout,
                &gpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: gpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main_scene"),
                        buffers: &[Vertex3D::desc()],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(gpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_refractive_scene"),
                        targets: &[
                            Some(gpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: VELOCITY_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: TEMPORAL_REACTIVE_FORMAT,
                                blend: Some(reactive_union_blend()),
                                write_mask: gpu::ColorWrites::RED,
                            }),
                        ],
                        compilation_options: Default::default(),
                    }),
                    primitive: gpu::PrimitiveState {
                        topology: gpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: gpu::FrontFace::Ccw,
                        cull_mode,
                        polygon_mode: gpu::PolygonMode::Fill,
                        unclipped_depth: false,
                        conservative: false,
                    },
                    depth_stencil: Some(gpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(gpu::CompareFunction::LessEqual),
                        stencil: gpu::StencilState::default(),
                        bias: gpu::DepthBiasState::default(),
                    }),
                    multisample: gpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        self.scene_refractive_reactive_pipeline = Some(create_pipeline(
            "scene_refractive_reactive_pipeline",
            Some(gpu::Face::Back),
        ));
        self.scene_refractive_reactive_double_sided_pipeline = Some(create_pipeline(
            "scene_refractive_reactive_double_sided_pipeline",
            None,
        ));
        self.created_pipelines(2);
        if self.scene_refractive_uv1_pipeline.is_some() {
            self.ensure_scene_refraction_reactive_uv1_resources();
        }
    }

    pub(super) fn ensure_scene_refraction_reactive_uv1_resources(&mut self) {
        if self.scene_refractive_reactive_uv1_pipeline.is_some() {
            return;
        }
        self.ensure_scene_refraction_uv1_resources();
        if self.scene_refractive_reactive_pipeline.is_none() {
            self.ensure_scene_refraction_reactive_resources();
            return;
        }
        let material_layout = self
            .scene_refractive_material_layout
            .as_ref()
            .expect("ordinary imported-refraction resources initialize first");
        #[cfg(fold_scene_inputs)]
        let screen_space_reflections = false;
        #[cfg(not(fold_scene_inputs))]
        let screen_space_reflections = self.scene_refractive_inputs_layout.is_some();
        let source = scene_refractive_reactive_shader_source(
            &specialized_scene_shader_source(
                self.froxel.is_some(),
                self.shadow_map.virtual_map.requested(),
            ),
            cfg!(fold_scene_inputs),
            screen_space_reflections,
            true,
        );
        let shader = cor_pipeline::shader(
            &self.device,
            self.material_system
                .centers_enabled
                .then_some(cor_pipeline::Vertex::Refractive(true)),
            gpu::ShaderModuleDescriptor {
                label: Some("scene_refractive_reactive_uv1_shader"),
                source: gpu::ShaderSource::Wgsl(source.into()),
            },
        );
        #[cfg(fold_scene_inputs)]
        let bind_group_layouts = vec![
            Some(&self.uniform_3d_layout),
            Some(&self.lighting_layout),
            Some(material_layout),
            Some(&self.joint_layout),
        ];
        #[cfg(not(fold_scene_inputs))]
        let bind_group_layouts = vec![
            Some(&self.uniform_3d_layout),
            Some(&self.lighting_layout),
            Some(material_layout),
            Some(&self.joint_layout),
            Some(
                self.scene_refractive_inputs_layout
                    .as_ref()
                    .unwrap_or(&self.material_system.layouts.scene_inputs),
            ),
        ];
        let layout = cor_pipeline::layout(
            &self.device,
            &gpu::PipelineLayoutDescriptor {
                label: Some("scene_refractive_reactive_uv1_pipeline_layout"),
                bind_group_layouts: &bind_group_layouts,
                immediate_size: 0,
            },
        );
        let vertex_layouts = [Vertex3D::desc(), secondary_uv_desc()];
        let create_pipeline = |label: &'static str, cull_mode: Option<gpu::Face>| {
            MeshPipelines::skinnable(
                &self.device,
                &shader,
                &layout,
                &gpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: gpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main_scene"),
                        buffers: &vertex_layouts,
                        compilation_options: Default::default(),
                    },
                    fragment: Some(gpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_refractive_scene"),
                        targets: &[
                            Some(gpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: VELOCITY_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: TEMPORAL_REACTIVE_FORMAT,
                                blend: Some(reactive_union_blend()),
                                write_mask: gpu::ColorWrites::RED,
                            }),
                        ],
                        compilation_options: Default::default(),
                    }),
                    primitive: gpu::PrimitiveState {
                        topology: gpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: gpu::FrontFace::Ccw,
                        cull_mode,
                        polygon_mode: gpu::PolygonMode::Fill,
                        unclipped_depth: false,
                        conservative: false,
                    },
                    depth_stencil: Some(gpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(gpu::CompareFunction::LessEqual),
                        stencil: gpu::StencilState::default(),
                        bias: gpu::DepthBiasState::default(),
                    }),
                    multisample: gpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        self.scene_refractive_reactive_uv1_pipeline = Some(create_pipeline(
            "scene_refractive_reactive_uv1_pipeline",
            Some(gpu::Face::Back),
        ));
        self.scene_refractive_reactive_uv1_double_sided_pipeline = Some(create_pipeline(
            "scene_refractive_reactive_uv1_double_sided_pipeline",
            None,
        ));
        self.created_pipelines(2);
    }

    pub(super) fn ensure_weighted_transparency_reactive_resources(&mut self) {
        if self
            .weighted_transparency_reactive_resolve_pipeline
            .is_some()
        {
            return;
        }
        self.ensure_weighted_transparency_resources();
        let shader = self
            .device
            .create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("weighted_transparency_reactive_resolve_shader"),
                source: gpu::ShaderSource::Wgsl(
                    WEIGHTED_TRANSPARENCY_REACTIVE_RESOLVE_SHADER.into(),
                ),
            });
        let layout = self
            .device
            .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("weighted_transparency_reactive_resolve_pipeline_layout"),
                bind_group_layouts: &[Some(
                    self.weighted_transparency_resolve_layout
                        .as_ref()
                        .expect("ordinary weighted resolve layout initializes first"),
                )],
                immediate_size: 0,
            });
        self.weighted_transparency_reactive_resolve_pipeline = Some(
            self.device
                .create_render_pipeline(&gpu::RenderPipelineDescriptor {
                    label: Some("weighted_transparency_reactive_resolve_pipeline"),
                    layout: Some(&layout),
                    vertex: gpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_weighted_transparency_resolve"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(gpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_weighted_transparency_resolve"),
                        targets: &[
                            Some(gpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: Some(gpu::BlendState::ALPHA_BLENDING),
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: TEMPORAL_REACTIVE_FORMAT,
                                blend: Some(reactive_union_blend()),
                                write_mask: gpu::ColorWrites::RED,
                            }),
                        ],
                        compilation_options: Default::default(),
                    }),
                    primitive: gpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: gpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                }),
        );
        self.created_pipelines(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_reactive_shader_variants_parse() {
        for source in [
            taa_reactive_shader_source(),
            scene_transparent_reactive_shader_source(SCENE_SHADER),
            scene_refractive_reactive_shader_source(SCENE_SHADER, false, false, false),
            scene_refractive_reactive_shader_source(SCENE_SHADER, false, true, false),
            scene_refractive_reactive_shader_source(SCENE_SHADER, true, false, false),
            scene_refractive_reactive_shader_source(SCENE_SHADER, false, false, true),
            scene_refractive_reactive_shader_source(SCENE_SHADER, false, true, true),
            scene_refractive_reactive_shader_source(SCENE_SHADER, true, false, true),
            WEIGHTED_TRANSPARENCY_REACTIVE_RESOLVE_SHADER.to_owned(),
        ] {
            gpu::naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("reactive WGSL failed: {error}"));
        }
    }

    #[test]
    fn established_shader_sources_do_not_gain_reactive_bindings_or_outputs() {
        assert!(!TAA_SHADER_WGSL.contains("reactive_tex"));
        assert!(!SCENE_SHADER.contains("TransparentReactiveOut"));
        assert!(!WEIGHTED_TRANSPARENCY_RESOLVE_SHADER.contains("reactive"));
    }

    #[test]
    fn selection_requires_taa_and_a_visible_reactive_contributor() {
        assert!(!temporal_reactive_selected_for(
            false,
            true,
            1,
            || panic!("disabled feature must not scan custom materials"),
            || { panic!("disabled feature must not scan refraction") }
        ));
        assert!(!temporal_reactive_selected_for(
            true,
            false,
            1,
            || panic!("TAA-off path must not scan custom materials"),
            || { panic!("TAA-off path must not scan refraction") }
        ));
        assert!(!temporal_reactive_selected_for(
            true,
            true,
            0,
            || false,
            || 0
        ));
        assert!(temporal_reactive_selected_for(
            true,
            true,
            1,
            || { panic!("visible BLEND must short-circuit the custom-material scan") },
            || { panic!("visible BLEND must short-circuit the refraction scan") }
        ));
        assert!(temporal_reactive_selected_for(
            true,
            true,
            0,
            || true,
            || { panic!("custom reactive draw must short-circuit the refraction scan") }
        ));
        assert!(temporal_reactive_selected_for(
            true,
            true,
            0,
            || false,
            || 1
        ));
    }
}
