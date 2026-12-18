//! Build the ordinary scene pipelines again only when a model first needs variants.
use super::*;
use crate::gpu;

pub(super) fn shaders(
    device: &gpu::Device,
    clustered: bool,
    virtual_map: bool,
    enabled: bool,
) -> (cor_pipeline::Shader, gpu::ShaderModule, String) {
    let scene_shader_source = specialized_scene_shader_source_from(
        mobile_shading::scene_shader(SCENE_SHADER),
        clustered,
        virtual_map,
    );
    // SH-055 — a second module for the PREPASSED pipeline with the cutout
    // `discard` stripped (between the //PREPASS_STRIP markers in core.rs).
    // The prepassed pipeline runs depth_write=false + Equal against the
    // prepass's exact depths, so the discard is semantically redundant
    // there — but its mere presence in the shader disables Adreno
    // LRZ/early-Z for the draw, which defeated EN-044's whole point on
    // mobile: every overlapping canopy card shaded the full lighting
    // shader (~250 ms/frame measured on a Pixel 4a at render scale 0.5).
    let scene_shader_prepassed_source =
        layered_pbr_scene::strip_prepassed_discard(&scene_shader_source);
    // #28 derives the indirect scene shader from this exact post-froxel /
    // post-diagnostic source so both paths execute identical lighting.
    let gpu_scene_shader_source = scene_shader_source.to_string();
    let scene_shader = cor_pipeline::shader(
        &device,
        enabled.then_some(cor_pipeline::Vertex::Scene),
        gpu::ShaderModuleDescriptor {
            label: Some("scene_shader"),
            source: gpu::ShaderSource::Wgsl(scene_shader_source),
        },
    );
    let scene_shader_prepassed = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("scene_shader_prepassed"),
        source: gpu::ShaderSource::Wgsl(scene_shader_prepassed_source.into()),
    });
    (
        scene_shader,
        scene_shader_prepassed,
        gpu_scene_shader_source,
    )
}

pub(super) struct Pipelines {
    pub(super) skin_fade_pipelines: [vertex_formats::LeafPipelines; 2],
    pub(super) scene_pipeline_layout: cor_pipeline::Layout,
    pub(super) scene_pipeline: vertex_formats::LeafPipelines,
    pub(super) scene_pipeline_full: vertex_formats::LeafPipelines,
    pub(super) scene_transparent_pipeline: MeshPipelines,
    pub(super) scene_transparent_pipeline_full: MeshPipelines,
    pub(super) scene_transparent_double_sided_pipeline: MeshPipelines,
    pub(super) scene_transparent_double_sided_pipeline_full: MeshPipelines,
    pub(super) scene_depth_pipeline: MeshPipelines,
    pub(super) scene_depth_opaque_pipeline: MeshPipelines,
    pub(super) scene_pipeline_prepassed: vertex_formats::LeafPipelines,
    pub(super) scene_pipeline_prepassed_full: vertex_formats::LeafPipelines,
    pub(super) scene_node_pipeline_prepassed: vertex_formats::LeafPipelines,
}

pub(super) fn pipelines(
    device: &gpu::Device,
    uniform_3d_layout: &gpu::BindGroupLayout,
    lighting_layout: &gpu::BindGroupLayout,
    scene_material_layout: &gpu::BindGroupLayout,
    joint_layout: &gpu::BindGroupLayout,
    scene_shader: &cor_pipeline::Shader,
    scene_shader_prepassed: &gpu::ShaderModule,
    source: &str,
) -> Pipelines {
    let scene_pipeline_layout = cor_pipeline::layout(
        &device,
        &gpu::PipelineLayoutDescriptor {
            label: Some("scene_pipeline_layout"),
            bind_group_layouts: &[
                Some(&uniform_3d_layout),
                Some(&lighting_layout),
                Some(&scene_material_layout),
                Some(&joint_layout),
            ],
            immediate_size: 0,
        },
    );
    let ((scene_pipeline, scene_pipeline_full), skin_fade_pipelines) = skin_lod::scene_pipelines(
        device,
        source,
        scene_shader,
        &scene_pipeline_layout,
        &gpu::RenderPipelineDescriptor {
            label: Some("scene_pipeline"),
            layout: Some(&scene_pipeline_layout),
            vertex: gpu::VertexState {
                module: &scene_shader,
                entry_point: Some("vs_main_scene"),
                buffers: &[Vertex3D::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(gpu::FragmentState {
                module: &scene_shader,
                entry_point: Some("fs_main_scene"),
                // SH-055 — `lean_mrt` (Android): see pipeline_3d's comment above.
                #[cfg(lean_mrt)]
                targets: &[
                    Some(gpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(gpu::BlendState::ALPHA_BLENDING),
                        write_mask: gpu::ColorWrites::ALL,
                    }),
                    None,
                    Some(gpu::ColorTargetState {
                        format: VELOCITY_FORMAT,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    }),
                    None,
                ],
                #[cfg(not(lean_mrt))]
                targets: &skin_scattering::main_pass_targets(Some(gpu::BlendState::ALPHA_BLENDING)),
                compilation_options: Default::default(),
            }),
            primitive: gpu::PrimitiveState {
                topology: gpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: gpu::FrontFace::Ccw,
                cull_mode: Some(gpu::Face::Back),
                polygon_mode: gpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(gpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(gpu::CompareFunction::Less),
                stencil: gpu::StencilState::default(),
                bias: gpu::DepthBiasState::default(),
            }),
            multisample: gpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        },
    );

    let create_scene_transparent_pipeline = |label: &'static str, cull_mode: Option<gpu::Face>| {
        surface_profile::variants(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&scene_pipeline_layout),
                vertex: gpu::VertexState {
                    module: &scene_shader,
                    entry_point: Some("vs_main_scene"),
                    buffers: &[Vertex3D::desc()],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &scene_shader,
                    entry_point: Some("fs_transparent_scene"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(gpu::BlendState::ALPHA_BLENDING),
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            |d, desc| MeshPipelines::skinnable(d, &scene_shader, &scene_pipeline_layout, desc),
        )
    };
    let (scene_transparent_pipeline, scene_transparent_pipeline_full) =
        create_scene_transparent_pipeline("scene_transparent_pipeline", Some(gpu::Face::Back));
    let (scene_transparent_double_sided_pipeline, scene_transparent_double_sided_pipeline_full) =
        create_scene_transparent_pipeline("scene_transparent_double_sided_pipeline", None);

    // EN-044 — depth prepass pipeline. Identical layout and vertex stage to
    // scene_pipeline (the wind must displace the same way, or the depths would
    // not match); no colour targets, and a fragment stage that only honours the
    // alpha cutout. Cheap: one depth write per fragment, no MRT, no lighting.
    let scene_depth_pipeline = scene_pass::create_scene_depth_pipeline(
        &device,
        &scene_pipeline_layout,
        &scene_shader,
        "scene_depth_prepass_pipeline",
        false,
        None,
        true,
    );
    // The same for meshes with no cutout: see fs_depth_prepass_opaque.
    let scene_depth_opaque_pipeline = scene_pass::create_scene_depth_pipeline(
        &device,
        &scene_pipeline_layout,
        &scene_shader,
        "scene_depth_prepass_opaque_pipeline",
        false,
        None,
        false,
    );

    // EN-044 — the cached-model pipeline for the PREPASSED path.
    //
    // depth_write is OFF, and that is the entire point. A fragment shader that
    // can `discard` (alpha-cutout foliage) combined with depth WRITES forces the
    // hardware into late-Z: it cannot know whether to write depth until the
    // shader has run, so it runs the shader for every fragment, occluded or not.
    // That is why simply priming depth changed nothing — the prepass cost 1.4 ms
    // and saved zero.
    //
    // Take the writes away (the prepass already stored the exact depth) and the
    // hardware is free to early-Z *test*, which throws out the occluded leaves
    // before the 5-target MRT shader ever runs. `Equal` because the visible
    // surface's depth is bit-identical to what the prepass wrote — same vertex
    // stage, same uniforms, same wind.
    //
    // scene_pipeline (Less, write) stays for the retained scene-graph nodes
    // the prepass does not draw (SceneNode::depth_prepassed).
    //
    // The retained scene nodes take the back-face-culled variant, like
    // scene_pipeline: their prepass culls the same faces.
    let create_scene_pipeline_prepassed = |label: &'static str, cull_mode: Option<gpu::Face>| {
        surface_profile::variants(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&scene_pipeline_layout),
                vertex: gpu::VertexState {
                    // Original module for the vertex stage — EN-044's prepass/main
                    // depth bit-exactness must not depend on the fragment strip.
                    module: &scene_shader,
                    entry_point: Some("vs_main_scene"),
                    buffers: &[Vertex3D::desc()],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    // SH-055 — discard-free variant so Adreno keeps LRZ/early-Z
                    // (see scene_shader_prepassed above). Depth is Equal-tested
                    // against the prepass, so cutout shape is preserved exactly.
                    module: &scene_shader_prepassed,
                    entry_point: Some("fs_main_scene"),
                    // SH-055 — `lean_mrt` (Android): see pipeline_3d's comment above.
                    #[cfg(lean_mrt)]
                    targets: &[
                        Some(gpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: Some(gpu::BlendState::ALPHA_BLENDING),
                            write_mask: gpu::ColorWrites::ALL,
                        }),
                        None,
                        Some(gpu::ColorTargetState {
                            format: VELOCITY_FORMAT,
                            blend: None,
                            write_mask: gpu::ColorWrites::ALL,
                        }),
                        None,
                    ],
                    #[cfg(not(lean_mrt))]
                    targets: &skin_scattering::main_pass_targets(Some(
                        gpu::BlendState::ALPHA_BLENDING,
                    )),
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
                    depth_compare: Some(gpu::CompareFunction::Equal),
                    stencil: gpu::StencilState::default(),
                    bias: gpu::DepthBiasState::default(),
                }),
                multisample: gpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
            |d, desc| {
                vertex_formats::LeafPipelines::skinnable(
                    d,
                    &scene_shader,
                    &scene_pipeline_layout,
                    desc,
                )
            },
        )
    };
    let (scene_pipeline_prepassed, scene_pipeline_prepassed_full) =
        create_scene_pipeline_prepassed("scene_pipeline_prepassed", None);
    let scene_node_pipeline_prepassed =
        create_scene_pipeline_prepassed("scene_node_pipeline_prepassed", Some(gpu::Face::Back)).1;

    Pipelines {
        skin_fade_pipelines,
        scene_pipeline_layout,
        scene_pipeline,
        scene_pipeline_full,
        scene_transparent_pipeline,
        scene_transparent_pipeline_full,
        scene_transparent_double_sided_pipeline,
        scene_transparent_double_sided_pipeline_full,
        scene_depth_pipeline,
        scene_depth_opaque_pipeline,
        scene_pipeline_prepassed,
        scene_pipeline_prepassed_full,
        scene_node_pipeline_prepassed,
    }
}

impl Renderer {
    // A material or pass may have been used long before the first flagged import.
    pub(super) fn enable_center_pipelines(&mut self) {
        self.material_system.centers_enabled = true;
        let (shader, prepassed, source) = shaders(
            &self.device,
            self.froxel.is_some(),
            self.shadow_map.virtual_map.requested(),
            true,
        );
        let mut p = pipelines(
            &self.device,
            &self.uniform_3d_layout,
            &self.lighting_layout,
            &self.scene_material_layout,
            &self.joint_layout,
            &shader,
            &prepassed,
            &source,
        );
        if self.detailed_surface {
            std::mem::swap(&mut p.scene_pipeline, &mut p.scene_pipeline_full);
            std::mem::swap(
                &mut p.scene_pipeline_prepassed,
                &mut p.scene_pipeline_prepassed_full,
            );
            std::mem::swap(
                &mut p.scene_transparent_pipeline,
                &mut p.scene_transparent_pipeline_full,
            );
            std::mem::swap(
                &mut p.scene_transparent_double_sided_pipeline,
                &mut p.scene_transparent_double_sided_pipeline_full,
            );
        }
        self.skin_fade_pipelines = p.skin_fade_pipelines;
        self.scene_pipeline = p.scene_pipeline;
        self.scene_pipeline_prepassed = p.scene_pipeline_prepassed;
        self.scene_transparent_pipeline = p.scene_transparent_pipeline;
        self.scene_transparent_double_sided_pipeline = p.scene_transparent_double_sided_pipeline;
        let other = &mut self.alternate_surface_passes;
        other.opaque = p.scene_pipeline_full;
        other.prepassed = p.scene_pipeline_prepassed_full;
        other.transparent = p.scene_transparent_pipeline_full;
        other.double_sided = p.scene_transparent_double_sided_pipeline_full;
        self.scene_depth_pipeline = p.scene_depth_pipeline;
        self.scene_depth_opaque_pipeline = p.scene_depth_opaque_pipeline;
        #[cfg(not(target_arch = "wasm32"))]
        if self.scene_depth_visibility_pipeline.is_some() {
            self.scene_depth_visibility_pipeline = Some(scene_pass::create_scene_depth_pipeline(
                &self.device,
                &p.scene_pipeline_layout,
                &shader,
                "scene_depth_visibility_prepass_pipeline",
                true,
                None,
                true,
            ));
        }
        let sm = &mut self.shadow_map;
        [sm.pipeline_skinned, sm.pipeline_skinned_cutout] = crate::shadows::skin_pipelines(
            &self.device,
            Vertex3D::desc(),
            &self.joint_layout,
            &sm.uniform_layout,
            &sm.cutout_tex_layout,
            true,
        );
        if let Some(resources) = &mut self.transmitted_shadow_resources {
            resources.enable_centers(&self.device);
        }
        if self.character_tile_pipelines.take().is_some() {
            self.ensure_character_tile_pipelines();
        }
        self.refresh_skin_profiles();
        self.fabric_layer.reset_pipelines();
        self.strand_light.reset_pipelines();
        self.scene_iridescence_ssr_resources = None;
        self.refresh_layered_pipelines();
        if self.scene_transparent_reactive_pipeline.take().is_some() {
            self.ensure_scene_transparent_reactive_resources();
        }
        if self.scene_weighted_transparent_pipeline.take().is_some() {
            self.ensure_weighted_transparency_resources();
        }
        if self.scene_refractive_pipeline.take().is_some() {
            self.ensure_scene_refraction_resources();
            if self.scene_refractive_uv1_pipeline.take().is_some() {
                self.ensure_scene_refraction_uv1_resources();
            }
            self.scene_refractive_reactive_uv1_pipeline = None;
            if self.scene_refractive_reactive_pipeline.take().is_some() {
                self.ensure_scene_refraction_reactive_resources();
            }
            self.refresh_layered_refraction();
        }
        self.prewarm_signature = u64::MAX;
    }
}
