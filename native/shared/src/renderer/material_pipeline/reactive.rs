//! The sibling a custom translucent material is drawn with in a frame whose TAA or upscaler reads
//! temporal-reactive coverage (temporal_reactive.rs): the material's shader, blending and depth
//! test, with the coverage mask as a second target.
//!
//! In such a frame every submitted custom translucent material needs its sibling, also one without
//! an `fs_reactive` of its own. All of its work (the source's includes, the WGSL, the pipeline) is
//! done by the thread that asks for it first: a prewarm thread (`Renderer::warm_reactive`), or a
//! draw that comes before that. A draw that comes while it is being made waits for that one only.

use super::{expand_material_source, Bucket, MaterialPipeline, OwnedVertexBufferLayout};
use crate::gpu;
use crate::renderer::cor_pipeline::{self, Layout, Vertex};
use crate::renderer::lazy_pipeline::{create_checked, Lazy, Warm, WarmHandle};
use crate::renderer::vertex_formats::MeshPipelinePair;
use std::sync::Arc;

/// What a sibling is made from. It holds no GPU pipeline, and goes once the sibling is made, except
/// for a shader with coverage of its own, which the game may turn off and on.
#[derive(Clone)]
pub(super) struct Recipe {
    pub(super) device: gpu::Device,
    pub(super) source: Source,
    pub(super) layout: Layout,
    pub(super) vertex_buffers: Vec<OwnedVertexBufferLayout>,
    pub(super) hdr_format: gpu::TextureFormat,
    pub(super) depth_format: gpu::TextureFormat,
    pub(super) bucket: Bucket,
    pub(super) reads_scene: bool,
    /// The material was compiled with the vertex stage for meshes skinned round their own centres.
    pub(super) centred: bool,
    pub(super) label: String,
}

#[derive(Clone)]
pub(super) enum Source {
    /// General `compile_material` callers may supply an arbitrary include
    /// overlay; retain its already validated expansion as the safe fallback.
    Expanded(Arc<str>),
    /// The public custom-material API has one synthetic user source plus the
    /// baked library. Retaining only the authored source avoids keeping a full
    /// expanded shader per never-mixed translucent material.
    User(Arc<str>),
}

impl Recipe {
    /// `coverage`: with the shader's `fs_reactive`, united into the mask. Without, `fs_main` with
    /// an empty mask write.
    fn compile(&self, coverage: bool) -> MeshPipelinePair {
        let source = match &self.source {
            Source::Expanded(source) => source.to_string(),
            Source::User(source) => expand_material_source(
                "__user_material.wgsl",
                &[("__user_material.wgsl", source)],
                false,
                self.reads_scene,
            )
            .expect("custom material source was validated by its ordinary pipeline"),
        };
        let shader = cor_pipeline::shader(
            &self.device,
            self.centred.then_some(Vertex::Material),
            gpu::ShaderModuleDescriptor {
                label: Some(&self.label),
                source: gpu::ShaderSource::Wgsl(source.into()),
            },
        );
        let vertex_buffers = self
            .vertex_buffers
            .iter()
            .map(|layout| gpu::VertexBufferLayout {
                array_stride: layout.array_stride,
                step_mode: layout.step_mode,
                attributes: &layout.attributes,
            })
            .collect::<Vec<_>>();
        let additive_blend = gpu::BlendState {
            color: gpu::BlendComponent {
                src_factor: gpu::BlendFactor::One,
                dst_factor: gpu::BlendFactor::One,
                operation: gpu::BlendOperation::Add,
            },
            alpha: gpu::BlendComponent::OVER,
        };
        let color_blend = if self.bucket == Bucket::Additive {
            additive_blend
        } else {
            gpu::BlendState::ALPHA_BLENDING
        };
        let reactive_target = if coverage {
            gpu::ColorTargetState {
                format: gpu::TextureFormat::R8Unorm,
                blend: Some(crate::renderer::temporal_reactive::reactive_union_blend()),
                write_mask: gpu::ColorWrites::RED,
            }
        } else {
            gpu::ColorTargetState {
                format: gpu::TextureFormat::R8Unorm,
                blend: None,
                write_mask: gpu::ColorWrites::empty(),
            }
        };
        let targets = [
            Some(gpu::ColorTargetState {
                format: self.hdr_format,
                blend: Some(color_blend),
                write_mask: gpu::ColorWrites::ALL,
            }),
            Some(reactive_target),
        ];
        let label = self.pipeline_label();
        create_checked(&self.device, Some(&label), || {
            MeshPipelinePair::new(
                &self.device,
                &shader,
                &self.layout,
                &gpu::RenderPipelineDescriptor {
                    label: Some(&label),
                    layout: Some(&self.layout),
                    vertex: gpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        buffers: &vertex_buffers,
                        compilation_options: Default::default(),
                    },
                    fragment: Some(gpu::FragmentState {
                        module: &shader,
                        entry_point: Some(if coverage { "fs_reactive" } else { "fs_main" }),
                        targets: &targets,
                        compilation_options: Default::default(),
                    }),
                    primitive: gpu::PrimitiveState {
                        topology: gpu::PrimitiveTopology::TriangleList,
                        front_face: gpu::FrontFace::Ccw,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(gpu::DepthStencilState {
                        format: self.depth_format,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(gpu::CompareFunction::Less),
                        stencil: gpu::StencilState::default(),
                        bias: gpu::DepthBiasState::default(),
                    }),
                    multisample: gpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        })
    }

    fn pipeline_label(&self) -> String {
        format!("{}_reactive_compatible", self.label)
    }

    /// The sibling, not made yet.
    fn sibling(self, coverage: bool) -> Lazy<MeshPipelinePair> {
        Lazy::from_init(
            self.pipeline_label(),
            Box::new(move || self.compile(coverage)),
        )
    }
}

/// A translucent material's sibling, made or not.
pub(crate) struct ReactiveSibling {
    pair: Lazy<MeshPipelinePair>,
    /// Kept for a shader with its own coverage.
    recipe: Option<Recipe>,
    /// It was given to the prewarm threads.
    started: bool,
}

impl ReactiveSibling {
    pub(super) fn new(recipe: Recipe, writes_reactive: bool) -> Self {
        Self {
            recipe: writes_reactive.then(|| recipe.clone()),
            pair: recipe.sibling(writes_reactive),
            started: false,
        }
    }
}

/// A sibling for the prewarm threads. Of a material whose vertex stage poses its mesh they also
/// make what skinned meshes are drawn with: the 96-byte vertices, and with `centres` the vertex
/// stage for those skinned round their own centres.
struct Ahead {
    pair: Lazy<MeshPipelinePair>,
    poses: bool,
    centres: Option<gpu::ShaderModule>,
}

impl Warm for Ahead {
    fn build(&self) {
        let pair = self.pair.get();
        if self.poses {
            pair.build_skinned(self.centres.as_ref());
        }
    }

    fn is_built(&self) -> bool {
        self.pair.is_built()
            && (!self.poses || self.pair.get().skinned_built(self.centres.is_some()))
    }
}

impl MaterialPipeline {
    /// The sibling, made on this thread unless it is made or being made. `None` for a material
    /// that is not translucent.
    pub(crate) fn reactive_pipeline(&self) -> Option<&MeshPipelinePair> {
        self.reactive.as_ref().map(|sibling| sibling.pair.get())
    }

    pub(crate) fn reactive_pipeline_built(&self) -> bool {
        self.reactive
            .as_ref()
            .is_some_and(|sibling| sibling.pair.is_built())
    }

    /// Before a draw with the sibling: true if this thread had to make it, or to wait for it.
    pub(crate) fn ensure_reactive_pipeline(&self) -> bool {
        self.reactive.is_some()
            && !self.reactive_pipeline_built()
            && self.reactive_pipeline().is_some()
    }

    /// The sibling for the prewarm threads, once.
    pub(crate) fn reactive_to_warm(&mut self) -> Option<WarmHandle> {
        let sibling = self.reactive.as_mut()?;
        if std::mem::replace(&mut sibling.started, true) {
            return None;
        }
        self.reactive_ahead()
    }

    fn reactive_ahead(&self) -> Option<WarmHandle> {
        let sibling = self.reactive.as_ref()?;
        Some(Arc::new(Ahead {
            pair: sibling.pair.clone(),
            poses: self.uses_joint_palette,
            centres: self.skin_module.clone(),
        }))
    }

    /// Whether the sibling is made, or was never given to the prewarm threads. It stays false if
    /// they could not make it: `Prewarming::compiling` tells.
    pub(crate) fn reactive_warmed(&self) -> bool {
        let started = self.reactive.as_ref().is_some_and(|s| s.started);
        !started || self.reactive_ahead().is_some_and(|ahead| ahead.is_built())
    }

    /// The draws write the authored `fs_reactive` coverage: declared by the
    /// shader and not turned off by the game.
    pub(crate) fn writes_coverage(&self) -> bool {
        self.writes_reactive && !self.reactive_muted
    }

    /// Turn the authored coverage off or back on (`Renderer::set_material_reactive`).
    /// The sibling for the other setting is dropped, and one for this setting made ahead of
    /// the next reactive frame, or by its draw.
    pub(crate) fn set_reactive_muted(&mut self, muted: bool) {
        if self.reactive_muted == muted {
            return;
        }
        self.reactive_muted = muted;
        let coverage = self.writes_coverage();
        if let Some(sibling) = &mut self.reactive {
            if let Some(recipe) = &sibling.recipe {
                sibling.pair = recipe.clone().sibling(coverage);
                sibling.started = false;
            }
        }
    }
}
