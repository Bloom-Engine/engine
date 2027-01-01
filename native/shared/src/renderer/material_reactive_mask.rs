//! Opaque and alpha-cut materials in the platform upscaler's reactive mask
//! (docs/temporal-reactive-coverage.md, "Opaque and cut-out materials").
//!
//! A temporal upscaler keeps old frames on thin cut-out detail such as leaf
//! cards, and they smear while the camera moves. A game marks such materials
//! with a value (`set_material_reactive_value` for glTF materials by name
//! suffix, an authored `fs_reactive_mask` for custom opaque materials), and this
//! pass draws them a second time, after the translucent pass and just before the
//! upscale, into the mask the upscaler reads:
//!
//! - **What it draws:** only the marked draws, through the main pass's vertex
//!   stage and the depth prepass's alpha cut (`fs_material_reactive` is
//!   `fs_depth_prepass` returning the value), with a `LessEqual` test against the
//!   finished depth buffer and no depth write. So the value lands only on the
//!   texels that survive the cut and are in front.
//! - **Where:** into the translucent pass's `transparency-reactive` on frames
//!   that have it (max blend, so either source can raise a pixel), else into a
//!   render-size R8 mask of its own, cleared each frame it draws.
//! - **When:** only with the platform upscaler in use on a device that takes a
//!   mask. With no value set anywhere the pass is not recorded and nothing is
//!   made: one emptiness check a frame. Engine TAA does not read it.

use super::*;
use crate::gpu;
use material_reactive::REACTIVE_VALUE_ROW;

/// The pipeline and target, made on the first frame that draws.
#[derive(Default)]
pub(super) struct MaskPass {
    pipeline: Option<MeshPipelines>,
    /// The mask for frames without the translucent pass's, and its size.
    target: Option<(gpu::Texture, [u32; 2])>,
    /// Marked draws written last frame (glTF and custom), for tests and stats.
    draws: u32,
    /// Whether last frame's mask was this pass's own target.
    own_target_used: bool,
}

impl MaskPass {
    /// This pass's own mask, when last frame used it.
    pub(super) fn own_target(&self) -> Option<&gpu::Texture> {
        self.own_target_used
            .then_some(self.target.as_ref().map(|(texture, _)| texture))
            .flatten()
    }
}

const PREPASS_HEAD: &str = "@fragment\nfn fs_depth_prepass(in: VertexOutputScene) {\n";

/// The scene shader with `fs_material_reactive`: the depth prepass's fragment
/// stage (dissolve, alpha cut, edge-on cards), returning the material's value.
pub(super) fn mask_shader_source(base: &str) -> String {
    let start = base
        .find(PREPASS_HEAD)
        .expect("the scene shader has fs_depth_prepass")
        + PREPASS_HEAD.len();
    let len = base[start..]
        .find("\n}\n")
        .expect("fs_depth_prepass has an end");
    let body = &base[start..start + len];
    format!(
        "{base}\n\n@fragment\nfn fs_material_reactive(in: VertexOutputScene) -> @location(0) f32 {{\n{body}\n    return material.uv_transforms[{REACTIVE_VALUE_ROW}].w;\n}}\n"
    )
}

/// The mask target: the larger of the values drawn there.
pub(super) fn max_blend() -> gpu::BlendState {
    let max = gpu::BlendComponent {
        src_factor: gpu::BlendFactor::One,
        dst_factor: gpu::BlendFactor::One,
        operation: gpu::BlendOperation::Max,
    };
    gpu::BlendState {
        color: max,
        alpha: max,
    }
}

/// The depth state of every mask draw: the finished depth, kept.
pub(super) fn mask_depth(format: gpu::TextureFormat) -> gpu::DepthStencilState {
    gpu::DepthStencilState {
        format,
        depth_write_enabled: Some(false),
        depth_compare: Some(gpu::CompareFunction::LessEqual),
        stencil: gpu::StencilState::default(),
        bias: gpu::DepthBiasState::default(),
    }
}

pub(super) fn mask_target() -> gpu::ColorTargetState {
    gpu::ColorTargetState {
        format: gpu::TextureFormat::R8Unorm,
        blend: Some(max_blend()),
        write_mask: gpu::ColorWrites::RED,
    }
}

impl Renderer {
    /// A cached draw's mesh when it goes into the mask: a marked opaque or
    /// alpha-cut mesh, drawn in the main pass with depth.
    fn reactive_mask_mesh(&self, cmd: &CachedModelDraw) -> Option<&GpuMesh> {
        if cmd.fading || (self.model_cost.left_out()).is_some_and(|models| models.has(cmd)) {
            return None;
        }
        let mesh = self
            .model_gpu_cache
            .get(&cmd.cache_handle)?
            .as_ref()?
            .get(cmd.mesh_idx)?;
        (mesh.reactive_value > 0.0
            && mesh.alpha_mode != MaterialAlphaMode::Blend
            && !(self.imported_refraction_enabled && mesh.transmission.is_active()))
        .then_some(mesh)
    }

    fn ensure_material_reactive_pipeline(&mut self) {
        if self.material_reactive_mask.pipeline.is_some() {
            return;
        }
        let source = mask_shader_source(&specialized_scene_shader_source(
            self.froxel.is_some(),
            self.shadow_map.virtual_map.requested(),
        ));
        let shader = cor_pipeline::shader(
            &self.device,
            self.material_system
                .centers_enabled
                .then_some(cor_pipeline::Vertex::Scene),
            gpu::ShaderModuleDescriptor {
                label: Some("material_reactive_mask_shader"),
                source: gpu::ShaderSource::Wgsl(source.into()),
            },
        );
        let layout = cor_pipeline::layout(
            &self.device,
            &gpu::PipelineLayoutDescriptor {
                label: Some("material_reactive_mask_layout"),
                bind_group_layouts: &[
                    Some(&self.uniform_3d_layout),
                    Some(&self.lighting_layout),
                    Some(&self.scene_material_layout),
                    Some(&self.joint_layout),
                ],
                immediate_size: 0,
            },
        );
        let pipelines = MeshPipelines::skinnable(
            &self.device,
            &shader,
            &layout,
            &gpu::RenderPipelineDescriptor {
                label: Some("material_reactive_mask_pipeline"),
                layout: Some(&layout),
                vertex: gpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main_scene"),
                    buffers: &[Vertex3D::desc()],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_material_reactive"),
                    targets: &[Some(mask_target())],
                    compilation_options: Default::default(),
                }),
                // As the depth prepass: both faces, the depth test keeps the front.
                primitive: gpu::PrimitiveState {
                    topology: gpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: gpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: gpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(mask_depth(DEPTH_FORMAT)),
                multisample: gpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        self.material_reactive_mask.pipeline = Some(pipelines);
    }

    fn ensure_material_reactive_target(&mut self, size: [u32; 2], usage: gpu::TextureUsages) {
        if self
            .material_reactive_mask
            .target
            .as_ref()
            .is_some_and(|(_, made)| *made == size)
        {
            return;
        }
        let texture = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("material_reactive_mask"),
            size: gpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::R8Unorm,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC | usage,
            view_formats: &[],
        });
        self.material_reactive_mask.target = Some((texture, size));
    }

    /// Draw the marked materials into the reactive mask (module docs). Returns
    /// this pass's own target when the frame has no translucent mask and the
    /// pass drew; the translucent mask, when there is one, already holds them.
    pub(super) fn record_material_reactive_mask(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
        translucent_mask: Option<(u64, graph::ResourceId)>,
        input_usage: gpu::TextureUsages,
    ) -> bool {
        let state = &mut self.material_reactive_mask;
        state.draws = 0;
        state.own_target_used = false;
        let custom = self.material_system.has_reactive_mask_draws();
        if self.reactive_values.is_empty() && !custom {
            return false;
        }
        let cached = !self.reactive_values.is_empty()
            && self
                .model_draw_commands
                .iter()
                .any(|cmd| self.reactive_mask_mesh(cmd).is_some());
        if !cached && !custom {
            return false;
        }
        if cached {
            self.ensure_material_reactive_pipeline();
        }
        let size = [
            self.composed_rt_texture.width(),
            self.composed_rt_texture.height(),
        ];
        if translucent_mask.is_none() {
            self.ensure_material_reactive_target(size, input_usage);
        }
        let translucent =
            translucent_mask.and_then(|(plan, id)| self.transient_pool.compiled_texture(plan, id));
        let (view, load) = match translucent {
            Some(texture) => (
                texture.create_view(&gpu::TextureViewDescriptor::default()),
                gpu::LoadOp::Load,
            ),
            None => (
                self.material_reactive_mask
                    .target
                    .as_ref()
                    .expect("made above")
                    .0
                    .create_view(&gpu::TextureViewDescriptor::default()),
                gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
            ),
        };
        let own = translucent.is_none();
        let mut draws = 0u32;
        profiler.begin("material_reactive_mask");
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("bloom_material_reactive_mask_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    &view,
                    load,
                    gpu::StoreOp::Store,
                ))],
                depth: Some(gpu::DepthTarget::new(
                    &self.depth_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                )),
                timestamps: profiler.pass_timestamp_writes("material_reactive_mask"),
            });
            let planes = crate::scene::extract_frustum_planes(&mat4_multiply(
                self.current_proj_matrix_unjittered,
                self.current_view_matrix,
            ));
            if let Some(pipelines) = self
                .material_reactive_mask
                .pipeline
                .as_ref()
                .filter(|_| cached)
            {
                pass.set_bind_group(1, &self.lighting_bind_group, &[]);
                pass.set_bind_group(3, &self.joint_bind_group, &[]);
                let mut joint_page = 0;
                let mut current_layout = None;
                for cmd in &self.model_draw_commands {
                    let Some(mesh) = self.reactive_mask_mesh(cmd) else {
                        continue;
                    };
                    let (wmin, wmax) = cmd.bounds_override.unwrap_or_else(|| {
                        transform_aabb(&cmd.model, mesh.local_min, mesh.local_max)
                    });
                    if wmin[0] <= wmax[0] && crate::scene::aabb_outside_frustum(&planes, wmin, wmax)
                    {
                        continue;
                    }
                    let draw = self.gpu_driven.mesh_draw(&mesh.geometry, mesh.index_count);
                    let draw = self.morph.morph_vertex(draw, cmd);
                    if current_layout != Some((draw.layout, cmd.cor)) {
                        pass.set_pipeline(pipelines.get(draw.layout).for_skin(cmd.cor));
                        current_layout = Some((draw.layout, cmd.cor));
                    }
                    self.bind_skin(
                        &mut pass,
                        cmd.joint_offset,
                        mesh.skin_group(cmd),
                        &mut joint_page,
                    );
                    pass.set_bind_group(0, &self.model_uniform_bind_groups[cmd.uniform_slot], &[]);
                    pass.set_bind_group(2, &mesh.material_bg, &[]);
                    pass.set_vertex_buffer(0, draw.vertex.slice(..));
                    bind_skin_zero(&mut pass, draw.layout, 1, self.gpu_driven.skin_zero());
                    pass.set_index_buffer(draw.index.slice(..), draw.index.format());
                    pass.draw_indexed(draw.index_range(), draw.base_vertex, 0..1);
                    draws += 1;
                }
            }
            if custom {
                let lod_eye =
                    Some(self.current_camera_pos).filter(|_| !self.dbg_skip("instance_lod"));
                draws += self.material_system.dispatch_reactive_mask(
                    &mut pass,
                    Some(&planes),
                    lod_eye,
                    |handle, mesh_index| {
                        let mesh = self
                            .model_gpu_cache
                            .get(&handle)?
                            .as_ref()?
                            .get(mesh_index)?;
                        Some((
                            self.gpu_driven.mesh_draw(&mesh.geometry, mesh.index_count),
                            mesh.local_min,
                            mesh.local_max,
                        ))
                    },
                );
            }
        }
        profiler.end("material_reactive_mask");
        let state = &mut self.material_reactive_mask;
        state.draws = draws;
        state.own_target_used = own;
        own
    }

    /// Marked draws written into the reactive mask last frame (glTF and custom).
    #[doc(hidden)]
    pub fn material_reactive_mask_draws(&self) -> u32 {
        self.material_reactive_mask.draws
    }

    /// For tests: the reactive mask the platform upscaler got last frame, when it
    /// was this pass's own (a frame without the translucent pass's), as
    /// (width, height, one byte a pixel, top row first).
    #[doc(hidden)]
    pub fn read_material_reactive_mask(&self) -> Option<(u32, u32, Vec<u8>)> {
        let texture = self.material_reactive_mask.own_target()?;
        let (w, h) = (texture.width(), texture.height());
        let row = w.div_ceil(256) * 256;
        let buffer = self.device.create_buffer(&gpu::BufferDescriptor {
            label: Some("material_reactive_mask_readback"),
            size: u64::from(row * h),
            usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("material_reactive_mask_readback"),
            });
        encoder.copy_texture_to_buffer(
            gpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            gpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            gpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(gpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = self.device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().ok()?.ok()?;
        let mapped = slice.get_mapped_range();
        let pixels = (0..h as usize)
            .flat_map(|y| mapped[y * row as usize..][..w as usize].iter().copied())
            .collect();
        Some((w, h, pixels))
    }
}

impl material_system::MaterialSystem {
    /// Whether an opaque draw this frame has an authored `fs_reactive_mask`
    /// (material_reactive_mask.rs).
    pub(crate) fn has_reactive_mask_draws(&self) -> bool {
        self.commands.iter().any(|cmd| {
            matches!(
                self.pipelines.get(cmd.material as usize - 1),
                Some(Some(m)) if m.reactive_mask_pipeline.is_some()
            )
        })
    }

    /// The opaque draws with an authored `fs_reactive_mask`, through that
    /// sibling, into the platform upscaler's reactive mask. All their instances
    /// (not the GPU-culled copies): the depth test keeps the visible ones. A draw with a
    /// distance range takes the copies, which are the instances the main view drew.
    /// Returns the draw commands recorded.
    pub(crate) fn dispatch_reactive_mask<'pass, F>(
        &'pass self,
        pass: &mut gpu::RenderPass<'pass>,
        planes: Option<&[[f32; 4]; 6]>,
        lod_eye: Option<[f32; 3]>,
        mesh_fetch: F,
    ) -> u32
    where
        F: FnMut(u64, usize) -> Option<(super::MeshDrawRef<'pass>, [f32; 3], [f32; 3])>,
    {
        let mut draws = 0;
        let accept = |material: material_system::MaterialHandle| {
            let marked = matches!(
                self.pipelines.get(material as usize - 1),
                Some(Some(m)) if m.reactive_mask_pipeline.is_some()
            );
            draws += u32::from(marked);
            marked
        };
        let bg = &self.per_view_bg;
        let view = (
            bg,
            ViewPipeline::ReactiveMask,
            planes,
            lod_eye,
            self.view_eye,
            false,
        );
        self.dispatch_view(pass, accept, view, mesh_fetch);
        draws
    }
}

/// Which of a material's pipelines a view draws with.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ViewPipeline {
    Main,
    /// The sibling with reversed culling, for mirrored probe views.
    Reflection,
    /// The `fs_reactive_mask` sibling (material_reactive_mask.rs).
    ReactiveMask,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mask_entry_is_the_prepass_cut_returning_the_value() {
        let base = specialized_scene_shader_source(false, false);
        let source = mask_shader_source(&base);
        let entry = &source[source.find("fn fs_material_reactive").unwrap()..];
        assert!(entry.contains("if (!survives) { discard; }"));
        assert!(entry.contains("dissolved(in.dissolve"));
        assert!(entry.contains(&format!(
            "return material.uv_transforms[{REACTIVE_VALUE_ROW}].w;\n}}\n"
        )));
        // The prepass itself is untouched.
        assert!(source.starts_with(base.as_ref()));
    }
}
