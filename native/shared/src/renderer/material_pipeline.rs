// Material pipeline — the entry point for custom WGSL materials against
// the ABI described in docs/rfc/0001-material-render-graph.md.
//
// This module is deliberately self-contained. It owns the bind-group
// layouts, pipeline-layout composition, and the preprocessor driver.
// The rest of the renderer doesn't know or care how a material is
// compiled — it just receives a `MaterialPipeline` and uses the
// layouts for binding groups that the shader declares it consumes.
//
// Phase 1b scope: everything needed to *compile* a material pipeline
// from user WGSL against the ABI. Draw dispatch, per-draw uniform
// writes, and FFI glue all land in follow-up phases.

use super::shader_include::{process, BakedSource, IncludeError};
use crate::gpu;

pub(super) mod indirect;
mod limits;
pub(super) use indirect::ViewKind;
use limits::{Counts, Shadows};

// =====================================================================
// Bind-group layouts — one struct, five layouts, matching RFC §1
// =====================================================================

/// The five bind-group layouts every ABI-compliant pipeline binds.
/// Owned by Renderer once per process (not per pipeline). Cheap to clone
/// references since `gpu::BindGroupLayout` is Arc'd internally.
pub struct MaterialAbiLayouts {
    pub per_frame: gpu::BindGroupLayout,
    #[cfg(fold_scene_inputs)]
    pub(super) impulse_frame: gpu::BindGroupLayout,
    pub(super) impulse_view: gpu::BindGroupLayout,
    pub(super) impulse_material: gpu::BindGroupLayout,
    pub per_view: gpu::BindGroupLayout,
    pub per_material: gpu::BindGroupLayout,
    pub per_draw: gpu::BindGroupLayout,
    pub scene_inputs: gpu::BindGroupLayout,
    /// The renderer's lighting block, for `common/indirect_light.wgsl`.
    pub(super) lighting: Option<gpu::Buffer>,
    pub(super) indirect: std::sync::OnceLock<indirect::IndirectViews>,
    shadows: Shadows,
    ordinary_counts: Counts,
    impulse_counts: Counts,
}

impl MaterialAbiLayouts {
    pub fn create(device: &gpu::Device) -> Self {
        Self::with_shadows(
            device,
            Shadows {
                vsm: crate::virtual_shadows::virtual_shadows_requested(),
                local: super::local_light_shadows::supported(),
            },
        )
    }

    fn with_shadows(device: &gpu::Device, shadows: Shadows) -> Self {
        let create = |label, entries: &[gpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let base_frame = [entry_ubo(
            0,
            gpu::ShaderStages::VERTEX | gpu::ShaderStages::FRAGMENT,
        )];
        #[cfg(fold_scene_inputs)]
        let impulse_frame = create("abi_per_frame", &base_frame);
        #[cfg(not(fold_scene_inputs))]
        let frame = &base_frame[..];
        #[cfg(fold_scene_inputs)]
        let frame = {
            let mut folded = base_frame.to_vec();
            folded.extend(scene_entries(WASM_SCENE_INPUTS_BASE));
            folded
        };
        let view = view_entries(false, shadows);
        let impulse_view = view_entries(true, shadows);
        let material = material_entries();
        let impulse_material: Vec<_> = material
            .iter()
            .filter(|entry| impulse_material_binding(entry.binding))
            .cloned()
            .collect();
        let draw = draw_entries();
        Self {
            per_frame: create("abi_per_frame", &frame),
            #[cfg(fold_scene_inputs)]
            impulse_frame,
            per_view: create("abi_per_view", &view),
            impulse_view: create("abi_per_view", &impulse_view),
            per_material: create("abi_per_material", &material),
            impulse_material: create("abi_per_material", &impulse_material),
            per_draw: create("abi_per_draw", &draw),
            scene_inputs: create("abi_scene_inputs", &scene_entries(0)),
            lighting: None,
            indirect: Default::default(),
            shadows,
            ordinary_counts: Counts::from_groups(&[&frame, &view, &material, &draw]),
            impulse_counts: Counts::from_groups(&[
                &base_frame,
                &impulse_view,
                &impulse_material,
                &draw,
            ]),
        }
    }
}

/// EN-063 — wasm32 ABI contract. WebGPU in the browser caps
/// `maxBindGroups` at 4, so the SceneInputs group (group 4 on native)
/// cannot exist on the web: one reads_scene pipeline would fail
/// creation and poison the whole frame's command buffer. On wasm32
/// the seven scene-input bindings fold into the per_frame group
/// (group 0) at bindings `WASM_SCENE_INPUTS_BASE .. +6`, in the same
/// order and with the same types as `scene_entries(0)`.
/// per_frame's only native binding is 0 (the PerFrame UBO), so the
/// folded block starts at 1.
///
/// Three places must agree on this contract and all read this
/// constant:
///   1. the shader-source rewrite in `compile_material`
///      (`rewrite_scene_inputs_for_wasm`),
///   2. the folded frame entries above,
///   3. `MaterialSystem`'s per_frame bind-group builder
///      (`build_per_frame_bg_wasm` in material_system.rs).
///
/// Native targets keep the five-group layout bit-identically.
#[cfg(fold_scene_inputs)]
pub const WASM_SCENE_INPUTS_BASE: u32 = 1;

fn view_entries(impulse: bool, shadows: Shadows) -> Vec<gpu::BindGroupLayoutEntry> {
    // Mirror of the ABI header: UBO at 0, env colour + sampler at 1+2,
    // env diffuse at 3, BRDF LUT + sampler at 4+5, three cascades at
    // 6..8, comparison sampler at 9.
    let frag = gpu::ShaderStages::FRAGMENT;
    let mut entries = vec![
        entry_ubo(0, gpu::ShaderStages::VERTEX | frag),
        entry_tex_f(1, frag),
        entry_samp(2, frag, gpu::SamplerBindingType::Filtering),
        entry_tex_f(3, frag),
        entry_tex_f(4, frag),
        entry_samp(5, frag, gpu::SamplerBindingType::Filtering),
        entry_tex_depth(6, frag),
        entry_tex_depth(7, frag),
        entry_tex_depth(8, frag),
        entry_samp(9, frag, gpu::SamplerBindingType::Comparison),
    ];
    if impulse {
        let both = gpu::ShaderStages::VERTEX | frag;
        entries.extend([entry_tex_f_nonfilt(10, both), entry_tex_f_nonfilt(11, both)]);
        // The live interactors and which of them reach each tile, for the vertex stage only.
        entries.push(entry_ubo(17, gpu::ShaderStages::VERTEX));
        entries.push(gpu::BindGroupLayoutEntry {
            binding: 18,
            visibility: gpu::ShaderStages::VERTEX,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Uint,
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
    }
    if shadows.vsm {
        entries.extend([
            gpu::BindGroupLayoutEntry {
                binding: if impulse { 15 } else { 10 },
                visibility: frag,
                ty: gpu::BindingType::Texture {
                    sample_type: gpu::TextureSampleType::Uint,
                    view_dimension: gpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            gpu::BindGroupLayoutEntry {
                binding: if impulse { 16 } else { 11 },
                visibility: frag,
                ty: gpu::BindingType::Texture {
                    sample_type: gpu::TextureSampleType::Depth,
                    view_dimension: gpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            gpu::BindGroupLayoutEntry {
                binding: 12,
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
    if shadows.local {
        entries.extend(super::local_light_shadows::material_layout_entries());
    }
    entries
}

// Field readers omit just the planar reflection pair to stay within 19 textures
// even with both optional shadow paths. Used for layouts and bind groups.
pub(super) fn impulse_material_binding(binding: u32) -> bool {
    matches!(binding, 0..=11 | 14..=17)
}

fn material_entries() -> [gpu::BindGroupLayoutEntry; 18] {
    // PBR texture + sampler pairs: base, normal, mr, emissive, occlusion.
    // Bindings 0..9 are texture/sampler pairs. Binding 10 is
    // MaterialFactors UBO. Binding 11 is the user_params UBO (shader-
    // defined type; 256-byte cap enforced by the pipeline-creation
    // helper, not by the layout itself). Bindings 12 (texture) + 13
    // (sampler) are the EN-011 planar reflection RT — bound to the
    // engine's 1×1 black default for materials without a probe so
    // unconditional sampling is always safe. Bindings 14/15/16/17 are
    // the EN-014 texture-array slots (albedo / normal / MR + a shared
    // sampler) for splat-mapped terrain materials — bound to a 1×1×1
    // black stub array when a material doesn't declare its own.
    let both = gpu::ShaderStages::VERTEX | gpu::ShaderStages::FRAGMENT;
    [
        entry_tex_f(0, gpu::ShaderStages::FRAGMENT),
        entry_samp(
            1,
            gpu::ShaderStages::FRAGMENT,
            gpu::SamplerBindingType::Filtering,
        ),
        entry_tex_f(2, gpu::ShaderStages::FRAGMENT),
        entry_samp(
            3,
            gpu::ShaderStages::FRAGMENT,
            gpu::SamplerBindingType::Filtering,
        ),
        entry_tex_f(4, gpu::ShaderStages::FRAGMENT),
        entry_samp(
            5,
            gpu::ShaderStages::FRAGMENT,
            gpu::SamplerBindingType::Filtering,
        ),
        entry_tex_f(6, gpu::ShaderStages::FRAGMENT),
        entry_samp(
            7,
            gpu::ShaderStages::FRAGMENT,
            gpu::SamplerBindingType::Filtering,
        ),
        entry_tex_f(8, gpu::ShaderStages::FRAGMENT),
        entry_samp(
            9,
            gpu::ShaderStages::FRAGMENT,
            gpu::SamplerBindingType::Filtering,
        ),
        entry_ubo(10, both),
        entry_ubo(11, both),
        // EN-011 — planar reflection RT (texture + sampler).
        entry_tex_f(12, gpu::ShaderStages::FRAGMENT),
        entry_samp(
            13,
            gpu::ShaderStages::FRAGMENT,
            gpu::SamplerBindingType::Filtering,
        ),
        // EN-014 — vertex displacement and fragment terrain shading.
        entry_tex_f_array(14, both),
        entry_tex_f_array(15, both),
        entry_tex_f_array(16, both),
        entry_samp(17, both, gpu::SamplerBindingType::Filtering),
    ]
}

fn draw_entries() -> [gpu::BindGroupLayoutEntry; 2] {
    [
        // The draw's slot of one pooled buffer, by its offset.
        gpu::BindGroupLayoutEntry {
            ty: gpu::BindingType::Buffer {
                ty: gpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: None,
            },
            ..entry_ubo(0, gpu::ShaderStages::VERTEX | gpu::ShaderStages::FRAGMENT)
        },
        entry_ubo(1, gpu::ShaderStages::VERTEX), // JointMatrices (1024 × mat4)
    ]
}

fn cor_entries() -> [gpu::BindGroupLayoutEntry; 2] {
    [3, 4].map(|i| super::cor_pipeline::storage(i, gpu::ShaderStages::VERTEX))
}

pub(super) fn draw_layout(device: &gpu::Device, cor: bool) -> gpu::BindGroupLayout {
    let plain = draw_entries();
    let mut extended;
    let entries = if cor {
        extended = plain.to_vec();
        extended.extend(cor_entries());
        extended.as_slice()
    } else {
        plain.as_slice()
    };
    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        entries,
        label: Some("abi_per_draw"),
    })
}

fn scene_entries(base: u32) -> [gpu::BindGroupLayoutEntry; 7] {
    let frag = gpu::ShaderStages::FRAGMENT;
    [
        entry_tex_f(base, frag),
        entry_samp(base + 1, frag, gpu::SamplerBindingType::Filtering),
        entry_tex_depth(base + 2, frag),
        entry_samp(base + 3, frag, gpu::SamplerBindingType::NonFiltering),
        // The R32Float impulse field is non-filterable.
        entry_tex_f_nonfilt(base + 4, frag),
        entry_samp(base + 5, frag, gpu::SamplerBindingType::NonFiltering),
        entry_tex_f(base + 6, frag),
    ]
}

fn entry_tex_f_nonfilt(binding: u32, vis: gpu::ShaderStages) -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: gpu::BindingType::Texture {
            sample_type: gpu::TextureSampleType::Float { filterable: false },
            view_dimension: gpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

// Small helpers for binding entry construction.
fn entry_ubo(binding: u32, vis: gpu::ShaderStages) -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
fn entry_tex_f(binding: u32, vis: gpu::ShaderStages) -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: gpu::BindingType::Texture {
            sample_type: gpu::TextureSampleType::Float { filterable: true },
            view_dimension: gpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}
/// EN-014 — `texture_2d_array<f32>` binding entry. Used for the
/// splat-mapped terrain slots (albedo / normal / MR arrays) at
/// bindings 14/15/16. Filterable so games can use linear filtering
/// per-layer.
fn entry_tex_f_array(binding: u32, vis: gpu::ShaderStages) -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: gpu::BindingType::Texture {
            sample_type: gpu::TextureSampleType::Float { filterable: true },
            view_dimension: gpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}
fn entry_tex_depth(binding: u32, vis: gpu::ShaderStages) -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: gpu::BindingType::Texture {
            sample_type: gpu::TextureSampleType::Depth,
            view_dimension: gpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}
fn entry_samp(
    binding: u32,
    vis: gpu::ShaderStages,
    ty: gpu::SamplerBindingType,
) -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: gpu::BindingType::Sampler(ty),
        count: None,
    }
}

// =====================================================================
// Fragment output profile — opaque or translucent
// =====================================================================

/// Fragment output profile a material declares. Decides the pipeline's
/// colour attachment layout and blend state. See ABI §1.8.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum FragmentProfile {
    /// Four MRT attachments: HDR, material, velocity, albedo.
    Opaque,
    /// Single HDR attachment, alpha-blended. Does not write depth.
    Translucent,
}

/// Scheduling bucket — tells the render graph which pass a draw
/// belongs in and what sort order to apply. Distinct from
/// `FragmentProfile` (which describes pipeline outputs): a material
/// with profile `Translucent` could be in either `Transparent` or
/// `Refractive`, and `Additive` is its own bucket even though it
/// shares attachment layout with `Transparent`.
///
/// See RFC 0001 §3.2.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Bucket {
    /// Opaque draws. Front-to-back sort for early-z efficiency. Runs
    /// in the main HDR pass; writes the full 4-MRT G-buffer.
    Opaque,
    /// Alpha-cutout draws (foliage cards, chain-link fences, leaf
    /// silhouettes). Runs in the opaque pass with full G-buffer write
    /// + sun shadow + SSAO, but the fragment shader is expected to
    /// `discard` against `MaterialFactors.alpha_cutoff`. Rendered
    /// double-sided so foliage is visible from both faces.
    Cutout,
    /// Translucent draws. Back-to-front sort for correct blending.
    /// Single HDR attachment, alpha-blended, depth-test without
    /// depth-write. Runs in the translucent sub-pass (Phase 4b).
    Transparent,
    /// Translucent + reads the scene colour snapshot (for refraction,
    /// Fresnel, shoreline effects). Same pass + sort as Transparent
    /// but the graph inserts a SceneColor snapshot before this
    /// bucket runs.
    Refractive,
    /// Additive-blend draws — particle flares, sparks, weapon
    /// glows. Order-independent, so no sort needed. Runs in the
    /// translucent sub-pass.
    Additive,
}

impl Bucket {
    /// True if this bucket dispatches in the translucent sub-pass
    /// (single HDR attachment, alpha/additive blending) rather than
    /// the main HDR pass.
    pub fn is_translucent(self) -> bool {
        matches!(
            self,
            Bucket::Transparent | Bucket::Refractive | Bucket::Additive
        )
    }
    /// True if this bucket requires a SceneColor snapshot before it
    /// runs. Only Refractive does today; future buckets (e.g.
    /// VolumetricFog) may join.
    pub fn needs_scene_color(self) -> bool {
        matches!(self, Bucket::Refractive)
    }
}

// =====================================================================
// Material pipeline — the compiled artefact
// =====================================================================

struct OwnedVertexBufferLayout {
    array_stride: gpu::BufferAddress,
    step_mode: gpu::VertexStepMode,
    attributes: Vec<gpu::VertexAttribute>,
}

/// CPU-only recipe retained until a custom translucent material first shares
/// a TAA-reactive sorted pass with imported BLEND geometry. The sibling keeps
/// the material's exact shader/blend/depth contract while declaring the
/// reactive attachment with an empty write mask. Keeping source instead of an
/// eagerly compiled GPU pipeline avoids startup work for the ordinary and
/// unmixed paths; the recipe is dropped immediately after specialization.
struct TranslucentReactiveRecipe {
    source: TranslucentReactiveSource,
    pipeline_layout: super::cor_pipeline::Layout,
    vertex_buffers: Vec<OwnedVertexBufferLayout>,
    hdr_format: gpu::TextureFormat,
    depth_format: gpu::TextureFormat,
    bucket: Bucket,
    label: String,
}

enum TranslucentReactiveSource {
    /// General `compile_material` callers may supply an arbitrary include
    /// overlay; retain its already validated expansion as the safe fallback.
    Expanded(String),
    /// The public custom-material API has one synthetic user source plus the
    /// baked library. Retaining only the authored source avoids keeping a full
    /// expanded shader per never-mixed translucent material.
    User(String),
}

/// A pipeline ready to receive draws. Owns only the `RenderPipeline`;
/// the layouts are borrowed from the shared `MaterialAbiLayouts`.
pub struct MaterialPipeline {
    pub(crate) split: Option<super::instance_cull::material::Recipe>,
    pub(super) uses_joint_palette: bool,
    pub(super) skin_module: Option<gpu::ShaderModule>,
    /// One per vertex format (vertex_formats.rs): packed static meshes and
    /// 96-byte skinned ones draw through the same material.
    pub pipeline: super::vertex_formats::MeshPipelinePair,
    pub(crate) reactive_pipeline: Option<super::vertex_formats::MeshPipelinePair>,
    reactive_recipe: Option<TranslucentReactiveRecipe>,
    pub profile: FragmentProfile,
    pub bucket: Bucket,
    pub reads_scene: bool,
    pub reads_impulse: bool,
    /// The source includes `common/indirect_light.wgsl`.
    pub(super) reads_indirect: bool,
    /// EN-001 — true when the pipeline was compiled with the
    /// per-instance vertex layout (slot 1, step_mode = Instance). The
    /// dispatch site uses this as a sanity flag — it doesn't change
    /// what bind groups get bound, only which `set_vertex_buffer(1, …)`
    /// path runs for a given draw command.
    pub wants_instancing: bool,
    /// The authored source exposes `fs_reactive`, so submitted translucent
    /// draws can activate and write the lazy temporal-reactive attachment.
    pub(crate) writes_reactive: bool,
    /// The game turned the authored coverage off (`set_material_reactive`):
    /// the sibling draws `fs_main` with an empty mask write, as for a shader
    /// without `fs_reactive`.
    pub(crate) reactive_muted: bool,
    /// Label carried through for debug output.
    pub label: String,
    /// EN-011 V2 — sibling pipeline with front-face culling for use in
    /// planar reflection passes. Reflection inverts triangle winding,
    /// so an opaque material that would normally cull back-faces needs
    /// to cull front-faces in the mirrored pass — otherwise single-
    /// sided geometry renders inside-out. Lazily compiled the first
    /// time the material gets linked to a probe via
    /// `MaterialSystem::set_reflection_probe`. Reuses the main
    /// pipeline's shader module — the only difference is `cull_mode`.
    ///
    /// `None` for materials whose original cull mode is already
    /// `None` (translucent, cutout) — flipping a non-culled pipeline
    /// is a no-op so we don't bother compiling a duplicate.
    pub reflection_pipeline: Option<super::vertex_formats::MeshPipelinePair>,
    /// An opaque material's `fs_reactive_mask` sibling (material_reactive_mask.rs): its value into
    /// the platform upscaler's reactive mask over the finished depth. `None` for shaders without
    /// that entry.
    pub(crate) reactive_mask_pipeline: Option<super::vertex_formats::MeshPipelinePair>,
    /// Casters that need the material vertex shader.
    pub(crate) shadow_recipe: Option<super::material_shadow::ShadowRecipe>,
}

impl MaterialPipeline {
    pub(super) fn view_kind(&self) -> ViewKind {
        ViewKind {
            impulse: self.reads_impulse,
            indirect: self.reads_indirect,
        }
    }

    /// Lazily create the attachment-compatible sibling used only when this
    /// custom material is globally interleaved with imported reactive BLEND.
    ///
    /// Ordinary custom shaders use `fs_main` with an empty location-1 write
    /// mask. Opt-in responsive shaders use their authored `fs_reactive` entry
    /// and union its coverage into the R8 attachment.
    pub(crate) fn ensure_reactive_pipeline(&mut self, device: &gpu::Device) -> bool {
        if self.reactive_pipeline.is_some() {
            return false;
        }
        let Some(recipe) = self.reactive_recipe.take() else {
            return false;
        };
        let writes_reactive = self.writes_coverage();
        let source = match &recipe.source {
            TranslucentReactiveSource::Expanded(source) => source.clone(),
            TranslucentReactiveSource::User(source) => expand_material_source(
                "__user_material.wgsl",
                &[("__user_material.wgsl", source)],
                false,
                self.reads_scene,
            )
            .expect("custom material source was validated by its ordinary pipeline"),
        };
        let shader = super::cor_pipeline::shader(
            device,
            self.skin_module
                .as_ref()
                .map(|_| super::cor_pipeline::Vertex::Material),
            gpu::ShaderModuleDescriptor {
                label: Some(&recipe.label),
                source: gpu::ShaderSource::Wgsl(source.into()),
            },
        );
        let vertex_buffers = recipe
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
        let color_blend = if recipe.bucket == Bucket::Additive {
            additive_blend
        } else {
            gpu::BlendState::ALPHA_BLENDING
        };
        let reactive_target = if writes_reactive {
            gpu::ColorTargetState {
                format: gpu::TextureFormat::R8Unorm,
                blend: Some(super::temporal_reactive::reactive_union_blend()),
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
                format: recipe.hdr_format,
                blend: Some(color_blend),
                write_mask: gpu::ColorWrites::ALL,
            }),
            Some(reactive_target),
        ];
        self.reactive_pipeline = Some(super::vertex_formats::MeshPipelinePair::new(
            device,
            &shader,
            &recipe.pipeline_layout,
            &gpu::RenderPipelineDescriptor {
                label: Some(&format!("{}_reactive_compatible", recipe.label)),
                layout: Some(&recipe.pipeline_layout),
                vertex: gpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &vertex_buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &shader,
                    entry_point: Some(if writes_reactive {
                        "fs_reactive"
                    } else {
                        "fs_main"
                    }),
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
                    format: recipe.depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(gpu::CompareFunction::Less),
                    stencil: gpu::StencilState::default(),
                    bias: gpu::DepthBiasState::default(),
                }),
                multisample: gpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        ));
        // A shader with its own coverage keeps the recipe: the game may turn the
        // coverage off or on again, and the sibling is then made once more.
        if self.writes_reactive {
            self.reactive_recipe = Some(recipe);
        }
        true
    }

    /// The draws write the authored `fs_reactive` coverage: declared by the
    /// shader and not turned off by the game.
    pub(crate) fn writes_coverage(&self) -> bool {
        self.writes_reactive && !self.reactive_muted
    }

    /// Turn the authored coverage off or back on (`Renderer::set_material_reactive`).
    /// A sibling already made for the other setting is dropped and made again on
    /// the next reactive frame.
    pub(crate) fn set_reactive_muted(&mut self, muted: bool) {
        if self.reactive_muted == muted {
            return;
        }
        self.reactive_muted = muted;
        if self.writes_reactive {
            self.reactive_pipeline = None;
        }
    }
}

/// Options passed to compile a material. Matches the material-descriptor
/// shape in RFC §3.1, minus the textures / parameters (those are game
/// data, set per draw).
pub struct MaterialCompileDesc<'a> {
    pub label: &'a str,
    pub entry_path: &'a str, // e.g. "materials/water.wgsl"
    /// Additional (path, source) entries layered over the baked library.
    /// Game-supplied shaders live here.
    pub extra_sources: &'a [(&'a str, &'a str)],
    /// Compact source that can be re-expanded if a TAA-reactive mixed sorted
    /// frame later needs an attachment-compatible sibling. `None` retains the
    /// validated expanded source for general custom include overlays.
    pub lazy_reactive_source: Option<&'a str>,
    pub profile: FragmentProfile,
    pub bucket: Bucket,
    pub reads_scene: bool,
    pub reads_impulse: bool,
    pub hdr_format: gpu::TextureFormat,
    pub material_format: gpu::TextureFormat,
    pub velocity_format: gpu::TextureFormat,
    pub albedo_format: gpu::TextureFormat,
    pub depth_format: gpu::TextureFormat,
    pub vertex_buffers: &'a [gpu::VertexBufferLayout<'a>],
    /// EN-001 — when true, `compile_material` appends
    /// `InstanceData3D::desc()` to `vertex_buffers` so the pipeline
    /// expects a second VB at slot 1 with step_mode = Instance.
    pub wants_instancing: bool,
}

#[derive(Debug)]
pub enum MaterialCompileError {
    Include(IncludeError),
    Naga(String),
    Wgpu(String),
    ResourceLimit(String),
}
impl From<IncludeError> for MaterialCompileError {
    fn from(e: IncludeError) -> Self {
        MaterialCompileError::Include(e)
    }
}

pub(super) fn expand_material_source(
    entry_path: &str,
    extra_sources: &[(&str, &str)],
    reads_impulse: bool,
    reads_scene: bool,
) -> Result<String, IncludeError> {
    let shadows = Shadows {
        vsm: crate::virtual_shadows::virtual_shadows_requested(),
        local: super::local_light_shadows::supported(),
    };
    expand_for(
        entry_path,
        extra_sources,
        reads_impulse,
        reads_scene,
        shadows,
    )
}

fn expand_for(
    entry_path: &str,
    extra_sources: &[(&str, &str)],
    reads_impulse: bool,
    reads_scene: bool,
    shadows: Shadows,
) -> Result<String, IncludeError> {
    let mut entries: Vec<(&str, &str)> = BAKED_ENTRIES_SNAPSHOT.to_vec();
    // Specialize only the baked header. ABI 3 shaders keep their exact scene names.
    let legacy;
    if !reads_impulse {
        let header = entries
            .iter_mut()
            .find(|e| e.0 == "material_abi.wgsl")
            .unwrap();
        header.1 = header.1.split_once("// BEGIN reads_impulse").unwrap().0;
        // Only scene readers have the ABI 3 alias. Otherwise a stray impulse_tex
        // reference would resolve to an unbound group 4 texture.
        if reads_scene {
            legacy = header.1.replace("impulse_scene_tex", "impulse_tex");
            header.1 = &legacy;
        }
    }
    entries.extend(extra_sources.iter().copied());
    if shadows.local {
        // Same include name, the version that samples the shadow maps.
        for entry in entries.iter_mut() {
            if entry.0 == super::local_light_shadows::MATERIAL_HELPER_INCLUDE {
                entry.1 = super::local_light_shadows::MATERIAL_HELPER;
            }
        }
    }
    let source = BakedSource { entries: &entries };
    let expanded = process(&source, entry_path)?;
    let expanded = if shadows.vsm {
        let source = crate::virtual_shadows::directional_material_shader(expanded);
        if reads_impulse {
            source
                .replacen(
                    "@binding(10) var vsm_page_table",
                    "@binding(15) var vsm_page_table",
                    1,
                )
                .replacen(
                    "@binding(11) var vsm_physical_pages",
                    "@binding(16) var vsm_physical_pages",
                    1,
                )
        } else {
            source
        }
    } else {
        expanded
    };
    // Browser WebGPU and folded mobile tiers keep SceneInputs in group 0.
    #[cfg(fold_scene_inputs)]
    let expanded = rewrite_scene_inputs_for_wasm(expanded);
    Ok(expanded)
}

pub(super) fn wgsl_tokens(source: &str) -> Vec<&str> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index].is_ascii_whitespace() {
            index += 1;
        } else if bytes[index..].starts_with(b"//") {
            index += bytes[index..]
                .iter()
                .position(|byte| *byte == b'\n')
                .unwrap_or(bytes.len() - index);
        } else if bytes[index..].starts_with(b"/*") {
            let mut depth = 1usize;
            index += 2;
            while index < bytes.len() && depth > 0 {
                if bytes[index..].starts_with(b"/*") {
                    depth += 1;
                    index += 2;
                } else if bytes[index..].starts_with(b"*/") {
                    depth -= 1;
                    index += 2;
                } else {
                    index += 1;
                }
            }
        } else if bytes[index].is_ascii_alphabetic() || bytes[index] == b'_' {
            let start = index;
            index += 1;
            while index < bytes.len()
                && (bytes[index].is_ascii_alphanumeric() || bytes[index] == b'_')
            {
                index += 1;
            }
            tokens.push(&source[start..index]);
        } else if bytes[index..].starts_with(b"->") {
            tokens.push(&source[index..index + 2]);
            index += 2;
        } else if !bytes[index].is_ascii() {
            index += source[index..]
                .chars()
                .next()
                .expect("index is inside source")
                .len_utf8();
        } else {
            tokens.push(&source[index..index + 1]);
            index += 1;
        }
    }
    tokens
}

fn declares_reactive_fragment(source: &str) -> Result<bool, MaterialCompileError> {
    if !source.contains("fs_reactive") {
        return Ok(false);
    }
    let tokens = wgsl_tokens(source);
    for function in tokens
        .windows(2)
        .enumerate()
        .filter_map(|(index, pair)| (pair == ["fn", "fs_reactive"]).then_some(index))
    {
        let declaration_start = tokens[..function]
            .iter()
            .rposition(|token| matches!(*token, "}" | ";"))
            .map_or(0, |index| index + 1);
        let is_fragment = tokens[declaration_start..function]
            .windows(2)
            .any(|pair| pair == ["@", "fragment"]);
        if !is_fragment {
            continue;
        }
        let Some(open) = tokens[function + 2..]
            .iter()
            .position(|token| *token == "(")
            .map(|index| function + 2 + index)
        else {
            return Err(MaterialCompileError::Naga(
                "fs_reactive has no parameter list".to_owned(),
            ));
        };
        let mut depth = 0usize;
        let close = tokens[open..]
            .iter()
            .enumerate()
            .find_map(|(offset, token)| {
                match *token {
                    "(" => depth += 1,
                    ")" => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(open + offset);
                        }
                    }
                    _ => {}
                }
                None
            });
        let valid_result = close.is_some_and(|close| {
            tokens.get(close + 1) == Some(&"->")
                && tokens.get(close + 2) == Some(&"ReactiveTranslucentOut")
        });
        if !valid_result {
            return Err(MaterialCompileError::Naga(
                "fs_reactive must return ReactiveTranslucentOut with @location(0) HDR and \
                 @location(1) f32 reactive coverage"
                    .to_owned(),
            ));
        }
        return Ok(true);
    }
    Ok(false)
}

pub(super) fn uses_palette(source: &str) -> bool {
    let Ok(module) = naga::front::wgsl::parse_str(source) else {
        return false;
    };
    module.entry_points.iter().any(|entry| {
        entry.stage == naga::ShaderStage::Vertex
            && entry.name == "vs_main"
            && uses_skin(&module, &entry.function)
    })
}

// Only calls reachable from the vertex entry consume a pose.
fn uses_skin(module: &naga::Module, entry: &naga::Function) -> bool {
    use naga::Statement;
    let mut pending = vec![entry];
    let mut seen = std::collections::HashSet::new();
    while let Some(function) = pending.pop() {
        let mut blocks = vec![&function.body];
        while let Some(block) = blocks.pop() {
            for statement in block.iter() {
                match statement {
                    Statement::Call { function, .. } if seen.insert(*function) => {
                        let called = &module.functions[*function];
                        if called.name.as_deref() == Some("world_position_from_skinned") {
                            return true;
                        }
                        pending.push(called);
                    }
                    Statement::Block(body) => blocks.push(body),
                    Statement::If { accept, reject, .. } => blocks.extend([accept, reject]),
                    Statement::Switch { cases, .. } => {
                        blocks.extend(cases.iter().map(|case| &case.body))
                    }
                    Statement::Loop {
                        body, continuing, ..
                    } => blocks.extend([body, continuing]),
                    _ => {}
                }
            }
        }
    }
    false
}

/// Compile a material pipeline. This is the happy-path you call at
/// `loadMaterial()` time.
pub fn compile_material(
    device: &gpu::Device,
    layouts: &MaterialAbiLayouts,
    desc: &MaterialCompileDesc<'_>,
) -> Result<MaterialPipeline, MaterialCompileError> {
    compile_with_layout(device, layouts, desc, false)
}

pub(super) fn compile_with_layout(
    device: &gpu::Device,
    layouts: &MaterialAbiLayouts,
    desc: &MaterialCompileDesc<'_>,
    centers: bool,
) -> Result<MaterialPipeline, MaterialCompileError> {
    compile_with_limits(device, layouts, desc, centers, &device.limits())
}

fn compile_with_limits(
    device: &gpu::Device,
    layouts: &MaterialAbiLayouts,
    desc: &MaterialCompileDesc<'_>,
    centers: bool,
    limits: &gpu::Limits,
) -> Result<MaterialPipeline, MaterialCompileError> {
    // 1. Resolve #include chain against the baked library +
    //    game-supplied overlay.
    if desc.reads_impulse && (desc.reads_scene || desc.profile != FragmentProfile::Opaque) {
        return Err(MaterialCompileError::Naga(
            "reads_impulse requires opaque or cutout without reads_scene".into(),
        ));
    }
    let expanded = expand_material_source(
        desc.entry_path,
        desc.extra_sources,
        desc.reads_impulse,
        desc.reads_scene,
    )?;

    let reads_indirect = indirect::reads_indirect(&expanded);

    let (shadow_fragment, uses_skin_helper) = super::material_shadow::ShadowRecipe::entries(
        &wgsl_tokens(desc.lazy_reactive_source.unwrap_or(&expanded)),
        desc.bucket == Bucket::Cutout,
    );
    let uses_joint_palette = uses_skin_helper && uses_palette(&expanded);
    let skin_source = if centers && uses_joint_palette {
        super::cor_shader::material(&expanded)
    } else {
        None
    };

    let (mut counts, view, material) = if desc.reads_impulse {
        (
            layouts.impulse_counts,
            &layouts.impulse_view,
            &layouts.impulse_material,
        )
    } else {
        (
            layouts.ordinary_counts,
            &layouts.per_view,
            &layouts.per_material,
        )
    };
    let frame = &layouts.per_frame;
    #[cfg(fold_scene_inputs)]
    let frame = if desc.reads_impulse {
        &layouts.impulse_frame
    } else {
        frame
    };
    let mut bg_layouts = vec![
        Some(frame),
        Some(view),
        Some(material),
        Some(&layouts.per_draw),
    ];
    if desc.reads_scene && cfg!(not(fold_scene_inputs)) {
        bg_layouts.push(Some(&layouts.scene_inputs));
        counts.add(&scene_entries(0));
    }
    // A lazy CoR sibling replaces group 3 with a strict superset.
    if skin_source.is_some() {
        counts.add(&cor_entries());
    }
    if reads_indirect {
        counts.add(&[indirect::entry()]);
    }
    counts.check(
        limits,
        layouts.shadows,
        ViewKind {
            impulse: desc.reads_impulse,
            indirect: reads_indirect,
        },
        desc.reads_scene,
        skin_source.is_some(),
    )?;
    if reads_indirect {
        bg_layouts[1] = Some(layouts.indirect_view(device, desc.reads_impulse)?);
    }

    let skin_module = skin_source.map(|code| {
        device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("cor_material"),
            source: gpu::ShaderSource::Wgsl(code.into()),
        })
    });
    // 2. Create shader module. wgpu's WGSL parser surfaces errors as
    //    panics through the default handler; we catch them by pushing
    //    the scope and popping on failure.
    let _ = device.push_error_scope(gpu::ErrorFilter::Validation);
    let module = super::cor_pipeline::shader(
        device,
        skin_module
            .as_ref()
            .map(|_| super::cor_pipeline::Vertex::Material),
        gpu::ShaderModuleDescriptor {
            label: Some(desc.label),
            source: gpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(expanded.as_str())),
        },
    );
    // Note: we don't poll the error scope here because wgpu 29 returns
    // validation errors synchronously via the device's uncaptured-error
    // handler; callers should install their own handler for hot-reload.

    // 3. Create the validated pipeline layout.
    let pipeline_layout = super::cor_pipeline::layout(
        device,
        &gpu::PipelineLayoutDescriptor {
            label: Some(desc.label),
            bind_group_layouts: &bg_layouts,
            immediate_size: 0,
        },
    );

    // 4. Colour targets based on profile.
    // SH-055 — `lean_mrt` (Android): drop the `material` and `albedo` targets
    // to `None`. Both are unread on Android (material only feeds SSR/PT,
    // both off/unavailable there; albedo only feeds SSGI-modulation and
    // SSAO-alpha-weighting in scene-compose, also both off), and dropping
    // them from main_hdr_pass's simultaneous render-target set is what
    // actually addresses the Adreno GMEM-overflow cost (see build.rs). The
    // material's WGSL is unchanged — `out.material`/`out.albedo` writes are
    // silently discarded with no backing attachment (wgpu-core requires the
    // pipeline target and the render-pass attachment to agree index-for-index
    // on `None`; scene_pass.rs's main_hdr_pass color_attachments mirrors this).
    #[cfg(lean_mrt)]
    let opaque_targets = [
        Some(gpu::ColorTargetState {
            format: desc.hdr_format,
            blend: None,
            write_mask: gpu::ColorWrites::ALL,
        }),
        None,
        Some(gpu::ColorTargetState {
            format: desc.velocity_format,
            blend: None,
            write_mask: gpu::ColorWrites::ALL,
        }),
        None,
    ];
    #[cfg(not(lean_mrt))]
    let opaque_targets = [
        Some(gpu::ColorTargetState {
            format: desc.hdr_format,
            blend: None,
            write_mask: gpu::ColorWrites::ALL,
        }),
        Some(gpu::ColorTargetState {
            format: desc.material_format,
            blend: None,
            write_mask: gpu::ColorWrites::ALL,
        }),
        Some(gpu::ColorTargetState {
            format: desc.velocity_format,
            blend: None,
            write_mask: gpu::ColorWrites::ALL,
        }),
        Some(gpu::ColorTargetState {
            format: desc.albedo_format,
            blend: None,
            write_mask: gpu::ColorWrites::ALL,
        }),
    ];
    // Additive bucket uses src+dst on color; alpha-blending buckets
    // (Transparent, Refractive) use SrcAlpha/OneMinusSrcAlpha. Both
    // share the single HDR attachment.
    let additive_blend = gpu::BlendState {
        color: gpu::BlendComponent {
            src_factor: gpu::BlendFactor::One,
            dst_factor: gpu::BlendFactor::One,
            operation: gpu::BlendOperation::Add,
        },
        alpha: gpu::BlendComponent::OVER,
    };
    let translucent_blend = match desc.bucket {
        Bucket::Additive => additive_blend,
        _ => gpu::BlendState::ALPHA_BLENDING,
    };
    let translucent_targets = [Some(gpu::ColorTargetState {
        format: desc.hdr_format,
        blend: Some(translucent_blend),
        write_mask: gpu::ColorWrites::ALL,
    })];
    // (opaque materials are drawn in the main pass: its fifth target, where it has one)
    let opaque_targets = super::skin_scattering::main_targets(&opaque_targets, false);
    let targets: &[Option<gpu::ColorTargetState>] = match desc.profile {
        FragmentProfile::Opaque => &opaque_targets,
        FragmentProfile::Translucent => &translucent_targets,
    };

    // 5. Depth-stencil — translucent reads depth, doesn't write.
    let depth_stencil = Some(gpu::DepthStencilState {
        format: desc.depth_format,
        depth_write_enabled: Some(matches!(desc.profile, FragmentProfile::Opaque)),
        depth_compare: Some(gpu::CompareFunction::Less),
        stencil: gpu::StencilState::default(),
        bias: gpu::DepthBiasState::default(),
    });

    // 6. Vertex + fragment entry points. Convention: `vs_main` / `fs_main`.
    //    Materials can override by prefixing their shader with
    //    `// @entry vs:foo fs:bar` but the first version is fixed names.
    //
    //    EN-001 — when `wants_instancing` is set, append the standard
    //    InstanceData3D layout so the pipeline expects a second VB at
    //    slot 1 (step_mode = Instance). The owned Vec only lives long
    //    enough to be referenced by the RenderPipelineDescriptor.
    let writes_reactive = matches!(desc.profile, FragmentProfile::Translucent)
        && declares_reactive_fragment(&expanded)?;
    let vertex_buffers_owned: Vec<gpu::VertexBufferLayout<'_>>;
    let vertex_buffers: &[gpu::VertexBufferLayout<'_>] = if desc.wants_instancing {
        vertex_buffers_owned = desc
            .vertex_buffers
            .iter()
            .cloned()
            .chain(std::iter::once(
                crate::renderer::types::InstanceData3D::desc(),
            ))
            .collect();
        &vertex_buffers_owned
    } else {
        desc.vertex_buffers
    };
    let reactive_vertex_buffers = matches!(desc.profile, FragmentProfile::Translucent).then(|| {
        vertex_buffers
            .iter()
            .map(|layout| OwnedVertexBufferLayout {
                array_stride: layout.array_stride,
                step_mode: layout.step_mode,
                attributes: layout.attributes.to_vec(),
            })
            .collect::<Vec<_>>()
    });
    // Translucent materials (water, glass, particles) are commonly
    // viewed from both sides, so they render double-sided. Cutout
    // materials (foliage cards, chain-link fences) likewise need to
    // be visible from both faces. Plain Opaque materials cull backfaces.
    let main_cull = if matches!(desc.profile, FragmentProfile::Translucent)
        || matches!(desc.bucket, Bucket::Cutout)
    {
        None
    } else {
        Some(gpu::Face::Back)
    };

    let make_variant = |cull: Option<gpu::Face>,
                        label_suffix: &str,
                        fragment: &str,
                        targets: &[Option<gpu::ColorTargetState>],
                        depth_stencil: Option<gpu::DepthStencilState>| {
        let label_owned = format!("{}{}", desc.label, label_suffix);
        super::vertex_formats::MeshPipelinePair::new(
            device,
            &module,
            &pipeline_layout,
            &gpu::RenderPipelineDescriptor {
                label: Some(&label_owned),
                layout: Some(&pipeline_layout),
                vertex: gpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    buffers: vertex_buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &module,
                    entry_point: Some(fragment),
                    targets,
                    compilation_options: Default::default(),
                }),
                primitive: gpu::PrimitiveState {
                    topology: gpu::PrimitiveTopology::TriangleList,
                    front_face: gpu::FrontFace::Ccw,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil,
                multisample: gpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        )
    };

    let make_pipeline = |cull: Option<gpu::Face>, label_suffix: &str| {
        make_variant(
            cull,
            label_suffix,
            "fs_main",
            targets,
            depth_stencil.clone(),
        )
    };
    let pipeline = make_pipeline(main_cull, "");
    // An opaque material with an authored `fs_reactive_mask` (material_reactive_mask.rs): the
    // sibling that draws its value into the platform upscaler's reactive mask, over the finished
    // depth. Made only for shaders that declare it.
    let reactive_mask_pipeline = (matches!(desc.profile, FragmentProfile::Opaque)
        && declares_reactive_mask_fragment(&expanded))
    .then(|| {
        make_variant(
            main_cull,
            "_reactive_mask",
            "fs_reactive_mask",
            &[Some(super::material_reactive_mask::mask_target())],
            Some(super::material_reactive_mask::mask_depth(desc.depth_format)),
        )
    });

    // EN-011 V2 — eagerly compile a reflection sibling with cull_mode
    // flipped (Back → Front). Reflection mirrors world-space, which
    // inverts triangle winding; without this swap, single-sided opaque
    // geometry renders inside-out in the planar-reflection pass.
    //
    // Only build the variant when the original cull mode is `Back` —
    // for `None` (translucent, cutout) and any future `Front`-default
    // case, the reflection variant would be identical to the main
    // pipeline (or already-flipped), so we save the compile cost.
    //
    // The cost when we DO build is a single extra pipeline per
    // material (typically 5-30 in a scene). Compiled here rather
    // than lazily at `set_reflection_probe` time so we never need to
    // stash the WGSL source for a later recompile.
    let reflection_pipeline = match main_cull {
        Some(gpu::Face::Back) => Some(make_pipeline(Some(gpu::Face::Front), "_reflection")),
        Some(gpu::Face::Front) => Some(make_pipeline(Some(gpu::Face::Back), "_reflection")),
        None => None,
    };
    let split = (desc.wants_instancing
        && desc.profile == FragmentProfile::Opaque
        && !desc.reads_scene
        && !desc.reads_impulse
        && !uses_joint_palette)
        .then(|| super::instance_cull::material::Recipe::new(desc.lazy_reactive_source, &expanded));
    let (reactive_recipe, shadow_recipe) = match reactive_vertex_buffers {
        Some(vertex_buffers) => {
            let source = match desc.lazy_reactive_source {
                Some(source) => TranslucentReactiveSource::User(source.to_string()),
                None => TranslucentReactiveSource::Expanded(expanded),
            };
            let recipe = TranslucentReactiveRecipe {
                source,
                pipeline_layout,
                vertex_buffers,
                hdr_format: desc.hdr_format,
                depth_format: desc.depth_format,
                bucket: desc.bucket,
                label: desc.label.to_string(),
            };
            (Some(recipe), None)
        }
        // (a shader that reads the scene would need the group the shadow pass does not bind)
        None if (desc.wants_instancing || desc.reads_impulse) && !desc.reads_scene => (
            None,
            Some(super::material_shadow::ShadowRecipe {
                module,
                layout: pipeline_layout,
                fragment: shadow_fragment,
                instanced: desc.wants_instancing,
            }),
        ),
        None => (None, None),
    };

    Ok(MaterialPipeline {
        split,
        uses_joint_palette,
        skin_module,
        pipeline,
        reactive_pipeline: None,
        reactive_recipe,
        profile: desc.profile,
        bucket: desc.bucket,
        reads_scene: desc.reads_scene,
        reads_impulse: desc.reads_impulse,
        reads_indirect,
        wants_instancing: desc.wants_instancing,
        writes_reactive,
        reactive_muted: false,
        label: desc.label.to_string(),
        reflection_pipeline,
        reactive_mask_pipeline,
        shadow_recipe,
    })
}

/// Whether the source declares `fn fs_reactive_mask` (an opaque material's value for the platform
/// upscaler's reactive mask).
fn declares_reactive_mask_fragment(source: &str) -> bool {
    source.contains("fs_reactive_mask")
        && wgsl_tokens(source)
            .windows(2)
            .any(|pair| pair == ["fn", "fs_reactive_mask"])
}

/// EN-063 — fold the SceneInputs declarations into group 0 for wasm32.
///
/// Rewrites each of the seven exact strings `@group(4) @binding(N)`
/// (N = 0..6) that material_abi.wgsl declares to
/// `@group(0) @binding(WASM_SCENE_INPUTS_BASE + N)`. The rewrite is
/// unconditional (not gated on reads_scene): every material includes
/// material_abi.wgsl, and a browser shader module must never declare
/// group 4 at all. Materials that don't use the scene inputs simply
/// leave the group-0 bindings statically unused, which wgpu ignores
/// at pipeline-layout validation exactly as it did for group 4.
#[cfg(fold_scene_inputs)]
fn rewrite_scene_inputs_for_wasm(expanded: String) -> String {
    let had_group4 = expanded.contains("@group(4)");
    let mut out = expanded;
    let mut replaced: u32 = 0;
    for n in 0..7u32 {
        let from = format!("@group(4) @binding({n})");
        let to = format!("@group(0) @binding({})", WASM_SCENE_INPUTS_BASE + n);
        replaced += out.matches(from.as_str()).count() as u32;
        out = out.replace(from.as_str(), to.as_str());
    }
    if had_group4 {
        debug_assert_eq!(
            replaced, 7,
            "material_abi.wgsl scene-input declarations changed; \
             update the EN-063 wasm32 group-4 fold to match"
        );
        debug_assert!(
            !out.contains("@group(4)"),
            "a @group(4) binding survived the EN-063 wasm32 fold — \
             group 4 exceeds the browser's maxBindGroups"
        );
    }
    out
}

// =====================================================================
// Baked library snapshot
// =====================================================================
//
// `shader_library::library()` returns an `impl ShaderSource`; for the
// compile path above we need a `&[(&str, &str)]` slice so the
// BakedSource we build can layer user overrides on top. Mirror the
// library contents here; kept in sync by a test.

const BAKED_ENTRIES_SNAPSHOT: &[(&str, &str)] = &[
    (
        "material_abi.wgsl",
        include_str!("../../../shared/shaders/material_abi.wgsl"),
    ),
    (
        "common/pbr.wgsl",
        include_str!("../../../shared/shaders/common/pbr.wgsl"),
    ),
    (
        "common/shadows.wgsl",
        include_str!("../../../shared/shaders/common/shadows.wgsl"),
    ),
    (
        "common/fog.wgsl",
        include_str!("../../../shared/shaders/common/fog.wgsl"),
    ),
    (
        "common/tonemap.wgsl",
        include_str!("../../../shared/shaders/common/tonemap.wgsl"),
    ),
    (
        "common/sky.wgsl",
        include_str!("../../../shared/shaders/common/sky.wgsl"),
    ),
    (
        "common/clouds.wgsl",
        include_str!("../../../shared/shaders/common/clouds.wgsl"),
    ),
    (
        "common/instance_lod.wgsl",
        include_str!("../../../shared/shaders/common/instance_lod.wgsl"),
    ),
    (
        "common/grass_ground.wgsl",
        include_str!("../../../shared/shaders/common/grass_ground.wgsl"),
    ),
    (
        "common/lighting_block.wgsl",
        include_str!("../../../shared/shaders/common/lighting_block.wgsl"),
    ),
    (
        "common/indirect_diffuse.wgsl",
        include_str!("../../../shared/shaders/common/indirect_diffuse.wgsl"),
    ),
    (
        "common/indirect_both_sides.wgsl",
        include_str!("../../../shared/shaders/common/indirect_both_sides.wgsl"),
    ),
    (
        "common/indirect_light.wgsl",
        include_str!("../../../shared/shaders/common/indirect_light.wgsl"),
    ),
    (
        "common/local_shadows.wgsl",
        include_str!("../../../shared/shaders/common/local_shadows.wgsl"),
    ),
    (
        "materials/test_minimal.wgsl",
        include_str!("../../../shared/shaders/materials/test_minimal.wgsl"),
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Ensure the baked snapshot used by compile_material matches the
    /// shader library. If this fails, an entry was added to the library
    /// but not the snapshot (or vice-versa) — fix either.
    #[test]
    fn snapshot_matches_library() {
        use super::super::shader_include::ShaderSource;
        use super::super::shader_library;
        let lib = shader_library::library();
        for (path, body) in BAKED_ENTRIES_SNAPSHOT {
            let from_lib = lib
                .fetch(path)
                .unwrap_or_else(|| panic!("snapshot includes '{}' not in library", path));
            assert_eq!(*body, from_lib, "mismatch for {}", path);
        }
    }

    #[test]
    fn impulse_abi_validates_without_a_device() {
        let source = r#"#include "material_abi.wgsl"
@vertex fn vs_main() -> @builtin(position) vec4<f32> {
    let xz = vec2<f32>(0.0);
    return vec4<f32>(impulse_push(xz), impulse_at(xz), impulse_prev_at(xz));
}"#;
        let expanded = expand_material_source("grass", &[("grass", source)], true, false).unwrap();
        for wgsl in [
            expanded.as_str(),
            include_str!("../../shaders/impulse_field.wgsl"),
        ] {
            let module = naga::front::wgsl::parse_str(wgsl)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(wgsl)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(wgsl)));
        }
    }

    #[test]
    fn ordinary_material_has_no_impulse_bindings_or_helpers() {
        for expr in [
            "textureDimensions(impulse_tex)",
            "textureDimensions(impulse_prev_tex)",
            "impulse_at(vec2<f32>(0.0))",
            "impulse_prev_at(vec2<f32>(0.0))",
            "impulse_push(vec2<f32>(0.0))",
        ] {
            let source =
                format!("#include \"material_abi.wgsl\"\nfn check() {{ let v = {expr}; }}");
            let expanded =
                expand_material_source("grass", &[("grass", &source)], false, false).unwrap();
            let err = naga::front::wgsl::parse_str(&expanded).unwrap_err();
            assert!(
                err.message().contains("identifier") && err.message().contains("impulse_"),
                "{expr}: {err}"
            );
        }
    }

    #[test]
    fn material_shadow_cascades_match_the_fitted_view_frustum_depth() {
        let source = include_str!("../../../shared/shaders/common/shadows.wgsl");
        assert!(source.contains("let view_pos = view.shadow_view * vec4<f32>(world_pos, 1.0);"));
        assert!(source.contains("return max(-view_pos.z, 0.0);"));
        assert!(source.contains("split_far - view_depth"));
        assert!(!source.contains("length(world_pos - cam)"));
        assert!(source.contains("cascade_idx: u32, world_pos: vec3<f32>, outside_value: f32"));
        assert!(source.contains("sample_shadow_cascade(cascade, world_pos, -1.0)"));
        assert!(source.contains("shadow_val < 0.0"));
        assert!(source.contains("sample_shadow_cascade(cascade + 1u, world_pos, shadow_val)"));
        assert!(source.contains("receiver_fit = mix(receiver_fit, next_fit, toward_next);"));
        assert!(!source.contains("eff_cascade = cascade + 1u"));
    }

    /// End-to-end validation: resolve the minimal test material's
    /// includes and parse the result through naga (wgpu's WGSL
    /// front-end). If the ABI header has a syntax error, or if a
    /// struct reference is missing, naga fails this test.
    ///
    /// This test does not create a wgpu device — it's pure front-end
    /// parsing — so it runs in any CI or dev environment without a
    /// GPU. The downside is it doesn't verify the full pipeline
    /// descriptor (blend state, vertex buffer layout, etc.); those are
    /// exercised when `compile_material` runs at application startup.
    #[test]
    fn test_minimal_parses_through_naga() {
        let source = BakedSource {
            entries: BAKED_ENTRIES_SNAPSHOT,
        };
        let expanded = process(&source, "materials/test_minimal.wgsl")
            .expect("preprocessor resolves test_minimal.wgsl");
        let result = gpu::naga::front::wgsl::parse_str(&expanded);
        if let Err(ref e) = result {
            eprintln!("naga parse error:\n{}", e.emit_to_string(&expanded));
        }
        assert!(
            result.is_ok(),
            "test_minimal.wgsl should parse via naga after include expansion"
        );
    }

    #[test]
    fn reactive_fragment_detection_requires_the_named_fragment_entry() {
        let ordinary = "
            @fragment
            fn fs_main() -> @location(0) vec4<f32> {
                return vec4<f32>(1.0);
            }
        ";
        assert!(!declares_reactive_fragment(ordinary).unwrap());

        let helper_only = "
            // @fragment fn fs_reactive() -> ReactiveTranslucentOut {}
            fn fs_reactive() -> f32 {
                return 1.0;
            }
            @fragment
            fn fs_main() -> @location(0) vec4<f32> {
                return vec4<f32>(1.0);
            }
        ";
        assert!(!declares_reactive_fragment(helper_only).unwrap());

        let responsive = "
            struct ReactiveTranslucentOut {
                @location(0) hdr: vec4<f32>,
                @location(1) reactive: f32,
            };
            @fragment
            fn fs_main() -> @location(0) vec4<f32> {
                return vec4<f32>(1.0);
            }
            @fragment
            fn fs_reactive() -> ReactiveTranslucentOut {
                return ReactiveTranslucentOut(vec4<f32>(1.0), 1.0);
            }
        ";
        assert!(declares_reactive_fragment(responsive).unwrap());

        let malformed = "
            struct Out {
                @location(0) hdr: vec4<f32>,
                @location(1) reactive: vec4<f32>,
            };
            @fragment
            fn fs_reactive() -> Out {
                return Out(vec4<f32>(1.0), vec4<f32>(1.0));
            }
        ";
        assert!(matches!(
            declares_reactive_fragment(malformed),
            Err(MaterialCompileError::Naga(message))
                if message.contains("must return ReactiveTranslucentOut")
        ));
    }
}
