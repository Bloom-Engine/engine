// Material system — the runtime state behind Phase 1c.
//
// Owns the compiled `MaterialPipeline`s, the per-frame / per-view /
// per-material / per-draw uniform buffers, the bind groups wiring
// them to the ABI layouts, and the per-frame draw command list.
//
// The Renderer owns one `MaterialSystem` instance. Games interact via
// three methods: `compile_material`, `submit_draw`, and (internally)
// `dispatch` which runs inside the main HDR pass.

use crate::gpu;
use crate::gpu::util::DeviceExt;

use super::layered_pbr::{
    bound_material_lobe_mask_lane, bound_material_version_lane, MaterialLobeMask,
};
use super::material_indirection::{GpuMaterialRecord, MaterialId, MaterialIndirection, TextureId};
use super::material_pipeline::{
    compile_material, Bucket, FragmentProfile, MaterialAbiLayouts, MaterialCompileDesc,
    MaterialCompileError, MaterialPipeline,
};
use super::recent_bind_groups::RecentBindGroups;
use super::types::Vertex3D;

mod texture_arrays;

// =====================================================================
// Uniform structs — repr(C), bytemuck-Pod, mirror the WGSL in
// material_abi.wgsl. Kept local to this module so changes to ABI
// struct layouts happen in exactly one place per language.
// =====================================================================

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PerFrameUniforms {
    pub time: f32,
    pub delta_time: f32,
    pub frame_index: u32,
    pub _pad0: u32,
    pub screen_resolution: [f32; 2],
    pub render_resolution: [f32; 2],
    pub taa_jitter: [f32; 2],
    /// Weather (`set_weather`): x = cloud cover (negative = unset), y = surface wetness.
    pub weather: [f32; 2],
    /// Global wind: x=dir_x, y=dir_z, z=amplitude, w=frequency.
    pub wind: [f32; 4],
    /// Cloud deck: x = shadow strength, y = deck height (m), z = feature scale,
    /// w = drift speed (m/s). Materials feed this to `cloud_shadow_at` from
    /// common/clouds.wgsl — the same deck the sky pass draws.
    pub cloud: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PerViewDirLight {
    pub direction: [f32; 4], // xyz + intensity
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PerViewPointLight {
    pub position: [f32; 4],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PerViewUniforms {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub inv_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub camera_dir: [f32; 4],
    pub ambient: [f32; 4],
    pub fog: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
    pub dir_light_count: [f32; 4],
    pub dir_lights: [PerViewDirLight; 8],
    pub point_light_count: [f32; 4],
    pub point_lights: [PerViewPointLight; 256],
    pub shadow_splits: [f32; 4],
    pub shadow_view: [[f32; 4]; 4],
    pub shadow_cascades: [[[f32; 4]; 4]; 3],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialFactorsUniforms {
    pub metal_rough: [f32; 4],
    pub emissive: [f32; 4],
    pub base_color: [f32; 4],
    /// EN-012 — shading-model selector + foliage transmission tint.
    /// x = shading_model enum (0 = default lit, 1 = foliage,
    ///                         2 = subsurface — V2 stub),
    /// yzw = transmission_color (rgb tint for back-lit foliage; ignored
    ///       when shading_model == 0).
    pub shading_model: [f32; 4],
    /// EN-012 — foliage shading parameters. Only consumed when
    /// `shading_model.x == 1.0`.
    /// x = transmission_amount (0..1),
    /// y = wrap_factor          (0..1),
    /// z = layered-PBR record version bits, w = lobe-mask bits. Stored with
    /// `f32::from_bits` so the 80-byte legacy/custom UBO stays unchanged.
    pub foliage_params: [f32; 4],
}

impl Default for MaterialFactorsUniforms {
    fn default() -> Self {
        Self {
            metal_rough: [0.0, 1.0, 0.0, 0.0], // non-metal, rough, no MR tex, no cutoff
            emissive: [0.0, 0.0, 0.0, 0.0],
            base_color: [1.0, 1.0, 1.0, 1.0],
            // EN-012 — default lit, white transmission tint. Materials
            // that never call `setMaterialShadingModel` get standard PBR
            // (shading_model.x == 0.0).
            shading_model: [0.0, 1.0, 1.0, 1.0],
            // EN-012 — moderate defaults so a freshly-flagged foliage
            // material (shading_model = 1) looks reasonable before any
            // tuning. Wrap=0.5 + transmission=0.5 gives soft back-face
            // shading + a noticeable halo against the sun.
            foliage_params: [
                0.5,
                0.5,
                bound_material_version_lane(),
                bound_material_lobe_mask_lane(MaterialLobeMask::NONE),
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PerDrawUniforms {
    pub mvp: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    pub prev_mvp: [[f32; 4]; 4],
    pub model_tint: [f32; 4],
    pub skin_info: [u32; 4],
}

/// What `update_scene_inputs` makes for one set of views.
#[derive(Clone)]
struct SceneInputs {
    group: gpu::BindGroup,
    /// The per-frame group with the same inputs folded in.
    #[cfg(fold_scene_inputs)]
    per_frame: gpu::BindGroup,
}

/// A draw's uniforms at the offset alignment every backend accepts (256).
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PerDrawSlot {
    pub uniforms: PerDrawUniforms,
    _pad: [u32; 8],
}

impl PerDrawSlot {
    const STRIDE_IS_256: () = assert!(std::mem::size_of::<Self>() == 256);

    fn new(uniforms: PerDrawUniforms) -> Self {
        let () = Self::STRIDE_IS_256;
        Self {
            uniforms,
            _pad: [0; 8],
        }
    }
}

// =====================================================================
// Handles + draw commands
// =====================================================================

pub type MaterialHandle = u32;

pub struct MaterialDrawCommand {
    pub material: MaterialHandle,
    pub mesh_handle: u64, // matches model_gpu_cache keys
    pub mesh_idx: usize,  // sub-mesh index within that cached model
    pub draw_slot: usize, // which slot of the per-draw pool to bind
    /// Clip-space w of the object pivot at submit time (= view-space
    /// depth for a standard projection). Drives the back-to-front sort
    /// of the translucent bucket; opaque draws ignore it.
    pub view_depth: f32,
    /// EN-001 — when set, the engine binds vertex slot 1 to this
    /// instance buffer and emits draw_indexed with `0..count` instances.
    /// `None` means a single-instance draw (the legacy path).
    pub instance: Option<InstanceDrawInfo>,
    /// CPU-side copy of the model matrix (the GPU one lives in the
    /// per-draw UBO slot). The shadow pass needs it to re-render these
    /// draws into the sun cascades without reading buffers back.
    pub model: [[f32; 4]; 4],
    /// Whether the draw casts into the local lights' shadow cubes
    /// (`Renderer::set_immediate_local_cast` when it was submitted).
    pub local_cast: bool,
}

/// Reference to an instance buffer for an instanced draw command.
/// `buffer_handle` is 1-based into `MaterialSystem::instance_buffers`;
/// `count` is the number of GPU instances to emit. Created via
/// `MaterialSystem::create_instance_buffer`, consumed by
/// `submit_draw_instanced`.
#[derive(Copy, Clone, Debug)]
pub struct InstanceDrawInfo {
    pub buffer_handle: u32,
    pub count: u32,
    /// The share of every tile of a tiled buffer that is drawn, its
    /// leading instances (1: all of them). A quality tier's thinning of a
    /// scatter that was uploaded once: with a distance-thinned buffer the
    /// leading instances are spread evenly over the tile.
    pub keep: f32,
}

/// EN-001 — owned gpu::Buffer + element count for an instance buffer.
/// Lives in the `MaterialSystem::instance_buffers` registry, indexed
/// by 1-based handle (0 = invalid).
pub struct InstanceBuffer {
    pub buffer: gpu::Buffer,
    pub count: u32,
    /// Spatial tiles over the instances (built at creation by
    /// reordering instances into an XZ grid). Empty = untiled (small
    /// buffers). Opaque/cutout instanced draws use these to
    /// frustum-cull whole tiles per view — a 20k-instance grass field
    /// stops rasterizing the half behind the camera. Translucent draws
    /// ignore tiles (their submission order is author-controlled).
    pub tiles: Vec<InstanceTile>,
    /// EN-060: distance thinning, see `material_instancing.rs`. None = off.
    pub lod: Option<super::material_instancing::InstanceLod>,
}

/// One spatial tile of an instance buffer: a contiguous instance range
/// plus the AABB of the member instances' POSITIONS and their max
/// scale. At cull time the position AABB is inflated by
/// `max_scale × (drawn mesh's local half-diagonal)` — conservative for
/// any rotation, exact enough at tile granularity.
#[derive(Copy, Clone)]
pub struct InstanceTile {
    pub first: u32,
    pub count: u32,
    pub pmin: [f32; 3],
    pub pmax: [f32; 3],
    pub max_scale: f32,
    /// EN-060: the thinning level this tile never goes below (0 = no floor).
    pub lod_floor: f32,
}

/// EN-014 — owned gpu::Texture + view + layer-count for a texture
/// array. Lives in the `MaterialSystem::texture_arrays` registry,
/// indexed by 1-based handle (0 = invalid). The view is a D2Array
/// view over all `layer_count` layers (so `textureSample(arr, samp,
/// uv, layer_idx)` resolves layers 0..layer_count-1).
pub struct TextureArray {
    pub texture: gpu::Texture,
    pub view: gpu::TextureView,
    pub layer_count: u32,
}

/// EN-014 — V1 cap on layers per texture array. The ticket calls this
/// "enough for any landscape shader" (UE5's typical landscape uses
/// 4–8 layers; 16 leaves headroom for foliage/debris splats).
pub const MAX_TEXTURE_ARRAY_LAYERS: u32 = 16;

/// EN-014 V2 — texture-array format codes, as exposed to the TS API
/// via `TEX_ARRAY_FORMAT_*`. Anything unrecognised falls back to sRGB
/// since albedo is the most common splat layer.
pub const TEX_ARRAY_FORMAT_SRGB: u32 = 0;
pub const TEX_ARRAY_FORMAT_LINEAR: u32 = 1;

/// Map a TS-side format code to a wgpu format. sRGB suits albedo; linear
/// is mandatory for normal/MR data textures (sRGB decoding would corrupt
/// the encoded normals or rough/metal channels).
pub fn map_texture_array_format(code: u32) -> gpu::TextureFormat {
    match code {
        TEX_ARRAY_FORMAT_SRGB => gpu::TextureFormat::Rgba8UnormSrgb,
        TEX_ARRAY_FORMAT_LINEAR => gpu::TextureFormat::Rgba8Unorm,
        _ => gpu::TextureFormat::Rgba8UnormSrgb,
    }
}

// =====================================================================
// The system
// =====================================================================

pub struct MaterialSystem {
    pub layouts: MaterialAbiLayouts,
    pub(super) pipeline_creation_count: u64,
    /// Zero joints/weights for 64-byte static meshes (vertex_formats.rs).
    pub(super) skin_zero: gpu::Buffer,

    // Compiled pipelines, indexed by MaterialHandle (1-based; 0 = invalid).
    pub pipelines: Vec<Option<MaterialPipeline>>,
    /// Stable material IDs consumed by GPU-driven passes. Kept parallel to
    /// `pipelines`; legacy handles remain the Tier C compatibility API.
    pub material_ids: Vec<MaterialId>,
    /// Capability-selected global/paged resource tables.
    pub indirection: MaterialIndirection,

    // Per-material "render into planar reflection probes" flag (1-based
    // like `pipelines`, default true). Authoring control for content
    // that is sub-pixel or irrelevant at probe resolution — e.g. a 20k-
    // instance grass field in a 512² water probe — mirroring the
    // "visible in reflections" toggle every major engine exposes.
    pub probe_visible: Vec<bool>,

    // Per-frame UBO + bind group (rewritten at the start of every frame).
    pub per_frame_buffer: gpu::FrameBuffer<PerFrameUniforms>,
    pub per_frame_bg: gpu::BindGroup,

    // Per-view UBO — one for now (single camera). Phase 2 may add more
    // for split-screen / shadow cascades.
    pub per_view_buffer: gpu::Buffer,
    pub per_view_bg: gpu::BindGroup,

    // Default per-material bind group: all white 1×1 textures, default
    // factors, zero-initialised user-params. Materials that don't
    // provide their own share this.
    pub default_per_material_bg: gpu::BindGroup,
    /// Kept alive so the BG it backs doesn't dangle.
    _default_material_factors_buffer: gpu::Buffer,
    _default_user_params_buffer: gpu::Buffer,
    _default_white_tex: gpu::Texture,
    _default_white_view: gpu::TextureView,
    _default_sampler: gpu::Sampler,
    /// EN-011 — 1×1 black texture bound at @group(2) @binding(12) for
    /// materials that don't have a planar reflection probe linked.
    /// Lets shaders unconditionally `textureSample(planar_reflection_tex,
    /// …)` without branching on probe presence.
    _default_black_tex: gpu::Texture,
    pub default_black_view: gpu::TextureView,
    /// EN-014 — 1×1×1 transparent-black texture-array stub bound to
    /// bindings 14/15/16 (@group(2)) for materials that don't declare
    /// their own array. Has to be a real D2Array view (not a 2D
    /// texture cast) so the layout's `view_dimension: D2Array`
    /// matches at bind time.
    _default_array_tex: gpu::Texture,
    pub default_array_view: gpu::TextureView,

    /// Phase 5 — per-material `user_params` UBOs. Indexed by
    /// `MaterialHandle - 1`; `None` means the material uses the default
    /// (zero-initialised) bind group. Created lazily on first
    /// `set_user_params` call.
    pub material_params_buffers: Vec<Option<gpu::Buffer>>,
    pub material_per_material_bgs: Vec<Option<gpu::BindGroup>>,

    /// EN-011 — link from material → planar reflection probe handle
    /// (1-based; `None` → default 1×1 black texture at binding 12).
    /// Indexed by `MaterialHandle - 1`. Set via
    /// `Renderer::set_material_reflection_probe`; the per-material
    /// bind group is rebuilt at that call so subsequent draws see
    /// the probe's texture even though the engine repaints the
    /// texture each frame (the wgpu Texture identity stays stable).
    pub material_reflection_probe: Vec<Option<u32>>,

    // Per-draw uniforms: one pooled buffer with a 256-byte slot per draw.
    // `submit_draw*` fills `per_draw_scratch`; `flush_per_draw` uploads the
    // used part in one write (wgpu takes a staging buffer and records a copy
    // for every write). One bind group for all, with the slot as the dynamic
    // offset and the global joint buffer at binding 1.
    pub per_draw_pool: Option<gpu::Buffer>,
    pub per_draw_scratch: Vec<PerDrawSlot>,
    per_draw_bg: Option<gpu::BindGroup>,

    // Phase 4b — group 4 (SceneInputs) bind group. Rebuilt per-frame
    // when any Refractive material is submitted and a scene-colour
    // snapshot is available. `None` means "no material needs this
    // group this frame" — translucent dispatch skips group 4
    // binding entirely.
    pub scene_inputs_bg: Option<gpu::BindGroup>,
    scene_inputs_cache: RecentBindGroups<3, SceneInputs>,
    /// Linear sampler for scene-colour sampling (group 4 binding 1).
    _scene_color_sampler: gpu::Sampler,
    /// Non-filtering sampler for scene-depth sampling (binding 3).
    _scene_depth_sampler: gpu::Sampler,
    /// 1×1 default texture for impulse / motion-vectors slots when
    /// no Phase 7 impulse system is wired up yet.
    _scene_stub_tex: gpu::Texture,
    _scene_stub_view: gpu::TextureView,
    /// 1×1 stub depth texture — bound to scene_depth_tex in Phase 4b
    /// because the live depth buffer can't be simultaneously sampled
    /// and used as a depth-stencil attachment. Phase 4c will add a
    /// copy-to-sample depth snapshot for shoreline-fade materials.
    _scene_stub_depth: gpu::Texture,
    _scene_stub_depth_view: gpu::TextureView,

    // Frame state — commands split by bucket so the graph can
    // schedule them into the right pass. Phase 4a keeps them in
    // parallel lists; Phase 4b dispatches the translucent lists in
    // their own sub-pass.
    /// What the draws submitted from now on carry as `local_cast`.
    pub draw_local_cast: bool,
    pub commands: Vec<MaterialDrawCommand>, // Bucket::Opaque + Bucket::Cutout
    pub translucent_commands: Vec<MaterialDrawCommand>, // Transparent + Refractive + Additive
    next_draw_slot: usize,

    /// EN-022 — per-slot model matrices from the PREVIOUS frame, keyed
    /// by draw slot (= submission order, which is stable frame-to-frame
    /// for immediate-mode games; the cached-model path relies on the
    /// same convention). `submit_draw` composes prev_vp × prev_model
    /// into PerDraw.prev_mvp so materials can output real motion
    /// vectors — the ABI field existed since day one but was filled
    /// with the CURRENT mvp, making world velocity identically zero
    /// (round-2 audit F8).
    prev_models: Vec<[[f32; 4]; 4]>,
    cur_models: Vec<[[f32; 4]; 4]>,
    /// Previous frame's view-projection (set in reset_draw_slot).
    prev_vp: [[f32; 4]; 4],

    /// EN-001 — instance buffers, indexed by InstanceBufferHandle
    /// (1-based; 0 = invalid). Each entry owns a wgpu Buffer + element
    /// count. Created via `create_instance_buffer`, consumed by
    /// `submit_draw_instanced` commands. Slots remain `None` after
    /// `destroy_instance_buffer` so existing handles never collide
    /// with re-issued ones.
    pub instance_buffers: Vec<Option<InstanceBuffer>>,

    /// EN-014 — texture arrays, indexed by 1-based handle (0 = invalid).
    /// Each entry owns a wgpu D2Array texture + view + layer-count.
    /// Created via `create_texture_array`, linked to a material's
    /// per-material BG via `set_material_texture_array`.
    pub texture_arrays: Vec<Option<TextureArray>>,
    /// Stable Tier B IDs parallel to `texture_arrays`.
    pub texture_array_ids: Vec<TextureId>,

    /// EN-014 — per-material → array-handle link, one slot for each
    /// of the 3 array bindings (0 = albedo, 1 = normal, 2 = MR).
    /// `None` means "use the default 1×1×1 stub array". Indexed by
    /// `MaterialHandle - 1`, parallel to `material_per_material_bgs`
    /// / `material_reflection_probe`.
    pub material_texture_arrays: Vec<[Option<u32>; 3]>,

    /// EN-012 — per-material `MaterialFactorsUniforms` UBO. `None` means
    /// the material uses the shared `_default_material_factors_buffer`
    /// (uniform default) — lazily allocated on the first
    /// `set_material_shading_model` / `set_material_foliage` call.
    /// Indexed by `MaterialHandle - 1`. The CPU-side mirror in
    /// `material_factors_data` lets us partial-update one field at a
    /// time without losing the others.
    pub material_factors_buffers: Vec<Option<gpu::Buffer>>,
    pub material_factors_data: Vec<MaterialFactorsUniforms>,
}

impl MaterialSystem {
    pub fn new(
        device: &gpu::Device,
        queue: &gpu::Queue,
        // Joint-buffer plumbing is per-draw (used by ensure_draw_slot,
        // not at construction time). Kept on the constructor's
        // signature for symmetry with the per-draw path.
        _joint_buffer: &gpu::Buffer,
    ) -> Self {
        let layouts = MaterialAbiLayouts::create(device);

        // Per-frame UBO.
        let per_frame_buffer = device.create_frame_buffer::<PerFrameUniforms>("material_per_frame");
        // EN-063 — on wasm32 the per_frame group also carries the seven
        // folded SceneInputs bindings, whose stub resources are only
        // created further down; the wasm32 bind group is built there.
        #[cfg(not(fold_scene_inputs))]
        let per_frame_bg = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("material_per_frame_bg"),
            layout: &layouts.per_frame,
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: per_frame_buffer.as_entire_binding(),
            }],
        });

        // Default white 1×1 texture + sampler shared across optional PBR bindings.
        let default_white_tex = device.create_texture_with_data(
            queue,
            &gpu::TextureDescriptor {
                label: Some("material_default_white"),
                size: gpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::Rgba8UnormSrgb,
                usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            Default::default(),
            &[255, 255, 255, 255],
        );
        let default_white_view = default_white_tex.create_view(&Default::default());

        // EN-011 — Default 1×1 black HDR texture for the planar
        // reflection slot (binding 12). Format is Rgba16Float to match
        // the actual probe RT so the bind-group layout is identical
        // whether a probe is bound or the default.
        let black_pixel: [u16; 4] = [0, 0, 0, 0];
        let default_black_tex = device.create_texture_with_data(
            queue,
            &gpu::TextureDescriptor {
                label: Some("material_default_black_reflection"),
                size: gpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: super::formats::HDR_FORMAT,
                usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            Default::default(),
            bytemuck::cast_slice(&black_pixel),
        );
        let default_black_view = default_black_tex.create_view(&Default::default());

        // EN-014 — Default 1×1×1 transparent-black texture-array stub
        // for bindings 14/15/16. Has to be a real D2Array (depth_or_
        // _array_layers = 1, viewed as D2Array) so the bind-group
        // layout's view_dimension matches at bind time. Format is
        // Rgba8Unorm — same as a typical albedo source so a game
        // dropping in albedo data without thinking gets the expected
        // sRGB-vs-linear behaviour. Materials that need linear
        // (normal/MR) typically encode that into the layer they upload.
        let default_array_tex = device.create_texture_with_data(
            queue,
            &gpu::TextureDescriptor {
                label: Some("material_default_array_stub"),
                size: gpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::Rgba8Unorm,
                usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            Default::default(),
            &[0, 0, 0, 0],
        );
        let default_array_view = default_array_tex.create_view(&gpu::TextureViewDescriptor {
            label: Some("material_default_array_stub_view"),
            dimension: Some(gpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        let default_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("material_default_samp"),
            address_mode_u: gpu::AddressMode::Repeat,
            address_mode_v: gpu::AddressMode::Repeat,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // Per-view UBO — zero init; write the real data each frame in `begin_frame`.
        let per_view_buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("material_per_view"),
            size: std::mem::size_of::<PerViewUniforms>() as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // We don't have the env / BRDF LUT / shadow textures plumbed through
        // the material-system layout yet — Phase 2 wires them from the
        // existing renderer state. For now the PerView bind group uses the
        // default white texture + sampler for the env / BRDF / shadow slots
        // as placeholders so draws validate.
        let white_samp = &default_sampler;
        let white_view = &default_white_view;
        let cmp_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("material_default_cmp_samp"),
            compare: Some(gpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        // PerView layout wants a depth texture for shadow bindings 6-8.
        // Use a 1×1 depth as a stub.
        let stub_depth = device.create_texture(&gpu::TextureDescriptor {
            label: Some("material_stub_depth"),
            size: gpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Depth32Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let stub_depth_view = stub_depth.create_view(&Default::default());
        let stub_depth_array_view = stub_depth.create_view(&gpu::TextureViewDescriptor {
            label: Some("material_stub_depth_array"),
            dimension: Some(gpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let vsm_stub = crate::virtual_shadows::material_stub_resources(device);
        let local_shadow_stub = super::local_light_shadows::stub_params_buffer(device);
        let mut per_view_entries = vec![
            gpu::BindGroupEntry {
                binding: 0,
                resource: per_view_buffer.as_entire_binding(),
            },
            gpu::BindGroupEntry {
                binding: 1,
                resource: gpu::BindingResource::TextureView(white_view),
            },
            gpu::BindGroupEntry {
                binding: 2,
                resource: gpu::BindingResource::Sampler(white_samp),
            },
            gpu::BindGroupEntry {
                binding: 3,
                resource: gpu::BindingResource::TextureView(white_view),
            },
            gpu::BindGroupEntry {
                binding: 4,
                resource: gpu::BindingResource::TextureView(white_view),
            },
            gpu::BindGroupEntry {
                binding: 5,
                resource: gpu::BindingResource::Sampler(white_samp),
            },
            gpu::BindGroupEntry {
                binding: 6,
                resource: gpu::BindingResource::TextureView(&stub_depth_view),
            },
            gpu::BindGroupEntry {
                binding: 7,
                resource: gpu::BindingResource::TextureView(&stub_depth_view),
            },
            gpu::BindGroupEntry {
                binding: 8,
                resource: gpu::BindingResource::TextureView(&stub_depth_view),
            },
            gpu::BindGroupEntry {
                binding: 9,
                resource: gpu::BindingResource::Sampler(&cmp_sampler),
            },
        ];
        if let Some((_, page_table_view, params)) = vsm_stub.as_ref() {
            per_view_entries.extend([
                gpu::BindGroupEntry {
                    binding: 10,
                    resource: gpu::BindingResource::TextureView(page_table_view),
                },
                gpu::BindGroupEntry {
                    binding: 11,
                    resource: gpu::BindingResource::TextureView(&stub_depth_array_view),
                },
                gpu::BindGroupEntry {
                    binding: 12,
                    resource: params.as_entire_binding(),
                },
            ]);
        }
        super::local_light_shadows::push_material_bind_entries(
            &mut per_view_entries,
            &stub_depth_array_view,
            &local_shadow_stub,
        );
        let per_view_bg = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("material_per_view_bg"),
            layout: &layouts.per_view,
            entries: &per_view_entries,
        });
        // The stub depth texture, its views and cmp_sampler stay alive for as
        // long as the bind group does (wgpu holds its own references), so the
        // handles are simply dropped here. They used to be `mem::forget`-ed:
        // a forgotten handle never releases its reference, and every handle
        // holds the device, so no renderer's device (and none of the memory
        // heaps it had allocated, ~580 MB on a Radeon 760M) was ever freed.
        // A process that built renderers in turn (the golden suite) ran out
        // of memory after about 30.
        drop(stub_depth);
        drop(stub_depth_view);
        drop(stub_depth_array_view);
        drop(cmp_sampler);

        // Default MaterialFactors UBO.
        let default_mf = MaterialFactorsUniforms::default();
        let default_material_factors_buffer =
            device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("material_default_factors"),
                contents: bytemuck::bytes_of(&default_mf),
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            });
        // Default user-params UBO — 256 bytes of zeros (ABI §1.4).
        let default_user_params_buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("material_default_user_params"),
            size: 256,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Need a SECOND sampler here because wgpu requires distinct sampler
        // handles when binding the same logical sampler to multiple slots
        // within one BG — actually it doesn't, the same handle works fine.
        // We reuse default_sampler for every material-tex sampler slot.
        let default_per_material_bg = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("material_default_per_material_bg"),
            layout: &layouts.per_material,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::TextureView(&default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: gpu::BindingResource::Sampler(&default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 4,
                    resource: gpu::BindingResource::TextureView(&default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 5,
                    resource: gpu::BindingResource::Sampler(&default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 6,
                    resource: gpu::BindingResource::TextureView(&default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 7,
                    resource: gpu::BindingResource::Sampler(&default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 8,
                    resource: gpu::BindingResource::TextureView(&default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 9,
                    resource: gpu::BindingResource::Sampler(&default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 10,
                    resource: default_material_factors_buffer.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 11,
                    resource: default_user_params_buffer.as_entire_binding(),
                },
                // EN-011 — default black 1×1 reflection texture +
                // shared linear sampler. Replaced per-material when a
                // game calls `set_material_reflection_probe`.
                gpu::BindGroupEntry {
                    binding: 12,
                    resource: gpu::BindingResource::TextureView(&default_black_view),
                },
                gpu::BindGroupEntry {
                    binding: 13,
                    resource: gpu::BindingResource::Sampler(&default_sampler),
                },
                // EN-014 — default 1×1×1 stub array bound to all 3
                // texture-array slots, with the shared default
                // sampler at binding 17. Replaced per-slot when a
                // game calls `set_material_texture_array`.
                gpu::BindGroupEntry {
                    binding: 14,
                    resource: gpu::BindingResource::TextureView(&default_array_view),
                },
                gpu::BindGroupEntry {
                    binding: 15,
                    resource: gpu::BindingResource::TextureView(&default_array_view),
                },
                gpu::BindGroupEntry {
                    binding: 16,
                    resource: gpu::BindingResource::TextureView(&default_array_view),
                },
                gpu::BindGroupEntry {
                    binding: 17,
                    resource: gpu::BindingResource::Sampler(&default_sampler),
                },
            ],
        });

        // Phase 4b — scene-inputs scratch resources. Samplers are
        // stable across frames; the bind group itself is rebuilt
        // when a scene-colour snapshot becomes available.
        let scene_color_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("scene_color_samp"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let scene_depth_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("scene_depth_samp"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Nearest,
            min_filter: gpu::FilterMode::Nearest,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        // 1×1 black texture as the stub impulse / motion-vector slot
        // until Phase 7 wires real sources.
        let scene_stub_tex = device.create_texture_with_data(
            queue,
            &gpu::TextureDescriptor {
                label: Some("scene_inputs_stub"),
                size: gpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::Rgba8Unorm,
                usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            Default::default(),
            &[0, 0, 0, 0],
        );
        let scene_stub_view = scene_stub_tex.create_view(&Default::default());

        // Stub depth texture — Depth32Float 1×1, cleared to 1.0 (far).
        let scene_stub_depth = device.create_texture(&gpu::TextureDescriptor {
            label: Some("scene_depth_stub"),
            size: gpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Depth32Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let scene_stub_depth_view = scene_stub_depth.create_view(&Default::default());

        // EN-063 — wasm32 per_frame bind group: the UBO plus the seven
        // folded SceneInputs slots, initially bound to the same stub
        // resources `update_scene_inputs` falls back to. Rebuilt with
        // the real snapshot views each frame by `update_scene_inputs`.
        #[cfg(fold_scene_inputs)]
        let per_frame_bg = super::material_system_wasm::build_per_frame_bg_wasm(
            device,
            &layouts.per_frame,
            &per_frame_buffer,
            &scene_stub_view, // scene_color_tex stub
            &scene_color_sampler,
            &scene_stub_depth_view, // scene_depth_tex stub
            &scene_depth_sampler,
            &scene_stub_view,     // impulse_tex stub
            &scene_depth_sampler, // impulse_samp — NonFiltering, matches layout
            &scene_stub_view,     // motion_vectors stub
        );

        let mut indirection = MaterialIndirection::new(device);
        indirection.initialize_fallbacks(device, &default_white_view, &default_sampler);
        indirection.flush(device, queue);

        Self {
            skin_zero: super::vertex_formats::create_skin_zero_buffer(device),
            layouts,
            pipeline_creation_count: 0,
            pipelines: Vec::new(),
            material_ids: Vec::new(),
            indirection,
            probe_visible: Vec::new(),
            per_frame_buffer,
            per_frame_bg,
            per_view_buffer,
            per_view_bg,
            default_per_material_bg,
            _default_material_factors_buffer: default_material_factors_buffer,
            _default_user_params_buffer: default_user_params_buffer,
            _default_white_tex: default_white_tex,
            _default_white_view: default_white_view,
            _default_sampler: default_sampler,
            _default_black_tex: default_black_tex,
            default_black_view,
            _default_array_tex: default_array_tex,
            default_array_view,
            material_params_buffers: Vec::new(),
            material_per_material_bgs: Vec::new(),
            material_reflection_probe: Vec::new(),
            per_draw_pool: None,
            per_draw_scratch: Vec::new(),
            per_draw_bg: None,
            scene_inputs_bg: None,
            scene_inputs_cache: Default::default(),
            _scene_color_sampler: scene_color_sampler,
            _scene_depth_sampler: scene_depth_sampler,
            _scene_stub_tex: scene_stub_tex,
            _scene_stub_view: scene_stub_view,
            _scene_stub_depth: scene_stub_depth,
            _scene_stub_depth_view: scene_stub_depth_view,
            draw_local_cast: true,
            commands: Vec::new(),
            translucent_commands: Vec::new(),
            next_draw_slot: 0,
            prev_models: Vec::new(),
            cur_models: Vec::new(),
            prev_vp: super::IDENTITY_MAT4,
            instance_buffers: Vec::new(),
            texture_arrays: Vec::new(),
            texture_array_ids: Vec::new(),
            material_texture_arrays: Vec::new(),
            // EN-012 — per-material MaterialFactors UBOs are lazy.
            // Until a material calls `set_shading_model` /
            // `set_foliage`, it shares the default factors buffer.
            material_factors_buffers: Vec::new(),
            material_factors_data: Vec::new(),
        }
    }

    // --- Material registry --------------------------------------------

    /// Compile a material and return its handle. Handles are 1-based;
    /// 0 is reserved for "invalid material".
    pub fn compile(
        &mut self,
        device: &gpu::Device,
        wgsl_source: &str,
        profile: FragmentProfile,
        bucket: Bucket,
        reads_scene: bool,
        wants_instancing: bool,
        hdr_format: gpu::TextureFormat,
        material_format: gpu::TextureFormat,
        velocity_format: gpu::TextureFormat,
        albedo_format: gpu::TextureFormat,
        depth_format: gpu::TextureFormat,
    ) -> Result<MaterialHandle, MaterialCompileError> {
        // Inject the user's WGSL under a synthetic path so the
        // preprocessor can resolve `#include "material_abi.wgsl"` etc.
        let entry_path = "__user_material.wgsl";
        let desc = MaterialCompileDesc {
            label: "user_material",
            entry_path,
            extra_sources: &[(entry_path, wgsl_source)],
            lazy_reactive_source: Some(wgsl_source),
            profile,
            bucket,
            reads_scene,
            hdr_format,
            material_format,
            velocity_format,
            albedo_format,
            depth_format,
            vertex_buffers: &[Vertex3D::desc()],
            wants_instancing,
        };
        let pipeline = compile_material(device, &self.layouts, &desc)?;
        let created = 1 + u64::from(pipeline.reflection_pipeline.is_some());
        self.pipeline_creation_count = self.pipeline_creation_count.saturating_add(created);
        self.pipelines.push(Some(pipeline));
        let material_id = self
            .indirection
            .allocate_material(device, GpuMaterialRecord::default());
        self.material_ids.push(material_id);
        self.probe_visible.push(true);
        Ok(self.pipelines.len() as MaterialHandle)
    }

    /// Set whether a material's draws render into planar-reflection
    /// probes (default true). See `probe_visible` field docs.
    pub fn set_probe_visible(&mut self, material: MaterialHandle, visible: bool) {
        if material >= 1 {
            if let Some(slot) = self.probe_visible.get_mut(material as usize - 1) {
                *slot = visible;
            }
        }
    }

    pub fn material_probe_visible(&self, material: MaterialHandle) -> bool {
        if material < 1 {
            return true;
        }
        self.probe_visible
            .get(material as usize - 1)
            .copied()
            .unwrap_or(true)
    }

    // --- Frame lifecycle ----------------------------------------------

    /// Write the per-frame + per-view UBOs. Safe to call any time
    /// before `dispatch`; callers should call exactly once per frame
    /// to keep `PerFrame.time` accurate. Does NOT clear the commands
    /// list — that's `reset_frame`'s job (called at begin_frame, not
    /// end_frame, so draws submitted during the frame survive).
    pub fn update_frame_uniforms(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        per_frame: &PerFrameUniforms,
        per_view: &PerViewUniforms,
    ) {
        self.per_frame_buffer.write(queue, per_frame);
        queue.write_buffer(&self.per_view_buffer, 0, bytemuck::bytes_of(per_view));
        self.indirection.flush(device, queue);
    }

    /// Shadow-flicker fix — re-upload just PerView's trailing shadow
    /// fields. `update_frame_uniforms` runs BEFORE the shadow pass fits
    /// this frame's cascade VPs, so PerView otherwise carries the
    /// PREVIOUS frame's matrices while the depth maps hold this frame's
    /// content — a one-frame mismatch that flashes acne bands across
    /// material-path receivers whenever the fit moves (the deferred path
    /// reads the freshly-written lighting buffer and never had this).
    /// Called from `record_shadow_pass` after the fit; queued buffer
    /// writes all apply before any of this frame's draws execute, so
    /// this patch wins over the earlier stale upload.
    pub fn refresh_shadow_uniforms(
        &self,
        queue: &gpu::Queue,
        shadow_splits: [f32; 4],
        shadow_view: [[f32; 4]; 4],
        shadow_cascades: [[[f32; 4]; 4]; 3],
    ) {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct ShadowTail {
            shadow_splits: [f32; 4],
            shadow_view: [[f32; 4]; 4],
            shadow_cascades: [[[f32; 4]; 4]; 3],
        }
        let tail = ShadowTail {
            shadow_splits,
            shadow_view,
            shadow_cascades,
        };
        // The shadow fields are the last three in PerViewUniforms; Pod
        // guarantees no padding, so the tail offset is exact.
        let offset =
            (std::mem::size_of::<PerViewUniforms>() - std::mem::size_of::<ShadowTail>()) as u64;
        queue.write_buffer(&self.per_view_buffer, offset, bytemuck::bytes_of(&tail));
    }

    /// Reset the per-draw slot cursor. Commands lists are cleared by
    /// the Renderer from its own `begin_frame` so the order of reset
    /// vs. submit is deterministic.
    ///
    /// EN-022 — also rotates the per-slot model history: this frame's
    /// models become the previous frame's, and `prev_vp` is set to the
    /// VP that was current when those models were submitted.
    pub fn reset_draw_slot(&mut self, prev_vp: [[f32; 4]; 4]) {
        self.next_draw_slot = 0;
        self.per_draw_scratch.clear();
        std::mem::swap(&mut self.prev_models, &mut self.cur_models);
        self.cur_models.clear();
        self.prev_vp = prev_vp;
    }

    /// EN-022: apply current jitter to the previous unjittered VP so
    /// motion vectors exclude jitter (called after `reset_draw_slot`).
    pub fn set_velocity_reference_vp(&mut self, vp: [[f32; 4]; 4]) {
        self.prev_vp = vp;
    }

    /// A camera cut has no meaningful object-motion predecessor. Fresh draws
    /// fall back to their current model, producing zero cut-frame velocity.
    pub(super) fn reset_motion_history(&mut self) {
        self.prev_models.clear();
    }

    /// Set/replace ≤256 B of per-material user parameters. Empty input
    /// restores the shared zero UBO; storage is otherwise reused.
    pub fn set_user_params(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        handle: MaterialHandle,
        params: &[u8],
    ) -> Result<(), &'static str> {
        if handle == 0 {
            return Err("invalid material handle");
        }
        let idx = (handle - 1) as usize;
        if idx >= self.pipelines.len() || self.pipelines[idx].is_none() {
            return Err("material handle not registered");
        }
        if params.len() > 256 {
            return Err("user_params exceeds 256-byte cap");
        }

        // Grow parallel vectors so handle index is valid.
        while self.material_params_buffers.len() <= idx {
            self.material_params_buffers.push(None);
            self.material_per_material_bgs.push(None);
        }

        // Reverting to default — drop the per-material entries.
        if params.is_empty() {
            self.material_params_buffers[idx] = None;
            self.material_per_material_bgs[idx] = None;
            return Ok(());
        }

        // Allocate the per-material UBO + BG on first set. Padded to 256 B
        // so the ABI cap is reflected in the buffer size and write_buffer
        // never partially fills. EN-011 bindings 12/13 default to the
        // shared 1×1 black reflection texture; if a probe was previously
        // linked via `set_reflection_probe`, the reflection BG will be
        // rebuilt by that path the next time the link changes.
        if self.material_params_buffers[idx].is_none() {
            let buf = device.create_buffer(&gpu::BufferDescriptor {
                label: Some("material_user_params"),
                size: 256,
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            // EN-012 — resolve the per-material factors UBO so a
            // material that previously called `set_shading_model` /
            // `set_foliage` keeps its custom factors at binding 10
            // when user_params is later set on it.
            let factors_buf: &gpu::Buffer = self
                .material_factors_buffers
                .get(idx)
                .and_then(|b| b.as_ref())
                .unwrap_or(&self._default_material_factors_buffer);
            // EN-014 BUG FIX: this used to hardcode the 1×1 stub array on
            // bindings 14/15/16, so setting user params AFTER linking a texture
            // array silently unbound the array — the material kept sampling the
            // stub and every fetch came back empty. Nothing errored; the pixels
            // simply never appeared. Resolve the links like every other
            // BG-build path does.
            let [albedo_view, normal_view, mr_view] = self.resolve_array_views(idx);
            let bg = device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("material_per_material_bg_user"),
                layout: &self.layouts.per_material,
                entries: &[
                    gpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu::BindingResource::TextureView(&self._default_white_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 1,
                        resource: gpu::BindingResource::Sampler(&self._default_sampler),
                    },
                    gpu::BindGroupEntry {
                        binding: 2,
                        resource: gpu::BindingResource::TextureView(&self._default_white_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 3,
                        resource: gpu::BindingResource::Sampler(&self._default_sampler),
                    },
                    gpu::BindGroupEntry {
                        binding: 4,
                        resource: gpu::BindingResource::TextureView(&self._default_white_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 5,
                        resource: gpu::BindingResource::Sampler(&self._default_sampler),
                    },
                    gpu::BindGroupEntry {
                        binding: 6,
                        resource: gpu::BindingResource::TextureView(&self._default_white_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 7,
                        resource: gpu::BindingResource::Sampler(&self._default_sampler),
                    },
                    gpu::BindGroupEntry {
                        binding: 8,
                        resource: gpu::BindingResource::TextureView(&self._default_white_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 9,
                        resource: gpu::BindingResource::Sampler(&self._default_sampler),
                    },
                    gpu::BindGroupEntry {
                        binding: 10,
                        resource: factors_buf.as_entire_binding(),
                    },
                    gpu::BindGroupEntry {
                        binding: 11,
                        resource: buf.as_entire_binding(),
                    },
                    gpu::BindGroupEntry {
                        binding: 12,
                        resource: gpu::BindingResource::TextureView(&self.default_black_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 13,
                        resource: gpu::BindingResource::Sampler(&self._default_sampler),
                    },
                    gpu::BindGroupEntry {
                        binding: 14,
                        resource: gpu::BindingResource::TextureView(albedo_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 15,
                        resource: gpu::BindingResource::TextureView(normal_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 16,
                        resource: gpu::BindingResource::TextureView(mr_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 17,
                        resource: gpu::BindingResource::Sampler(&self._default_sampler),
                    },
                ],
            });
            self.material_params_buffers[idx] = Some(buf);
            self.material_per_material_bgs[idx] = Some(bg);
        }

        // Pad short writes to 256 B so write_buffer doesn't read past `params`.
        let mut padded = [0u8; 256];
        padded[..params.len()].copy_from_slice(params);
        let buf = self.material_params_buffers[idx].as_ref().unwrap();
        queue.write_buffer(buf, 0, &padded);
        Ok(())
    }

    /// Per-material BG when set, otherwise the shared default.
    pub(crate) fn per_material_bg_for(&self, handle: MaterialHandle) -> &gpu::BindGroup {
        let idx = (handle as usize).wrapping_sub(1);
        self.material_per_material_bgs
            .get(idx)
            .and_then(|b| b.as_ref())
            .unwrap_or(&self.default_per_material_bg)
    }

    /// EN-011 — link a material to a planar reflection probe's RT
    /// view. The per-material bind group is rebuilt so binding 12
    /// resolves to the probe's `color_view` instead of the default
    /// 1×1 black texture. Subsequent draws of `handle` see the
    /// probe's contents.
    ///
    /// Pass `probe_view = None` (or revert to the default by passing
    /// `&self.default_black_view` from the caller side) to unlink.
    /// The `probe_handle` is opaque to this method — it's stored
    /// purely so `material_reflection_probe[idx]` reflects the link
    /// for diagnostics + the renderer's per-frame dispatch.
    ///
    /// The wgpu Texture identity is stable for the probe's lifetime,
    /// so we DON'T need to rebuild this bind group every frame; the
    /// engine repaints the probe's texture but the same view keeps
    /// pointing at it.
    ///
    /// Why we route through here vs direct field access: the BG
    /// also needs to bind a user-params UBO (binding 11) — either
    /// the per-material UBO when one was allocated by
    /// `set_user_params`, or the shared default zero-UBO. This
    /// helper picks the right one.
    pub fn set_reflection_probe(
        &mut self,
        device: &gpu::Device,
        handle: MaterialHandle,
        probe_handle: u32,
        probe_view: &gpu::TextureView,
    ) -> Result<(), &'static str> {
        if handle == 0 {
            return Err("invalid material handle");
        }
        let idx = (handle - 1) as usize;
        if idx >= self.pipelines.len() || self.pipelines[idx].is_none() {
            return Err("material handle not registered");
        }

        // Grow parallel vectors so the index is in bounds. We grow
        // BOTH params + reflection registries together — they share
        // an index domain (MaterialHandle - 1).
        while self.material_params_buffers.len() <= idx {
            self.material_params_buffers.push(None);
            self.material_per_material_bgs.push(None);
        }
        while self.material_reflection_probe.len() <= idx {
            self.material_reflection_probe.push(None);
        }
        self.material_reflection_probe[idx] = Some(probe_handle);

        // Resolve binding 11 — per-material UBO if one's been
        // allocated, else the shared zero-init default.
        let user_params_buf: &gpu::Buffer = self
            .material_params_buffers
            .get(idx)
            .and_then(|b| b.as_ref())
            .unwrap_or(&self._default_user_params_buffer);

        // EN-012 — resolve binding 10 to the per-material factors UBO
        // when one's been allocated by `set_shading_model` /
        // `set_foliage`. Otherwise the reflection-probe rebind would
        // silently revert a foliage-flagged material back to the
        // default factors at binding 10.
        let factors_buf: &gpu::Buffer = self
            .material_factors_buffers
            .get(idx)
            .and_then(|b| b.as_ref())
            .unwrap_or(&self._default_material_factors_buffer);

        // EN-014 — resolve binding 14/15/16 from any per-material
        // texture-array links so a probe-bound material doesn't lose
        // its splat layers when the BG gets rebuilt.
        let [albedo_view, normal_view, mr_view] = self.resolve_array_views(idx);

        let bg = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("material_per_material_bg_reflection"),
            layout: &self.layouts.per_material,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 4,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 5,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 6,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 7,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 8,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 9,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 10,
                    resource: factors_buf.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 11,
                    resource: user_params_buf.as_entire_binding(),
                },
                // EN-011 — probe's color view + a filtering sampler.
                gpu::BindGroupEntry {
                    binding: 12,
                    resource: gpu::BindingResource::TextureView(probe_view),
                },
                gpu::BindGroupEntry {
                    binding: 13,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                // EN-014 — resolved texture arrays + shared sampler.
                gpu::BindGroupEntry {
                    binding: 14,
                    resource: gpu::BindingResource::TextureView(albedo_view),
                },
                gpu::BindGroupEntry {
                    binding: 15,
                    resource: gpu::BindingResource::TextureView(normal_view),
                },
                gpu::BindGroupEntry {
                    binding: 16,
                    resource: gpu::BindingResource::TextureView(mr_view),
                },
                gpu::BindGroupEntry {
                    binding: 17,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
            ],
        });
        self.material_per_material_bgs[idx] = Some(bg);
        Ok(())
    }

    /// EN-014 — resolve the 3 D2Array texture views for a material
    /// (albedo / normal / MR), falling back to the shared 1×1×1 stub
    /// when the slot has no link. Returns borrowed views that share
    /// the lifetime of `self`. Callers use these to populate bindings
    /// 14/15/16 when (re)building a per-material BG.
    fn resolve_array_views(&self, idx: usize) -> [&gpu::TextureView; 3] {
        let mut out: [&gpu::TextureView; 3] = [
            &self.default_array_view,
            &self.default_array_view,
            &self.default_array_view,
        ];
        if let Some(slots) = self.material_texture_arrays.get(idx) {
            for (slot, link) in slots.iter().enumerate() {
                if let Some(handle) = link {
                    let h = *handle as usize;
                    if h > 0 {
                        if let Some(Some(arr)) = self.texture_arrays.get(h - 1) {
                            out[slot] = &arr.view;
                        }
                    }
                }
            }
        }
        out
    }

    /// EN-012 — resolve the per-material `MaterialFactors` UBO for
    /// `idx`, falling back to the shared default buffer when no
    /// per-material factors UBO has been allocated yet. Used by every
    /// per-material BG-build path so EN-011 / EN-014 rebinds don't
    /// silently revert a material's foliage / shading-model state to
    /// the default factors.
    fn resolve_factors_buffer(&self, idx: usize) -> &gpu::Buffer {
        self.material_factors_buffers
            .get(idx)
            .and_then(|b| b.as_ref())
            .unwrap_or(&self._default_material_factors_buffer)
    }

    /// EN-012 — ensure a per-material `MaterialFactorsUniforms` UBO
    /// exists for `idx`, allocating + initialising from the default
    /// values on first use. Returns mutable access to the CPU mirror
    /// so the caller can mutate one field then write back via
    /// `flush_material_factors`. Grows `material_factors_buffers` /
    /// `material_factors_data` so `idx` is in bounds.
    fn ensure_material_factors(
        &mut self,
        device: &gpu::Device,
        idx: usize,
    ) -> &mut MaterialFactorsUniforms {
        while self.material_factors_buffers.len() <= idx {
            self.material_factors_buffers.push(None);
            self.material_factors_data
                .push(MaterialFactorsUniforms::default());
        }
        if self.material_factors_buffers[idx].is_none() {
            // Allocate a fresh per-material factors UBO seeded with the
            // current CPU-side data (defaults on first call).
            let init = self.material_factors_data[idx];
            let buf = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("material_factors_per_material"),
                contents: bytemuck::bytes_of(&init),
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            });
            self.material_factors_buffers[idx] = Some(buf);
        }
        &mut self.material_factors_data[idx]
    }

    /// EN-012 — write the current CPU-side `MaterialFactorsUniforms`
    /// for `idx` to the per-material UBO. Caller must have previously
    /// called `ensure_material_factors` so the buffer exists.
    fn flush_material_factors(&mut self, queue: &gpu::Queue, idx: usize) {
        if let Some(Some(buf)) = self.material_factors_buffers.get(idx) {
            let data = &self.material_factors_data[idx];
            queue.write_buffer(buf, 0, bytemuck::bytes_of(data));
        }
        self.sync_gpu_material_record(idx);
    }

    fn sync_gpu_material_record(&mut self, idx: usize) {
        let Some(&material_id) = self.material_ids.get(idx) else {
            return;
        };
        let factors = self
            .material_factors_data
            .get(idx)
            .copied()
            .unwrap_or_default();
        let mut record = GpuMaterialRecord {
            base_color: factors.base_color,
            metal_rough: factors.metal_rough,
            emissive: factors.emissive,
            shading_model: factors.shading_model,
            foliage_params: factors.foliage_params,
            ..GpuMaterialRecord::default()
        };
        if let Some(array_links) = self.material_texture_arrays.get(idx) {
            let resolve = |link: Option<u32>| {
                link.and_then(|handle| {
                    self.texture_array_ids
                        .get(handle.saturating_sub(1) as usize)
                        .copied()
                })
                .unwrap_or(TextureId::FALLBACK)
                .raw()
            };
            record.texture_ids_1[2] = resolve(array_links[0]);
            record.texture_ids_1[3] = resolve(array_links[1]);
            record.texture_ids_2[0] = resolve(array_links[2]);
        }
        self.indirection.update_material(material_id, record);
    }

    /// EN-012 — rebuild the per-material BG for `idx` after a
    /// MaterialFactors mutation. Resolves the per-material UBO,
    /// user_params UBO, reflection-probe view, and texture-array
    /// views from the current state so we don't clobber any of the
    /// EN-005/EN-011/EN-014 wiring. Caller is responsible for
    /// passing `probe_view` (the renderer wrapper looks the linked
    /// probe up via `material_reflection_probe_handle` and supplies
    /// either the probe's RT view or the default 1×1 black view).
    fn rebuild_per_material_bg(
        &mut self,
        device: &gpu::Device,
        idx: usize,
        probe_view: &gpu::TextureView,
    ) {
        // Grow parallel BG vector so `idx` is in bounds.
        while self.material_per_material_bgs.len() <= idx {
            self.material_params_buffers.push(None);
            self.material_per_material_bgs.push(None);
        }

        let factors_buf: &gpu::Buffer = self.resolve_factors_buffer(idx);
        let user_params_buf: &gpu::Buffer = self
            .material_params_buffers
            .get(idx)
            .and_then(|b| b.as_ref())
            .unwrap_or(&self._default_user_params_buffer);
        let [albedo_view, normal_view, mr_view] = self.resolve_array_views(idx);

        let bg = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("material_per_material_bg_factors"),
            layout: &self.layouts.per_material,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 4,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 5,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 6,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 7,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 8,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 9,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 10,
                    resource: factors_buf.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 11,
                    resource: user_params_buf.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 12,
                    resource: gpu::BindingResource::TextureView(probe_view),
                },
                gpu::BindGroupEntry {
                    binding: 13,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 14,
                    resource: gpu::BindingResource::TextureView(albedo_view),
                },
                gpu::BindGroupEntry {
                    binding: 15,
                    resource: gpu::BindingResource::TextureView(normal_view),
                },
                gpu::BindGroupEntry {
                    binding: 16,
                    resource: gpu::BindingResource::TextureView(mr_view),
                },
                gpu::BindGroupEntry {
                    binding: 17,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
            ],
        });
        self.material_per_material_bgs[idx] = Some(bg);
    }

    /// EN-012 — set the shading model for a material (`0` = default
    /// lit, `1` = foliage, `2` = subsurface — V2 stub). Lazily
    /// allocates a per-material `MaterialFactors` UBO on first call,
    /// then rebuilds the per-material BG so subsequent draws sample
    /// the new shading model. Caller passes `probe_view` so EN-011
    /// reflection links survive — see `Renderer::set_material_shading_model`.
    pub fn set_material_shading_model(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        material: MaterialHandle,
        model: u32,
        probe_view: &gpu::TextureView,
    ) -> Result<(), &'static str> {
        if material == 0 {
            return Err("invalid material handle");
        }
        let idx = (material - 1) as usize;
        if idx >= self.pipelines.len() || self.pipelines[idx].is_none() {
            return Err("material handle not registered");
        }
        {
            let factors = self.ensure_material_factors(device, idx);
            factors.shading_model[0] = model as f32;
        }
        self.flush_material_factors(queue, idx);
        self.rebuild_per_material_bg(device, idx, probe_view);
        Ok(())
    }

    /// EN-012 — set the foliage shading parameters for a material.
    /// Only takes effect when `shading_model == 1` (foliage). Updates
    /// `MaterialFactors.shading_model.yzw` (transmission_color) and
    /// `foliage_params.xy` (transmission_amount, wrap_factor). Lazily
    /// allocates a per-material UBO on first call.
    pub fn set_material_foliage(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        material: MaterialHandle,
        trans_color: [f32; 3],
        trans_amount: f32,
        wrap_factor: f32,
        probe_view: &gpu::TextureView,
    ) -> Result<(), &'static str> {
        if material == 0 {
            return Err("invalid material handle");
        }
        let idx = (material - 1) as usize;
        if idx >= self.pipelines.len() || self.pipelines[idx].is_none() {
            return Err("material handle not registered");
        }
        {
            let factors = self.ensure_material_factors(device, idx);
            factors.shading_model[1] = trans_color[0];
            factors.shading_model[2] = trans_color[1];
            factors.shading_model[3] = trans_color[2];
            factors.foliage_params[0] = trans_amount;
            factors.foliage_params[1] = wrap_factor;
        }
        self.flush_material_factors(queue, idx);
        self.rebuild_per_material_bg(device, idx, probe_view);
        Ok(())
    }

    /// EN-014 — link a texture array to a material's per-material
    /// bind-group at one of three slots (0 = albedo, 1 = normal,
    /// 2 = MR). Pass `array = 0` to revert the slot to the default
    /// 1×1×1 stub. The per-material BG is rebuilt so subsequent draws
    /// see the new array view at @binding 14/15/16.
    ///
    /// `probe_view` is the binding-12 source — the caller (typically
    /// `Renderer::set_material_texture_array`) resolves the
    /// material's currently-linked reflection probe and passes its
    /// `color_view` here, or `&self.default_black_view` to default.
    /// This indirection keeps EN-011 reflection links live across
    /// EN-014 rebinds without the MaterialSystem having to reach
    /// into the Renderer's probe registry. Out-of-range slots /
    /// unknown handles are no-ops with a diagnostic.
    pub fn set_material_texture_array(
        &mut self,
        device: &gpu::Device,
        material: MaterialHandle,
        slot: u32,
        array: u32,
        probe_view: &gpu::TextureView,
    ) {
        if material == 0 {
            return;
        }
        let idx = (material - 1) as usize;
        if idx >= self.pipelines.len() || self.pipelines[idx].is_none() {
            eprintln!("[texture_array] unknown material handle {material}");
            return;
        }
        if slot >= 3 {
            eprintln!("[texture_array] slot {slot} out of range (0..=2)");
            return;
        }
        if array != 0 {
            let h = array as usize;
            if h == 0 || h > self.texture_arrays.len() || self.texture_arrays[h - 1].is_none() {
                eprintln!("[texture_array] unknown array handle {array}");
                return;
            }
        }

        // Grow the link table so `idx` is in bounds. Parallel to
        // the params + reflection registries but not strictly tied
        // to either — texture-array links are independent.
        while self.material_texture_arrays.len() <= idx {
            self.material_texture_arrays.push([None, None, None]);
        }
        let link = if array == 0 { None } else { Some(array) };
        self.material_texture_arrays[idx][slot as usize] = link;
        self.sync_gpu_material_record(idx);

        // Rebuild the per-material BG. Resolve user_params from
        // existing state so we don't clobber EN-005 links.
        while self.material_params_buffers.len() <= idx {
            self.material_params_buffers.push(None);
            self.material_per_material_bgs.push(None);
        }
        let user_params_buf: &gpu::Buffer = self
            .material_params_buffers
            .get(idx)
            .and_then(|b| b.as_ref())
            .unwrap_or(&self._default_user_params_buffer);
        // EN-012 — preserve any per-material MaterialFactors UBO
        // across an EN-014 array rebind.
        let factors_buf: &gpu::Buffer = self
            .material_factors_buffers
            .get(idx)
            .and_then(|b| b.as_ref())
            .unwrap_or(&self._default_material_factors_buffer);

        let [albedo_view, normal_view, mr_view] = self.resolve_array_views(idx);

        let bg = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("material_per_material_bg_array"),
            layout: &self.layouts.per_material,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 4,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 5,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 6,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 7,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 8,
                    resource: gpu::BindingResource::TextureView(&self._default_white_view),
                },
                gpu::BindGroupEntry {
                    binding: 9,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 10,
                    resource: factors_buf.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 11,
                    resource: user_params_buf.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 12,
                    resource: gpu::BindingResource::TextureView(probe_view),
                },
                gpu::BindGroupEntry {
                    binding: 13,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 14,
                    resource: gpu::BindingResource::TextureView(albedo_view),
                },
                gpu::BindGroupEntry {
                    binding: 15,
                    resource: gpu::BindingResource::TextureView(normal_view),
                },
                gpu::BindGroupEntry {
                    binding: 16,
                    resource: gpu::BindingResource::TextureView(mr_view),
                },
                gpu::BindGroupEntry {
                    binding: 17,
                    resource: gpu::BindingResource::Sampler(&self._default_sampler),
                },
            ],
        });
        self.material_per_material_bgs[idx] = Some(bg);
    }

    /// EN-014 — accessor for `material_reflection_probe[idx]`. The
    /// Renderer wrapper uses this to resolve the currently-linked
    /// probe handle when rebuilding the BG via
    /// `set_material_texture_array`. Returns `None` for unset / out-
    /// of-range / unlinked materials.
    pub fn material_reflection_probe_handle(&self, material: MaterialHandle) -> Option<u32> {
        if material == 0 {
            return None;
        }
        let idx = (material as usize).checked_sub(1)?;
        self.material_reflection_probe.get(idx).copied().flatten()
    }

    /// Convenience — true if either bucket has queued work this frame.
    pub fn any_commands(&self) -> bool {
        !self.commands.is_empty() || !self.translucent_commands.is_empty()
    }

    /// Submit a draw against a compiled material. Allocates (or reuses)
    /// a per-draw UBO slot, writes the MVP / model / tint / skin info,
    /// and queues the command for dispatch.
    pub fn submit_draw(
        &mut self,
        device: &gpu::Device,
        joint_buffer: &gpu::Buffer,
        material: MaterialHandle,
        mesh_handle: u64,
        mesh_idx: usize,
        mvp: [[f32; 4]; 4],
        model: [[f32; 4]; 4],
        // EN-022: ignored — callers historically passed the CURRENT mvp
        // here, zeroing every motion vector. The real previous-frame
        // transform is reconstructed from the per-slot model history.
        _legacy_prev_mvp: [[f32; 4]; 4],
        tint: [f32; 4],
        skin_info: [u32; 4],
    ) {
        let idx = material as usize;
        if material == 0 || idx > self.pipelines.len() {
            return;
        }
        let bucket = match self.pipelines[idx - 1].as_ref() {
            Some(p) => p.bucket,
            None => return,
        };

        let slot = self.next_draw_slot;
        self.next_draw_slot += 1;
        self.ensure_draw_slot(device, joint_buffer, slot);

        // EN-022 — draw identity is the submission slot (stable order
        // frame-to-frame, same convention the cached-model path uses).
        // A fresh slot (first frame, or the frame after a draw-count
        // change) falls back to the current model = zero object motion.
        let prev_model = self.prev_models.get(slot).copied().unwrap_or(model);
        let prev_mvp = super::mat4_multiply(self.prev_vp, prev_model);
        if self.cur_models.len() <= slot {
            self.cur_models.resize(slot + 1, model);
        }
        self.cur_models[slot] = model;

        let per_draw = PerDrawUniforms {
            mvp,
            model,
            prev_mvp,
            model_tint: tint,
            skin_info,
        };
        self.per_draw_scratch.push(PerDrawSlot::new(per_draw));

        let cmd = MaterialDrawCommand {
            material,
            mesh_handle,
            mesh_idx,
            draw_slot: slot,
            view_depth: mvp[3][3],
            instance: None,
            model,
            local_cast: self.draw_local_cast,
        };
        if bucket.is_translucent() {
            self.translucent_commands.push(cmd);
        } else {
            self.commands.push(cmd);
        }
    }

    /// EN-001 — submit an instanced draw. Identical to `submit_draw`
    /// except the engine binds vertex slot 1 to the registered
    /// instance buffer and emits `draw_indexed(.., 0..count)`. The
    /// pipeline must have been compiled with `wants_instancing=true`
    /// (use `compile_material_instanced` on the renderer).
    ///
    /// `model` / `mvp` here are the instance-local→world fallback
    /// transform — the per-instance buffer's `instance_pos`/`rot_y`/
    /// `scale` typically dominate, so callers usually pass identity
    /// for `model` and the camera VP for `mvp`. `tint` is multiplied
    /// per-draw (in addition to the per-instance tint).
    pub fn submit_draw_instanced(
        &mut self,
        device: &gpu::Device,
        joint_buffer: &gpu::Buffer,
        material: MaterialHandle,
        mesh_handle: u64,
        mesh_idx: usize,
        instance_buffer: u32,
        instance_count: u32,
        mvp: [[f32; 4]; 4],
        model: [[f32; 4]; 4],
        // EN-022: ignored — see submit_draw.
        _legacy_prev_mvp: [[f32; 4]; 4],
        tint: [f32; 4],
        skin_info: [u32; 4],
        keep: f32,
    ) {
        let idx = material as usize;
        if material == 0 || idx > self.pipelines.len() {
            return;
        }
        let bucket = match self.pipelines[idx - 1].as_ref() {
            Some(p) => p.bucket,
            None => return,
        };

        let slot = self.next_draw_slot;
        self.next_draw_slot += 1;
        self.ensure_draw_slot(device, joint_buffer, slot);

        // EN-022 — same slot-history reconstruction as submit_draw.
        // Instance transforms live in the (static) instance buffer, so
        // prev vs current only differ by the fallback model + camera;
        // per-instance wind sway derives its own previous position in
        // the vertex shader from frame.time - frame.delta_time.
        let prev_model = self.prev_models.get(slot).copied().unwrap_or(model);
        let prev_mvp = super::mat4_multiply(self.prev_vp, prev_model);
        if self.cur_models.len() <= slot {
            self.cur_models.resize(slot + 1, model);
        }
        self.cur_models[slot] = model;

        let per_draw = PerDrawUniforms {
            mvp,
            model,
            prev_mvp,
            model_tint: tint,
            skin_info,
        };
        self.per_draw_scratch.push(PerDrawSlot::new(per_draw));

        let cmd = MaterialDrawCommand {
            material,
            mesh_handle,
            mesh_idx,
            draw_slot: slot,
            // Instanced draws sort as a group by their fallback-transform
            // pivot — per-instance ordering inside one buffer is the
            // standard engine limitation.
            view_depth: mvp[3][3],
            instance: Some(InstanceDrawInfo {
                buffer_handle: instance_buffer,
                count: instance_count,
                keep: if keep.is_finite() {
                    keep.clamp(0.0, 1.0)
                } else {
                    1.0
                },
            }),
            model,
            local_cast: self.draw_local_cast,
        };
        if bucket.is_translucent() {
            self.translucent_commands.push(cmd);
        } else {
            self.commands.push(cmd);
        }
    }

    /// Make room for `slot`: a pool twice the size, with a new bind group.
    /// Only when a frame has more draws than any before it, and before anything
    /// is recorded: commands name their slot, not the bind group.
    fn ensure_draw_slot(&mut self, device: &gpu::Device, joint_buffer: &gpu::Buffer, slot: usize) {
        let needed = ((slot + 1) * std::mem::size_of::<PerDrawSlot>()) as u64;
        if self
            .per_draw_pool
            .as_ref()
            .is_some_and(|p| p.size() >= needed)
        {
            return;
        }
        let pool = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("material_per_draw_pool"),
            size: needed.next_power_of_two().max(64 * 256),
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.per_draw_bg = Some(device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("material_per_draw_bg"),
            layout: &self.layouts.per_draw,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                        buffer: &pool,
                        offset: 0,
                        size: std::num::NonZeroU64::new(
                            std::mem::size_of::<PerDrawUniforms>() as u64
                        ),
                    }),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: joint_buffer.as_entire_binding(),
                },
            ],
        }));
        self.per_draw_pool = Some(pool);
    }

    /// Bind group 3 for the draw in `slot`.
    pub(super) fn bind_per_draw(&self, pass: &mut gpu::RenderPass<'_>, slot: usize) {
        let offset = (slot * std::mem::size_of::<PerDrawSlot>()) as u32;
        pass.set_bind_group(3, self.per_draw_bg.as_ref(), &[offset]);
    }

    /// Upload this frame's per-draw uniforms. Once per frame (per view when
    /// the screen is split), after the last `submit_draw*` and before the
    /// commands that use them are submitted.
    pub fn flush_per_draw(&self, queue: &gpu::Queue) {
        if let (Some(pool), false) = (&self.per_draw_pool, self.per_draw_scratch.is_empty()) {
            queue.write_buffer(pool, 0, bytemuck::cast_slice(&self.per_draw_scratch));
        }
    }

    /// Dispatch all queued material draws. Caller owns the render pass;
    /// this method binds the pipelines + groups + meshes and issues
    /// indexed draws. `mesh_fetch` is a closure that returns
    /// a shared/dedicated [`MeshDrawRef`](super::MeshDrawRef) for a given
    /// (mesh_handle, mesh_idx) — lets the renderer hand over its
    /// `model_gpu_cache` without this module taking a dependency on it.
    pub(crate) fn dispatch<'pass, F>(
        &'pass self,
        pass: &mut gpu::RenderPass<'pass>,
        planes: Option<&[[f32; 4]; 6]>,
        lod_eye: Option<[f32; 3]>,
        mesh_fetch: F,
    ) where
        F: FnMut(u64, usize) -> Option<(super::MeshDrawRef<'pass>, [f32; 3], [f32; 3])>,
    {
        let bg = &self.per_view_bg;
        self.dispatch_with_view(pass, bg, |_| true, false, planes, lod_eye, mesh_fetch);
    }

    /// EN-011 — like `dispatch`, but uses a caller-supplied PerView
    /// bind group (so the planar-reflection pass can render the same
    /// draws against a mirrored camera UBO) and skips any command
    /// whose material handle the `accept` predicate rejects (so the
    /// reflection pass can drop hardcoded-excluded materials —
    /// foliage, particles, grass — without touching the original
    /// command list).
    ///
    /// `accept` is consulted once per command; the engine passes a
    /// closure that closes over a small `HashSet<MaterialHandle>` of
    /// excluded material handles.
    ///
    /// EN-011 V2 — `use_reflection_pipeline` swaps in the material's
    /// sibling pipeline (cull_mode flipped) when one was compiled.
    /// Falls back to the main pipeline if no reflection variant
    /// exists (translucent / cutout materials, where the original
    /// pipeline already cull-mode = None and no flip is needed).
    pub(crate) fn dispatch_with_view<'pass, F, A>(
        &'pass self,
        pass: &mut gpu::RenderPass<'pass>,
        per_view_bg: &'pass gpu::BindGroup,
        mut accept: A,
        use_reflection_pipeline: bool,
        // View frustum for instance-tile culling (`mesh_fetch` supplies
        // the mesh's local AABB). None = no per-tile culling.
        planes: Option<&[[f32; 4]; 6]>,
        // EN-060: the eye the bound view UBO carries, for distance thinning
        // of instance buffers that asked for it. None = no thinning.
        lod_eye: Option<[f32; 3]>,
        mut mesh_fetch: F,
    ) where
        F: FnMut(u64, usize) -> Option<(super::MeshDrawRef<'pass>, [f32; 3], [f32; 3])>,
        A: FnMut(MaterialHandle) -> bool,
    {
        if self.commands.is_empty() {
            return;
        }

        // The material and vertex format (vertex_formats.rs) bound last.
        let mut bound: Option<(MaterialHandle, super::VertexLayout)> = None;
        for cmd in &self.commands {
            if !accept(cmd.material) {
                continue;
            }
            let mat = match self.pipelines.get(cmd.material as usize - 1) {
                Some(Some(m)) => m,
                _ => continue,
            };
            // Probe passes (use_reflection_pipeline) present the
            // 4-attachment opaque G-buffer layout. Translucent-
            // profile pipelines are single-target — binding one
            // there is a wgpu validation panic — and reads_scene
            // materials expect a group-4 bind the probe pass never
            // provides. Skip both.
            if use_reflection_pipeline
                && (matches!(mat.profile, FragmentProfile::Translucent) || mat.reads_scene)
            {
                continue;
            }
            if let Some((mesh, lmin, lmax)) = mesh_fetch(cmd.mesh_handle, cmd.mesh_idx) {
                if bound != Some((cmd.material, mesh.layout)) {
                    let pipeline = if use_reflection_pipeline {
                        mat.reflection_pipeline.as_ref().unwrap_or(&mat.pipeline)
                    } else {
                        &mat.pipeline
                    };
                    pass.set_pipeline(pipeline.get(mesh.layout));
                    pass.set_bind_group(0, &self.per_frame_bg, &[]);
                    pass.set_bind_group(1, per_view_bg, &[]);
                    pass.set_bind_group(2, self.per_material_bg_for(cmd.material), &[]);
                    bound = Some((cmd.material, mesh.layout));
                }
                self.bind_per_draw(pass, cmd.draw_slot);
                pass.set_vertex_buffer(0, mesh.vertex.slice(..));
                super::vertex_formats::bind_skin_zero(
                    pass,
                    mesh.layout,
                    super::vertex_formats::zero_slot(u32::from(mat.wants_instancing)),
                    &self.skin_zero,
                );
                pass.set_index_buffer(mesh.index.slice(..), gpu::IndexFormat::Uint32);
                let instance_range = self.bind_instance_buffer(pass, &cmd.instance);
                if instance_range.end <= instance_range.start {
                    continue;
                }
                self.draw_instance_tiles(
                    pass,
                    &mesh,
                    cmd.instance.as_ref(),
                    instance_range,
                    planes,
                    lod_eye,
                    (lmin, lmax),
                );
            }
        }
    }

    /// EN-001 — resolve an instanced draw command's vertex slot 1 binding
    /// and return the instance range. For non-instanced draws (`info` is
    /// None) this is a no-op and returns `0..1`. For instanced draws
    /// with a missing/destroyed buffer slot we return an empty range
    /// so the caller skips the draw rather than crashing on a stale
    /// handle.
    pub(crate) fn bind_instance_buffer<'pass>(
        &'pass self,
        pass: &mut gpu::RenderPass<'pass>,
        info: &Option<InstanceDrawInfo>,
    ) -> std::ops::Range<u32> {
        match info {
            None => 0..1,
            Some(inst) => {
                if inst.buffer_handle == 0 {
                    return 0..1;
                }
                let slot_idx = inst.buffer_handle as usize - 1;
                match self.instance_buffers.get(slot_idx).and_then(|s| s.as_ref()) {
                    Some(ib_slot) => {
                        pass.set_vertex_buffer(1, ib_slot.buffer.slice(..));
                        0..inst.count
                    }
                    None => 0..0,
                }
            }
        }
    }

    /// Phase 4b — rebuild the SceneInputs (group 4) bind group with
    /// the current frame's snapshot textures. Called by the Renderer
    /// once per frame when translucent draws exist and a SceneColor
    /// transient has been allocated. `scene_color_view` is the
    /// copy-to-sample snapshot from `hdr_rt`; `scene_depth_view` is
    /// the live depth buffer the opaque pass wrote. Other slots
    /// (impulse, motion vectors) bind to internal stub textures
    /// until Phase 7 wires them.
    pub fn update_scene_inputs(
        &mut self,
        device: &gpu::Device,
        scene_color_view: Option<&gpu::TextureView>,
        scene_depth_view: Option<&gpu::TextureView>,
        impulse_view: Option<(&gpu::TextureView, &gpu::Sampler)>,
    ) {
        // Never the target the scene is drawn to: where the scene inputs are folded into
        // group 0 (`fold_scene_inputs`), every pass that draws to it binds them.
        let scene_color_view = scene_color_view.unwrap_or(&self._scene_stub_view);
        let depth_view = scene_depth_view.unwrap_or(&self._scene_stub_depth_view);
        // Layout entry 5 is NonFiltering — fallback uses the depth
        // sampler (which is also NonFiltering) rather than the
        // filtering color sampler so the layout matches either way.
        let (imp_view, imp_samp): (&gpu::TextureView, &gpu::Sampler) = match impulse_view {
            Some((v, s)) => (v, s),
            None => (&self._scene_stub_view, &self._scene_depth_sampler),
        };
        // Phase 4c — group 4 binding 2 receives a COPY_DST snapshot of
        // the opaque depth buffer, rather than the live depth-stencil
        // attachment (wgpu rejects read+write aliasing in the same
        // pass). Callers that don't need depth pass the stub view
        // already held here; `Renderer::end_frame_with_scene` acquires
        // a transient depth texture when any translucent material
        // declares a depth read.
        // The sampler goes with its view: the field has one, the stub another.
        let inputs = self
            .scene_inputs_cache
            .get([scene_color_view, depth_view, imp_view], || SceneInputs {
                group: device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("scene_inputs_bg"),
                    layout: &self.layouts.scene_inputs,
                    entries: &[
                        gpu::BindGroupEntry {
                            binding: 0,
                            resource: gpu::BindingResource::TextureView(scene_color_view),
                        },
                        gpu::BindGroupEntry {
                            binding: 1,
                            resource: gpu::BindingResource::Sampler(&self._scene_color_sampler),
                        },
                        gpu::BindGroupEntry {
                            binding: 2,
                            resource: gpu::BindingResource::TextureView(depth_view),
                        },
                        gpu::BindGroupEntry {
                            binding: 3,
                            resource: gpu::BindingResource::Sampler(&self._scene_depth_sampler),
                        },
                        gpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu::BindingResource::TextureView(imp_view),
                        },
                        gpu::BindGroupEntry {
                            binding: 5,
                            resource: gpu::BindingResource::Sampler(imp_samp),
                        },
                        gpu::BindGroupEntry {
                            binding: 6,
                            resource: gpu::BindingResource::TextureView(&self._scene_stub_view),
                        },
                    ],
                }),
                // EN-063 — on wasm32 the scene inputs are folded into the
                // per_frame group (group 0), so the real snapshot views have
                // to land there: rebuild per_frame_bg with the same seven
                // resources bound above, at WASM_SCENE_INPUTS_BASE..+6. The
                // opaque pass re-binds this group too, which is harmless —
                // opaque materials never statically use the scene-input slots.
                #[cfg(fold_scene_inputs)]
                per_frame: super::material_system_wasm::build_per_frame_bg_wasm(
                    device,
                    &self.layouts.per_frame,
                    &self.per_frame_buffer,
                    scene_color_view,
                    &self._scene_color_sampler,
                    depth_view,
                    &self._scene_depth_sampler,
                    imp_view,
                    imp_samp,
                    &self._scene_stub_view, // motion_vectors stub
                ),
            });
        self.scene_inputs_bg = Some(inputs.group);
        #[cfg(fold_scene_inputs)]
        {
            self.per_frame_bg = inputs.per_frame;
        }
    }

    /// Sort the translucent bucket back-to-front by view depth. Call
    /// once per frame after all submits, before dispatch_translucent —
    /// alpha blending only composites correctly when farther surfaces
    /// land first. The sort is stable: equal-depth draws keep submission
    /// order, so existing games that hand-ordered their transparency
    /// keep their result. (Sorting costs pipeline-switch batching; with
    /// translucent counts in the hundreds the correctness is worth it.)
    pub fn sort_translucent(&mut self) {
        self.translucent_commands
            .sort_by(|a, b| b.view_depth.total_cmp(&a.view_depth));
    }

    /// Dispatch translucent-bucket draws (Transparent, Refractive,
    /// Additive). Caller owns a render pass set up with a single HDR
    /// attachment (LoadOp::Load) + depth read-only. Refractive
    /// materials additionally receive the SceneInputs bind group at
    /// group 4 — `update_scene_inputs` must have been called this
    /// frame for that to be non-None.
    pub(crate) fn dispatch_translucent<'pass, F>(
        &'pass self,
        pass: &mut gpu::RenderPass<'pass>,
        mut mesh_fetch: F,
    ) where
        F: FnMut(u64, usize) -> Option<super::MeshDrawRef<'pass>>,
    {
        if self.translucent_commands.is_empty() {
            return;
        }

        let mut last_material = None;
        for cmd in &self.translucent_commands {
            if let Some(mesh) = mesh_fetch(cmd.mesh_handle, cmd.mesh_idx) {
                let key = (cmd.material, mesh.layout);
                let bind_material_state = last_material != Some(key);
                if self.dispatch_translucent_command(pass, cmd, mesh, false, bind_material_state) {
                    last_material = Some(key);
                }
            }
        }
    }
}

// `build_per_frame_bg_wasm` (the wasm32-only per_frame bind-group builder)
// lives in `material_system_wasm.rs` now — see the 2000-line policy note there.

// ---- Tests ----------------------------------------------------------
// GPU-backed tests live in material_system_tests.rs (2000-line file
// policy); the #[path] keeps them a private child module of this one.
#[cfg(test)]
#[path = "material_system_tests.rs"]
mod tests_file;

// Split screen's per-view re-bake of the submitted draws.
#[path = "material_system_split.rs"]
mod split;
