use crate::gpu;
use crate::gpu::util::DeviceExt;
use crate::models::MaterialAlphaMode;
use std::collections::HashMap;

/// Tangent-space +Z with zero authored normal variance.
///
/// Alpha is consumed by the scene shader as the LEADR/Toksvig variance
/// estimate. Using 255 here forces every material without a normal map to
/// roughness 1.0 even though the RGB direction itself is flat.
const DEFAULT_FLAT_NORMAL_RGBA: [u8; 4] = [128, 128, 255, 0];
const CARD_CAPTURE_MAX_PER_FRAME: usize = 20;
const CARD_CAPTURE_UNIFORM_STRIDE: u64 = 256;

const fn card_capture_uniform_offset(capture_index: u32, axis: u32) -> u64 {
    CARD_CAPTURE_UNIFORM_STRIDE * (capture_index * CARD_AXES_PER_MESH + axis) as u64
}

#[cfg(test)]
#[test]
fn default_flat_normal_carries_no_filtered_variance() {
    assert_eq!(DEFAULT_FLAT_NORMAL_RGBA[..3], [128, 128, 255]);
    assert_eq!(DEFAULT_FLAT_NORMAL_RGBA[3], 0);
}

#[cfg(test)]
#[test]
fn card_capture_axes_own_distinct_aligned_uniform_slices() {
    let mut offsets = std::collections::BTreeSet::new();
    for capture in 0..CARD_CAPTURE_MAX_PER_FRAME as u32 {
        for axis in 0..CARD_AXES_PER_MESH {
            let offset = card_capture_uniform_offset(capture, axis);
            assert_eq!(offset % CARD_CAPTURE_UNIFORM_STRIDE, 0);
            assert!(offsets.insert(offset), "card capture uniform slice aliased");
        }
    }
    assert_eq!(offsets.len(), CARD_CAPTURE_MAX_PER_FRAME * 6);
}

mod alpha_coverage;

/// Exact CPU mip policy shared with the offline scene cooker. This is a
/// build-time integration boundary, not a frame-time renderer API.
#[doc(hidden)]
pub fn build_cooked_color_mip_chain(
    width: u32,
    height: u32,
    rgba: &[u8],
    coverage_reference: Option<f32>,
    srgb_rgb: bool,
) -> (Vec<u8>, u32) {
    let mip_count = u32::BITS - width.max(height).max(1).leading_zeros();
    let (bytes, _) = alpha_coverage::build_color_mip_chain(
        width,
        height,
        rgba,
        mip_count,
        coverage_reference,
        srgb_rgb,
    );
    (bytes, mip_count)
}
mod capability_api;
mod card_capture_pass;
use card_capture_pass::CardCaptureDraw;
mod color_grade;
mod cull_frame_stats;
mod draw2d;
mod env_prefilter;
mod env_source;
mod final_pass;
mod frame_graph_runtime;
mod frame_resource_stats;
mod froxel;
mod gi_bake;
mod glsl_render_target;
pub mod gpu_driven;
mod hiz;
mod immediate_draw3d;
mod immediate_motion;
mod joint_pages;
mod layered_pbr;
mod layered_pbr_pt;
mod layered_pbr_refraction;
pub(crate) mod layered_pbr_scene;
pub(crate) mod layered_pbr_ssr;
pub(crate) mod lazy_pipeline;
mod light_api;
mod lighting;
mod lighting_upload;
pub(crate) mod local_light_shadows;
pub mod low_tier;
mod material_api;
pub mod material_indirection;
pub(crate) mod material_instancing;
mod mobile_shading;
mod model_draw;
mod model_material;
mod occlusion;
mod opaque_material_pass;
mod perf_ab;
mod planar_pass;
mod platform_upscale;
mod postfx_chain;
mod pt_dyn_pool;
mod pt_dyn_still;
pub use pt_dyn_still::{take_skins_cut, take_skins_kept};
mod ray_scene_budget;
pub use ray_scene_budget::blas_pending;
mod pt_dynamic_skin;
mod pt_geometry;
mod pt_pass;
#[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
mod pt_temporal_diagnostics;
#[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
mod quality_capture;
mod quality_preset;
mod quality_readback;
mod queries;
mod recent_bind_groups;
mod refractive_reflections;
mod scene_cover;
mod scene_pass;
mod sdf_clipmap_prep;
mod shaders;
mod shadow_pass;
pub(crate) mod shared_textures;
mod skin_boundary;
mod skin_profile;
pub mod skin_scattering;
mod sorted_transparency;
pub mod split_views;
mod ssgi_pass;
#[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
mod ssgi_temporal_diagnostics;
mod ssr_pass;
#[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
mod ssr_temporal_diagnostics;
mod sun_rebake;
mod surface_profile;
#[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
mod temporal_diagnostics;
mod temporal_history;
mod temporal_reactive;
pub(crate) mod texture_store;
pub(crate) mod texture_streaming;
mod tonemap_lut;
pub use color_grade::write_neutral as write_color_grade_neutral;
mod morph_pass;
pub use morph_pass::MorphFrameStats;
mod traced_gi;
mod transmitted_shadows;
mod transparent_gi;
#[cfg(feature = "models3d")]
mod virtual_geometry_integration;
#[cfg(feature = "models3d")]
mod virtual_model_api;
#[cfg(feature = "models3d")]
pub use virtual_model_api::VirtualNodeRole;
mod volumetric_fog;
#[cfg(feature = "models3d")]
pub use virtual_geometry_integration::RendererVirtualGeometryError;
pub(crate) mod vertex_formats;
pub(crate) mod visibility_buffer;
mod visibility_ids;
pub(crate) mod visibility_shading;
mod vsm_gpu_casters;
mod weighted_transparency;
pub use occlusion::OcclusionCuller;
use shaders::*;
use weighted_transparency::TransparencyCompositionPreference;

pub mod material_pipeline;
pub mod material_system;
pub mod shader_include;
pub mod shader_library;
// Folded-layout material bind-group helpers (group-4 SceneInputs folded into
// group 0), split out to keep material_system.rs under the 2000-line policy
// (EN-063). Used wherever maxBindGroups is capped at 4 — wasm/WebGPU and
// Android (see the `fold_scene_inputs` cfg in build.rs). Pure wgpu, no wasm
// APIs, so it compiles on Android too despite the historical `_wasm` name.
pub mod graph;
pub mod hot_reload;
pub mod impulse_field;
#[cfg(fold_scene_inputs)]
mod material_system_wasm;
pub mod planar_reflection;
pub mod post_pass;
pub mod transient;

mod util;
#[cfg(not(target_arch = "wasm32"))] // file-writing screenshot path
use util::encode_png_simple;
pub use util::{
    mat4_invert, mat4_look_at, mat4_mul_vec4, mat4_multiply, mat4_ortho, mat4_perspective,
    mat4_scale, mat4_translate, mat4_transpose, IDENTITY_MAT4,
};

mod brdf_lut;
use lazy_pipeline::{LazyComputePipeline, LazyRenderPipeline};

/// The split-sum BRDF table, generated at build time (build.rs).
const BRDF_LUT_BAKED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/brdf_lut.bin"));
mod atmosphere_lut;
pub mod capabilities;
pub mod device_negotiation;
use atmosphere_lut::{
    build_multi_scattering_lut, build_transmittance_lut, AERIAL_D, AERIAL_H, AERIAL_MAX_DIST_KM,
    AERIAL_W, MULTI_SCATTERING_SIZE, SKY_VIEW_H, SKY_VIEW_W, TRANSMITTANCE_H, TRANSMITTANCE_W,
};

mod formats;
pub(crate) use formats::DEPTH_FORMAT;
#[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
use formats::PROBE_OCT_SIZE;
use formats::{
    create_albedo_rt, create_bloom_chain, create_composed_rt, create_depth_texture, create_dof_rt,
    create_exposure_textures, create_hdr_rt, create_linear_depth_hiz_chain, create_material_rt,
    create_mesh_card_atlas, create_mesh_card_emissive_atlas, create_mesh_card_radiance_atlas,
    create_probe_history_textures, create_probe_trace_tex, create_scene_sdf_clipmap,
    create_scene_sdf_clipmap_staging, create_ssao_blur_rt, create_ssao_history_textures,
    create_ssao_rt, create_ssgi_rt, create_ssr_history_textures, create_ssr_rt, create_sss_rt,
    create_taa_depth_history_textures, create_taa_textures, create_velocity_rt, create_wsrc_atlas,
    halton, probe_grid_dims, BLOOM_MIP_COUNT, CARD_RADIANCE_ATLAS_SIZE, CARD_RADIANCE_SLOT_SIZE,
    CARD_SLOTS_PER_ROW, CARD_SLOT_SIZE, HDR_FORMAT, HIZ_FORMAT, HIZ_MIP_COUNT, MATERIAL_FORMAT,
    MESH_SDF_RES, SCENE_SDF_CLIPMAP_BIN_CELLS, SCENE_SDF_CLIPMAP_EXTENT,
    SCENE_SDF_CLIPMAP_LAYERS_PER_FRAME, SCENE_SDF_CLIPMAP_REBAKE_THRESHOLD, SCENE_SDF_CLIPMAP_RES,
    SSAO_FORMAT, TAA_DEPTH_HISTORY_FORMAT, VELOCITY_FORMAT, WSRC_CASCADE_COUNT,
    WSRC_CASCADE_EXTENTS, WSRC_GRID_RES, WSRC_REBAKE_THRESHOLD,
};
pub(crate) use formats::{CARD_AXES_PER_MESH, CARD_MAX_SLOTS};

mod types;
pub(crate) use types::Uniforms3D;
// Pass/compute uniform parameter structs extracted for EN-052.
use types::*;
use types::{
    fnv1a_bytes, secondary_uv_desc, DirLight, DrawCall2D, DrawCall3D, LightingUniforms, PointLight,
    SceneTransmissionUniforms, Uniforms2D, FNV_OFFSET, MAX_DIR_LIGHTS, MAX_POINT_LIGHTS,
    MAX_UNIFORM_SLOTS,
};
pub use types::{RenderMode, SceneMaterialUniforms, Vertex2D, Vertex3D};
use vertex_formats::{bind_skin_zero, MeshPipelines};
pub use vertex_formats::{StaticVertex3D, VertexLayout};

// ============================================================
// Shaders
// ============================================================

// ============================================================
// Scene pipeline shader (retained mode scene graph)
// ============================================================
//
// Derived from SHADER_3D but extends the material bindings with a
// normal map (and stubs out for future metallic-roughness / emissive
// additions). The only other difference vs SHADER_3D is the tangent
// vertex input and the TBN-based normal perturbation in the fragment
// shader. Kept as a separate pipeline from pipeline_3d so immediate-
// mode 3D draws (drawCube, draw_model_cached, etc.) don't pay the
// extra binding cost and don't need tangents.

// ============================================================
// GGX prefilter shader (split-sum specular convolution)
// ============================================================
//
// One-shot pipeline: for each output mip of the env texture,
// convolve the source env with a GGX importance-sampling lobe at
// `roughness = mip / (mips-1)`. Karis 2013 simplification: assume
// V = N = R, which decouples each output texel from the view
// direction. The resulting prefiltered radiance is what the scene
// shader's split-sum sampling consumes via `env_sample_lod(R, lod)`.
//
// Sampled at HDR full radiance — this is where we'd add a brightness
// clamp if fireflies appear (high-luminance pixels with few samples).
// At 64 samples per mip we haven't seen them in the test HDRs.

// ============================================================
// Cached model GPU data
// ============================================================

struct GpuMesh {
    profile_name: Option<std::sync::Arc<str>>,
    skin_candidate: Option<std::sync::Arc<str>>,
    skin_mask: Option<gpu::Buffer>,
    geometry: gpu_driven::MeshGeometry,
    index_count: u32,
    /// Primitive-local → model placement imported from glTF. Draw-call object
    /// transforms compose on top; repeated entries may share `geometry`.
    source_transform: [[f32; 4]; 4],
    /// Object-space AABB of the mesh, captured at cache time. The shadow /
    /// main / probe passes transform it by the draw's model matrix to get a
    /// world AABB for frustum culling. `local_min[0] > local_max[0]` marks
    /// "no bounds" (empty mesh) → never culled.
    local_min: [f32; 3],
    local_max: [f32; 3],
    /// A skinned mesh's bounds per joint: the rest-space AABB of the vertices
    /// that joint moves (empty, min > max, where it moves none); and of the
    /// weightless vertices, which the model matrix places. A posed vertex is a
    /// convex blend of its joints' transforms of one rest position, which lies in
    /// each of those joints' boxes, so the union of every joint's posed box holds
    /// the posed mesh, and far tighter than the whole rest box under every joint
    /// (`skinned_bounds`). Empty for a static mesh.
    joint_bounds: Vec<([f32; 3], [f32; 3])>,
    rigid_bounds: ([f32; 3], [f32; 3]),
    alpha_mode: MaterialAlphaMode,
    double_sided: bool,
    /// Preserved physical contract and optional dedicated bind group. Ordinary
    /// materials never allocate or bind these resources.
    transmission: crate::models::MaterialTransmission,
    refractive_material_bg: Option<gpu::BindGroup>,
    _refractive_uniform: Option<gpu::Buffer>,
    _refractive_layered_uniform: Option<gpu::Buffer>,
    refractive_layered: bool,
    /// Compact second vertex stream allocated only when a usable physical
    /// texture samples glTF TEXCOORD_1.
    refractive_uv1_buffer: Option<gpu::Buffer>,
    refractive_uses_uv1: bool,
    /// Lazy clearcoat/specular/IOR compatibility material. Base-only meshes
    /// retain the ordinary bind group and allocate none of these resources.
    layered_pbr: crate::models::MaterialLayeredPbr,
    layered_material_bg: Option<gpu::BindGroup>,
    _layered_uniform: Option<gpu::Buffer>,
    layered_uv1_buffer: Option<gpu::Buffer>,
    layered_uses_uv1: bool,
    /// Pre-built scene material bind group (base color + normal +
    /// metallic-roughness + emissive + material factors). Cached at
    /// model-upload time so draw_model_cached doesn't build one per
    /// frame.
    material_bg: gpu::BindGroup,
    /// The texture slots `material_bg` shows (texture streaming remakes it).
    material_textures: [u32; 5],
    /// Texture coordinates per metre of the mesh (texture streaming).
    uv_density: f32,
    /// Per-material uniform buffer backing the `material` binding in
    /// the scene pipeline's group 2. Kept alongside `material_bg` so
    /// its lifetime matches (bind groups reference buffers internally
    /// via Arc, but we also want the strong ref for future updates).
    _material_uniform: gpu::Buffer,
    /// Alpha-tested shadow bind group (base-colour tex + sampler + cutoff),
    /// built only for cutout materials (alpha_cutoff > 0). When present, the
    /// shadow pass renders this mesh with the cutout pipeline so foliage casts
    /// its real shape. `None` → opaque caster, uses the plain shadow pipeline.
    shadow_cutout_bg: Option<gpu::BindGroup>,
    _shadow_cutoff_buf: Option<gpu::Buffer>,
    /// PT-6 — retained CPU geometry for SKINNED meshes only: the
    /// bind-pose vertices/indices are appended into the PT geometry
    /// megabuffer each frame as the window the compute pre-skin pass
    /// then overwrites with posed world-space data. `None` for rigid
    /// meshes (they enter the TLAS as scene nodes or not at all).
    cpu_vertices: Option<Vec<Vertex3D>>,
    cpu_indices: Option<Vec<u32>>,
    cpu_secondary_uvs: Option<Vec<[f32; 2]>>,
    /// PT-6 — hit-shading inputs for the dynamic TLAS instance.
    base_color_idx: u32,
    metallic_factor: f32,
    roughness_factor: f32,
    /// Stable resources consumed by GPU-driven passes (#27/#28).
    material_id: material_indirection::MaterialId,
    mesh_id: material_indirection::MeshId,
    vertex_buffer_view_id: material_indirection::BufferViewId,
    index_buffer_view_id: material_indirection::BufferViewId,
}

/// Buffer binding plus indexed-draw window used by every compatibility pass.
/// Static cached meshes point into the shared geometry arena; skinned meshes
/// retain dedicated buffers. Keeping offsets in this value lets all existing
/// shadow/reflection/custom-material paths consume either backing without
/// duplicating static geometry.
#[derive(Copy, Clone)]
pub(super) struct MeshDrawRef<'a> {
    pub(super) vertex: &'a gpu::Buffer,
    pub(super) index: &'a gpu::Buffer,
    pub(super) first_index: u32,
    pub(super) index_count: u32,
    pub(super) base_vertex: i32,
    /// The format `vertex` holds: picks the pipeline and the zero stream.
    pub(super) layout: VertexLayout,
}

impl MeshDrawRef<'_> {
    pub(super) fn index_range(&self) -> std::ops::Range<u32> {
        self.first_index..self.first_index + self.index_count
    }
}

/// Unified retained/cached imported-refraction draw descriptor. It lets the
/// forward pass apply one deterministic depth/stable-ID ordering contract
/// across both submission APIs.
pub(crate) struct ImportedRefractiveDrawRef<'a> {
    pub(crate) view_depth: f32,
    pub(crate) stable_id: usize,
    pub(crate) double_sided: bool,
    pub(crate) layered: bool,
    pub(crate) uniforms: &'a gpu::BindGroup,
    pub(crate) material: &'a gpu::BindGroup,
    pub(crate) mesh: MeshDrawRef<'a>,
    /// Optional glTF TEXCOORD_1 stream. Its presence selects the lazy
    /// two-stream pipeline variant.
    pub(crate) secondary_uv: Option<&'a gpu::Buffer>,
    /// Cached static meshes live in a shared arena. Refractive UV1 streams are
    /// mesh-local, so the primary/index bindings are localized to matching
    /// slices and indexed with base vertex zero.
    pub(crate) vertex_byte_offset: u64,
    pub(crate) index_byte_offset: u64,
}

/// Unified retained/cached imported BLEND draw descriptor. Sorted alpha and
/// weighted OIT consume the same visible set, material bindings, and stable IDs.
pub(crate) struct ImportedTransparentDrawRef<'a> {
    pub(crate) view_depth: f32,
    pub(crate) stable_id: usize,
    pub(crate) double_sided: bool,
    /// Selects the lazy clearcoat/specular/IOR pipeline family. Base-only
    /// draws leave this false and retain their existing pipeline/layout.
    pub(crate) layered: bool,
    pub(crate) uniforms: &'a gpu::BindGroup,
    pub(crate) material: &'a gpu::BindGroup,
    pub(crate) mesh: MeshDrawRef<'a>,
    /// Optional glTF TEXCOORD_1 stream for the layered material.
    pub(crate) secondary_uv: Option<&'a gpu::Buffer>,
    /// Shared cached geometry is localized whenever a mesh-local UV1 stream
    /// is bound, matching the imported-refraction draw contract.
    pub(crate) vertex_byte_offset: u64,
    pub(crate) index_byte_offset: u64,
}

/// Visible opaque iridescence draw replayed into the lazy SSR Fresnel target.
///
/// This deliberately reuses the scene material bind group and resident
/// geometry. Base-only frames allocate neither this list nor its render target.
pub(crate) struct ImportedIridescenceDrawRef<'a> {
    pub(crate) uniforms: &'a gpu::BindGroup,
    pub(crate) material: &'a gpu::BindGroup,
    pub(crate) mesh: MeshDrawRef<'a>,
    pub(crate) secondary_uv: Option<&'a gpu::Buffer>,
    pub(crate) vertex_byte_offset: u64,
    pub(crate) index_byte_offset: u64,
    /// Absolute offset of a skinned cached draw's joints (0 otherwise).
    pub(crate) joint_offset: f32,
}

/// PT-6 — a dynamic instance's megabuffer window for this frame:
/// where its geometry lives (Vertex3D-slot / index units), which pose
/// to apply, and which cached mesh is its compute-skin source.
struct PtDynWindow {
    v_base: u32,
    v_count: u32,
    i_base: u32,
    i_count: u32,
    joint_offset: f32,
    model: [[f32; 4]; 4],
    cache_handle: u64,
    mesh_idx: usize,
    /// The ray-scene skin pool's window (`pt_dyn_pool::NO_POOL`: the slot's own, laid out this frame).
    pool: usize,
    /// Someone else is in the pool window now: its BLAS is built afresh.
    fresh: bool,
    /// Its palette in `pt_dyn_still` (start, length), and whether it is morphed.
    pose: (u32, u32),
    morphed: bool,
}

/// PT-6 — one skinned mesh drawn this frame, registered by
/// `draw_model_cached_skinned` for the dynamic TLAS path. Cleared with
/// the per-frame draw lists; consumed by `rebuild_instance_data`.
pub(crate) struct PtDynamicDraw {
    cache_handle: u64,
    mesh_idx: usize,
    /// Base slot of the pose in the frame joint buffer (world-space
    /// palette — the compute pre-skin outputs world-space vertices,
    /// so the TLAS instance transform is identity).
    joint_offset: f32,
    /// Places the rare rigid (weightless) verts, same as the VS.
    model: [[f32; 4]; 4],
    /// World AABB (joint-union bound from the draw call).
    wmin: [f32; 3],
    wmax: [f32; 3],
    /// Its palette in `pt_dyn_still` (start, length), and whether it is morphed.
    pose: (u32, u32),
    morphed: bool,
}

struct CachedModelDraw {
    uniform_slot: usize,
    cache_handle: u64,
    mesh_idx: usize,
    /// Object→world model matrix for this draw, kept CPU-side so the
    /// shadow pass can render the model depth-only from the light.
    model: [[f32; 4]; 4],
    /// Per-draw tint/coverage, mirrored from Uniforms3D so lazy secondary
    /// passes (notably transmitted shadows) preserve the exact authored draw.
    tint: [f32; 4],
    /// Skinned cached draw: the VS skins from the shared joint buffer
    /// (uniform misc.y = 1.0). The shadow pass renders it through the
    /// skinning pipeline as a dynamic caster; planar reflections skip it.
    skinned: bool,
    /// Base slot of this draw's pose in the frame joint buffer (mirrors
    /// uniform misc.x, kept here for the shadow pass's ShadowUniforms).
    joint_offset: f32,
    /// Pre-computed world AABB for skinned draws (union of every joint
    /// matrix × rest AABB — see `draw_model_cached_skinned`). `None` for
    /// static draws, whose bounds derive from mesh AABB × model matrix.
    bounds_override: Option<([f32; 3], [f32; 3])>,
    /// Drawn while `setDrawShadowCasting(false)` was in effect: no shadow.
    cast_shadow: bool,
    /// Drawn while `setDrawLocalShadowCasting(false)` was in effect: casts
    /// for the sun but not into the local lights' shadow cubes.
    local_cast: bool,
}

/// Uniform-pool stride for cached-model per-draw uniforms (256 = safe
/// min_uniform_buffer_offset_alignment on every backend; Uniforms3D is
/// 224 B).
pub(crate) const MODEL_UNIFORM_STRIDE: usize = 256;

/// World AABB of a local AABB under an affine model matrix: transform the 8
/// corners and take component-wise min/max. Returns the "no bounds" sentinel
/// unchanged so callers can keep treating it as "never cull".
pub(crate) fn transform_aabb(
    model: &[[f32; 4]; 4],
    lmin: [f32; 3],
    lmax: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    if lmin[0] > lmax[0] {
        return (lmin, lmax);
    }
    let mut wmin = [f32::MAX; 3];
    let mut wmax = [f32::MIN; 3];
    for i in 0..8 {
        let corner = [
            if i & 1 == 0 { lmin[0] } else { lmax[0] },
            if i & 2 == 0 { lmin[1] } else { lmax[1] },
            if i & 4 == 0 { lmin[2] } else { lmax[2] },
            1.0,
        ];
        let wc = mat4_mul_vec4(model, &corner);
        for a in 0..3 {
            if wc[a] < wmin[a] {
                wmin[a] = wc[a];
            }
            if wc[a] > wmax[a] {
                wmax[a] = wc[a];
            }
        }
    }
    (wmin, wmax)
}

// ============================================================
// Renderer
// ============================================================

/// 0-255 sRGB channel → linear f32. The 2D pass renders into an sRGB
/// swapchain view whose hardware encode expects LINEAR shader output;
/// passing the sRGB byte value straight through double-encoded every 2D
/// color (washed-bright HUD, gamma-skewed AA edges — round-2 audit F5).
/// Alpha stays linear by definition and is NOT decoded.
pub(crate) fn srgb_u8_to_linear(c: f64) -> f32 {
    let c = (c / 255.0).clamp(0.0, 1.0);
    (if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }) as f32
}

pub struct Renderer {
    pub device: gpu::Device,
    device_negotiation_report: Option<String>,
    pub queue: gpu::Queue,
    /// None in headless mode; frames render into `headless_target`.
    pub surface: Option<gpu::Surface<'static>>,
    headless_target: Option<gpu::Texture>,
    /// Surface acquisition naturally limits how far the CPU can submit
    /// ahead of the GPU. A surface-less renderer has no such back-pressure,
    /// so keep a small explicit fence queue or transient per-frame resources
    /// can grow without bound during an uncapped batch render.
    headless_in_flight: std::collections::VecDeque<gpu::SubmissionIndex>,
    pub surface_config: gpu::SurfaceConfiguration,
    /// EN-063 — the format frames are rendered in: equals
    /// `surface_config.format` on native (already sRGB), or its sRGB view
    /// variant on hosts whose surfaces are non-sRGB (WebGPU canvases).
    /// Pipelines use this; `surface_config.format` is only for configuration.
    pub output_format: gpu::TextureFormat,
    // Logical (points / CSS px) size — what user code addresses via
    // `screenWidth`/HUD coords. Physical render target size is stored
    // in `surface_config` and is `logical * scale_factor`. On non-HiDPI
    // platforms the two are identical.
    pub logical_width: u32,
    pub logical_height: u32,

    pipeline_2d: LazyRenderPipeline,
    pipeline_3d: LazyRenderPipeline,
    custom_pipelines: Vec<gpu::RenderPipeline>,

    // 2D uniforms (multiple slots for mode switching)
    uniform_buffers: Vec<gpu::Buffer>,
    uniform_bind_groups: Vec<gpu::BindGroup>,
    current_uniform_idx: u32,
    uniform_slot_count: usize,

    // 3D uniforms
    uniform_buffer_3d: gpu::Buffer,
    uniform_bind_group_3d: gpu::BindGroup,

    // Lighting uniforms
    // (boxed: 25 KB inline made the renderer, moved by value through its constructors in debug builds, overflow test stacks)
    lighting_uniforms: Box<LightingUniforms>,
    lighting_upload_tracker: lighting_upload::LightingUploadTracker,
    frame_resource_stats: frame_resource_stats::FrameResourceStats,
    cull_frame_stats: cull_frame_stats::CullFrameStats,
    steady_state_frame_resource_stats: frame_resource_stats::FrameResourceStats,
    pipeline_creation_count: u64,
    lighting_buffer: gpu::Buffer,
    lighting_bind_group: gpu::BindGroup,

    // Joint matrices for GPU skinning (64 joints × 4x4 matrix)
    joint_buffer: gpu::Buffer,
    /// PT-7 — previous frame's palette (same slot offsets).
    joint_prev_buffer: gpu::Buffer,
    joint_layout: gpu::BindGroupLayout,
    joint_bind_group: gpu::BindGroup,
    /// Palette pages past the first 1024 joints (`joint_pages.rs`).
    joint_extra_pages: Vec<joint_pages::JointPage>,
    /// How many joints of the first page the last upload wrote; the buffer
    /// holds zeros past them.
    joint_page_uploaded: usize,
    /// The upload's staging vector, kept between frames.
    joint_upload_scratch: Vec<[[f32; 4]; 4]>,
    morph: morph_pass::MorphPass,

    // False until the material system's per-view bind group has been
    // rebuilt with the LIVE env/BRDF/shadow resources. The group is
    // created at init with 1×1 stubs (the renderer's real textures
    // don't exist yet at that point); sampling the zero-init stub
    // depth views made every material-path surface read "occluded"
    // for any in-frustum fragment — i.e. no sun shadows (and no HDR
    // ambient) on terrain/grass/water, ever. Reset by
    // `load_env_from_hdr` so a late HDR load re-wires the env slots.
    material_per_view_bg_live: bool,

    // Texture management
    pub texture_bind_group_layout: gpu::BindGroupLayout,
    texture_bind_groups: Vec<gpu::BindGroup>,
    textures: Vec<gpu::Texture>,
    texture_sizes: Vec<(u32, u32)>,
    /// Upload bytes an import has staged since it last waited for the GPU (`flush_import_uploads`).
    import_staged: u64,
    /// Stable IDs parallel to `textures`; index zero is the white fallback.
    global_texture_ids: Vec<material_indirection::TextureId>,
    /// Lifetime count of registered MASK-specific coverage mip variants.
    mask_coverage_texture_count: u32,
    pub sampler: gpu::Sampler,
    pub nearest_sampler: gpu::Sampler,
    pub global_linear_sampler_id: material_indirection::SamplerId,
    pub global_nearest_sampler_id: material_indirection::SamplerId,

    // Depth buffer
    depth_texture: gpu::Texture,
    depth_view: gpu::TextureView,
    /// Independent depth for camera-space 3D overlay layers. Keeping this
    /// separate preserves the world depth consumed by SSAO/SSR/fog while
    /// still allowing a viewmodel to depth-test against itself.
    overlay_depth_texture: gpu::Texture,
    overlay_depth_view: gpu::TextureView,
    /// Linear HDR offscreen render target the scene + sky + 3D
    /// pipelines write into. A composite-tonemap pass reads it and
    /// writes the final image to the sRGB surface. Sized to surface
    /// dimensions; recreated in `resize`.
    pub hdr_rt_texture: gpu::Texture,
    pub hdr_rt_view: gpu::TextureView,
    /// Material G-buffer (Rg8Unorm: R=metallic, G=roughness).
    /// Second color attachment in the HDR pass. SSR reads this so
    /// only smooth metallic surfaces reflect — rough or non-metal
    /// surfaces fade to zero.
    pub material_rt_texture: gpu::Texture,
    pub material_rt_view: gpu::TextureView,
    /// Albedo G-buffer (Rgba8Unorm). Fourth color attachment in the
    /// HDR pass. Post-passes (SSGI) multiply bounce radiance by this
    /// so dark materials absorb indirect light correctly.
    pub albedo_rt_texture: gpu::Texture,
    pub albedo_rt_view: gpu::TextureView,
    /// Composed HDR target — scene + SSR + SSGI*albedo + bloom + fog
    /// + shafts all merged by the `scene_compose` pass. Feeds both
    /// TAA (as the current-frame input) and composite (as the
    /// TAA-off source) so atmospherics stay consistent across paths.
    pub composed_rt_texture: gpu::Texture,
    pub composed_rt_view: gpu::TextureView,
    pub scene_compose_pipeline: LazyRenderPipeline,
    pub scene_compose_layout: gpu::BindGroupLayout,
    scene_compose_uniform_buffer: gpu::FrameBuffer<SceneComposeParams>,
    scene_compose_bind_group_cache:
        [Option<gpu::BindGroup>; postfx_chain::SsrCompositeSource::COUNT * 2],
    /// Composite-tonemap pipeline + bind group layout. Single full-
    /// screen draw that samples hdr_rt and writes ACES-tonemapped
    /// linear-rgb (sRGB hardware encode handles the transfer fn).
    /// Now also samples bloom_chain[0] and additively merges before
    /// the tonemap.
    pub composite_pipeline: LazyRenderPipeline,
    pub composite_layout: gpu::BindGroupLayout,
    /// The AgX tonemap as a 3D table (tonemap_lut.rs), read by the composite.
    tonemap_lut: tonemap_lut::TonemapLut,
    /// The game's colour grade (color_grade.rs), read by the composite.
    color_grade: color_grade::ColorGrade,
    volumetric_fog: volumetric_fog::VolumetricFog,
    scene_cover: scene_cover::SceneCover,
    pub composite_sampler: gpu::Sampler,
    composite_bind_group_cache: [Option<gpu::BindGroup>; postfx_chain::CompositeSource::COUNT * 2],
    /// 0 = ACES (default, matches bloom-reference), 1 = AgX.
    pub tonemap_kind: u32,
    /// Post-tonemap output saturation. 1.0 is neutral and preserves the
    /// established renderer output byte-for-byte.
    pub color_saturation: f32,
    /// Night vision in the composite (`set_night_vision`): cd/m2 per unit of
    /// scene radiance (0 = off, the default), the blue shift's strength, and
    /// the share of colour the darkest things keep (0 = none, as the eye).
    pub night_vision: [f32; 3],
    /// Auto-exposure on/off. Default off so validation against
    /// the path-traced reference (fixed exposure) stays meaningful.
    pub auto_exposure: bool,
    /// Manual exposure multiplier (used when auto_exposure is off).
    /// Default 1.0 = no change.
    pub manual_exposure: f32,
    /// Auto-exposure target key value (scene-average luma target).
    /// 0.18 = photography 18%-gray standard.
    pub auto_exposure_key: f32,
    /// Auto-exposure smoothing rate per frame (0 = no adapt, 0.05
    /// = ~20-frame half-life at 60fps, 1 = instant). Only used
    /// when auto_exposure is on.
    pub auto_exposure_rate: f32,
    /// Filmic-look composite knobs. All default to 0 (effect off)
    /// so validation parity with the path-traced reference stays
    /// bit-meaningful.
    pub chromatic_aberration: f32,
    pub vignette_strength: f32,
    pub vignette_softness: f32,
    pub grain_strength: f32,
    /// Post-tonemap unsharp-mask strength (0 = off, ~0.25 subtle,
    /// ~0.5 punchy). Cheap lens-like crispening applied in LDR to
    /// avoid the highlight blowout that HDR-space sharpen causes.
    pub sharpen_strength: f32,
    /// Ping-pong 1×1 R16Float textures holding the smoothed
    /// exposure value. Composite reads the "current" slot; the
    /// exposure update pass reads "prev" and writes to "current".
    pub exposure_textures: [gpu::Texture; 2],
    pub exposure_views: [gpu::TextureView; 2],
    pub exposure_current_idx: usize,
    /// True after auto-exposure wrote a value in the current enable epoch.
    pub exposure_history_valid: bool,
    /// Per-frame producer bit; only written exposure may advance ping-pong.
    exposure_history_written: bool,
    pub exposure_pipeline: LazyRenderPipeline,
    pub exposure_layout: gpu::BindGroupLayout,
    exposure_uniform_buffer: gpu::FrameBuffer<ExposureParams>,
    exposure_bind_group_cache: [Option<gpu::BindGroup>; postfx_chain::CompositeSource::COUNT * 2],
    /// Bloom mip-chain texture. Single texture with BLOOM_MIP_COUNT
    /// mips starting at surface/2 size — each mip is half the
    /// previous. Downsample chain (with HDR threshold on first tap)
    /// fills it, upsample chain blends back up. Composite shader
    /// reads mip 0 and adds it to the HDR sample before tonemap.
    /// One distinct texture per bloom mip — see create_bloom_chain
    /// for why this isn't a single multi-mip texture.
    pub bloom_chain_textures: Vec<gpu::Texture>,
    pub bloom_mip_views: Vec<gpu::TextureView>,
    pub bloom_full_view: gpu::TextureView,
    pub bloom_pipeline_threshold_downsample: LazyRenderPipeline,
    pub bloom_pipeline_downsample: LazyRenderPipeline,
    pub bloom_pipeline_upsample: LazyRenderPipeline,
    pub bloom_layout: gpu::BindGroupLayout,
    /// One stable uniform buffer and bind group per bloom pass. Keeping
    /// these persistent avoids allocating Metal buffers/argument tables on
    /// every frame, which is both slower and can fragment the driver's
    /// resource suballocator during long uncapped runs.
    bloom_downsample_param_buffers: Vec<gpu::Buffer>,
    bloom_downsample_bind_groups: Vec<gpu::BindGroup>,
    bloom_upsample_param_buffers: Vec<gpu::Buffer>,
    bloom_upsample_bind_groups: Vec<gpu::BindGroup>,
    /// Threshold currently resident in downsample buffer zero. Texel sizes
    /// are immutable between resizes; only exposure changes require a write.
    bloom_threshold_written: f32,
    /// Composite-shader uniform — bloom intensity etc. Written each
    /// frame from the renderer's `bloom_intensity` field.
    composite_uniform_buffer: gpu::FrameBuffer<CompositeParams>,
    pub bloom_intensity: f32,
    /// Global wind field exposed to shaders via `frame.wind`. Layout:
    /// x = direction X, y = direction Z, z = amplitude (m), w =
    /// frequency (Hz). Foliage/cloth materials sample this in their
    /// vertex stage. Default (0,0,0,0) — no wind.
    pub wind: [f32; 4],
    /// SSAO RT (half-res) + compute GTAO pipeline + uniforms. Run
    /// after the HDR pass; sampled by the composite to darken
    /// crevices.
    pub ssao_rt_texture: gpu::Texture,
    pub ssao_rt_view: gpu::TextureView,
    pub ssao_pipeline: LazyComputePipeline,
    pub ssao_layout: gpu::BindGroupLayout,
    ssao_uniform_buffer: gpu::FrameBuffer<SsaoParams>,
    pub ssao_depth_sampler: gpu::Sampler,
    /// Linear-depth Hi-Z pyramid (positive |view_z|). `HIZ_MIP_COUNT`
    /// separate textures so Metal multi-mip state tracking doesn't
    /// trip when writes and samples interleave in one encoder (same
    /// workaround `create_bloom_chain` uses). Built every frame
    /// before SSAO: one linearize pass + `HIZ_MIP_COUNT - 1`
    /// min-downsample passes. Sampled by SSAO with a per-step mip.
    pub hiz_textures: Vec<gpu::Texture>,
    pub hiz_views: Vec<gpu::TextureView>,
    pub hiz_sampler: gpu::Sampler,
    pub hiz_linearize_pipeline: LazyComputePipeline,
    pub hiz_linearize_layout: gpu::BindGroupLayout,
    hiz_linearize_uniform_buffer: gpu::FrameBuffer<HizLinearizeParams>,
    pub hiz_downsample_pipeline: LazyComputePipeline,
    pub hiz_downsample_layout: gpu::BindGroupLayout,
    hiz_downsample_uniform_buffers: Vec<gpu::FrameBuffer<HizDownsampleParams>>,
    hiz_linearize_bg_cache: Option<gpu::BindGroup>,
    /// Hi-Z occlusion culling (coarse max-depth grid + async readback);
    /// scene.prepare tests node AABBs against last frame's grid.
    pub occlusion: OcclusionCuller,
    hiz_downsample_bg_cache: Vec<Option<gpu::BindGroup>>,
    /// Bilateral blur pass applied to the raw GTAO output. Reads
    /// ssao_rt, writes ssao_blur_rt (same half-res R8Unorm format).
    /// The TAA pass then samples ssao_blur_rt instead of ssao_rt.
    pub ssao_blur_rt_texture: gpu::Texture,
    pub ssao_blur_rt_view: gpu::TextureView,
    pub ssao_blur_pipeline: LazyRenderPipeline,
    pub ssao_blur_layout: gpu::BindGroupLayout,
    ssao_blur_uniform_buffer: gpu::FrameBuffer<SsaoBlurParams>,
    /// Strength multiplier for SSAO (0 = off, 1 = full). Default 1.0.
    pub ssao_strength: f32,
    /// Sample radius in WORLD-SPACE METERS (default 2.0; the shader
    /// projects it to a screen radius per pixel via depth and clamps the
    /// result — see `clamped_radius` in ao.rs). NOTE: earlier docs called
    /// this "UV units ~0.005" — stale from before the world-space refactor.
    pub ssao_radius: f32,
    /// Skip the SSAO + bilateral-blur passes entirely when false; the
    /// blur RT gets a WHITE clear (no occlusion) so composite stays
    /// correct. Cheaper than `ssao_strength = 0` which still runs
    /// the passes. Default true.
    pub ssao_enabled: bool,
    /// Skip the bloom downsample/upsample chain when false; composite
    /// receives bloom_intensity = 0 so the stale chain contributes
    /// nothing visually. Default true.
    pub bloom_enabled: bool,
    /// Cached bind groups for the post-FX passes whose inputs (RT
    /// views + uniform buffers) only change on resize. Invalidated
    /// (set to None) in `resize()` and rebuilt lazily on next use.
    /// Saves ~4 `create_bind_group` calls per frame (~15-20 µs on M1).
    /// Cached bind groups for the SSAO compute pass. One per ping-pong
    /// index because the history input/output textures swap every
    /// frame — swapping views inside a cached BG is not allowed.
    ssao_bg_cache: [Option<gpu::BindGroup>; 2],
    ssao_blur_bg_cache: Option<gpu::BindGroup>,
    /// Half-res AO history ping-pong for temporal accumulation.
    /// Each frame reads `[1 - ssao_history_idx]` as history input and
    /// writes `[ssao_history_idx]` as the blended output. `ssao_rt`
    /// still receives the contrasted/strength-modulated per-frame
    /// result that the bilateral blur consumes; history stores the
    /// pre-contrast linear AO so repeated applies of pow(ao, 2) don't
    /// collapse the signal toward zero.
    pub ssao_history_textures: [gpu::Texture; 2],
    pub ssao_history_views: [gpu::TextureView; 2],
    pub ssao_history_idx: usize,
    /// Frames since the SSAO history was last invalidated. On 0..3
    /// we force alpha=1 so the first frames seed the history from
    /// the current frame instead of blending against an undefined
    /// clear. Resets to 0 on resize and when SSAO toggles back on.
    pub ssao_history_frame: u32,
    ssr_bg_cache: Option<gpu::BindGroup>,
    ssr_layered_bg_cache: Option<gpu::BindGroup>,
    /// TAA history ping-pong. Two HDR-format textures the same size
    /// as the surface — each frame writes to one, reads the other as
    /// history. `taa_current_idx` flips after every frame.
    pub taa_textures: [gpu::Texture; 2],
    pub taa_views: [gpu::TextureView; 2],
    /// Geometric provenance paired one-to-one with `taa_textures`. Perspective
    /// cameras store positive linear clip-W; orthographic cameras store NDC
    /// depth. Reprojection rejects color whose previous depth belongs to a
    /// different surface instead of smearing it across a disocclusion.
    pub taa_depth_history_textures: [gpu::Texture; 2],
    pub taa_depth_history_views: [gpu::TextureView; 2],
    pub taa_current_idx: usize,
    pub taa_pipeline: LazyRenderPipeline,
    taa_pipeline_fast: LazyRenderPipeline,
    pub taa_layout: gpu::BindGroupLayout,
    taa_uniform_buffer: gpu::FrameBuffer<TaaParams>,
    taa_bind_group_cache: [Option<gpu::BindGroup>; 2],
    #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
    temporal_diagnostics: Option<temporal_diagnostics::TaaDiagnosticResources>,
    /// Lazy TAA variant that consumes imported-transparency coverage.
    /// Opaque and TAA-disabled frames never compile or bind it.
    taa_reactive_pipeline: Option<gpu::RenderPipeline>,
    taa_reactive_layout: Option<gpu::BindGroupLayout>,
    taa_reactive_bind_group_cache: [Option<gpu::BindGroup>; 2],
    taa_reactive_bind_group_cache_keys: [Option<(u64, u64)>; 2],
    /// Frame counter used to pick a different Halton offset every
    /// frame for sub-pixel camera jitter — accumulating over the
    /// jitter sequence is what gives TAA its anti-aliasing.
    pub taa_frame_index: u32,
    /// 0 = TAA off (composite reads hdr directly, history skipped).
    /// 1 = TAA on (default). When off the renderer behaves exactly
    /// as the pre-TAA pipeline did.
    pub taa_enabled: bool,
    /// TAA also upscales below render scale 1; see `set_temporal_upscale`.
    temporal_upscale: bool,
    taa_fast: bool, // fs_main_fast; see set_taa_fast
    /// Perspective/orthographic clip planes for begin_mode_3d. Defaults keep
    /// the historical 0.01..1000; a scene viewed from ~15 units away needs a
    /// larger near plane, or surfaces a millimetre apart z-fight.
    pub camera_near: f32,
    pub camera_far: f32,
    /// True only after TAA wrote a current history in the active radiance
    /// domain. Separate from the jitter counter so ownership changes can
    /// replace history without restarting the sample sequence.
    pub taa_history_valid: bool,
    /// Per-frame producer bit; prevents ping-pong advancement when the TAA
    /// graph node is intentionally skipped.
    taa_history_written: bool,
    /// Whether the history's scene-color source was path traced.
    taa_history_pt_owned: bool,
    /// The platform upscaler, in place of TAA and the upscale pass where on (platform_upscale.rs).
    platform_upscale: platform_upscale::PlatformUpscale,
    /// Render-resolution multiplier in [0.15, 1.0]. The G-buffer,
    /// HDR, and composed RTs are sized to `surface * render_scale`;
    /// TAA (or the upscale pass) brings the output back up to the
    /// full surface for composite. At 0.5 = quarter-pixel shading
    /// (former TSR default). At 1.0 = native.
    pub render_scale: f32,
    /// EN-046 — OUTPUT scale: the swapchain is configured at this fraction of the
    /// window's real size, and the presentation engine stretches it back up.
    ///
    /// This is a DIFFERENT lever from `render_scale`, and confusing the two is easy.
    /// `render_scale` shrinks the G-buffer and everything that runs at render
    /// resolution, then TSR upscales to the swapchain. `output_scale` shrinks the
    /// swapchain ITSELF — so it is the only thing that touches the fixed cost of the
    /// upscale and the final composite, which on a 4K display was measured at
    /// 3.1 ms + 2.4 ms and did not care what render_scale was set to.
    ///
    /// 1.0 = native. Games that never call it are unaffected.
    pub output_scale: f32,
    /// The window's real physical size, before `output_scale` is applied. Kept so
    /// the scale can be changed at runtime without the platform telling us again.
    native_width: u32,
    native_height: u32,
    /// Previous frame's view-projection matrix — TAA reads this to
    /// reproject the history texture into current-frame UV space,
    /// removing ghosting under camera motion. Updated at the end
    /// of each frame from current_vp_matrix.
    pub prev_vp_matrix: [[f32; 4]; 4],
    /// EN-022 fix — previous frame's UNJITTERED projection + view,
    /// kept separately so `begin_mode_3d` can compose the velocity
    /// reference VP (prev unjittered proj + CURRENT jitter × prev
    /// view). Building prev_mvp from the raw jittered prev VP gave
    /// every static pixel a one-texel velocity wobble (the jitter
    /// delta), which cycled TAA history between converged and
    /// rejected — periodic sharp/soft flicker on detailed surfaces.
    prev_proj_matrix_unjittered: [[f32; 4]; 4],
    prev_view_matrix: [[f32; 4]; 4],
    /// Current frame's TAA jitter as NDC offsets (0,0 when TAA off).
    current_jitter_ndc: [f32; 2],
    /// The composed velocity-reference VP for this frame — what all
    /// prev_mvp compositions must use so jitter cancels in the
    /// shader's (curr_ndc - prev_ndc).
    pub(crate) velocity_ref_vp: [[f32; 4]; 4],
    /// An explicit cut pins the next camera as its own previous frame.
    temporal_camera_cut_pending: bool,
    /// True for the cut frame so retained scene motion can be zeroed.
    temporal_camera_cut_active: bool,
    /// Fog color (rgb) — blended into scene where fog factor > 0.
    pub fog_color: [f32; 3],
    /// EN-005 Phase 4 — `true` once the user has called
    /// `set_fog_color` explicitly. Suppresses procedural-sky's
    /// auto-derived sky-tinted fog so manual overrides stick.
    fog_color_user_override: bool,
    /// Fog density. 0 = disabled (default). Positive values engage
    /// exponential fog: fog_factor = 1 - exp(-density * distance).
    pub fog_density: f32,
    /// Height above which fog density starts to fall off.
    pub fog_height_ref: f32,
    /// Fog falloff rate in world-space Y units — how quickly fog
    /// thins out with altitude above `fog_height_ref`.
    pub fog_height_falloff: f32,
    /// Sun shaft (god rays) strength — additive contribution
    /// where the depth buffer says the sun is visible. 0 = off
    /// (default — keeps validation parity).
    pub sun_shaft_strength: f32,
    /// Per-sample decay for the sun shaft march. 0.95–0.99 = long
    /// shafts, 0.85 = short, 0.5 = barely visible.
    pub sun_shaft_decay: f32,
    /// Sun shaft tint (rgb 0..1).
    pub sun_shaft_color: [f32; 3],
    /// EN-005 Phase 3 — `true` once the user has called
    /// `set_sun_shaft_color` explicitly. Suppresses the procedural
    /// sky's auto-derived transmittance tint so manual artistic
    /// overrides stick.
    sun_shaft_color_user_override: bool,
    /// EN-005 Phase 3 — CPU copy of the transmittance LUT for renderer-side
    /// sampling such as sun-shaft tint, without a GPU readback.
    /// Sized identically to the GPU texture (`TRANSMITTANCE_W × _H`).
    transmittance_lut_cpu: Vec<u16>,
    /// Half-res HDR SSR output, composited into the final image by TAA.
    pub ssr_rt_texture: gpu::Texture,
    pub ssr_rt_view: gpu::TextureView,
    pub ssr_pipeline: LazyRenderPipeline,
    pub ssr_layout: gpu::BindGroupLayout,
    ssr_uniform_buffer: gpu::FrameBuffer<SsrParams>,
    /// SSR strength (0 = off, 1 = full). The conservative 0.5 default avoids
    /// making diffuse surfaces look wet and applies on top of prefiltered IBL.
    pub ssr_strength: f32,
    /// Opt-in (`set_ssr_view_fix`): march SSR from the true inverse projection. See ssr_pass.rs.
    pub ssr_view_fix: bool,
    pub ssr_enabled: bool,
    /// SSR march: reach in metres, step count, and how the steps are spread
    /// (1 = even; above 1 = short steps near the surface, long ones far out,
    /// with a bisection to place the hit). 8 / 8 / 1 is the indoor default.
    pub ssr_range: [f32; 3],

    /// SSR temporal ping-pong, matching ssr_rt. One GGX ray per pixel converges
    /// over 4–8 velocity-reprojected, neighborhood-clamped frames; compose reads
    /// the current history when SSR is enabled.
    pub ssr_history_textures: [gpu::Texture; 2],
    pub ssr_history_views: [gpu::TextureView; 2],
    pub ssr_history_idx: usize,
    /// False after resize, feature/mode transitions, or parameter changes.
    /// The next temporal pass then replaces history instead of blending it.
    pub ssr_history_valid: bool,
    pub ssr_temporal_pipeline: LazyRenderPipeline,
    pub ssr_temporal_layout: gpu::BindGroupLayout,
    ssr_temporal_uniform_buffer: gpu::FrameBuffer<SsrTemporalParams>,
    ssr_temporal_bind_group_cache: [Option<gpu::BindGroup>; 2],
    #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
    ssr_temporal_diagnostics: Option<ssr_temporal_diagnostics::SsrTemporalDiagnosticResources>,

    /// Half-res HDR SSGI indirect diffuse output. Ticket 007a: written by probe
    /// resolve and composited by TAA; no other code path touches the view.
    pub ssgi_rt_textures: [gpu::Texture; 2],
    pub ssgi_rt_views: [gpu::TextureView; 2],
    /// SSGI intensity multiplier (0 = off, 0.5 = default, 1+ = strong).
    pub ssgi_intensity: f32,
    /// SSGI max march distance in view-space meters.
    pub ssgi_radius: f32,
    /// SSGI master switch.
    pub ssgi_enabled: bool,
    /// Traced room light, step 1 (`set_traced_gi`): opt-in, off by default.
    pub(super) traced_gi: bool,
    /// `set_env_specular(false)`: the forward IBL specular left out (traced_gi.rs).
    pub(super) env_specular_off: bool,
    /// Lazy one-layer physical-transmission continuation for the HW ray-query
    /// and SW SDF GI paths. The ordinary shader/pipeline stays selected when
    /// false, so opaque scenes execute the historical first-hit kernel.
    pub transparent_gi_active: bool,
    pub transparent_gi_instance_count: u32,
    transparent_gi_force_probe_refresh: bool,
    /// Path-tracing mode (docs/pt/pt-roadmap.md): 0 = off (Lumen as
    /// usual), 1 = progressive (accumulate while the camera is still),
    /// 2 = realtime (temporal + spatial denoise). Stores the *requested*
    /// mode even without hardware ray query, so callers can query why
    /// nothing engaged; the frame only switches when `pt_active()` says
    /// both mode and hardware agree.
    pub pt_mode: u32,
    /// EN-023 — mean flat albedo over the card instances; feeds the SW
    /// WSRC bake's ground-bounce term. Neutral mid-gray until the first
    /// instance-data upload computes the real scene average.
    pub gi_scene_avg_albedo: [f32; 3],
    /// One-shot log guard: which SSGI trace backend was last reported to
    /// stderr (hw-ray-query / sdf-clipmap / hiz-screen). The silent HW→SW
    /// fallback made "why is bounce gray?" a debugger question during the
    /// round-2 audit — keep it answerable from the log.
    pub ssgi_backend_logged: Option<&'static str>,

    // --- Ticket 007a: Lumen-style screen-probe SSGI ---
    /// Current probe grid dimensions. Recomputed on resize.
    pub probe_grid_w: u32,
    pub probe_grid_h: u32,
    /// Per-probe headers (112 B, storage/copy-dst), placed then read by trace/resolve.
    pub probe_header_buffer: gpu::Buffer,
    /// Per-frame compute trace output; temporal reads it as current input.
    pub probe_trace_tex: gpu::Texture,
    pub probe_trace_view: gpu::TextureView,
    /// Rgba16Float 3D history: temporal reads prior/trace and writes directions;
    /// resolve reads cosine-convolved radiance cached in each probe header.
    pub probe_history_textures: [gpu::Texture; 2],
    pub probe_history_views: [gpu::TextureView; 2],
    pub probe_history_idx: usize,
    /// SSGI-owned angular sequence. Independent of TAA so disabling or
    /// toggling antialiasing cannot freeze/reset GI convergence.
    pub probe_frame_index: u32,
    /// True after temporal writes; the index becomes next write after present.
    /// Independent from TAA because SSGI may be disabled or replaced by PT.
    pub probe_history_valid: bool,
    /// Static scene/light signature owned by the persistent hardware SSGI
    /// world cache. A change clears only the cache tail of the probe buffer.
    probe_world_cache_signature: u32,
    #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
    ssgi_temporal_diagnostics: Option<ssgi_temporal_diagnostics::SsgiTemporalDiagnosticResources>,

    /// Ticket 007b — true when the adapter granted
    /// `Features::EXPERIMENTAL_RAY_QUERY` at device creation. Flips the
    /// probe trace pass from the SW Hi-Z path (007a) to the HW ray-query
    /// path. `BLOOM_FORCE_SW_GI=1` at platform init leaves this false.
    pub hw_rt_enabled: bool,
    /// Top-level acceleration structure. Lazy — allocated on the first
    /// frame that finds at least one per-node BLAS ready. Capacity
    /// rounded up to 1024 instances; resized only when exceeded.
    pub tlas: Option<gpu::Tlas>,
    pub tlas_max_instances: u32,
    /// Triangles of new BLAS admitted to the ray scene per frame; 0 (the
    /// default) admits one BLAS a frame whatever its size. Set by the world
    /// streamer while a streamed world is open, else the game's (below).
    pub blas_build_triangle_budget: u32,
    /// The game's budget (`ray_scene_budget.rs`), in force while no streamed world is open.
    pub blas_budget_game: u32,
    /// Capacity the CURRENT tlas object was created with. The dynamic
    /// (skinned) instance count grows mid-run when waves spawn, so the
    /// TLAS must be recreated when the total exceeds what it was built
    /// for — `tlas_max_instances` alone can't tell (the instance-data
    /// buffer grows it before the TLAS check runs).
    tlas_created_cap: u32,
    /// `SceneGraph::tlas_version` the last time we rebuilt the TLAS +
    /// instance-data buffer. Mismatch → rebuild. Mirrors `shadow_version`'s
    /// cache pattern (ticket 004).
    pub tlas_built_version: u64,
    /// Per-instance GI data (flat albedo + flat normal_ws + emissive),
    /// indexed by the TLAS instance's `custom_data`. Rebuilt alongside
    /// the TLAS instance list.
    pub tlas_instance_data_buffer: Option<gpu::Buffer>,
    /// Number of initialized records from the preceding rebuild. The GPU
    /// buffer is capacity-sized and SDF shaders use `arrayLength`, so records
    /// beyond a shrunken live set must be zeroed instead of retaining stale
    /// glass/card metadata.
    tlas_instance_data_count: u32,

    pub probe_place_pipeline: LazyComputePipeline,
    pub probe_place_layout: gpu::BindGroupLayout,
    probe_place_uniform: gpu::FrameBuffer<ProbePlaceParams>,
    probe_place_bg_cache: Option<gpu::BindGroup>,

    pub probe_trace_pipeline: LazyComputePipeline,
    pub probe_trace_layout: gpu::BindGroupLayout,
    probe_trace_uniform: gpu::FrameBuffer<ProbeTraceParams>,
    probe_trace_bg_cache: [Option<gpu::BindGroup>; 2],

    /// Ticket 007b — HW-path trace pipeline and its distinct layout
    /// (includes the TLAS + instance_data buffer bindings that the SW
    /// layout doesn't carry). `Some` only when `hw_rt_enabled`; `None`
    /// otherwise so the shader module isn't even compiled.
    pub probe_trace_hw_pipeline: Option<LazyComputePipeline>,
    /// Lazily compiled specialization. It is absent until an SSGI frame
    /// actually contains imported physical transmission.
    pub probe_trace_hw_transparent_pipeline: Option<gpu::ComputePipeline>,
    pub probe_trace_hw_layout: Option<gpu::BindGroupLayout>,
    /// V3 — [Option; 2] so the HW trace can bind the prev-frame
    /// probe history on a per-frame ping-pong index, matching the
    /// SW cache shape.
    probe_trace_hw_bg_cache: [Option<gpu::BindGroup>; 2],
    // --- Path tracing (PT-1, docs/pt/pt-roadmap.md) ---
    /// Base megakernel; None when the adapter lacks ray query.
    pub pt_pipeline: Option<LazyComputePipeline>,
    pub pt_layout: Option<gpu::BindGroupLayout>,
    /// Lazy group-2 specialization. Base-only PT never creates or binds it.
    pt_layered: layered_pbr_pt::PtLayeredRuntimeState,
    /// Accumulation ping-pong bind groups, invalidated with their resources.
    pt_bg: [Option<gpu::BindGroup>; 2],
    /// What `pt_bg` writes to: the traced diffuse (`traced_gi`) and its SSGI target, or the frame.
    pt_bg_gi: Option<(bool, usize)>,
    pt_uniform_buffer: gpu::FrameBuffer<PtParamsCpu>,
    /// Vec4 storage-buffer accumulation ping-pong, recreated at trace extent.
    pt_accum_buffers: [Option<gpu::Buffer>; 2],
    /// SVGF (mu1, mu2, history length, raw depth) ping-pong.
    pt_moments_buffers: [Option<gpu::Buffer>; 2],
    pt_accum_idx: usize,
    pt_accum_count: u32,
    /// Last accumulated VP; motion resets progressive accumulation.
    pt_prev_vp: [[f32; 4]; 4],
    /// The camera at the traced diffuse's last frame (position, view 3x3), for its cut test.
    pt_gi_prev_cam: Option<([f32; 3], [[f32; 3]; 3])>,
    /// TLAS version last traced; a rebuild invalidates accumulation.
    pt_last_tlas_version: u64,
    pt_debug: f32,
    pt_frame_index: u32,
    /// Global sample scramble; zero preserves checked-in golden sequences.
    pt_rng_seed: u32,
    #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
    pt_temporal_diagnostics: Option<pt_temporal_diagnostics::PtTemporalDiagnosticResources>,
    /// BLOOM_PT_RESTIR=1 — PT-4 experimental ReSTIR DI (kernel ext.w).
    pt_restir: bool,
    /// PT-4 — ReSTIR reservoir ping-pong, sized with the accum pair.
    pt_resv_buffers: [Option<gpu::Buffer>; 2],
    /// Skinned draws awaiting dynamic TLAS instance construction.
    pt_dynamic_draws: Vec<PtDynamicDraw>,
    /// Skinned meshes kept unchanged in the ray scene, and their palettes (`pt_dyn_still.rs`).
    pt_dyn_still: pt_dyn_still::Still,
    /// Dynamic windows last uploaded to the PT megabuffers, in order:
    /// (model cache handle, mesh index, CPU vertex pointer, vertex count,
    /// index count). Lets an unchanged frame skip the re-upload.
    pt_dyn_uploaded_layout: Vec<(u64, usize, usize, u32, u32)>,
    /// With the path tracer on, what the static part of the last upload was copied from
    /// (`static_pt_key`): the scene's geometry version and each node's window, in order. None
    /// when the last upload had no static part.
    pt_static_uploaded_key: Option<u64>,
    /// Per-slot geometry windows for compute pre-skin and BLAS build.
    pt_dyn_windows: Vec<PtDynWindow>,
    /// Dynamic BLAS pool, recreated when a slot's geometry size changes.
    pt_dyn_blas: Vec<pt_dynamic_skin::PtDynBlas>,
    /// Counts dynamic-skin frames; staggers the periodic full rebuilds of
    /// refitted dynamic BLASes.
    pt_dyn_blas_frame: u32,
    /// Opt-in: skinned meshes' megabuffer windows kept across frames (`pt_dyn_pool.rs`).
    pt_dyn_pool: pt_dyn_pool::PtDynPool,
    /// Writes posed world-space vertices before dynamic BLAS builds.
    pt_skin_pipeline: Option<gpu::ComputePipeline>,
    pt_skin_layout: Option<gpu::BindGroupLayout>,
    /// Per-slot uniform buffers for the pre-skin params (grow-only).
    pt_skin_params: Vec<gpu::Buffer>,
    pt_skin_bgs: Vec<Option<pt_dynamic_skin::PtSkinBindGroup>>,
    /// Grow-only concatenated geometry for interpolated hit shading.
    pt_geo_vertex_buffer: Option<gpu::Buffer>,
    pt_geo_index_buffer: Option<gpu::Buffer>,
    /// Whether bounce hit shading can bind the texture array.
    pt_texture_arrays_enabled: bool,
    /// PT-2 — the texture binding array lives in its own group (wgpu
    /// forbids binding arrays next to uniform buffers).
    pt_tex_layout: Option<gpu::BindGroupLayout>,
    pt_tex_bg: Option<gpu::BindGroup>,
    /// Texture-store length baked into the current bind group.
    pt_bg_texture_count: usize,
    /// Debug-16 numeric readback (see pt_pass.rs).
    pt_readback_buffer: Option<gpu::Buffer>,
    pt_dump_written: bool,
    /// PT-3b — SVGF wavelet filter (realtime mode): four à-trous
    /// iterations (steps 1/2/4/8) on the trace grid, then a full-res
    /// upsample+modulate pass.
    pt_atrous_mid_pipeline: Option<LazyComputePipeline>,
    pt_atrous_final_pipeline: Option<LazyComputePipeline>,
    pt_atrous_layout: Option<gpu::BindGroupLayout>,
    /// Per-iteration uniform (step size + first-iteration flag + extent).
    pt_atrous_params_bufs: [gpu::Buffer; 6],
    pt_atrous_scratch: Option<gpu::Buffer>,
    pt_atrous_scratch2: Option<gpu::Buffer>,
    /// Bind groups indexed [written accum idx][stage 0..5]: stage 0 =
    /// accum[written]→scratch, 1..4 ping-pong the scratches, 5 = final
    /// upsample to hdr. All six bind moments[written] as the geometry
    /// side-channel, hence the per-written-idx variants. Invalidated
    /// with pt_bg.
    pt_atrous_bgs: [[Option<gpu::BindGroup>; 6]; 2],
    /// True when the PT kernel actually replaced this frame's scene
    /// colour. Mode 1 leaves the raster frame on screen until a few
    /// samples have accumulated (a moving camera = perpetual resets =
    /// raw 1-spp noise), and for those frames SSGI/SSR must keep
    /// running — so the downstream gates check pt_owns_frame(), not
    /// pt_active().
    pt_wrote_frame: bool,

    /// Ticket 014 V3 — SW SDF sphere-trace pipeline + layout.
    /// Active whenever the scene clipmap has been baked; chosen at
    /// dispatch time over the Hi-Z SW fallback when available.
    pub probe_trace_sdf_pipeline: LazyComputePipeline,
    /// SW counterpart of `probe_trace_hw_transparent_pipeline`.
    pub probe_trace_sdf_transparent_pipeline: Option<gpu::ComputePipeline>,
    pub probe_trace_sdf_layout: gpu::BindGroupLayout,
    /// V3 — same [Option; 2] shape as the HW + SW caches.
    probe_trace_sdf_bg_cache: [Option<gpu::BindGroup>; 2],

    // --- Ticket 013: Mesh Cards (Surface Cache, V2 — 6-axis + per-frame lighting) ---
    /// Albedo atlas, baked once per mesh at model load.
    pub mesh_card_atlas: gpu::Texture,
    pub mesh_card_atlas_view: gpu::TextureView,
    pub mesh_card_atlas_sampler: gpu::Sampler,
    /// Ticket 013 V3 — emissive atlas, baked alongside albedo.
    pub mesh_card_emissive_tex: gpu::Texture,
    pub mesh_card_emissive_view: gpu::TextureView,
    /// Radiance atlas — lit each frame by the card-lighting compute
    /// pass, then sampled at hit by the HW probe trace. Same geometry
    /// as the albedo atlas.
    pub mesh_card_radiance_tex: gpu::Texture,
    pub mesh_card_radiance_view: gpu::TextureView,
    /// Per-slot metadata buffer: one vec4 per slot holding the card
    /// face's world-space normal (xyz) + unused w. Populated as
    /// captures land; consumed by the card-lighting pass for NdotL.
    pub card_slot_meta_buffer: gpu::Buffer,

    pub card_capture_pipeline: MeshPipelines,
    pub card_capture_uniform_layout: gpu::BindGroupLayout,
    pub card_capture_texture_layout: gpu::BindGroupLayout,
    pub card_capture_uniform: gpu::Buffer,
    /// Reused 64×64 capture targets. Depth-testing selects the actual front
    /// surface before each resolved card is copied into its atlas slot.
    pub card_capture_albedo_scratch: gpu::Texture,
    pub card_capture_albedo_scratch_view: gpu::TextureView,
    pub card_capture_emissive_scratch: gpu::Texture,
    pub card_capture_emissive_scratch_view: gpu::TextureView,
    pub card_capture_depth_scratch: gpu::Texture,
    pub card_capture_depth_scratch_view: gpu::TextureView,
    pub card_capture_fallback_tex: gpu::Texture,
    pub card_capture_fallback_view: gpu::TextureView,

    pub card_light_pipeline: LazyComputePipeline,
    pub card_light_layout: gpu::BindGroupLayout,
    /// RT-capable coherent relight; absent on adapters without ray queries.
    card_light_hw_pipeline: Option<LazyComputePipeline>,
    card_light_hw_layout: Option<gpu::BindGroupLayout>,
    card_light_uniform: gpu::FrameBuffer<CardLightParams>,
    card_light_bg_cache: Option<gpu::BindGroup>,
    card_light_hw_bg_cache: Option<gpu::BindGroup>,
    /// True only after the radiance atlas and cardless instance visibility
    /// were baked against the fully admitted TLAS.
    card_light_coherent: bool,
    /// 0→1 fade applied to the coherent card-lit GI term after the bake
    /// completes, so the delayed handoff cannot pop indirect lighting in.
    card_light_coherent_ramp: f32,
    /// Dirty-gate for `light_mesh_cards`: hash of every lighting-relevant
    /// input at the last relight (sun, sky, cascade VPs, slot count,
    /// card content version). The relight repaints the entire card atlas
    /// (~7 MTexels for a forest scene) and used to run every frame for a
    /// sun that never moves. 0 = never relit.
    card_light_input_hash: u64,
    /// Bumped whenever pending card captures drain (card albedo/emissive
    /// content changed) so the relight gate can't go stale.
    card_content_version: u64,

    // --- Ticket 014: per-mesh UDF bake ---
    pub sdf_bake_pipeline: LazyComputePipeline,
    pub sdf_bake_layout: gpu::BindGroupLayout,
    pub sdf_bake_uniform: gpu::Buffer,
    /// Ticket 022 — staging buffers awaiting readback so freshly-baked
    /// per-mesh SDFs can be written to the disk cache. Populated by
    /// `bake_pending_sdfs` (one entry per dispatch); drained by
    /// `flush_sdf_cache_writes` after the frame's main submit, which
    /// maps each buffer, copies bytes to the cache file, and drops it.
    /// Empty on cache-hit frames and after cold launch finishes.
    sdf_cache_writes: Vec<(crate::sdf_cache::MeshHash, gpu::Buffer)>,

    // --- Ticket 014 V2: scene-wide SDF clipmap ---
    pub scene_sdf_clipmap_tex: gpu::Texture,
    pub scene_sdf_clipmap_view: gpu::TextureView,
    /// Set once when the scene clipmap has been baked. V5 clears this
    /// flag when the camera wanders past the rebake threshold, so the
    /// bake path fires again to re-centre the clipmap.
    pub scene_sdf_clipmap_built: bool,
    /// Ticket 014 V5 — current clipmap origin in world space (voxel-
    /// snapped camera position at last bake). Read every frame by the
    /// trace uniform; updated at bake time.
    pub scene_sdf_clipmap_origin: [f32; 3],
    /// Scene/material representation captured by the live clipmap. A scene
    /// version or transparent-GI mode mismatch starts an amortized rebake.
    scene_sdf_clipmap_scene_version: u64,
    scene_sdf_clipmap_transparent_gi: bool,
    /// Fullscreen-lag fix — dedicated binned+sliced clipmap bake
    /// pipeline (the per-mesh `sdf_bake_pipeline` stays brute-force;
    /// its 32³ per-mesh volumes are already rate-limited).
    sdf_clipmap_bake_pipeline: LazyComputePipeline,
    sdf_clipmap_bake_layout: gpu::BindGroupLayout,
    scene_sdf_clipmap_staging_tex: gpu::Texture,
    scene_sdf_clipmap_staging_view: gpu::TextureView,
    /// Camera drifted past the rebake threshold — start a new bake job
    /// as soon as the previous one (if any) completes.
    scene_sdf_clipmap_rebake_needed: bool,
    sdf_clipmap_job: Option<SdfClipmapBakeJob>,
    sdf_clipmap_soup: sdf_clipmap_prep::ClipmapSoup,

    // --- Ticket 014 V6/V10: World-Space Radiance Cache ---
    pub wsrc_atlas_tex: gpu::Texture,
    pub wsrc_atlas_view: gpu::TextureView,
    /// V10 — linear-filtering sampler for the padded WSRC atlas.
    /// Clamp-to-edge in all axes: edge-extend behaves identically
    /// to the baked borders so the miss-path lookup stays well-
    /// defined at probe seams.
    pub wsrc_atlas_sampler: gpu::Sampler,
    pub wsrc_bake_pipeline: LazyComputePipeline,
    pub wsrc_bake_layout: gpu::BindGroupLayout,
    wsrc_bake_uniform: gpu::FrameBuffer<WsrcBakeParams>,
    wsrc_bake_bg_cache: Option<gpu::BindGroup>,
    /// V14 — HW-ray-traced WSRC bake. Built only when
    /// `hw_rt_enabled`. Same `WsrcBakeParams` uniform as the SW
    /// bake; extra bindings carry the TLAS + per-instance GI data
    /// + card atlas so probe-octel rays can sample pre-lit Mesh
    /// Cards radiance at hit points.
    pub wsrc_bake_hw_pipeline: Option<LazyComputePipeline>,
    /// Lazy one-layer transmission specialization of the HW WSRC bake.
    pub wsrc_bake_hw_transparent_pipeline: Option<gpu::ComputePipeline>,
    pub wsrc_bake_hw_layout: Option<gpu::BindGroupLayout>,
    wsrc_bake_hw_bg_cache: Option<gpu::BindGroup>,
    /// V13 — per-cascade state. Each cascade (near/mid/far) tracks
    /// its own `built` flag, world-region-snapped origin, and lighting
    /// snapshot. Region size scales with cascade extent, so the far cascade
    /// rebakes far less often than the near one.
    pub wsrc_built: [bool; 3],
    pub wsrc_origin: [[f32; 3]; 3],
    /// Ticket 014 V7/V12/V13 — per-cascade last-baked lighting
    /// state. `sun_dir` is xyz + intensity in w (intensity isn't
    /// threshold-checked on its own — it's folded into `sun_color
    /// × intensity`). V12 perceptual hysteresis applies per cascade
    /// — any one cascade going out-of-threshold rebakes only that
    /// cascade.
    pub wsrc_last_sun_dir: [[f32; 4]; 3],
    pub wsrc_last_sun_color: [[f32; 3]; 3],
    pub wsrc_last_sky_color: [[f32; 3]; 3],

    pub probe_temporal_pipeline: LazyComputePipeline,
    pub probe_spatial_pipeline: LazyComputePipeline,
    pub probe_temporal_layout: gpu::BindGroupLayout,
    probe_temporal_uniform: gpu::FrameBuffer<ProbeTemporalParams>,
    probe_temporal_bg_cache: [Option<gpu::BindGroup>; 2],

    pub probe_resolve_pipeline: LazyComputePipeline,
    pub probe_resolve_layout: gpu::BindGroupLayout,
    probe_resolve_uniform: gpu::FrameBuffer<ProbeResolveParams>,
    probe_resolve_bg_cache: [Option<gpu::BindGroup>; 2],

    /// Depth of field render target (full-res HDR). DoF pass reads
    /// TAA output + depth, writes variable-radius Poisson disc blur
    /// here. Composite reads this instead of TAA when DoF is on.
    pub dof_rt_texture: gpu::Texture,
    pub dof_rt_view: gpu::TextureView,
    pub dof_pipeline: LazyRenderPipeline,
    pub dof_layout: gpu::BindGroupLayout,
    dof_uniform_buffer: gpu::FrameBuffer<DofParams>,
    dof_bind_group_cache: [Option<gpu::BindGroup>; postfx_chain::PostFxSource::COUNT],
    /// DoF master switch. Default false — no perf cost when off.
    pub dof_enabled: bool,
    /// Focus distance in world units from the camera. Objects at
    /// this distance are perfectly sharp. Default 10.0.
    pub dof_focus_distance: f32,
    /// Aperture (CoC scale). 0 = no blur, 0.05 = subtle, 0.2 = heavy.
    /// Default 0.0 (disabled even when dof_enabled is true).
    pub dof_aperture: f32,
    /// Maximum blur disc radius in UV units. Clamps the CoC so the
    /// blur never exceeds this radius. Default 0.02.
    pub dof_max_blur: f32,
    /// Metres in front of / behind the focus distance that stay sharp.
    pub dof_sharp_range: [f32; 2],

    /// Per-pixel velocity render target (Rg16Float, surface size).
    /// Third color attachment in the HDR pass; written by the 3D and
    /// scene fragment shaders with screen-space velocity. Read by
    /// the motion blur pass and TAA for per-object reprojection.
    pub velocity_rt_texture: gpu::Texture,
    pub velocity_rt_view: gpu::TextureView,

    /// Motion blur render target (full-res HDR). Motion blur pass
    /// reads color + velocity, writes directionally-blurred result
    /// here. Composite reads this instead of the upstream source
    /// when motion blur is enabled.
    pub motion_blur_rt_texture: gpu::Texture,
    pub motion_blur_rt_view: gpu::TextureView,
    pub motion_blur_pipeline: LazyRenderPipeline,
    pub motion_blur_layout: gpu::BindGroupLayout,
    motion_blur_uniform_buffer: gpu::FrameBuffer<MotionBlurParams>,
    motion_blur_bind_group_cache: [Option<gpu::BindGroup>; postfx_chain::PostFxSource::COUNT],
    /// Motion blur master switch. Default false — no perf cost when off.
    pub motion_blur_enabled: bool,
    /// Velocity multiplier. Higher = more blur for the same motion.
    /// Default 1.0.
    pub motion_blur_strength: f32,
    /// Maximum blur radius in UV units. Clamps velocity so blur never
    /// exceeds this radius. Default 0.05.
    pub motion_blur_max_blur: f32,

    /// Screen-space subsurface scattering (SSS) render target — full-res
    /// HDR. The SSS pass reads the motion-blur (or DoF/TAA/HDR) output and
    /// writes a chromatically-blurred version here. Composite reads this
    /// instead of the upstream source when SSS is on.
    pub sss_rt_texture: gpu::Texture,
    pub sss_rt_view: gpu::TextureView,
    pub sss_pipeline: LazyRenderPipeline,
    pub sss_layout: gpu::BindGroupLayout,
    sss_uniform_buffer: gpu::FrameBuffer<SssParams>,
    sss_bind_group_cache: [Option<gpu::BindGroup>; postfx_chain::PostFxSource::COUNT],
    /// SSS master switch. Default false — zero perf cost when off.
    pub sss_enabled: bool,
    /// SSS scatter strength: 0 = no blur (even when enabled), 1 = full
    /// chromatic blur blended over the source. Default 0.5.
    pub sss_strength: f32,
    /// SSS blur radius in UV units. Controls how far light scatters
    /// beneath the surface. Default 0.01 (~1% of viewport width).
    pub sss_width: f32,

    /// Upscale pass — runs only when `render_scale < 1.0 && !taa_enabled`,
    /// reading the render-res `composed_rt` and writing the full-surface
    /// `upscale_rt` via bilinear or Catmull-Rom. When TAA is on the TAA
    /// pass handles upscaling itself and this pass is skipped.
    pub upscale_rt_texture: gpu::Texture,
    pub upscale_rt_view: gpu::TextureView,
    pub upscale_pipeline: LazyRenderPipeline,
    pub upscale_layout: gpu::BindGroupLayout,
    upscale_uniform_buffer: gpu::FrameBuffer<UpscaleParams>,
    upscale_bind_group_cache: [Option<gpu::BindGroup>; 3],
    /// 0 = bilinear (cheap), 1 = Catmull-Rom 5-tap (sharper edges).
    /// Default 1.
    pub upscale_mode: u32,

    /// Contrast-adaptive sharpen pass — 5-tap cross kernel. Gated on
    /// `cas_strength > 0`; default 0 = pass skipped. Reads whatever
    /// texture composite would have sampled (sss/mb/dof/taa/upscale/
    /// composed) and writes full-surface `cas_rt` that composite
    /// then consumes.
    pub cas_rt_texture: gpu::Texture,
    pub cas_rt_view: gpu::TextureView,
    pub cas_pipeline: LazyRenderPipeline,
    pub cas_layout: gpu::BindGroupLayout,
    cas_uniform_buffer: gpu::FrameBuffer<RcasParams>,
    cas_bind_group_cache: [Option<gpu::BindGroup>; postfx_chain::PostFxSource::COUNT],
    /// 0 = off (default), 0.3 subtle, 0.6 punchy, 1.0 max.
    pub cas_strength: f32,

    // Per-frame 2D batch
    vertices_2d: Vec<Vertex2D>,
    indices_2d: Vec<u32>,
    draw_calls_2d: Vec<DrawCall2D>,

    // Per-frame 3D batch
    pub vertices_3d: Vec<Vertex3D>,
    pub indices_3d: Vec<u32>,
    draw_calls_3d: Vec<DrawCall3D>,
    /// Immediate draws cast shadows (`setDrawShadowCasting`); on each frame.
    pub(crate) immediate_cast_shadows: bool,
    /// The cross-fade amount of the immediate model draws that follow
    /// (`setDrawDissolve`, the scene shader's `dissolved`); 0 each frame.
    pub(crate) immediate_dissolve: f32,
    /// Immediate draws cast into local lights' shadow cubes
    /// (`setDrawLocalShadowCasting`); on each frame.
    pub(crate) immediate_local_cast: bool,
    immediate_motion: immediate_motion::History,
    current_texture_3d: u32,

    // Persistent GPU buffers (reused across frames, grown as needed)
    persistent_vb_2d: gpu::Buffer,
    persistent_ib_2d: gpu::Buffer,
    persistent_vb_3d: gpu::Buffer,
    persistent_ib_3d: gpu::Buffer,
    persistent_vb_2d_capacity: usize, // in bytes
    persistent_ib_2d_capacity: usize,
    persistent_vb_3d_capacity: usize,
    persistent_ib_3d_capacity: usize,

    // Cached model GPU buffers (static AND skinned — skinned VBs keep
    // raw bind-pose joint indices; the scene VS skins them per draw)
    model_gpu_cache: HashMap<u64, Option<Vec<GpuMesh>>>,
    texture_streaming: texture_streaming::TextureStreaming,
    shared_textures: shared_textures::SharedTextures,
    /// Original model-mesh indices represented by a compact compatibility-only
    /// cache. Absent means the handle owns an ordinary complete model cache.
    #[cfg(feature = "models3d")]
    model_virtual_compatibility_sources: HashMap<u64, Vec<usize>>,
    /// Shared static geometry, GPU culling, and indirect submission.
    gpu_driven: gpu_driven::GpuDrivenRenderer,
    /// Explicit opt-in virtual producer chain. `None` is the shipping default
    /// and owns no pool, transient buffer, visibility target, or pipeline.
    #[cfg(feature = "models3d")]
    virtual_geometry: Option<virtual_geometry_integration::RendererVirtualGeometry>,
    /// Models with a cooked archive attached and the frame's virtual draws.
    #[cfg(feature = "models3d")]
    virtual_models: virtual_model_api::VirtualModelState,
    /// Lazy buffers for workload-gated per-page VSM indirect submission.
    vsm_gpu_casters: vsm_gpu_casters::VsmGpuCasters,
    /// Handles whose cached meshes carry skin weights, recorded at cache
    /// time so `bloom_draw_model` can pick the skinned cached path
    /// without rescanning vertices every frame.
    model_skinned: std::collections::HashSet<u64>,
    /// Cached-model handles containing at least one glTF BLEND primitive.
    /// Populated once at upload so draw submission can open the translucent
    /// path without rescanning every mesh.
    model_blended: std::collections::HashSet<u64>,
    /// Cached-model handles containing at least one layered-PBR BLEND
    /// primitive. Keeps lazy transparent pipeline creation O(1) per frame.
    model_layered_blended: std::collections::HashSet<u64>,
    /// Cached-model handles containing at least one active imported
    /// transmission primitive.
    model_refractive: std::collections::HashSet<u64>,
    model_draw_commands: Vec<CachedModelDraw>,
    cached_model_motion: model_draw::CachedModelMotionHistory,
    /// Per-frame O(1) translucent-pass gate for cached-model draws.
    has_blend_model_draws: bool,
    has_layered_blend_model_draws: bool,
    has_refractive_model_draws: bool,
    has_refractive_scene_nodes: bool,
    /// Pooled per-draw uniforms for cached-model draws: ONE buffer with
    /// per-slot bind groups at 256 B offsets. Draw submission packs each
    /// slot's Uniforms3D into `model_uniform_scratch` CPU-side; end-frame
    /// flushes the whole range with a single `write_buffer`. (Previously
    /// one buffer + one 208 B write per MESH per frame — ~450 calls/frame
    /// for the forest. Same pooling pattern as scene.rs node uniforms.)
    model_uniform_pool: gpu::Buffer,
    model_uniform_pool_capacity: usize,
    model_uniform_scratch: Vec<u8>,
    model_uniform_bind_groups: Vec<gpu::BindGroup>,
    next_model_uniform_slot: usize,
    current_vp_matrix: [[f32; 4]; 4],
    current_view_matrix: [[f32; 4]; 4],
    current_proj_matrix: [[f32; 4]; 4],
    /// Projection matrix before the TAA sub-pixel jitter is applied.
    /// Used for shadow cascade fitting — the jitter would otherwise
    /// nudge the cascade VPs every frame and defeat the shadow cache.
    current_proj_matrix_unjittered: [[f32; 4]; 4],
    /// Cached inverses of the current projection and view-projection
    /// matrices, recomputed once per `begin_mode_3d` and reused by
    /// every post-FX pass (SSAO, SSR, SSGI, DoF, scene_compose).
    /// Without this cache the renderer calls `mat4_invert` 4-5 times
    /// per frame on the same matrices.
    current_inv_proj_matrix: [[f32; 4]; 4],
    current_inv_vp_matrix: [[f32; 4]; 4],
    current_camera_pos: [f32; 3],
    /// Cloud deck: [shadow strength, deck height (m), feature scale, drift speed].
    /// Strength 0 (the default) means the world ignores the clouds entirely, so
    /// every existing game keeps the look it shipped with; the sky still draws
    /// them. See `common/clouds.wgsl`.
    cloud_params: [f32; 4],
    weather_params: [f32; 4],
    /// EN-043 — last frame's transform hash per static shadow caster, keyed by its
    /// stable identity. A caster whose transform CHANGED since last frame is
    /// promoted to the dynamic set instead of being left in the static set with a
    /// different content signature — which would invalidate the whole cascade's
    /// cached depth and re-render every tree in the world, every frame, because one
    /// pickup was bobbing.
    shadow_caster_tf: std::collections::HashSet<u64>,
    /// Per-model foliage wind amount, keyed by cached-model handle. Absent or 0
    /// = not a plant, don't move it. See `common/foliage_wind.wgsl`.
    foliage_wind: std::collections::HashMap<u64, f32>,
    /// Per-model thin-sheet transmission (`set_model_sheet_transmission`, opt-in), keyed by cached-model handle: how much
    /// of the sun on a woven sheet's far side comes through it (0 .. 1). Absent = opaque as before.
    sheet_transmission: std::collections::HashMap<u64, f32>,
    /// Whether foliage casters sway in the SHADOW pass too. Off by default and
    /// deliberately so: a swaying caster can no longer use the cached static
    /// shadow depth, so every tree re-renders into every cascade every frame.
    /// That is a real cost, and it buys canopy dapple that MOVES — worth it on a
    /// machine with headroom, not worth a frame-rate cliff on one without.
    foliage_shadow_motion: bool,
    uniform_3d_layout: gpu::BindGroupLayout,

    // State
    pub render_mode: RenderMode,
    clear_color: gpu::Color,
    // Multi-skin per-frame staging.
    //
    // Each `updateModelAnimation` call appends one entry to
    // `pending_skin_groups` — a pre-scaled/positioned pose for one
    // skinned model. The matching `drawModel` call consumes the
    // front entry (FIFO), copies its matrices into
    // `frame_joint_data` at the current write cursor, and offsets
    // that draw's per-vertex joint indices by the cursor so the
    // shader samples its own pose from the shared 1024-slot buffer.
    // At `end_frame` the accumulator is flushed in one write.
    pub pending_skin_groups: Vec<Vec<[[f32; 4]; 4]>>,
    pub frame_joint_data: Vec<[[f32; 4]; 4]>,
    /// PT-7 — the PREVIOUS frame's palette for each staged group, in
    /// lockstep with `pending_skin_groups`/`frame_joint_data` (same
    /// offsets). The skinned VS reconstructs last frame's world
    /// position from it, which is what makes skeletal motion vectors
    /// real (they were exactly zero before — no history existed).
    pub pending_skin_groups_prev: Vec<Vec<[[f32; 4]; 4]>>,
    pub frame_joint_data_prev: Vec<[[f32; 4]; 4]>,
    /// Submission-slot history for the unkeyed editor/test API. A skipped
    /// frame empties the previous slot stream, so reappearance seeds current.
    skin_unkeyed_previous: Vec<Vec<[[f32; 4]; 4]>>,
    skin_unkeyed_current: Vec<Vec<[[f32; 4]; 4]>>,
    skin_unkeyed_previous_count: usize,
    skin_unkeyed_slot: usize,
    skin_motion_epoch: u64,
    /// Last staged palette per animation key (FFI anim handle). A few
    /// dozen entries at most — anim handles are per model slot, not
    /// per spawn — so no eviction is needed.
    skin_prev_palettes: std::collections::HashMap<u64, (u64, Vec<[[f32; 4]; 4]>)>,
    pub model_skin_scale: f32,

    // Shadow mapping
    pub shadow_map: crate::shadows::ShadowMap,
    // Screenshot capture (set flag, captured during end_frame)
    pub screenshot_requested: bool,
    pub screenshot_data: Option<(u32, u32, Vec<u8>)>,
    /// When set, the next end_frame_with_scene captures the framebuffer
    /// and writes it directly to this path as a PNG before clearing.
    /// Used by `bloom_take_screenshot()` so TS code (and CI / diff
    /// tooling) can grab a frame without going through geisterhand.
    pub pending_screenshot_path: Option<String>,
    /// Opt-in qualification-only directory for named graph outputs.
    pub pending_quality_capture_dir: Option<String>,
    /// One-shot native-encoding HDR/material/velocity/albedo capture directory.
    pub pending_mrt_capture_dir: Option<String>,
    // Q1: Render-to-texture override. When set, end_frame renders to this
    // texture view instead of the surface. Set by begin_texture_mode,
    // cleared by end_texture_mode.
    pub rt_color_view: Option<gpu::TextureView>,
    pub rt_depth_view: Option<gpu::TextureView>,
    pub rt_depth_texture: Option<gpu::Texture>,
    pub rt_width: u32,
    pub rt_height: u32,
    /// Split screen (split_views.rs): 0 = one view, the classic frame.
    pub split: split_views::SplitState,

    // Equirectangular HDR environment background. When a sky texture
    // is loaded, a full-screen pass samples it per-pixel by view
    // direction so the background matches a path-traced reference
    // (instead of a flat clear color). Populated via `load_env_from_hdr`.
    sky_texture: Option<gpu::Texture>,
    sky_bind_group: Option<gpu::BindGroup>,
    sky_uniform_buffer: gpu::FrameBuffer<SkyUniforms>,
    sky_pipeline: LazyRenderPipeline,
    sky_bind_group_layout: gpu::BindGroupLayout,
    sky_sampler: gpu::Sampler,

    // ----- EN-005 Phase 2: procedural sky -----
    // Toggled by `set_procedural_sky`; when true, the HDR pass calls
    // `render_procedural_sky_pass` instead of the panorama-based
    // `render_sky_pass`. The two paths are independent — the panorama
    // bind group/texture are untouched.
    procedural_sky_enabled: bool,
    sun_direction: [f32; 3],
    sun_intensity: f32,
    sun_rebake: sun_rebake::SunRebake,
    rayleigh_density: f32,
    aerial_strength: f32,
    mie_density: f32,
    ground_albedo: f32,
    sky_view_dirty: bool,
    _sky_view_lut_texture: gpu::Texture,
    _sky_view_lut_view: gpu::TextureView,
    sky_view_compute_pipeline: LazyComputePipeline,
    _sky_view_compute_bgl: gpu::BindGroupLayout,
    sky_view_uniform_buffer: gpu::FrameBuffer<SkyViewParams>,
    sky_view_compute_bind_group: gpu::BindGroup,
    procedural_sky_pipeline: LazyRenderPipeline,
    _procedural_sky_bgl: gpu::BindGroupLayout,
    procedural_sun_uniform_buffer: gpu::FrameBuffer<SunUniforms>,
    procedural_sky_bind_group: gpu::BindGroup,

    // EN-005 Phase 3 — IBL re-bake from procedural sky. The equirect
    // texture is the source for both the GGX-prefiltered specular mip
    // chain (which `lighting_bind_group` points at) and the diffuse
    // irradiance pass. Re-rendered every sun-move via
    // `bake_procedural_ibl`. Mip 0 holds the un-prefiltered sky
    // (sampled by anything that wants raw radiance); mips 1..N are
    // GGX-roughness-stratified for split-sum specular IBL.
    procedural_ibl_pipeline: LazyRenderPipeline,
    _procedural_ibl_bgl: gpu::BindGroupLayout,
    procedural_ibl_uniform_buffer: gpu::Buffer,
    procedural_ibl_bind_group: gpu::BindGroup,
    procedural_sky_equirect_texture: gpu::Texture,
    procedural_sky_equirect_full_view: gpu::TextureView,
    procedural_sky_equirect_mip0_view: gpu::TextureView,
    procedural_env_diffuse_texture: gpu::Texture,
    procedural_env_diffuse_view: gpu::TextureView,
    /// Bind group used by the GGX prefilter pipeline when re-baking
    /// procedural IBL — references the mip-0 view of
    /// `procedural_sky_equirect_texture` as its source.
    procedural_prefilter_bind_group: gpu::BindGroup,
    /// Tracks whether `lighting_bind_group` currently points at
    /// procedural IBL textures (vs the panorama path). Avoids a
    /// rebuild on every sun-move once the swap is done.
    lighting_bg_is_procedural: bool,

    // EN-005 V2 — aerial perspective. Volume LUT recomputed each
    // frame (camera moves) when procedural sky is active. Replaces
    // scene_compose's 16-step volumetric fog march with a single
    // 3D-tex sample per fragment.
    aerial_perspective_pipeline: LazyComputePipeline,
    _aerial_perspective_bgl: gpu::BindGroupLayout,
    aerial_perspective_uniform_buffer: gpu::FrameBuffer<AerialParams>,
    aerial_perspective_bind_group: gpu::BindGroup,
    _aerial_perspective_texture: gpu::Texture,
    pub aerial_perspective_view: gpu::TextureView,
    pub aerial_perspective_sampler: gpu::Sampler,
    /// Dedicated cosine-convolved diffuse irradiance texture. Separate
    /// from the GGX-prefiltered specular chain so both can use their
    /// full resolution range. Single mip at 128×64 equirect — ample
    /// for a low-frequency irradiance signal. `None` until an HDR is
    /// loaded; bind group falls back to `scene_env_default_view` (1×1
    /// gray) while empty.
    env_diffuse_texture: Option<gpu::Texture>,

    // Scene pipeline (retained scene graph rendering with normal
    // mapping). Distinct from pipeline_3d so immediate-mode draws
    // don't have to carry tangent vertex data or normal-map bindings.
    pub scene_pipeline: MeshPipelines,
    /// The settings the pipelines were last prewarmed for (lazy_pipeline.rs).
    prewarm_signature: u64,
    /// The prewarm threads; they end with the renderer (lazy_pipeline.rs).
    prewarming: lazy_pipeline::Prewarming,
    scene_transparent_pipeline: MeshPipelines,
    scene_transparent_double_sided_pipeline: MeshPipelines,
    scene_transparent_reactive_pipeline: Option<MeshPipelines>,
    scene_transparent_reactive_double_sided_pipeline: Option<MeshPipelines>,
    scene_weighted_transparent_pipeline: Option<MeshPipelines>,
    scene_weighted_transparent_double_sided_pipeline: Option<MeshPipelines>,
    weighted_transparency_resolve_pipeline: Option<gpu::RenderPipeline>,
    weighted_transparency_reactive_resolve_pipeline: Option<gpu::RenderPipeline>,
    weighted_transparency_resolve_layout: Option<gpu::BindGroupLayout>,
    weighted_transparency_resolve_bind_group: Option<gpu::BindGroup>,
    weighted_transparency_resolve_bind_group_key: Option<(u64, u64)>,
    transparency_composition_preference: TransparencyCompositionPreference,
    weighted_transparency_active: bool,
    temporal_reactive_active: bool,
    /// Lazy physical-transmission shadow resources and this frame's exact
    /// route gate. Opaque-only scenes keep both at None/false.
    transmitted_shadow_resources: Option<transmitted_shadows::TransmittedShadowResources>,
    transmitted_shadows_active: bool,
    scene_refractive_pipeline: Option<MeshPipelines>,
    scene_refractive_double_sided_pipeline: Option<MeshPipelines>,
    scene_refractive_uv1_pipeline: Option<MeshPipelines>,
    scene_refractive_uv1_double_sided_pipeline: Option<MeshPipelines>,
    scene_refractive_reactive_pipeline: Option<MeshPipelines>,
    scene_refractive_reactive_double_sided_pipeline: Option<MeshPipelines>,
    scene_refractive_reactive_uv1_pipeline: Option<MeshPipelines>,
    scene_refractive_reactive_uv1_double_sided_pipeline: Option<MeshPipelines>,
    /// Native physical-transmission group 4 specialization. Present only when
    /// the bounded screen-space reflection tier is startup-enabled and a
    /// contributing material has forced lazy pipeline creation.
    #[cfg(not(fold_scene_inputs))]
    scene_refractive_inputs_layout: Option<gpu::BindGroupLayout>,
    #[cfg(not(fold_scene_inputs))]
    scene_refractive_inputs_bg: Option<gpu::BindGroup>,
    #[cfg(not(fold_scene_inputs))]
    scene_refractive_inputs_cache: recent_bind_groups::RecentBindGroups<3>,
    #[cfg(not(fold_scene_inputs))]
    scene_refractive_reflection_params_buffer: Option<gpu::Buffer>,
    refractive_reflections_active: bool,
    /// EN-044 — depth-only prepass over the same cached-model draws.
    pub scene_depth_pipeline: MeshPipelines,
    /// The same with a fragment stage that cannot discard, for solid meshes.
    scene_depth_opaque_pipeline: MeshPipelines,
    /// Shade-mode depth-only variant whose inert color slot makes it
    /// compatible with the inline packed visibility attachment.
    #[cfg(not(target_arch = "wasm32"))]
    scene_depth_visibility_pipeline: Option<MeshPipelines>,
    detailed_surface: bool,
    alternate_surface_passes: surface_profile::SurfacePasses,
    surface_profiles: [surface_profile::Profiles; 2],
    skin_profiles: skin_profile::SkinProfiles,
    skin_scattering: skin_scattering::SkinScattering,
    /// The cached-model pipelines (plain, prepassed) for skinned draws while
    /// character shadow tiles are in use: the scene shader with the tile
    /// lookup, which only characters pay for (`crate::character_shadows`).
    character_tile_pipelines: Option<[MeshPipelines; 2]>,
    /// Character shadow tiles in use (crate::character_shadows).
    character_shadows: crate::character_shadows::CharacterShadows,
    /// EN-044 — cached-model pipeline for the prepassed path (no depth write, Equal).
    pub scene_pipeline_prepassed: MeshPipelines,
    /// The retained scene nodes' depth prepass and prepassed pipeline: as
    /// above, with scene_pipeline's back-face culling.
    scene_node_depth_pipeline: MeshPipelines,
    scene_node_pipeline_prepassed: MeshPipelines,
    pub scene_material_layout: gpu::BindGroupLayout,
    scene_sheen_albedo_lut: Option<layered_pbr_scene::SceneSheenAlbedoLut>,
    scene_layered_pbr_resources: Option<layered_pbr_scene::SceneLayeredPbrResources>,
    scene_iridescence_ssr_resources: Option<layered_pbr_ssr::SceneIridescenceSsrResources>,
    iridescence_ssr_active: bool,
    scene_layered_refractive_resources:
        Option<layered_pbr_refraction::SceneLayeredRefractiveResources>,
    scene_refractive_material_layout: Option<gpu::BindGroupLayout>,
    /// Startup-selected imported-transmission route. False restores the exact
    /// legacy import fallback for A/B diagnosis.
    imported_refraction_enabled: bool,
    /// Froxel light clustering (task #23). `Some` when the device has
    /// fragment-stage storage buffers (everything but WebGL2); the
    /// scene shader is then compiled with the clustered point-light
    /// loop and `lighting_layout` gains bindings 10–12. `None` keeps
    /// the plain count-driven loop.
    pub froxel: Option<froxel::FroxelPass>,
    /// 1×1 gray env fallback and its sampler — bound in the lighting
    /// bind group before any HDR is loaded. `load_env_from_hdr`
    /// rebuilds the lighting bind group to swap in the real env
    /// texture. Kept around so we can rebuild back to the default
    /// if env is ever cleared.
    _scene_env_default_texture: gpu::Texture,
    pub scene_env_default_view: gpu::TextureView,
    pub env_sampler: gpu::Sampler,
    pub lighting_layout: gpu::BindGroupLayout,
    /// Pre-computed split-sum BRDF LUT — 256x256 Rg16Float texture
    /// where (u, v) = (NdotV, roughness) and (r, g) = (scale, bias)
    /// for the GGX BRDF integral. Generated once on CPU in
    /// `Renderer::new` and never touched after.
    _brdf_lut_texture: gpu::Texture,
    pub brdf_lut_view: gpu::TextureView,
    pub brdf_lut_sampler: gpu::Sampler,
    /// EN-005 Phase 1 — Hillaire 2020 atmosphere LUTs, baked once
    /// at init from CPU code in `atmosphere_lut.rs`. Not yet sampled
    /// by any pass; Phase 2 wires them into the procedural sky pass.
    _atmosphere_transmittance_texture: gpu::Texture,
    pub atmosphere_transmittance_view: gpu::TextureView,
    _atmosphere_multi_scattering_texture: gpu::Texture,
    pub atmosphere_multi_scattering_view: gpu::TextureView,
    pub atmosphere_lut_sampler: gpu::Sampler,
    /// GGX prefilter pipeline. Run once per env load to convolve the
    /// HDR env into roughness-weighted mips, replacing the box filter
    /// stand-in. Matches Karis 2013's split-sum specular prefilter.
    pub prefilter_pipeline: LazyRenderPipeline,
    /// Diffuse irradiance prefilter pipeline (cosine-weighted env
    /// convolution). Run on the smallest mip so the scene shader's
    /// diffuse IBL sample is properly Lambertian, not GGX-with-rough.
    pub prefilter_diffuse_pipeline: LazyRenderPipeline,
    pub prefilter_layout: gpu::BindGroupLayout,
    pub prefilter_uniform_buffer: gpu::Buffer,
    /// Default flat-normal (tangent-space +Z) 1x1 texture view — used
    /// when a mesh has tangents but no normal map so the TBN sampling
    /// becomes a no-op (returns the geometric normal).
    ///
    /// Kept in its own field rather than pushed into `self.textures`
    /// so it does not offset the indices returned by
    /// `register_texture`. If it lived in `self.textures`, scene
    /// material bind groups would look up the wrong view — base color
    /// textures would silently point to this flat-blue normal map.
    _default_normal_texture: gpu::Texture,
    pub default_normal_view: gpu::TextureView,

    /// Opt-in shader-ABI material draw path.
    pub material_system: material_system::MaterialSystem,

    /// Short-lived graph-managed textures and buffers.
    pub transient_pool: transient::TransientPool,

    /// Immutable frame topologies keyed only by pass/resource configuration.
    frame_plan_cache: graph::PlanCache<graph::FramePlanKey>,
    /// Most recently selected plan, retained for diagnostics/capture tools.
    last_frame_plan: Option<std::sync::Arc<graph::CompiledGraph>>,
    /// Plan ids already emitted through `BLOOM_GRAPH_DUMP_DIR`.
    dumped_frame_plans: std::collections::HashSet<u64>,

    /// Phase 7 — persistent world-space impulse field. Games submit
    /// splats via `bloom_splat_impulse`; the renderer dispatches a
    /// compute pass per frame to decay + accumulate, then the front
    /// view is bound at `group(4) binding(4)` in scene_inputs.
    pub impulse_field: impulse_field::ImpulseField,

    /// EN-011 — Planar reflection probes, indexed by 1-based handle.
    /// Slots remain `None` after destroy so previously-issued handles
    /// never alias a future allocation. The probe RT is repainted
    /// each frame in `dispatch_planar_reflections` (called from
    /// `end_frame_with_scene` before the main material pass).
    pub planar_probes: Vec<Option<planar_reflection::PlanarReflectionProbe>>,
    /// Per-probe scratch UBO + bind group for the mirrored PerView.
    /// Parallel to `planar_probes` (1-based index minus one). Allocated
    /// alongside the probe in `create_planar_reflection`.
    pub planar_probe_view_buffers: Vec<Option<gpu::Buffer>>,
    /// Cached per-probe PerView bind group (live env/BRDF/shadow views).
    /// Rebuilding one per probe per frame was measurable churn — the
    /// inputs only change on env (re)load or probe creation, both of
    /// which clear the cache slot.
    pub planar_probe_view_bgs: Vec<Option<gpu::BindGroup>>,
    /// EN-011 — lazily-built resources for rendering cached models (trees,
    /// house) into the planar probe with a mirrored VP. Single-target HDR
    /// pipeline + a dynamic per-draw model uniform + a sun/ambient uniform.
    /// `None` until the first `dispatch_planar_reflections` with a probe.
    pub reflect_scene_pipeline: Option<MeshPipelines>,
    pub reflect_model_buf: Option<gpu::Buffer>,
    pub reflect_model_bg: Option<gpu::BindGroup>,
    pub reflect_light_buf: Option<gpu::Buffer>,
    pub reflect_light_bg: Option<gpu::BindGroup>,

    /// Phase 6 — hot-reload registry for file-backed materials. Each
    /// frame we drain pending file-change events and recompile any
    /// affected pipelines. Handles registered via
    /// `compile_material_from_file` participate; inline-string
    /// materials (compile_material) don't.
    pub material_hot_reload: hot_reload::MaterialHotReload,

    /// EN-017 V2 — game-supplied fullscreen post-pass STACK. Empty ⇒
    /// original zero-cost path. With N >= 1 entries, composite writes
    /// to `composite_ldr_rt_a`; pass[0] reads A and writes the next
    /// intermediate (or the swapchain if it's the last pass), and so
    /// on, ping-ponging between A and B. The 2D overlay still renders
    /// on top of the swapchain after the last pass.
    pub post_passes: Vec<post_pass::PostPassPipeline>,
    /// `post_frame.frame_index` of the post stack's next frame.
    post_frame_index: u32,
    /// Set by the final composite when it drew the frame's 2D overlay in the
    /// pass that writes the output; the overlay node then records nothing.
    overlay_2d_drawn: bool,
    /// LDR intermediate "slot A" the composite pass redirects into
    /// when at least one post-pass is installed. Allocated lazily on
    /// first `add_post_pass` call and resized in `resize`. Format
    /// mirrors `surface_config.format` so post-pass shaders see
    /// identical bits regardless of whether the stack is active.
    pub composite_ldr_rt_a: Option<gpu::Texture>,
    pub composite_ldr_rt_a_view: Option<gpu::TextureView>,
    /// LDR intermediate "slot B" — the second ping-pong target.
    /// Allocated lazily on first `add_post_pass` call where the stack
    /// length grows to >= 2 (single-pass setups never need slot B).
    pub composite_ldr_rt_b: Option<gpu::Texture>,
    pub composite_ldr_rt_b_view: Option<gpu::TextureView>,
    /// NonFiltering sampler used for the depth binding in post-pass
    /// shaders. Created once and reused.
    pub post_pass_depth_sampler: gpu::Sampler,
}

/// Ticket 014 — re-exposed for `SceneGraph::prepare()` to allocate
/// the per-mesh SDF texture alongside BLAS creation without needing
/// `pub(super)` access to the renderer's format module.
pub fn create_mesh_sdf_texture_public(
    device: &gpu::Device,
    label: &'static str,
) -> (gpu::Texture, gpu::TextureView) {
    formats::create_mesh_sdf_texture(device, label)
}

fn specialized_scene_shader_source(
    clustered_lights_available: bool,
    virtual_shadows_requested: bool,
) -> std::borrow::Cow<'static, str> {
    specialized_scene_shader_source_from(
        SCENE_SHADER.into(),
        clustered_lights_available,
        virtual_shadows_requested,
    )
}

/// Whether the scene shader is the low-tier or mobile variant, whose shadow
/// filters are their own (`mobile_shading`).
pub(crate) fn scene_shading_reduced() -> bool {
    low_tier::low_tier() || mobile_shading::mobile_shading_enabled()
}

fn specialized_scene_shader_source_from(
    base: std::borrow::Cow<'static, str>,
    clustered_lights_available: bool,
    virtual_shadows_requested: bool,
) -> std::borrow::Cow<'static, str> {
    let bloom_skip = std::env::var("BLOOM_SKIP").unwrap_or_default();
    let skip_froxel_shader = bloom_skip
        .split(',')
        .any(|token| token.trim() == "froxel_shader");
    let force_clustered_on = bloom_skip
        .split(',')
        .any(|token| token.trim() == "clustered_on");
    let use_plain_lights = (cfg!(mobile_lights) || skip_froxel_shader) && !force_clustered_on;
    let source: std::borrow::Cow<'static, str> = if clustered_lights_available && !use_plain_lights
    {
        froxel::clustered_scene_shader(&base).into()
    } else {
        base
    };
    let source: std::borrow::Cow<'static, str> = if virtual_shadows_requested {
        crate::virtual_shadows::directional_scene_shader(&source).into()
    } else if local_light_shadows::scene_receivers() {
        local_light_shadows::scene_shader(&source).into()
    } else {
        source
    };
    if bloom_skip.split(',').any(|token| token.trim() == "ibl") {
        let source = source.into_owned();
        match (
            source.find("//IBL_STRIP_BEGIN"),
            source.find("//IBL_STRIP_END"),
        ) {
            (Some(begin), Some(end)) if end > begin => {
                let end = end + "//IBL_STRIP_END".len();
                format!(
                    "{}\n    let ibl_diffuse = base_color * (1.0 - metallic) * occlusion\n        * lighting.camera_pos.w * 0.35;\n    let ibl_spec = vec3<f32>(0.0);\n    let ibl_clearcoat = vec3<f32>(0.0);\n{}",
                    &source[..begin],
                    &source[end..]
                )
                .into()
            }
            _ => source.into(),
        }
    } else {
        source
    }
}

impl Renderer {
    pub fn new(
        device: gpu::Device,
        queue: gpu::Queue,
        surface: gpu::Surface<'static>,
        surface_config: gpu::SurfaceConfiguration,
        logical_width: u32,
        logical_height: u32,
    ) -> Self {
        Self::new_impl(
            device,
            queue,
            Some(surface),
            surface_config,
            logical_width,
            logical_height,
        )
    }

    /// Headless renderer: no swapchain; frames render into an offscreen
    /// texture readable via the screenshot path. Used by the golden-image
    /// tests and available for server-side rendering.
    pub fn new_headless(device: gpu::Device, queue: gpu::Queue, width: u32, height: u32) -> Self {
        Self::new_headless_scaled(device, queue, width, height, width, height)
    }

    /// Headless, with a logical (points) size apart from the offscreen target's pixels: a hidden
    /// window's backing scale, so its frames are the visible window's.
    pub fn new_headless_scaled(
        device: gpu::Device,
        queue: gpu::Queue,
        width: u32,
        height: u32,
        logical_width: u32,
        logical_height: u32,
    ) -> Self {
        let surface_config = gpu::SurfaceConfiguration {
            // COPY_SRC: bloom_take_screenshot reads the swapchain back;
            // without it the readback copy is a swallowed validation
            // error and screenshots silently produce nothing.
            usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
            format: gpu::TextureFormat::Bgra8UnormSrgb,
            width,
            height,
            present_mode: gpu::PresentMode::Fifo,
            alpha_mode: gpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        Self::new_impl(
            device,
            queue,
            None,
            surface_config,
            logical_width,
            logical_height,
        )
    }

    fn new_impl(
        device: gpu::Device,
        queue: gpu::Queue,
        surface: Option<gpu::Surface<'static>>,
        surface_config: gpu::SurfaceConfiguration,
        logical_width: u32,
        logical_height: u32,
    ) -> Self {
        // Optional renderer paths must observe the same accepted tier as
        // device negotiation before selecting shader variants or resources.
        // A forced baseline/modern run therefore stays on canonical CSM even
        // when the high-tier VSM environment switch is also present.
        let renderer_capabilities =
            capabilities::RendererCapabilities::detect(device.features(), &device.limits());
        vertex_formats::configure_for_backend(device.adapter_info().backend);
        skin_scattering::decide(&device);
        crate::virtual_shadows::configure_capability_tier(renderer_capabilities.selected_tier);

        // EN-063 — the format frames are RENDERED in, as opposed to the
        // format the surface is CONFIGURED with. The tonemapper writes
        // LINEAR values and relies on hardware encode-on-store into an sRGB
        // target — which every native platform's surface provides. Browsers
        // don't: WebGPU canvases only offer bgra8/rgba8unorm, and rendering
        // linear into them displayed the whole game roughly a stop dark. So
        // when the surface format is non-sRGB, render through an sRGB VIEW
        // of the swapchain image (registered via `view_formats`) — same
        // hardware encode, no shader changes, and native platforms are
        // untouched (their surface format already is sRGB, so
        // output_format == surface_config.format there).
        let mut surface_config = surface_config;
        let output_format = match surface_config.format {
            gpu::TextureFormat::Bgra8Unorm => gpu::TextureFormat::Bgra8UnormSrgb,
            gpu::TextureFormat::Rgba8Unorm => gpu::TextureFormat::Rgba8UnormSrgb,
            f => f,
        };
        if output_format != surface_config.format
            && !surface_config.view_formats.contains(&output_format)
        {
            surface_config.view_formats.push(output_format);
        }

        // Ticket 007b: HW ray-tracing availability is a device-feature
        // query, set by whichever platform crate constructed this
        // device. Renderer internals branch on this flag when picking
        // the probe-trace pipeline.
        let hw_rt_enabled = capabilities::hardware_ray_query_enabled(device.features());
        // PT-2 — textured hit shading wants a bindless-ish texture
        // array. Both feature bits AND the element budget (a separate
        // limit that defaults to 0 and must be granted at device
        // creation), or the kernel compiles with the card-only stub.
        let pt_texture_arrays_enabled =
            device.features().contains(
                gpu::Features::TEXTURE_BINDING_ARRAY
                    | gpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            ) && device.limits().max_binding_array_elements_per_shader_stage
                >= PT_MAX_TEXTURES as u32;

        // --- Shaders ---
        let shader_2d = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("shader_2d"),
            source: gpu::ShaderSource::Wgsl(SHADER_2D.into()),
        });
        let shader_3d_source: std::borrow::Cow<'static, str> =
            if crate::virtual_shadows::virtual_shadows_requested() {
                crate::virtual_shadows::local_immediate_shader(SHADER_3D).into()
            } else {
                SHADER_3D.into()
            };
        let shader_3d = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("shader_3d"),
            source: gpu::ShaderSource::Wgsl(shader_3d_source),
        });

        // --- Uniform bind group layouts ---
        let uniform_2d_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("uniform_2d_layout"),
            entries: &[gpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: gpu::ShaderStages::VERTEX,
                ty: gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let texture_bind_group_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("texture_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let uniform_3d_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("uniform_3d_layout"),
            entries: &[gpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: gpu::ShaderStages::VERTEX,
                ty: gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        // --- Pre-allocate uniform buffers ---
        // 2D uses logical (points) dimensions so user HUD coords stay
        // consistent on HiDPI displays — the rasterizer upsamples to
        // the physical render target automatically.
        let initial_uniforms = Uniforms2D {
            screen_size: [logical_width as f32, logical_height as f32],
            _pad: [0.0; 2],
            view_proj: IDENTITY_MAT4,
        };

        let mut uniform_buffers = Vec::with_capacity(MAX_UNIFORM_SLOTS);
        let mut uniform_bind_groups = Vec::with_capacity(MAX_UNIFORM_SLOTS);
        for i in 0..MAX_UNIFORM_SLOTS {
            let buf = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some(&format!("uniform_2d_{}", i)),
                contents: bytemuck::bytes_of(&initial_uniforms),
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            });
            let bg = device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some(&format!("uniform_2d_bg_{}", i)),
                layout: &uniform_2d_layout,
                entries: &[gpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            uniform_buffers.push(buf);
            uniform_bind_groups.push(bg);
        }

        // --- 3D uniform buffer ---
        let uniform_buffer_3d = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("uniform_3d"),
            contents: bytemuck::bytes_of(&Uniforms3D {
                mvp: IDENTITY_MAT4,
                model: IDENTITY_MAT4,
                prev_mvp: IDENTITY_MAT4,
                model_tint: [1.0, 1.0, 1.0, 1.0],
                misc: [0.0; 4],
            }),
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        });
        let uniform_bind_group_3d = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("uniform_3d_bg"),
            layout: &uniform_3d_layout,
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer_3d.as_entire_binding(),
            }],
        });

        // --- Lighting uniform buffer ---
        // Lighting layout carries the lighting UBO + the equirect
        // environment map (mip-chained for split-sum specular) + the
        // pre-computed BRDF LUT used by the scene shader for IBL.
        // Bundling all per-frame globals here keeps us within the
        // default max_bind_groups = 4 (so we don't have to request a
        // higher device limit). pipeline_3d doesn't reference the env
        // / BRDF bindings — WGSL lets bind group layouts expose more
        // than a shader consumes.
        // Froxel clustering first — its presence decides whether the
        // lighting layout grows bindings 10-12 and which point-light
        // loop the scene shader is compiled with.
        let froxel =
            froxel::FroxelPass::supported(&device).then(|| froxel::FroxelPass::new(&device));

        let lighting_layout = lighting::create_lighting_layout(
            &device,
            froxel.is_some(),
            crate::virtual_shadows::virtual_shadows_requested(),
        );
        let lighting_uniforms = LightingUniforms::defaults();
        let lighting_buffer = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("lighting_buffer"),
            contents: bytemuck::bytes_of(&lighting_uniforms),
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        });

        // --- Sampler ---
        let sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("bloom_sampler"),
            address_mode_u: gpu::AddressMode::Repeat,
            address_mode_v: gpu::AddressMode::Repeat,
            address_mode_w: gpu::AddressMode::Repeat,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Linear,
            // 16x anisotropic filtering. Without this, surfaces viewed
            // at oblique angles (long streets of facades, floor
            // receding toward the horizon) pick an over-blurred mip to
            // avoid aliasing, producing a 'watercolor' look on distant
            // walls. Anisotropy samples along the actual footprint so
            // texture detail is preserved along the sharp axis. wgpu
            // clamps to the device max — Metal/Vulkan/DX12 all support
            // 16x; lower-end GLES hardware may clamp to 4x or 8x.
            anisotropy_clamp: 16,
            ..Default::default()
        });

        // --- Nearest-neighbor sampler (for pixel art) ---
        let nearest_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("bloom_nearest_sampler"),
            mag_filter: gpu::FilterMode::Nearest,
            min_filter: gpu::FilterMode::Nearest,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // Env IBL sampler — reused by both the sky pass and the scene
        // pipeline. Clamps V to avoid pole wrap artifacts; U repeats
        // because equirect wraps horizontally. Linear mipmap filter
        // so the scene shader's roughness-driven mip lookup
        // (textureSampleLevel with a fractional level) blends between
        // mip levels smoothly — that's what gives us the prefiltered-
        // specular split-sum approximation.
        let env_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("env_sampler"),
            address_mode_u: gpu::AddressMode::Repeat,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // 1×1 mid-gray default env so the lighting bind group is
        // valid before any HDR is loaded. Gray (not black) gives
        // roughly neutral IBL ambient so PBR geometry is visible.
        let env_default_data_u16: [u16; 4] = [
            half::f16::from_f32(0.5).to_bits(),
            half::f16::from_f32(0.5).to_bits(),
            half::f16::from_f32(0.5).to_bits(),
            half::f16::from_f32(1.0).to_bits(),
        ];
        let scene_env_default_texture = device.create_texture(&gpu::TextureDescriptor {
            label: Some("scene_env_default_texture"),
            size: gpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &scene_env_default_texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&env_default_data_u16),
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            gpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let scene_env_default_view =
            scene_env_default_texture.create_view(&gpu::TextureViewDescriptor::default());

        // --- BRDF LUT (split-sum integration) ---
        // 256x256 Rg16Float texture. f(NdotV, roughness) → (scale, bias)
        // such that final_specular = env_sample * (F0 * scale + bias).
        // Generated with importance-sampled GGX (Hammersley sequence)
        // matching Karis 2013 ('Real Shading in UE4'). 1024 samples
        // per cell × 65536 cells ≈ 67M ops — runs in well under a
        // second on a modern CPU.
        // generated by build.rs (brdf_lut.rs): Rg16Float texels, little-endian
        let brdf_lut_size = brdf_lut::BRDF_LUT_SIZE as u32;
        let brdf_lut_bytes: &[u8] = BRDF_LUT_BAKED;
        let brdf_lut_texture = device.create_texture(&gpu::TextureDescriptor {
            label: Some("brdf_lut"),
            size: gpu::Extent3d {
                width: brdf_lut_size,
                height: brdf_lut_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rg16Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &brdf_lut_texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            brdf_lut_bytes,
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(brdf_lut_size * 4), // 2 channels × 2 bytes
                rows_per_image: Some(brdf_lut_size),
            },
            gpu::Extent3d {
                width: brdf_lut_size,
                height: brdf_lut_size,
                depth_or_array_layers: 1,
            },
        );
        let brdf_lut_view = brdf_lut_texture.create_view(&gpu::TextureViewDescriptor::default());

        // BRDF LUT sampler: linear filter, clamp-to-edge. The LUT is
        // already pre-integrated at 256×256 — no mip filtering needed.
        let brdf_lut_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("brdf_lut_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // --- EN-005 Phase 1 — atmosphere LUTs (Hillaire 2020) ---
        // Two CPU-baked tables for the procedural sky: transmittance
        // (per-channel survival fraction along view rays through the
        // atmosphere) and multi-scattering (energy-conserving second-
        // and-higher-order scattering). Sizes are platform-tiered —
        // see atmosphere_lut.rs for the cfg constants. Phase 2 wires
        // these into the new sky pass; for now they only exist on the
        // Renderer struct so the bake pipeline is exercised in CI.
        let transmittance_pixels = build_transmittance_lut(TRANSMITTANCE_W, TRANSMITTANCE_H);
        let atmosphere_transmittance_texture = device.create_texture(&gpu::TextureDescriptor {
            label: Some("atmosphere_transmittance_lut"),
            size: gpu::Extent3d {
                width: TRANSMITTANCE_W,
                height: TRANSMITTANCE_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &atmosphere_transmittance_texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&transmittance_pixels),
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(TRANSMITTANCE_W * 8), // 4 channels × 2 bytes
                rows_per_image: Some(TRANSMITTANCE_H),
            },
            gpu::Extent3d {
                width: TRANSMITTANCE_W,
                height: TRANSMITTANCE_H,
                depth_or_array_layers: 1,
            },
        );
        let atmosphere_transmittance_view =
            atmosphere_transmittance_texture.create_view(&gpu::TextureViewDescriptor::default());

        let multi_scattering_pixels = build_multi_scattering_lut(
            &transmittance_pixels,
            TRANSMITTANCE_W,
            TRANSMITTANCE_H,
            MULTI_SCATTERING_SIZE,
        );
        let atmosphere_multi_scattering_texture = device.create_texture(&gpu::TextureDescriptor {
            label: Some("atmosphere_multi_scattering_lut"),
            size: gpu::Extent3d {
                width: MULTI_SCATTERING_SIZE,
                height: MULTI_SCATTERING_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &atmosphere_multi_scattering_texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&multi_scattering_pixels),
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(MULTI_SCATTERING_SIZE * 8),
                rows_per_image: Some(MULTI_SCATTERING_SIZE),
            },
            gpu::Extent3d {
                width: MULTI_SCATTERING_SIZE,
                height: MULTI_SCATTERING_SIZE,
                depth_or_array_layers: 1,
            },
        );
        let atmosphere_multi_scattering_view =
            atmosphere_multi_scattering_texture.create_view(&gpu::TextureViewDescriptor::default());

        // Linear, clamp-to-edge sampler shared between both LUTs —
        // same shape as the BRDF LUT sampler since both are pre-
        // integrated 2D tables with no mip levels.
        let atmosphere_lut_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("atmosphere_lut_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // Joint bind group layout (palettes + morph arena, `joint_pages.rs`),
        // ahead of the shadow map, whose skinned caster pipeline needs it.
        let joint_layout = joint_pages::create_joint_layout(&device);
        let morph = morph_pass::MorphPass::new(&device);

        // Shadow map needs to be created before the lighting bind
        // group since the bind group binds the shadow depth view.
        let shadow_map = crate::shadows::ShadowMap::new(&device, Vertex3D::desc(), &joint_layout);

        let lighting_bind_group = lighting::create_lighting_bind_group(
            &device,
            &lighting_layout,
            "lighting_bg",
            &lighting::LightingBindSources {
                lighting_buffer: &lighting_buffer,
                env_sampler: &env_sampler,
                brdf_lut_view: &brdf_lut_view,
                brdf_lut_sampler: &brdf_lut_sampler,
                shadow_map: &shadow_map,
                froxel: froxel.as_ref(),
            },
            &scene_env_default_view,
            &scene_env_default_view,
        );

        // --- Default 1x1 white texture ---
        let white_data = [255u8, 255, 255, 255];
        let white_texture = device.create_texture_with_data(
            &queue,
            &gpu::TextureDescriptor {
                label: Some("white_texture"),
                size: gpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::Rgba8Unorm,
                usage: gpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            gpu::util::TextureDataOrder::LayerMajor,
            &white_data,
        );
        let white_view = white_texture.create_view(&gpu::TextureViewDescriptor::default());
        let white_bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("white_texture_bg"),
            layout: &texture_bind_group_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&white_view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let mut texture_bind_groups = Vec::new();
        let mut textures = Vec::new();
        let mut texture_sizes = Vec::new();
        texture_bind_groups.push(white_bind_group);
        textures.push(white_texture);
        texture_sizes.push((1, 1));

        // --- Depth texture ---
        let (depth_texture, depth_view) =
            create_depth_texture(&device, surface_config.width, surface_config.height);
        let (overlay_depth_texture, overlay_depth_view) =
            create_depth_texture(&device, surface_config.width, surface_config.height);
        let (hdr_rt_texture, hdr_rt_view) =
            create_hdr_rt(&device, surface_config.width, surface_config.height);
        let mut skin_scattering = skin_scattering::SkinScattering::default();
        skin_scattering.resize(&device, surface_config.width, surface_config.height);
        let (material_rt_texture, material_rt_view) =
            create_material_rt(&device, surface_config.width, surface_config.height);
        let (albedo_rt_texture, albedo_rt_view) =
            create_albedo_rt(&device, surface_config.width, surface_config.height);
        let (composed_rt_texture, composed_rt_view) =
            create_composed_rt(&device, surface_config.width, surface_config.height);
        let (bloom_chain_textures, bloom_mip_views, bloom_full_view) = create_bloom_chain(
            &device,
            surface_config.width,
            surface_config.height,
            BLOOM_MIP_COUNT,
        );
        let (ssao_rt_texture, ssao_rt_view) =
            create_ssao_rt(&device, surface_config.width, surface_config.height);
        let (ssao_history_textures, ssao_history_views) =
            create_ssao_history_textures(&device, surface_config.width, surface_config.height);
        let (taa_textures, taa_views) =
            create_taa_textures(&device, surface_config.width, surface_config.height);
        let (taa_depth_history_textures, taa_depth_history_views) =
            create_taa_depth_history_textures(&device, surface_config.width, surface_config.height);
        let (ssr_rt_texture, ssr_rt_view) =
            create_ssr_rt(&device, surface_config.width, surface_config.height);
        let (ssr_history_textures, ssr_history_views) =
            create_ssr_history_textures(&device, surface_config.width, surface_config.height);
        let (ssgi_rt_textures, ssgi_rt_views) =
            create_ssgi_rt(&device, surface_config.width, surface_config.height);
        let (probe_grid_w, probe_grid_h) =
            probe_grid_dims(surface_config.width, surface_config.height);
        let (probe_trace_tex, probe_trace_view) =
            create_probe_trace_tex(&device, surface_config.width, surface_config.height);
        let (probe_history_textures, probe_history_views) =
            create_probe_history_textures(&device, surface_config.width, surface_config.height);
        let (_, probe_world_cache_offset, probe_world_cache_bytes, _) =
            probe_storage_buffer_layout(probe_grid_w * probe_grid_h, hw_rt_enabled);
        let probe_header_buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("probe_header_buffer"),
            size: probe_world_cache_offset + probe_world_cache_bytes,
            // COPY_SRC is capture/diagnostic-only.
            usage: gpu::BufferUsages::STORAGE
                | gpu::BufferUsages::COPY_DST
                | gpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let (dof_rt_texture, dof_rt_view) =
            create_dof_rt(&device, surface_config.width, surface_config.height);
        let (velocity_rt_texture, velocity_rt_view) =
            create_velocity_rt(&device, surface_config.width, surface_config.height);
        // Motion blur RT reuses the same HDR format as DoF.
        let (motion_blur_rt_texture, motion_blur_rt_view) =
            create_dof_rt(&device, surface_config.width, surface_config.height);
        // SSS RT — full-res HDR, same format as DoF/motion-blur.
        let (sss_rt_texture, sss_rt_view) =
            create_sss_rt(&device, surface_config.width, surface_config.height);
        let (exposure_textures, exposure_views) = create_exposure_textures(&device);

        // --- Persistent GPU buffers (reused across frames) ---
        let vb_3d_cap = 1024 * 1024; // 1MB ~= 10,900 Vertex3D
        let ib_3d_cap = 512 * 1024; // 512KB
        let vb_2d_cap = 256 * 1024; // 256KB
        let ib_2d_cap = 128 * 1024; // 128KB

        let persistent_vb_3d = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("persistent_vb_3d"),
            size: vb_3d_cap as u64,
            usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let persistent_ib_3d = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("persistent_ib_3d"),
            size: ib_3d_cap as u64,
            usage: gpu::BufferUsages::INDEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let persistent_vb_2d = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("persistent_vb_2d"),
            size: vb_2d_cap as u64,
            usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let persistent_ib_2d = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("persistent_ib_2d"),
            size: ib_2d_cap as u64,
            usage: gpu::BufferUsages::INDEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- 2D Pipeline ---
        let pipeline_layout_2d = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("pipeline_layout_2d"),
            bind_group_layouts: &[Some(&uniform_2d_layout), Some(&texture_bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline_2d = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("pipeline_2d"),
                layout: Some(&pipeline_layout_2d),
                vertex: gpu::VertexState {
                    module: &shader_2d,
                    entry_point: Some("vs_main"),
                    buffers: &[Vertex2D::desc()],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &shader_2d,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: output_format,
                        blend: Some(gpu::BlendState::ALPHA_BLENDING),
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
                // No depth-stencil — 2D never tests or writes depth, and
                // the pipeline runs in two different passes: one with a
                // depth attachment (composited into hdr_rt) and one
                // without (drawn on top of the tonemapped surface).
                // wgpu allows a depth-less pipeline in either pass; the
                // reverse — a depth-bound pipeline in a depth-less pass
                // — is a validation error.
                depth_stencil: None,
                multisample: gpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        // --- Joint matrix buffer for GPU skinning ---
        // (`joint_layout` is created earlier, above the shadow map, because the
        // skinned shadow pipeline needs it at construction time.)
        // 1024 joints × 64 bytes per mat4 = 65536 bytes.
        // Sized so multiple skinned models can coexist in one frame —
        // each updateModelAnimation stages its pose into a slice of
        // this buffer, and each skinned drawModel reads its assigned
        // slice via a per-vertex joint-index offset baked at submit
        // time. 65536 is the default wgpu max_uniform_buffer_binding_size.
        let joint_data = vec![0u8; 65536];
        let joint_buffer = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("joint_buffer"),
            contents: &joint_data,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        });
        // PT-7 — previous frame's palette, parallel offsets.
        let joint_prev_buffer = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("joint_prev_buffer"),
            contents: &joint_data,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        });
        let joint_bind_group = joint_pages::joint_bind_group(
            &device,
            &joint_layout,
            &joint_buffer,
            &joint_prev_buffer,
            morph.arena_view(),
        );
        // Initialize with identity matrices
        {
            let mut identity_data = vec![0u8; 65536];
            for i in 0..1024 {
                let offset = i * 64;
                // Identity matrix in column-major: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]
                let one = 1.0f32.to_le_bytes();
                identity_data[offset..offset + 4].copy_from_slice(&one); // [0][0]
                identity_data[offset + 20..offset + 24].copy_from_slice(&one); // [1][1]
                identity_data[offset + 40..offset + 44].copy_from_slice(&one); // [2][2]
                identity_data[offset + 60..offset + 64].copy_from_slice(&one); // [3][3]
            }
            queue.write_buffer(&joint_buffer, 0, &identity_data);
            queue.write_buffer(&joint_prev_buffer, 0, &identity_data);
        }

        // --- 3D Pipeline ---
        let pipeline_layout_3d = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("pipeline_layout_3d"),
            bind_group_layouts: &[
                Some(&uniform_3d_layout),
                Some(&lighting_layout),
                Some(&texture_bind_group_layout),
                Some(&joint_layout),
            ],
            immediate_size: 0,
        });

        let pipeline_3d = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("pipeline_3d"),
                layout: Some(&pipeline_layout_3d),
                vertex: gpu::VertexState {
                    module: &shader_3d,
                    entry_point: Some("vs_main_3d"),
                    buffers: &[Vertex3D::desc()],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &shader_3d,
                    entry_point: Some("fs_main_3d"),
                    // SH-055 — `lean_mrt` (Android): material/albedo -> None, mirroring
                    // material_pipeline.rs's opaque_targets. Every pipeline drawn
                    // inside main_hdr_pass must agree index-for-index on which
                    // targets are Some/None (wgpu-core's RenderPassContext
                    // compatibility check), so this pipeline, scene_pipeline, and
                    // scene_pipeline_prepassed all mirror the same layout.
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
                    targets: &skin_scattering::main_targets(
                        &[
                            Some(gpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: Some(gpu::BlendState::ALPHA_BLENDING),
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: MATERIAL_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: VELOCITY_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: gpu::TextureFormat::Rgba8Unorm,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                        ],
                        false,
                    ),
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

        // --- Pooled model uniform buffer (cached model draws) ---
        // 1024 slots × 256 B = 256 KB; grows by doubling if a scene
        // submits more cached draws than that.
        let model_uniform_count = 1024;
        let model_uniform_pool = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("model_uniform_pool"),
            size: (model_uniform_count * MODEL_UNIFORM_STRIDE) as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let model_uniform_bind_groups: Vec<gpu::BindGroup> = (0..model_uniform_count)
            .map(|slot| {
                Self::model_uniform_bg_for_slot(
                    &device,
                    &uniform_3d_layout,
                    &model_uniform_pool,
                    slot,
                )
            })
            .collect();

        // (shadow_map already created above before lighting bind group.)

        // Sky / equirectangular HDR environment background.
        // Compiled at startup so the pipeline is ready when the user
        // first calls bloom_set_env_map(); the texture itself is set
        // lazily on first env load.
        let sky_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("sky_shader"),
            source: gpu::ShaderSource::Wgsl(SKY_SHADER_WGSL.into()),
        });
        let sky_uniform_buffer = device.create_frame_buffer::<SkyUniforms>("sky_uniform_buffer");
        let sky_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("sky_sampler"),
            address_mode_u: gpu::AddressMode::Repeat,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let sky_bind_group_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("sky_bgl"),
                entries: &[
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
                ],
            });
        let sky_pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("sky_pl"),
            bind_group_layouts: &[Some(&sky_bind_group_layout)],
            immediate_size: 0,
        });
        let sky_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("sky_pipeline"),
                layout: Some(&sky_pipeline_layout),
                vertex: gpu::VertexState {
                    module: &sky_shader,
                    entry_point: Some("sky_vs"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &sky_shader,
                    entry_point: Some("sky_fs"),
                    // SH-055 — `lean_mrt` (Android): see pipeline_3d's comment above.
                    #[cfg(lean_mrt)]
                    targets: &[
                        Some(gpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: None,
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
                    targets: &skin_scattering::main_targets(
                        &[
                            Some(gpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: MATERIAL_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: VELOCITY_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: gpu::TextureFormat::Rgba8Unorm,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                        ],
                        false,
                    ),
                    compilation_options: Default::default(),
                }),
                primitive: gpu::PrimitiveState {
                    topology: gpu::PrimitiveTopology::TriangleList,
                    front_face: gpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                // Depth: write z=1.0 (far plane). Use Always so the sky
                // pass never gets occluded by stale depth from a previous
                // frame; the 3D opaque pass will overwrite where it draws.
                depth_stencil: Some(gpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    // EN-044 — the sky must NOT write depth. It is drawn first, with
                    // `Always`, so it used to stamp depth = 1.0 across the whole screen.
                    // That was harmless while the buffer had just been cleared to 1.0
                    // anyway — and instantly destructive once a depth PREPASS started
                    // writing real geometry depth before it. The sky wiped the lot, the
                    // main pass's Equal test then failed everywhere, and the entire
                    // forest and player vanished. It never needed the write: where no
                    // geometry is drawn the depth is already 1.0.
                    depth_write_enabled: Some(false),
                    depth_compare: Some(gpu::CompareFunction::Always),
                    stencil: gpu::StencilState::default(),
                    bias: gpu::DepthBiasState::default(),
                }),
                multisample: gpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        // ============================================================
        // EN-005 Phase 2 — procedural sky pipeline + sky-view LUT
        // compute pipeline. Both built unconditionally at init so
        // toggling `set_procedural_sky(true)` later doesn't pay any
        // shader-compile cost. Memory cost is small: ~150 KB for the
        // sky-view LUT at desktop sizes, ~3 KB compiled shader.
        // ============================================================

        // Sky-view LUT storage texture — receives the output of the
        // compute shader on every sun move. We allocate it before the
        // compute pipeline so the bind group can hold a view directly.
        let sky_view_lut_texture = device.create_texture(&gpu::TextureDescriptor {
            label: Some("sky_view_lut"),
            size: gpu::Extent3d {
                width: SKY_VIEW_W,
                height: SKY_VIEW_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::STORAGE_BINDING | gpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let sky_view_lut_view =
            sky_view_lut_texture.create_view(&gpu::TextureViewDescriptor::default());

        // Sky-view LUT compute pipeline.
        let sky_view_compute_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("sky_view_compute_shader"),
            source: gpu::ShaderSource::Wgsl(SKY_VIEW_LUT_SHADER_WGSL.into()),
        });
        let sky_view_compute_bgl =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("sky_view_compute_bgl"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: gpu::TextureFormat::Rgba16Float,
                            view_dimension: gpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let sky_view_compute_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("sky_view_compute_pl"),
                bind_group_layouts: &[Some(&sky_view_compute_bgl)],
                immediate_size: 0,
            });
        let sky_view_compute_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("sky_view_compute_pipeline"),
                layout: Some(&sky_view_compute_pl_layout),
                module: &sky_view_compute_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let sky_view_uniform_buffer =
            device.create_frame_buffer::<SkyViewParams>("sky_view_uniform_buffer");
        let sky_view_compute_bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("sky_view_compute_bg"),
            layout: &sky_view_compute_bgl,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: sky_view_uniform_buffer.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::TextureView(&atmosphere_transmittance_view),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::TextureView(&atmosphere_multi_scattering_view),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: gpu::BindingResource::Sampler(&atmosphere_lut_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 4,
                    resource: gpu::BindingResource::TextureView(&sky_view_lut_view),
                },
            ],
        });

        // Procedural sky render pipeline (mirror of `sky_pipeline` shape).
        let procedural_sky_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("procedural_sky_shader"),
            source: gpu::ShaderSource::Wgsl(PROCEDURAL_SKY_SHADER_WGSL.into()),
        });
        let procedural_sun_uniform_buffer =
            device.create_frame_buffer::<SunUniforms>("procedural_sun_uniform_buffer");
        let procedural_sky_bgl = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("procedural_sky_bgl"),
            entries: &[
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
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let procedural_sky_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("procedural_sky_pl"),
                bind_group_layouts: &[Some(&procedural_sky_bgl)],
                immediate_size: 0,
            });
        let procedural_sky_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("procedural_sky_pipeline"),
                layout: Some(&procedural_sky_pl_layout),
                vertex: gpu::VertexState {
                    module: &procedural_sky_shader,
                    entry_point: Some("sky_vs"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &procedural_sky_shader,
                    entry_point: Some("sky_fs"),
                    // SH-055 — `lean_mrt` (Android): see pipeline_3d's comment above.
                    #[cfg(lean_mrt)]
                    targets: &[
                        Some(gpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: None,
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
                    targets: &skin_scattering::main_targets(
                        &[
                            Some(gpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: MATERIAL_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: VELOCITY_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: gpu::TextureFormat::Rgba8Unorm,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                        ],
                        false,
                    ),
                    compilation_options: Default::default(),
                }),
                primitive: gpu::PrimitiveState {
                    topology: gpu::PrimitiveTopology::TriangleList,
                    front_face: gpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(gpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    // EN-044 — the sky must NOT write depth. It is drawn first, with
                    // `Always`, so it used to stamp depth = 1.0 across the whole screen.
                    // That was harmless while the buffer had just been cleared to 1.0
                    // anyway — and instantly destructive once a depth PREPASS started
                    // writing real geometry depth before it. The sky wiped the lot, the
                    // main pass's Equal test then failed everywhere, and the entire
                    // forest and player vanished. It never needed the write: where no
                    // geometry is drawn the depth is already 1.0.
                    depth_write_enabled: Some(false),
                    depth_compare: Some(gpu::CompareFunction::Always),
                    stencil: gpu::StencilState::default(),
                    bias: gpu::DepthBiasState::default(),
                }),
                multisample: gpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let procedural_sky_bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("procedural_sky_bg"),
            layout: &procedural_sky_bgl,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: sky_uniform_buffer.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::TextureView(&sky_view_lut_view),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::Sampler(&atmosphere_lut_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: procedural_sun_uniform_buffer.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 4,
                    resource: gpu::BindingResource::TextureView(&atmosphere_transmittance_view),
                },
            ],
        });

        // ============================================================
        // EN-005 Phase 3 — procedural IBL. Allocate the destination
        // textures + the sky-view → equirect re-projection pipeline.
        // The textures are dimensionally fixed across platforms (IBL
        // is low-frequency; 256×128 + 128×64 is plenty), but the
        // re-render cost is gated by the sky-view dirty flag, so
        // static suns pay this exactly once.
        // ============================================================

        const PROC_IBL_W: u32 = 256;
        const PROC_IBL_H: u32 = 128;
        const PROC_IBL_DIFFUSE_W: u32 = 128;
        const PROC_IBL_DIFFUSE_H: u32 = 64;
        let proc_ibl_mip_count = (PROC_IBL_W.max(PROC_IBL_H) as f32).log2().floor() as u32 + 1;

        let procedural_sky_equirect_texture = device.create_texture(&gpu::TextureDescriptor {
            label: Some("procedural_sky_equirect"),
            size: gpu::Extent3d {
                width: PROC_IBL_W,
                height: PROC_IBL_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: proc_ibl_mip_count,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let procedural_sky_equirect_full_view =
            procedural_sky_equirect_texture.create_view(&gpu::TextureViewDescriptor::default());
        let procedural_sky_equirect_mip0_view =
            procedural_sky_equirect_texture.create_view(&gpu::TextureViewDescriptor {
                label: Some("procedural_sky_equirect_mip0"),
                base_mip_level: 0,
                mip_level_count: Some(1),
                ..Default::default()
            });

        let procedural_env_diffuse_texture = device.create_texture(&gpu::TextureDescriptor {
            label: Some("procedural_env_diffuse"),
            size: gpu::Extent3d {
                width: PROC_IBL_DIFFUSE_W,
                height: PROC_IBL_DIFFUSE_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let procedural_env_diffuse_view =
            procedural_env_diffuse_texture.create_view(&gpu::TextureViewDescriptor::default());

        // Equirect re-projection pipeline (sky-view LUT → equirect).
        let procedural_ibl_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("procedural_ibl_shader"),
            source: gpu::ShaderSource::Wgsl(EQUIRECT_FROM_SKY_VIEW_SHADER_WGSL.into()),
        });
        let procedural_ibl_uniform_buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("procedural_ibl_uniform_buffer"),
            size: 16, // BakeParams = vec4<f32> dims
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let procedural_ibl_bgl = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("procedural_ibl_bgl"),
            entries: &[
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
            ],
        });
        let procedural_ibl_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("procedural_ibl_pl"),
                bind_group_layouts: &[Some(&procedural_ibl_bgl)],
                immediate_size: 0,
            });
        let procedural_ibl_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("procedural_ibl_pipeline"),
                layout: Some(&procedural_ibl_pl_layout),
                vertex: gpu::VertexState {
                    module: &procedural_ibl_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &procedural_ibl_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: gpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: gpu::PrimitiveState {
                    topology: gpu::PrimitiveTopology::TriangleList,
                    front_face: gpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: gpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let procedural_ibl_bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("procedural_ibl_bg"),
            layout: &procedural_ibl_bgl,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: procedural_ibl_uniform_buffer.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::TextureView(&sky_view_lut_view),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::Sampler(&atmosphere_lut_sampler),
                },
            ],
        });

        // The GGX prefilter source bind group — see the
        // `procedural_prefilter_bind_group = ...` definition below
        // (after the prefilter pipeline + layout are created). We
        // can't build it here because `prefilter_layout` and
        // `prefilter_uniform_buffer` haven't been declared yet.

        // ============================================================
        // Scene pipeline (retained scene-graph draws with normal maps)
        // ============================================================
        // Clustered devices get the froxel point-light loop spliced in
        // place of the plain reference loop (same shading math — the
        // many_point_lights golden enforces equivalence).
        // SH-055 — pick the plain UBO point-light loop over the froxel
        // clustered path when the `mobile_lights` cfg is on (Android; see
        // build.rs for the measured rationale) OR when `BLOOM_SKIP=froxel_shader`
        // forces it for A/B on any device. `BLOOM_SKIP=clustered_on` overrides
        // the mobile default back to the froxel path to reproduce the slow
        // baseline. The clustered bind-group layout keeps its extra entries
        // either way — a layout may carry bindings the shader doesn't use.
        // SH-055 diag — "ibl" in BLOOM_SKIP swaps the split-sum IBL chain
        // (equirect env samples, BRDF LUT, multi-scatter math) for a flat
        // ambient, to measure its per-fragment cost. Markers in core.rs.
        let scene_shader_source = specialized_scene_shader_source_from(
            mobile_shading::scene_shader(SCENE_SHADER),
            froxel.is_some(),
            shadow_map.virtual_map.requested(),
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
        let scene_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("scene_shader"),
            source: gpu::ShaderSource::Wgsl(scene_shader_source),
        });
        let scene_shader_prepassed = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("scene_shader_prepassed"),
            source: gpu::ShaderSource::Wgsl(scene_shader_prepassed_source.into()),
        });
        // Scene material layout:
        //   0: base_color texture      4: metallic_roughness texture
        //   1: base_color sampler      5: metallic_roughness sampler
        //   2: normal     texture      6: emissive             texture
        //   3: normal     sampler      7: emissive             sampler
        //   8: material factors uniform (metallic/roughness/emissive)
        //   9: occlusion  texture     10: occlusion           sampler
        let tex_entry = |b| gpu::BindGroupLayoutEntry {
            binding: b,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Float { filterable: true },
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let samp_entry = |b| gpu::BindGroupLayoutEntry {
            binding: b,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
            count: None,
        };
        let scene_material_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("scene_material_layout"),
                entries: &[
                    tex_entry(0),
                    samp_entry(1),
                    tex_entry(2),
                    samp_entry(3),
                    tex_entry(4),
                    samp_entry(5),
                    tex_entry(6),
                    samp_entry(7),
                    gpu::BindGroupLayoutEntry {
                        binding: 8,
                        // VERTEX_FRAGMENT: the vertex stage reads metal_rough.w
                        // (alpha-cutoff) to gate foliage wind sway; fragment reads
                        // the full MaterialFactors.
                        visibility: gpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    tex_entry(9),
                    samp_entry(10),
                ],
            });
        // Env IBL binding is folded into the lighting bind group
        // above (bindings 1 and 2 of group 1). That keeps the scene
        // pipeline under the default max_bind_groups = 4 limit, so we
        // don't need a separate env group here.

        // --- GGX prefilter pipeline (run on env load) ---
        let prefilter_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("prefilter_shader"),
            source: gpu::ShaderSource::Wgsl(PREFILTER_SHADER_WGSL.into()),
        });
        let prefilter_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("prefilter_layout"),
            entries: &[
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
            ],
        });
        let prefilter_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("prefilter_pipeline_layout"),
            bind_group_layouts: &[Some(&prefilter_layout)],
            immediate_size: 0,
        });
        let prefilter_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("prefilter_pipeline"),
                layout: Some(&prefilter_pl_layout),
                vertex: gpu::VertexState {
                    module: &prefilter_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &prefilter_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: gpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            },
        );
        let prefilter_uniform_buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("prefilter_uniform_buffer"),
            size: std::mem::size_of::<PrefilterUniforms>() as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Diffuse irradiance prefilter pipeline — same vertex stage,
        // cosine-weighted convolution in the fragment stage. Reused
        // bind group layout (so we don't need to rebuild bind groups
        // when switching pipelines mid-encoder).
        let prefilter_diffuse_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("prefilter_diffuse_pipeline"),
                layout: Some(&prefilter_pl_layout),
                vertex: gpu::VertexState {
                    module: &prefilter_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &prefilter_shader,
                    entry_point: Some("fs_diffuse"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: gpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            },
        );

        // EN-005 Phase 3 — bind group for the GGX prefilter when
        // re-baking procedural IBL. Sources from the mip-0 view of
        // the procedural sky equirect (re-rendered each sun-move).
        // Same shape as the temporary panorama-path bind group built
        // inside `load_env_from_hdr`, but persistent so we don't
        // re-allocate on every sun move.
        let procedural_prefilter_bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("procedural_prefilter_src_bg"),
            layout: &prefilter_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: prefilter_uniform_buffer.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::TextureView(&procedural_sky_equirect_mip0_view),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::Sampler(&env_sampler),
                },
            ],
        });

        // ============================================================
        // EN-005 V2 — aerial-perspective 3D LUT. Compute pipeline +
        // 3D storage texture. Re-baked each frame from
        // `dispatch_aerial_perspective_lut` when procedural sky is on.
        // ============================================================
        let aerial_perspective_texture = device.create_texture(&gpu::TextureDescriptor {
            label: Some("aerial_perspective_lut"),
            size: gpu::Extent3d {
                width: AERIAL_W,
                height: AERIAL_H,
                depth_or_array_layers: AERIAL_D,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D3,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::STORAGE_BINDING | gpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let aerial_perspective_view =
            aerial_perspective_texture.create_view(&gpu::TextureViewDescriptor {
                label: Some("aerial_perspective_view"),
                dimension: Some(gpu::TextureViewDimension::D3),
                ..Default::default()
            });
        let aerial_perspective_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("aerial_perspective_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let aerial_perspective_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("aerial_perspective_shader"),
            source: gpu::ShaderSource::Wgsl(AERIAL_PERSPECTIVE_SHADER_WGSL.into()),
        });
        let aerial_perspective_uniform_buffer =
            device.create_frame_buffer::<AerialParams>("aerial_perspective_uniform_buffer");
        let aerial_perspective_bgl =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("aerial_perspective_bgl"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: gpu::TextureFormat::Rgba16Float,
                            view_dimension: gpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                ],
            });
        let aerial_perspective_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("aerial_perspective_pl"),
                bind_group_layouts: &[Some(&aerial_perspective_bgl)],
                immediate_size: 0,
            });
        let aerial_perspective_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("aerial_perspective_pipeline"),
                layout: Some(&aerial_perspective_pl_layout),
                module: &aerial_perspective_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let aerial_perspective_bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("aerial_perspective_bg"),
            layout: &aerial_perspective_bgl,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: aerial_perspective_uniform_buffer.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::TextureView(&atmosphere_transmittance_view),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::TextureView(&atmosphere_multi_scattering_view),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: gpu::BindingResource::Sampler(&atmosphere_lut_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 4,
                    resource: gpu::BindingResource::TextureView(&aerial_perspective_view),
                },
            ],
        });

        let scene_pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("scene_pipeline_layout"),
            bind_group_layouts: &[
                Some(&uniform_3d_layout),
                Some(&lighting_layout),
                Some(&scene_material_layout),
                Some(&joint_layout),
            ],
            immediate_size: 0,
        });
        let (scene_pipeline, scene_pipeline_full) = surface_profile::variants(
            &device,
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
                    targets: &skin_scattering::main_targets(
                        &[
                            Some(gpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: Some(gpu::BlendState::ALPHA_BLENDING),
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: MATERIAL_FORMAT,
                                // Replace blend so the material slot reflects
                                // the topmost-fragment material, not blended.
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: VELOCITY_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: gpu::TextureFormat::Rgba8Unorm,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                        ],
                        false,
                    ),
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
            MeshPipelines::lazy,
        );

        let create_scene_transparent_pipeline =
            |label: &'static str, cull_mode: Option<gpu::Face>| {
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
                    MeshPipelines::lazy,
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
        let create_scene_pipeline_prepassed =
            |label: &'static str, cull_mode: Option<gpu::Face>| {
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
                            targets: &skin_scattering::main_targets(
                                &[
                                    Some(gpu::ColorTargetState {
                                        format: HDR_FORMAT,
                                        blend: Some(gpu::BlendState::ALPHA_BLENDING),
                                        write_mask: gpu::ColorWrites::ALL,
                                    }),
                                    Some(gpu::ColorTargetState {
                                        format: MATERIAL_FORMAT,
                                        // Replace blend so the material slot reflects
                                        // the topmost-fragment material, not blended.
                                        blend: None,
                                        write_mask: gpu::ColorWrites::ALL,
                                    }),
                                    Some(gpu::ColorTargetState {
                                        format: VELOCITY_FORMAT,
                                        blend: None,
                                        write_mask: gpu::ColorWrites::ALL,
                                    }),
                                    Some(gpu::ColorTargetState {
                                        format: gpu::TextureFormat::Rgba8Unorm,
                                        blend: None,
                                        write_mask: gpu::ColorWrites::ALL,
                                    }),
                                ],
                                false,
                            ),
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
                    MeshPipelines::lazy,
                )
            };
        let (scene_pipeline_prepassed, scene_pipeline_prepassed_full) =
            create_scene_pipeline_prepassed("scene_pipeline_prepassed", None);
        let scene_node_pipeline_prepassed =
            create_scene_pipeline_prepassed("scene_node_pipeline_prepassed", Some(gpu::Face::Back))
                .1;

        // Default flat-normal 1×1 texture for meshes that have tangents
        // but no normal map. RGB encodes tangent-space (0, 0, 1), while
        // alpha is zero because the LEADR/Toksvig path interprets it as
        // directional variance:
        //   RGBA = (0.5, 0.5, 1.0, 0.0) * 255 = (128, 128, 255, 0)
        // After the shader's `sampled * 2 - 1` decode, this gives the
        // unperturbed geometric normal.
        let default_normal_tex = device.create_texture_with_data(
            &queue,
            &gpu::TextureDescriptor {
                label: Some("default_normal_texture"),
                size: gpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::Rgba8Unorm,
                usage: gpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            gpu::util::TextureDataOrder::LayerMajor,
            &DEFAULT_FLAT_NORMAL_RGBA,
        );
        let default_normal_view =
            default_normal_tex.create_view(&gpu::TextureViewDescriptor::default());
        // Keep the texture owned via a dedicated field — NOT pushed
        // into `textures`, because that would offset the indices
        // returned by `register_texture` (callers store those as
        // material.texture_idx etc.) by one. A prior version did push
        // here and caused all base-color lookups to silently hit this
        // flat-blue normal map instead.

        // --- Composite-tonemap pipeline ---
        // Single fullscreen draw that samples the HDR RT and writes
        // ACES-tonemapped linear RGB into the sRGB surface.
        let composite_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("composite_shader"),
            source: gpu::ShaderSource::Wgsl(COMPOSITE_SHADER_WGSL.into()),
        });
        let tonemap_lut = tonemap_lut::TonemapLut::new(&device, &queue);
        let color_grade = color_grade::ColorGrade::identity(&device, &queue);
        let composite_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("composite_layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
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
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                // The colour grade table (color_grade.rs).
                gpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let composite_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("composite_pl_layout"),
            bind_group_layouts: &[Some(&composite_layout)],
            immediate_size: 0,
        });
        let (composite_pipeline, composite_pipeline_full) = surface_profile::variants(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("composite_pipeline"),
                layout: Some(&composite_pl_layout),
                vertex: gpu::VertexState {
                    module: &composite_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &composite_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: output_format,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            },
            LazyRenderPipeline::new,
        );
        let composite_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("composite_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let composite_uniform_buffer =
            device.create_frame_buffer::<CompositeParams>("composite_uniform_buffer");

        // --- Bloom mip-chain pipelines ---
        let bloom_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("bloom_shader"),
            source: gpu::ShaderSource::Wgsl(BLOOM_SHADER_WGSL.into()),
        });
        let bloom_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("bloom_layout"),
            entries: &[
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
            ],
        });
        let bloom_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("bloom_pl_layout"),
            bind_group_layouts: &[Some(&bloom_layout)],
            immediate_size: 0,
        });
        // Bloom params use one persistent uniform buffer per pass
        // (postfx_chain.rs). A single shared buffer written once per pass
        // would alias to the last write at submit.

        let make_bloom_pipeline =
            |entry: &str, blend: Option<gpu::BlendState>| -> LazyRenderPipeline {
                LazyRenderPipeline::new(
                    &device,
                    &gpu::RenderPipelineDescriptor {
                        label: Some("bloom_pipeline"),
                        layout: Some(&bloom_pl_layout),
                        vertex: gpu::VertexState {
                            module: &bloom_shader,
                            entry_point: Some("vs_main"),
                            buffers: &[],
                            compilation_options: Default::default(),
                        },
                        fragment: Some(gpu::FragmentState {
                            module: &bloom_shader,
                            entry_point: Some(entry),
                            targets: &[Some(gpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend,
                                write_mask: gpu::ColorWrites::ALL,
                            })],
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
                    },
                )
            };
        let bloom_pipeline_threshold_downsample =
            make_bloom_pipeline("fs_threshold_downsample", None);
        let bloom_pipeline_downsample = make_bloom_pipeline("fs_downsample", None);
        // Upsample blends additively into the destination mip so each
        // pass progressively builds up the final bloom.
        let upsample_blend = gpu::BlendState {
            color: gpu::BlendComponent {
                src_factor: gpu::BlendFactor::One,
                dst_factor: gpu::BlendFactor::One,
                operation: gpu::BlendOperation::Add,
            },
            alpha: gpu::BlendComponent::REPLACE,
        };
        let bloom_pipeline_upsample = make_bloom_pipeline("fs_upsample", Some(upsample_blend));

        // --- Hi-Z pyramid (linearize + downsample) pipelines ---
        let hiz_linearize_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("hiz_linearize_shader"),
            source: gpu::ShaderSource::Wgsl(HIZ_LINEARIZE_SHADER_WGSL.into()),
        });
        let hiz_linearize_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("hiz_linearize_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Depth,
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::NonFiltering),
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: HIZ_FORMAT,
                            view_dimension: gpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let hiz_linearize_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("hiz_linearize_pl_layout"),
                bind_group_layouts: &[Some(&hiz_linearize_layout)],
                immediate_size: 0,
            });
        let hiz_linearize_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("hiz_linearize_pipeline"),
                layout: Some(&hiz_linearize_pl_layout),
                module: &hiz_linearize_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let hiz_linearize_uniform_buffer =
            device.create_frame_buffer::<HizLinearizeParams>("hiz_linearize_uniform_buffer");
        let hiz_downsample_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("hiz_downsample_shader"),
            source: gpu::ShaderSource::Wgsl(HIZ_DOWNSAMPLE_SHADER_WGSL.into()),
        });
        let hiz_downsample_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("hiz_downsample_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: false },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: HIZ_FORMAT,
                            view_dimension: gpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let hiz_downsample_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("hiz_downsample_pl_layout"),
                bind_group_layouts: &[Some(&hiz_downsample_layout)],
                immediate_size: 0,
            });
        let hiz_downsample_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("hiz_downsample_pipeline"),
                layout: Some(&hiz_downsample_pl_layout),
                module: &hiz_downsample_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let hiz_downsample_uniform_buffers: Vec<_> = (0..HIZ_MIP_COUNT - 1)
            .map(|_| {
                device.create_frame_buffer::<HizDownsampleParams>("hiz_downsample_uniform_buffer")
            })
            .collect();
        let hiz_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("hiz_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Nearest,
            min_filter: gpu::FilterMode::Nearest,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let occlusion = OcclusionCuller::new(&device);
        let (hiz_textures, hiz_views) =
            create_linear_depth_hiz_chain(&device, surface_config.width, surface_config.height);

        // --- SSAO (compute GTAO) pipeline ---
        let ssao_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("ssao_shader"),
            source: gpu::ShaderSource::Wgsl(SSAO_SHADER_WGSL.into()),
        });
        let ssao_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("ssao_layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::StorageTexture {
                        access: gpu::StorageTextureAccess::WriteOnly,
                        format: SSAO_FORMAT,
                        view_dimension: gpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // velocity_tex
                gpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // history_in (ping-pong read)
                gpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // filt_samp (history bilinear reprojection)
                gpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // history_out (ping-pong write)
                gpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::StorageTexture {
                        access: gpu::StorageTextureAccess::WriteOnly,
                        format: SSAO_FORMAT,
                        view_dimension: gpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let ssao_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("ssao_pl_layout"),
            bind_group_layouts: &[Some(&ssao_layout)],
            immediate_size: 0,
        });
        let ssao_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("ssao_pipeline"),
                layout: Some(&ssao_pl_layout),
                module: &ssao_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let ssao_uniform_buffer = device.create_frame_buffer::<SsaoParams>("ssao_uniform_buffer");
        // Non-filtering sampler for the depth texture (Depth32Float
        // with non-comparison sampler is a NonFiltering combination).
        let ssao_depth_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("ssao_depth_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Nearest,
            min_filter: gpu::FilterMode::Nearest,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // --- SSAO bilateral blur pipeline ---
        let ssao_blur_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("ssao_blur_shader"),
            source: gpu::ShaderSource::Wgsl(SSAO_BLUR_SHADER_WGSL.into()),
        });
        let ssao_blur_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("ssao_blur_layout"),
            entries: &[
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
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });
        let ssao_blur_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("ssao_blur_pl_layout"),
            bind_group_layouts: &[Some(&ssao_blur_layout)],
            immediate_size: 0,
        });
        let ssao_blur_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("ssao_blur_pipeline"),
                layout: Some(&ssao_blur_pl_layout),
                vertex: gpu::VertexState {
                    module: &ssao_blur_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &ssao_blur_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: SSAO_FORMAT,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            },
        );
        let ssao_blur_uniform_buffer =
            device.create_frame_buffer::<SsaoBlurParams>("ssao_blur_uniform_buffer");
        let (ssao_blur_rt_texture, ssao_blur_rt_view) =
            create_ssao_blur_rt(&device, surface_config.width, surface_config.height);

        // --- TAA pipeline ---
        let taa_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("taa_shader"),
            source: gpu::ShaderSource::Wgsl(TAA_SHADER_WGSL.into()),
        });
        let taa_layout =
            temporal_reactive::create_taa_bind_group_layout(&device, "taa_layout", false);
        let taa_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("taa_pl_layout"),
            bind_group_layouts: &[Some(&taa_layout)],
            immediate_size: 0,
        });
        let create_taa_pipeline = |label: &'static str, entry: &'static str| {
            LazyRenderPipeline::new(
                &device,
                &gpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&taa_pl_layout),
                    vertex: gpu::VertexState {
                        module: &taa_shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(gpu::FragmentState {
                        module: &taa_shader,
                        entry_point: Some(entry),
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
                },
            )
        };
        let taa_pipeline = create_taa_pipeline("taa_pipeline", "fs_main");
        let taa_pipeline_fast = create_taa_pipeline("taa_pipeline_fast", "fs_main_fast");
        let taa_uniform_buffer = device.create_frame_buffer::<TaaParams>("taa_uniform_buffer");

        // --- Upscale pipeline (render-res composed_rt → full-surface
        // upscale_rt). Engages when render_scale < 1.0 && !taa_enabled.
        // 3-binding layout: uniform(mode) + input tex + filtering sampler.
        let upscale_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("upscale_shader"),
            source: gpu::ShaderSource::Wgsl(UPSCALE_SHADER_WGSL.into()),
        });
        let upscale_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("upscale_layout"),
            entries: &[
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
            ],
        });
        let upscale_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("upscale_pl_layout"),
            bind_group_layouts: &[Some(&upscale_layout)],
            immediate_size: 0,
        });
        let upscale_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("upscale_pipeline"),
                layout: Some(&upscale_pl_layout),
                vertex: gpu::VertexState {
                    module: &upscale_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &upscale_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            },
        );
        let upscale_uniform_buffer =
            device.create_frame_buffer::<UpscaleParams>("upscale_uniform_buffer");
        let (upscale_rt_texture, upscale_rt_view) =
            create_dof_rt(&device, surface_config.width, surface_config.height);

        // --- RCAS sharpen pipeline. Same 3-binding layout as upscale
        // (uniform + input tex + sampler), same HDR output format —
        // runs at full surface res sampling whatever texture composite
        // would otherwise read. Gated on cas_strength > 0 at frame time.
        let cas_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("cas_shader"),
            source: gpu::ShaderSource::Wgsl(RCAS_SHADER_WGSL.into()),
        });
        let cas_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("cas_layout"),
            entries: &[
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
            ],
        });
        let cas_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("cas_pl_layout"),
            bind_group_layouts: &[Some(&cas_layout)],
            immediate_size: 0,
        });
        let cas_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("cas_pipeline"),
                layout: Some(&cas_pl_layout),
                vertex: gpu::VertexState {
                    module: &cas_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &cas_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            },
        );
        let cas_uniform_buffer = device.create_frame_buffer::<RcasParams>("cas_uniform_buffer");
        let (cas_rt_texture, cas_rt_view) =
            create_dof_rt(&device, surface_config.width, surface_config.height);

        // --- SSR pipeline ---
        let ssr_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("ssr_shader"),
            source: gpu::ShaderSource::Wgsl(SSR_SHADER_WGSL.into()),
        });
        let ssr_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("ssr_layout"),
            entries: &[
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
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::NonFiltering),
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
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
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
                // EN-021 — env panorama for the miss fallback.
                gpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let ssr_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("ssr_pl_layout"),
            bind_group_layouts: &[Some(&ssr_layout)],
            immediate_size: 0,
        });
        let ssr_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("ssr_pipeline"),
                layout: Some(&ssr_pl_layout),
                vertex: gpu::VertexState {
                    module: &ssr_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &ssr_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            },
        );
        let ssr_uniform_buffer = device.create_frame_buffer::<SsrParams>("ssr_uniform_buffer");

        // --- SSR temporal denoiser pipeline ---
        let ssr_temporal_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("ssr_temporal_shader"),
            source: gpu::ShaderSource::Wgsl(SSR_TEMPORAL_SHADER_WGSL.into()),
        });
        let ssr_temporal_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("ssr_temporal_layout"),
                entries: &[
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
                    // binding 1: current noisy SSR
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
                    // binding 3: history SSR (previous frame accumulated)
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
                    // binding 5: velocity buffer (motion vectors)
                    gpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // binding 7: current scene depth for exact geometric
                    // validation of reprojected SSR history.
                    gpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Depth,
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let ssr_temporal_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("ssr_temporal_pl_layout"),
                bind_group_layouts: &[Some(&ssr_temporal_layout)],
                immediate_size: 0,
            });
        let ssr_temporal_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("ssr_temporal_pipeline"),
                layout: Some(&ssr_temporal_pl_layout),
                vertex: gpu::VertexState {
                    module: &ssr_temporal_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &ssr_temporal_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            },
        );
        let ssr_temporal_uniform_buffer =
            device.create_frame_buffer::<SsrTemporalParams>("ssr_temporal_uniform_buffer");

        // --- Ticket 007a: Lumen screen-probe SSGI pipelines ---
        // One shader module per pass; each is prepended with
        // PROBE_HELPERS_WGSL so oct_encode/decode, view-space
        // reconstruction, and `ProbeHeader` are shared.
        let probe_shader = |label: &'static str, body: &str| {
            let source = format!("{}{}", PROBE_HELPERS_WGSL, body);
            device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some(label),
                source: gpu::ShaderSource::Wgsl(source.into()),
            })
        };

        let probe_place_shader = probe_shader("probe_place_shader", SSGI_PROBE_PLACE_WGSL);
        let probe_trace_shader = probe_shader("probe_trace_shader", SSGI_PROBE_TRACE_SW_WGSL);
        let probe_temporal_shader = probe_shader("probe_temporal_shader", SSGI_PROBE_TEMPORAL_WGSL);
        let probe_resolve_shader = probe_shader("probe_resolve_shader", SSGI_PROBE_RESOLVE_WGSL);

        // --- Probe placement ---
        let probe_place_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("probe_place_layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let probe_place_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("probe_place_pl_layout"),
            bind_group_layouts: &[Some(&probe_place_layout)],
            immediate_size: 0,
        });
        let probe_place_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("probe_place_pipeline"),
                layout: Some(&probe_place_pl_layout),
                module: &probe_place_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let probe_place_uniform =
            device.create_frame_buffer::<ProbePlaceParams>("probe_place_uniform");

        // --- Probe trace (SW Hi-Z) ---
        let probe_trace_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("probe_trace_layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Hi-Z pyramid (5 mips, separate views)
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::StorageTexture {
                        access: gpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: gpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
                // V3 — prev-frame probe history (textureLoad, no
                // sampler). Non-filterable so the layout matches
                // the storage-binding constraint on adapters that
                // don't advertise FLOAT32_FILTERABLE.
                gpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let probe_trace_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("probe_trace_pl_layout"),
            bind_group_layouts: &[Some(&probe_trace_layout)],
            immediate_size: 0,
        });
        let probe_trace_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("probe_trace_pipeline"),
                layout: Some(&probe_trace_pl_layout),
                module: &probe_trace_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let probe_trace_uniform =
            device.create_frame_buffer::<ProbeTraceParams>("probe_trace_uniform");

        // --- Probe trace HW (ticket 007b, ray-query variant) ---
        // Built only when the device was created with EXPERIMENTAL_RAY_QUERY.
        // Shares the same ProbeTraceParams uniform as the SW path (wider
        // fields — sun/sky — are unused by SW but present in the layout).
        let (probe_trace_hw_pipeline, probe_trace_hw_layout) = if hw_rt_enabled {
            // `enable wgpu_ray_query;` must appear before any declaration,
            // so we emit the ray-query enable directive ahead of the
            // shared helpers rather than using the generic `probe_shader`
            // builder (which prepends helpers first).
            let hw_source = format!(
                "enable wgpu_ray_query;\n{}{}{}",
                ray_query_backend_variant(&device),
                PROBE_HELPERS_WGSL,
                SSGI_PROBE_TRACE_HW_WGSL,
            );
            let hw_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("probe_trace_hw_shader"),
                source: gpu::ShaderSource::Wgsl(hw_source.into()),
            });
            let hw_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("probe_trace_hw_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::AccelerationStructure {
                            vertex_return: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: HDR_FORMAT,
                            view_dimension: gpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                    // Ticket 013 — mesh-card albedo atlas + sampler.
                    gpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // Ticket 014 V7/V10 — WSRC atlas for the HW miss
                    // path. V10 filtering texture + linear sampler.
                    gpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // V3 — prev-frame probe history (textureLoad).
                    gpu::BindGroupLayoutEntry {
                        binding: 9,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: false },
                            view_dimension: gpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 10,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Depth,
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 11,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Depth,
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 12,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Depth,
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 13,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 14,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 15,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    // Traced room light: the environment the forward pass lights with, for a ray
                    // that misses (`traced_sky_view`), and its sampler.
                    gpu::BindGroupLayoutEntry {
                        binding: 16,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 17,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
            let hw_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("probe_trace_hw_pl_layout"),
                bind_group_layouts: &[Some(&hw_layout)],
                immediate_size: 0,
            });
            let hw_pipeline = LazyComputePipeline::new(
                &device,
                &gpu::ComputePipelineDescriptor {
                    label: Some("probe_trace_hw_pipeline"),
                    layout: Some(&hw_pl_layout),
                    module: &hw_shader,
                    entry_point: Some("cs_main"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            );
            (Some(hw_pipeline), Some(hw_layout))
        } else {
            (None, None)
        };
        // --- Path-tracing megakernel (PT-1, docs/pt/pt-roadmap.md) ---
        // Same gate as the HW probe trace: no ray query, no path tracer —
        // and deliberately no software fallback (a CPU-speed path trace is
        // seconds per frame, worse than useless in any shipped mode).
        let (pt_pipeline, pt_layout, pt_tex_layout) = if hw_rt_enabled {
            // PT-2 — the texture-array half of hit shading is feature-
            // gated. The variant snippet defines PT_HAS_TEXTURES plus
            // pt_tex_sample; without the features the kernel compiles
            // with a constant-white stub and hit shading stays on the
            // card-atlas path (PT-1 behaviour).
            let tex_variant = if pt_texture_arrays_enabled {
                // Own bind group: wgpu forbids mixing a binding array
                // with a uniform buffer inside one group.
                "const PT_HAS_TEXTURES: bool = true;\n\
                 @group(1) @binding(0) var pt_textures: binding_array<texture_2d<f32>>;\n\
                 fn pt_tex_sample(idx: u32, uv: vec2<f32>) -> vec3<f32> {\n\
                     return textureSampleLevel(pt_textures[idx], card_samp, uv, 0.0).rgb;\n\
                 }\n"
            } else {
                "const PT_HAS_TEXTURES: bool = false;\n\
                 fn pt_tex_sample(idx: u32, uv: vec2<f32>) -> vec3<f32> { return vec3<f32>(1.0); }\n"
            };
            let query_diagnostics = std::env::var("BLOOM_GOLDEN_DIAGNOSTICS")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
                || std::env::var("BLOOM_PT_DEBUG")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .is_some_and(|view| (6..=19).contains(&view));
            let pt_kernel_source = pt_kernel_variant(query_diagnostics);
            let fault = std::env::var("BLOOM_PT_TEST_FAULT").ok();
            let fault_variant = pt_fault_constants(fault.as_deref());
            let pt_source = format!(
                "enable wgpu_ray_query;\n{}\n{}\n{}\n{}",
                ray_query_backend_variant(&device),
                fault_variant,
                pt_kernel_source,
                tex_variant,
            );
            let pt_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("pt_kernel_shader"),
                source: gpu::ShaderSource::Wgsl(pt_source.into()),
            });
            let mut pt_layout_entries = vec![
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::AccelerationStructure {
                        vertex_return: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::StorageTexture {
                        access: gpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: gpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // PT-2 — geometry megabuffers (vertex words + indices).
                gpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // PT-3 — accumulation write target (binding 8 holds
                // the previous frame's buffer; ping-pong).
                gpu::BindGroupLayoutEntry {
                    binding: 13,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Hybrid sun — the raster shadow cascades + their
                // comparison sampler.
                gpu::BindGroupLayoutEntry {
                    binding: 14,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 15,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 16,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 17,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Comparison),
                    count: None,
                },
                // PT-3b SVGF — moments ping-pong (18 = previous
                // frame read side, 19 = this frame's output).
                gpu::BindGroupLayoutEntry {
                    binding: 18,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 19,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // PT-4 — ReSTIR reservoir ping-pong (20/21).
                gpu::BindGroupLayoutEntry {
                    binding: 20,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 21,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // PT-7 — raster velocity MRT for object-motion
                // reprojection (skinned characters).
                gpu::BindGroupLayoutEntry {
                    binding: 22,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: false },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ];
            pt_layout_entries.extend(traced_gi::pt_sky_layout_entries());
            let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("pt_layout"),
                entries: &pt_layout_entries,
            });
            // PT-2 — the texture array lives in its own group: wgpu
            // forbids a binding array next to a uniform buffer. Fixed
            // size; the bind group pads unused slots with the white
            // texture (slot 0), so no PARTIALLY_BOUND requirement.
            let tex_layout = if pt_texture_arrays_enabled {
                Some(
                    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                        label: Some("pt_tex_layout"),
                        entries: &[gpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: gpu::ShaderStages::COMPUTE,
                            ty: gpu::BindingType::Texture {
                                sample_type: gpu::TextureSampleType::Float { filterable: true },
                                view_dimension: gpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: Some(std::num::NonZeroU32::new(PT_MAX_TEXTURES as u32).unwrap()),
                        }],
                    }),
                )
            } else {
                None
            };
            let mut pl_groups: Vec<Option<&gpu::BindGroupLayout>> = vec![Some(&layout)];
            if let Some(tl) = tex_layout.as_ref() {
                pl_groups.push(Some(tl));
            }
            let pl = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("pt_pl_layout"),
                bind_group_layouts: &pl_groups,
                immediate_size: 0,
            });
            let pipeline = LazyComputePipeline::new(
                &device,
                &gpu::ComputePipelineDescriptor {
                    label: Some("pt_pipeline"),
                    layout: Some(&pl),
                    module: &pt_shader,
                    entry_point: Some("cs_main"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            );
            (Some(pipeline), Some(layout), tex_layout)
        } else {
            (None, None, None)
        };
        // PT-3 — à-trous denoiser pipelines for the realtime mode
        // (plain compute; gated with the kernel since it is useless
        // without it).
        let (pt_atrous_mid_pipeline, pt_atrous_final_pipeline, pt_atrous_layout) = if hw_rt_enabled
        {
            let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("pt_atrous_shader"),
                source: gpu::ShaderSource::Wgsl(PT_ATROUS_WGSL.into()),
            });
            let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("pt_atrous_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: HDR_FORMAT,
                            view_dimension: gpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    // PT-3 half-res: full-res depth guides the
                    // upsample in cs_final.
                    gpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Depth,
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    // Full-res G-buffer albedo for SVGF
                    // re-modulation in cs_final.
                    gpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: false },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    // SVGF geometry side-channel (the kernel's
                    // moments buffer): depth edge-stopping, history
                    // length and sky markers.
                    gpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let pl = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("pt_atrous_pl"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let mid = LazyComputePipeline::new(
                &device,
                &gpu::ComputePipelineDescriptor {
                    label: Some("pt_atrous_mid"),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some("cs_mid"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            );
            let fin = LazyComputePipeline::new(
                &device,
                &gpu::ComputePipelineDescriptor {
                    label: Some("pt_atrous_final"),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some("cs_final"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            );
            (Some(mid), Some(fin), Some(layout))
        } else {
            (None, None, None)
        };
        // Six stages: five à-trous iterations + the final upsample.
        let pt_atrous_params_bufs = std::array::from_fn::<_, 6, _>(|i| {
            device.create_buffer(&gpu::BufferDescriptor {
                label: Some(match i {
                    0 => "pt_atrous_params_0",
                    1 => "pt_atrous_params_1",
                    2 => "pt_atrous_params_2",
                    3 => "pt_atrous_params_3",
                    4 => "pt_atrous_params_4",
                    _ => "pt_atrous_params_5",
                }),
                size: 32,
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let pt_uniform_buffer = device.create_frame_buffer::<PtParamsCpu>("pt_uniform");
        // Debug view selector for the kernel (see shaders/pt.rs header).
        // Env read happens once at device init, which is fine: it is a
        // developer-only diagnostic, not a runtime setting.
        let pt_debug = std::env::var("BLOOM_PT_DEBUG")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0);
        // PT-4/PT-9 — ReSTIR DI is ON by default now: interior scenes
        // (the shooter's house) carry 7+ point lights and uniform 1-of-N
        // NEE picks the light that matters for a pixel ~6% of the time —
        // the indoor A/B showed ReSTIR shrinks disocclusion noise at no
        // measurable frame cost. BLOOM_PT_RESTIR=0 restores plain NEE
        // for comparison runs.
        let pt_restir = std::env::var("BLOOM_PT_RESTIR")
            .map(|v| v != "0")
            .unwrap_or(true);

        // --- Ticket 014 V3: SW SDF sphere-trace pipeline ---
        // Always built. At dispatch time we pick SDF over Hi-Z when
        // `scene_sdf_clipmap_built` is true; HW (when available)
        // still wins over both.
        let sdf_trace_shader = probe_shader("probe_trace_sdf_shader", SSGI_PROBE_TRACE_SDF_WGSL);
        let probe_trace_sdf_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("probe_trace_sdf_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: false },
                            view_dimension: gpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::NonFiltering),
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: HDR_FORMAT,
                            view_dimension: gpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                    // V4 — instance_data + card radiance atlas + sampler
                    // for the broad-phase textured hit lookup.
                    gpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // Ticket 014 V6/V10 — WSRC atlas for the SDF miss
                    // path. V10 upgrades to a filtering Rgba16Float
                    // texture + linear sampler so the sampler does octel
                    // bilinear + Z trilinear natively inside each
                    // probe's 10×10 padded slab.
                    gpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 9,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // V3 — prev-frame probe history (textureLoad).
                    gpu::BindGroupLayoutEntry {
                        binding: 10,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: false },
                            view_dimension: gpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let probe_trace_sdf_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("probe_trace_sdf_pl_layout"),
                bind_group_layouts: &[Some(&probe_trace_sdf_layout)],
                immediate_size: 0,
            });
        let probe_trace_sdf_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("probe_trace_sdf_pipeline"),
                layout: Some(&probe_trace_sdf_pl_layout),
                module: &sdf_trace_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );

        // --- Probe temporal ---
        let probe_temporal_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("probe_temporal_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: false },
                            view_dimension: gpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: false },
                            view_dimension: gpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: HDR_FORMAT,
                            view_dimension: gpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                    PROBE_HEADER_RW_LAYOUT_ENTRY,
                    gpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: false },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let probe_temporal_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("probe_temporal_pl_layout"),
                bind_group_layouts: &[Some(&probe_temporal_layout)],
                immediate_size: 0,
            });
        let probe_temporal_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("probe_temporal_pipeline"),
                layout: Some(&probe_temporal_pl_layout),
                module: &probe_temporal_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let probe_spatial_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("probe_spatial_pipeline"),
                layout: Some(&probe_temporal_pl_layout),
                module: &probe_temporal_shader,
                entry_point: Some("cs_spatial"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let probe_temporal_uniform =
            device.create_frame_buffer::<ProbeTemporalParams>("probe_temporal_uniform");
        // --- Probe resolve (compute → half-res ssgi_rt) ---
        let probe_resolve_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("probe_resolve_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: false },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::NonFiltering),
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: HDR_FORMAT,
                            view_dimension: gpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let probe_resolve_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("probe_resolve_pl_layout"),
                bind_group_layouts: &[Some(&probe_resolve_layout)],
                immediate_size: 0,
            });
        let probe_resolve_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("probe_resolve_pipeline"),
                layout: Some(&probe_resolve_pl_layout),
                module: &probe_resolve_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let probe_resolve_uniform =
            device.create_frame_buffer::<ProbeResolveParams>("probe_resolve_uniform");

        // --- Ticket 013 V3: mesh-card atlases + capture + lighting ---
        let (mesh_card_atlas, mesh_card_atlas_view) = create_mesh_card_atlas(&device);
        let (mesh_card_emissive_tex, mesh_card_emissive_view) =
            create_mesh_card_emissive_atlas(&device);
        let (mesh_card_radiance_tex, mesh_card_radiance_view) =
            create_mesh_card_radiance_atlas(&device);
        let card_slot_meta_buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("card_slot_meta_buffer"),
            size: (CARD_MAX_SLOTS as u64) * std::mem::size_of::<CardSlotMetaCpu>() as u64,
            usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mesh_card_atlas_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("mesh_card_atlas_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let card_capture_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("card_capture_shader"),
            source: gpu::ShaderSource::Wgsl(CARD_CAPTURE_WGSL.into()),
        });
        let card_capture_uniform_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("card_capture_uniform_layout"),
                entries: &[gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let card_capture_texture_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("card_capture_texture_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // Ticket 013 V3 — emissive texture binding.
                    gpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let card_capture_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("card_capture_pl_layout"),
                bind_group_layouts: &[
                    Some(&card_capture_uniform_layout),
                    Some(&card_capture_texture_layout),
                ],
                immediate_size: 0,
            });
        let card_capture_pipeline = MeshPipelines::lazy(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("card_capture_pipeline"),
                layout: Some(&card_capture_pl_layout),
                vertex: gpu::VertexState {
                    module: &card_capture_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Vertex3D::desc()],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &card_capture_shader,
                    entry_point: Some("fs_main"),
                    // Location 0 → albedo atlas, Location 1 → emissive atlas.
                    targets: &[
                        Some(gpu::ColorTargetState {
                            format: gpu::TextureFormat::Rgba8UnormSrgb,
                            blend: None,
                            write_mask: gpu::ColorWrites::ALL,
                        }),
                        Some(gpu::ColorTargetState {
                            format: gpu::TextureFormat::Rgba8UnormSrgb,
                            blend: None,
                            write_mask: gpu::ColorWrites::ALL,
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
                depth_stencil: Some(gpu::DepthStencilState {
                    format: gpu::TextureFormat::Depth32Float,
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
        let card_capture_uniform = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("card_capture_uniform"),
            // One aligned slice per axis in the largest capture batch. Queue
            // writes may safely populate distinct slices before submission;
            // reusing offset zero made every encoded pass read the last write.
            size: CARD_CAPTURE_UNIFORM_STRIDE
                * CARD_AXES_PER_MESH as u64
                * CARD_CAPTURE_MAX_PER_FRAME as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let card_capture_color = |label: &str| {
            let texture = device.create_texture(&gpu::TextureDescriptor {
                label: Some(label),
                size: gpu::Extent3d {
                    width: CARD_SLOT_SIZE * CARD_AXES_PER_MESH,
                    height: CARD_SLOT_SIZE * CARD_CAPTURE_MAX_PER_FRAME as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::Rgba8UnormSrgb,
                usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&gpu::TextureViewDescriptor::default());
            (texture, view)
        };
        let (card_capture_albedo_scratch, card_capture_albedo_scratch_view) =
            card_capture_color("card_capture_albedo_scratch");
        let (card_capture_emissive_scratch, card_capture_emissive_scratch_view) =
            card_capture_color("card_capture_emissive_scratch");
        let card_capture_depth_scratch = device.create_texture(&gpu::TextureDescriptor {
            label: Some("card_capture_depth_scratch"),
            size: gpu::Extent3d {
                width: CARD_SLOT_SIZE * CARD_AXES_PER_MESH,
                height: CARD_SLOT_SIZE * CARD_CAPTURE_MAX_PER_FRAME as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Depth32Float,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let card_capture_depth_scratch_view =
            card_capture_depth_scratch.create_view(&gpu::TextureViewDescriptor::default());
        // 1×1 white fallback texture used when a mesh has no albedo
        // — the shader's `has_texture` flag branches to skip the sample
        // but wgpu still requires a bound texture in the pipeline layout.
        let card_capture_fallback_tex = device.create_texture(&gpu::TextureDescriptor {
            label: Some("card_capture_fallback"),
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
        });
        queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &card_capture_fallback_tex,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            &[255, 255, 255, 255],
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            gpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let card_capture_fallback_view =
            card_capture_fallback_tex.create_view(&gpu::TextureViewDescriptor::default());

        // --- Ticket 013 V2: card-lighting compute ---
        let card_light_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("card_light_shader"),
            source: gpu::ShaderSource::Wgsl(CARD_LIGHT_WGSL.into()),
        });
        let card_light_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("card_light_layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::StorageTexture {
                        access: gpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: gpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // V3 — emissive atlas.
                gpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // V3 — three shadow cascade depth textures + comparison sampler.
                gpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let card_light_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("card_light_pl_layout"),
            bind_group_layouts: &[Some(&card_light_layout)],
            immediate_size: 0,
        });
        let card_light_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("card_light_pipeline"),
                layout: Some(&card_light_pl_layout),
                module: &card_light_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let card_light_uniform =
            device.create_frame_buffer::<CardLightParams>("card_light_uniform");
        let (card_light_hw_pipeline, card_light_hw_layout) = if hw_rt_enabled {
            let hw_source = format!(
                "enable wgpu_ray_query;\n{}{}",
                ray_query_backend_variant(&device),
                CARD_LIGHT_HW_WGSL,
            );
            let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("card_light_hw_shader"),
                source: gpu::ShaderSource::Wgsl(hw_source.into()),
            });
            let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("card_light_hw_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: HDR_FORMAT,
                            view_dimension: gpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::AccelerationStructure {
                            vertex_return: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("card_light_hw_pl_layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = LazyComputePipeline::new(
                &device,
                &gpu::ComputePipelineDescriptor {
                    label: Some("card_light_hw_pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("cs_main"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            );
            (Some(pipeline), Some(layout))
        } else {
            (None, None)
        };

        // --- Ticket 014: per-mesh UDF bake compute pipeline ---
        let sdf_bake_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("sdf_bake_shader"),
            source: gpu::ShaderSource::Wgsl(SDF_BAKE_WGSL.into()),
        });
        let sdf_bake_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("sdf_bake_layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::StorageTexture {
                        access: gpu::StorageTextureAccess::WriteOnly,
                        format: gpu::TextureFormat::R32Float,
                        view_dimension: gpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });
        let sdf_bake_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("sdf_bake_pl_layout"),
            bind_group_layouts: &[Some(&sdf_bake_layout)],
            immediate_size: 0,
        });
        let sdf_bake_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("sdf_bake_pipeline"),
                layout: Some(&sdf_bake_pl_layout),
                module: &sdf_bake_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let sdf_bake_uniform = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("sdf_bake_uniform"),
            size: std::mem::size_of::<SdfBakeParams>() as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Fullscreen-lag fix — binned + sliced clipmap bake pipeline.
        // Same first four bindings as sdf_bake_layout, plus the two
        // triangle-bin buffers (cell offsets + per-cell tri indices).
        let sdf_clipmap_bake_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("sdf_clipmap_bake_shader"),
            source: gpu::ShaderSource::Wgsl(SDF_CLIPMAP_BAKE_WGSL.into()),
        });
        let storage_ro = |binding: u32| gpu::BindGroupLayoutEntry {
            binding,
            visibility: gpu::ShaderStages::COMPUTE,
            ty: gpu::BindingType::Buffer {
                ty: gpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let sdf_clipmap_bake_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("sdf_clipmap_bake_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    storage_ro(1),
                    storage_ro(2),
                    gpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: gpu::TextureFormat::R32Float,
                            view_dimension: gpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                    storage_ro(4),
                    storage_ro(5),
                ],
            });
        let sdf_clipmap_bake_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("sdf_clipmap_bake_pl_layout"),
                bind_group_layouts: &[Some(&sdf_clipmap_bake_layout)],
                immediate_size: 0,
            });
        let sdf_clipmap_bake_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("sdf_clipmap_bake_pipeline"),
                layout: Some(&sdf_clipmap_bake_pl_layout),
                module: &sdf_clipmap_bake_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );

        // --- Ticket 014 V2: scene clipmap ---
        let (scene_sdf_clipmap_tex, scene_sdf_clipmap_view) = create_scene_sdf_clipmap(&device);
        let (scene_sdf_clipmap_staging_tex, scene_sdf_clipmap_staging_view) =
            create_scene_sdf_clipmap_staging(&device);

        // --- Ticket 014 V6: WSRC ---
        let (wsrc_atlas_tex, wsrc_atlas_view) = create_wsrc_atlas(&device);
        // V10 — linear sampler for the padded WSRC atlas. Rgba16Float
        // is filterable without an extra feature on every backend we
        // care about, so a plain Filtering sampler is enough.
        let wsrc_atlas_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("wsrc_atlas_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let wsrc_bake_shader = probe_shader("wsrc_bake_shader", WSRC_BAKE_WGSL);
        let wsrc_bake_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("wsrc_bake_layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Comparison),
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: gpu::ShaderStages::COMPUTE,
                    ty: gpu::BindingType::StorageTexture {
                        access: gpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: gpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });
        let wsrc_bake_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("wsrc_bake_pl_layout"),
            bind_group_layouts: &[Some(&wsrc_bake_layout)],
            immediate_size: 0,
        });
        let wsrc_bake_pipeline = LazyComputePipeline::new(
            &device,
            &gpu::ComputePipelineDescriptor {
                label: Some("wsrc_bake_pipeline"),
                layout: Some(&wsrc_bake_pl_layout),
                module: &wsrc_bake_shader,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let wsrc_bake_uniform = device.create_frame_buffer::<WsrcBakeParams>("wsrc_bake_uniform");

        // V14 — HW-ray-traced WSRC bake pipeline. Built only on
        // RT-capable adapters. Same uniform as the SW bake (writes
        // the same `WsrcBakeParams` per cascade) plus TLAS +
        // instance_data + card_atlas bindings that let probe-octel
        // rays sample Mesh Cards at hit.
        let (wsrc_bake_hw_pipeline, wsrc_bake_hw_layout) = if hw_rt_enabled {
            let hw_source = format!(
                "enable wgpu_ray_query;\n{}{}{}",
                ray_query_backend_variant(&device),
                PROBE_HELPERS_WGSL,
                WSRC_BAKE_HW_WGSL,
            );
            let hw_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("wsrc_bake_hw_shader"),
                source: gpu::ShaderSource::Wgsl(hw_source.into()),
            });
            let hw_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("wsrc_bake_hw_layout"),
                entries: &[
                    gpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Depth,
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Depth,
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Depth,
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::StorageTexture {
                            access: gpu::StorageTextureAccess::WriteOnly,
                            format: HDR_FORMAT,
                            view_dimension: gpu::TextureViewDimension::D3,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::AccelerationStructure {
                            vertex_return: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 9,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 10,
                        visibility: gpu::ShaderStages::COMPUTE,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
            let hw_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("wsrc_bake_hw_pl_layout"),
                bind_group_layouts: &[Some(&hw_layout)],
                immediate_size: 0,
            });
            let hw_pipeline = LazyComputePipeline::new(
                &device,
                &gpu::ComputePipelineDescriptor {
                    label: Some("wsrc_bake_hw_pipeline"),
                    layout: Some(&hw_pl_layout),
                    module: &hw_shader,
                    entry_point: Some("cs_main"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            );
            (Some(hw_pipeline), Some(hw_layout))
        } else {
            (None, None)
        };

        // --- Scene-compose pipeline ---
        // Merges HDR + SSR + SSGI*albedo + bloom + fog + shafts into
        // composed_rt. Both TAA and composite downstream read from
        // this single output so atmospherics behave identically
        // whether TAA is on or off.
        let scene_compose_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("scene_compose_shader"),
            source: gpu::ShaderSource::Wgsl(SCENE_COMPOSE_SHADER_WGSL.into()),
        });
        let scene_compose_layout =
            device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some("scene_compose_layout"),
                entries: &[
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
                    // hdr, ssr, ssgi, bloom, albedo each: tex + sampler.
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
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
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
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 10,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    // depth (tex + sampler)
                    gpu::BindGroupLayoutEntry {
                        binding: 11,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Depth,
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 12,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::NonFiltering),
                        count: None,
                    },
                    // EN-005 V2 — aerial-perspective 3D LUT (tex + sampler).
                    // Sampled per fragment when `misc.y > 0` (procedural sky
                    // active); otherwise unused but bound to keep the layout
                    // shape stable across frames.
                    gpu::BindGroupLayoutEntry {
                        binding: 13,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Texture {
                            sample_type: gpu::TextureSampleType::Float { filterable: true },
                            view_dimension: gpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    gpu::BindGroupLayoutEntry {
                        binding: 14,
                        visibility: gpu::ShaderStages::FRAGMENT,
                        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let scene_compose_pl_layout =
            device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("scene_compose_pl_layout"),
                bind_group_layouts: &[Some(&scene_compose_layout)],
                immediate_size: 0,
            });
        let (scene_compose_pipeline, scene_compose_pipeline_full) = surface_profile::variants(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("scene_compose_pipeline"),
                layout: Some(&scene_compose_pl_layout),
                vertex: gpu::VertexState {
                    module: &scene_compose_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &scene_compose_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            },
            LazyRenderPipeline::new,
        );
        let scene_compose_uniform_buffer =
            device.create_frame_buffer::<SceneComposeParams>("scene_compose_uniform_buffer");

        // --- DoF (depth of field) pipeline ---
        let dof_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("dof_shader"),
            source: gpu::ShaderSource::Wgsl(DOF_SHADER_WGSL.into()),
        });
        let dof_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("dof_layout"),
            entries: &[
                // binding 0: DofParams uniform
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
                // binding 1: color input (TAA output or hdr_rt)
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
                // binding 2: color sampler (linear filtering)
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // binding 3: depth texture (texture_depth_2d)
                gpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 4: depth sampler (non-filtering, non-comparison)
                gpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });
        let dof_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("dof_pl_layout"),
            bind_group_layouts: &[Some(&dof_layout)],
            immediate_size: 0,
        });
        let dof_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("dof_pipeline"),
                layout: Some(&dof_pl_layout),
                vertex: gpu::VertexState {
                    module: &dof_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &dof_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            },
        );
        let dof_uniform_buffer = device.create_frame_buffer::<DofParams>("dof_uniform_buffer");

        // --- Motion blur pipeline ---
        let motion_blur_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("motion_blur_shader"),
            source: gpu::ShaderSource::Wgsl(MOTION_BLUR_SHADER_WGSL.into()),
        });
        let motion_blur_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("motion_blur_layout"),
            entries: &[
                // binding 0: MotionBlurParams uniform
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
                // binding 1: color input (upstream HDR)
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
                // binding 2: color sampler
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // binding 3: velocity texture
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
                // binding 4: velocity sampler
                gpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let motion_blur_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("motion_blur_pl_layout"),
            bind_group_layouts: &[Some(&motion_blur_layout)],
            immediate_size: 0,
        });
        let motion_blur_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("motion_blur_pipeline"),
                layout: Some(&motion_blur_pl_layout),
                vertex: gpu::VertexState {
                    module: &motion_blur_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &motion_blur_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            },
        );
        let motion_blur_uniform_buffer =
            device.create_frame_buffer::<MotionBlurParams>("motion_blur_uniform_buffer");

        // --- SSS (screen-space subsurface scattering) pipeline ---
        let sss_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("sss_shader"),
            source: gpu::ShaderSource::Wgsl(SSS_SHADER_WGSL.into()),
        });
        let sss_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("sss_layout"),
            entries: &[
                // binding 0: SssParams uniform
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
                // binding 1: color input (upstream HDR)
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
                // binding 2: color sampler
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // binding 3: depth texture (texture_depth_2d — for bilateral weighting)
                gpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 4: depth sampler (non-filtering)
                gpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });
        let sss_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("sss_pl_layout"),
            bind_group_layouts: &[Some(&sss_layout)],
            immediate_size: 0,
        });
        let sss_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("sss_pipeline"),
                layout: Some(&sss_pl_layout),
                vertex: gpu::VertexState {
                    module: &sss_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &sss_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })],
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
            },
        );
        let sss_uniform_buffer = device.create_frame_buffer::<SssParams>("sss_uniform_buffer");

        // --- Auto-exposure pipeline ---
        let exposure_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("exposure_shader"),
            source: gpu::ShaderSource::Wgsl(EXPOSURE_SHADER_WGSL.into()),
        });
        let exposure_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("exposure_layout"),
            entries: &[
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
            ],
        });
        let exposure_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("exposure_pl_layout"),
            bind_group_layouts: &[Some(&exposure_layout)],
            immediate_size: 0,
        });
        let exposure_pipeline = LazyRenderPipeline::new(
            &device,
            &gpu::RenderPipelineDescriptor {
                label: Some("exposure_pipeline"),
                layout: Some(&exposure_pl_layout),
                vertex: gpu::VertexState {
                    module: &exposure_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &exposure_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(gpu::ColorTargetState {
                        // Rg16Float: .g carries the anchored AE target
                        // (flicker fix — see EXPOSURE_SHADER_WGSL).
                        format: gpu::TextureFormat::Rg16Float,
                        blend: None,
                        write_mask: gpu::ColorWrites::RED | gpu::ColorWrites::GREEN,
                    })],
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
            },
        );
        let exposure_uniform_buffer =
            device.create_frame_buffer::<ExposureParams>("exposure_uniform_buffer");

        // Phase 1c — material system: the new shader-ABI draw path.
        // Runs alongside pipeline_3d / scene_pipeline without disturbing
        // them; games opt in via compile_material + submit_material_draw.
        let mut material_system =
            material_system::MaterialSystem::new(&device, &queue, &joint_buffer);
        let global_linear_sampler_id = material_system
            .indirection
            .register_sampler(sampler.clone());
        let global_nearest_sampler_id = material_system
            .indirection
            .register_sampler(nearest_sampler.clone());
        material_system.indirection.flush(&device, &queue);
        let gpu_driven = gpu_driven::GpuDrivenRenderer::new(
            &device,
            &lighting_layout,
            &joint_layout,
            material_system.indirection.global_layout.as_ref(),
            &gpu_scene_shader_source,
        );
        #[cfg(not(target_arch = "wasm32"))]
        let scene_depth_visibility_pipeline = gpu_driven.visibility_routing_enabled().then(|| {
            scene_pass::create_scene_depth_pipeline(
                &device,
                &scene_pipeline_layout,
                &scene_shader,
                "scene_depth_visibility_prepass_pipeline",
                true,
                None,
                true,
            )
        });
        // The retained scene nodes' prepass: scene_pipeline culls their back
        // faces, so their depth must not include them either. Its colour slot
        // matches the prepass attachments (the packed visibility target when
        // routing is on, as for scene_depth_visibility_pipeline).
        let scene_node_depth_pipeline = scene_pass::create_scene_depth_pipeline(
            &device,
            &scene_pipeline_layout,
            &scene_shader,
            "scene_node_depth_prepass_pipeline",
            cfg!(not(target_arch = "wasm32")) && gpu_driven.visibility_routing_enabled(),
            Some(gpu::Face::Back),
            true,
        );
        let vsm_gpu_casters = vsm_gpu_casters::VsmGpuCasters::new(&device, gpu_driven.enabled());
        let transient_pool = transient::TransientPool::new();
        let frame_plan_cache = graph::PlanCache::new();
        let impulse_field = impulse_field::ImpulseField::new(&device);
        let material_hot_reload = hot_reload::MaterialHotReload::new();
        let imported_refraction_enabled = crate::models::physical_transmission_requested();
        if !imported_refraction_enabled {
            log::warn!(
                "bloom materials: imported physical refraction disabled by \
                 BLOOM_GLTF_REFRACTION; using the legacy mirror fallback"
            );
        }

        // EN-017 — non-filtering sampler shared by every post-pass
        // shader for the depth binding. Created up front because the
        // sampler outlives any individual post-pass pipeline.
        let post_pass_depth_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("post_pass_depth_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Nearest,
            min_filter: gpu::FilterMode::Nearest,
            mipmap_filter: gpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let platform_upscale = platform_upscale::PlatformUpscale::new(&device);
        let mut renderer = Self {
            headless_target: if surface.is_none() {
                Some(device.create_texture(&gpu::TextureDescriptor {
                    label: Some("headless_swapchain"),
                    size: gpu::Extent3d {
                        width: surface_config.width,
                        height: surface_config.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: gpu::TextureDimension::D2,
                    format: output_format,
                    usage: gpu::TextureUsages::RENDER_ATTACHMENT
                        | gpu::TextureUsages::COPY_SRC
                        | gpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                }))
            } else {
                None
            },
            headless_in_flight: std::collections::VecDeque::with_capacity(4),
            device,
            device_negotiation_report: None,
            queue,
            surface,
            surface_config,
            output_format,
            logical_width,
            logical_height,
            pipeline_2d,
            pipeline_3d,
            uniform_buffers,
            uniform_bind_groups,
            current_uniform_idx: 0,
            uniform_slot_count: 0,
            uniform_buffer_3d,
            uniform_bind_group_3d,
            lighting_uniforms: Box::new(lighting_uniforms),
            lighting_upload_tracker: lighting_upload::LightingUploadTracker::new(lighting_uniforms),
            frame_resource_stats: frame_resource_stats::FrameResourceStats::default(),
            cull_frame_stats: Default::default(),
            steady_state_frame_resource_stats: Default::default(),
            pipeline_creation_count: 0,
            lighting_buffer,
            lighting_bind_group,
            joint_buffer,
            joint_prev_buffer,
            joint_layout,
            joint_bind_group,
            joint_extra_pages: Vec::new(),
            // The buffers start with other contents: the first upload is whole.
            joint_page_uploaded: joint_pages::JOINTS_PER_PAGE,
            joint_upload_scratch: Vec::new(),
            morph,
            material_per_view_bg_live: false,
            texture_bind_group_layout,
            texture_bind_groups,
            textures,
            texture_sizes,
            import_staged: 0,
            global_texture_ids: vec![material_indirection::TextureId::FALLBACK],
            mask_coverage_texture_count: 0,
            sampler,
            nearest_sampler,
            global_linear_sampler_id,
            global_nearest_sampler_id,
            depth_texture,
            depth_view,
            overlay_depth_texture,
            overlay_depth_view,
            hdr_rt_texture,
            hdr_rt_view,
            material_rt_texture,
            material_rt_view,
            albedo_rt_texture,
            albedo_rt_view,
            composed_rt_texture,
            composed_rt_view,
            scene_compose_pipeline,
            scene_compose_layout,
            scene_compose_uniform_buffer,
            scene_compose_bind_group_cache: std::array::from_fn(|_| None),
            composite_pipeline,
            composite_layout,
            tonemap_lut,
            color_grade,
            volumetric_fog: volumetric_fog::VolumetricFog::new(),
            scene_cover: Default::default(),
            composite_sampler,
            composite_bind_group_cache: std::array::from_fn(|_| None),
            // 1 = AgX (Troy Sobotka 2022). Matches Blender 4.0+ and
            // UE5 "PBR Neutral" look — softer highlight rolloff and
            // better hue preservation than the Narkowicz ACES fit,
            // which tends to read as "digital/plasticky" on saturated
            // primary-colour materials (red awnings, green storefronts).
            tonemap_kind: 1,
            color_saturation: 1.0,
            night_vision: [0.0, 0.0, 0.0],
            auto_exposure: false,
            manual_exposure: 1.0,
            auto_exposure_key: 0.18,
            // 0.015 per frame at 60fps → ~45-frame (0.75s) half-life.
            // Faster than a camera pan; slow enough to not "hunt" on
            // scene detail as the camera moves between bright sky
            // and dark geometry.
            auto_exposure_rate: 0.05, // ~0.3 second half-life at 60fps
            chromatic_aberration: 0.0,
            vignette_strength: 0.0,
            vignette_softness: 0.25,
            grain_strength: 0.0,
            // Was 0.8 — that haloed and, under half-res TSR, made the
            // silhouette edge shimmer read as crawling gray lines. 0.5
            // keeps the crispness that covers TSR softness; the detail
            // clamp in COMPOSITE_SHADER_WGSL bounds the edge overshoot.
            sharpen_strength: 0.5,
            exposure_textures,
            exposure_views,
            exposure_current_idx: 0,
            exposure_history_valid: false,
            exposure_history_written: false,
            exposure_pipeline,
            exposure_layout,
            exposure_uniform_buffer,
            exposure_bind_group_cache: std::array::from_fn(|_| None),
            composite_uniform_buffer,
            bloom_chain_textures,
            bloom_mip_views,
            bloom_full_view,
            bloom_pipeline_threshold_downsample,
            bloom_pipeline_downsample,
            bloom_pipeline_upsample,
            bloom_layout,
            bloom_downsample_param_buffers: Vec::new(),
            bloom_downsample_bind_groups: Vec::new(),
            bloom_upsample_param_buffers: Vec::new(),
            bloom_upsample_bind_groups: Vec::new(),
            bloom_threshold_written: f32::NAN,
            bloom_intensity: 0.04,
            wind: [0.0, 0.0, 0.0, 0.0],
            ssao_rt_texture,
            ssao_rt_view,
            ssao_pipeline,
            ssao_layout,
            ssao_uniform_buffer,
            ssao_depth_sampler,
            hiz_textures,
            hiz_views,
            hiz_sampler,
            hiz_linearize_pipeline,
            hiz_linearize_layout,
            hiz_linearize_uniform_buffer,
            hiz_downsample_pipeline,
            hiz_downsample_layout,
            hiz_downsample_uniform_buffers,
            hiz_linearize_bg_cache: None,
            occlusion,
            hiz_downsample_bg_cache: vec![None; (HIZ_MIP_COUNT - 1) as usize],
            ssao_blur_rt_texture,
            ssao_blur_rt_view,
            ssao_blur_pipeline,
            ssao_blur_layout,
            ssao_blur_uniform_buffer,
            // 0.7, not full 1.0: with the screen-radius now capped to a
            // local contact term (see ao.rs), full strength read as harsh
            // near-black creases. 0.7 keeps AO as a grounding cue.
            ssao_strength: 0.7,
            ssao_enabled: true,
            bloom_enabled: true,
            ssao_bg_cache: [None, None],
            ssao_blur_bg_cache: None,
            ssao_history_textures,
            ssao_history_views,
            ssao_history_idx: 0,
            ssao_history_frame: 0,
            ssr_bg_cache: None,
            ssr_layered_bg_cache: None,
            // World-space AO radius in meters. Sponza-scale arches
            // and columns span 3-5m, so 4m catches proper architectural
            // occlusion.
            // 2.0 view-space units — half the previous 4.0. Finer radius
            // catches sub-brick mortar-line detail and carved capital
            // grooves that 4.0 smoothed over; coarser occlusion already
            // covered by GTAO's horizon scan + indirect_shadow floor.
            ssao_radius: 2.0,
            taa_textures,
            taa_views,
            taa_depth_history_textures,
            taa_depth_history_views,
            taa_current_idx: 0,
            taa_pipeline,
            taa_pipeline_fast,
            taa_layout,
            taa_uniform_buffer,
            taa_bind_group_cache: [None, None],
            #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
            temporal_diagnostics: None,
            taa_reactive_pipeline: None,
            taa_reactive_layout: None,
            taa_reactive_bind_group_cache: [None, None],
            taa_reactive_bind_group_cache_keys: [None, None],
            taa_frame_index: 0,
            taa_enabled: true,
            temporal_upscale: !cfg!(target_os = "android"),
            taa_fast: cfg!(target_os = "android"),
            camera_near: 0.01,
            camera_far: 1000.0,
            taa_history_valid: false,
            taa_history_written: false,
            taa_history_pt_owned: false,
            platform_upscale,
            render_scale: quality_preset::DEFAULT_RENDER_SCALE,
            // 1.0 = native output. Games that never touch it are unaffected.
            output_scale: 1.0,
            native_width: 0,
            native_height: 0,
            prev_vp_matrix: IDENTITY_MAT4,
            prev_proj_matrix_unjittered: IDENTITY_MAT4,
            prev_view_matrix: IDENTITY_MAT4,
            current_jitter_ndc: [0.0, 0.0],
            velocity_ref_vp: IDENTITY_MAT4,
            temporal_camera_cut_pending: false,
            temporal_camera_cut_active: false,
            fog_color: [0.7, 0.75, 0.82],
            fog_color_user_override: false,
            fog_density: 0.0,
            fog_height_ref: 0.0,
            fog_height_falloff: 0.25,
            sun_shaft_strength: 0.0,
            sun_shaft_decay: 0.96,
            sun_shaft_color: [1.0, 0.92, 0.78],
            ssr_rt_texture,
            ssr_rt_view,
            ssr_pipeline,
            ssr_layout,
            ssr_uniform_buffer,
            ssr_strength: 0.5,
            ssr_view_fix: false,
            ssr_enabled: true,
            ssr_range: [8.0, 8.0, 1.0],
            ssr_history_textures,
            ssr_history_views,
            ssr_history_idx: 0,
            ssr_history_valid: false,
            ssr_temporal_pipeline,
            ssr_temporal_layout,
            ssr_temporal_uniform_buffer,
            ssr_temporal_bind_group_cache: [None, None],
            #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
            ssr_temporal_diagnostics: None,
            ssgi_rt_textures,
            ssgi_rt_views,
            // 1.0 — stronger bounce than the earlier 0.5 default so
            // shadowed regions pick up visible color from nearby lit
            // surfaces (red awning tinting wall behind it, ground
            // bounce warming shopfronts, sky fill cooling overhangs).
            // Under-contribution was one of the reasons scenes read
            // as 'flat grey shadows' rather than 'shadow lit by
            // bounce'.
            ssgi_intensity: 1.0,
            ssgi_radius: 20.0,
            ssgi_enabled: true,
            traced_gi: false,
            env_specular_off: false,
            // BLOOM_PT env seeds the initial mode for headless/batch
            // verification runs (keypresses don't reach batch runs);
            // the game overrides it live via set_path_tracing.
            pt_mode: std::env::var("BLOOM_PT")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(0)
                .min(2),
            ssgi_backend_logged: None,
            gi_scene_avg_albedo: [0.35, 0.35, 0.35],
            transparent_gi_active: false,
            transparent_gi_instance_count: 0,
            transparent_gi_force_probe_refresh: false,
            probe_grid_w,
            probe_grid_h,
            probe_header_buffer,
            probe_trace_tex,
            probe_trace_view,
            probe_history_textures,
            probe_history_views,
            probe_history_idx: 0,
            probe_frame_index: 0,
            probe_history_valid: false,
            probe_world_cache_signature: 0,
            #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
            ssgi_temporal_diagnostics: None,
            hw_rt_enabled,
            tlas: None,
            tlas_max_instances: 1024,
            blas_build_triangle_budget: 0,
            blas_budget_game: 0,
            tlas_created_cap: 0,
            tlas_built_version: 0,
            tlas_instance_data_buffer: None,
            tlas_instance_data_count: 0,
            probe_place_pipeline,
            probe_place_layout,
            probe_place_uniform,
            probe_place_bg_cache: None,
            probe_trace_pipeline,
            probe_trace_layout,
            probe_trace_uniform,
            probe_trace_bg_cache: [None, None],
            probe_trace_hw_pipeline,
            probe_trace_hw_transparent_pipeline: None,
            probe_trace_hw_layout,
            probe_trace_hw_bg_cache: [None, None],
            pt_pipeline,
            pt_layout,
            pt_layered: Default::default(),
            pt_bg: [None, None],
            pt_bg_gi: None,
            pt_uniform_buffer,
            pt_accum_buffers: [None, None],
            pt_moments_buffers: [None, None],
            pt_accum_idx: 0,
            pt_accum_count: 0,
            pt_prev_vp: [[0.0; 4]; 4],
            pt_gi_prev_cam: None,
            pt_last_tlas_version: 0,
            pt_debug,
            pt_frame_index: 0,
            pt_rng_seed: 0,
            #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
            pt_temporal_diagnostics: None,
            pt_restir,
            pt_resv_buffers: [None, None],
            pt_dynamic_draws: Vec::new(),
            pt_dyn_still: Default::default(),
            pt_dyn_uploaded_layout: Vec::new(),
            pt_static_uploaded_key: None,
            pt_dyn_windows: Vec::new(),
            pt_dyn_blas: Vec::new(),
            pt_dyn_blas_frame: 0,
            pt_dyn_pool: Default::default(),
            pt_skin_pipeline: None,
            pt_skin_layout: None,
            pt_skin_params: Vec::new(),
            pt_skin_bgs: Vec::new(),
            pt_geo_vertex_buffer: None,
            pt_geo_index_buffer: None,
            pt_texture_arrays_enabled,
            pt_tex_layout,
            pt_tex_bg: None,
            pt_bg_texture_count: 0,
            pt_readback_buffer: None,
            pt_dump_written: false,
            pt_wrote_frame: false,
            pt_atrous_mid_pipeline,
            pt_atrous_final_pipeline,
            pt_atrous_layout,
            pt_atrous_params_bufs,
            pt_atrous_scratch: None,
            pt_atrous_scratch2: None,
            pt_atrous_bgs: [
                [None, None, None, None, None, None],
                [None, None, None, None, None, None],
            ],
            probe_trace_sdf_pipeline,
            probe_trace_sdf_transparent_pipeline: None,
            probe_trace_sdf_layout,
            probe_trace_sdf_bg_cache: [None, None],
            mesh_card_atlas,
            mesh_card_atlas_view,
            mesh_card_atlas_sampler,
            mesh_card_emissive_tex,
            mesh_card_emissive_view,
            mesh_card_radiance_tex,
            mesh_card_radiance_view,
            card_slot_meta_buffer,
            card_capture_pipeline,
            card_capture_uniform_layout,
            card_capture_texture_layout,
            card_capture_uniform,
            card_capture_albedo_scratch,
            card_capture_albedo_scratch_view,
            card_capture_emissive_scratch,
            card_capture_emissive_scratch_view,
            card_capture_depth_scratch,
            card_capture_depth_scratch_view,
            card_capture_fallback_tex,
            card_capture_fallback_view,
            card_light_pipeline,
            card_light_layout,
            card_light_hw_pipeline,
            card_light_hw_layout,
            card_light_uniform,
            card_light_bg_cache: None,
            card_light_hw_bg_cache: None,
            card_light_coherent: false,
            card_light_coherent_ramp: 0.0,
            card_light_input_hash: 0,
            card_content_version: 0,
            sdf_bake_pipeline,
            sdf_bake_layout,
            sdf_bake_uniform,
            sdf_cache_writes: Vec::new(),
            scene_sdf_clipmap_tex,
            scene_sdf_clipmap_view,
            scene_sdf_clipmap_built: false,
            scene_sdf_clipmap_origin: [0.0, 0.0, 0.0],
            scene_sdf_clipmap_scene_version: 0,
            scene_sdf_clipmap_transparent_gi: false,
            sdf_clipmap_bake_pipeline,
            sdf_clipmap_bake_layout,
            scene_sdf_clipmap_staging_tex,
            scene_sdf_clipmap_staging_view,
            scene_sdf_clipmap_rebake_needed: true,
            sdf_clipmap_job: None,
            sdf_clipmap_soup: Default::default(),
            wsrc_atlas_tex,
            wsrc_atlas_view,
            wsrc_atlas_sampler,
            wsrc_bake_pipeline,
            wsrc_bake_layout,
            wsrc_bake_uniform,
            wsrc_bake_bg_cache: None,
            wsrc_bake_hw_pipeline,
            wsrc_bake_hw_transparent_pipeline: None,
            wsrc_bake_hw_layout,
            wsrc_bake_hw_bg_cache: None,
            wsrc_built: [false; 3],
            wsrc_origin: [[0.0; 3]; 3],
            wsrc_last_sun_dir: [[0.0; 4]; 3],
            wsrc_last_sun_color: [[0.0; 3]; 3],
            wsrc_last_sky_color: [[0.0; 3]; 3],
            probe_temporal_pipeline,
            probe_spatial_pipeline,
            probe_temporal_layout,
            probe_temporal_uniform,
            probe_temporal_bg_cache: [None, None],
            probe_resolve_pipeline,
            probe_resolve_layout,
            probe_resolve_uniform,
            probe_resolve_bg_cache: [None, None],
            dof_rt_texture,
            dof_rt_view,
            dof_pipeline,
            dof_layout,
            dof_uniform_buffer,
            dof_bind_group_cache: std::array::from_fn(|_| None),
            dof_enabled: false,
            dof_focus_distance: 10.0,
            dof_aperture: 0.0,
            dof_max_blur: 0.006,
            dof_sharp_range: [0.0, 0.0],
            velocity_rt_texture,
            velocity_rt_view,
            motion_blur_rt_texture,
            motion_blur_rt_view,
            motion_blur_pipeline,
            motion_blur_layout,
            motion_blur_uniform_buffer,
            motion_blur_bind_group_cache: std::array::from_fn(|_| None),
            motion_blur_enabled: false,
            motion_blur_strength: 1.0,
            motion_blur_max_blur: 0.05,
            sss_rt_texture,
            sss_rt_view,
            sss_pipeline,
            sss_layout,
            sss_uniform_buffer,
            sss_bind_group_cache: std::array::from_fn(|_| None),
            sss_enabled: false,
            sss_strength: 0.5,
            sss_width: 0.01,
            upscale_rt_texture,
            upscale_rt_view,
            upscale_pipeline,
            upscale_layout,
            upscale_uniform_buffer,
            upscale_bind_group_cache: [None, None, None],
            upscale_mode: 1, // Catmull-Rom by default
            cas_rt_texture,
            cas_rt_view,
            cas_pipeline,
            cas_layout,
            cas_uniform_buffer,
            cas_bind_group_cache: std::array::from_fn(|_| None),
            cas_strength: 0.0, // off by default
            vertices_2d: Vec::with_capacity(4096),
            indices_2d: Vec::with_capacity(8192),
            draw_calls_2d: Vec::new(),
            vertices_3d: Vec::with_capacity(16384),
            indices_3d: Vec::with_capacity(32768),
            draw_calls_3d: Vec::new(),
            immediate_cast_shadows: true,
            immediate_dissolve: 0.0,
            immediate_local_cast: true,
            immediate_motion: Default::default(),
            current_texture_3d: 0,
            persistent_vb_2d,
            persistent_ib_2d,
            persistent_vb_3d,
            persistent_ib_3d,
            persistent_vb_2d_capacity: vb_2d_cap,
            persistent_ib_2d_capacity: ib_2d_cap,
            persistent_vb_3d_capacity: vb_3d_cap,
            persistent_ib_3d_capacity: ib_3d_cap,
            model_gpu_cache: HashMap::new(),
            texture_streaming: Default::default(),
            shared_textures: Default::default(),
            #[cfg(feature = "models3d")]
            model_virtual_compatibility_sources: HashMap::new(),
            gpu_driven,
            #[cfg(feature = "models3d")]
            virtual_geometry: None,
            #[cfg(feature = "models3d")]
            virtual_models: Default::default(),
            vsm_gpu_casters,
            model_skinned: std::collections::HashSet::new(),
            model_blended: std::collections::HashSet::new(),
            model_layered_blended: std::collections::HashSet::new(),
            model_refractive: std::collections::HashSet::new(),
            model_draw_commands: Vec::with_capacity(64),
            cached_model_motion: Default::default(),
            has_blend_model_draws: false,
            has_layered_blend_model_draws: false,
            has_refractive_model_draws: false,
            has_refractive_scene_nodes: false,
            model_uniform_pool,
            model_uniform_pool_capacity: model_uniform_count,
            model_uniform_scratch: Vec::new(),
            model_uniform_bind_groups,
            next_model_uniform_slot: 0,
            current_vp_matrix: IDENTITY_MAT4,
            current_view_matrix: IDENTITY_MAT4,
            current_proj_matrix: IDENTITY_MAT4,
            current_proj_matrix_unjittered: IDENTITY_MAT4,
            current_inv_proj_matrix: IDENTITY_MAT4,
            current_inv_vp_matrix: IDENTITY_MAT4,
            current_camera_pos: [0.0, 0.0, 0.0],
            // Deck at 420 m, ~285 m puffs, 8 m/s. Shadow strength OFF by
            // default — opting a world's ground into the clouds is a look
            // decision, and silently darkening every existing game's terrain
            // is not the engine's call to make.
            cloud_params: [0.0, 420.0, 0.0035, 8.0],
            weather_params: [-1.0, 0.0, 0.0, 0.0],
            shadow_caster_tf: std::collections::HashSet::new(),
            foliage_wind: std::collections::HashMap::new(),
            sheet_transmission: std::collections::HashMap::new(),
            foliage_shadow_motion: false,
            uniform_3d_layout,
            render_mode: RenderMode::ScreenSpace,
            pending_skin_groups: Vec::with_capacity(8),
            frame_joint_data: Vec::with_capacity(256),
            pending_skin_groups_prev: Vec::with_capacity(8),
            frame_joint_data_prev: Vec::with_capacity(256),
            skin_unkeyed_previous: Vec::new(),
            skin_unkeyed_current: Vec::new(),
            skin_unkeyed_previous_count: 0,
            skin_unkeyed_slot: 0,
            skin_motion_epoch: 0,
            skin_prev_palettes: std::collections::HashMap::new(),
            model_skin_scale: 1.0,
            clear_color: gpu::Color::BLACK,
            custom_pipelines: Vec::new(),
            shadow_map,
            screenshot_requested: false,
            screenshot_data: None,
            pending_screenshot_path: None,
            pending_quality_capture_dir: None,
            pending_mrt_capture_dir: None,
            rt_color_view: None,
            rt_depth_view: None,
            rt_depth_texture: None,
            rt_width: 0,
            rt_height: 0,
            split: Default::default(),
            sky_texture: None,
            sky_bind_group: None,
            sky_uniform_buffer,
            sky_pipeline,
            sky_bind_group_layout,
            sky_sampler,
            procedural_sky_enabled: false,
            sun_direction: [0.0, 1.0, 0.0],
            sun_intensity: 1.0,
            sun_rebake: Default::default(),
            rayleigh_density: 1.0,
            aerial_strength: 1.0,
            mie_density: 1.0,
            ground_albedo: 0.1,
            sky_view_dirty: true,
            _sky_view_lut_texture: sky_view_lut_texture,
            _sky_view_lut_view: sky_view_lut_view,
            sky_view_compute_pipeline,
            _sky_view_compute_bgl: sky_view_compute_bgl,
            sky_view_uniform_buffer,
            sky_view_compute_bind_group,
            procedural_sky_pipeline,
            _procedural_sky_bgl: procedural_sky_bgl,
            procedural_sun_uniform_buffer,
            procedural_sky_bind_group,
            procedural_ibl_pipeline,
            _procedural_ibl_bgl: procedural_ibl_bgl,
            procedural_ibl_uniform_buffer,
            procedural_ibl_bind_group,
            procedural_sky_equirect_texture,
            procedural_sky_equirect_full_view,
            procedural_sky_equirect_mip0_view,
            procedural_env_diffuse_texture,
            procedural_env_diffuse_view,
            procedural_prefilter_bind_group,
            lighting_bg_is_procedural: false,
            transmittance_lut_cpu: transmittance_pixels,
            sun_shaft_color_user_override: false,
            aerial_perspective_pipeline,
            _aerial_perspective_bgl: aerial_perspective_bgl,
            aerial_perspective_uniform_buffer,
            aerial_perspective_bind_group,
            _aerial_perspective_texture: aerial_perspective_texture,
            aerial_perspective_view,
            aerial_perspective_sampler,
            env_diffuse_texture: None,
            scene_pipeline,
            prewarm_signature: u64::MAX,
            prewarming: Default::default(),
            scene_transparent_pipeline,
            scene_transparent_double_sided_pipeline,
            scene_transparent_reactive_pipeline: None,
            scene_transparent_reactive_double_sided_pipeline: None,
            scene_weighted_transparent_pipeline: None,
            scene_weighted_transparent_double_sided_pipeline: None,
            weighted_transparency_resolve_pipeline: None,
            weighted_transparency_reactive_resolve_pipeline: None,
            weighted_transparency_resolve_layout: None,
            weighted_transparency_resolve_bind_group: None,
            weighted_transparency_resolve_bind_group_key: None,
            transparency_composition_preference:
                TransparencyCompositionPreference::from_environment(),
            weighted_transparency_active: false,
            temporal_reactive_active: false,
            transmitted_shadow_resources: None,
            transmitted_shadows_active: false,
            scene_refractive_pipeline: None,
            scene_refractive_double_sided_pipeline: None,
            scene_refractive_uv1_pipeline: None,
            scene_refractive_uv1_double_sided_pipeline: None,
            scene_refractive_reactive_pipeline: None,
            scene_refractive_reactive_double_sided_pipeline: None,
            scene_refractive_reactive_uv1_pipeline: None,
            scene_refractive_reactive_uv1_double_sided_pipeline: None,
            #[cfg(not(fold_scene_inputs))]
            scene_refractive_inputs_layout: None,
            #[cfg(not(fold_scene_inputs))]
            scene_refractive_inputs_bg: None,
            #[cfg(not(fold_scene_inputs))]
            scene_refractive_inputs_cache: Default::default(),
            #[cfg(not(fold_scene_inputs))]
            scene_refractive_reflection_params_buffer: None,
            refractive_reflections_active: false,
            scene_depth_pipeline,
            scene_depth_opaque_pipeline,
            #[cfg(not(target_arch = "wasm32"))]
            scene_depth_visibility_pipeline,
            detailed_surface: false,
            alternate_surface_passes: surface_profile::SurfacePasses {
                opaque: scene_pipeline_full,
                prepassed: scene_pipeline_prepassed_full,
                transparent: scene_transparent_pipeline_full,
                double_sided: scene_transparent_double_sided_pipeline_full,
                compose: scene_compose_pipeline_full,
                composite: composite_pipeline_full,
            },
            surface_profiles: Default::default(),
            skin_profiles: Default::default(),
            skin_scattering,
            character_tile_pipelines: None,
            character_shadows: Default::default(),
            scene_pipeline_prepassed,
            scene_node_depth_pipeline,
            scene_node_pipeline_prepassed,
            froxel,
            scene_material_layout,
            scene_sheen_albedo_lut: None,
            scene_layered_pbr_resources: None,
            scene_iridescence_ssr_resources: None,
            iridescence_ssr_active: false,
            scene_layered_refractive_resources: None,
            scene_refractive_material_layout: None,
            imported_refraction_enabled,
            _scene_env_default_texture: scene_env_default_texture,
            scene_env_default_view,
            env_sampler,
            lighting_layout,
            _brdf_lut_texture: brdf_lut_texture,
            brdf_lut_view,
            brdf_lut_sampler,
            _atmosphere_transmittance_texture: atmosphere_transmittance_texture,
            atmosphere_transmittance_view,
            _atmosphere_multi_scattering_texture: atmosphere_multi_scattering_texture,
            atmosphere_multi_scattering_view,
            atmosphere_lut_sampler,
            prefilter_pipeline,
            prefilter_diffuse_pipeline,
            prefilter_layout,
            prefilter_uniform_buffer,
            _default_normal_texture: default_normal_tex,
            default_normal_view,
            material_system,
            transient_pool,
            frame_plan_cache,
            last_frame_plan: None,
            dumped_frame_plans: std::collections::HashSet::new(),
            impulse_field,
            planar_probes: Vec::new(),
            reflect_scene_pipeline: None,
            reflect_model_buf: None,
            reflect_model_bg: None,
            reflect_light_buf: None,
            reflect_light_bg: None,
            planar_probe_view_buffers: Vec::new(),
            planar_probe_view_bgs: Vec::new(),
            material_hot_reload,
            post_passes: Vec::new(),
            post_frame_index: 0,
            overlay_2d_drawn: false,
            composite_ldr_rt_a: None,
            composite_ldr_rt_a_view: None,
            composite_ldr_rt_b: None,
            composite_ldr_rt_b_view: None,
            post_pass_depth_sampler,
        };

        // The targets above are sized to the full surface, but the pass
        // chain runs at `render_extent()` (surface * render_scale, 0.75 by
        // default) and `resize` is the only thing that reconciles the two.
        // Run it once here rather than trusting the host to: every
        // `attach_engine` platform (macOS/iOS/tvOS/Linux/Android) resizes
        // only when the OS size *changes*, so it never fires on frame 1 —
        // those hosts rendered against targets that ignored render_scale,
        // dropping post-FX and failing the depth-snapshot copy outright
        // with a scene-reading translucent material in view.
        let (pw, ph) = (
            renderer.surface_config.width,
            renderer.surface_config.height,
        );
        let (lw, lh) = (renderer.logical_width, renderer.logical_height);
        renderer.resize(pw, ph, lw, lh);
        renderer
    }

    /// Q1: Set up a render target override. The next end_frame will render to
    /// this texture view instead of the surface. Call end_texture_mode to clear.
    pub fn begin_texture_mode(&mut self, texture: &gpu::Texture, width: u32, height: u32) {
        let color_view = texture.create_view(&gpu::TextureViewDescriptor::default());
        let depth_tex = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("rt_depth"),
            size: gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Depth32Float,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&gpu::TextureViewDescriptor::default());
        self.rt_color_view = Some(color_view);
        self.rt_depth_view = Some(depth_view);
        self.rt_depth_texture = Some(depth_tex);
        self.rt_width = width;
        self.rt_height = height;
    }

    /// Q1: Create a render texture and register it for sampling via drawTexture.

    /// Q1: Clear the render target override.
    pub fn end_texture_mode(&mut self) {
        self.rt_color_view = None;
        self.rt_depth_view = None;
        self.rt_depth_texture = None;
        self.rt_width = 0;
        self.rt_height = 0;
    }

    // Lifecycle

    /// Resize the swapchain and all post-process render targets.
    // Debug accessors for diagnosing draw call issues
    pub fn vertices_2d_count(&self) -> usize {
        self.vertices_2d.len()
    }
    pub fn indices_2d_count(&self) -> usize {
        self.indices_2d.len()
    }
    pub fn draw_calls_2d_count(&self) -> usize {
        self.draw_calls_2d.len()
    }
    pub fn texture_count(&self) -> usize {
        self.texture_bind_groups.len()
    }
    pub fn texture_sizes_debug(&self) -> Vec<(u32, u32)> {
        self.texture_sizes.clone()
    }

    /// `width`/`height` are PHYSICAL pixels (the actual GPU surface).
    /// `logical_width`/`logical_height` are the points size reported to
    /// user code via `screenWidth`/HUD — on non-HiDPI platforms they
    /// match the physical size.
    /// Render-pass extent used by main_hdr + scene_compose, computed
    /// from `render_scale`. At 0.5 this is half the surface size and
    /// the TAA pass (or upscale pass) brings it back to the full
    /// surface for composite; at 1.0 it matches the surface.
    /// EN-046 — set the output (swapchain) scale. See the field docs: this is the
    /// only knob that touches the fixed cost of the TSR upscale and the final
    /// composite, which is what actually dominates a 4K frame.
    ///
    /// Re-applies immediately against the last known window size.
    pub fn set_output_scale(&mut self, scale: f32) {
        let s = scale.clamp(0.25, 1.0);
        if (s - self.output_scale).abs() < 1e-4 {
            return;
        }
        // Before the platform's first resize the surface IS the native size.
        if self.native_width == 0 || self.native_height == 0 {
            self.native_width = self.surface_config.width;
            self.native_height = self.surface_config.height;
        }
        self.output_scale = s;
        let (w, h) = (self.native_width, self.native_height);
        let (lw, lh) = (self.logical_width, self.logical_height);
        if w > 0 && h > 0 {
            self.resize(w, h, lw, lh);
        }
    }

    pub fn output_scale(&self) -> f32 {
        self.output_scale
    }

    pub fn render_extent(&self) -> (u32, u32) {
        // one view's size while split (split_views.rs); the surface otherwise
        let (sw, sh) = self.pipeline_size();
        let (sw, sh) = (sw as f32, sh as f32);
        // SH-055 — floor lowered from 0.5 to 0.15. On a weak mobile GPU (Adreno
        // 618) the full-screen terrain/material fill in main_hdr_pass is the
        // frame cost, and 0.5 was too high a floor to reach a playable rate;
        // TSR still reconstructs (softer, but a real trade the caller opts into).
        let s = self.render_scale.clamp(0.15, 1.0);
        (
            ((sw * s).round() as u32).max(1),
            ((sh * s).round() as u32).max(1),
        )
    }

    /// What a platform calls every frame with the window's current size: resizes
    /// only if that differs from the size last recorded.
    ///
    /// Platforms used to make that decision themselves by comparing the window
    /// with the SURFACE (`physical_width`). Below an output scale of 1 those
    /// never agree, so every platform resized on every frame: all render
    /// targets rebuilt per frame and the temporal history cut each time, which
    /// is why a lower output resolution measured SLOWER than native (30 ms
    /// against 25 in the shooter). The window is compared with the window here.
    pub fn window_resized(
        &mut self,
        width: u32,
        height: u32,
        logical_width: u32,
        logical_height: u32,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        // Before the first call the surface is the window, unscaled.
        let (native_w, native_h) = if self.native_width == 0 {
            (self.surface_config.width, self.surface_config.height)
        } else {
            (self.native_width, self.native_height)
        };
        if width != native_w
            || height != native_h
            || logical_width.max(1) != self.logical_width
            || logical_height.max(1) != self.logical_height
        {
            self.resize(width, height, logical_width, logical_height);
        }
    }

    /// Rebuild for a window of this size, unconditionally. Records the native
    /// size, then applies `output_scale` on top of it.
    pub fn resize(&mut self, width: u32, height: u32, logical_width: u32, logical_height: u32) {
        if width > 0 && height > 0 {
            self.native_width = width;
            self.native_height = height;
        }
        let s = self.output_scale.clamp(0.25, 1.0);
        let width = (((width as f32) * s).round() as u32).max(1);
        let height = (((height as f32) * s).round() as u32).max(1);
        if width > 0 && height > 0 {
            // Cascade fit depends on the projection aspect ratio, so a
            // resize can shift the VPs even with the camera stationary.
            // Force a re-render next frame.
            self.shadow_map.invalidate();
            // A size/aspect transition also invalidates the coordinate domain
            // of every motion producer. TAA images were already recreated
            // below, but retaining immediate previous positions made the seed
            // frame report false velocity and select a different native
            // reconstruction phase. Treat resize as a temporal camera cut:
            // immediate vertices seed now; retained/skinned owners are pinned
            // when begin_mode_3d consumes this pending cut.
            self.immediate_motion.reset();
            self.temporal_camera_cut_pending = true;
            self.surface_config.width = width;
            self.surface_config.height = height;
            self.logical_width = logical_width.max(1);
            self.logical_height = logical_height.max(1);
            match &self.surface {
                Some(surface) => surface.configure(&self.device, &self.surface_config),
                None => {
                    // Recreate the offscreen target at the new size.
                    self.headless_target =
                        Some(self.device.create_texture(&gpu::TextureDescriptor {
                            label: Some("headless_swapchain"),
                            size: gpu::Extent3d {
                                width: self.surface_config.width,
                                height: self.surface_config.height,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: gpu::TextureDimension::D2,
                            format: self.output_format,
                            usage: gpu::TextureUsages::RENDER_ATTACHMENT
                                | gpu::TextureUsages::COPY_SRC
                                | gpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                        }));
                }
            }

            // Split screen: the output-resolution targets below are one
            // view's size (the surface itself stays the window's).
            let (width, height) = self.pipeline_size();

            // Render-resolution RTs (G-buffer + composed), sized to
            // `surface * render_scale`. TAA (or the upscale pass)
            // brings the composed_rt back to full surface; the rest
            // of the post-FX chain (DoF/MB/SSS) and composite stay
            // at full surface.
            let (rw, rh) = self.render_extent();

            // Drop every cache that owns a render-target view before replacing
            // those views. Source/history indices select distinct cache slots.
            self.composite_bind_group_cache = std::array::from_fn(|_| None);
            self.exposure_bind_group_cache = std::array::from_fn(|_| None);
            self.scene_compose_bind_group_cache = std::array::from_fn(|_| None);
            self.volumetric_fog.drop_target_bindings();
            self.skin_scattering.drop_target_bindings();
            self.ssr_temporal_bind_group_cache = [None, None];
            self.taa_bind_group_cache = [None, None];
            self.taa_reactive_bind_group_cache = [None, None];
            self.taa_reactive_bind_group_cache_keys = [None, None];
            self.upscale_bind_group_cache = [None, None, None];
            self.dof_bind_group_cache = std::array::from_fn(|_| None);
            self.motion_blur_bind_group_cache = std::array::from_fn(|_| None);
            self.sss_bind_group_cache = std::array::from_fn(|_| None);
            self.cas_bind_group_cache = std::array::from_fn(|_| None);
            for post_pass in self.post_passes.iter_mut() {
                post_pass.bind_group_cache = [None, None];
            }

            let (dt, dv) = create_depth_texture(&self.device, rw, rh);
            self.depth_texture = dt;
            self.depth_view = dv;
            let (overlay_dt, overlay_dv) = create_depth_texture(&self.device, rw, rh);
            self.overlay_depth_texture = overlay_dt;
            self.overlay_depth_view = overlay_dv;
            let (hdr_t, hdr_v) = create_hdr_rt(&self.device, rw, rh);
            self.hdr_rt_texture = hdr_t;
            self.hdr_rt_view = hdr_v;
            self.skin_scattering.resize(&self.device, rw, rh);
            let (mat_t, mat_v) = create_material_rt(&self.device, rw, rh);
            self.material_rt_texture = mat_t;
            self.material_rt_view = mat_v;
            let (alb_t, alb_v) = create_albedo_rt(&self.device, rw, rh);
            let (cmp_t, cmp_v) = create_composed_rt(&self.device, rw, rh);
            self.composed_rt_texture = cmp_t;
            self.composed_rt_view = cmp_v;
            self.albedo_rt_texture = alb_t;
            self.albedo_rt_view = alb_v;
            // The screen-space stack (bloom, GTAO, HiZ pyramid, SSR, SSGI,
            // probe grid) reads render-resolution inputs (depth/normals/HDR)
            // and is consumed by UV sampling, so it lives at RENDER
            // resolution too. Building it surface-sized (the old behaviour)
            // made GTAO/bloom cost the same at render_scale 0.5 as at 1.0 —
            // ~4 ms/frame of pure waste at 4K output.
            let (bt, bm, bf) = create_bloom_chain(&self.device, rw, rh, BLOOM_MIP_COUNT);
            self.bloom_chain_textures = bt;
            self.bloom_mip_views = bm;
            self.bloom_full_view = bf;
            self.rebuild_bloom_pass_resources();
            let (st, sv) = create_ssao_rt(&self.device, rw, rh);
            self.ssao_rt_texture = st;
            self.ssao_rt_view = sv;
            let (sht, shv) = create_ssao_history_textures(&self.device, rw, rh);
            self.ssao_history_textures = sht;
            self.ssao_history_views = shv;
            self.ssao_history_idx = 0;
            self.ssao_history_frame = 0;
            let (sbt, sbv) = create_ssao_blur_rt(&self.device, rw, rh);
            self.ssao_blur_rt_texture = sbt;
            self.ssao_blur_rt_view = sbv;
            let (hiz_t, hiz_v) = create_linear_depth_hiz_chain(&self.device, rw, rh);
            self.hiz_textures = hiz_t;
            self.hiz_views = hiz_v;
            #[cfg(feature = "models3d")]
            self.invalidate_registered_virtual_hiz(true);
            self.rebuild_platform_upscaler(width, height, rw, rh);
            self.recreate_taa_targets(width, height, rw, rh);
            let (sr_t, sr_v) = create_ssr_rt(&self.device, rw, rh);
            self.ssr_rt_texture = sr_t;
            self.ssr_rt_view = sr_v;
            let (ssr_ht, ssr_hv) = create_ssr_history_textures(&self.device, rw, rh);
            self.ssr_history_textures = ssr_ht;
            self.ssr_history_views = ssr_hv;
            self.ssr_history_idx = 0;
            self.ssr_history_valid = false;
            let (ssgi_t, ssgi_v) = create_ssgi_rt(&self.device, rw, rh);
            self.ssgi_rt_textures = ssgi_t;
            self.ssgi_rt_views = ssgi_v;
            // Ticket 007a: rebuild the probe grid + 3D radiance textures
            // whenever the render size changes. Probe count scales with
            // half-res resolution, so the header buffer is resized too.
            let (pg_w, pg_h) = probe_grid_dims(rw, rh);
            self.probe_grid_w = pg_w;
            self.probe_grid_h = pg_h;
            let (ptr, pvr) = create_probe_trace_tex(&self.device, rw, rh);
            self.probe_trace_tex = ptr;
            self.probe_trace_view = pvr;
            let (pht, phv) = create_probe_history_textures(&self.device, rw, rh);
            self.probe_history_textures = pht;
            self.probe_history_views = phv;
            self.probe_history_idx = 0;
            self.probe_frame_index = 0;
            self.probe_history_valid = false;
            let (_, probe_world_cache_offset, probe_world_cache_bytes, _) =
                probe_storage_buffer_layout(pg_w * pg_h, self.hw_rt_enabled);
            self.probe_header_buffer = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("probe_header_buffer"),
                size: probe_world_cache_offset + probe_world_cache_bytes,
                // COPY_SRC is capture/diagnostic-only.
                usage: gpu::BufferUsages::STORAGE
                    | gpu::BufferUsages::COPY_DST
                    | gpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.probe_world_cache_signature = 0;
            let (dof_t, dof_v) = create_dof_rt(&self.device, width, height);
            self.dof_rt_texture = dof_t;
            self.dof_rt_view = dof_v;
            // velocity is the 3rd MRT of main_hdr — must match the
            // render-resolution RTs above.
            let (vel_t, vel_v) = create_velocity_rt(&self.device, rw, rh);
            self.velocity_rt_texture = vel_t;
            self.velocity_rt_view = vel_v;
            let (mb_t, mb_v) = create_dof_rt(&self.device, width, height);
            self.motion_blur_rt_texture = mb_t;
            self.motion_blur_rt_view = mb_v;
            let (sss_t, sss_v) = create_sss_rt(&self.device, width, height);
            self.sss_rt_texture = sss_t;
            self.sss_rt_view = sss_v;
            let (up_t, up_v) = self.create_upscale_rt(width, height);
            self.upscale_rt_texture = up_t;
            self.upscale_rt_view = up_v;
            let (cas_t, cas_v) = create_dof_rt(&self.device, width, height);
            self.cas_rt_texture = cas_t;
            self.cas_rt_view = cas_v;

            // Invalidate bind-group caches that reference any of the
            // RT views we just recreated.
            self.ssao_bg_cache = [None, None];
            self.ssao_blur_bg_cache = None;
            self.ssr_bg_cache = None;
            self.ssr_layered_bg_cache = None;
            self.scene_iridescence_ssr_resources = None;
            self.iridescence_ssr_active = false;
            self.probe_place_bg_cache = None;
            self.probe_trace_bg_cache = [None, None];
            // V3 — HW + SDF trace BGs reference the prev-frame
            // probe history view too, so invalidate on history
            // resize.
            self.probe_trace_hw_bg_cache = [None, None];
            self.probe_trace_sdf_bg_cache = [None, None];
            self.probe_temporal_bg_cache = [None, None];
            self.probe_resolve_bg_cache = [None, None];
            // PT-1 — the BGs reference hdr_rt/depth views and the
            // accumulation buffers are per-pixel-sized; both die with
            // the old extent. Same for the à-trous scratch + bgs.
            self.pt_bg = [None, None];
            self.pt_accum_buffers = [None, None];
            self.pt_moments_buffers = [None, None];
            self.pt_resv_buffers = [None, None];
            self.pt_accum_count = 0;
            self.pt_atrous_scratch = None;
            self.pt_atrous_scratch2 = None;
            self.pt_atrous_bgs = [
                [None, None, None, None, None, None],
                [None, None, None, None, None, None],
            ];
            if let Some(resources) = self.transmitted_shadow_resources.as_mut() {
                resources.invalidate_resolve_bind_group();
            }
            self.hiz_linearize_bg_cache = None;
            self.occlusion.invalidate_bindings();
            for slot in self.hiz_downsample_bg_cache.iter_mut() {
                *slot = None;
            }

            // EN-017 V2 — keep both LDR ping-pong intermediates in
            // lockstep with the swapchain. Each slot is allocated
            // lazily (A on first add, B on the second), so titles
            // without a post-pass pay zero memory and titles with one
            // pass only pay for slot A.
            if self.composite_ldr_rt_a.is_some() {
                let (t, v) = post_pass::create_composite_ldr_rt(
                    &self.device,
                    width,
                    height,
                    self.output_format,
                );
                self.composite_ldr_rt_a = Some(t);
                self.composite_ldr_rt_a_view = Some(v);
            }
            if self.composite_ldr_rt_b.is_some() {
                let (t, v) = post_pass::create_composite_ldr_rt(
                    &self.device,
                    width,
                    height,
                    self.output_format,
                );
                self.composite_ldr_rt_b = Some(t);
                self.composite_ldr_rt_b_view = Some(v);
            }
        }
    }

    pub fn set_clear_color(&mut self, r: f64, g: f64, b: f64, a: f64) {
        self.clear_color = gpu::Color {
            r: r / 255.0,
            g: g / 255.0,
            b: b / 255.0,
            a: a / 255.0,
        };
    }

    /// Set the multiplier applied to every env-map sample (sky pass +
    /// IBL diffuse + IBL specular). Defaults to 1.0. Storing in the
    /// lighting uniform's camera_pos.w avoids a new bind point.
    /// Bloom additive intensity (0 = off, 0.04 = default, 1.0 = very
    /// strong). Affects only pixels above the HDR threshold (1.0
    /// luminance), so dim scenes look unchanged regardless of value.
    pub fn set_bloom_intensity(&mut self, intensity: f32) {
        self.bloom_intensity = intensity.max(0.0);
    }

    /// SSAO strength (0 = off, 1 = default, ≥3 = stylized). Always
    /// works since SSAO darkens crevices regardless of HDR levels.
    pub fn set_ssao_strength(&mut self, strength: f32) {
        self.ssao_strength = strength.max(0.0);
    }

    /// SSAO sample radius in WORLD-SPACE METERS (default 2.0). The shader
    /// converts it to a per-pixel screen radius (scaled by depth) and caps
    /// that at 0.05 of the viewport, so a large world radius still stays a
    /// local contact term rather than a scene-wide dimming wash.
    pub fn set_ssao_radius(&mut self, radius: f32) {
        self.ssao_radius = radius.max(0.0001);
    }

    // EN-012 V2 — SSAO backface half-strength on two-sided foliage:
    // status = DEFERRED, requires ABI v3 RFC.
    //
    // The ticket asks for "half-strength SSAO on backfaces of two-sided
    // foliage" so leaves don't go pure black when the camera sees the
    // unlit side. The clean fix needs per-fragment data that doesn't
    // exist in the G-buffer today:
    //   OpaqueOut writes hdr (loc 0), material vec2 (loc 1), velocity
    //   vec2 (loc 2), albedo vec4 (loc 3). None carries an
    //   isFrontFace bit or a shading_model id that the SSAO compute
    //   could read.
    //
    // Three viable design paths (V3 RFC needs to pick one):
    //
    // 1. Add @location(4) flags: u32 to OpaqueOut. ABI v3 bump. Every
    //    opaque material shader (built-in + game) re-emits to write
    //    flags = (is_foliage as u32) | (is_subsurface as u32 << 1).
    //    SSAO compute samples flags, halves on bit 0.
    //    Cost: 1 extra G-buffer attachment (~rgba8 = 4 bpp at 1080p =
    //    ~8 MB). Cleanest data model.
    //
    // 2. Steal the unused alpha channel of `albedo` (loc 3) — the
    //    "for SSGI bounce colour" channel comment confirms it's
    //    currently unused. Pack shading_model into albedo.a as
    //    f32 (0.0=lit, 0.5=foliage, 1.0=subsurface). No ABI bump.
    //    Cost: locks albedo.a forever. Pragmatic.
    //
    // 3. Stencil-based: opaque foliage materials get a stencil-write
    //    pipeline state (currently unused in the engine). SSAO
    //    compute samples the depth-stencil texture and reads the
    //    stencil bit. No G-buffer change. Cost: every material
    //    pipeline now has stencil state; SSAO needs a depth-stencil
    //    sample binding.
    //
    // Workaround until V3 lands: games with heavy foliage can call
    // `set_ssao_strength(0.5)` globally before drawing foliage-heavy
    // scenes. Coarse but works.
    //
    // Tracking: unblocked once the engine commits to a G-buffer ABI
    // v3 (which would also let us land #2's `flags` channel for
    // motion-blur masking, decals, and other "per-pixel material
    // intent" use cases that keep coming up).

    /// Set the global wind field exposed to shaders via `frame.wind`.
    /// Used by foliage / cloth materials. Direction is (dir_x, dir_z)
    /// in the XZ plane and need not be normalised — the shader-side
    /// magnitude scales effective amplitude. `amplitude` is the
    /// displacement scale (~0.1 m for grass), `frequency` is in Hz.
    pub fn set_wind(&mut self, dir_x: f32, dir_z: f32, amplitude: f32, frequency: f32) {
        self.wind = [dir_x, dir_z, amplitude, frequency];
    }

    /// Mark a cached model as foliage, so the scene (and optionally shadow) pass
    /// bends it in the wind. `amount` scales the whole effect: ~1.0 for a tree,
    /// smaller for a stiff shrub, 0 to turn it off again.
    ///
    /// The wind is hierarchical (`common/foliage_wind.wgsl`) — trunk bend,
    /// branch sway, leaf flutter — and the layer weights come from where each
    /// vertex sits relative to the model origin, so nothing needs authoring into
    /// the mesh. Direction/strength/rate come from [`Renderer::set_wind`].
    ///
    /// Before this the engine swayed alpha-cut materials only, which meant leaf
    /// cards fluttered and every trunk stood perfectly rigid.
    /// Opt-in: mark a cached model as a thin woven sheet (an awning, a cloth on a line) that lets `amount` (0 .. 1) of the
    /// sun on its far side through, diffusely, by its weave's thickness (the metal-rough map's red channel: 0 a gap, 1 a
    /// crossing or a seam). Only alpha-tested or opaque static draws of the model; 0 removes it (opaque as before).
    pub fn set_model_sheet_transmission(&mut self, handle_bits: u64, amount: f32) {
        if !(amount > 0.0) {
            self.sheet_transmission.remove(&handle_bits);
        } else {
            self.sheet_transmission.insert(handle_bits, amount.min(1.0));
        }
    }

    pub fn set_model_foliage_wind(&mut self, handle_bits: u64, amount: f32) {
        if amount <= 0.0 {
            self.foliage_wind.remove(&handle_bits);
        } else {
            self.foliage_wind.insert(handle_bits, amount);
        }
    }

    /// Let foliage sway in the SHADOW pass as well, so a bending tree and its
    /// shadow bend together and the canopy dapple actually moves.
    ///
    /// Off by default because it is not free: a caster that moves every frame
    /// cannot reuse the cached static shadow depth, so every tree re-renders
    /// into every cascade, every frame. Turn it on if the frame budget allows.
    pub fn set_foliage_shadow_motion(&mut self, on: bool) {
        self.foliage_shadow_motion = on;
    }

    /// Cloud deck — the clouds the sky draws and the shadows they cast, from one
    /// field (`common/clouds.wgsl`).
    ///
    /// `strength` is the only argument most callers need: 0 (the default) means
    /// the world ignores the clouds and only the sky shows them; ~0.45 dims a
    /// shadowed surface to a bit over half its direct sunlight, which is about
    /// right for a bright day. It multiplies DIRECT sun only — a cloud blocks the
    /// sun, it does not stop the sky from being blue.
    ///
    /// `deck_height` and `feature_scale` are NOT independent knobs for "cloud size
    /// overhead" and "shadow size underfoot" — they are the same cloud seen from
    /// two directions. Raising the deck makes the puffs look smaller overhead
    /// without changing their shadows; lowering `feature_scale` makes the clouds
    /// themselves bigger, both above and below. That coupling is the feature.
    ///
    /// Drift direction comes from [`Renderer::set_wind`], so the deck travels the
    /// way the foliage beneath it is leaning.
    /// The weather, as two numbers every part of the picture reads: how much
    /// of the sky the cloud deck fills (0 a clear day, 1 a closed overcast)
    /// and how wet surfaces are (0 to 1). A negative cover returns to the
    /// fair-weather deck of a renderer that never set any weather.
    pub fn set_weather(&mut self, cloud_cover: f32, wetness: f32) {
        let cover = if cloud_cover < 0.0 {
            -1.0
        } else {
            cloud_cover.min(1.0)
        };
        self.weather_params[0] = cover;
        self.weather_params[1] = wetness.clamp(0.0, 1.0);
    }

    pub fn set_cloud_shadows(
        &mut self,
        strength: f32,
        deck_height: f32,
        feature_scale: f32,
        drift_speed: f32,
    ) {
        self.cloud_params = [
            strength.clamp(0.0, 1.0),
            deck_height.max(1.0),
            feature_scale.max(1e-6),
            drift_speed,
        ];
    }

    /// Set the 3D camera's near and far clip planes (used from the next
    /// begin_mode_3d). Depth precision depends on the near plane: at 15 units
    /// from the camera, near 0.01 resolves only about a millimetre. Changing
    /// them invalidates temporal history, so it only happens on a change.
    pub fn set_camera_clip_planes(&mut self, near: f32, far: f32) {
        if !(near > 0.0) || !(far > near * 1.0001) || !far.is_finite() {
            return;
        }
        if (near - self.camera_near).abs() > f32::EPSILON
            || (far - self.camera_far).abs() > f32::EPSILON * far
        {
            self.camera_near = near;
            self.camera_far = far;
            self.taa_history_valid = false;
        }
    }

    /// Toggle TAA on/off. Resolution is an independent quality control:
    /// this never changes `render_scale` or reallocates render targets.
    pub fn set_taa_enabled(&mut self, enabled: bool) {
        if enabled != self.taa_enabled {
            self.taa_enabled = enabled;
            self.taa_current_idx = 0;
            self.taa_frame_index = 0;
            self.taa_history_valid = false;
            self.taa_history_written = false;
        }
    }

    /// Set the render-resolution multiplier explicitly. Clamped to
    /// [0.15, 1.0]. Triggers a resize so render-res intermediates
    /// pick up the new extent.
    pub fn set_render_scale(&mut self, scale: f32) {
        let s = scale.clamp(0.15, 1.0); // SH-055 — see render_extent()
        if (s - self.render_scale).abs() > 1e-4 {
            self.render_scale = s;
            self.taa_frame_index = 0;
            // resize() takes the WINDOW's size and applies output_scale itself. Handing it the
            // already scaled surface made every render-scale change below an output scale of 1
            // shrink the surface once more (0.5 output: 1080p, then 540p, then 270p).
            let (w, h) = if self.native_width > 0 && self.native_height > 0 {
                (self.native_width, self.native_height)
            } else {
                (self.surface_config.width, self.surface_config.height)
            };
            self.resize(w, h, self.logical_width, self.logical_height);
        }
    }

    /// Upscale filter when `render_scale < 1.0 && !taa_enabled`.
    /// 0 = bilinear (cheap, soft), 1 = Catmull-Rom (sharper, default).
    pub fn set_upscale_mode(&mut self, mode: u32) {
        self.upscale_mode = if mode > 1 { 1 } else { mode };
    }

    /// CAS sharpen strength. 0 = off (default, pass skipped),
    /// 0.3 = subtle, 0.6 = punchy, 1.0 = max. Clamped to [0, 1].
    pub fn set_cas_strength(&mut self, strength: f32) {
        self.cas_strength = strength.clamp(0.0, 1.0);
    }

    /// Current render-resolution multiplier in [0.5, 1.0].
    pub fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// Whether path tracing can run at all on this device: it needs the
    /// same hardware ray query + TLAS the Lumen HW trace uses.
    pub fn pt_supported(&self) -> bool {
        self.hw_rt_enabled
    }

    /// Whether the current frame should path-trace instead of running
    /// the raster GI stack: a non-zero requested mode AND the hardware
    /// to honour it. There is deliberately no software fallback — a
    /// software path tracer would be seconds per frame, which is worse
    /// than useless in every mode we ship.
    pub fn pt_active(&self) -> bool {
        self.pt_mode > 0 && self.pt_supported()
    }

    /// Whether the path tracer replaced THIS frame's scene colour.
    /// Distinct from `pt_active()`: in progressive mode the kernel
    /// leaves the raster frame on screen until a few samples have
    /// accumulated, and those frames still need SSGI/SSR. Valid only
    /// after the "pt" graph node has run for the frame (SSR/SSGI/
    /// compose all schedule after it).
    fn pt_owns_frame(&self) -> bool {
        self.pt_active() && self.pt_wrote_frame
    }

    /// Ticket 013 — rasterise every pending mesh card into its
    /// assigned atlas slot. Called once per frame before the HW probe
    /// trace samples the atlas. Drains `scene.pending_card_captures`;
    /// subsequent frames with no new meshes are free.
    fn capture_pending_mesh_cards(
        &mut self,
        scene: &mut crate::scene::SceneGraph,
        encoder: &mut gpu::CommandEncoder,
    ) {
        if scene.pending_card_captures.is_empty() {
            return;
        }
        // Rate-limit: at 6 axes per mesh one encoder fills up after a
        // few hundred render passes (observed hang on Sponza's 405 ×
        // 6 = 2430-pass batch). Drain in chunks and let subsequent
        // frames continue the work — Sponza finishes in a few frames.
        let take = scene
            .pending_card_captures
            .len()
            .min(CARD_CAPTURE_MAX_PER_FRAME);
        let pending: Vec<f64> = scene.pending_card_captures.drain(..take).collect();
        // Card albedo/emissive content changes → the relight gate must
        // re-run even if the lighting itself didn't move.
        self.card_content_version = self.card_content_version.wrapping_add(1);

        // Pre-compute per-slot world-space normals for the whole batch.
        // `slot_meta` is a Vec<[f32;4]> where entry `first_slot + axis`
        // carries the card face's world-space normal (xyz) + unused w.
        // Uploaded in one `queue.write_buffer` after the capture loop
        // so the card-lighting compute pass sees the populated slots.
        let mut slot_meta_updates: Vec<(u32, CardSlotMetaCpu)> = Vec::new();
        let capture_uniform_bg =
            self.device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("card_capture_uniform_bg"),
                layout: &self.card_capture_uniform_layout,
                entries: &[gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                        buffer: &self.card_capture_uniform,
                        offset: 0,
                        size: std::num::NonZeroU64::new(
                            std::mem::size_of::<CardCaptureParams>() as u64
                        ),
                    }),
                }],
            });
        let mut capture_index = 0_u32;
        // Every capture of the frame draws into its own cell of the scratch
        // grid (one row per mesh, one column per axis) inside a single render
        // pass, and the cells are copied to their atlas slots afterwards.
        // One pass and one run of copies per frame replaces a render pass
        // plus a blit per axis: 120 of each at the per-frame budget, which
        // on Metal held about 400 MB of encoder memory while a scene loaded.
        let mut capture_draws: Vec<CardCaptureDraw> =
            Vec::with_capacity(pending.len() * CARD_AXES_PER_MESH as usize);

        for handle in pending {
            let (
                first_slot,
                bmin,
                bmax,
                transform,
                has_tex,
                bc,
                tex_idx,
                has_em,
                em_factor,
                em_idx,
                vb_ptr,
                ib_ptr,
                index_count,
            ) = {
                let Some(node) = scene.nodes.get(handle) else {
                    continue;
                };
                let Some(first_slot) = node.card_first_slot else {
                    continue;
                };
                if first_slot + CARD_AXES_PER_MESH > CARD_MAX_SLOTS {
                    continue;
                }
                let Some(vb) = node.gpu_vb.as_ref() else {
                    continue;
                };
                let Some(ib) = node.gpu_ib.as_ref() else {
                    continue;
                };
                let has_tex = node.material.texture_idx != 0;
                let em_idx = node.material.emissive_texture_idx;
                let has_em = em_idx != 0;
                (
                    first_slot,
                    node.bounds_min,
                    node.bounds_max,
                    node.world_transform(),
                    has_tex,
                    node.material.color,
                    node.material.texture_idx,
                    has_em,
                    node.material.emissive,
                    em_idx,
                    (vb.clone(), node.gpu_vb_layout),
                    ib.clone(),
                    node.gpu_index_count,
                )
            };
            if index_count == 0 {
                continue;
            }

            // Card textures + sampler binding stay the same across all
            // 6 axes, so build the bind groups once per mesh.
            let tex_view = if has_tex && (tex_idx as usize) < self.textures.len() {
                self.textures[tex_idx as usize].create_view(&gpu::TextureViewDescriptor::default())
            } else {
                self.card_capture_fallback_tex
                    .create_view(&gpu::TextureViewDescriptor::default())
            };
            let em_view = if has_em && (em_idx as usize) < self.textures.len() {
                self.textures[em_idx as usize].create_view(&gpu::TextureViewDescriptor::default())
            } else {
                self.card_capture_fallback_tex
                    .create_view(&gpu::TextureViewDescriptor::default())
            };
            let texture_bg = self.device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("card_capture_texture_bg"),
                layout: &self.card_capture_texture_layout,
                entries: &[
                    gpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu::BindingResource::TextureView(&tex_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 1,
                        resource: gpu::BindingResource::Sampler(&self.mesh_card_atlas_sampler),
                    },
                    gpu::BindGroupEntry {
                        binding: 2,
                        resource: gpu::BindingResource::TextureView(&em_view),
                    },
                ],
            });

            for axis in 0..CARD_AXES_PER_MESH {
                let slot = first_slot + axis;

                let ortho_vp = build_card_ortho_v2(axis, bmin, bmax);
                let bc_w = if has_tex { 1.0 } else { 0.0 };
                let em_w = if has_em { 1.0 } else { 0.0 };
                let params = CardCaptureParams {
                    ortho_vp,
                    base_color: [bc[0], bc[1], bc[2], bc_w],
                    emissive: [em_factor[0], em_factor[1], em_factor[2], em_w],
                };
                // Every axis/material capture is encoded into this same command
                // buffer. Queue writes become visible before submission runs,
                // so each pass must own a distinct aligned slice; otherwise all
                // captures read the final axis and final material parameters.
                let uniform_offset = card_capture_uniform_offset(capture_index, axis);
                self.queue.write_buffer(
                    &self.card_capture_uniform,
                    uniform_offset,
                    bytemuck::bytes_of(&params),
                );

                capture_draws.push(CardCaptureDraw {
                    uniform_offset: uniform_offset as u32,
                    texture_bg: texture_bg.clone(),
                    vertex_buffer: vb_ptr.0.clone(),
                    vertex_layout: vb_ptr.1,
                    index_buffer: ib_ptr.clone(),
                    index_count,
                    cell_x: axis * CARD_SLOT_SIZE,
                    cell_y: capture_index * CARD_SLOT_SIZE,
                    slot,
                });

                // Stash the world-space normal for the card-lighting
                // pass. Object-space face normals are axis unit vectors
                // signed by axis index:
                //   0 → +X, 1 → -X, 2 → +Y, 3 → -Y, 4 → +Z, 5 → -Z.
                // Transform by the upper-3×3 of the mesh transform to
                // land in world space.
                let mut n_os = [0.0_f32; 3];
                match axis {
                    0 => n_os[0] = 1.0,
                    1 => n_os[0] = -1.0,
                    2 => n_os[1] = 1.0,
                    3 => n_os[1] = -1.0,
                    4 => n_os[2] = 1.0,
                    _ => n_os[2] = -1.0,
                }
                let t = &transform;
                let nx = t[0][0] * n_os[0] + t[1][0] * n_os[1] + t[2][0] * n_os[2];
                let ny = t[0][1] * n_os[0] + t[1][1] * n_os[1] + t[2][1] * n_os[2];
                let nz = t[0][2] * n_os[0] + t[1][2] * n_os[1] + t[2][2] * n_os[2];
                let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-4);
                slot_meta_updates.push((
                    slot,
                    CardSlotMetaCpu {
                        normal_ws: [nx / len, ny / len, nz / len, axis as f32],
                        aabb_min: [bmin[0], bmin[1], bmin[2], 0.0],
                        aabb_max: [bmax[0], bmax[1], bmax[2], 0.0],
                        transform,
                        normal_transform: card_normal_transform(&transform),
                    },
                ));
            }
            capture_index += 1;
        }
        self.record_card_capture_draws(encoder, &capture_uniform_bg, &capture_draws);

        // Upload the new slot-meta entries in one contiguous batch.
        // Sorting by slot index lets us coalesce adjacent writes, but
        // V1 scatters them — `queue.write_buffer` with one range per
        // entry is fine for the first-frame bulk-populate cost.
        for (slot, meta) in &slot_meta_updates {
            let offset = (*slot as u64) * std::mem::size_of::<CardSlotMetaCpu>() as u64;
            self.queue.write_buffer(
                &self.card_slot_meta_buffer,
                offset,
                bytemuck::cast_slice(&[*meta]),
            );
        }
        // The WSRC HW bake samples the mesh-card albedo/emissive atlases. Card capture is
        // intentionally incremental, so refresh its three amortized cascades
        // once after the final batch instead of rebaking cascade zero on every
        // batch and starving the wider levels.
        if scene.pending_card_captures.is_empty() {
            self.wsrc_built = [false; WSRC_CASCADE_COUNT as usize];
        }
    }

    /// Ticket 022 — drain pending SDF cache writes after the frame's
    /// main submit. Maps each staging buffer in one pass (single
    /// `device.poll(Wait)` covers all of them), unpads the row-aligned
    /// payload back to the tightly-packed on-disk layout, and writes
    /// to the cache. Best-effort throughout: a write failure is
    /// silently ignored — the next cold launch just rebakes.
    pub fn flush_sdf_cache_writes(&mut self) {
        if self.sdf_cache_writes.is_empty() {
            return;
        }
        let entries = std::mem::take(&mut self.sdf_cache_writes);

        // Issue map_async on every buffer up front so a single poll
        // resolves all of them — much cheaper than serially polling
        // per buffer when 8 cold-launch bakes complete in one frame.
        for (_, buf) in &entries {
            let slice = buf.slice(..);
            slice.map_async(gpu::MapMode::Read, |_| { /* polled below */ });
        }
        let _ = self.device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });

        let row_tight = (MESH_SDF_RES * 4) as usize;
        let row_padded = ((MESH_SDF_RES * 4 + 255) & !255) as usize;
        let res = MESH_SDF_RES as usize;

        for (hash, buf) in entries {
            let slice = buf.slice(..);
            let data = slice.get_mapped_range();
            // Strip the wgpu-required row padding back to a tight
            // 32³ × 4-byte payload before storing.
            let mut tight = vec![0u8; res * res * row_tight];
            for z in 0..res {
                for y in 0..res {
                    let src_off = (z * res + y) * row_padded;
                    let dst_off = (z * res + y) * row_tight;
                    tight[dst_off..dst_off + row_tight]
                        .copy_from_slice(&data[src_off..src_off + row_tight]);
                }
            }
            buf.unmap();
            let _ = crate::sdf_cache::store(hash, &tight);
        }
    }

    /// Ticket 013 V2 — re-light every populated card texel from the
    /// scene's directional sun + analytic sky. Runs once per frame
    /// before the HW probe trace reads the radiance atlas. For each
    /// atlas pixel the compute shader looks up its slot's world-space
    /// normal (baked at capture time), reads the albedo texel, and
    /// writes `albedo × (NdotL × sun + NdotUp × sky)` into the
    /// radiance atlas. No shadow-cascade lookup in V2; that's a V3
    /// ticket.
    fn light_mesh_cards(
        &mut self,
        scene: &crate::scene::SceneGraph,
        encoder: &mut gpu::CommandEncoder,
    ) {
        // Skip entirely when no meshes have cards allocated.
        if scene.next_card_slot == 0 {
            return;
        }
        let use_hw = self.hw_rt_enabled
            && self.card_light_hw_pipeline.is_some()
            && self.tlas.is_some()
            && self.tlas_instance_data_buffer.is_some();
        // The hardware atlas is an atomic description of the final ray scene.
        // Never bake it against the progressively growing TLAS or incomplete
        // card capture queue; that was the ~20-second Bistro transition.
        if use_hw
            && (!scene.pending_blas_builds.is_empty() || !scene.pending_card_captures.is_empty())
        {
            self.card_light_coherent = false;
            return;
        }
        let ld = self.lighting_uniforms.light_dir;
        let inv_len = 1.0
            / (ld[0] * ld[0] + ld[1] * ld[1] + ld[2] * ld[2])
                .sqrt()
                .max(1e-4);
        let sun_dir_ws = [ld[0] * inv_len, ld[1] * inv_len, ld[2] * inv_len, ld[3]];
        let lc = self.lighting_uniforms.light_color;
        let sun_intensity = ld[3].max(0.0);
        let sun_color = [
            lc[0] * sun_intensity,
            lc[1] * sun_intensity,
            lc[2] * sun_intensity,
            0.0,
        ];
        let amb = self.lighting_uniforms.ambient;
        let sky_intensity = amb[3].max(0.0);
        let sky_color = [
            amb[0] * sky_intensity,
            amb[1] * sky_intensity,
            amb[2] * sky_intensity,
            0.0,
        ];
        // V3 — shadow cascade VPs, splits, and view matrix for the
        // per-texel shadow lookup. Cascades are stored on the
        // ShadowMap; when shadows are disabled we pass identity VPs
        // + flags.y = 0 so the shader skips the sample.
        let shadows_enabled = self.shadow_map.enabled;
        let shadow_vps: [[[f32; 4]; 4]; 3] = if shadows_enabled {
            self.shadow_map.light_vps
        } else {
            [IDENTITY_MAT4; 3]
        };
        let shadow_splits = if shadows_enabled {
            let s = self.shadow_map.cascade_splits;
            [s[0], s[1], s[2], 0.0]
        } else {
            [f32::INFINITY, f32::INFINITY, f32::INFINITY, 0.0]
        };

        // Dirty gate: relight only when a lighting-relevant input
        // changed. The view matrix is deliberately EXCLUDED — it only
        // shifts which cascade a card texel samples for its shadow term
        // (resolution, not occlusion), and including it would re-trigger
        // the full-atlas repaint on every camera move. Cascade VPs are
        // included: they are byte-stable under the shadow re-fit slack
        // and change only when the cascades actually re-fit. Dynamic
        // casters' shadows on GI cards may lag until the next relight —
        // a coarse-GI-feed approximation that is not visually
        // resolvable.
        let mut input_hash = types::FNV_OFFSET;
        input_hash = types::fnv1a_bytes(input_hash, bytemuck::bytes_of(&sun_dir_ws));
        input_hash = types::fnv1a_bytes(input_hash, bytemuck::bytes_of(&sun_color));
        input_hash = types::fnv1a_bytes(input_hash, bytemuck::bytes_of(&sky_color));
        if !use_hw {
            input_hash = types::fnv1a_bytes(input_hash, bytemuck::bytes_of(&shadow_vps));
            input_hash = types::fnv1a_bytes(input_hash, bytemuck::bytes_of(&shadow_splits));
        }
        input_hash = types::fnv1a_bytes(input_hash, &[shadows_enabled as u8]);
        input_hash = types::fnv1a_bytes(input_hash, &scene.next_card_slot.to_le_bytes());
        input_hash = types::fnv1a_bytes(input_hash, &self.card_content_version.to_le_bytes());
        if use_hw {
            input_hash = types::fnv1a_bytes(input_hash, &scene.tlas_version.to_le_bytes());
        }
        if input_hash == self.card_light_input_hash {
            return;
        }

        let active_slots = scene.next_card_slot.min(CARD_MAX_SLOTS);
        let params = CardLightParams {
            sun_dir: sun_dir_ws,
            sun_color,
            sky_color,
            atlas_info: [
                CARD_RADIANCE_ATLAS_SIZE,
                CARD_RADIANCE_SLOT_SIZE,
                CARD_SLOTS_PER_ROW,
                active_slots,
            ],
            shadow_vps,
            shadow_splits,
            view_matrix: self.current_view_matrix,
            flags: [
                // x = receiver depth bias in shadow texels; the shader adds
                // a 1.5-texel normal offset of its own.
                1.0,
                if shadows_enabled { 1.0 } else { 0.0 },
                if use_hw {
                    self.tlas_instance_data_count as f32
                } else {
                    0.0
                },
                0.0,
            ],
        };
        self.card_light_uniform.write(&self.queue, &params);

        if use_hw && self.card_light_hw_bg_cache.is_none() {
            self.card_light_hw_bg_cache = Some(
                self.device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("card_light_hw_bg"),
                    layout: self.card_light_hw_layout.as_ref().unwrap(),
                    entries: &[
                        gpu::BindGroupEntry {
                            binding: 0,
                            resource: self.card_light_uniform.as_entire_binding(),
                        },
                        gpu::BindGroupEntry {
                            binding: 1,
                            resource: gpu::BindingResource::TextureView(&self.mesh_card_atlas_view),
                        },
                        gpu::BindGroupEntry {
                            binding: 2,
                            resource: gpu::BindingResource::Sampler(&self.mesh_card_atlas_sampler),
                        },
                        gpu::BindGroupEntry {
                            binding: 3,
                            resource: self.card_slot_meta_buffer.as_entire_binding(),
                        },
                        gpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu::BindingResource::TextureView(
                                &self.mesh_card_radiance_view,
                            ),
                        },
                        gpu::BindGroupEntry {
                            binding: 5,
                            resource: gpu::BindingResource::TextureView(
                                &self.mesh_card_emissive_view,
                            ),
                        },
                        gpu::BindGroupEntry {
                            binding: 6,
                            resource: gpu::BindingResource::AccelerationStructure(
                                self.tlas.as_ref().unwrap(),
                            ),
                        },
                        gpu::BindGroupEntry {
                            binding: 7,
                            resource: self
                                .tlas_instance_data_buffer
                                .as_ref()
                                .unwrap()
                                .as_entire_binding(),
                        },
                    ],
                }),
            );
        } else if !use_hw && self.card_light_bg_cache.is_none() {
            self.card_light_bg_cache =
                Some(self.device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("card_light_bg"),
                    layout: &self.card_light_layout,
                    entries: &[
                        gpu::BindGroupEntry {
                            binding: 0,
                            resource: self.card_light_uniform.as_entire_binding(),
                        },
                        gpu::BindGroupEntry {
                            binding: 1,
                            resource: gpu::BindingResource::TextureView(&self.mesh_card_atlas_view),
                        },
                        gpu::BindGroupEntry {
                            binding: 2,
                            resource: gpu::BindingResource::Sampler(&self.mesh_card_atlas_sampler),
                        },
                        gpu::BindGroupEntry {
                            binding: 3,
                            resource: self.card_slot_meta_buffer.as_entire_binding(),
                        },
                        gpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu::BindingResource::TextureView(
                                &self.mesh_card_radiance_view,
                            ),
                        },
                        gpu::BindGroupEntry {
                            binding: 5,
                            resource: gpu::BindingResource::TextureView(
                                &self.mesh_card_emissive_view,
                            ),
                        },
                        gpu::BindGroupEntry {
                            binding: 6,
                            resource: gpu::BindingResource::TextureView(
                                &self.shadow_map.depth_views[0],
                            ),
                        },
                        gpu::BindGroupEntry {
                            binding: 7,
                            resource: gpu::BindingResource::TextureView(
                                &self.shadow_map.depth_views[1],
                            ),
                        },
                        gpu::BindGroupEntry {
                            binding: 8,
                            resource: gpu::BindingResource::TextureView(
                                &self.shadow_map.depth_views[2],
                            ),
                        },
                        gpu::BindGroupEntry {
                            binding: 9,
                            resource: gpu::BindingResource::Sampler(&self.shadow_map.sampler),
                        },
                    ],
                }));
        }

        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("card_light_pass"),
            timestamp_writes: None,
        });
        if use_hw {
            pass.set_pipeline(self.card_light_hw_pipeline.as_ref().unwrap());
            pass.set_bind_group(0, self.card_light_hw_bg_cache.as_ref().unwrap(), &[]);
            let slot_rows = (active_slots + CARD_SLOTS_PER_ROW - 1) / CARD_SLOTS_PER_ROW;
            pass.dispatch_workgroups(CARD_SLOTS_PER_ROW, slot_rows.max(1), 1);
        } else {
            pass.set_pipeline(&self.card_light_pipeline);
            pass.set_bind_group(0, self.card_light_bg_cache.as_ref().unwrap(), &[]);
            // Dispatch over the populated low-frequency radiance slots only.
            // Material cards remain 64x64; normalized UVs map each radiance
            // texel to the centre of its corresponding material footprint.
            let wg_per_slot = CARD_RADIANCE_SLOT_SIZE / 8;
            let total_wg_x = wg_per_slot * CARD_SLOTS_PER_ROW;
            let total_wg_y =
                wg_per_slot * ((active_slots + CARD_SLOTS_PER_ROW - 1) / CARD_SLOTS_PER_ROW);
            pass.dispatch_workgroups(total_wg_x, total_wg_y.max(1), 1);
        }
        drop(pass);
        self.card_light_input_hash = input_hash;
        self.card_light_coherent = use_hw;
    }

    /// Ticket 007b — build any pending BLASes and refresh the TLAS +
    /// per-instance GI data. Called once per frame, before the SSGI
    /// probe passes that sample the TLAS. No-op when HW RT is off or
    /// when nothing has changed since the last rebuild.
    ///
    /// Encodes `build_acceleration_structures` into the caller's
    /// `encoder` so the builds are ordered ahead of the trace pass
    /// without a separate queue submit.
    /// Ticket 014 V4 — rebuild the per-instance GI data buffer. Runs
    /// regardless of `hw_rt_enabled` so the SW SDF trace can also
    /// broad-phase this buffer at hit to sample the Mesh-Cards
    /// radiance atlas. Instance ordering matches the TLAS rebuild
    /// (nodes with a card slot, in scene order) so the `instance_count`
    /// / `instance_custom_data` conventions stay consistent across
    /// HW and SW trace paths.
    fn rebuild_instance_data(
        &mut self,
        scene: &crate::scene::SceneGraph,
        instance_handles: &[f64],
        transparent_transport_enabled: bool,
    ) -> (u32, bool) {
        // PT-6 — dynamic (skinned) instances ride after the node
        // instances in both the instance-data buffer and the TLAS.
        let instance_count = instance_handles.len() as u32 + self.pt_dynamic_draws.len() as u32;
        let mut resized = false;
        let needed_cap = instance_count.max(self.tlas_max_instances).max(64);
        if self.tlas_instance_data_buffer.is_none() || needed_cap > self.tlas_max_instances {
            let new_cap = needed_cap.next_power_of_two();
            self.tlas_instance_data_buffer =
                Some(self.device.create_buffer(&gpu::BufferDescriptor {
                    label: Some("tlas_instance_data"),
                    size: (new_cap as u64) * std::mem::size_of::<InstanceGiDataCpu>() as u64,
                    usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            self.tlas_max_instances = new_cap;
            // Newly-created WebGPU buffers are zero initialized.
            self.tlas_instance_data_count = 0;
            self.probe_trace_hw_bg_cache = [None, None];
            // V4 — SDF bind group also references instance_data, so
            // invalidate when the buffer is re-allocated.
            self.probe_trace_sdf_bg_cache = [None, None];
            // V14 — WSRC HW bake bg also references the TLAS +
            // instance_data buffer; invalidate on resize.
            self.wsrc_bake_hw_bg_cache = None;
            self.card_light_hw_bg_cache = None;
            self.card_light_coherent = false;
            // PT-1 — same buffer bound at group 0 binding 2.
            self.pt_bg = [None, None];
            resized = true;
        }

        let mut instance_data: Vec<InstanceGiDataCpu> = Vec::with_capacity(instance_count as usize);
        // EN-023 — running mean of instance albedos feeds the SW WSRC
        // bake's ground-bounce term.
        let mut albedo_sum = [0.0f32; 3];
        let mut opaque_albedo_count = 0_u32;
        // PT-2 — geometry megabuffers let the path-trace kernel interpolate
        // real normals/UVs at ray hits. Static raster/ray-query rendering does
        // not consume these windows (SSGI only mirrors the instance layout),
        // so keep them lazy. This matters for production scenes whose retained
        // Vertex3D data can exceed a device's single-buffer limit even though
        // their ordinary per-mesh raster and BLAS buffers are fully valid.
        let build_static_pt_geometry = self.pt_kernel_wanted();
        let mut geo_vertices: Vec<f32> = Vec::new();
        let mut geo_indices: Vec<u32> = Vec::new();
        let mut geo_secondary_uvs = None;
        let mut pt_layered_records = None;
        let mut pt_layered_texture_records = None;
        let mut pt_clearcoat_texture_records = None;
        let mut pt_clearcoat_normal_records = None;
        let mut pt_sheen_texture_records = None;
        let mut pt_iridescence_texture_records = None;
        let mut pt_anisotropy_texture_records = None;
        // Array-incapable adapters cannot bind any PT material texture.
        // Passing an empty runtime table preserves their exact fallback and
        // avoids building otherwise unreachable CPU texture sidecars.
        let runtime_texture_count = if build_static_pt_geometry && self.pt_texture_arrays_enabled {
            self.textures.len()
        } else {
            0
        };
        let mut shared_pt_geometry: std::collections::HashMap<usize, (u32, u32, u32)> =
            std::collections::HashMap::new();
        // What the static part of the megabuffers is copied from: with the dynamic layout, it
        // says whether the buffers already hold what this frame would upload (issue 375).
        let mut static_key = build_static_pt_geometry.then(|| {
            let h = types::fnv1a_bytes(types::FNV_OFFSET, &scene.geometry_version.to_le_bytes());
            let h = types::fnv1a_bytes(h, &(runtime_texture_count as u64).to_le_bytes());
            types::fnv1a_bytes(h, &[self.pt_texture_arrays_enabled as u8])
        });
        for &h in instance_handles {
            let n = scene.nodes.get(h).unwrap();
            let e = n.material.emissive;
            let (first_slot, has_card) = match n.card_first_slot {
                Some(s) => (s as f32, 1.0_f32),
                None => (0.0, 0.0),
            };
            let shared_identity = n.shared_geometry_identity();
            let (vertex_base, index_base, index_count) = if let Some(window) =
                shared_identity.and_then(|identity| shared_pt_geometry.get(&identity).copied())
            {
                window
            } else if build_static_pt_geometry && n.vertex_count() != 0 && !n.indices().is_empty() {
                let vb = (geo_vertices.len() / 24) as u32;
                let ib = geo_indices.len() as u32;
                geo_vertices.extend_from_slice(bytemuck::cast_slice(&n.vertices()));
                geo_indices.extend_from_slice(n.indices());
                let window = (vb, ib, n.indices().len() as u32);
                if let Some(identity) = shared_identity {
                    shared_pt_geometry.insert(identity, window);
                }
                window
            } else {
                (0, 0, 0)
            };
            // EN-023 — world AABB for the SDF broad-phase. The scene's
            // bounds pass keeps world_bounds fresh; the sentinel
            // (min.x > max.x = not yet computed) falls back to the local
            // box, which matches the old behaviour for identity nodes.
            let (wmin, wmax) = if n.world_bounds_min[0] <= n.world_bounds_max[0] {
                (n.world_bounds_min, n.world_bounds_max)
            } else {
                (n.bounds_min, n.bounds_max)
            };
            let transport = transparent_gi::instance_transport(
                &n.material,
                &n.world_transform(),
                transparent_transport_enabled,
            );
            if !transport.active() {
                albedo_sum[0] += n.flat_albedo[0];
                albedo_sum[1] += n.flat_albedo[1];
                albedo_sum[2] += n.flat_albedo[2];
                opaque_albedo_count = opaque_albedo_count.saturating_add(1);
            }
            if build_static_pt_geometry {
                let uses_uv1 = layered_pbr_pt::append_record(
                    &mut pt_layered_records,
                    &mut pt_layered_texture_records,
                    &mut pt_clearcoat_texture_records,
                    &mut pt_clearcoat_normal_records,
                    &mut pt_sheen_texture_records,
                    &mut pt_iridescence_texture_records,
                    &mut pt_anisotropy_texture_records,
                    instance_data.len(),
                    n.material.layered_pbr,
                    runtime_texture_count,
                    self.pt_texture_arrays_enabled
                        && index_count != 0
                        && n.secondary_tex_coords().is_some(),
                );
                if let Some(key) = static_key.as_mut() {
                    *key = types::fnv1a_bytes(*key, &h.to_bits().to_le_bytes());
                    *key = types::fnv1a_bytes(
                        *key,
                        bytemuck::bytes_of(&[
                            vertex_base,
                            index_base,
                            index_count,
                            uses_uv1 as u32,
                        ]),
                    );
                }
                pt_geometry::append_pt_secondary_uvs(
                    &mut geo_secondary_uvs,
                    vertex_base as usize,
                    if index_count != 0 {
                        n.vertex_count()
                    } else {
                        0
                    },
                    if index_count != 0 {
                        n.secondary_tex_coords()
                    } else {
                        None
                    },
                    uses_uv1,
                );
            }
            instance_data.push(InstanceGiDataCpu {
                albedo: n.flat_albedo,
                emissive_luma: (e[0] + e[1] + e[2]) * (1.0 / 3.0),
                normal_ws: n.flat_normal_ws,
                double_sided: if n.material.double_sided { 1.0 } else { 0.0 },
                card_slot: [first_slot, 0.0, 0.0, has_card],
                card_aabb_min: [
                    n.bounds_min[0],
                    n.bounds_min[1],
                    n.bounds_min[2],
                    transport.absorption[0],
                ],
                card_aabb_max: [
                    n.bounds_max[0],
                    n.bounds_max[1],
                    n.bounds_max[2],
                    transport.absorption[1],
                ],
                world_aabb_min: [wmin[0], wmin[1], wmin[2], transport.absorption[2]],
                world_aabb_max: [wmax[0], wmax[1], wmax[2], transport.coverage],
                geo: [
                    vertex_base,
                    index_base,
                    index_count,
                    // Indices beyond the kernel's fixed array clamp to
                    // white — same render as an unloaded texture.
                    if (n.material.texture_idx as usize) < PT_MAX_TEXTURES {
                        n.material.texture_idx
                    } else {
                        0
                    },
                ],
                mat_params: [
                    n.material.roughness,
                    n.material.metalness,
                    transport.transmission_weight,
                    transport.fresnel_pass,
                ],
            });
        }
        // PT-6 — dynamic skinned instances: append the BIND-POSE
        // geometry as this frame's megabuffer window (the compute
        // pre-skin overwrites position/normal with posed world-space
        // data before the BLAS build) plus an instance entry per mesh.
        // Hit shading multiplies the texture by inst.albedo, so the
        // flat albedo is white; no card (geo window always present).
        self.pt_dyn_windows.clear();
        let dyn_draws = std::mem::take(&mut self.pt_dynamic_draws);
        self.pt_dyn_still.take_poses();
        // The megabuffer's dynamic windows hold bind-pose Vertex3D data whose
        // position/normal words the pre-skin compute pass overwrites every
        // frame from each mesh's own vertex buffer. Everything else (UVs,
        // colours, indices) is constant, so when this frame's windows are
        // the same meshes in the same order as the last upload, the buffers
        // already hold exactly what a re-upload would write. Skipping it
        // saves copying every skinned mesh twice per frame (3-4 ms for
        // five characters). Static PT geometry shares the buffers, so the
        // shortcut is limited to frames without it.
        // Opt-in: the windows kept from frame to frame (`pt_dyn_pool.rs`).
        let pooled = if self.pt_dyn_pool.on && !build_static_pt_geometry && !dyn_draws.is_empty() {
            self.pool_assign(&dyn_draws)
        } else {
            None
        };
        if pooled.is_some() && !self.pt_dyn_uploaded_layout.is_empty() {
            // (the buffers hold the pool's windows, not the last layout)
            self.pt_dyn_uploaded_layout = Vec::new();
        }
        let mut dyn_layout: Vec<(u64, usize, usize, u32, u32)> =
            Vec::with_capacity(if pooled.is_some() { 0 } else { dyn_draws.len() });
        // EN-070: a mesh that no longer fits the megabuffers is left out of
        // the ray scene (both loops below skip the same ones).
        let geo_budget = self.pt_geometry_budget(build_static_pt_geometry);
        let mut dyn_vertex_cursor = (geo_vertices.len() / 24) as u32;
        let mut dyn_index_cursor = geo_indices.len() as u32;
        let mut dyn_left_out = 0;
        for d in dyn_draws
            .iter()
            .take(if pooled.is_some() { 0 } else { dyn_draws.len() })
        {
            if let Some(Some(meshes)) = self.model_gpu_cache.get(&d.cache_handle) {
                if let Some(mesh) = meshes.get(d.mesh_idx) {
                    if let (Some(v), Some(i)) = (&mesh.cpu_vertices, &mesh.cpu_indices) {
                        let (vc, ic) = (dyn_vertex_cursor, dyn_index_cursor);
                        if !v.is_empty()
                            && !i.is_empty()
                            && !geo_budget.admits(vc, ic, v.len(), i.len())
                        {
                            dyn_left_out += 1;
                        } else if !v.is_empty() && !i.is_empty() {
                            dyn_vertex_cursor += v.len() as u32;
                            dyn_index_cursor += i.len() as u32;
                            dyn_layout.push((
                                d.cache_handle as u64,
                                d.mesh_idx,
                                v.as_ptr() as usize,
                                v.len() as u32,
                                i.len() as u32,
                            ));
                        }
                    }
                }
            }
        }
        // With the path tracer on, the static part must be the same too: a re-upload writes the
        // bind pose back over every dynamic window, so the still-skin key counts it (`written`).
        let reuse_dyn_geometry = pooled.is_some()
            || !dyn_layout.is_empty()
                && dyn_layout == self.pt_dyn_uploaded_layout
                && static_key == self.pt_static_uploaded_key
                && self.pt_geo_vertex_buffer.is_some()
                && self.pt_geo_index_buffer.is_some();
        pt_geometry::report_pt_geometry_overflow(dyn_left_out, &geo_budget);
        dyn_vertex_cursor = (geo_vertices.len() / 24) as u32;
        dyn_index_cursor = geo_indices.len() as u32;
        for (k, d) in dyn_draws.iter().enumerate() {
            let pool_win = match &pooled {
                Some(p) => match p[k] {
                    Some(w) => Some(w),
                    None => continue,
                },
                None => None,
            };
            let mesh = match self.model_gpu_cache.get(&d.cache_handle) {
                Some(Some(meshes)) => match meshes.get(d.mesh_idx) {
                    Some(m) => m,
                    None => continue,
                },
                _ => continue,
            };
            let (cv, ci) = match (&mesh.cpu_vertices, &mesh.cpu_indices) {
                (Some(v), Some(i)) if !v.is_empty() && !i.is_empty() => (v, i),
                _ => continue,
            };
            let (vb, ib) = match pool_win {
                Some((w, _)) => (
                    self.pt_dyn_pool.wins[w].v_base,
                    self.pt_dyn_pool.wins[w].i_base,
                ),
                None => {
                    let (vb, ib) = (dyn_vertex_cursor, dyn_index_cursor);
                    if !geo_budget.admits(vb, ib, cv.len(), ci.len()) {
                        continue;
                    }
                    dyn_vertex_cursor += cv.len() as u32;
                    dyn_index_cursor += ci.len() as u32;
                    (vb, ib)
                }
            };
            if !reuse_dyn_geometry {
                geo_vertices.extend_from_slice(bytemuck::cast_slice(cv));
                geo_indices.extend_from_slice(ci);
            }
            let uses_uv1 = layered_pbr_pt::append_record(
                &mut pt_layered_records,
                &mut pt_layered_texture_records,
                &mut pt_clearcoat_texture_records,
                &mut pt_clearcoat_normal_records,
                &mut pt_sheen_texture_records,
                &mut pt_iridescence_texture_records,
                &mut pt_anisotropy_texture_records,
                instance_data.len(),
                mesh.layered_pbr,
                runtime_texture_count,
                self.pt_texture_arrays_enabled && mesh.cpu_secondary_uvs.is_some(),
            );
            if !reuse_dyn_geometry {
                pt_geometry::append_pt_secondary_uvs(
                    &mut geo_secondary_uvs,
                    vb as usize,
                    cv.len(),
                    mesh.cpu_secondary_uvs.as_deref(),
                    uses_uv1,
                );
            }
            instance_data.push(InstanceGiDataCpu {
                albedo: [1.0, 1.0, 1.0],
                emissive_luma: 0.0,
                normal_ws: [0.0, 1.0, 0.0],
                double_sided: if mesh.double_sided { 1.0 } else { 0.0 },
                card_slot: [0.0, 0.0, 0.0, 0.0],
                card_aabb_min: [mesh.local_min[0], mesh.local_min[1], mesh.local_min[2], 0.0],
                card_aabb_max: [mesh.local_max[0], mesh.local_max[1], mesh.local_max[2], 0.0],
                world_aabb_min: [d.wmin[0], d.wmin[1], d.wmin[2], 0.0],
                world_aabb_max: [d.wmax[0], d.wmax[1], d.wmax[2], 0.0],
                geo: [
                    vb,
                    ib,
                    ci.len() as u32,
                    if (mesh.base_color_idx as usize) < PT_MAX_TEXTURES {
                        mesh.base_color_idx
                    } else {
                        0
                    },
                ],
                mat_params: [mesh.roughness_factor, mesh.metallic_factor, 0.0, 0.0],
            });
            self.pt_dyn_windows.push(PtDynWindow {
                v_base: vb,
                v_count: cv.len() as u32,
                i_base: ib,
                i_count: ci.len() as u32,
                joint_offset: d.joint_offset,
                model: d.model,
                cache_handle: d.cache_handle,
                mesh_idx: d.mesh_idx,
                pool: pool_win.map_or(pt_dyn_pool::NO_POOL, |w| w.0),
                fresh: pool_win.is_some_and(|w| w.1),
                pose: d.pose,
                morphed: d.morphed,
            });
        }
        let geometry_uploaded = if reuse_dyn_geometry {
            true
        } else if build_static_pt_geometry || !dyn_draws.is_empty() {
            let uploaded =
                self.upload_pt_geometry(&geo_vertices, &geo_indices, geo_secondary_uvs.as_deref());
            self.pt_dyn_still.written = self.pt_dyn_still.written.wrapping_add(1);
            // (the pool's windows, if any, are overwritten)
            self.pt_dyn_pool.clear();
            // Remember what the buffers now hold: these dynamic windows, after the static part
            // when the path tracer is on.
            (self.pt_dyn_uploaded_layout, self.pt_static_uploaded_key) = if uploaded {
                (dyn_layout, static_key)
            } else {
                (Vec::new(), None)
            };
            uploaded
        } else {
            true
        };
        if !geometry_uploaded {
            // A monolithic path-tracing window is optional. Keep raster and
            // ray-query rendering complete and stable when a scene exceeds a
            // device's single-buffer limit; path tracing can be re-requested
            // after loading a smaller scene.
            eprintln!(
                "[bloom] path tracing disabled: scene geometry exceeds the device buffer limit"
            );
            self.pt_mode = 0;
            instance_data.truncate(instance_handles.len());
            self.pt_dyn_windows.clear();
        }
        self.set_pt_layered_records(
            pt_layered_records,
            pt_layered_texture_records,
            pt_clearcoat_texture_records,
            pt_clearcoat_normal_records,
            pt_sheen_texture_records,
            pt_iridescence_texture_records,
            pt_anisotropy_texture_records,
            instance_data.len(),
        );
        if opaque_albedo_count > 0 {
            let inv = 1.0 / opaque_albedo_count as f32;
            self.gi_scene_avg_albedo = [
                albedo_sum[0] * inv,
                albedo_sum[1] * inv,
                albedo_sum[2] * inv,
            ];
        }
        // PT-2 diagnostic (BLOOM_PT_DEBUG only): eprintln is unreliable
        // after init on Windows, so drop a summary file in cwd.
        if self.pt_debug > 0.0 {
            let with_geo = instance_data.iter().filter(|d| d.geo[2] > 0).count();
            let _ = std::fs::write(
                "pt_geo_debug.txt",
                format!(
                    "instances={} with_geo_window={} megabuffer_verts={} megabuffer_indices={}\n",
                    instance_data.len(),
                    with_geo,
                    geo_vertices.len() / 24,
                    geo_indices.len(),
                ),
            );
        }
        if !instance_data.is_empty() {
            self.queue.write_buffer(
                self.tlas_instance_data_buffer.as_ref().unwrap(),
                0,
                bytemuck::cast_slice(&instance_data),
            );
        }
        let written_count = instance_data.len().min(u32::MAX as usize) as u32;
        if written_count < self.tlas_instance_data_count {
            let stale_count = self.tlas_instance_data_count - written_count;
            let record_size = std::mem::size_of::<InstanceGiDataCpu>();
            let zeros = vec![0_u8; stale_count as usize * record_size];
            self.queue.write_buffer(
                self.tlas_instance_data_buffer.as_ref().unwrap(),
                written_count as u64 * record_size as u64,
                &zeros,
            );
        }
        self.tlas_instance_data_count = written_count;
        // Actual written count (dynamic draws with a missing cache
        // entry were skipped, so this can be below the requested cap).
        (written_count, resized)
    }

    fn rebuild_acceleration_structures(
        &mut self,
        scene: &mut crate::scene::SceneGraph,
        encoder: &mut gpu::CommandEncoder,
    ) {
        // V4 — SW broad-phase uses card-backed instances. Hardware queries
        // must include every visible BLAS even when the bounded card atlas has
        // no slot for that instance.
        let pending_blas = !scene.pending_blas_builds.is_empty();
        let version_changed = scene.tlas_version != self.tlas_built_version;
        // PT-6 — dynamic skinned instances re-pose every frame, so any
        // frame that drew one rebuilds regardless of scene versioning.
        let has_dyn = !self.pt_dynamic_draws.is_empty();
        if !pending_blas && !version_changed && !has_dyn {
            return;
        }

        // BLAS scratch memory and build latency scale poorly when a large
        // imported scene submits every unique primitive at once. Raster output
        // is already complete, so admit a bounded batch to the ray scene each
        // frame and let queue ordering make it visible atomically with TLAS.
        // A single large BLAS can require substantial backend scratch memory.
        // Count alone cannot predict that cost, so keep this deliberately at
        // one: the raster scene is already complete and ray features can warm
        // progressively without ever turning import into a multi-second GPU
        // submission or a many-gigabyte transient spike.
        const BLAS_BUILD_MAX_PER_FRAME: usize = 1;
        // A streamed world (`world_stream`) is the opposite case: a tile is
        // hundreds of small primitives, and one a frame would leave the ray
        // scene minutes behind the raster one, rebuilding the TLAS every
        // frame meanwhile. There the batch is bounded by triangles instead
        // (`blas_build_triangle_budget`, 0 elsewhere: one a frame as before).
        let build_count = if self.blas_build_triangle_budget == 0 {
            scene
                .pending_blas_builds
                .len()
                .min(BLAS_BUILD_MAX_PER_FRAME)
        } else {
            let mut triangles = 0u32;
            let mut count = 0usize;
            for handle in &scene.pending_blas_builds {
                let cost = scene
                    .nodes
                    .get(*handle)
                    .map_or(0, |node| node.gpu_index_count / 3);
                if count > 0 && triangles + cost > self.blas_build_triangle_budget {
                    break;
                }
                triangles += cost;
                count += 1;
            }
            count
        };
        let build_count = build_count.max(scene.take_urgent_blas()); // re-shown nodes: this frame
        let pending_handles: Vec<f64> = scene.pending_blas_builds.drain(..build_count).collect();
        ray_scene_budget::note_pending(scene.pending_blas_builds.len());
        // Nodes can be destroyed or have their geometry replaced between
        // prepare() queuing a build and this frame consuming it. Keep the
        // descriptor, buffer and key arrays aligned by admitting only handles
        // that still have a complete BLAS input set.
        let build_handles: Vec<f64> = pending_handles
            .into_iter()
            .filter(|handle| {
                scene.nodes.get(*handle).is_some_and(|node| {
                    node.blas.is_some() && node.gpu_vb.is_some() && node.gpu_ib.is_some()
                })
            })
            .collect();
        let batch_keys: std::collections::HashSet<crate::scene::SceneGeometryKey> = build_handles
            .iter()
            .filter_map(|handle| {
                scene
                    .nodes
                    .get(*handle)
                    .and_then(crate::scene::SceneNode::blas_geometry_key)
            })
            .collect();

        let mut instance_handles: Vec<f64> = Vec::new();
        for (h, n) in scene.nodes.iter() {
            if n.visible
                && n.render_layer == 0
                && !n.no_ray_scene
                && if self.hw_rt_enabled {
                    n.blas.is_some()
                        && (n.blas_ready
                            || n.blas_geometry_key()
                                .is_some_and(|key| batch_keys.contains(&key)))
                } else {
                    n.card_first_slot.is_some()
                }
            {
                instance_handles.push(h);
            }
        }
        let node_count = instance_handles.len();
        // Preserve the opaque path's constant work: only inspect the process
        // kill switch when prepare() found a retained transmission instance.
        // Reuse the decision for metadata and TLAS masks so a frame cannot
        // observe two environment reads with different results.
        let transparent_transport_enabled = self.imported_refraction_enabled
            && scene.has_transmission_gi_nodes()
            && transparent_gi::transparent_gi_enabled();
        let (instance_count, _resized) =
            self.rebuild_instance_data(scene, &instance_handles, transparent_transport_enabled);
        #[cfg(not(target_arch = "wasm32"))]
        // Capture provenance exactly once, when the final progressively-built
        // BLAS enters the ray scene. Avoid an environment lookup and path
        // stat on every subsequent production frame.
        if pending_blas && scene.pending_blas_builds.is_empty() {
            if let Some(path) = std::env::var_os("BLOOM_SSGI_PROVENANCE_CSV") {
                let path = std::path::PathBuf::from(path);
                if !path.as_os_str().is_empty() && !path.exists() {
                    use std::fmt::Write as _;
                    let mut csv = String::from(
                        "instance_id,one_based_source,node_handle,card_first_slot,texture_idx,double_sided,",
                    );
                    csv.push_str("albedo_r,albedo_g,albedo_b,emissive_r,emissive_g,emissive_b,");
                    csv.push_str(
                        "world_min_x,world_min_y,world_min_z,world_max_x,world_max_y,world_max_z\n",
                    );
                    for (instance_id, &handle) in instance_handles.iter().enumerate() {
                        let node = scene.nodes.get(handle).unwrap();
                        let card = node
                            .card_first_slot
                            .map_or_else(|| String::from("none"), |slot| slot.to_string());
                        let world_min = node.world_bounds_min;
                        let world_max = node.world_bounds_max;
                        let albedo = node.material.color;
                        let emissive = node.material.emissive;
                        let _ = writeln!(
                            csv,
                            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                            instance_id,
                            instance_id + 1,
                            handle,
                            card,
                            node.material.texture_idx,
                            node.material.double_sided,
                            albedo[0],
                            albedo[1],
                            albedo[2],
                            emissive[0],
                            emissive[1],
                            emissive[2],
                            world_min[0],
                            world_min[1],
                            world_min[2],
                            world_max[0],
                            world_max[1],
                            world_max[2],
                        );
                    }
                    if let Some(parent) = path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    if let Err(error) = std::fs::write(&path, csv) {
                        eprintln!("bloom: SSGI provenance CSV write failed: {error}");
                    } else {
                        eprintln!("bloom: SSGI provenance CSV -> '{}'", path.display());
                    }
                }
            }
        }
        // Dynamic instances occupy the slots after the nodes.
        let dyn_count = (instance_count as usize).saturating_sub(node_count);

        // Everything below this point is HW-ray-tracing-specific
        // (TLAS build + BLAS batch). On SW adapters we're done.
        if !self.hw_rt_enabled {
            self.tlas_built_version = scene.tlas_version;
            return;
        }

        let pending = pending_blas;
        if instance_count == 0 && !pending {
            return;
        }

        // PT-6 — pose the dynamic windows (compute pre-skin into the
        // megabuffer) and make sure each slot has a matching BLAS.
        self.encode_dynamic_skin(encoder, dyn_count);

        if self.tlas.is_none() || instance_count > self.tlas_created_cap {
            let cap = self.tlas_max_instances.max(64);
            self.tlas = Some(self.device.create_tlas(&gpu::CreateTlasDescriptor {
                label: Some("bloom_tlas"),
                max_instances: cap,
                flags: gpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: gpu::AccelerationStructureUpdateMode::Build,
            }));
            self.tlas_created_cap = cap;
            self.probe_trace_hw_bg_cache = [None, None];
            // V14 — same reason as the resize path above.
            self.wsrc_bake_hw_bg_cache = None;
            self.card_light_hw_bg_cache = None;
            self.card_light_coherent = false;
            // PT-1 — TLAS bound at group 0 binding 1.
            self.pt_bg = [None, None];
        }

        // Populate TLAS instance slots. Clear stale entries from prior
        // rebuilds by writing `None` over every slot up to the current
        // instance count (extras beyond stay None from the initial vec).
        {
            let tlas = self.tlas.as_mut().unwrap();
            for slot in 0..node_count {
                let n = scene.nodes.get(instance_handles[slot]).unwrap();
                let blas = n.blas.as_ref().unwrap();
                let world_transform = n.world_transform();
                let t = &world_transform;
                // TlasInstance expects a row-major 3x4 affine transform
                // (rows × columns), i.e. [m00, m01, m02, m03, m10, ...].
                // Bloom stores column-major mat4 with translation in row 3.
                let transform_3x4 = [
                    t[0][0], t[1][0], t[2][0], t[3][0], t[0][1], t[1][1], t[2][1], t[3][1],
                    t[0][2], t[1][2], t[2][2], t[3][2],
                ];
                let instance = gpu::TlasInstance::new(
                    blas,
                    transform_3x4,
                    slot as u32,
                    // Bit 0 is reserved for opaque-only continuation. The
                    // ordinary query uses 0xff and therefore sees both paths;
                    // only the lazy transparent specialization issues a
                    // second query with mask 0x01.
                    if transparent_transport_enabled && n.material.has_gi_transmission() {
                        0x02
                    } else {
                        0xff
                    },
                );
                tlas.set(slot, Some(instance));
            }
            // PT-6 — dynamic instances: IDENTITY transform (the joint
            // palette bakes world placement, so the compute pre-skin
            // output is already world-space).
            for i in 0..dyn_count {
                let slot = node_count + i;
                let blas = pt_dynamic_skin::dyn_blas(
                    &self.pt_dyn_windows,
                    &self.pt_dyn_pool,
                    &self.pt_dyn_blas,
                    i,
                );
                let instance = gpu::TlasInstance::new(
                    blas,
                    self.pt_dyn_still.transform(i), // identity unless cut (pt_dyn_still.rs)
                    slot as u32,
                    0xff,
                );
                tlas.set(slot, Some(instance));
            }
            // Clear any slots beyond the current instance count left
            // over from a previous rebuild that had more instances.
            for slot in (instance_count as usize)..(self.tlas_max_instances as usize) {
                if tlas.is_set(slot) {
                    tlas.set(slot, None);
                }
            }
        }

        // Build any freshly-created BLASes + the TLAS in one call.
        // The BLAS size descriptors and geometry entries need to outlive
        // the build call, so we stash them in a pair of Vecs indexed in
        // parallel.
        let size_descs: Vec<gpu::BlasTriangleGeometrySizeDescriptor> = build_handles
            .iter()
            .map(|h| {
                let n = scene
                    .nodes
                    .get(*h)
                    .expect("validated BLAS build handle disappeared");
                gpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: gpu::VertexFormat::Float32x3,
                    vertex_count: n.gpu_vertex_count,
                    index_format: Some(gpu::IndexFormat::Uint32),
                    index_count: Some(n.gpu_index_count),
                    flags: gpu::AccelerationStructureGeometryFlags::OPAQUE,
                }
            })
            .collect();
        let mut build_entries: Vec<gpu::BlasBuildEntry> = Vec::with_capacity(size_descs.len());
        for (i, h) in build_handles.iter().enumerate() {
            let n = scene
                .nodes
                .get(*h)
                .expect("validated BLAS build handle disappeared");
            let blas = n.blas.as_ref().expect("validated BLAS missing");
            let vb = n
                .gpu_vb
                .as_ref()
                .expect("validated BLAS vertex buffer missing");
            let ib = n
                .gpu_ib
                .as_ref()
                .expect("validated BLAS index buffer missing");
            build_entries.push(gpu::BlasBuildEntry {
                blas,
                geometry: gpu::BlasGeometries::TriangleGeometries(vec![
                    gpu::BlasTriangleGeometry {
                        size: &size_descs[i],
                        vertex_buffer: vb,
                        first_vertex: 0,
                        vertex_stride: n.gpu_vb_layout.stride(),
                        index_buffer: Some(ib),
                        first_index: Some(0),
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    },
                ]),
            });
        }

        // PT-6 — dynamic BLASes rebuild EVERY frame from the freshly
        // posed megabuffer windows (topology constant, positions move).
        let dyn_size_descs: Vec<gpu::BlasTriangleGeometrySizeDescriptor> = self
            .pt_dyn_windows
            .iter()
            .take(dyn_count)
            .map(|w| gpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: gpu::VertexFormat::Float32x3,
                vertex_count: w.v_count,
                index_format: Some(gpu::IndexFormat::Uint32),
                index_count: Some(w.i_count),
                flags: gpu::AccelerationStructureGeometryFlags::OPAQUE,
            })
            .collect();
        if dyn_count > 0 {
            let mega_vb = self.pt_geo_vertex_buffer.as_ref().unwrap();
            let mega_ib = self.pt_geo_index_buffer.as_ref().unwrap();
            for (i, w) in self.pt_dyn_windows.iter().take(dyn_count).enumerate() {
                if self.pt_dyn_still.kept(i) {
                    continue; // kept as it was: its BLAS too (pt_dyn_still.rs)
                }
                build_entries.push(gpu::BlasBuildEntry {
                    blas: pt_dynamic_skin::dyn_blas(
                        &self.pt_dyn_windows,
                        &self.pt_dyn_pool,
                        &self.pt_dyn_blas,
                        i,
                    ),
                    geometry: gpu::BlasGeometries::TriangleGeometries(vec![
                        gpu::BlasTriangleGeometry {
                            size: &dyn_size_descs[i],
                            vertex_buffer: mega_vb,
                            first_vertex: w.v_base,
                            vertex_stride: std::mem::size_of::<Vertex3D>() as u64,
                            index_buffer: Some(mega_ib),
                            first_index: Some(w.i_base),
                            transform_buffer: None,
                            transform_buffer_offset: None,
                        },
                    ]),
                });
            }
        }

        let tlas_ref = self.tlas.as_ref().unwrap();
        encoder.build_acceleration_structures(build_entries, tlas_ref);

        if !batch_keys.is_empty() {
            scene.mark_blas_ready(&batch_keys);
            // Temporal ray consumers must reject history while the admitted
            // instance set grows across startup batches.
            scene.tlas_version = scene.tlas_version.wrapping_add(1);
            self.card_light_coherent = false;
        }
        self.tlas_built_version = scene.tlas_version;
    }

    /// Toggle depth of field on/off. Off (default) = no DoF pass,
    /// zero perf cost. On = variable-radius Poisson disc blur driven
    /// by circle of confusion from the depth buffer.
    pub fn set_dof_enabled(&mut self, on: bool) {
        self.dof_enabled = on;
    }

    /// Set the DoF focus distance in world units from the camera.
    /// Objects at this distance are perfectly sharp; objects closer
    /// or farther blur proportionally to `dof_aperture`.
    pub fn set_dof_focus_distance(&mut self, dist: f32) {
        self.dof_focus_distance = dist.max(0.01);
    }

    /// Set the DoF aperture (CoC scale). 0 = no blur even when DoF
    /// is enabled. 0.05 = subtle. 0.2 = heavy. Higher values
    /// produce stronger blur for the same distance from focus.
    pub fn set_dof_aperture(&mut self, aperture: f32) {
        self.dof_aperture = aperture.max(0.0);
    }

    /// Metres in front of and behind the focus distance that stay sharp; the
    /// blur grows from the edges of that band. `max_blur` is the largest blur
    /// radius as a fraction of the frame's height (<= 0 keeps the current one).
    pub fn set_dof_range(&mut self, near_sharp: f32, far_sharp: f32, max_blur: f32) {
        self.dof_sharp_range = [near_sharp.max(0.0), far_sharp.max(0.0)];
        if max_blur > 0.0 {
            self.dof_max_blur = max_blur.min(0.05);
        }
    }

    /// Toggle motion blur on/off. Off (default) = no motion blur
    /// pass, zero perf cost. On = 8-tap directional blur driven by
    /// the per-pixel velocity buffer.
    pub fn set_motion_blur_enabled(&mut self, on: bool) {
        self.motion_blur_enabled = on;
    }

    /// Set the motion blur strength (velocity multiplier). 0 = no
    /// visible blur even when enabled. 1.0 = default, subtle.
    /// Higher values amplify the blur for the same screen-space
    /// velocity.
    pub fn set_motion_blur_strength(&mut self, strength: f32) {
        self.motion_blur_strength = strength.max(0.0);
    }

    /// Toggle screen-space subsurface scattering (SSS) on/off.
    /// Off (default) — zero perf cost. On — single fullscreen pass
    /// applies a 9-tap chromatic disc blur (red scatters furthest)
    /// with depth-guided bilateral edge-stop weighting.
    pub fn set_sss_enabled(&mut self, on: bool) {
        self.sss_enabled = on;
    }

    /// SSS scatter strength (0 = transparent / no blur, 1 = full
    /// chromatic blur). 0.5 (default) blends half blurred with half
    /// original, giving a subtle translucent-skin look without
    /// completely losing surface detail.
    pub fn set_sss_strength(&mut self, strength: f32) {
        self.sss_strength = strength.clamp(0.0, 1.0);
    }

    /// SSS blur radius in UV units. Controls how far light scatters
    /// beneath the surface in screen space. 0.01 (default) ≈ 1% of
    /// viewport width — a few pixels at 1080p. Larger values look
    /// more waxy/translucent; smaller values are subtle.
    pub fn set_sss_width(&mut self, width: f32) {
        self.sss_width = width.max(0.0);
    }

    /// Select the display tonemap curve. 0 = compact ACES, 1 = AgX,
    /// 2 = full ACES RRT+ODT fit with a 6.0 white point.
    pub fn set_tonemap_kind(&mut self, kind: u32) {
        self.tonemap_kind = kind;
    }

    /// Post-tonemap output saturation. 1.0 is neutral, 0.0 is grayscale.
    pub fn set_color_saturation(&mut self, saturation: f32) {
        self.color_saturation = saturation.clamp(0.0, 4.0);
    }

    /// Fog color that distant geometry fades to (rgb, 0-1).
    pub fn set_fog_color(&mut self, r: f32, g: f32, b: f32) {
        self.fog_color = [r, g, b];
        self.fog_color_user_override = true;
    }

    /// Fog density. 0 (default) = fog disabled. 0.02 = gentle
    /// atmospheric haze, 0.1 = heavy smog, 1+ = soup. Applied
    /// exponentially over world-space distance.
    pub fn set_fog_density(&mut self, density: f32) {
        self.fog_density = density.max(0.0);
    }

    /// Fog altitude-based falloff. `height_ref` is the world Y
    /// below which density stays at the full value; `falloff_rate`
    /// controls how fast density drops as you go above it. Default
    /// 0.0 / 0.25 gives a natural ground-haze look.
    pub fn set_fog_height_falloff(&mut self, height_ref: f32, falloff_rate: f32) {
        self.fog_height_ref = height_ref;
        self.fog_height_falloff = falloff_rate.max(0.0);
    }

    /// Chromatic aberration strength — radial RGB-channel split at
    /// the screen edges. 0 (default) = off. 0.002 ≈ subtle film
    /// fringe, 0.01 ≈ obvious lens defect.
    pub fn set_chromatic_aberration(&mut self, strength: f32) {
        self.chromatic_aberration = strength.max(0.0);
    }

    /// Vignette darkening of the screen corners. `strength` 0..1
    /// (0 = off, 1 = corners fully black). `softness` 0..1
    /// controls the falloff width — smaller = harder edge.
    pub fn set_vignette(&mut self, strength: f32, softness: f32) {
        self.vignette_strength = strength.clamp(0.0, 1.0);
        self.vignette_softness = softness.clamp(0.001, 1.0);
    }

    /// Animated film-grain strength (added to luma post-tonemap).
    /// 0 (default) = off. 0.02 = subtle, 0.08 = noticeable.
    /// Grain reseeds per frame so it crawls naturally; freezes when
    /// the renderer's frame index isn't advancing.
    pub fn set_film_grain(&mut self, strength: f32) {
        self.grain_strength = strength.max(0.0);
    }

    /// Composite-pass unsharp mask. Default 0.5; 0 disables the 4 extra
    /// HDR taps + extra tonemap entirely. Round-2 audit: this was
    /// hardcoded with no runtime control while visibly haloing
    /// silhouettes at 4K output (F3/F8).
    pub fn set_sharpen_strength(&mut self, strength: f32) {
        self.sharpen_strength = strength.max(0.0);
    }

    /// Sun shaft (screen-space god ray) strength. 0 (default) = off.
    /// 0.4 = subtle haze, 1.0+ = obvious cinematic shafts. The
    /// shafts are sampled from the depth buffer along a screen-space
    /// line toward the sun's projected position, so any geometry
    /// occluding the sun naturally cuts the shafts.
    pub fn set_sun_shaft_strength(&mut self, strength: f32) {
        self.sun_shaft_strength = strength.max(0.0);
    }

    /// Per-sample decay (0..1). Larger = longer shafts. 0.96 default
    /// gives ~32-tap visible falloff.
    pub fn set_sun_shaft_decay(&mut self, decay: f32) {
        self.sun_shaft_decay = decay.clamp(0.0, 1.0);
    }

    /// Sun shaft tint (rgb).
    pub fn set_sun_shaft_color(&mut self, r: f32, g: f32, b: f32) {
        self.sun_shaft_color = [r, g, b];
        self.sun_shaft_color_user_override = true;
    }

    /// How much of the procedural sky's aerial perspective the composite applies
    /// to scene pixels: 1.0 is the physical amount for the sky's brightness, 0.0
    /// none. The veil is right for a horizon seen from the ground and far too
    /// thick for a scene looked down on from a few hundred metres, where every
    /// pixel is one to five kilometres away.
    pub fn set_aerial_perspective_strength(&mut self, strength: f32) {
        self.aerial_strength = strength.max(0.0);
    }

    pub fn set_env_intensity(&mut self, intensity: f32) {
        self.lighting_uniforms.camera_pos[3] = intensity;
    }

    // Render quality toggles — control individual post-FX / lighting
    // features at runtime. Games call these directly for fine-tuning
    // or use `apply_quality_preset()` for batch configuration.

    pub fn set_shadows_enabled(&mut self, on: bool) {
        if on {
            self.shadow_map.enable();
        } else {
            self.shadow_map.disable();
        }
    }

    /// Disables the ticket-004 shadow-cache and re-renders cascades
    /// every frame. Useful for games that mutate lighting state from
    /// places the cache invalidation path doesn't cover (e.g. day/
    /// night cycles driving light_dir from native code, per-frame
    /// deformable casters).
    pub fn set_shadows_always_fresh(&mut self, on: bool) {
        self.shadow_map.always_fresh = on;
        if on {
            self.shadow_map.invalidate();
        }
    }
    pub fn set_bloom_enabled(&mut self, on: bool) {
        self.bloom_enabled = on;
    }
    pub fn set_ssao_enabled(&mut self, on: bool) {
        if on && !self.ssao_enabled {
            // History was frozen while SSAO was off; reset the counter
            // so the first few frames after re-enabling seed fresh
            // instead of reusing stale accumulated AO.
            self.ssao_history_frame = 0;
        }
        self.ssao_enabled = on;
    }

    /// Upload an HDR equirectangular environment map. The `data` is
    /// Load an environment from a `.hdr` file on disk and install it as
    /// the clear environment. Decode errors and I/O errors are silently
    /// ignored (the previous env stays active), matching the historical
    /// per-platform FFI behavior.
    ///
    /// Hoisted out of the per-platform `bloom_set_env_clear_from_hdr`
    /// wrappers so the shared FFI macro stays free of `image` codec
    /// details; gated on `image-extras` because the HDR codec is.
    #[cfg(all(feature = "image-extras", not(target_arch = "wasm32")))]
    pub fn set_env_clear_from_hdr_file(&mut self, path: &str) {
        use image::ImageDecoder;
        let file = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(_) => return,
        };
        let decoder = match image::codecs::hdr::HdrDecoder::new(std::io::BufReader::new(file)) {
            Ok(d) => d,
            Err(_) => return,
        };
        let (w, h) = decoder.dimensions();
        let byte_len = (w as usize) * (h as usize) * 3 * 4;
        let mut buf = vec![0u8; byte_len];
        if decoder.read_image(&mut buf).is_err() {
            return;
        }
        let rgb_f32: Vec<f32> = buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        self.load_env_from_hdr(w, h, &rgb_f32);
    }

    /// In-memory twin of `set_env_clear_from_hdr_file` for hosts without a
    /// filesystem (web fetches the .hdr bytes in JS glue). Same decode, same
    /// `load_env_from_hdr` hand-off; no `not(wasm32)` gate because nothing
    /// here touches the OS.
    #[cfg(feature = "image-extras")]
    pub fn set_env_clear_from_hdr_bytes(&mut self, data: &[u8]) {
        use image::ImageDecoder;
        let decoder = match image::codecs::hdr::HdrDecoder::new(std::io::Cursor::new(data)) {
            Ok(d) => d,
            Err(_) => return,
        };
        let (w, h) = decoder.dimensions();
        let byte_len = (w as usize) * (h as usize) * 3 * 4;
        let mut buf = vec![0u8; byte_len];
        if decoder.read_image(&mut buf).is_err() {
            return;
        }
        let rgb_f32: Vec<f32> = buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        self.load_env_from_hdr(w, h, &rgb_f32);
    }

    /// `width * height * 3` packed f32 RGB triples in linear space —
    /// the output of `image::codecs::hdr::HdrDecoder::read_image()`
    /// laid out row-major. Replaces any previously-loaded env.
    ///
    /// Generates a mip chain by GGX-convolving the source env at
    /// roughness = mip / (mips - 1) for each mip ≥ 1. This is the
    /// Karis 2013 split-sum specular prefilter; combined with the
    /// pre-baked BRDF LUT it gives correct PBR specular reflections
    /// at any roughness without per-frame importance sampling.
    /// Mip 0 is the original radiance (used by the sky pass).
    pub fn load_env_from_hdr(&mut self, width: u32, height: u32, rgb_f32: &[f32]) {
        let source_mips = env_prefilter::build_radiance_mip_chain(width, height, rgb_f32);
        if source_mips.is_empty() {
            return;
        }
        let max_dim = width.max(height);
        let mip_count = ((max_dim as f32).log2().floor() as u32 + 1).min(7);

        // Source texture — ordinary solid-angle-weighted radiance mips. The
        // GGX convolution selects among these according to each importance
        // sample's PDF, which preserves tiny HDR emitters without fireflies.
        // It remains separate because a texture cannot be sampled while one of
        // its mip levels is also a render attachment.
        let src_texture = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("sky_env_src"),
            size: gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: source_mips.len() as u32,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING
                | gpu::TextureUsages::COPY_DST
                | gpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        for (level, mip) in source_mips.iter().enumerate() {
            self.queue.write_texture(
                gpu::TexelCopyTextureInfo {
                    texture: &src_texture,
                    mip_level: level as u32,
                    origin: gpu::Origin3d::ZERO,
                    aspect: gpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&mip.rgba16),
                gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mip.width * 8),
                    rows_per_image: Some(mip.height),
                },
                gpu::Extent3d {
                    width: mip.width,
                    height: mip.height,
                    depth_or_array_layers: 1,
                },
            );
        }

        // Destination texture — full mip chain, RENDER_ATTACHMENT for
        // the prefilter passes plus TEXTURE_BINDING for sampling at
        // draw time.
        let texture = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("sky_env_texture"),
            size: gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING
                | gpu::TextureUsages::COPY_DST
                | gpu::TextureUsages::COPY_SRC
                | gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        // Mip 0 = exact copy of source (mirror reflection — no convolution).
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("env_prefilter_encoder"),
            });
        encoder.copy_texture_to_texture(
            gpu::TexelCopyTextureInfo {
                texture: &src_texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            gpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        // Source bind group — same for every mip's prefilter pass.
        let src_view = src_texture.create_view(&gpu::TextureViewDescriptor::default());
        let prefilter_bg = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("prefilter_src_bg"),
            layout: &self.prefilter_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: self.prefilter_uniform_buffer.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::TextureView(&src_view),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::Sampler(&self.env_sampler),
                },
            ],
        });

        // GGX-prefilter every mip 1..N-1 with roughness scaling. Mip 0
        // is the unmodified mirror radiance (copied above); higher mips
        // are progressively rougher. Diffuse irradiance now lives in a
        // separate dedicated texture, so the specular chain uses every
        // available mip — roughness = 1 samples the smallest mip for
        // the widest GGX lobe, with no mip stolen for diffuse use.
        for level in 1..mip_count {
            let mip_w = (width >> level).max(1);
            let mip_h = (height >> level).max(1);
            let roughness = level as f32 / (mip_count - 1) as f32;
            let sample_count = (128.0 + 384.0 * roughness).round();

            let uniforms = PrefilterUniforms {
                params: [roughness, sample_count, mip_w as f32, mip_h as f32],
            };
            self.queue.write_buffer(
                &self.prefilter_uniform_buffer,
                0,
                bytemuck::bytes_of(&uniforms),
            );

            let mip_view = texture.create_view(&gpu::TextureViewDescriptor {
                label: Some("prefilter_dst_mip_view"),
                base_mip_level: level,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(1),
                ..Default::default()
            });

            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("prefilter_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    &mip_view,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: None,
            });
            pass.set_pipeline(&self.prefilter_pipeline);
            pass.set_bind_group(0, &prefilter_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Dedicated diffuse irradiance texture — 128×64 equirect with
        // cosine-convolved radiance. 1024 samples / texel, one-shot.
        let diffuse_w: u32 = 128;
        let diffuse_h: u32 = 64;
        let diffuse_texture = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("sky_env_diffuse_texture"),
            size: gpu::Extent3d {
                width: diffuse_w,
                height: diffuse_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let diffuse_uniforms = PrefilterUniforms {
            params: [1.0, 1024.0, diffuse_w as f32, diffuse_h as f32],
        };
        self.queue.write_buffer(
            &self.prefilter_uniform_buffer,
            0,
            bytemuck::bytes_of(&diffuse_uniforms),
        );
        let diffuse_view_rt = diffuse_texture.create_view(&gpu::TextureViewDescriptor::default());
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("prefilter_diffuse_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    &diffuse_view_rt,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: None,
            });
            pass.set_pipeline(&self.prefilter_diffuse_pipeline);
            pass.set_bind_group(0, &prefilter_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));

        let view = texture.create_view(&gpu::TextureViewDescriptor::default());
        let bg = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("sky_bg"),
            layout: &self.sky_bind_group_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: self.sky_uniform_buffer.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::TextureView(&view),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::Sampler(&self.sky_sampler),
                },
            ],
        });

        // Rebuild lighting_bind_group so the scene shader's group 1
        // binding points at this env texture (for IBL ambient and
        // specular reflections). The lighting uniform buffer + BRDF
        // LUT bindings stay put — only env tex/sampler + diffuse view
        // change.
        let diffuse_view_bg = diffuse_texture.create_view(&gpu::TextureViewDescriptor::default());
        let new_lighting_bg = self.make_lighting_bind_group("lighting_bg", &view, &diffuse_view_bg);

        // Env textures feed the cached per-probe PerView bind groups.
        for bg in self.planar_probe_view_bgs.iter_mut() {
            *bg = None;
        }
        self.sky_texture = Some(texture);
        self.sky_bind_group = Some(bg);
        self.env_diffuse_texture = Some(diffuse_texture);
        self.lighting_bind_group = new_lighting_bg;
        self.pt_bg = [None, None];
        self.probe_trace_hw_bg_cache = [None, None];
        // EN-021 — the SSR bind group holds an env view; rebuild it when
        // a new HDR panorama is uploaded.
        self.ssr_bg_cache = None;
        self.ssr_layered_bg_cache = None;
        // The material path's per-view bind group holds env/diffuse views
        // too — re-wire it next frame so material surfaces pick up the
        // new panorama (and the live shadow views on first load).
        self.material_per_view_bg_live = false;
    }

    /// Whether a sky env map has been uploaded — controls whether
    /// end_frame_with_scene runs the sky pass.
    pub fn has_env_map(&self) -> bool {
        self.sky_bind_group.is_some()
    }

    /// Render the sky pass into `pass`. Caller must have already set
    /// up the render pass with the surface color attachment + depth
    /// attachment. Reconstructs the camera basis from the view matrix
    /// and uploads pre-scaled right/up vectors so the shader just
    /// needs to multiply by NDC components.
    fn render_sky_pass(&self, pass: &mut gpu::RenderPass<'_>, intensity: f32) {
        let bg = match &self.sky_bind_group {
            Some(b) => b,
            None => return,
        };
        // Extract camera basis from the view matrix. View is
        // world→camera, so its rows (== columns of the inverse) are
        // the camera's world-space axes. With column-major storage,
        // view[col][row] gives the standard layout: row 0 of view is
        // the world-space right vector of the camera, etc.
        let v = self.current_view_matrix;
        // view matrix layout (column-major):
        //   row 0 = camera right (world space)
        //   row 1 = camera up
        //   row 2 = -camera forward (right-handed lookAt convention)
        // We want forward in world space, so negate row 2.
        let right_world = [v[0][0], v[1][0], v[2][0]];
        let up_world = [v[0][1], v[1][1], v[2][1]];
        let forward_world = [-v[0][2], -v[1][2], -v[2][2]];

        // Pre-scale by tan(fovy/2) and aspect so the shader is a
        // single multiply-add per axis.
        let (pw, ph) = self.pipeline_size();
        let aspect = pw as f32 / ph.max(1) as f32;
        // Recover tan(fovy/2) from the projection matrix: for a
        // standard perspective P, P[1][1] = 1 / tan(fovy/2). So
        // tan(fovy/2) = 1 / P[1][1].
        let p = self.current_proj_matrix;
        let tan_half = if p[1][1].abs() > 1e-6 {
            1.0 / p[1][1]
        } else {
            1.0
        };

        // Camera position in the spare .w lanes and the clock in intensity.y, so
        // this path fills the same buffer layout as the procedural one. The
        // panorama sky itself draws no clouds — a static HDR already has whatever
        // clouds it was captured with — but the buffer is shared, so it is filled
        // honestly rather than with zeroes that would mean something elsewhere.
        let cam = self.current_camera_pos;
        let time = self.lighting_uniforms.wind[3];
        let uniforms = SkyUniforms {
            right: [
                right_world[0] * tan_half * aspect,
                right_world[1] * tan_half * aspect,
                right_world[2] * tan_half * aspect,
                cam[0],
            ],
            up: [
                up_world[0] * tan_half,
                up_world[1] * tan_half,
                up_world[2] * tan_half,
                cam[1],
            ],
            forward: [forward_world[0], forward_world[1], forward_world[2], cam[2]],
            intensity: [intensity, time, self.weather_params[0], self.sky_motion()],
            cloud: self.cloud_params,
            wind: self.lighting_uniforms.wind,
            prev_vp: self.sky_prev_vp(),
        };
        self.sky_uniform_buffer.write(&self.queue, &uniforms);
        pass.set_pipeline(&self.sky_pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }

    // EN-005 Phase 2 — procedural sky public surface

    /// Toggle the procedural-atmosphere sky. When enabled, the HDR
    /// pass renders a Hillaire 2020 atmosphere driven by `set_sun_direction`
    /// instead of sampling a static panorama. Defaults to off so games
    /// that already call `bloom_set_env_map` keep their existing look.
    pub fn set_procedural_sky(
        &mut self,
        enabled: bool,
        rayleigh_density: f32,
        mie_density: f32,
        ground_albedo: f32,
    ) {
        self.procedural_sky_enabled = enabled;
        self.rayleigh_density = rayleigh_density.max(0.0);
        self.mie_density = mie_density.max(0.0);
        self.ground_albedo = ground_albedo.clamp(0.0, 1.0);
        self.sky_view_dirty = true;
        if !enabled && self.lighting_bg_is_procedural {
            // Switching back to the panorama path — rebuild lighting
            // bind group pointing at whatever HDR (or the 1×1 default)
            // was last loaded.
            self.swap_lighting_bg_to_panorama();
        }
    }

    /// Whether procedural sky is currently active. Used by the HDR
    /// pass to pick between `render_procedural_sky_pass` and the
    /// panorama-based `render_sky_pass`.
    pub fn procedural_sky_enabled(&self) -> bool {
        self.procedural_sky_enabled
    }

    /// Set the sun direction (world space, points *toward* the sun) and
    /// intensity multiplier. The sky (its LUT, the procedural IBL and the
    /// derived tints) re-bakes once the sun is past a threshold from its
    /// last bake (renderer/sun_rebake.rs); the sun disk follows at once.
    pub fn set_sun_direction(&mut self, dx: f32, dy: f32, dz: f32, intensity: f32) {
        let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
        let dir = [dx / len, dy / len, dz / len];
        let intensity = intensity.max(0.0);
        self.sun_direction = dir;
        self.sun_intensity = intensity;
        if self.sun_rebake.due(dir, intensity) {
            self.sky_view_dirty = true;
        }
    }

    /// Recompute the sky-view LUT if the sun has moved (or atmosphere
    /// params changed) since the last bake. Called from the HDR pass
    /// before sampling the LUT in the procedural sky shader. No-op
    /// when the dirty flag is clear, so a static sun pays this cost
    /// exactly once.
    fn maybe_update_sky_view_lut(&mut self) {
        if !self.sky_view_dirty {
            return;
        }
        let params = SkyViewParams {
            sun: [
                self.sun_direction[0],
                self.sun_direction[1],
                self.sun_direction[2],
                self.sun_intensity,
            ],
            knobs: [
                self.rayleigh_density,
                self.mie_density,
                self.ground_albedo,
                0.0,
            ],
        };
        self.sky_view_uniform_buffer.write(&self.queue, &params);

        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("sky_view_lut_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("sky_view_lut_compute"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.sky_view_compute_pipeline);
            pass.set_bind_group(0, &self.sky_view_compute_bind_group, &[]);
            // 8×8 workgroups; round up to cover the full LUT.
            let gx = (SKY_VIEW_W + 7) / 8;
            let gy = (SKY_VIEW_H + 7) / 8;
            pass.dispatch_workgroups(gx, gy, 1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));

        // EN-005 Phase 3 — re-bake IBL from the freshly-updated sky-
        // view LUT so material reflections + ambient track the sun.
        self.bake_procedural_ibl();
        if !self.lighting_bg_is_procedural {
            self.swap_lighting_bg_to_procedural();
        }

        // EN-005 Phase 3 — auto-derive the sun-shaft tint from
        // atmospheric transmittance unless the user has overridden
        // it. Gives free physical sunset warmth.
        self.update_sun_shaft_color_from_transmittance();

        // EN-005 Phase 4 — auto-derive fog tint from the same LUT,
        // so distance haze tracks the sun. Cheap stand-in for full
        // 3D aerial-perspective LUT — captures the dominant signal
        // (warm fog at sunset, cool blue at noon) without the per-
        // frame compute pass + 3D texture binding plumbing.
        self.update_fog_color_from_atmosphere();

        self.sun_rebake
            .baked(self.sun_direction, self.sun_intensity);
        self.sky_view_dirty = false;
    }

    /// EN-005 Phase 3 — re-render the procedural sky into the IBL
    /// equirect texture and run the existing GGX prefilter chain
    /// over its mip levels (plus the diffuse irradiance pass).
    /// Cheap (sub-millisecond on desktop), but only runs when the
    /// sun has actually moved.
    fn bake_procedural_ibl(&mut self) {
        let proc_w = self.procedural_sky_equirect_texture.width();
        let proc_h = self.procedural_sky_equirect_texture.height();
        let mip_count = self.procedural_sky_equirect_texture.mip_level_count();

        // Update the bake-pipeline uniform (just dest dims).
        let dims = [proc_w as f32, proc_h as f32, 0.0_f32, 0.0_f32];
        self.queue.write_buffer(
            &self.procedural_ibl_uniform_buffer,
            0,
            bytemuck::cast_slice(&dims),
        );

        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("procedural_ibl_encoder"),
            });

        // --- Step 1: render sky-view LUT → mip 0 of equirect ---
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("procedural_ibl_bake_mip0"),
                color: &[Some(gpu::ColorTarget::new(
                    &self.procedural_sky_equirect_mip0_view,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: None,
            });
            pass.set_pipeline(&self.procedural_ibl_pipeline);
            pass.set_bind_group(0, &self.procedural_ibl_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // --- Step 2: GGX prefilter mips 1..N ---
        for level in 1..mip_count {
            let mip_w = (proc_w >> level).max(1);
            let mip_h = (proc_h >> level).max(1);
            let roughness = level as f32 / (mip_count - 1) as f32;
            let sample_count = (128.0 + 384.0 * roughness).round();
            let uniforms = PrefilterUniforms {
                params: [roughness, sample_count, mip_w as f32, mip_h as f32],
            };
            self.queue.write_buffer(
                &self.prefilter_uniform_buffer,
                0,
                bytemuck::bytes_of(&uniforms),
            );

            let mip_view =
                self.procedural_sky_equirect_texture
                    .create_view(&gpu::TextureViewDescriptor {
                        label: Some("procedural_ibl_dst_mip"),
                        base_mip_level: level,
                        mip_level_count: Some(1),
                        ..Default::default()
                    });

            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("procedural_ibl_prefilter_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    &mip_view,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: None,
            });
            pass.set_pipeline(&self.prefilter_pipeline);
            pass.set_bind_group(0, &self.procedural_prefilter_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // --- Step 3: diffuse irradiance pass ---
        let diffuse_w = self.procedural_env_diffuse_texture.width();
        let diffuse_h = self.procedural_env_diffuse_texture.height();
        let diffuse_uniforms = PrefilterUniforms {
            params: [1.0, 1024.0, diffuse_w as f32, diffuse_h as f32],
        };
        self.queue.write_buffer(
            &self.prefilter_uniform_buffer,
            0,
            bytemuck::bytes_of(&diffuse_uniforms),
        );
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("procedural_ibl_diffuse_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    &self.procedural_env_diffuse_view,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: None,
            });
            pass.set_pipeline(&self.prefilter_diffuse_pipeline);
            pass.set_bind_group(0, &self.procedural_prefilter_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Sample the transmittance LUT for the current sun direction
    /// at sea level and write the resulting tint into
    /// `sun_shaft_color`. RFC 0002 sub-RFC #1: shafts auto-warm at
    /// sunset when the procedural sky is on. Skipped when the user
    /// has set a manual override via `set_sun_shaft_color`.
    fn update_sun_shaft_color_from_transmittance(&mut self) {
        if self.sun_shaft_color_user_override {
            return;
        }
        // Sample at sea level (matches sky-view LUT camera height);
        // mu = sun.y is cos(sun-zenith) for an observer looking up
        // toward the sun.
        let r0 = 6360.0 + 0.5; // matches sky-view shader
        let mu = self.sun_direction[1];
        let lut = &self.transmittance_lut_cpu;
        let t =
            atmosphere_lut::sample_transmittance_lut(lut, TRANSMITTANCE_W, TRANSMITTANCE_H, r0, mu);
        // Multiply by sun radiance scalar; matches sun-disk's `vec3(20)
        // * t_sun * intensity` so shafts and the disk warm together.
        let radiance_scale = 1.0_f32; // shafts are tinted, not lit-additive — keep unscaled
        self.sun_shaft_color = [
            t[0] * radiance_scale * self.sun_intensity,
            t[1] * radiance_scale * self.sun_intensity,
            t[2] * radiance_scale * self.sun_intensity,
        ];
    }

    /// EN-005 V2 — bake the aerial-perspective 3D LUT for the
    /// current camera + sun. Called each frame from
    /// `end_frame_with_scene` before scene_compose runs (which
    /// samples the LUT). The LUT depends on the camera transform,
    /// so unlike the sky-view LUT it can't be gated on a dirty
    /// flag — every frame's view is unique.
    fn dispatch_aerial_perspective_lut(&mut self) {
        // Compute inverse VP from current view + projection.
        let v = self.current_view_matrix;
        let p = self.current_proj_matrix;
        // Multiply column-major: vp = p * v
        let mut vp = [[0.0_f32; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let mut s = 0.0;
                for k in 0..4 {
                    s += p[k][r] * v[c][k];
                }
                vp[c][r] = s;
            }
        }
        let inv_vp = util::mat4_invert(vp);

        // Camera world position from the view matrix. View is
        // world→camera, so cam_pos = -R^T * t where R is rotation,
        // t is the translation column. Equivalent: invert view and
        // take its translation column.
        let inv_view = util::mat4_invert(v);
        let cam_pos = [inv_view[3][0], inv_view[3][1], inv_view[3][2]];

        let params = AerialParams {
            cam_pos: [cam_pos[0], cam_pos[1], cam_pos[2], AERIAL_MAX_DIST_KM],
            inv_vp,
            sun: [
                self.sun_direction[0],
                self.sun_direction[1],
                self.sun_direction[2],
                self.sun_intensity,
            ],
            knobs: [
                self.rayleigh_density,
                self.mie_density,
                self.aerial_strength,
                0.0,
            ],
        };
        self.aerial_perspective_uniform_buffer
            .write(&self.queue, &params);

        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("aerial_perspective_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("aerial_perspective_compute"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.aerial_perspective_pipeline);
            pass.set_bind_group(0, &self.aerial_perspective_bind_group, &[]);
            let gx = (AERIAL_W + 7) / 8;
            let gy = (AERIAL_H + 7) / 8;
            pass.dispatch_workgroups(gx, gy, AERIAL_D);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// EN-005 Phase 4 — derive a sky-tinted fog color from the
    /// atmosphere. Approximates "what color would you see looking at
    /// the distant horizon" by blending a midday-blue baseline with a
    /// transmittance-derived sunset warm tint, gated by the sun
    /// elevation. Skipped when the user has set a manual override
    /// via `set_fog_color`.
    ///
    /// This is a CPU analytic stand-in for a full 3D aerial-
    /// perspective LUT — enough to make distance haze read as "tied
    /// to the sky" without per-frame compute or per-fragment 3D
    /// texture sampling.
    fn update_fog_color_from_atmosphere(&mut self) {
        if self.fog_color_user_override {
            return;
        }
        // Sun-zenith cosine. Clamped so a sun slightly below the
        // horizon still tints the fog (matches the procedural sky's
        // -0.05 cutoff for the sun disk).
        let mu_s = self.sun_direction[1].max(-0.05);
        let day_factor = (mu_s.max(0.0) * 2.0).clamp(0.0, 1.0);

        // Sample transmittance for a horizon-grazing ray. Gives the
        // R/G/B ratio of light surviving the long path through dense
        // air — the dominant signal behind sunset orange.
        let r0 = 6360.0 + 0.5;
        let lut = &self.transmittance_lut_cpu;
        let horizon_t = atmosphere_lut::sample_transmittance_lut(
            lut,
            TRANSMITTANCE_W,
            TRANSMITTANCE_H,
            r0,
            0.05, // ~3° above horizon
        );

        // Two end-points the model interpolates between as the sun
        // descends. Numbers tuned to read well at default exposure.
        let midday_blue = [0.45_f32, 0.55, 0.70];
        let sunset_warm = [horizon_t[0] * 0.9, horizon_t[1] * 0.55, horizon_t[2] * 0.25];

        let mix_factor = (1.0 - day_factor).powf(0.5);
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let color = [
            lerp(midday_blue[0], sunset_warm[0], mix_factor),
            lerp(midday_blue[1], sunset_warm[1], mix_factor),
            lerp(midday_blue[2], sunset_warm[2], mix_factor),
        ];

        // Dim toward night so the fog doesn't keep glowing after sunset.
        let intensity_scale = 0.4 + 0.6 * day_factor;
        self.fog_color = [
            color[0] * intensity_scale,
            color[1] * intensity_scale,
            color[2] * intensity_scale,
        ];
    }

    /// Render the procedural sky into `pass`. Mirrors `render_sky_pass`
    /// but samples the sky-view LUT (built by `maybe_update_sky_view_lut`)
    /// instead of an HDR panorama. Caller is responsible for invoking
    /// `maybe_update_sky_view_lut` *before* opening the render pass —
    /// compute dispatches can't be nested inside a render pass.
    fn render_procedural_sky_pass(&self, pass: &mut gpu::RenderPass<'_>, intensity: f32) {
        // Update sky uniforms (same camera basis as panorama path).
        let v = self.current_view_matrix;
        let right_world = [v[0][0], v[1][0], v[2][0]];
        let up_world = [v[0][1], v[1][1], v[2][1]];
        let forward_world = [-v[0][2], -v[1][2], -v[2][2]];
        let (pw, ph) = self.pipeline_size();
        let aspect = pw as f32 / ph.max(1) as f32;
        let p = self.current_proj_matrix;
        let tan_half = if p[1][1].abs() > 1e-6 {
            1.0 / p[1][1]
        } else {
            1.0
        };

        // Camera position rides in the spare .w lanes: the cloud deck is anchored
        // in WORLD space (so its shadow lands under it), which means the sky pass
        // needs to know where the camera IS and not merely where it is looking.
        let cam = self.current_camera_pos;
        let uniforms = SkyUniforms {
            right: [
                right_world[0] * tan_half * aspect,
                right_world[1] * tan_half * aspect,
                right_world[2] * tan_half * aspect,
                cam[0],
            ],
            up: [
                up_world[0] * tan_half,
                up_world[1] * tan_half,
                up_world[2] * tan_half,
                cam[1],
            ],
            forward: [forward_world[0], forward_world[1], forward_world[2], cam[2]],
            // .y carries current time (seconds) so the cloud deck can drift.
            intensity: [
                intensity,
                self.lighting_uniforms.wind[3],
                self.weather_params[0],
                self.sky_motion(),
            ],
            cloud: self.cloud_params,
            wind: self.lighting_uniforms.wind,
            prev_vp: self.sky_prev_vp(),
        };
        self.sky_uniform_buffer.write(&self.queue, &uniforms);

        // Sun disk parameters. Real solar disk is ~0.27° (4.7 mrad);
        // we exaggerate slightly for visibility at default exposure.
        let sun = SunUniforms {
            sun: [
                self.sun_direction[0],
                self.sun_direction[1],
                self.sun_direction[2],
                self.sun_intensity,
            ],
            params: [0.012, 0.6, 0.0, 0.0], // ~0.7° disk, moderate limb darkening
        };
        self.procedural_sun_uniform_buffer.write(&self.queue, &sun);

        pass.set_pipeline(&self.procedural_sky_pipeline);
        pass.set_bind_group(0, &self.procedural_sky_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Get the current view-projection matrix (set by begin_mode_3d).
    pub fn vp_matrix(&self) -> [[f32; 4]; 4] {
        self.current_vp_matrix
    }

    /// Get the current camera position (set by begin_mode_3d).
    pub fn camera_pos(&self) -> [f32; 3] {
        self.current_camera_pos
    }

    /// Get the inverse VP matrix for unprojecting screen coords to world rays.
    pub fn inverse_vp_matrix(&self) -> [[f32; 4]; 4] {
        self.current_inv_vp_matrix
    }

    /// Get the 3D uniform bind group layout (for creating per-node uniform bind groups).
    pub fn uniform_3d_layout(&self) -> &gpu::BindGroupLayout {
        &self.uniform_3d_layout
    }

    /// Get texture bind groups (for scene graph rendering).
    pub fn texture_bind_groups_slice(&self) -> &[gpu::BindGroup] {
        &self.texture_bind_groups
    }

    pub(crate) fn imported_refraction_enabled(&self) -> bool {
        self.imported_refraction_enabled
    }

    /// Selected imported-transmission mode: 0 = legacy opt-out, 1 = native
    /// scene-color/depth refraction, 2 = constrained environment refraction.
    pub fn imported_refraction_mode_code(&self) -> u32 {
        if !self.imported_refraction_enabled {
            0
        } else if cfg!(fold_scene_inputs) {
            2
        } else {
            1
        }
    }

    /// Compile the imported-refraction shader/layout only when a contributing
    /// material first appears. Opaque-only applications therefore pay no
    /// shader-compilation, pipeline, or bind-group cost for this feature.
    fn ensure_scene_refraction_resources(&mut self) {
        if !self.imported_refraction_enabled || self.scene_refractive_pipeline.is_some() {
            return;
        }

        let material_layout =
            layered_pbr_refraction::create_scene_refractive_material_layout(&self.device);
        let base_source = specialized_scene_shader_source(
            self.froxel.is_some(),
            self.shadow_map.virtual_map.requested(),
        );
        let screen_space_reflections = cfg!(not(fold_scene_inputs))
            && refractive_reflections::refractive_reflection_hierarchy_enabled();
        #[cfg(not(fold_scene_inputs))]
        if screen_space_reflections {
            self.scene_refractive_inputs_layout =
                Some(refractive_reflections::create_inputs_layout(&self.device));
            self.scene_refractive_reflection_params_buffer =
                Some(refractive_reflections::create_params_buffer(&self.device));
        }
        let source = scene_refractive_shader_source(
            &base_source,
            cfg!(fold_scene_inputs),
            screen_space_reflections,
            false,
        );
        let shader = self
            .device
            .create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("scene_refractive_shader"),
                source: gpu::ShaderSource::Wgsl(source.into()),
            });
        #[cfg(fold_scene_inputs)]
        let bind_group_layouts = vec![
            Some(&self.uniform_3d_layout),
            Some(&self.lighting_layout),
            Some(&material_layout),
            Some(&self.joint_layout),
        ];
        #[cfg(not(fold_scene_inputs))]
        let bind_group_layouts = vec![
            Some(&self.uniform_3d_layout),
            Some(&self.lighting_layout),
            Some(&material_layout),
            Some(&self.joint_layout),
            Some(
                self.scene_refractive_inputs_layout
                    .as_ref()
                    .unwrap_or(&self.material_system.layouts.scene_inputs),
            ),
        ];
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("scene_refractive_pipeline_layout"),
                bind_group_layouts: &bind_group_layouts,
                immediate_size: 0,
            });

        let create_pipeline = |label: &'static str, cull_mode: Option<gpu::Face>| {
            MeshPipelines::lazy(
                &self.device,
                &gpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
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
                                // The shader composites against the immutable
                                // pre-translucency snapshot and emits alpha=1.
                                // Replace avoids applying the background twice.
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
                            }),
                            Some(gpu::ColorTargetState {
                                format: VELOCITY_FORMAT,
                                blend: None,
                                write_mask: gpu::ColorWrites::ALL,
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
        self.scene_refractive_pipeline = Some(create_pipeline(
            "scene_refractive_pipeline",
            Some(gpu::Face::Back),
        ));
        self.scene_refractive_double_sided_pipeline = Some(create_pipeline(
            "scene_refractive_double_sided_pipeline",
            None,
        ));
        self.created_pipelines(2);
        self.scene_refractive_material_layout = Some(material_layout);

        log::info!(
            "bloom materials: imported refraction enabled (source={}, \
             reflection={}, \
             directional_shadow=lazy-nearest-layer-rgb-depth, \
             temporal_velocity=per-object)",
            if cfg!(fold_scene_inputs) {
                "environment fallback: four-bind-group target"
            } else {
                "scene-color/depth snapshot"
            },
            if screen_space_reflections {
                "bounded-screen-space-then-environment"
            } else {
                "environment"
            },
        );
    }

    /// Compile the two-stream TEXCOORD_1 variant only after a usable physical
    /// texture requests it. The established UV0 pipelines and `Vertex3D`
    /// layout remain untouched.
    fn ensure_scene_refraction_uv1_resources(&mut self) {
        if !self.imported_refraction_enabled || self.scene_refractive_uv1_pipeline.is_some() {
            return;
        }
        self.ensure_scene_refraction_resources();
        let material_layout = self
            .scene_refractive_material_layout
            .as_ref()
            .expect("ordinary imported-refraction resources initialize first");
        let base_source = specialized_scene_shader_source(
            self.froxel.is_some(),
            self.shadow_map.virtual_map.requested(),
        );
        #[cfg(fold_scene_inputs)]
        let screen_space_reflections = false;
        #[cfg(not(fold_scene_inputs))]
        let screen_space_reflections = self.scene_refractive_inputs_layout.is_some();
        let source = scene_refractive_shader_source(
            &base_source,
            cfg!(fold_scene_inputs),
            screen_space_reflections,
            true,
        );
        let shader = self
            .device
            .create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("scene_refractive_uv1_shader"),
                source: gpu::ShaderSource::Wgsl(source.into()),
            });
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
        let layout = self
            .device
            .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("scene_refractive_uv1_pipeline_layout"),
                bind_group_layouts: &bind_group_layouts,
                immediate_size: 0,
            });
        let vertex_layouts = [Vertex3D::desc(), secondary_uv_desc()];
        let create_pipeline = |label: &'static str, cull_mode: Option<gpu::Face>| {
            MeshPipelines::lazy(
                &self.device,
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
        self.scene_refractive_uv1_pipeline = Some(create_pipeline(
            "scene_refractive_uv1_pipeline",
            Some(gpu::Face::Back),
        ));
        self.scene_refractive_uv1_double_sided_pipeline = Some(create_pipeline(
            "scene_refractive_uv1_double_sided_pipeline",
            None,
        ));
        self.created_pipelines(2);
        log::info!(
            "bloom materials: lazy physical TEXCOORD_1 stream enabled \
             (8 bytes/vertex on UV1 refractors only)"
        );
    }

    /// Build a scene-pipeline material uniform buffer holding the
    /// per-material scalar factors. Called once per material — the
    /// bind group below references this buffer.
    pub fn create_scene_material_uniform(
        &self,
        metallic: f32,
        roughness: f32,
        emissive: [f32; 3],
        has_mr_texture: bool,
        specular_glossiness_factor: Option<[f32; 4]>,
        alpha_cutoff: f32,
        alpha_coverage_mips: bool,
        texture_transforms: [crate::models::MaterialTextureAffineTransform;
            crate::models::StandardMaterialTextureSlot::COUNT],
        normal_scale: [f32; 2],
        occlusion_strength: f32,
    ) -> gpu::Buffer {
        use crate::gpu::util::DeviceExt;
        let uniforms = SceneMaterialUniforms::new(
            metallic,
            roughness,
            emissive,
            has_mr_texture,
            specular_glossiness_factor,
            alpha_cutoff,
            alpha_coverage_mips,
            texture_transforms,
            normal_scale,
            occlusion_strength,
        );
        self.device
            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("scene_material_uniform"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            })
    }

    /// Alpha-tested shadow-caster bind group (base colour + sampler +
    /// cutoff) for the shadow pass's cutout pipeline. Same construction the
    /// cached-model path uses; exposed so scene-graph nodes with MASK
    /// materials cast dappled shadows instead of solid card silhouettes.
    /// The cutoff uniform buffer stays alive via the bind group.
    pub fn create_shadow_cutout_bg(
        &self,
        base_color_idx: u32,
        cutoff: f32,
        alpha_coverage_mips: bool,
        uv_transform: crate::models::MaterialTextureAffineTransform,
    ) -> gpu::BindGroup {
        use crate::gpu::util::DeviceExt;
        let cutoff_buf = self
            .device
            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("shadow_cutout_cutoff"),
                contents: bytemuck::cast_slice(&[
                    [
                        cutoff,
                        if alpha_coverage_mips { 1.0 } else { 0.0 },
                        0.0,
                        0.0,
                    ],
                    uv_transform.row_0,
                    uv_transform.row_1,
                ]),
                usage: gpu::BufferUsages::UNIFORM,
            });
        let bi = base_color_idx as usize;
        let base_tex = if base_color_idx == 0 || bi >= self.textures.len() {
            &self.textures[0]
        } else {
            &self.textures[bi]
        };
        let base_view = base_tex.create_view(&gpu::TextureViewDescriptor::default());
        self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("shadow_cutout_bg"),
            layout: &self.shadow_map.cutout_tex_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&base_view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: cutoff_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Build a scene-pipeline material bind group.
    ///
    /// Each of the four texture indices can be zero to mean 'not
    /// present' — we substitute a sensible default so the fragment
    /// shader doesn't need per-slot presence flags:
    ///   • base color  → textures[0] (white)
    ///   • normal map  → flat (0,0,1) texture — TBN becomes a no-op
    ///   • MR texture  → white (roughness=1, metallic=1 before factor)
    ///   • emissive    → white — multiplied by emissive_factor, which
    ///     is zero for non-emissive materials, giving 0.
    pub fn create_scene_material_bg(
        &self,
        base_color_tex_idx: u32,
        normal_tex_idx: u32,
        metallic_roughness_tex_idx: u32,
        emissive_tex_idx: u32,
        occlusion_tex_idx: u32,
        material_uniform: &gpu::Buffer,
    ) -> gpu::BindGroup {
        let view_or_white = |idx: u32| -> gpu::TextureView {
            let i = idx as usize;
            let tex = if idx == 0 || i >= self.textures.len() {
                &self.textures[0]
            } else {
                &self.textures[i]
            };
            tex.create_view(&gpu::TextureViewDescriptor::default())
        };

        let base_view = view_or_white(base_color_tex_idx);
        let mr_view = view_or_white(metallic_roughness_tex_idx);
        let em_view = view_or_white(emissive_tex_idx);
        // Occlusion default = white texture: shader does
        // `mix(1.0, occlusion, strength)`, so a white sample gives
        // 1.0 (no occlusion) regardless of strength.
        let occ_view = view_or_white(occlusion_tex_idx);

        // Normal map uses the flat-normal default when not specified
        // (white here would give incorrect perturbation since it
        // decodes to (1, 1, 1) in tangent space instead of (0, 0, 1)).
        // All four view locals live until after create_bind_group, so
        // taking references to them is safe.
        let normal_view_owned =
            if normal_tex_idx == 0 || (normal_tex_idx as usize) >= self.textures.len() {
                None
            } else {
                Some(
                    self.textures[normal_tex_idx as usize]
                        .create_view(&gpu::TextureViewDescriptor::default()),
                )
            };
        let normal_view_ref: &gpu::TextureView = normal_view_owned
            .as_ref()
            .unwrap_or(&self.default_normal_view);

        self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("scene_material_bg"),
            layout: &self.scene_material_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&base_view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::TextureView(normal_view_ref),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 4,
                    resource: gpu::BindingResource::TextureView(&mr_view),
                },
                gpu::BindGroupEntry {
                    binding: 5,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 6,
                    resource: gpu::BindingResource::TextureView(&em_view),
                },
                gpu::BindGroupEntry {
                    binding: 7,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 8,
                    resource: material_uniform.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 9,
                    resource: gpu::BindingResource::TextureView(&occ_view),
                },
                gpu::BindGroupEntry {
                    binding: 10,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    /// Build the dedicated material group for a contributing transmission
    /// material. The ordinary group remains intact and is still used by the
    /// kill-switch fallback; this allocation exists only for refractive draws.
    pub(crate) fn create_scene_refractive_material_bg(
        &mut self,
        base_color_tex_idx: u32,
        normal_tex_idx: u32,
        metallic_roughness_tex_idx: u32,
        emissive_tex_idx: u32,
        occlusion_tex_idx: u32,
        material_uniform: &gpu::Buffer,
        transmission: crate::models::MaterialTransmission,
        has_secondary_tex_coords: bool,
    ) -> Option<(gpu::Buffer, gpu::BindGroup, bool)> {
        if !self.imported_refraction_enabled || !transmission.is_active() {
            return None;
        }
        self.ensure_scene_refraction_resources();

        let usable_texture = |binding: Option<crate::models::MaterialTextureBinding>| {
            binding.and_then(|binding| {
                match binding.transform.tex_coord {
                    0 => {}
                    1 if has_secondary_tex_coords => {}
                    1 => {
                        log::warn!(
                            "bloom materials: physical texture requests TEXCOORD_1 but \
                             this primitive has no valid secondary UV stream; using the \
                             scalar physical factor"
                        );
                        return None;
                    }
                    tex_coord => {
                        log::warn!(
                            "bloom materials: physical texture TEXCOORD_{tex_coord} is \
                             preserved but only TEXCOORD_0/1 are renderable; using the \
                             scalar physical factor"
                        );
                        return None;
                    }
                }
                binding
                    .runtime_texture_idx
                    .filter(|index| *index != 0 && (*index as usize) < self.textures.len())
                    .map(|index| (index, binding.transform.tex_coord))
            })
        };
        let transmission_texture_binding = usable_texture(transmission.texture);
        let thickness_texture_binding = usable_texture(transmission.thickness_texture);
        let uses_uv1 = [transmission_texture_binding, thickness_texture_binding]
            .into_iter()
            .flatten()
            .any(|(_, tex_coord)| tex_coord == 1);
        if uses_uv1 {
            self.ensure_scene_refraction_uv1_resources();
            if self.scene_refractive_reactive_pipeline.is_some() {
                self.ensure_scene_refraction_reactive_uv1_resources();
            }
        }
        if self.shadow_map.enabled {
            self.ensure_transmitted_shadow_resources();
            if uses_uv1 {
                self.ensure_transmitted_shadow_uv1_resources();
            }
        }
        let layout = self
            .scene_refractive_material_layout
            .as_ref()
            .expect("refractive material layout is initialized with its pipelines");
        let transmission_texture = transmission_texture_binding.map(|(index, _)| index);
        let thickness_texture = thickness_texture_binding.map(|(index, _)| index);
        let physical = SceneTransmissionUniforms::new(
            transmission,
            transmission_texture.is_some(),
            thickness_texture.is_some(),
        );
        let physical_uniform = self
            .device
            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("scene_transmission_uniform"),
                contents: bytemuck::bytes_of(&physical),
                usage: gpu::BufferUsages::UNIFORM,
            });

        let view_or_white = |index: u32| {
            let texture = self
                .textures
                .get(index as usize)
                .unwrap_or(&self.textures[0]);
            texture.create_view(&gpu::TextureViewDescriptor::default())
        };
        let base_view = view_or_white(base_color_tex_idx);
        let mr_view = view_or_white(metallic_roughness_tex_idx);
        let emissive_view = view_or_white(emissive_tex_idx);
        let occlusion_view = view_or_white(occlusion_tex_idx);
        let transmission_view = view_or_white(transmission_texture.unwrap_or(0));
        let thickness_view = view_or_white(thickness_texture.unwrap_or(0));
        let normal_view_owned = self
            .textures
            .get(normal_tex_idx as usize)
            .filter(|_| normal_tex_idx != 0)
            .map(|texture| texture.create_view(&gpu::TextureViewDescriptor::default()));
        let normal_view = normal_view_owned
            .as_ref()
            .unwrap_or(&self.default_normal_view);

        let bind_group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("scene_refractive_material_bg"),
            layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&base_view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::TextureView(normal_view),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 4,
                    resource: gpu::BindingResource::TextureView(&mr_view),
                },
                gpu::BindGroupEntry {
                    binding: 5,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 6,
                    resource: gpu::BindingResource::TextureView(&emissive_view),
                },
                gpu::BindGroupEntry {
                    binding: 7,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 8,
                    resource: material_uniform.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 9,
                    resource: gpu::BindingResource::TextureView(&occlusion_view),
                },
                gpu::BindGroupEntry {
                    binding: 10,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 11,
                    resource: gpu::BindingResource::TextureView(&transmission_view),
                },
                gpu::BindGroupEntry {
                    binding: 12,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 13,
                    resource: gpu::BindingResource::TextureView(&thickness_view),
                },
                gpu::BindGroupEntry {
                    binding: 14,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 15,
                    resource: physical_uniform.as_entire_binding(),
                },
            ],
        });
        Some((physical_uniform, bind_group, uses_uv1))
    }

    fn flush_lighting_uniforms(&mut self) {
        let batch = self.lighting_upload_tracker.plan(&self.lighting_uniforms);
        let bytes = bytemuck::bytes_of(&*self.lighting_uniforms);
        for range in batch.ranges() {
            self.queue.write_buffer(
                &self.lighting_buffer,
                range.start as u64,
                &bytes[range.clone()],
            );
        }
    }

    pub fn begin_frame(&mut self) {
        self.texture_streaming_tick();
        self.lighting_upload_tracker.begin_frame();
        self.cull_frame_stats.begin_frame();
        self.frame_resource_stats
            .begin_frame(self.total_pipeline_creation_count());
        self.vertices_2d.clear();
        self.indices_2d.clear();
        self.draw_calls_2d.clear();
        self.vertices_3d.clear();
        self.indices_3d.clear();
        self.draw_calls_3d.clear();
        self.immediate_cast_shadows = true;
        self.immediate_dissolve = 0.0;
        self.immediate_local_cast = true;
        self.material_system.draw_local_cast = true;
        self.immediate_motion.begin_frame();
        #[cfg(feature = "models3d")]
        if let Some(virtual_geometry) = self.virtual_geometry.as_mut() {
            virtual_geometry.begin_frame(&self.device);
        }
        self.begin_skin_motion_frame();
        self.begin_cached_model_frame();
        self.has_blend_model_draws = false;
        self.has_layered_blend_model_draws = false;
        self.has_refractive_model_draws = false;
        self.has_refractive_scene_nodes = false;
        self.iridescence_ssr_active = false;
        self.weighted_transparency_active = false;
        self.temporal_reactive_active = false;
        self.taa_history_written = false;
        self.exposure_history_written = false;
        self.temporal_camera_cut_active = false;
        // PT-6 — normally consumed by rebuild_instance_data (mem::take);
        // this clear covers frames where the accel path is skipped
        // (PT and Lumen both off) so the registry can't grow unbounded.
        self.pt_dynamic_draws.clear();
        self.pt_dyn_still.pose.clear();
        self.next_model_uniform_slot = 0;
        self.current_texture_3d = 0;
        self.current_uniform_idx = 0;
        self.uniform_slot_count = 0;
        self.render_mode = RenderMode::ScreenSpace;
        // Phase 1c — clear last frame's material draws so the new
        // frame's submissions start from an empty list. EN-022: the
        // reset also rotates the per-slot model history and pins the
        // previous frame's VP for motion-vector reconstruction.
        self.material_system.commands.clear();
        self.material_system.translucent_commands.clear();
        self.material_system.reset_draw_slot(self.prev_vp_matrix);

        // Write identity uniforms to slot 0 (2D uses logical points,
        // not physical pixels — see Renderer::new).
        let w = self.logical_width as f32;
        let h = self.logical_height as f32;
        let uniforms = Uniforms2D {
            screen_size: [w, h],
            _pad: [0.0; 2],
            view_proj: IDENTITY_MAT4,
        };
        self.queue
            .write_buffer(&self.uniform_buffers[0], 0, bytemuck::bytes_of(&uniforms));

        // Reset lighting to defaults (clears additional lights too).
        // Preserve env_intensity — it's set once at app init via
        // set_env_intensity, not per-frame, so the default-reset
        // would clobber it. camera_pos.xyz gets rewritten below by
        // begin_mode_3d with the actual camera position.
        // So are the cut-out card settings in frame_misc.yzw (x is rewritten every frame).
        let preserved_env_intensity = self.lighting_uniforms.camera_pos[3];
        let preserved_frame_misc = self.lighting_uniforms.frame_misc;
        // (set_vertex_occlusion is a setting: bounce_terms.z survives the reset)
        let preserved_vertex_occlusion = self.lighting_uniforms.bounce_terms[2];
        // Baked irradiance belongs to the loaded scene, including across begin_frame; so does the bounce grid
        // (set_bounce_grid; the bounce's strength and terms are per frame and go back to off here).
        *self.lighting_uniforms = LightingUniforms {
            probe_origin: self.lighting_uniforms.probe_origin,
            probe_step: self.lighting_uniforms.probe_step,
            probe_sh: self.lighting_uniforms.probe_sh,
            bounce_origin: self.lighting_uniforms.bounce_origin,
            bounce_cells: self.lighting_uniforms.bounce_cells,
            ..LightingUniforms::defaults()
        };
        self.lighting_uniforms.camera_pos[3] = preserved_env_intensity;
        self.lighting_uniforms.frame_misc = preserved_frame_misc;
        self.lighting_uniforms.bounce_terms[2] = preserved_vertex_occlusion;
        // (set_traced_gi is a setting too: bounce_terms.w says the forward diffuse gives way)
        self.lighting_uniforms.bounce_terms[3] = self.bounce_terms_w();
        // The weather is a setting, not per-frame state: it must be in the
        // block for every path that draws with it, including the direct 2D
        // one, which never runs the material system's begin-frame.
        self.lighting_uniforms.weather = self.weather_params;
        self.clear_additional_lights();
    }

    /// Submit a rendered frame while preserving the swapchain's normal
    /// frames-in-flight back-pressure for surface-less targets. Without
    /// this, an uncapped batch can enqueue hundreds of frames faster than
    /// Metal completes them; command-owned transient buffers then stay live
    /// until the queue catches up and eventually exhaust GPU address space.
    fn submit_frame_commands(&mut self, command_buffer: gpu::CommandBuffer) {
        const MAX_HEADLESS_FRAMES_IN_FLIGHT: usize = 3;

        let submission = self.queue.submit(std::iter::once(command_buffer));
        if self.surface.is_some() {
            return;
        }

        self.headless_in_flight.push_back(submission);
        if self.headless_in_flight.len() > MAX_HEADLESS_FRAMES_IN_FLIGHT {
            let oldest = self
                .headless_in_flight
                .pop_front()
                .expect("headless submission queue length was checked");
            #[cfg(not(target_arch = "wasm32"))]
            let _ = self.device.poll(gpu::PollType::Wait {
                submission_index: Some(oldest),
                timeout: None,
            });
        }
    }

    /// Rebuild the material system's per-view bind group with the LIVE
    /// env / BRDF / shadow resources. The group created at material-system
    /// init binds 1×1 stubs ("Phase 2 wires them" — this is that wiring):
    /// the zero-init stub depth views read 0.0 at every texel, so any
    /// in-frustum fragment compared as "occluded" and the whole material
    /// path (terrain, grass, water) rendered sunless and shadowless while
    /// the planar-probe path — which builds a live group per frame —
    /// showed correct shadows in reflections. Mirrors that probe group
    /// exactly (mod.rs "planar_probe_per_view_bg_live").
    fn refresh_material_per_view_bg(&mut self) {
        let sky_view_owned: Option<gpu::TextureView> = self
            .sky_texture
            .as_ref()
            .map(|t| t.create_view(&Default::default()));
        let env_view: &gpu::TextureView = sky_view_owned
            .as_ref()
            .unwrap_or(&self.scene_env_default_view);
        let diffuse_view_owned: Option<gpu::TextureView> = self
            .env_diffuse_texture
            .as_ref()
            .map(|t| t.create_view(&Default::default()));
        let env_diffuse_view: &gpu::TextureView = diffuse_view_owned
            .as_ref()
            .unwrap_or(&self.scene_env_default_view);

        let mut entries = vec![
            gpu::BindGroupEntry {
                binding: 0,
                resource: self.material_system.per_view_buffer.as_entire_binding(),
            },
            gpu::BindGroupEntry {
                binding: 1,
                resource: gpu::BindingResource::TextureView(env_view),
            },
            gpu::BindGroupEntry {
                binding: 2,
                resource: gpu::BindingResource::Sampler(&self.env_sampler),
            },
            gpu::BindGroupEntry {
                binding: 3,
                resource: gpu::BindingResource::TextureView(env_diffuse_view),
            },
            gpu::BindGroupEntry {
                binding: 4,
                resource: gpu::BindingResource::TextureView(&self.brdf_lut_view),
            },
            gpu::BindGroupEntry {
                binding: 5,
                resource: gpu::BindingResource::Sampler(&self.brdf_lut_sampler),
            },
            gpu::BindGroupEntry {
                binding: 6,
                resource: gpu::BindingResource::TextureView(&self.shadow_map.depth_views[0]),
            },
            gpu::BindGroupEntry {
                binding: 7,
                resource: gpu::BindingResource::TextureView(&self.shadow_map.depth_views[1]),
            },
            gpu::BindGroupEntry {
                binding: 8,
                resource: gpu::BindingResource::TextureView(&self.shadow_map.depth_views[2]),
            },
            gpu::BindGroupEntry {
                binding: 9,
                resource: gpu::BindingResource::Sampler(&self.shadow_map.sampler),
            },
        ];
        if self.shadow_map.virtual_map.requested() {
            entries.extend([
                gpu::BindGroupEntry {
                    binding: 10,
                    resource: gpu::BindingResource::TextureView(
                        self.shadow_map
                            .virtual_map
                            .page_table_view()
                            .expect("requested VSM requires a page table"),
                    ),
                },
                gpu::BindGroupEntry {
                    binding: 11,
                    resource: gpu::BindingResource::TextureView(
                        self.shadow_map
                            .virtual_map
                            .physical_array_view()
                            .expect("requested VSM requires physical pages"),
                    ),
                },
                gpu::BindGroupEntry {
                    binding: 12,
                    resource: self
                        .shadow_map
                        .virtual_map
                        .sampling_params_buffer()
                        .expect("requested VSM requires sampling parameters")
                        .as_entire_binding(),
                },
            ]);
        }
        if let Some((maps, params)) = self.shadow_map.local_lights.material_resources() {
            local_light_shadows::push_material_bind_entries(&mut entries, maps, params);
        }
        let bg = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("material_per_view_bg_live"),
            layout: &self.material_system.layouts.per_view,
            entries: &entries,
        });
        self.material_system.per_view_bg = bg;
        self.material_per_view_bg_live = true;
    }

    pub fn end_frame(&mut self) {
        self.select_surface_passes();
        self.prewarm_pipelines(false);
        if !self.material_per_view_bg_live {
            self.refresh_material_per_view_bg();
        }
        // Flush pending joint matrices to GPU right before rendering
        self.flush_joint_matrices();
        // One pooled upload for every cached-model draw's uniforms.
        self.flush_model_uniforms();
        self.material_system.flush_per_draw(&self.queue);

        // Q1: If rendering to a texture, use the RT view. Otherwise use the surface.
        // We take ownership of the RT views (via Option::take) to avoid holding a
        // borrow on `self` while the rest of end_frame mutates it.
        let rt_color = self.rt_color_view.take();
        let rt_depth = self.rt_depth_view.take();
        let using_rt = rt_color.is_some();

        let surface_output = if using_rt {
            None
        } else {
            match self.acquire_frame() {
                Some(t) => Some(t),
                None => {
                    // Swapchain lost+reconfigured. Restore RT views if set.
                    self.rt_color_view = rt_color;
                    self.rt_depth_view = rt_depth;
                    return;
                }
            }
        };

        let view: gpu::TextureView;
        let owned_depth_view: gpu::TextureView;

        if let Some(ref rt_view) = rt_color {
            view = rt_view.clone();
            owned_depth_view = rt_depth.as_ref().unwrap().clone();
        } else {
            view = self
                .frame_texture(surface_output.as_ref().unwrap())
                .create_view(&gpu::TextureViewDescriptor {
                    format: Some(self.output_format),
                    ..Default::default()
                });
            owned_depth_view = self.depth_view.clone();
        }

        // Restore RT views so they persist across frames.
        self.rt_color_view = rt_color;
        self.rt_depth_view = rt_depth;

        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("bloom_encoder"),
            });
        self.frame_resource_stats.created_command_encoder();

        // Upload 2D data to persistent GPU buffers
        let has_2d = !self.vertices_2d.is_empty();
        if has_2d {
            let vb_size = std::mem::size_of_val(self.vertices_2d.as_slice());
            let ib_size = std::mem::size_of_val(self.indices_2d.as_slice());
            self.ensure_buffer_capacity_2d(vb_size, ib_size);
            self.queue.write_buffer(
                &self.persistent_vb_2d,
                0,
                bytemuck::cast_slice(&self.vertices_2d),
            );
            self.queue.write_buffer(
                &self.persistent_ib_2d,
                0,
                bytemuck::cast_slice(&self.indices_2d),
            );
        }

        // Upload 3D data to persistent GPU buffers
        let has_3d = !self.vertices_3d.is_empty();
        if has_3d {
            let vb_size = std::mem::size_of_val(self.vertices_3d.as_slice());
            let ib_size = std::mem::size_of_val(self.indices_3d.as_slice());
            self.ensure_buffer_capacity_3d(vb_size, ib_size);
            self.queue.write_buffer(
                &self.persistent_vb_3d,
                0,
                bytemuck::cast_slice(&self.vertices_3d),
            );
            self.queue.write_buffer(
                &self.persistent_ib_3d,
                0,
                bytemuck::cast_slice(&self.indices_3d),
            );
        }

        {
            // Only attach a depth target when we're drawing 3D. pipeline_2d is
            // depth-less; on some mobile Vulkan drivers (Adreno) pairing a
            // depth-less pipeline with a pass that carries a depth attachment
            // discards all draws silently. Matches the overlay_2d pass in
            // end_frame_with_scene, which also omits depth.
            let depth_attachment = if has_3d {
                Some(gpu::DepthTarget::new(
                    &owned_depth_view,
                    gpu::LoadOp::Clear(1.0),
                    gpu::StoreOp::Store,
                ))
            } else {
                None
            };
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("bloom_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    &view,
                    gpu::LoadOp::Clear(self.clear_color),
                    gpu::StoreOp::Store,
                ))],
                depth: depth_attachment,
                timestamps: None,
            });

            // Draw 3D geometry first (with depth testing), batched by texture
            if has_3d {
                pass.set_pipeline(&self.pipeline_3d);
                pass.set_bind_group(0, &self.uniform_bind_group_3d, &[]);
                pass.set_bind_group(1, &self.lighting_bind_group, &[]);
                pass.set_bind_group(3, &self.joint_bind_group, &[]);
                pass.set_vertex_buffer(0, self.persistent_vb_3d.slice(..));
                pass.set_index_buffer(self.persistent_ib_3d.slice(..), gpu::IndexFormat::Uint32);

                if self.draw_calls_3d.is_empty() {
                    // No draw calls tracked — draw all with white texture (backward compat)
                    pass.set_bind_group(2, &self.texture_bind_groups[0], &[]);
                    pass.draw_indexed(0..self.indices_3d.len() as u32, 0, 0..1);
                } else {
                    let num_calls = self.draw_calls_3d.len();
                    for i in 0..num_calls {
                        let call = &self.draw_calls_3d[i];
                        let next_start = if i + 1 < num_calls {
                            self.draw_calls_3d[i + 1].index_start
                        } else {
                            self.indices_3d.len() as u32
                        };
                        let count = next_start - call.index_start;
                        if count == 0 {
                            continue;
                        }
                        let tex_idx = call.texture_idx as usize;
                        if tex_idx < self.texture_bind_groups.len() {
                            pass.set_bind_group(2, &self.texture_bind_groups[tex_idx], &[]);
                        } else {
                            pass.set_bind_group(2, &self.texture_bind_groups[0], &[]);
                        }
                        pass.draw_indexed(call.index_start..next_start, 0, 0..1);
                    }
                }
            }

            // Draw cached models (static models with GPU-resident buffers).
            // Use the scene pipeline so PBR-style material bindings (base
            // color + normal map) apply — drawModel should behave the same
            // as attachModelToNode for PBR purposes.
            if !self.model_draw_commands.is_empty() {
                pass.set_bind_group(1, &self.lighting_bind_group, &[]);
                pass.set_bind_group(3, &self.joint_bind_group, &[]);
                let mut joint_page = 0;
                for cmd in &self.model_draw_commands {
                    if let Some(Some(meshes)) = self.model_gpu_cache.get(&cmd.cache_handle) {
                        if cmd.mesh_idx < meshes.len() {
                            let mesh = &meshes[cmd.mesh_idx];
                            let draw = self.gpu_driven.mesh_draw(&mesh.geometry, mesh.index_count);
                            let draw = self.morph.morph_vertex(
                                draw,
                                cmd.skinned,
                                cmd.joint_offset,
                                cmd.mesh_idx,
                            );
                            pass.set_pipeline(self.scene_pipeline.get(draw.layout));
                            self.bind_joint_page(&mut pass, 3, cmd.joint_offset, &mut joint_page);
                            pass.set_bind_group(
                                0,
                                &self.model_uniform_bind_groups[cmd.uniform_slot],
                                &[],
                            );
                            pass.set_bind_group(2, &mesh.material_bg, &[]);
                            pass.set_vertex_buffer(0, draw.vertex.slice(..));
                            bind_skin_zero(&mut pass, draw.layout, 1, self.gpu_driven.skin_zero());
                            pass.set_index_buffer(draw.index.slice(..), gpu::IndexFormat::Uint32);
                            pass.draw_indexed(draw.index_range(), draw.base_vertex, 0..1);
                        }
                    }
                }
            }

            // Draw 2D geometry (no depth testing, always passes)
            if has_2d {
                pass.set_pipeline(&self.pipeline_2d);
                pass.set_vertex_buffer(0, self.persistent_vb_2d.slice(..));
                pass.set_index_buffer(self.persistent_ib_2d.slice(..), gpu::IndexFormat::Uint32);

                let num_calls = self.draw_calls_2d.len();
                for i in 0..num_calls {
                    let call = &self.draw_calls_2d[i];
                    let next_start = if i + 1 < num_calls {
                        self.draw_calls_2d[i + 1].index_start
                    } else {
                        self.indices_2d.len() as u32
                    };
                    let count = next_start - call.index_start;
                    if count == 0 {
                        continue;
                    }

                    pass.set_bind_group(
                        0,
                        &self.uniform_bind_groups[call.uniform_idx as usize],
                        &[],
                    );
                    if (call.texture_idx as usize) < self.texture_bind_groups.len() {
                        pass.set_bind_group(
                            1,
                            &self.texture_bind_groups[call.texture_idx as usize],
                            &[],
                        );
                    }
                    pass.draw_indexed(call.index_start..next_start, 0, 0..1);
                }
            }
        }

        self.flush_lighting_uniforms();
        self.submit_frame_commands(encoder.finish());
        gpu::frame_ended(&self.device, &self.queue);
        if let Some(out) = surface_output {
            self.present_frame(out);
        }
        self.finish_frame_resource_stats();
    }

    /// Like end_frame, but also renders retained scene graph nodes.
    /// SH-055 diag — frame-graph bisection lever. `BLOOM_SKIP` is a comma
    /// list of pass-node names (e.g. "hdr_scene,translucent"); a listed node's
    /// closure returns immediately. On Android the env var is populated from
    /// the `debug.bloom.skip` system property in JNI_OnLoad, so passes can be
    /// eliminated per-run with `adb shell setprop` + app restart, no rebuild.
    /// Read once per process; visually destructive by design — it exists to
    /// attribute frame time with SurfaceFlinger, not to look right.
    pub(crate) fn dbg_skip(&self, tag: &str) -> bool {
        static SKIP: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let list = SKIP.get_or_init(|| std::env::var("BLOOM_SKIP").unwrap_or_default());
        (!list.is_empty() && list.split(',').any(|t| t.trim() == tag)) || perf_ab::skip_window(tag)
    }
    pub fn end_frame_with_scene(
        &mut self,
        scene: &mut crate::scene::SceneGraph,
        profiler: &mut crate::profiler::Profiler,
    ) {
        perf_ab::begin_frame();
        self.select_surface_passes();
        self.prewarm_pipelines(true);
        self.texture_streaming_observe_scene(scene);
        self.has_refractive_scene_nodes =
            self.imported_refraction_enabled && scene.has_refractive_nodes();
        (
            self.weighted_transparency_active,
            self.temporal_reactive_active,
        ) = self.select_transparency_routes(scene);
        self.select_transmitted_shadow_route(scene);
        self.select_transparent_gi_route(scene);
        if !self.material_per_view_bg_live {
            self.refresh_material_per_view_bg();
        }
        profiler.begin("joint_flush");
        self.flush_joint_matrices();
        // One pooled upload for every cached-model draw's uniforms.
        self.flush_model_uniforms();
        self.material_system.flush_per_draw(&self.queue);
        profiler.end("joint_flush");

        // Q1-RT: the deferred path honors the render-target override too.
        // When begin_texture_mode armed a target, this frame's FINAL passes
        // (post/compose chain + 2D overlay) write into it instead of the
        // swapchain, and nothing acquires or presents. The simple 2D
        // end_frame always honored the override; this path ignored it, so
        // render-to-texture silently no-oped for every 3D app — the frame
        // rendered to the surface and the RT stayed at its initial contents
        // (found via the editor's thumbnail work, 2026-07-17).
        let rt_color = self.rt_color_view.take();
        let rt_depth = self.rt_depth_view.take();
        let using_rt = rt_color.is_some();

        profiler.begin("surface_acquire");
        // split screen: views after the first draw into the frame the first acquired
        let held = if self.split.active && self.split.index > 0 {
            self.split.held_output.take()
        } else {
            None
        };
        let output = if using_rt {
            None
        } else if held.is_some() {
            held
        } else {
            match self.acquire_frame() {
                Some(t) => Some(t),
                None => {
                    profiler.end("surface_acquire");
                    self.rt_color_view = rt_color;
                    self.rt_depth_view = rt_depth;
                    return;
                }
            }
        };
        profiler.end("surface_acquire");
        let view = if let Some(ref rt_view) = rt_color {
            rt_view.clone()
        } else {
            // EN-063 — name the format explicitly: the web surface view must be
            // created as `output_format` (the swapchain's view format), not the
            // texture's own, or the final blit format-mismatches on wasm. On
            // native the two are equal, so this is a no-op there.
            self.frame_texture(output.as_ref().unwrap())
                .create_view(&gpu::TextureViewDescriptor {
                    format: Some(self.output_format),
                    ..Default::default()
                })
        };
        // Restore so the views persist until end_texture_mode clears them.
        self.rt_color_view = rt_color;
        self.rt_depth_view = rt_depth;

        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("bloom_encoder"),
            });
        self.frame_resource_stats.created_command_encoder();

        // Upload immediate-mode 2D data
        profiler.begin("upload_geometry");
        let has_2d = !self.vertices_2d.is_empty();
        if has_2d {
            let vb_size = std::mem::size_of_val(self.vertices_2d.as_slice());
            let ib_size = std::mem::size_of_val(self.indices_2d.as_slice());
            self.ensure_buffer_capacity_2d(vb_size, ib_size);
            self.queue.write_buffer(
                &self.persistent_vb_2d,
                0,
                bytemuck::cast_slice(&self.vertices_2d),
            );
            self.queue.write_buffer(
                &self.persistent_ib_2d,
                0,
                bytemuck::cast_slice(&self.indices_2d),
            );
        }

        // Upload immediate-mode 3D data
        let has_3d = !self.vertices_3d.is_empty();
        if has_3d {
            let vb_size = std::mem::size_of_val(self.vertices_3d.as_slice());
            let ib_size = std::mem::size_of_val(self.indices_3d.as_slice());
            self.ensure_buffer_capacity_3d(vb_size, ib_size);
            self.queue.write_buffer(
                &self.persistent_vb_3d,
                0,
                bytemuck::cast_slice(&self.vertices_3d),
            );
            self.queue.write_buffer(
                &self.persistent_ib_3d,
                0,
                bytemuck::cast_slice(&self.indices_3d),
            );
        }
        profiler.end("upload_geometry");

        // Every graph node that consumes `surf` (Hi-Z, occlusion, GTAO,
        // SSAO blur, SSGI, bloom) operates on render-resolution inputs
        // and render-resolution RTs, so hand them the render extent —
        // NOT the swapchain size. The output-res passes (TSR upscale,
        // DoF/MB/SSS, composite) size themselves off their own targets.
        let (surf_w, surf_h) = self.render_extent();
        let exposure_src_idx = self.exposure_current_idx;
        let exposure_dst_idx = 1 - self.exposure_current_idx;
        #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
        let mut frame_readback: Option<quality_capture::FrameReadback> = None;

        // The immutable topology owns resource contracts, optional-pass
        // selection, and deterministic order. Per-frame work only binds
        // closures to its cached pass slots; no scheduler/declaration graph
        // is rebuilt here.
        {
            use graph::ExecutableGraph;
            let compiled_plan = match self.compiled_frame_plan(using_rt) {
                Ok(plan) => plan,
                Err(error) => {
                    // A declaration/compiler mismatch is a programming error.
                    // Continuing with a partial command buffer would hide the
                    // defect as a black or stale frame.
                    panic!("render graph compilation failed: {error}");
                }
            };
            #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
            let capture_pass_present = compiled_plan.pass("capture_readback").is_some();

            struct FrameCtx2<'a> {
                r: &'a mut Renderer,
                encoder: &'a mut gpu::CommandEncoder,
                profiler: &'a mut crate::profiler::Profiler,
                scene: &'a mut crate::scene::SceneGraph,
                surf: (u32, u32),
                exposure_idx: (usize, usize),
                output_view: &'a gpu::TextureView,
                #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
                output_target: Option<&'a draw2d::FrameTarget>,
                #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
                frame_readback: &'a mut Option<quality_capture::FrameReadback>,
            }
            impl graph::GraphDebugMarkerContext for FrameCtx2<'_> {
                fn push_graph_debug_group(&mut self, label: &str) {
                    self.encoder.push_debug_group(label);
                }

                fn pop_graph_debug_group(&mut self) {
                    self.encoder.pop_debug_group();
                }
            }

            let mut g: ExecutableGraph<FrameCtx2> = ExecutableGraph::new(compiled_plan);
            macro_rules! bind_pass {
                ($name:literal, $run:expr) => {
                    g.bind($name, Box::new($run))
                        .expect("required frame pass exists and is bound once")
                };
            }
            macro_rules! bind_optional_pass {
                ($name:literal, $run:expr) => {
                    if g.contains($name) {
                        g.bind($name, Box::new($run))
                            .expect("selected optional frame pass is bound once")
                    }
                };
            }
            bind_optional_pass!("accel_rebuild", |c: &mut FrameCtx2| {
                c.profiler.begin("accel_rebuild");
                c.r.rebuild_acceleration_structures(c.scene, c.encoder);
                c.profiler.end("accel_rebuild");
            });
            bind_optional_pass!("card_capture", |c: &mut FrameCtx2| {
                c.profiler.begin("card_capture");
                c.r.capture_pending_mesh_cards(c.scene, c.encoder);
                c.profiler.end("card_capture");
            });
            bind_optional_pass!("sdf_bake", |c: &mut FrameCtx2| {
                c.profiler.begin("sdf_bake");
                c.r.bake_pending_sdfs(c.scene, c.encoder);
                c.profiler.end("sdf_bake");
            });
            bind_optional_pass!("scene_sdf_clipmap", |c: &mut FrameCtx2| {
                c.r.maybe_invalidate_sdf_clipmap();
                c.profiler.begin("scene_sdf_clipmap");
                c.r.bake_scene_sdf_clipmap(c.scene, c.encoder);
                c.profiler.end("scene_sdf_clipmap");
            });
            bind_optional_pass!("wsrc_bake", |c: &mut FrameCtx2| {
                c.r.maybe_invalidate_wsrc();
                c.profiler.begin("wsrc_bake");
                c.r.bake_wsrc(c.scene, c.encoder, c.profiler);
                c.profiler.end("wsrc_bake");
            });
            bind_optional_pass!("card_light", |c: &mut FrameCtx2| {
                c.profiler.begin("card_light");
                c.r.light_mesh_cards(c.scene, c.encoder);
                c.profiler.end("card_light");
            });
            bind_pass!("froxel_assign", |c: &mut FrameCtx2| {
                if c.r.dbg_skip("froxel_assign") {
                    return;
                }
                c.r.record_froxel_assign(c.encoder);
            });
            bind_pass!("shadow", |c: &mut FrameCtx2| {
                if c.r.dbg_skip("shadow") {
                    // The resolve must never sample stale/uninitialized lazy
                    // maps when the diagnostic intentionally suppresses their
                    // producer.
                    c.r.transmitted_shadows_active = false;
                    return;
                }
                c.r.record_shadow_pass(c.encoder, c.profiler, c.scene);
                c.r.record_transmitted_shadow_maps(c.encoder, c.profiler, c.scene);
            });
            bind_pass!("hdr_scene", |c: &mut FrameCtx2| {
                if c.r.dbg_skip("hdr_scene") {
                    return;
                }
                c.r.record_hdr_scene_pass(c.encoder, c.profiler, c.scene);
            });
            bind_pass!("pt", |c: &mut FrameCtx2| {
                if c.r.dbg_skip("pt") {
                    return;
                }
                // No-op unless pt_active(). It remains between opaque and
                // translucency so water/glass composite over traced opaques.
                c.r.record_pt_pass(c.encoder, c.profiler, c.surf.0, c.surf.1);
            });
            bind_optional_pass!("transmitted_shadow_resolve", |c: &mut FrameCtx2| {
                c.r.record_transmitted_shadow_resolve(c.encoder, c.profiler);
            });
            bind_pass!("translucent", |c: &mut FrameCtx2| {
                if c.r.dbg_skip("translucent") {
                    // The debug skip bypasses the producer that materializes
                    // and clears the lazy reactive target. Keep the diagnostic
                    // usable by selecting the established TAA path rather than
                    // sampling an uninitialized graph allocation.
                    c.r.temporal_reactive_active = false;
                    return;
                }
                c.r.record_translucent_pass(c.encoder, c.profiler, c.scene);
            });
            bind_optional_pass!("hiz_build", |c: &mut FrameCtx2| {
                let (hw, hh) = ((c.surf.0 / 2).max(1), (c.surf.1 / 2).max(1));
                let p22 = c.r.current_proj_matrix[2][2];
                let p32 = c.r.current_proj_matrix[3][2];
                let build_downsamples = c.r.ssao_enabled || c.r.ssgi_enabled;
                c.r.record_hiz_chain(c.encoder, c.profiler, hw, hh, p22, p32, build_downsamples);
            });
            #[cfg(feature = "models3d")]
            bind_optional_pass!("virtual_hiz_capture", |c: &mut FrameCtx2| {
                let source_size = ((c.surf.0 / 2).max(1), (c.surf.1 / 2).max(1));
                c.r.record_registered_virtual_hiz_capture(c.encoder, source_size);
            });
            bind_optional_pass!("occlusion_capture", |c: &mut FrameCtx2| {
                let (hw, hh) = ((c.surf.0 / 2).max(1), (c.surf.1 / 2).max(1));
                let vp = c.r.vp_matrix();
                let occlusion = &mut c.r.occlusion as *mut OcclusionCuller;
                unsafe {
                    (*occlusion).record(
                        &c.r.device,
                        &c.r.queue,
                        c.encoder,
                        &c.r.hiz_views[0],
                        (hw, hh),
                        vp,
                    );
                }
            });
            bind_optional_pass!("gtao", |c: &mut FrameCtx2| {
                let (hw, hh) = formats::ao_extent(c.surf.0, c.surf.1);
                let p = &c.r.current_proj_matrix;
                let (p00, p11, p20, p21) = (p[0][0], p[1][1], p[2][0], p[2][1]);
                if c.r.dbg_skip("gtao") {
                    return;
                }
                c.r.record_gtao(c.encoder, c.profiler, hw, hh, p00, p11, p20, p21);
            });
            bind_pass!("ssao_blur", |c: &mut FrameCtx2| {
                c.r.record_ssao_blur(c.encoder, c.surf.0, c.surf.1);
            });
            bind_optional_pass!("ssr_march", |c: &mut FrameCtx2| {
                if c.r.dbg_skip("ssr_march") {
                    return;
                }
                c.r.record_ssr_march(c.encoder, c.profiler);
            });
            bind_optional_pass!("ssr_temporal", |c: &mut FrameCtx2| {
                if c.r.dbg_skip("ssr_temporal") {
                    return;
                }
                c.r.record_ssr_temporal(c.encoder, c.profiler);
            });
            bind_optional_pass!("ssgi", |c: &mut FrameCtx2| {
                c.r.record_ssgi_passes(c.encoder, c.profiler, c.surf.0, c.surf.1);
            });
            bind_optional_pass!("bloom", |c: &mut FrameCtx2| {
                if c.r.dbg_skip("bloom") {
                    return;
                }
                c.r.record_bloom_chain(c.encoder, c.profiler, c.surf.0, c.surf.1);
            });
            bind_pass!("compose", |c: &mut FrameCtx2| {
                if c.r.dbg_skip("compose") {
                    return;
                }
                c.r.record_scene_compose(c.encoder, c.profiler);
            });
            bind_pass!("postfx_tail", |c: &mut FrameCtx2| {
                if c.r.dbg_skip("postfx_tail") {
                    return;
                }
                c.r.record_postfx_tail(c.encoder, c.profiler);
            });
            bind_pass!("auto_exposure", |c: &mut FrameCtx2| {
                if c.r.dbg_skip("auto_exposure") {
                    return;
                }
                let (src, dst) = c.exposure_idx;
                c.r.record_auto_exposure(c.encoder, c.profiler, src, dst);
            });
            bind_pass!("final_composite", |c: &mut FrameCtx2| {
                let (exposure_src, exposure_dst) = c.exposure_idx;
                let exposure_idx = if c.r.exposure_history_written {
                    exposure_dst
                } else {
                    exposure_src
                };
                c.r.record_final_composite_pass(c.encoder, c.profiler, c.output_view, exposure_idx);
            });
            bind_pass!("overlay_2d", |c: &mut FrameCtx2| {
                // split screen: one overlay across the window, after the last view
                if !c.r.split_is_last_view() {
                    return;
                }
                c.r.record_overlay_2d_pass(c.encoder, c.profiler, c.output_view);
            });
            #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
            if capture_pass_present {
                bind_pass!("capture_readback", |c: &mut FrameCtx2| {
                    let Some(target) = c.output_target else {
                        return;
                    };
                    if !c.r.split_is_last_view() {
                        return;
                    }
                    let output_texture = c.r.frame_texture(target);
                    *c.frame_readback = Some(c.r.record_frame_readback(c.encoder, output_texture));
                });
            }

            let graph_debug_markers = self.graph_debug_markers_enabled();
            let mut ctx = FrameCtx2 {
                r: self,
                encoder: &mut encoder,
                profiler,
                scene,
                surf: (surf_w, surf_h),
                exposure_idx: (exposure_src_idx, exposure_dst_idx),
                output_view: &view,
                #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
                output_target: output.as_ref(),
                #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
                frame_readback: &mut frame_readback,
            };
            let result = if crate::profiler::serial_passes() {
                g.execute_between(&mut ctx, |c| {
                    crate::profiler::serial_split(&c.r.device, &c.r.queue, c.encoder)
                })
            } else if graph_debug_markers {
                g.execute_marked(&mut ctx)
            } else {
                g.execute(&mut ctx)
            };
            if let Err(e) = result {
                panic!("compiled render graph execution binding failed: {e}");
            }
        }

        // Queue writes are ordered before the command buffer submitted below.
        // Flush once after every pass has finalized the CPU lighting snapshot
        // (notably the shadow cascade fit), so all encoded consumers see one
        // coherent set of dirty ranges.
        self.flush_lighting_uniforms();
        profiler.resolve(&mut encoder);
        self.finish_frame_resource_stats();
        crate::app_services::device_info::frame_counters_mark();

        // Capture copies were encoded by the terminal graph node. Mapping must
        // happen after submission; synchronous GPU readback remains unavailable
        // on WASM and RT-only frames leave the request pending.
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(readback) = frame_readback.take() {
            self.queue.submit(std::iter::once(encoder.finish()));
            self.finish_frame_readback(readback);
        } else {
            profiler.begin("queue_submit");
            // (opt-in, setGpuFrameSampling: one frame in N drains the GPU first and times its own submission)
            let sample = crate::app_services::device_info::gpu_sample_this_frame();
            if sample && crate::app_services::device_info::gpu_sample_drains() {
                let _ = self.device.poll(gpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                });
            }
            let sample_start = crate::Instant::now();
            let gpu_clock = formats::gpu_frame_clock();
            self.submit_frame_commands(encoder.finish());
            profiler.end("queue_submit");
            perf_ab::frame_submitted();
            if sample {
                let _ = self.device.poll(gpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                });
                crate::app_services::device_info::record_gpu_frame_ms(
                    sample_start.elapsed().as_secs_f64() * 1000.0,
                );
            }
            formats::finish_gpu_frame_clock(gpu_clock, &self.device);
        }
        #[cfg(all(target_arch = "wasm32", not(feature = "web-goldens")))]
        {
            self.queue.submit(std::iter::once(encoder.finish()));
        }
        // The golden tests in a browser: the capture as above, without the native frame clocks.
        #[cfg(all(target_arch = "wasm32", feature = "web-goldens"))]
        {
            self.queue.submit(std::iter::once(encoder.finish()));
            if let Some(readback) = frame_readback.take() {
                self.finish_frame_readback(readback);
            }
        }

        gpu::frame_ended(&self.device, &self.queue);

        // Map the occlusion-grid readback recorded this frame (no-op if
        // none was recorded).
        self.occlusion.after_submit();
        self.shadow_map.virtual_map.after_submit_gpu_receiver();
        #[cfg(feature = "models3d")]
        if let Some(virtual_geometry) = self.virtual_geometry.as_mut() {
            virtual_geometry.after_submit();
        }

        // Ticket 022 — drain freshly-baked SDFs to the on-disk cache.
        // No-op on cache-hit frames (queue is empty); on cold-launch
        // bake frames it blocks briefly on a single device.poll(Wait)
        // covering all 8 readbacks. Skipped on wasm32 (no filesystem
        // path, sdf_cache::store returns Err immediately).
        #[cfg(not(target_arch = "wasm32"))]
        {
            profiler.begin("sdf_cache_write");
            self.flush_sdf_cache_writes();
            profiler.end("sdf_cache_write");
        }

        profiler.begin("swap_present");
        if let Some(out) = output {
            if self.split_is_last_view() {
                self.present_frame(out);
            } else {
                self.split.held_output = Some(out);
            }
        }
        profiler.end("swap_present");

        // After present: swap TAA ping-pong + advance the jitter
        // sequence so next frame's projection picks a new sub-pixel
        // offset and the just-written texture becomes the history.
        // Snapshot current VP into prev_vp so next frame's TAA pass
        // can reproject through it.
        if self.taa_enabled && self.taa_history_written {
            self.taa_current_idx = 1 - self.taa_current_idx;
            self.taa_frame_index = self.taa_frame_index.wrapping_add(1);
            self.prev_vp_matrix = self.current_vp_matrix;
        } else if self.taa_enabled {
            self.taa_history_valid = false;
        }
        // EN-022 fix — velocity reference inputs roll over every frame
        // regardless of TAA state (velocity also feeds motion blur).
        self.prev_proj_matrix_unjittered = self.current_proj_matrix_unjittered;
        self.prev_view_matrix = self.current_view_matrix;
        // Swap probe-history ping-pong so next frame reads what we
        // just blended as the "previous" history and writes to the
        // other buffer. Ticket 007a.
        if self.ssgi_enabled && !self.pt_owns_frame() && self.probe_history_valid {
            self.probe_history_idx = 1 - self.probe_history_idx;
            self.probe_frame_index = self.probe_frame_index.wrapping_add(1);
        }
        // Same ping-pong for SSR temporal accumulation.
        if self.ssr_enabled && !self.pt_owns_frame() && self.ssr_history_valid {
            self.ssr_history_idx = 1 - self.ssr_history_idx;
        }
        // Swap exposure ping-pong so next frame's exposure pass
        // reads what we just wrote.
        if self.auto_exposure && self.exposure_history_written {
            self.exposure_current_idx = 1 - self.exposure_current_idx;
        }
    }

    pub fn get_texture_width(&self, idx: u32) -> u32 {
        self.texture_sizes
            .get(idx as usize)
            .map(|s| s.0)
            .unwrap_or(0)
    }

    pub fn get_texture_height(&self, idx: u32) -> u32 {
        self.texture_sizes
            .get(idx as usize)
            .map(|s| s.1)
            .unwrap_or(0)
    }

    // 2D drawing internals

    fn ensure_draw_state(&mut self, texture_idx: u32) {
        let needs_new = self.draw_calls_2d.is_empty() || {
            let last = self.draw_calls_2d.last().unwrap();
            last.texture_idx != texture_idx || last.uniform_idx != self.current_uniform_idx
        };
        if needs_new {
            self.draw_calls_2d.push(DrawCall2D {
                texture_idx,
                uniform_idx: self.current_uniform_idx,
                index_start: self.indices_2d.len() as u32,
            });
        }
    }

    /// Raw 0-255 → 0-1, no gamma. Used by the 3D immediate batch and
    /// model tints, whose values feed the linear HDR pipeline directly —
    /// changing their interpretation would silently re-tint every
    /// existing drawCube/drawModel call in shipped games.
    fn color_to_f32(r: f64, g: f64, b: f64, a: f64) -> [f32; 4] {
        [
            (r / 255.0) as f32,
            (g / 255.0) as f32,
            (b / 255.0) as f32,
            (a / 255.0) as f32,
        ]
    }

    /// 2D variant: sRGB-decodes rgb so the sRGB swapchain view's hardware
    /// encode does not double-encode (see `srgb_u8_to_linear`).
    fn color_to_f32_srgb(r: f64, g: f64, b: f64, a: f64) -> [f32; 4] {
        [
            srgb_u8_to_linear(r),
            srgb_u8_to_linear(g),
            srgb_u8_to_linear(b),
            (a / 255.0) as f32,
        ]
    }

    pub fn draw_triangle(
        &mut self,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        x3: f64,
        y3: f64,
        r: f64,
        g: f64,
        b: f64,
        a: f64,
    ) {
        self.ensure_draw_state(0);
        let color = Self::color_to_f32_srgb(r, g, b, a);
        let base = self.vertices_2d.len() as u32;

        self.vertices_2d.push(Vertex2D {
            position: [x1 as f32, y1 as f32],
            uv: [0.0, 0.0],
            color,
        });
        self.vertices_2d.push(Vertex2D {
            position: [x2 as f32, y2 as f32],
            uv: [0.0, 0.0],
            color,
        });
        self.vertices_2d.push(Vertex2D {
            position: [x3 as f32, y3 as f32],
            uv: [0.0, 0.0],
            color,
        });

        self.indices_2d
            .extend_from_slice(&[base, base + 1, base + 2]);
    }

    pub fn draw_poly(
        &mut self,
        cx: f64,
        cy: f64,
        sides: f64,
        radius: f64,
        rotation: f64,
        r: f64,
        g: f64,
        b: f64,
        a: f64,
    ) {
        self.ensure_draw_state(0);
        let color = Self::color_to_f32_srgb(r, g, b, a);
        let n = sides as u32;
        if n < 3 {
            return;
        }
        let base = self.vertices_2d.len() as u32;
        let (cx, cy, radius) = (cx as f32, cy as f32, radius as f32);
        let rot_rad = (rotation as f32).to_radians();

        self.vertices_2d.push(Vertex2D {
            position: [cx, cy],
            uv: [0.0, 0.0],
            color,
        });
        for i in 0..n {
            let angle = rot_rad + (i as f32) / (n as f32) * std::f32::consts::TAU;
            self.vertices_2d.push(Vertex2D {
                position: [cx + radius * angle.cos(), cy + radius * angle.sin()],
                uv: [0.0, 0.0],
                color,
            });
        }
        for i in 0..n {
            let next = if i + 1 < n { i + 1 } else { 0 };
            self.indices_2d
                .extend_from_slice(&[base, base + 1 + i, base + 1 + next]);
        }
    }

    // Textured 2D drawing (for text atlas, sprites, etc.)

    pub fn draw_textured_quad(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
        color: [f32; 4],
        texture_idx: u32,
    ) {
        self.ensure_draw_state(texture_idx);
        let base = self.vertices_2d.len() as u32;
        self.vertices_2d.push(Vertex2D {
            position: [x, y],
            uv: [u0, v0],
            color,
        });
        self.vertices_2d.push(Vertex2D {
            position: [x + w, y],
            uv: [u1, v0],
            color,
        });
        self.vertices_2d.push(Vertex2D {
            position: [x + w, y + h],
            uv: [u1, v1],
            color,
        });
        self.vertices_2d.push(Vertex2D {
            position: [x, y + h],
            uv: [u0, v1],
            color,
        });
        self.indices_2d
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    pub fn draw_texture(
        &mut self,
        bind_group_idx: u32,
        x: f64,
        y: f64,
        tint_r: f64,
        tint_g: f64,
        tint_b: f64,
        tint_a: f64,
    ) {
        let (tw, th) = self
            .texture_sizes
            .get(bind_group_idx as usize)
            .copied()
            .unwrap_or((0, 0));
        if tw == 0 {
            return;
        }
        let color = Self::color_to_f32_srgb(tint_r, tint_g, tint_b, tint_a);
        self.draw_textured_quad(
            x as f32,
            y as f32,
            tw as f32,
            th as f32,
            0.0,
            0.0,
            1.0,
            1.0,
            color,
            bind_group_idx,
        );
    }

    pub fn draw_texture_rec(
        &mut self,
        bind_group_idx: u32,
        src_x: f64,
        src_y: f64,
        src_w: f64,
        src_h: f64,
        dst_x: f64,
        dst_y: f64,
        tint_r: f64,
        tint_g: f64,
        tint_b: f64,
        tint_a: f64,
    ) {
        let (tw, th) = self
            .texture_sizes
            .get(bind_group_idx as usize)
            .copied()
            .unwrap_or((0, 0));
        if tw == 0 {
            return;
        }
        let color = Self::color_to_f32_srgb(tint_r, tint_g, tint_b, tint_a);
        let u0 = src_x as f32 / tw as f32;
        let v0 = src_y as f32 / th as f32;
        let u1 = (src_x + src_w) as f32 / tw as f32;
        let v1 = (src_y + src_h) as f32 / th as f32;
        self.draw_textured_quad(
            dst_x as f32,
            dst_y as f32,
            src_w as f32,
            src_h as f32,
            u0,
            v0,
            u1,
            v1,
            color,
            bind_group_idx,
        );
    }

    pub fn draw_texture_pro(
        &mut self,
        bind_group_idx: u32,
        src_x: f64,
        src_y: f64,
        src_w: f64,
        src_h: f64,
        dst_x: f64,
        dst_y: f64,
        dst_w: f64,
        dst_h: f64,
        origin_x: f64,
        origin_y: f64,
        rotation: f64,
        tint_r: f64,
        tint_g: f64,
        tint_b: f64,
        tint_a: f64,
    ) {
        let (tw, th) = self
            .texture_sizes
            .get(bind_group_idx as usize)
            .copied()
            .unwrap_or((0, 0));
        if tw == 0 {
            return;
        }
        let color = Self::color_to_f32_srgb(tint_r, tint_g, tint_b, tint_a);
        let u0 = src_x as f32 / tw as f32;
        let v0 = src_y as f32 / th as f32;
        let u1 = (src_x + src_w) as f32 / tw as f32;
        let v1 = (src_y + src_h) as f32 / th as f32;

        let cos_r = (rotation as f32).to_radians().cos();
        let sin_r = (rotation as f32).to_radians().sin();
        let ox = origin_x as f32;
        let oy = origin_y as f32;
        let (dx, dy, dw, dh) = (dst_x as f32, dst_y as f32, dst_w as f32, dst_h as f32);

        let corners = [
            [dx - ox, dy - oy],
            [dx + dw - ox, dy - oy],
            [dx + dw - ox, dy + dh - oy],
            [dx - ox, dy + dh - oy],
        ];

        self.ensure_draw_state(bind_group_idx);
        let base = self.vertices_2d.len() as u32;
        let uvs = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
        for (c, uv) in corners.iter().zip(uvs.iter()) {
            let rx = c[0] * cos_r - c[1] * sin_r + ox;
            let ry = c[0] * sin_r + c[1] * cos_r + oy;
            self.vertices_2d.push(Vertex2D {
                position: [rx, ry],
                uv: *uv,
                color,
            });
        }
        self.indices_2d
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    // Camera 2D

    pub fn begin_mode_2d(
        &mut self,
        offset_x: f32,
        offset_y: f32,
        target_x: f32,
        target_y: f32,
        rotation: f32,
        zoom: f32,
    ) {
        self.uniform_slot_count += 1;
        if self.uniform_slot_count >= MAX_UNIFORM_SLOTS {
            return;
        }
        self.current_uniform_idx = self.uniform_slot_count as u32;

        let cos_r = rotation.to_radians().cos();
        let sin_r = rotation.to_radians().sin();
        let tx = target_x;
        let ty = target_y;
        let view_proj: [[f32; 4]; 4] = [
            [zoom * cos_r, -zoom * sin_r, 0.0, 0.0],
            [zoom * sin_r, zoom * cos_r, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [
                offset_x - zoom * (cos_r * tx + sin_r * ty),
                offset_y + zoom * (sin_r * tx - cos_r * ty),
                0.0,
                1.0,
            ],
        ];

        let w = self.logical_width as f32;
        let h = self.logical_height as f32;
        let uniforms = Uniforms2D {
            screen_size: [w, h],
            _pad: [0.0; 2],
            view_proj,
        };
        self.queue.write_buffer(
            &self.uniform_buffers[self.current_uniform_idx as usize],
            0,
            bytemuck::bytes_of(&uniforms),
        );
        self.render_mode = RenderMode::Mode2D;
    }

    pub fn end_mode_2d(&mut self) {
        self.current_uniform_idx = 0;
        self.render_mode = RenderMode::ScreenSpace;
    }

    // Camera 3D

    pub fn begin_mode_3d(
        &mut self,
        pos_x: f32,
        pos_y: f32,
        pos_z: f32,
        target_x: f32,
        target_y: f32,
        target_z: f32,
        up_x: f32,
        up_y: f32,
        up_z: f32,
        fovy: f32,
        projection: f32,
    ) {
        let camera = split_views::SplitCamera {
            pos: [pos_x, pos_y, pos_z],
            target: [target_x, target_y, target_z],
            up: [up_x, up_y, up_z],
            fovy,
            projection,
            set: true,
        };
        if !self.split.active {
            self.note_user_camera(&camera);
            self.split_note_user_camera(camera);
        }
        let camera = self.hold_valid_camera(camera);
        let ([pos_x, pos_y, pos_z], [target_x, target_y, target_z]) = (camera.pos, camera.target);
        let ([up_x, up_y, up_z], fovy, projection) = (camera.up, camera.fovy, camera.projection);
        let (pw, ph) = self.pipeline_size();
        let aspect = pw as f32 / ph.max(1) as f32;
        let (near, far) = (self.camera_near, self.camera_far);
        let mut proj = if projection < 0.5 {
            mat4_perspective(fovy.to_radians(), aspect, near, far)
        } else {
            let top = fovy / 2.0;
            mat4_ortho(-top * aspect, top * aspect, -top, top, near, far)
        };
        // Capture the pre-jitter projection for shadow cascade fitting.
        // TAA's sub-pixel nudge would otherwise change the cascade VPs
        // every frame and defeat the cache.
        self.current_proj_matrix_unjittered = proj;

        // TAA jitter: nudge the projection by a sub-pixel Halton
        // offset every frame. The TAA pass blends accumulated frames,
        // so this turns the jitter into per-pixel super-sampling.
        // Skipped when TAA is disabled to keep image stable.
        if self.taa_enabled {
            let i = (self.taa_frame_index % 16) + 1;
            let jitter_spread = temporal_history::taa_jitter_spread(self.render_scale);
            let jx = (halton(i, 2) - 0.5) * jitter_spread;
            let jy = (halton(i, 3) - 0.5) * jitter_spread;
            // Jitter is sub-pixel in *render* space — at fractional
            // render_scale the G-buffer is smaller than the surface,
            // so each render pixel covers 1/scale surface pixels and
            // the offset must scale accordingly. render_extent()
            // already reflects render_scale.
            let (rw, rh) = self.render_extent();
            let render_w = rw.max(1) as f32;
            let render_h = rh.max(1) as f32;
            // proj is column-major; column 2 row 0/1 are the
            // perspective / Z-coupling slots. Adding a constant NDC
            // offset there shifts the whole frustum by jitter px.
            proj[2][0] += (jx * 2.0) / render_w;
            proj[2][1] += (jy * 2.0) / render_h;
            self.current_jitter_ndc = [(jx * 2.0) / render_w, (jy * 2.0) / render_h];
        } else {
            self.current_jitter_ndc = [0.0, 0.0];
        }

        let view = mat4_look_at(
            [pos_x, pos_y, pos_z],
            [target_x, target_y, target_z],
            [up_x, up_y, up_z],
        );
        let vp = mat4_multiply(proj, view);
        self.note_view_projection(&camera, &vp);
        self.current_vp_matrix = vp;
        self.current_view_matrix = view;
        self.current_proj_matrix = proj;
        self.current_inv_proj_matrix = mat4_invert(proj);
        self.current_inv_vp_matrix = mat4_invert(vp);
        self.current_camera_pos = [pos_x, pos_y, pos_z];

        if self.temporal_camera_cut_pending {
            // A discontinuous camera has no meaningful predecessor. Pin every
            // camera-space motion owner to this new view; effect histories were
            // already invalidated by reset_temporal_history().
            self.prev_vp_matrix = vp;
            self.prev_proj_matrix_unjittered = self.current_proj_matrix_unjittered;
            self.prev_view_matrix = view;
            self.pt_prev_vp = mat4_multiply(
                self.current_proj_matrix_unjittered,
                self.current_view_matrix,
            );
            self.reset_model_motion_history();
            self.temporal_camera_cut_pending = false;
            self.temporal_camera_cut_active = true;
        }
        // EN-022 fix — compose the velocity reference VP: previous
        // frame's UNJITTERED projection with the CURRENT frame's jitter
        // re-applied, times the previous view. Every prev_mvp built
        // from this cancels the jitter term exactly in the shader's
        // (curr_ndc - prev_ndc), so static geometry gets a true zero
        // velocity instead of one-texel jitter-delta noise (which
        // wobbled TAA history reprojection and cycled fine detail
        // between sharp and soft — the periodic material-surface
        // flicker).
        let prev_proj_j = temporal_history::velocity_reference_projection(
            self.prev_proj_matrix_unjittered,
            self.current_jitter_ndc,
        );
        self.velocity_ref_vp = mat4_multiply(prev_proj_j, self.prev_view_matrix);
        self.material_system
            .set_velocity_reference_vp(self.velocity_ref_vp);

        // Mirror camera pos into lighting uniforms so the scene shader
        // can compute V for GGX specular. Preserve the .w slot — it
        // holds the env_intensity multiplier (set via load_env_from_hdr).
        let env_intensity_w = self.lighting_uniforms.camera_pos[3];
        self.lighting_uniforms.camera_pos = [pos_x, pos_y, pos_z, env_intensity_w];
        // Pass the current cascade shadow VPs and view matrix (computed
        // in end_frame_with_scene) so the scene shader's CSM lookup
        // lands on the right cascade map.
        self.lighting_uniforms.shadow_cascade_vps = self.shadow_map.light_vps;
        // .w is the TSR mip-LOD bias slot — owned by the shadow pass's
        // per-frame upload (shadow_pass.rs), which overwrites this struct
        // later in the frame anyway. Keep 0.0 here so a frame without a
        // shadow pass reads a neutral bias. The shadows-enabled flag lives
        // in dir_light_count.y (see clear_additional_lights), NOT here.
        self.lighting_uniforms.shadow_cascade_splits = [
            self.shadow_map.cascade_splits[0],
            self.shadow_map.cascade_splits[1],
            self.shadow_map.cascade_splits[2],
            0.0,
        ];
        self.lighting_uniforms.shadow_view_matrix = self.current_view_matrix;

        self.queue.write_buffer(
            &self.uniform_buffer_3d,
            0,
            bytemuck::bytes_of(&Uniforms3D {
                mvp: vp,
                model: IDENTITY_MAT4,
                prev_mvp: self.velocity_ref_vp,
                model_tint: [1.0, 1.0, 1.0, 1.0],
                misc: [0.0; 4],
            }),
        );
        self.render_mode = RenderMode::Mode3D;
    }

    pub fn end_mode_3d(&mut self) {
        self.render_mode = RenderMode::ScreenSpace;
    }

    /// Ensure persistent 3D buffers are large enough. Grows with doubling strategy.
    fn ensure_buffer_capacity_3d(&mut self, vb_bytes: usize, ib_bytes: usize) {
        if vb_bytes > self.persistent_vb_3d_capacity {
            let new_cap = vb_bytes.next_power_of_two();
            self.persistent_vb_3d = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("persistent_vb_3d"),
                size: new_cap as u64,
                usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.persistent_vb_3d_capacity = new_cap;
        }
        if ib_bytes > self.persistent_ib_3d_capacity {
            let new_cap = ib_bytes.next_power_of_two();
            self.persistent_ib_3d = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("persistent_ib_3d"),
                size: new_cap as u64,
                usage: gpu::BufferUsages::INDEX | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.persistent_ib_3d_capacity = new_cap;
        }
    }

    /// Ensure persistent 2D buffers are large enough. Grows with doubling strategy.
    fn ensure_buffer_capacity_2d(&mut self, vb_bytes: usize, ib_bytes: usize) {
        if vb_bytes > self.persistent_vb_2d_capacity {
            let new_cap = vb_bytes.next_power_of_two();
            self.persistent_vb_2d = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("persistent_vb_2d"),
                size: new_cap as u64,
                usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.persistent_vb_2d_capacity = new_cap;
        }
        if ib_bytes > self.persistent_ib_2d_capacity {
            let new_cap = ib_bytes.next_power_of_two();
            self.persistent_ib_2d = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("persistent_ib_2d"),
                size: new_cap as u64,
                usage: gpu::BufferUsages::INDEX | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.persistent_ib_2d_capacity = new_cap;
        }
    }

    // Cached model GPU buffers

    /// Check if a model's GPU buffers are cached (or marked uncacheable).
    pub fn is_model_in_cache(&self, handle_bits: u64) -> bool {
        self.model_gpu_cache.contains_key(&handle_bits)
    }

    /// True if a cached model carries skin weights (recorded at cache
    /// time by `cache_model_if_static`). Drives the FFI routing between
    /// `draw_model_cached` and `draw_model_cached_skinned` without a
    /// per-frame vertex rescan.
    pub fn is_model_skinned(&self, handle_bits: u64) -> bool {
        self.model_skinned.contains(&handle_bits)
    }

    /// Returns true if the model was cached successfully (static model).
    /// Skinned models cache too — their VBs keep the RAW bind-pose joint
    /// indices and the scene VS skins them via the per-draw uniform's
    /// joint offset (see `draw_model_cached_skinned`). The name + bool
    /// stay for the callers; skinned-ness is remembered separately so
    /// the FFI can route to the skinned cached draw in O(1).
    #[cfg(feature = "models3d")]
    pub fn cache_model_if_static<M>(&mut self, handle_bits: u64, meshes: &[M]) -> bool
    where
        M: std::borrow::Borrow<crate::models::MeshData>,
    {
        self.cache_model_if_static_with_transforms(handle_bits, meshes, &[])
    }

    #[cfg(feature = "models3d")]
    pub fn cache_model_if_static_with_transforms<M>(
        &mut self,
        handle_bits: u64,
        meshes: &[M],
        mesh_transforms: &[[[f32; 4]; 4]],
    ) -> bool
    where
        M: std::borrow::Borrow<crate::models::MeshData>,
    {
        if let Some(entry) = self.model_gpu_cache.get(&handle_bits) {
            return entry.is_some();
        }
        let meshes: Vec<&crate::models::MeshData> =
            meshes.iter().map(std::borrow::Borrow::borrow).collect();

        // Check if any vertex is skinned — cached alongside the meshes so
        // per-frame draws don't rescan every vertex.
        let is_skinned = meshes.iter().any(|m| {
            (0..m.vertices.len()).any(|i| {
                let w = m.vertices.weight(i);
                w[0] + w[1] + w[2] + w[3] > 0.01
            })
        });
        if is_skinned {
            self.model_skinned.insert(handle_bits);
        }
        if meshes
            .iter()
            .any(|mesh| mesh.alpha_mode == MaterialAlphaMode::Blend)
        {
            self.model_blended.insert(handle_bits);
        }
        if meshes
            .iter()
            .any(|mesh| mesh.alpha_mode == MaterialAlphaMode::Blend && mesh.layered_pbr.is_active())
        {
            self.model_layered_blended.insert(handle_bits);
        }
        if meshes.iter().any(|mesh| mesh.transmission.is_active()) {
            self.model_refractive.insert(handle_bits);
        }

        let mut shared_static_geometry = std::collections::HashMap::new();
        let gpu_meshes: Vec<GpuMesh> = meshes
            .iter()
            .enumerate()
            .map(|(mesh_index, mesh)| {
                let source_transform = mesh_transforms
                    .get(mesh_index)
                    .copied()
                    .unwrap_or(IDENTITY_MAT4);
                let mut transmission = mesh.transmission;
                let axis_length = |column: usize| {
                    let x = source_transform[column][0];
                    let y = source_transform[column][1];
                    let z = source_transform[column][2];
                    (x * x + y * y + z * z).sqrt()
                };
                transmission.baked_thickness_scale *=
                    (axis_length(0) + axis_length(1) + axis_length(2)) / 3.0;
                // Object-space AABB for per-pass frustum culling. Sentinel
                // (min > max) when the mesh has no vertices.
                let mut local_min = [f32::MAX; 3];
                let mut local_max = [f32::MIN; 3];
                for p in mesh.vertices.positions() {
                    for a in 0..3 {
                        if p[a] < local_min[a] {
                            local_min[a] = p[a];
                        }
                        if p[a] > local_max[a] {
                            local_max[a] = p[a];
                        }
                    }
                }
                let (joint_bounds, rigid_bounds) = if is_skinned {
                    skinned_joint_bounds(&mesh.vertices)
                } else {
                    (Vec::new(), ([1.0; 3], [-1.0; 3]))
                };
                // whole vertices for the upload (the mesh keeps them compact)
                let whole = mesh.vertices.to_vertices();
                if mesh.vertices.is_empty() {
                    local_min = [1.0; 3];
                    local_max = [-1.0; 3];
                }
                // Static geometry enters the shared arena once, eliminating one
                // buffer pair per primitive and enabling indexed multi-draw.
                // PT-6 skinned meshes retain dedicated STORAGE-capable bind-pose
                // buffers because the compute pre-skin pass reads them directly.
                let geometry = if is_skinned {
                    gpu_driven::MeshGeometry::Dedicated {
                        layout: VertexLayout::Full96,
                        vertex: self
                            .device
                            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                                label: Some("cached_skinned_model_vb"),
                                contents: bytemuck::cast_slice(&whole),
                                usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::STORAGE,
                            }),
                        index: self
                            .device
                            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                                label: Some("cached_skinned_model_ib"),
                                contents: bytemuck::cast_slice(&mesh.indices),
                                usage: gpu::BufferUsages::INDEX,
                            }),
                    }
                } else {
                    let geometry_identity = (*mesh as *const crate::models::MeshData) as usize;
                    if let Some(slice) = shared_static_geometry.get(&geometry_identity) {
                        gpu_driven::MeshGeometry::Shared(*slice)
                    } else {
                        let geometry = self.gpu_driven.upload_static_or_dedicated(
                            &self.device,
                            &self.queue,
                            &whole,
                            &mesh.indices,
                        );
                        if let gpu_driven::MeshGeometry::Shared(slice) = &geometry {
                            shared_static_geometry.insert(geometry_identity, *slice);
                        }
                        geometry
                    }
                };
                let base_color_idx = mesh.texture_idx.unwrap_or(0);
                let normal_idx = mesh.normal_texture_idx.unwrap_or(0);
                let mr_idx = mesh.metallic_roughness_texture_idx.unwrap_or(0);
                let em_idx = mesh.emissive_texture_idx.unwrap_or(0);
                self.pin_special_material_textures(
                    [
                        base_color_idx,
                        normal_idx,
                        mr_idx,
                        em_idx,
                        mesh.occlusion_texture_idx.unwrap_or(0),
                    ],
                    &mesh.transmission,
                    &mesh.layered_pbr,
                );
                let occ_idx = mesh.occlusion_texture_idx.unwrap_or(0);
                let shader_alpha = mesh.alpha_mode.shader_alpha_value(mesh.alpha_cutoff);
                let material_id = self.allocate_model_gpu_material(mesh);
                let mesh_id = self.material_system.indirection.register_mesh(
                    material_indirection::ResidentMesh {
                        vertex_count: mesh.vertices.len() as u32,
                        index_count: mesh.indices.len() as u32,
                    },
                );
                let (vertex_byte_offset, index_byte_offset, geometry_layout) = match &geometry {
                    gpu_driven::MeshGeometry::Shared(slice) => (
                        slice.vertex_offset,
                        slice.index_offset,
                        self.gpu_driven.arena_layout(),
                    ),
                    gpu_driven::MeshGeometry::Dedicated { layout, .. } => (0, 0, *layout),
                };
                let vertex_buffer_view_id = self.material_system.indirection.register_buffer_view(
                    material_indirection::ResidentBufferView {
                        byte_offset: vertex_byte_offset,
                        byte_size: mesh.vertices.len() as u64 * geometry_layout.stride(),
                    },
                );
                let index_buffer_view_id = self.material_system.indirection.register_buffer_view(
                    material_indirection::ResidentBufferView {
                        byte_offset: index_byte_offset,
                        byte_size: (mesh.indices.len() * std::mem::size_of::<u32>()) as u64,
                    },
                );
                let material_uniform = self.create_scene_material_uniform(
                    mesh.metallic_factor,
                    mesh.roughness_factor,
                    mesh.emissive_factor,
                    mesh.metallic_roughness_texture_idx.is_some(),
                    mesh.specular_glossiness_factor,
                    shader_alpha,
                    mesh.alpha_coverage_mips,
                    [crate::models::MaterialTextureAffineTransform::default();
                        crate::models::StandardMaterialTextureSlot::COUNT],
                    [1.0, 1.0],
                    1.0,
                );
                let material_bg = self.create_scene_material_bg(
                    base_color_idx,
                    normal_idx,
                    mr_idx,
                    em_idx,
                    occ_idx,
                    &material_uniform,
                );
                let valid_secondary_tex_coords = mesh
                    .secondary_tex_coords
                    .as_ref()
                    .filter(|coords| coords.len() == mesh.vertices.len());
                if mesh.secondary_tex_coords.is_some() && valid_secondary_tex_coords.is_none() {
                    log::warn!(
                        "bloom materials: cached physical TEXCOORD_1 stream length does not \
                         match the mesh vertex count; using scalar physical factors"
                    );
                }
                let combined_refractive = self.create_scene_layered_refractive_material_bg(
                    base_color_idx,
                    normal_idx,
                    mr_idx,
                    em_idx,
                    occ_idx,
                    &material_uniform,
                    transmission,
                    mesh.layered_pbr,
                    valid_secondary_tex_coords.is_some(),
                );
                let (
                    refractive_uniform,
                    refractive_layered_uniform,
                    refractive_material_bg,
                    refractive_uses_uv1,
                    refractive_layered,
                ) = if let Some((physical, layered, bind_group, uses_uv1)) = combined_refractive {
                    (
                        Some(physical),
                        Some(layered),
                        Some(bind_group),
                        uses_uv1,
                        true,
                    )
                } else {
                    self.create_scene_refractive_material_bg(
                        base_color_idx,
                        normal_idx,
                        mr_idx,
                        em_idx,
                        occ_idx,
                        &material_uniform,
                        transmission,
                        valid_secondary_tex_coords.is_some(),
                    )
                    .map(|(uniform, bind_group, uses_uv1)| {
                        (Some(uniform), None, Some(bind_group), uses_uv1, false)
                    })
                    .unwrap_or((None, None, None, false, false))
                };
                let refractive_uv1_buffer = if refractive_uses_uv1 {
                    valid_secondary_tex_coords.map(|coords| {
                        self.device
                            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                                label: Some("cached_refractive_uv1_vb"),
                                contents: bytemuck::cast_slice(coords),
                                usage: gpu::BufferUsages::VERTEX,
                            })
                    })
                } else {
                    None
                };
                let (layered_uniform, layered_material_bg, layered_uses_uv1) = if refractive_layered
                {
                    (None, None, false)
                } else {
                    self.create_scene_layered_pbr_material_bg(
                        base_color_idx,
                        normal_idx,
                        mr_idx,
                        em_idx,
                        occ_idx,
                        &material_uniform,
                        mesh.layered_pbr,
                        valid_secondary_tex_coords.is_some(),
                    )
                    .map(|(uniform, bind_group, uses_uv1)| {
                        (Some(uniform), Some(bind_group), uses_uv1)
                    })
                    .unwrap_or((None, None, false))
                };
                let layered_uv1_buffer = if layered_uses_uv1 {
                    valid_secondary_tex_coords.map(|coords| {
                        self.device
                            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                                label: Some("cached_layered_pbr_uv1_vb"),
                                contents: bytemuck::cast_slice(coords),
                                usage: gpu::BufferUsages::VERTEX,
                            })
                    })
                } else {
                    None
                };
                // Cutout casters get an alpha-test shadow bind group (base colour +
                // sampler + cutoff). wgpu keeps the buffer alive via the bind group,
                // but we hold the strong ref too (matches _material_uniform).
                let (shadow_cutout_bg, shadow_cutoff_buf) = if mesh.alpha_cutoff > 0.0 {
                    let cutoff_buf =
                        self.device
                            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                                label: Some("shadow_cutout_cutoff"),
                                contents: bytemuck::cast_slice(&[
                                    [
                                        mesh.alpha_cutoff,
                                        if mesh.alpha_coverage_mips { 1.0 } else { 0.0 },
                                        0.0,
                                        0.0,
                                    ],
                                    [1.0, 0.0, 0.0, 0.0],
                                    [0.0, 1.0, 0.0, 0.0],
                                ]),
                                usage: gpu::BufferUsages::UNIFORM,
                            });
                    let bi = base_color_idx as usize;
                    let base_tex = if base_color_idx == 0 || bi >= self.textures.len() {
                        &self.textures[0]
                    } else {
                        &self.textures[bi]
                    };
                    let base_view = base_tex.create_view(&gpu::TextureViewDescriptor::default());
                    let bg = self.device.create_bind_group(&gpu::BindGroupDescriptor {
                        label: Some("shadow_cutout_bg"),
                        layout: &self.shadow_map.cutout_tex_layout,
                        entries: &[
                            gpu::BindGroupEntry {
                                binding: 0,
                                resource: gpu::BindingResource::TextureView(&base_view),
                            },
                            gpu::BindGroupEntry {
                                binding: 1,
                                resource: gpu::BindingResource::Sampler(&self.sampler),
                            },
                            gpu::BindGroupEntry {
                                binding: 2,
                                resource: cutoff_buf.as_entire_binding(),
                            },
                        ],
                    });
                    (Some(bg), Some(cutoff_buf))
                } else {
                    (None, None)
                };
                let skin_candidate = skin_profile::candidate(mesh, is_skinned);
                let skin_mask = self.skin_profiles.bind(
                    &self.device,
                    &self.queue,
                    self.skin_scattering.shader_scale(),
                    skin_candidate.as_deref(),
                    &material_uniform,
                    &whole,
                    &mesh.indices,
                    None,
                );
                let profile_name = if is_skinned {
                    mesh.material_name.clone()
                } else {
                    None
                };
                if let Some(name) = profile_name.as_deref() {
                    for (row, profile) in self.surface_profiles.iter().enumerate() {
                        profile.write(&self.queue, &material_uniform, name, row, false);
                    }
                }
                GpuMesh {
                    profile_name,
                    skin_candidate,
                    skin_mask,
                    geometry,
                    index_count: mesh.indices.len() as u32,
                    source_transform,
                    local_min,
                    local_max,
                    joint_bounds,
                    rigid_bounds,
                    alpha_mode: mesh.alpha_mode,
                    double_sided: mesh.double_sided,
                    transmission,
                    refractive_material_bg,
                    _refractive_uniform: refractive_uniform,
                    _refractive_layered_uniform: refractive_layered_uniform,
                    refractive_layered,
                    refractive_uv1_buffer,
                    refractive_uses_uv1,
                    layered_pbr: mesh.layered_pbr,
                    layered_material_bg,
                    _layered_uniform: layered_uniform,
                    layered_uv1_buffer,
                    layered_uses_uv1,
                    material_bg,
                    material_textures: [base_color_idx, normal_idx, mr_idx, em_idx, occ_idx],
                    uv_density: texture_streaming::uv_density(&whole, &mesh.indices),
                    _material_uniform: material_uniform,
                    shadow_cutout_bg,
                    _shadow_cutoff_buf: shadow_cutoff_buf,
                    // PT-6 — bind-pose geometry retained for the dynamic
                    // TLAS path (skinned only; a handful of enemy models,
                    // a few thousand verts each).
                    cpu_vertices: if is_skinned {
                        Some(whole.clone())
                    } else {
                        None
                    },
                    cpu_indices: if is_skinned {
                        Some(mesh.indices.clone())
                    } else {
                        None
                    },
                    cpu_secondary_uvs: if is_skinned {
                        valid_secondary_tex_coords.cloned()
                    } else {
                        None
                    },
                    base_color_idx: base_color_idx as u32,
                    metallic_factor: mesh.metallic_factor,
                    roughness_factor: mesh.roughness_factor,
                    material_id,
                    mesh_id,
                    vertex_buffer_view_id,
                    index_buffer_view_id,
                }
            })
            .collect();

        self.model_gpu_cache.insert(handle_bits, Some(gpu_meshes));
        self.register_model_morphs(handle_bits, &meshes);
        true
    }

    // 3D texture tracking

    fn ensure_draw_state_3d(&mut self, texture_idx: u32) {
        let needs_new = self.draw_calls_3d.last().is_none_or(|call| {
            call.texture_idx != texture_idx
                || call.cast_shadow != self.immediate_cast_shadows
                || call.local_cast != self.immediate_local_cast
        });
        if needs_new {
            self.push_draw_call_3d(texture_idx, false);
        }
    }

    /// Start a NEW 3D segment even when the texture matches the current
    /// one. Model draws use this (with `bounded = true`) so each model
    /// gets its own segment with its own world AABB + content identity —
    /// the shadow pass then culls/caches per segment instead of treating
    /// the whole immediate batch as one unbounded, always-dirty caster.
    fn push_draw_call_3d(&mut self, texture_idx: u32, bounded: bool) {
        self.draw_calls_3d.push(DrawCall3D {
            texture_idx,
            index_start: self.indices_3d.len() as u32,
            vertex_start: self.vertices_3d.len() as u32,
            wmin: [f32::MAX; 3],
            wmax: [f32::MIN; 3],
            has_skinned: false,
            content_hash: FNV_OFFSET,
            bounded,
            cast_shadow: self.immediate_cast_shadows,
            local_cast: self.immediate_local_cast,
        });
    }

    /// Fill bounds + content hash for primitive-only 3D segments
    /// (drawCube/drawSphere/…, whose ~20 inline push sites aren't
    /// instrumented). Their verts are world-space, so a min/max +
    /// position hash over the segment's vertex range is exact. Skinned
    /// verts can't be bounded from vertex data (rest-pose positions) —
    /// a segment containing any keeps the "no bounds" sentinel and is
    /// treated as always-dirty, which reproduces the old conservative
    /// behavior. Idempotent per frame via the `bounded` flag.
    pub(crate) fn scan_unbounded_segments_3d(&mut self) {
        let num_calls = self.draw_calls_3d.len();
        for ci in 0..num_calls {
            if self.draw_calls_3d[ci].bounded {
                continue;
            }
            let vstart = self.draw_calls_3d[ci].vertex_start as usize;
            let vend = if ci + 1 < num_calls {
                self.draw_calls_3d[ci + 1].vertex_start as usize
            } else {
                self.vertices_3d.len()
            };
            let mut wmin = [f32::MAX; 3];
            let mut wmax = [f32::MIN; 3];
            let mut hash = FNV_OFFSET;
            let mut has_skinned = false;
            for v in &self.vertices_3d[vstart.min(vend)..vend] {
                let is_skinned = v.weights[0] + v.weights[1] + v.weights[2] + v.weights[3] > 0.01;
                if is_skinned {
                    has_skinned = true;
                    continue;
                }
                for a in 0..3 {
                    if v.position[a] < wmin[a] {
                        wmin[a] = v.position[a];
                    }
                    if v.position[a] > wmax[a] {
                        wmax[a] = v.position[a];
                    }
                }
                hash = fnv1a_bytes(hash, bytemuck::bytes_of(&v.position));
            }
            let call = &mut self.draw_calls_3d[ci];
            call.has_skinned = has_skinned;
            if !has_skinned && wmin[0] <= wmax[0] {
                call.wmin = wmin;
                call.wmax = wmax;
            }
            call.content_hash = hash;
            call.bounded = true;
        }
    }

    pub fn set_texture_3d(&mut self, texture_idx: u32) {
        self.current_texture_3d = texture_idx;
    }
}

/// Per-joint rest bounds of a skinned mesh, and the bounds of its weightless
/// vertices (see `GpuMesh::joint_bounds`).
fn skinned_joint_bounds(
    vertices: &crate::models::VertexStore,
) -> (Vec<([f32; 3], [f32; 3])>, ([f32; 3], [f32; 3])) {
    let empty = ([f32::MAX; 3], [f32::MIN; 3]);
    let grow = |b: &mut ([f32; 3], [f32; 3]), p: [f32; 3]| {
        for a in 0..3 {
            b.0[a] = b.0[a].min(p[a]);
            b.1[a] = b.1[a].max(p[a]);
        }
    };
    let mut joints: Vec<([f32; 3], [f32; 3])> = Vec::new();
    let mut rigid = empty;
    for (i, &p) in vertices.positions().iter().enumerate() {
        let (js, ws) = (vertices.joint(i), vertices.weight(i));
        let mut weighted = false;
        for k in 0..4 {
            if ws[k] > 0.0 {
                weighted = true;
                let j = js[k].max(0.0) as usize;
                if joints.len() <= j {
                    joints.resize(j + 1, empty);
                }
                grow(&mut joints[j], p);
            }
        }
        if !weighted {
            grow(&mut rigid, p);
        }
    }
    let sentinel = |b: ([f32; 3], [f32; 3])| {
        if b.0[0] > b.1[0] {
            ([1.0; 3], [-1.0; 3])
        } else {
            b
        }
    };
    (joints.into_iter().map(sentinel).collect(), sentinel(rigid))
}

#[cfg(test)]
mod skinned_bounds_tests {
    use super::*;

    #[test]
    fn every_posed_vertex_lies_in_the_union_of_its_joints_posed_boxes() {
        // a deterministic scatter of vertices over 6 joints, up to 4 weights each
        let mut seed = 12345u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut vertices = Vec::new();
        for _ in 0..400 {
            let mut weights = [rnd(), rnd(), rnd(), rnd()];
            if rnd() < 0.5 {
                weights[2] = 0.0;
                weights[3] = 0.0;
            }
            let sum: f32 = weights.iter().sum();
            vertices.push(Vertex3D {
                position: [rnd() - 0.5, rnd() * 1.8, rnd() * 0.4 - 0.2],
                normal: [0.0, 1.0, 0.0],
                color: [1.0; 4],
                uv: [0.0; 2],
                joints: std::array::from_fn(|_| (rnd() * 6.0).floor()),
                weights: weights.map(|w| w / sum),
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
        let store = crate::models::VertexStore::from_vertices(&vertices);
        let (joint_bounds, _) = skinned_joint_bounds(&store);
        // a pose: each joint a rotation about y and z with a translation
        let palette: Vec<[[f32; 4]; 4]> = (0..6)
            .map(|j| {
                let (a, b) = (j as f32 * 0.7, j as f32 * 0.4 - 1.0);
                let (ca, sa, cb, sb) = (a.cos(), a.sin(), b.cos(), b.sin());
                // column-major: R = Ry(a) * Rz(b), then translate
                [
                    [ca * cb, sb, -sa * cb, 0.0],
                    [-ca * sb, cb, sa * sb, 0.0],
                    [sa, 0.0, ca, 0.0],
                    [j as f32 * 0.3, 0.5, -0.2 * j as f32, 1.0],
                ]
            })
            .collect();
        let apply = |m: &[[f32; 4]; 4], p: [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r])
        };
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for (j, &(b0, b1)) in joint_bounds.iter().enumerate() {
            if b0[0] <= b1[0] {
                let (m0, m1) = transform_aabb(&palette[j], b0, b1);
                for a in 0..3 {
                    lo[a] = lo[a].min(m0[a]);
                    hi[a] = hi[a].max(m1[a]);
                }
            }
        }
        for v in &vertices {
            let mut posed = [0.0f32; 3];
            for k in 0..4 {
                if v.weights[k] > 0.0 {
                    let p = apply(&palette[v.joints[k] as usize], v.position);
                    for a in 0..3 {
                        posed[a] += v.weights[k] * p[a];
                    }
                }
            }
            for a in 0..3 {
                assert!(
                    posed[a] >= lo[a] - 1e-4 && posed[a] <= hi[a] + 1e-4,
                    "{posed:?} outside {lo:?}..{hi:?}"
                );
            }
        }
    }
}
