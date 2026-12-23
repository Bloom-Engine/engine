//! Cascaded shadow mapping (CSM) for Bloom Engine.
//!
//! Implements 3-cascade directional light shadow mapping with PCF
//! (Percentage-Closer Filtering). The camera frustum is split into
//! near/mid/far slices, each rendered from the light's perspective into
//! its own depth texture. The scene shader selects the tightest cascade
//! for each fragment, giving high shadow resolution near the camera and
//! coverage out to the far plane.

use crate::gpu;
use crate::renderer::cor_pipeline;
use crate::renderer::lazy_pipeline::LazyRenderPipeline;
use crate::renderer::vertex_formats::MeshPipelines;
use crate::renderer::IDENTITY_MAT4;

/// Number of shadow cascades.
pub const NUM_CASCADES: usize = 3;
/// Default `ShadowMap::light_hold_degrees` (issue 375).
pub const DEFAULT_LIGHT_HOLD_DEGREES: f32 = 0.02;
/// Per-cascade shadow map resolution. Back to 2048 for desktop targets:
/// the 1024 cut was made chasing 60 fps on the Sponza benchmark machine
/// (integrated GPU); discrete desktop GPUs have shadow-pass headroom, and
/// at fullscreen native resolutions 1024 maps read visibly soft on
/// near-field edges. The normal-offset receiver bias and PCF radius are
/// texel-proportional, so both adapt to the size automatically.
pub const CASCADE_MAP_SIZE: u32 = 2048;

static CASCADE_SIZE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(CASCADE_MAP_SIZE);
static CASCADE_SIZE_LOCKED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether the shadow maps are built (the cascade size and the character tiles
/// are fixed from then on).
pub(crate) fn cascade_size_locked() -> bool {
    CASCADE_SIZE_LOCKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The side of each cascade map in texels (default `CASCADE_MAP_SIZE`).
pub fn cascade_map_size() -> u32 {
    CASCADE_SIZE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Choose the cascade map size (1024, 2048 or 4096). Only before the window
/// is created: the maps and everything bound to them are built once. Returns
/// false once that has happened. Sharpness is texels per metre, so a game
/// that also shortens `set_shadow_distance` can keep it with smaller maps:
/// 40 m at 1024 equals the default 80 m at 2048 with a quarter of the pixels.
pub fn store_cascade_map_size(texels: u32) -> bool {
    if CASCADE_SIZE_LOCKED.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    let size = match texels {
        0..=1535 => 1024,
        1536..=3071 => 2048,
        _ => 4096,
    };
    CASCADE_SIZE.store(size, std::sync::atomic::Ordering::Relaxed);
    true
}
pub const SHADOW_NEAR: f32 = 0.1;
pub const SHADOW_FAR: f32 = 100.0;
/// Dynamic-uniform buffer stride for per-node shadow uniforms. Must
/// be >= sizeof(ShadowUniforms) (144B) and a multiple of the device's
/// min_uniform_buffer_offset_alignment. 256 is safe on every platform.
pub const SHADOW_UNIFORM_STRIDE: u32 = 256;
/// Per-cascade shadow-uniform slots. The complete Bistro reference contains
/// 1,175 static casters in its far cascade. The former 1,024-slot arena also
/// reserved 256 slots for dynamics, silently truncating static casters at 768;
/// which buildings cast shadows then changed as camera-driven cascade culling
/// changed. 2,048 retains the full reference scene plus the dynamic reserve.
/// At a 256-byte aligned stride this costs 1.5 MiB across all three cascades
/// (0.75 MiB more than the old arena) and does not add work on cache-hit frames.
pub const SHADOW_MAX_NODES: u32 = 2048;
/// Slots at the TAIL of each cascade's uniform region reserved for
/// dynamic casters, which re-render every frame while static casters keep their
/// cached depth. Disjoint slot ranges keep the every-frame dynamic writes from
/// clobbering the uniforms the static render was encoded against (all
/// `write_buffer`s land at submit, before any pass executes).
///
/// EN-042 — raised from 64. Sixty-four was fine while "dynamic" meant a handful of
/// characters, and became a trap the moment a *forest* could go dynamic: 88 trees x
/// 4 primitives is 352 casters, the overflow was dropped in queue order, and what
/// disappeared was whatever happened to be last — twice this session, that was the
/// player's own shadow from under their feet. 256 covers a moving crowd; the drop is
/// also RANKED now (see shadow_pass.rs) so an overflow costs a canopy shadow rather
/// than a character's.
pub const SHADOW_MAX_DYNAMIC: u32 = 256;

/// Depth-only shader for shadow pass.
pub const SHADOW_SHADER: &str = concat!(
    include_str!("../shaders/common/foliage_wind.wgsl"),
    r#"
struct ShadowUniforms {
    light_vp: mat4x4<f32>,
    model: mat4x4<f32>,
    misc: vec4<f32>,   // x = joint offset (skinned variant), z = foliage wind amount
    wind: vec4<f32>,   // xy = dir, z = amplitude, w = time
};

@group(0) @binding(0) var<uniform> shadow_u: ShadowUniforms;

// Only what the shader reads. The pipeline's vertex layout still describes the whole vertex;
// an input declared and not read may still be fetched (a fixed-function vertex fetch, as on
// Bloom's Metal), so each shadow shader declares only its own (issue 375).
struct ShadowVertexInput {
    @location(0) position: vec3<f32>,
};

@vertex
fn vs_shadow(in: ShadowVertexInput) -> @builtin(position) vec4<f32> {
    // is_leaf = 0: this pipeline draws the opaque casters (trunks, branches).
    let p = foliage_wind_local(in.position, shadow_u.model, shadow_u.wind, shadow_u.misc.z, 0.0);
    let world_pos = shadow_u.model * vec4<f32>(p, 1.0);
    return shadow_u.light_vp * world_pos;
}
"#
);

/// Alpha-tested shadow shader for cutout foliage (trees, grass, leaves). Same
/// depth-only output as SHADOW_SHADER but samples the caster's base-colour
/// alpha and discards below the material cutoff, so cutout cards cast their
/// real shape (dappled light) instead of an opaque billboard blob. Used by a
/// dedicated pipeline; the opaque shadow path stays untouched.
pub const SHADOW_SHADER_CUTOUT: &str = concat!(
    include_str!("../shaders/common/foliage_wind.wgsl"),
    r#"
struct ShadowUniforms {
    light_vp: mat4x4<f32>,
    model: mat4x4<f32>,
    misc: vec4<f32>,   // x = joint offset (skinned variant), z = foliage wind amount
    wind: vec4<f32>,   // xy = dir, z = amplitude, w = time
};
@group(0) @binding(0) var<uniform> shadow_u: ShadowUniforms;

struct CutoutUniforms {
    cutoff: vec4<f32>, // x = alpha cutoff, y = lower mips store coverage
    uv_row_0: vec4<f32>,
    uv_row_1: vec4<f32>,
};
@group(1) @binding(0) var base_tex: texture_2d<f32>;
@group(1) @binding(1) var base_samp: sampler;
@group(1) @binding(2) var<uniform> cut: CutoutUniforms;

// Only what the shader reads (the layout describes the whole vertex, as above).
struct ShadowVertexInput {
    @location(0) position: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
};
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
};

// The 4x4 Bayer threshold (0.5..15.5)/16 at (x, y), from the bits of x ^ y and
// y. A table indexed by the pixel would be a local array: SPIR-V can't index a
// constant array with a runtime value, so it becomes function memory, which
// mobile GPUs (Adreno) keep in scratch memory.
fn bayer4(x: u32, y: u32) -> f32 {
    let v = x ^ y;
    let i = ((v & 1u) << 3u) | ((y & 1u) << 2u) | (v & 2u) | ((y & 2u) >> 1u);
    return (f32(i) + 0.5) / 16.0;
}

// Match the scene pass's authored-space coverage phase. A shadow-map pixel
// phase changes whenever a cascade refits, which made stationary foliage cast
// a visibly different dappled shadow as the camera moved.
fn mask_coverage_threshold(
    uv: vec2<f32>,
    dimensions: vec2<u32>,
    lod: f32,
) -> f32 {
    let wrapped_uv = uv - floor(uv);
    // Match the scene pass's sampled-mip footprint. A level-zero phase at
    // distance makes one shadow texel cross many binary leaf decisions during
    // even a sub-texel cascade translation, which appears as bright sparkle.
    let phase_lod = max(floor(lod), 1.0);
    let mip_scale = exp2(-phase_lod);
    let mip_dimensions = max(
        floor(vec2<f32>(dimensions) * mip_scale),
        vec2<f32>(1.0),
    );
    let texel = vec2<u32>(floor(wrapped_uv * mip_dimensions));
    let x = texel.x & 3u;
    let y = texel.y & 3u;
    return bayer4(x, y);
}

fn mask_texture_lod(uv: vec2<f32>, dimensions: vec2<u32>) -> f32 {
    let extent = vec2<f32>(dimensions);
    let dx = dpdx(uv) * extent;
    let dy = dpdy(uv) * extent;
    return max(0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1.0)), 0.0);
}

@vertex
fn vs_shadow_cutout(in: ShadowVertexInput) -> VsOut {
    var o: VsOut;
    // is_leaf = 1: this pipeline draws the cutout cards, so they get the fast
    // flutter layer -- and their shadows now flutter with them.
    let p = foliage_wind_local(in.position, shadow_u.model, shadow_u.wind, shadow_u.misc.z, 1.0);
    let world_pos = shadow_u.model * vec4<f32>(p, 1.0);
    o.pos = shadow_u.light_vp * world_pos;
    o.uv = in.uv;
    o.alpha = in.color.a;
    return o;
}

@fragment
fn fs_shadow_cutout(in: VsOut) {
    let uv = vec2<f32>(
        dot(cut.uv_row_0.xyz, vec3<f32>(in.uv, 1.0)),
        dot(cut.uv_row_1.xyz, vec3<f32>(in.uv, 1.0)),
    );
    var survives = true;
    if (cut.cutoff.y > 0.5) {
        let lod = mask_texture_lod(uv, textureDimensions(base_tex));
        if (lod <= 0.5) {
            let authored_alpha =
                textureSampleLevel(base_tex, base_samp, uv, 0.0).a * in.alpha;
            survives = authored_alpha >= cut.cutoff.x;
        } else if (lod >= 1.0) {
            let coverage = textureSampleLevel(base_tex, base_samp, uv, lod).a;
            survives = coverage >= mask_coverage_threshold(
                uv,
                textureDimensions(base_tex),
                lod,
            );
        } else {
            let authored_alpha =
                textureSampleLevel(base_tex, base_samp, uv, 0.0).a * in.alpha;
            let coverage = textureSampleLevel(base_tex, base_samp, uv, 1.0).a;
            let probability = mix(
                select(0.0, 1.0, authored_alpha >= cut.cutoff.x),
                coverage,
                smoothstep(0.5, 1.0, lod),
            );
            survives = probability >= mask_coverage_threshold(
                uv,
                textureDimensions(base_tex),
                max(lod, 1.0),
            );
        }
    } else {
        let raw_alpha = textureSample(base_tex, base_samp, uv).a * in.alpha;
        survives = raw_alpha >= cut.cutoff.x;
    }
    if (!survives) { discard; }
}
"#
);

/// Skinned shadow shader for animated characters (player, enemies). Their
/// vertices are *rest-pose* (cached model VBs with raw joint indices, or the
/// immediate-mode batch with pre-offset ones), with world placement living
/// entirely in the per-frame joint matrices. The plain `vs_shadow` doesn't
/// skin, so it would render those characters as a rest pose at the world
/// origin — i.e. no shadow under their feet. This variant skins per-vertex
/// (same math as the main scene shader) so characters cast a real, posed
/// shadow. The branch on total weight means the non-skinned verts sharing a
/// batch (ground cube, rigid accessories) still transform by the model
/// matrix as before.
pub const SHADOW_SHADER_SKINNED: &str = "
struct ShadowUniforms {
    light_vp: mat4x4<f32>,
    model: mat4x4<f32>,
    misc: vec4<f32>,   // x = joint offset for cached skinned casters
};
@group(0) @binding(0) var<uniform> shadow_u: ShadowUniforms;

struct JointMatrices { matrices: array<mat4x4<f32>, 1024> };
@group(1) @binding(0) var<uniform> joints: JointMatrices;

// Only what the shader reads (the layout describes the whole vertex, as above).
struct ShadowVertexInput {
    @location(0) position: vec3<f32>,
    @location(4) joints: vec4<f32>,
    @location(5) weights: vec4<f32>,
};

@vertex
fn vs_shadow_skinned(in: ShadowVertexInput) -> @builtin(position) vec4<f32> {
    let total_weight = in.weights.x + in.weights.y + in.weights.z + in.weights.w;
    var pos = vec4<f32>(in.position, 1.0);
    if (total_weight > 0.01) {
        // misc.x = joint-buffer base offset for cached skinned casters
        // (raw VB indices); 0 for the immediate batch (pre-offset).
        let j0 = u32(in.joints.x + shadow_u.misc.x); let j1 = u32(in.joints.y + shadow_u.misc.x);
        let j2 = u32(in.joints.z + shadow_u.misc.x); let j3 = u32(in.joints.w + shadow_u.misc.x);
        // Joint matrices already bake scale + world position + rotation, so the
        // skinned result is world-space; the model matrix is identity for the
        // immediate-mode batch and is intentionally not re-applied here.
        pos = joints.matrices[j0] * pos * in.weights.x
            + joints.matrices[j1] * pos * in.weights.y
            + joints.matrices[j2] * pos * in.weights.z
            + joints.matrices[j3] * pos * in.weights.w;
        return shadow_u.light_vp * pos;
    }
    let world_pos = shadow_u.model * pos;
    return shadow_u.light_vp * world_pos;
}
";

// Share the entire coverage test, including transformed UVs and vertex alpha.
pub(crate) fn skinned_cutout_shader() -> String {
    let (_, cutout) = SHADOW_SHADER_CUTOUT
        .split_once("struct CutoutUniforms")
        .unwrap();
    let (bindings, rest) = cutout.split_once("struct ShadowVertexInput").unwrap();
    let (_, rest) = rest.split_once("struct VsOut").unwrap();
    let (helpers, rest) = rest.split_once("@vertex").unwrap();
    let (_, fragment) = rest.split_once("@fragment").unwrap();
    let vertex = SHADOW_SHADER_SKINNED
        .replace(
            "    @location(4)",
            "    @location(2) color: vec4<f32>,\n    @location(3) uv: vec2<f32>,\n    @location(4)",
        )
        .replace("-> @builtin(position) vec4<f32>", "-> VsOut")
        .replace(
            "return shadow_u.light_vp * pos;",
            "return VsOut(shadow_u.light_vp * pos, in.uv, in.color.a);",
        )
        .replace(
            "return shadow_u.light_vp * world_pos;",
            "return VsOut(shadow_u.light_vp * world_pos, in.uv, in.color.a);",
        );
    let bindings = bindings.replace("@group(1)", "@group(2)");
    format!("{vertex}\nstruct CutoutUniforms{bindings}struct VsOut{helpers}@fragment{fragment}")
}

/// Uniform data for the shadow pass.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShadowUniforms {
    pub light_vp: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    /// x = joint-buffer base offset for skinned CACHED casters (their
    /// VBs keep raw joint indices; `vs_shadow_skinned` adds this before
    /// indexing). 0 for everything else, including the immediate batch
    /// whose vertex joints are pre-offset CPU-side.
    /// z = foliage wind amount for this caster (0 = rigid). A tree that bends in
    /// the scene pass but not in the shadow pass detaches from its own shadow.
    /// y, w = the impulse bend's amount and height (`shadow_bend.rs`; 0 = unbent).
    pub misc: [f32; 4],
    /// Global wind: xy = direction in XZ, z = amplitude, w = elapsed seconds.
    /// The shadow pass needs it for the same reason the scene pass does.
    pub wind: [f32; 4],
}

/// Shadow map resources for cascaded shadow mapping.
pub struct ShadowMap {
    pub(crate) portrait_range: f32,
    /// The live cascades, one layer each (see `ShadowMap::new`).
    pub depth_texture: gpu::Texture,
    /// Layer `i` of `depth_texture` as a 2D view.
    pub depth_views: [gpu::TextureView; NUM_CASCADES],
    /// All the cascades as a 2D array view, the layer being the cascade.
    pub depth_array_view: gpu::TextureView,
    /// The character shadow tiles' GPU side, where they exist
    /// (`crate::character_shadows`): their layers follow the cascades'.
    pub(crate) character: Option<crate::character_shadows::CharacterShadowGpu>,
    /// Cached static-caster depth per cascade ("cached whole-scene
    /// shadows"): scene nodes / cached models / material draws render in
    /// here only when the cascade's VP or static content changes. Every
    /// frame the live cascade texture starts as a copy of this and only
    /// dynamic casters (the immediate batch: animated characters,
    /// moving primitives) are drawn on top — so one animated model no
    /// longer forces the whole forest to re-render three times.
    pub static_depth_textures: [gpu::Texture; NUM_CASCADES],
    pub static_depth_views: [gpu::TextureView; NUM_CASCADES],
    /// Writes a cascade's static depth into the live layer as the first draw
    /// of its dynamic pass (see `create_static_restore`).
    pub restore_pipeline: gpu::RenderPipeline,
    pub restore_bind_groups: [gpu::BindGroup; NUM_CASCADES],
    pub sampler: gpu::Sampler,
    pub bind_group_layout: gpu::BindGroupLayout,
    pub bind_group: gpu::BindGroup,
    /// Per vertex format (vertex_formats.rs), as `pipeline_cutout`.
    pub pipeline: MeshPipelines,
    /// Alpha-tested variant for cutout foliage casters. Opaque casters keep
    /// using `pipeline` (byte-identical to before this was added).
    pub pipeline_cutout: MeshPipelines,
    /// Skinning-aware variant for the immediate-mode batch (animated
    /// characters). Binds the joint-matrix buffer at group 1 and skins
    /// per-vertex so player/enemies cast a real posed shadow.
    pub pipeline_skinned: LazyRenderPipeline,
    pub pipeline_skinned_cutout: LazyRenderPipeline,
    /// Group-1 layout for `pipeline_cutout`: base-colour tex + sampler + a
    /// cutoff uniform. Per-mesh bind groups are built against this in
    /// `cache_model_if_static`.
    pub cutout_tex_layout: gpu::BindGroupLayout,
    /// The bent variants and the field they read (`shadow_bend.rs`), once the renderer
    /// has a field.
    pub(crate) bend: Option<crate::shadow_bend::ShadowBend>,
    pub uniform_buffer: gpu::Buffer,
    pub uniform_bind_group: gpu::BindGroup,
    pub uniform_layout: gpu::BindGroupLayout,
    pub light_vps: [[[f32; 4]; 4]; NUM_CASCADES],
    /// View-space Z split distances for each cascade. Cascade i covers
    /// [cascade_splits[i-1], cascade_splits[i]]; cascade 0 starts at near.
    pub cascade_splits: [f32; NUM_CASCADES],
    pub enabled: bool,
    /// Forces a shadow re-render next frame. Set by `invalidate()`
    /// (on light direction change, `setShadowsEnabled(true)`, resize,
    /// shadow-texture aliasing, etc.). Cleared after a render.
    pub dirty: bool,
    /// Escape hatch for games with continuously-changing light state
    /// where the cache hit rate would be ~zero anyway. When true, every
    /// frame renders shadows; the cache is bypassed.
    pub always_fresh: bool,
    /// Redraw the cascades beyond the first on alternate frames (default
    /// off). See `Renderer::set_shadow_cascade_stagger`.
    pub stagger: bool,
    /// With `stagger`: a cascade beyond the first is redrawn once in this many
    /// frames, each on a frame of its own (2: alternate frames, the default).
    pub stagger_period: u32,
    /// Without `stagger`: the angle the light may turn from the direction the
    /// cascades were last drawn from before they are redrawn, in degrees
    /// (default 0.02; 0 redraws on any change, as before). Measured from the
    /// drawn direction, not the last frame's, so small steps add up and redraw
    /// once past it. A shadow is at most that angle off: 0.35 mm per metre of
    /// its length at 0.02 degrees.
    pub light_hold_degrees: f32,
    /// Shadow level of detail (default off: `lod_from` is NUM_CASCADES). In
    /// the cascades from `lod_from` on, a node with levels of detail casts
    /// with its level `lod_level` (an index into its levels; the coarsest it
    /// has if it has fewer), whatever level the camera draws it at. See
    /// `Renderer::light_config` keys 8 and 9.
    pub lod_from: usize,
    pub lod_level: usize,
    /// Tangent of the key light's angular diameter (the sun and the moon:
    /// 0.53 degrees, 0.00925), 0 = off. With it the cascade filter widens with
    /// the distance from a shadow's caster. See `Renderer::set_sun_angular_diameter`.
    pub sun_penumbra: f32,
    /// Frame counter for `stagger`.
    pub stagger_frame: u32,
    /// How far from the camera the cascades reach, in metres (default 80).
    /// See `Renderer::set_shadow_distance`.
    pub distance: f32,
    /// The sun shadow's filter: 4 hardware-PCF taps (a 3x3-texel tent, the
    /// mobile filter) instead of the 16-tap Poisson disc. Default on Android.
    pub filter_4tap: bool,
    /// The share of the sun kept in its shadow (`set_sun_shadow_floor`, 0 to 0.03).
    pub(crate) sun_floor: f32,
    /// Cascade VPs that correspond to the contents currently stored in
    /// the depth textures. `None` before the first render. When the
    /// freshly-computed VPs match this byte-for-byte AND nothing else
    /// has invalidated, we can skip the render entirely and sample the
    /// retained depth textures. Texel-snapping + radius quantization in
    /// `compute_cascade_vps` means identical camera poses produce
    /// identical VPs, so this check is robust.
    pub rendered_light_vps: Option<[[[f32; 4]; 4]; NUM_CASCADES]>,
    /// Light direction used for the current depth-texture contents.
    /// Checked at the cache gate rather than on the setter because
    /// `begin_frame` resets `lighting_uniforms` to defaults every
    /// frame — comparing a setter's old-vs-new would always see the
    /// default as the "old" value and invalidate every frame.
    pub rendered_light_dir: Option<[f32; 3]>,
    /// Scene-graph version counter sampled at the last shadow render.
    /// `SceneGraph::shadow_version` increments whenever a shadow-casting
    /// node's transform / cast_shadow / visibility / geometry changes;
    /// a mismatch here forces a re-render.
    pub rendered_scene_version: u64,
    /// Shadow-flicker fix — per-cascade accepted pancake extents
    /// (back, far). Animated caster bounds drift a few centimetres per
    /// frame, and the raw 1/16 m ceil() quantization made the fitted VP
    /// toggle between two matrices whenever that drift straddled a
    /// step. The accepted extent grows immediately (casters must stay
    /// inside the volume) but shrinks only when the raw need has
    /// dropped well below it — so idle animations stop re-fitting the
    /// cascades every few frames.
    pancake_hysteresis: [[f32; 2]; NUM_CASCADES],
    /// Per-cascade STATIC caster-content signature at the last render
    /// of that cascade's static depth texture (hash of every
    /// non-immediate caster that passed its frustum filter: identity +
    /// transform). 0 = never rendered. Together with a per-cascade VP
    /// compare this decides when the static cache must re-render — the
    /// whole-pass cache above only ever hit for fully-retained scenes.
    pub rendered_cascade_sig: [u64; NUM_CASCADES],
    /// Whether the live cascade texture currently contains dynamic
    /// casters. A cascade whose dynamics all left still needs one
    /// refresh copy to clear their stale shadows.
    pub had_dynamic: [bool; NUM_CASCADES],
    /// Monotonic per-cascade version of the *live* opaque depth. Lazy
    /// secondary visibility representations use this instead of guessing
    /// whether a static-cache copy or dynamic overlay changed their blocker.
    pub(crate) live_cascade_generation: [u64; NUM_CASCADES],
    /// Whether the cascade's static cache holds only the clear: its last render had no
    /// static caster. Such a cache is not cleared again while it stays empty.
    pub(crate) static_cache_clear: [bool; NUM_CASCADES],
    /// Static cascade depths drawn since start (`Renderer::shadow_cache_redraws`).
    pub(crate) static_redraws: u64,
    /// Whether the live cascade layer holds only the clear: a clear static cache was
    /// copied in and no dynamic caster drawn since. Such a layer is not refreshed.
    pub(crate) live_layer_clear: [bool; NUM_CASCADES],
    /// Monotonic counter folded into animated casters' signatures so
    /// any cascade containing one re-renders every frame.
    pub frame_nonce: u64,
    /// Cascade re-fit slack — the accepted ortho fit per cascade
    /// (cascades ≥ 1). While the freshly-required bounding sphere and
    /// pancake extents still fit inside the accepted volume, the
    /// cascade keeps its previous VP byte-for-byte, so camera travel
    /// of a few metres no longer invalidates the far cascades' cached
    /// depth. Accepted fits are inflated by `REFIT_SLACK` (the
    /// resolution cost of that inflation is bounded and uniform; the
    /// near cascade is exempt and stays exact-fit).
    accepted_fit: [Option<AcceptedFit>; NUM_CASCADES],
    accepted_light_dir: Option<[f32; 3]>,
    /// Issue #132 — bounded virtual-page residency and invalidation.
    /// Sampling remains on CSM until the physical page renderer is qualified.
    pub(crate) virtual_map: crate::virtual_shadows::DirectionalVirtualShadowMap,
    /// Shadow cubes of a few local lights for material-path receivers
    /// (`renderer/local_light_shadows.rs`). Inert unless a game turns it on.
    pub(crate) local_lights: crate::renderer::local_light_shadows::LocalLightShadows,
    /// The static far layer (`crate::far_shadow`): with it set, cascade 2 is a
    /// fixed map over the game's box and cascades 0 and 1 split `distance`.
    pub far: Option<crate::far_shadow::FarShadow>,
    /// What the far map holds and when it was drawn.
    pub far_state: crate::far_shadow::FarShadowState,
}

/// Accepted (slack-inflated) ortho fit for one cascade. `ls_x`/`ls_y`
/// are the snapped center in the light-plane basis; `radius` is the
/// final ortho half-extent; `back`/`far` the accepted pancake extents
/// along the light axis relative to `center`.
#[derive(Copy, Clone)]
struct AcceptedFit {
    ls_x: f32,
    ls_y: f32,
    center: [f32; 3],
    radius: f32,
    back: f32,
    far: f32,
}

/// Re-fit slack factor for cascades ≥ 1. 15% larger ortho extent buys
/// ~0.15 × radius of camera travel between re-fits (≈ 4-5 m on a far
/// cascade) at the cost of ~15% coarser texels on the mid/far cascades
/// only. PCF radius and the normal-offset receiver bias are
/// texel-proportional, so the softening stays coherent (no acne).
const REFIT_SLACK: f32 = 1.15;

/// The static-cache restore: one full-map triangle whose fragment stage writes
/// the cached static depth of its texel, unchanged, as the fragment's depth.
///
/// A cascade with moving casters used to be refreshed by a texture copy from
/// the static cache followed by a pass that loaded the copy back. Drawing the
/// cache into a cleared pass gives the live layer the same texel values (a
/// 32-bit float read and written as is, no bias, test Always) in one pass: a
/// tile-based GPU does neither the copy nor the load.
const STATIC_RESTORE_SHADER: &str = "
@group(0) @binding(0) var static_depth: texture_depth_2d;

@vertex
fn vs_restore(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_restore(@builtin(position) position: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(static_depth, vec2<i32>(position.xy), 0);
}
";

fn create_static_restore(
    device: &gpu::Device,
    static_depth_views: &[gpu::TextureView; NUM_CASCADES],
) -> (gpu::RenderPipeline, [gpu::BindGroup; NUM_CASCADES]) {
    let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("shadow_static_restore_layout"),
        entries: &[gpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: gpu::ShaderStages::FRAGMENT,
            ty: gpu::BindingType::Texture {
                sample_type: gpu::TextureSampleType::Depth,
                view_dimension: gpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("shadow_static_restore_shader"),
        source: gpu::ShaderSource::Wgsl(STATIC_RESTORE_SHADER.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
        label: Some("shadow_static_restore_pipeline_layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("shadow_static_restore_pipeline"),
        layout: Some(&pipeline_layout),
        vertex: gpu::VertexState {
            module: &shader,
            entry_point: Some("vs_restore"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(gpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_restore"),
            targets: &[],
            compilation_options: Default::default(),
        }),
        primitive: gpu::PrimitiveState::default(),
        depth_stencil: Some(gpu::DepthStencilState {
            format: gpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(gpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: gpu::DepthBiasState::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let bind_groups = std::array::from_fn(|i| {
        device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("shadow_static_restore_bg"),
            layout: &layout,
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::TextureView(&static_depth_views[i]),
            }],
        })
    });
    (pipeline, bind_groups)
}

impl ShadowMap {
    pub fn new(
        device: &gpu::Device,
        vertex_layout: gpu::VertexBufferLayout<'static>,
        joint_layout: &gpu::BindGroupLayout,
    ) -> Self {
        // The live cascades are the layers of one depth texture: the scene
        // shader samples them through one array view with the cascade as the
        // layer, so a pixel's cascade choice is a coordinate, not a branch
        // between textures. (Pixels of one quad sampling different textures in
        // divergent branches lose their writes on Adreno; and each branch was
        // another inlined copy of the filter.) `depth_views` are the layers'
        // own views, for rendering and for the consumers that bind cascades
        // one by one. The static caches are separate copy sources.
        // Character shadow tiles (`crate::character_shadows`) are more layers of
        // the same array, after the cascades.
        let character_tiles = crate::character_shadows::decide(device);
        CASCADE_SIZE_LOCKED.store(true, std::sync::atomic::Ordering::Relaxed);
        let depth_texture = device.create_texture(&gpu::TextureDescriptor {
            label: Some("shadow_depth_cascades"),
            size: gpu::Extent3d {
                width: cascade_map_size(),
                height: cascade_map_size(),
                depth_or_array_layers: NUM_CASCADES as u32 + character_tiles,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Depth32Float,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT
                | gpu::TextureUsages::TEXTURE_BINDING
                | gpu::TextureUsages::COPY_SRC
                // Refreshed from the static cache before dynamic
                // casters draw on top.
                | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let depth_views: [gpu::TextureView; NUM_CASCADES] = std::array::from_fn(|i| {
            depth_texture.create_view(&gpu::TextureViewDescriptor {
                label: Some(&format!("shadow_depth_cascade_{}", i)),
                dimension: Some(gpu::TextureViewDimension::D2),
                base_array_layer: i as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
        let depth_array_view = depth_texture.create_view(&gpu::TextureViewDescriptor {
            label: Some("shadow_depth_cascades"),
            dimension: Some(gpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let static_depth_textures: [gpu::Texture; NUM_CASCADES] = std::array::from_fn(|i| {
            device.create_texture(&gpu::TextureDescriptor {
                label: Some(&format!("shadow_static_depth_cascade_{}", i)),
                size: gpu::Extent3d {
                    width: cascade_map_size(),
                    height: cascade_map_size(),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: gpu::TextureFormat::Depth32Float,
                usage: gpu::TextureUsages::RENDER_ATTACHMENT
                    | gpu::TextureUsages::COPY_SRC
                    // (the far map's redraw is copied in: far_shadow.rs)
                    | gpu::TextureUsages::COPY_DST
                    // Read by the restore draw at the head of the dynamic pass.
                    | gpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        });
        let static_depth_views: [gpu::TextureView; NUM_CASCADES] = std::array::from_fn(|i| {
            static_depth_textures[i].create_view(&gpu::TextureViewDescriptor::default())
        });
        let (restore_pipeline, restore_bind_groups) =
            create_static_restore(device, &static_depth_views);

        // Comparison sampler for PCF
        let sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("shadow_sampler"),
            compare: Some(gpu::CompareFunction::LessEqual),
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            ..Default::default()
        });

        // Bind group layout for sampling shadow maps in the main pass:
        // 3 depth textures (bindings 0,1,2) + 1 comparison sampler (binding 3)
        let bind_group_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("shadow_sample_layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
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
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("shadow_sample_bg"),
            layout: &bind_group_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&depth_views[0]),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::TextureView(&depth_views[1]),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::TextureView(&depth_views[2]),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: gpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        // Shadow pass uniform layout (dynamic offset for per-node)
        let uniform_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("shadow_uniform_layout"),
            entries: &[gpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: gpu::ShaderStages::VERTEX,
                ty: gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(
                        std::mem::size_of::<ShadowUniforms>() as u64,
                    ),
                },
                count: None,
            }],
        });

        // One region PER CASCADE. The pass encodes all three cascades before
        // the queue submits, and `queue.write_buffer` executes at submit —
        // sharing one region meant every cascade rendered with the LAST
        // cascade's light_vp + models, killing shadows for everything that
        // sampled cascades 0/1 (i.e. all near-camera receivers: the player
        // and enemies never had shadows; distant trees kept theirs because
        // cascade 2's write happened to be the surviving one).
        let uniform_buffer = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("shadow_uniform_buf"),
            size: (SHADOW_UNIFORM_STRIDE * SHADOW_MAX_NODES * NUM_CASCADES as u32) as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let character = (character_tiles > 0).then(|| {
            crate::character_shadows::CharacterShadowGpu::new(
                device,
                &depth_texture,
                character_tiles,
                &uniform_layout,
                &static_depth_views,
            )
        });

        let uniform_bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("shadow_uniform_bg"),
            layout: &uniform_layout,
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                    buffer: &uniform_buffer,
                    offset: 0,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<ShadowUniforms>() as u64),
                }),
            }],
        });

        // Shadow depth-only pipeline
        let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("shadow_shader"),
            source: gpu::ShaderSource::Wgsl(SHADOW_SHADER.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("shadow_pipeline_layout"),
            bind_group_layouts: &[Some(&uniform_layout)],
            immediate_size: 0,
        });

        let pipeline = MeshPipelines::lazy(
            device,
            &gpu::RenderPipelineDescriptor {
                label: Some("shadow_pipeline"),
                layout: Some(&pipeline_layout),
                vertex: gpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_shadow"),
                    buffers: &[vertex_layout.clone()],
                    compilation_options: Default::default(),
                },
                fragment: None, // depth only
                primitive: gpu::PrimitiveState {
                    topology: gpu::PrimitiveTopology::TriangleList,
                    front_face: gpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(gpu::DepthStencilState {
                    format: gpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(gpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: gpu::DepthBiasState {
                        constant: 1,
                        slope_scale: 1.0,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        // Cutout (alpha-tested) shadow pipeline. Separate so the opaque path
        // above is untouched. Adds a group-1 texture/sampler/cutoff layout and
        // a fragment stage that discards below the alpha cutoff. Still depth-
        // only (no colour targets).
        let cutout_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("shadow_shader_cutout"),
            source: gpu::ShaderSource::Wgsl(SHADOW_SHADER_CUTOUT.into()),
        });
        let cutout_tex_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("shadow_cutout_tex_layout"),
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
            ],
        });
        let cutout_pl_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("shadow_cutout_pipeline_layout"),
            bind_group_layouts: &[Some(&uniform_layout), Some(&cutout_tex_layout)],
            immediate_size: 0,
        });
        let pipeline_cutout = MeshPipelines::lazy(
            device,
            &gpu::RenderPipelineDescriptor {
                label: Some("shadow_pipeline_cutout"),
                layout: Some(&cutout_pl_layout),
                vertex: gpu::VertexState {
                    module: &cutout_shader,
                    entry_point: Some("vs_shadow_cutout"),
                    buffers: &[vertex_layout.clone()],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &cutout_shader,
                    entry_point: Some("fs_shadow_cutout"),
                    targets: &[], // depth only
                    compilation_options: Default::default(),
                }),
                primitive: gpu::PrimitiveState {
                    topology: gpu::PrimitiveTopology::TriangleList,
                    front_face: gpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(gpu::DepthStencilState {
                    format: gpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(gpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: gpu::DepthBiasState {
                        constant: 1,
                        slope_scale: 1.0,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        );

        let [pipeline_skinned, pipeline_skinned_cutout] = skin_pipelines(
            device,
            vertex_layout,
            joint_layout,
            &uniform_layout,
            &cutout_tex_layout,
            false,
        );
        let virtual_map =
            crate::virtual_shadows::DirectionalVirtualShadowMap::new(device, &uniform_layout);
        let local_lights =
            crate::renderer::local_light_shadows::LocalLightShadows::new(device, &uniform_layout);

        Self {
            depth_texture,
            depth_views,
            depth_array_view,
            character,
            static_depth_textures,
            static_depth_views,
            restore_pipeline,
            restore_bind_groups,
            sampler,
            bind_group_layout,
            bind_group,
            pipeline,
            pipeline_cutout,
            pipeline_skinned,
            pipeline_skinned_cutout,
            cutout_tex_layout,
            bend: None,
            uniform_buffer,
            uniform_bind_group,
            uniform_layout,
            light_vps: [IDENTITY_MAT4; NUM_CASCADES],
            cascade_splits: [8.0, 25.0, 80.0],
            enabled: false,
            dirty: true,
            always_fresh: false,
            distance: 80.0,
            stagger: false,
            light_hold_degrees: DEFAULT_LIGHT_HOLD_DEGREES,
            stagger_period: 2,
            lod_from: NUM_CASCADES,
            lod_level: 1,
            sun_penumbra: 0.0,
            stagger_frame: 0,
            filter_4tap: cfg!(target_os = "android"),
            sun_floor: 0.03,
            rendered_light_vps: None,
            rendered_light_dir: None,
            rendered_scene_version: 0,
            portrait_range: 0.,
            pancake_hysteresis: [[0.0; 2]; NUM_CASCADES],
            rendered_cascade_sig: [0; NUM_CASCADES],
            had_dynamic: [false; NUM_CASCADES],
            live_cascade_generation: [0; NUM_CASCADES],
            static_cache_clear: [false; NUM_CASCADES],
            static_redraws: 0,
            live_layer_clear: [false; NUM_CASCADES],
            frame_nonce: 0,
            accepted_fit: [None; NUM_CASCADES],
            accepted_light_dir: None,
            virtual_map,
            local_lights,
            far: None,
            far_state: crate::far_shadow::FarShadowState::default(),
        }
    }

    /// Force the next shadow pass to re-render the depth textures.
    /// Called on `setShadowsEnabled(true)`, swap-chain resize, or any
    /// other event that invalidates the cached cascade contents.
    pub fn invalidate(&mut self) {
        self.dirty = true;
        self.rendered_light_vps = None;
        self.rendered_light_dir = None;
        self.rendered_cascade_sig = [0; NUM_CASCADES];
        self.had_dynamic = [false; NUM_CASCADES];
        self.static_cache_clear = [false; NUM_CASCADES];
        self.live_layer_clear = [false; NUM_CASCADES];
        self.accepted_fit = [None; NUM_CASCADES];
        self.virtual_map.invalidate();
    }

    /// Compute cascade view-projection matrices by splitting the camera
    /// frustum into NUM_CASCADES slices and fitting a tight ortho projection
    /// around each slice from the light's perspective.
    ///
    /// `light_dir` points from the surface toward the light (the same
    /// convention as the rest of the engine).
    pub fn compute_cascade_vps(
        &mut self,
        light_dir: [f32; 3],
        _camera_pos: [f32; 3],
        camera_view: [[f32; 4]; 4],
        camera_proj: [[f32; 4]; 4],
        near: f32,
        far: f32,
        scene_bounds: Option<([f32; 3], [f32; 3])>,
    ) {
        // The diagnostic "always fresh" mode must isolate the complete
        // shadow state, not just depth-texture reuse.  Recomputing an exact
        // fit here lets visual A/B captures distinguish accepted-fit history
        // from cached shadow contents without changing the default path.
        if self.always_fresh {
            self.accepted_fit = [None; NUM_CASCADES];
            self.pancake_hysteresis = [[0.0; 2]; NUM_CASCADES];
        }

        let len = (light_dir[0] * light_dir[0]
            + light_dir[1] * light_dir[1]
            + light_dir[2] * light_dir[2])
            .sqrt();
        let d = if len > 1e-6 {
            [light_dir[0] / len, light_dir[1] / len, light_dir[2] / len]
        } else {
            [0.0, 1.0, 0.0]
        };

        // Compute frustum split distances using practical split scheme
        // (Nvidia GPU Gems 3, Chapter 10): blend of logarithmic and
        // uniform split for stability.
        let lambda = 0.5f32; // blend factor (0 = uniform, 1 = logarithmic)
        let ratio = far / near;
        // With the far layer the last cascade is the fixed far map; the camera
        // cascades share the ordinary shadow distance between them.
        let camera_cascades = if self.far.is_some() {
            NUM_CASCADES - 1
        } else {
            NUM_CASCADES
        };
        let mut splits = [0.0f32; NUM_CASCADES + 1];
        splits[0] = near;
        for i in 1..camera_cascades {
            let p = i as f32 / camera_cascades as f32;
            let log_split = near * ratio.powf(p);
            let uniform_split = near + (far - near) * p;
            splits[i] = lambda * log_split + (1.0 - lambda) * uniform_split;
        }
        if self.portrait_range > near && camera_cascades > 1 {
            splits[1] = splits[1].min(self.portrait_range);
        }
        for split in splits.iter_mut().skip(camera_cascades) {
            *split = far;
        }

        // Store view-space Z split distances for shader cascade selection.
        // cascade_splits[i] = far edge of cascade i.
        for i in 0..NUM_CASCADES {
            self.cascade_splits[i] = splits[i + 1];
        }

        // A light-direction change invalidates every accepted fit (the
        // light-plane basis itself moves).
        if self.accepted_light_dir != Some(d) {
            self.accepted_fit = [None; NUM_CASCADES];
            self.accepted_light_dir = Some(d);
        }

        // Light-space basis vectors for texel snapping
        let up_hint = if d[1].abs() > 0.99 {
            [1.0f32, 0.0, 0.0]
        } else {
            [0.0f32, 1.0, 0.0]
        };
        let right = normalize3([
            up_hint[1] * d[2] - up_hint[2] * d[1],
            up_hint[2] * d[0] - up_hint[0] * d[2],
            up_hint[0] * d[1] - up_hint[1] * d[0],
        ]);
        let ortho_up = [
            d[1] * right[2] - d[2] * right[1],
            d[2] * right[0] - d[0] * right[2],
            d[0] * right[1] - d[1] * right[0],
        ];

        if let Some(far_layer) = self.far {
            let (vp, fit) = crate::far_shadow::far_vp(&far_layer, d, right, ortho_up, up_hint);
            self.light_vps[NUM_CASCADES - 1] = vp;
            self.cascade_splits[NUM_CASCADES - 1] = fit * crate::far_shadow::FAR_RECEIVER_OFFSET;
        }
        for c in 0..camera_cascades {
            let c_near = splits[c];
            let c_far = splits[c + 1];

            // Frustum-slice corners for [c_near, c_far], computed DIRECTLY in
            // view space from the camera FOV, then transformed to world by the
            // (affine, well-conditioned) view inverse.
            //
            // We deliberately do NOT invert the perspective projection here.
            // `mat4_perspective` used the OpenGL [-1,1] NDC-z convention then, so
            // unprojecting its NDC clip corners handed the near plane a NEGATIVE
            // homogeneous w — every corner then divided down onto the z=-1 plane
            // and the frustum bounding sphere collapsed to ~0.12 m. The cascade
            // ortho covered almost nothing, so terrain a few metres from the
            // camera projected outside the shadow frustum and self-shadowed:
            // the reported "moving dark patch" that scaled disproportionately
            // with the camera. Half-extents per unit view depth come straight
            // from the projection (no inversion, no convention hazard):
            //   tan(fovy/2)          = 1 / proj[1][1]
            //   tan(fovy/2) * aspect = 1 / proj[0][0]
            let world_corners =
                frustum_slice_world_corners(camera_view, camera_proj, c_near, c_far);

            // Bounding sphere of this cascade's frustum slice. Sphere
            // (not AABB) gives rotation-invariant extent so the ortho
            // volume doesn't resize as the camera rotates.
            let mut center = [0.0f32; 3];
            for i in 0..8 {
                center[0] += world_corners[i][0];
                center[1] += world_corners[i][1];
                center[2] += world_corners[i][2];
            }
            center[0] /= 8.0;
            center[1] /= 8.0;
            center[2] /= 8.0;
            let mut radius: f32 = 0.0;
            for i in 0..8 {
                let dx = world_corners[i][0] - center[0];
                let dy = world_corners[i][1] - center[1];
                let dz = world_corners[i][2] - center[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > radius {
                    radius = r2;
                }
            }
            radius = radius.sqrt();

            // Re-fit slack (cascades ≥ 1): if the required sphere and
            // pancake extents still fit inside the previously accepted
            // (slack-inflated) ortho volume, keep the previous VP
            // byte-identical. The per-cascade shadow cache compares VPs
            // exactly, so a kept VP means the cascade's cached depth
            // stays valid while the camera travels within the slack.
            // EN-045 — cascade 0 gets the slack too.
            //
            // It was excluded, and that quietly made the whole static-shadow cache a
            // title-screen feature. Cascade 0 is the NEAR cascade: it holds the
            // player and everything they are standing next to. Re-fitting it every
            // frame means its VP changes every frame the camera moves — which is all
            // of gameplay — so its cached depth was thrown away and every static
            // caster in it re-rendered, every frame. Measured: shadow_pass 0.12 ms on
            // the stationary title screen, 3.2 ms in a moving fight.
            //
            // The slack costs ~15% of near-field shadow resolution and buys a cache
            // that survives ~15 frames of walking instead of zero.
            {
                if let Some(acc) = self.accepted_fit[c] {
                    let ls_x = dot3(center, right);
                    let ls_y = dot3(center, ortho_up);
                    let fits_xy = (ls_x - acc.ls_x).abs() + radius <= acc.radius
                        && (ls_y - acc.ls_y).abs() + radius <= acc.radius;
                    // Required extents along the light axis, relative to
                    // the ACCEPTED center: the slice sphere plus the
                    // scene AABB corners (same needs the pancake fit
                    // below covers, measured against the old volume).
                    let rel = [
                        center[0] - acc.center[0],
                        center[1] - acc.center[1],
                        center[2] - acc.center[2],
                    ];
                    let along = dot3(rel, d);
                    let mut req_back = along + radius;
                    let mut req_far = radius - along;
                    if let Some((bmin, bmax)) = scene_bounds {
                        for i in 0..8 {
                            let p = [
                                if i & 1 == 0 { bmin[0] } else { bmax[0] },
                                if i & 2 == 0 { bmin[1] } else { bmax[1] },
                                if i & 4 == 0 { bmin[2] } else { bmax[2] },
                            ];
                            let a = dot3(
                                [
                                    p[0] - acc.center[0],
                                    p[1] - acc.center[1],
                                    p[2] - acc.center[2],
                                ],
                                d,
                            );
                            if a > req_back {
                                req_back = a;
                            }
                            if -a > req_far {
                                req_far = -a;
                            }
                        }
                    }
                    if fits_xy && req_back <= acc.back && req_far <= acc.far {
                        // Keep light_vps[c] from the accepted fit.
                        continue;
                    }
                }
            }
            let radius = radius * REFIT_SLACK;
            // Quantize radius so subpixel camera movement can't shift
            // the texel grid.
            let radius = (radius * 16.0).ceil() / 16.0;

            // Texel snap: quantize the ortho center to texel boundaries
            // in light space so camera translation doesn't crawl edges.
            let texel_world = (2.0 * radius) / cascade_map_size() as f32;
            let ls_x = dot3(center, right);
            let ls_y = dot3(center, ortho_up);
            let snapped_x = (ls_x / texel_world).floor() * texel_world;
            let snapped_y = (ls_y / texel_world).floor() * texel_world;
            let dx_snap = snapped_x - ls_x;
            let dy_snap = snapped_y - ls_y;
            let snapped_center = [
                center[0] + dx_snap * right[0] + dy_snap * ortho_up[0],
                center[1] + dx_snap * right[1] + dy_snap * ortho_up[1],
                center[2] + dx_snap * right[2] + dy_snap * ortho_up[2],
            ];

            // Extend Z-range using the scene AABB so casters behind the
            // visible slice (from the light's view) still project shadows
            // into it. This is "pancaking" — cascade XY is tight to the
            // frustum sphere, but Z reaches back to the full scene.
            let mut pancake_back: f32 = radius; // +d distance (toward light)
            let mut pancake_far: f32 = radius; // -d distance (away from light)
            if let Some((bmin, bmax)) = scene_bounds {
                let corners = [
                    [bmin[0], bmin[1], bmin[2]],
                    [bmax[0], bmin[1], bmin[2]],
                    [bmin[0], bmax[1], bmin[2]],
                    [bmax[0], bmax[1], bmin[2]],
                    [bmin[0], bmin[1], bmax[2]],
                    [bmax[0], bmin[1], bmax[2]],
                    [bmin[0], bmax[1], bmax[2]],
                    [bmax[0], bmax[1], bmax[2]],
                ];
                for p in corners.iter() {
                    let rel = [
                        p[0] - snapped_center[0],
                        p[1] - snapped_center[1],
                        p[2] - snapped_center[2],
                    ];
                    let along_d = dot3(rel, d);
                    if along_d > pancake_back {
                        pancake_back = along_d;
                    }
                    if -along_d > pancake_far {
                        pancake_far = -along_d;
                    }
                }
            }
            // Quantize Z range so scene-bounds drift doesn't shift depths.
            // Flicker fix: animated casters (idle anims, wind-swayed
            // proxies) drift the raw pancake need by centimetres-to-
            // decimetres every cycle, and every resulting VP change
            // re-rolls the acne pattern on grazing receivers — visible
            // as periodic banding bursts. Quantize UP to whole 2 m steps
            // and only shrink after a full 2-step (4 m) drop, so the
            // fitted VP is byte-stable against anything short of a
            // structural scene change. The cost is a few metres of extra
            // ortho depth range on a Depth32Float target — irrelevant —
            // and coverage stays correct: the accepted extent is never
            // below the raw need.
            const PANCAKE_STEP: f32 = 2.0;
            let quantize = |v: f32| (v / PANCAKE_STEP).ceil() * PANCAKE_STEP;
            let prev = self.pancake_hysteresis[c];
            let pancake_back =
                if pancake_back > prev[0] || pancake_back < prev[0] - 2.0 * PANCAKE_STEP {
                    quantize(pancake_back)
                } else {
                    prev[0]
                };
            let pancake_far = if pancake_far > prev[1] || pancake_far < prev[1] - 2.0 * PANCAKE_STEP
            {
                quantize(pancake_far)
            } else {
                prev[1]
            };
            self.pancake_hysteresis[c] = [pancake_back, pancake_far];

            // Place light eye at the far-back edge of the Z range so
            // ortho near=0 exactly touches the top of the pancake volume.
            let eye_offset = pancake_back;
            let light_pos = [
                snapped_center[0] + d[0] * eye_offset,
                snapped_center[1] + d[1] * eye_offset,
                snapped_center[2] + d[2] * eye_offset,
            ];

            let snapped_view = crate::renderer::mat4_look_at(light_pos, snapped_center, up_hint);
            let light_proj = crate::renderer::mat4_ortho(
                -radius,
                radius,
                -radius,
                radius,
                0.0,
                eye_offset + pancake_far,
            );

            self.light_vps[c] = crate::renderer::mat4_multiply(light_proj, snapped_view);

            // Record the accepted fit so subsequent frames can keep this VP while
            // their requirements stay inside it. EN-045 — cascade 0 included now;
            // excluding it was what made the static-shadow cache a title-screen
            // feature, because cascade 0's VP changed on every frame the camera moved.
            {
                self.accepted_fit[c] = Some(AcceptedFit {
                    ls_x: dot3(snapped_center, right),
                    ls_y: dot3(snapped_center, ortho_up),
                    center: snapped_center,
                    radius,
                    back: pancake_back,
                    far: pancake_far,
                });
            }
        }
    }

    /// Enable shadow mapping.
    pub fn enable(&mut self) {
        if !self.enabled {
            self.invalidate();
        }
        self.enabled = true;
    }

    /// Disable shadow mapping.
    pub fn disable(&mut self) {
        self.enabled = false;
    }
}

#[cfg(test)]
mod shader_tests {
    use super::{SHADOW_MAX_DYNAMIC, SHADOW_MAX_NODES, SHADOW_SHADER_CUTOUT};
    use crate::gpu;

    #[test]
    fn shadow_uniform_arena_retains_bistro_class_static_caster_counts() {
        // Measured from the complete Bistro reference's far cascade. Keep this
        // as a hard regression guard: dropping a caster here does not fail a
        // draw; it silently makes shadows appear or disappear with culling.
        const BISTRO_REFERENCE_STATIC_CASTERS: u32 = 1_175;
        assert!(
            SHADOW_MAX_NODES - SHADOW_MAX_DYNAMIC >= BISTRO_REFERENCE_STATIC_CASTERS,
            "static shadow arena would truncate the complete Bistro reference",
        );
    }

    #[test]
    fn coverage_preserving_cutout_shadow_shader_parses() {
        gpu::naga::front::wgsl::parse_str(SHADOW_SHADER_CUTOUT)
            .unwrap_or_else(|error| panic!("cutout shadow WGSL failed to parse: {error:?}"));
    }

    #[test]
    fn cutout_shadow_coverage_phase_follows_authored_texture_coordinates() {
        assert!(SHADOW_SHADER_CUTOUT.contains("let phase_lod = max(floor(lod), 1.0);"));
        assert!(SHADOW_SHADER_CUTOUT.contains("wrapped_uv * mip_dimensions"));
        assert!(!SHADOW_SHADER_CUTOUT.contains("mask_coverage_threshold(in.pos.xy"));
    }
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// World-space corners of the camera-frustum slice between view depths
/// `near` and `far`: four at `near`, then four at `far`.
///
/// `mat4_invert` returns its result transposed relative to `mat4_mul_vec4`
/// (see `mat4_transpose`). Used as it comes, the view inverse turns the
/// corners by the view rotation instead of its inverse and drops the camera
/// position, so the cascades were fitted round the world origin, mirrored.
/// Shadows then lined up only for a camera near the origin that looked along
/// a world axis, and vanished everywhere else.
pub(crate) fn frustum_slice_world_corners(
    camera_view: [[f32; 4]; 4],
    camera_proj: [[f32; 4]; 4],
    near: f32,
    far: f32,
) -> [[f32; 3]; 8] {
    let inv_view = crate::renderer::mat4_transpose(crate::renderer::mat4_invert(camera_view));
    // Perspective: half-extents per unit of view depth. Orthographic (w = 1 for every point:
    // proj[3][3] is 1): the view is a box, its half-extents the same at every depth (issue 544:
    // taken as per-unit-depth ones, the slice was a sliver near the camera's axis and the sun
    // cast no shadow anywhere in an orthographic view).
    let orthographic = camera_proj[3][3].abs() > 0.5;
    let half_w_per_d = 1.0 / camera_proj[0][0];
    let half_h_per_d = 1.0 / camera_proj[1][1];
    // (an off-centre orthographic box: its centre, in view units)
    let (ox, oy) = if orthographic {
        (
            -camera_proj[3][0] * half_w_per_d,
            -camera_proj[3][1] * half_h_per_d,
        )
    } else {
        (0.0, 0.0)
    };
    let mut world_corners = [[0.0f32; 3]; 8];
    let mut ci = 0usize;
    for &d in [near, far].iter() {
        let (hw, hh) = if orthographic {
            (half_w_per_d, half_h_per_d)
        } else {
            (d * half_w_per_d, d * half_h_per_d)
        };
        for &(sx, sy) in [(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].iter() {
            // View space looks down -Z, so this slice sits at z = -d.
            let vp = [ox + sx * hw, oy + sy * hh, -d, 1.0];
            let wc = crate::renderer::mat4_mul_vec4(&inv_view, &vp);
            world_corners[ci] = [wc[0], wc[1], wc[2]];
            ci += 1;
        }
    }
    world_corners
}

#[cfg(test)]
mod frustum_slice_tests {
    use super::frustum_slice_world_corners;

    /// An orthographic camera's slice is a box: as wide at its far end as at its near one, and as
    /// wide as the view (issue 544: it was a sliver near the camera's axis).
    #[test]
    fn an_orthographic_slice_is_the_view_box() {
        let eye = [0.0f32, 5.0, 10.0];
        let view = crate::renderer::mat4_look_at(eye, [0.0, 5.0, 0.0], [0.0, 1.0, 0.0]);
        // 8 m wide, 4.5 m high, centred
        let proj = crate::renderer::mat4_ortho(-4.0, 4.0, -2.25, 2.25, 0.1, 100.0);
        let corners = frustum_slice_world_corners(view, proj, 0.5, 30.0);
        for (i, c) in corners.iter().enumerate() {
            assert!(
                (c[0].abs() - 4.0).abs() < 1e-4,
                "corner {i}: x {} (half-width 4 wanted)",
                c[0]
            );
            assert!(
                (c[1] - 5.0).abs() - 2.25 < 1e-4 && (c[1] - 5.0).abs() > 2.25 - 1e-4,
                "corner {i}: y {}",
                c[1]
            );
        }
        // and an off-centre box keeps its centre
        let proj = crate::renderer::mat4_ortho(1.0, 5.0, -1.0, 1.0, 0.1, 100.0);
        let corners = frustum_slice_world_corners(view, proj, 0.5, 30.0);
        let mean_x = corners.iter().map(|c| c[0]).sum::<f32>() / 8.0;
        assert!(
            (mean_x - 3.0).abs() < 1e-4,
            "an off-centre box's centre is {mean_x}, 3 wanted"
        );
    }

    #[test]
    fn slice_corners_follow_the_camera_position_and_heading() {
        // A camera far from the origin, looking along +X and a little down.
        let eye = [1000.0f32, 2.0, 2000.0];
        let target = [1010.0f32, 1.0, 2003.0];
        let view = crate::renderer::mat4_look_at(eye, target, [0.0, 1.0, 0.0]);
        let proj = crate::renderer::mat4_perspective(50f32.to_radians(), 16.0 / 9.0, 0.5, 4000.0);
        let (near, far) = (0.5f32, 30.0f32);
        let corners = frustum_slice_world_corners(view, proj, near, far);

        let mut fwd = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
        let len = (fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]).sqrt();
        for axis in fwd.iter_mut() {
            *axis /= len;
        }
        // Every corner lies at its slice depth along the view direction.
        for (i, corner) in corners.iter().enumerate() {
            let rel = [corner[0] - eye[0], corner[1] - eye[1], corner[2] - eye[2]];
            let depth = rel[0] * fwd[0] + rel[1] * fwd[1] + rel[2] * fwd[2];
            let expected = if i < 4 { near } else { far };
            assert!(
                (depth - expected).abs() < 0.02,
                "corner {i} is at depth {depth}, expected {expected}"
            );
        }
        // The far face is centred on the view axis, 30 m ahead of the camera.
        for axis in 0..3 {
            let centre = corners[4..].iter().map(|c| c[axis]).sum::<f32>() / 4.0;
            let expected = eye[axis] + fwd[axis] * far;
            assert!(
                (centre - expected).abs() < 0.05,
                "far face centre axis {axis} is {centre}, expected {expected}"
            );
        }
    }
}

pub(crate) fn skin_pipelines(
    device: &gpu::Device,
    vertex_layout: gpu::VertexBufferLayout<'static>,
    joint_layout: &gpu::BindGroupLayout,
    uniform_layout: &gpu::BindGroupLayout,
    cutout_tex_layout: &gpu::BindGroupLayout,
    enabled: bool,
) -> [LazyRenderPipeline; 2] {
    // Skinned (animated-character) shadow pipeline. Group 0 = the shared
    // shadow uniforms (light_vp + model, dynamic offset); group 1 = the
    // joint-matrix buffer. Depth-only, same bias as the opaque path.
    let skinned = |mask: bool| {
        let skinned_shader = cor_pipeline::shader(
            device,
            enabled.then_some(cor_pipeline::Vertex::Shadow(mask)),
            gpu::ShaderModuleDescriptor {
                label: Some("shadow_shader_skinned"),
                source: gpu::ShaderSource::Wgsl(if mask {
                    skinned_cutout_shader().into()
                } else {
                    SHADOW_SHADER_SKINNED.into()
                }),
            },
        );
        let groups = [
            Some(uniform_layout),
            Some(joint_layout),
            Some(cutout_tex_layout),
        ];
        let skinned_pl_layout = cor_pipeline::layout(
            device,
            &gpu::PipelineLayoutDescriptor {
                label: Some("shadow_skinned_pipeline_layout"),
                bind_group_layouts: &groups[..if mask { 3 } else { 2 }],
                immediate_size: 0,
            },
        );
        LazyRenderPipeline::skinnable(
            device,
            &skinned_shader,
            &skinned_pl_layout,
            &gpu::RenderPipelineDescriptor {
                label: Some(if mask {
                    "shadow_pipeline_skinned_cutout"
                } else {
                    "shadow_pipeline_skinned"
                }),
                layout: Some(&skinned_pl_layout),
                vertex: gpu::VertexState {
                    module: &skinned_shader,
                    entry_point: Some("vs_shadow_skinned"),
                    buffers: &[vertex_layout.clone()],
                    compilation_options: Default::default(),
                },
                fragment: mask.then_some(gpu::FragmentState {
                    module: &skinned_shader,
                    entry_point: Some("fs_shadow_cutout"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                primitive: gpu::PrimitiveState {
                    topology: gpu::PrimitiveTopology::TriangleList,
                    front_face: gpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(gpu::DepthStencilState {
                    format: gpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(gpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: gpu::DepthBiasState {
                        constant: 1,
                        slope_scale: 1.0,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        )
    };
    let pipeline_skinned = skinned(false);
    let pipeline_skinned_cutout = skinned(true);
    [pipeline_skinned, pipeline_skinned_cutout]
}
