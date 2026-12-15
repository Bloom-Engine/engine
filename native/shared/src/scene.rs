//! Retained scene graph for Bloom Engine.
//!
//! Unlike immediate-mode drawing, the scene graph holds persistent meshes.
//! Systems update geometry and transforms; the renderer draws visible nodes automatically.

use crate::gpu;
use crate::gpu::util::DeviceExt;
use crate::handles::HandleRegistry;
use crate::models::{
    MaterialAlphaMode, MaterialLayeredPbr, MaterialTextureAffineTransform, MaterialTransmission,
    MeshData, StandardMaterialTextureSlot,
};
use crate::renderer::{
    gpu_driven::{self, GeometrySlice, GpuDrawRecord},
    material_indirection::MaterialId,
    ImportedIridescenceDrawRef, ImportedRefractiveDrawRef, ImportedTransparentDrawRef, MeshDrawRef,
    Uniforms3D, Vertex3D, VertexLayout,
};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

// ============================================================
// PBR Material
// ============================================================

#[derive(Clone, Debug)]
pub struct PbrMaterial {
    pub color: [f32; 3],
    pub roughness: f32,
    pub metalness: f32,
    pub opacity: f32,
    pub emissive: [f32; 3],
    pub double_sided: bool,
    pub alpha_mode: MaterialAlphaMode,
    pub transmission: MaterialTransmission,
    pub layered_pbr: MaterialLayeredPbr,
    /// glTF MASK alpha cutoff. 0.0 = OPAQUE. Non-zero routes the node
    /// through the scene shader's alpha-cutout path (discard below the
    /// cutoff, two-sided foliage shading, wind sway).
    pub alpha_cutoff: f32,
    /// Lower base-color mips store MASK survival coverage rather than raw
    /// opacity. The shader uses this only during minification.
    pub alpha_coverage_mips: bool,
    pub texture_idx: u32,
    /// Normal-map texture. 0 means "no normal map" — scene shader falls
    /// back to the geometric normal. Stored as a texture index rather
    /// than bind group so the renderer can build per-material bind
    /// groups lazily without SceneGraph holding GPU references.
    pub normal_texture_idx: u32,
    pub metallic_roughness_texture_idx: u32,
    /// Some means the texture in `metallic_roughness_texture_idx` uses the
    /// KHR specular-glossiness RGBA encoding rather than glTF metal-rough GB.
    pub specular_glossiness_factor: Option<[f32; 4]>,
    pub emissive_texture_idx: u32,
    pub occlusion_texture_idx: u32,
    /// Independent affine UV transforms for base-color, normal,
    /// metallic-roughness, emissive, and occlusion textures, in that order.
    pub texture_transforms: [MaterialTextureAffineTransform; StandardMaterialTextureSlot::COUNT],
    /// Tangent-space normal intensity, matching Three.js `normalScale`.
    pub normal_scale: [f32; 2],
    /// Strength mixed onto the sampled occlusion channel.
    pub occlusion_strength: f32,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0],
            roughness: 0.8,
            metalness: 0.0,
            opacity: 1.0,
            emissive: [0.0, 0.0, 0.0],
            double_sided: false,
            alpha_mode: MaterialAlphaMode::Opaque,
            transmission: MaterialTransmission::default(),
            layered_pbr: MaterialLayeredPbr::default(),
            alpha_cutoff: 0.0,
            alpha_coverage_mips: false,
            texture_idx: 0,
            normal_texture_idx: 0,
            metallic_roughness_texture_idx: 0,
            specular_glossiness_factor: None,
            emissive_texture_idx: 0,
            occlusion_texture_idx: 0,
            texture_transforms: [MaterialTextureAffineTransform::default();
                StandardMaterialTextureSlot::COUNT],
            normal_scale: [1.0, 1.0],
            occlusion_strength: 1.0,
        }
    }
}

impl PbrMaterial {
    /// Whether the material shows one of the texture slots in `slots`.
    pub(crate) fn shows_any_texture(&self, slots: &[u32]) -> bool {
        [
            self.texture_idx,
            self.normal_texture_idx,
            self.metallic_roughness_texture_idx,
            self.emissive_texture_idx,
            self.occlusion_texture_idx,
        ]
        .iter()
        .any(|slot| *slot != 0 && slots.contains(slot))
    }

    /// True only when the dielectric transmission lobe retains non-zero
    /// energy after metallic suppression. Camera refraction still keeps an
    /// authored all-metal material in its established material bucket, but GI
    /// must treat it as opaque so an opaque-only continuation cannot skip it.
    pub(crate) fn has_gi_transmission(&self) -> bool {
        if !self.transmission.is_active() {
            return false;
        }
        let dielectric_weight = 1.0 - self.metalness.clamp(0.0, 1.0);
        dielectric_weight.is_finite() && dielectric_weight > 0.0
    }
}

// ============================================================
// Scene Node Uniforms (matches Uniforms3D in renderer)
// ============================================================

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct NodeUniforms {
    mvp: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    prev_mvp: [[f32; 4]; 4],
    model_tint: [f32; 4],
    /// Mirrors Uniforms3D.misc (joint offset + skinned flag for cached
    /// skinned model draws). Scene nodes are never skinned — always zero
    /// here — but the field must exist so the buffer binding satisfies
    /// the scene shader's grown struct size.
    misc: [f32; 4],
}

// ============================================================
// Scene Node
// ============================================================

/// Which virtual model placement a scene node submits: the model's handle
/// and the source glTF mesh the instance is filtered to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualNodeLink {
    pub model_handle_bits: u64,
    pub source_mesh_index: u32,
}

pub struct SceneNode {
    // Geometry (CPU-side, updated by systems)
    pub vertices: Vec<Vertex3D>,
    pub(crate) secondary_tex_coords: Option<Vec<[f32; 2]>>,
    pub indices: Vec<u32>,
    /// Immutable imported primitive shared by every glTF placement. Owned /
    /// procedural nodes leave this empty and continue using the Vec fields.
    shared_model_mesh: Option<Arc<MeshData>>,
    // Material
    pub material: PbrMaterial,
    // Transform
    pub transform: [[f32; 4]; 4],
    /// Authored primitive-local → model transform. Public node transforms are
    /// composed on top, preserving attach-then-move simplicity without baking
    /// or duplicating imported vertices.
    source_transform: [[f32; 4]; 4],
    /// Previous frame's world transform — used to compute per-mesh
    /// screen-space velocity for motion blur and TAA reprojection.
    pub prev_transform: [[f32; 4]; 4],
    // Flags
    pub visible: bool,
    pub cast_shadow: bool,
    /// Casts into local lights' shadow cubes too (only with `cast_shadow`).
    pub local_cast_shadow: bool,
    pub receive_shadow: bool,
    /// Raster layer. Layer 0 is the ordinary world scene. Non-zero layers are
    /// compatibility-rendered after the world into the HDR targets with an
    /// independent depth buffer. They are intended for first-person
    /// viewmodels and other camera-space 3D overlays, and are deliberately
    /// excluded from world GI/GPU-driven submission.
    pub render_layer: u32,
    /// GI-proxy flag: the node feeds every global-illumination input
    /// (BLAS/TLAS, mesh cards, SDF clipmap, world triangles) but is
    /// skipped by the raster consumers — main scene render, planar
    /// reflections, and the sun-shadow pass. Games whose world renders
    /// through the material system (no scene nodes) register invisible
    /// duplicates of their big static geometry with this flag so SSGI
    /// picks up off-screen bounce from walls/terrain the screen-space
    /// trace can't see. Keep `visible = true` on such nodes — the GI
    /// feeds all filter on `visible`.
    pub gi_only: bool,
    /// A `gi_only` node that also casts sun shadows. Set for the stand-in
    /// mesh of a virtual-geometry model, whose camera pixels come from the
    /// virtual path while shadows and GI still need ordinary triangles.
    pub shadow_proxy: bool,
    /// Present on the one node of a virtual model placement that submits
    /// that placement's virtual instance each frame.
    pub virtual_link: Option<VirtualNodeLink>,
    pub parent: f64,
    // Editor user data — an arbitrary i64 attached to the node. The editor
    // uses this to store the entity id directly on the scene node so picking
    // can return the entity id without a handle → id map lookup (Q7).
    pub user_data: i64,
    // Cached world-space AABB, recomputed when geometry changes (Q5).
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    /// World-space AABB cached each frame by `prepare()` — the result of
    /// transforming the local `bounds_min`/`bounds_max` box by the node
    /// transform. Consumed by the shadow pass for per-cascade frustum
    /// culling so it doesn't repeat the 8-corner transform. Sentinel
    /// `world_bounds_min[0] > world_bounds_max[0]` means "not yet valid"
    /// (node never passed through `prepare()`, or local bounds empty).
    pub world_bounds_min: [f32; 3],
    pub world_bounds_max: [f32; 3],
    // GPU resources (lazily created)
    pub gpu_vb: Option<gpu::Buffer>,
    /// The format `gpu_vb` holds (64 bytes unless a vertex is skinned).
    pub(crate) gpu_vb_layout: VertexLayout,
    pub(crate) gpu_secondary_uv_vb: Option<gpu::Buffer>,
    pub gpu_ib: Option<gpu::Buffer>,
    /// Deduplicated geometry used only by the GPU-driven main/depth path.
    /// Compatibility consumers retain `gpu_vb`/`gpu_ib`, so shadows,
    /// reflections, GI, LODs and ray tracing remain byte-for-byte unchanged.
    pub(crate) gpu_geometry: Option<GeometrySlice>,
    gpu_geometry_key: Option<SceneGeometryKey>,
    /// The arena had no room for this geometry (device buffer limit). The
    /// node stays on the compatibility path and is not offered again until
    /// its geometry changes, so a full arena costs no hashing per frame.
    gpu_geometry_refused: bool,
    /// Shared compatibility resources (VB/IB, BLAS, local SDF). Separate from
    /// the GPU-driven arena key because fallback passes need these on every
    /// backend, including adapters where GPU-driven submission is disabled.
    gpu_resource_key: Option<SceneGeometryKey>,
    /// Stable global material-table entry used by GPU-driven draws.
    pub(crate) gpu_material_id: MaterialId,
    gpu_material_key: Option<SceneMaterialKey>,
    pub gpu_index_count: u32,
    /// Vertex count, cached at VB upload so the ray-tracing BLAS build
    /// can reference it without re-reading the full `vertices` Vec.
    pub gpu_vertex_count: u32,
    /// Ticket 007b — bottom-level acceleration structure built at the
    /// same geo_dirty flush that creates `gpu_vb`/`gpu_ib`. `None` on
    /// non-RT adapters or until the first upload. Build is scheduled
    /// by `prepare()`, committed to the GPU by the renderer's main
    /// encoder in `build_acceleration_structures`.
    pub blas: Option<gpu::Blas>,
    /// True only after the BLAS has been encoded in a submitted build batch.
    /// Large imports create handles eagerly but amortize builds so raster
    /// output starts without one unbounded acceleration-structure job.
    pub(crate) blas_ready: bool,
    /// Ticket 013 — first of 6 consecutive card-atlas slots assigned
    /// at BLAS creation. Slots are laid out per axis:
    ///   first_slot + 0 → +X, +1 → -X, +2 → +Y,
    ///   +3 → -Y,       +4 → +Z, +5 → -Z.
    /// `None` until the capture pass has allocated the run.
    pub card_first_slot: Option<u32>,
    /// Ticket 013 V3 — when true, the mesh is re-queued into
    /// `pending_card_captures` every frame so the card atlas stays
    /// in sync with animated geometry. Off by default — static meshes
    /// pay the capture cost once and never again.
    pub card_dynamic: bool,
    /// Ticket 014 — per-mesh unsigned distance field baked by a
    /// compute pass at geo-upload time. 3D R16Float texture, fixed
    /// resolution (`MESH_SDF_RES`³). Used later by the SW probe
    /// trace for sphere-marching when the adapter lacks HW RT.
    /// `None` on non-RT-capable adapters or until the bake lands.
    pub mesh_sdf: Option<gpu::Texture>,
    pub mesh_sdf_view: Option<gpu::TextureView>,
    /// Content hash of (positions, indices) computed at upload time.
    /// Set whenever `mesh_sdf` exists; the renderer reads it back when
    /// flushing cache writes after a fresh bake. `None` until the
    /// first geo upload — and on non-RT-capable adapters that never
    /// allocate a per-mesh SDF.
    pub mesh_hash: Option<crate::sdf_cache::MeshHash>,
    /// Flat mesh-average world-space normal, cached on BLAS build so
    /// the per-instance GI data buffer can be populated without
    /// re-reading the vertex array. Rough heuristic — for walls and
    /// floors this tracks the surface closely; for radially-symmetric
    /// meshes (columns) it averages to near-zero and the trace falls
    /// back to a fixed up-vector. Phase-2 Mesh Cards (ticket 013)
    /// upgrades this to textured per-hit normals.
    pub flat_normal_ws: [f32; 3],
    /// Mean world-space albedo cached alongside `flat_normal_ws`.
    /// For the hit-lighting-lite path in 007b HW trace.
    pub flat_albedo: [f32; 3],
    /// Index into the scene-graph's shared node-uniform pool. `None`
    /// until this node's first `prepare()` assigns a slot. Cleared when
    /// the pool reallocates so the next prepare re-assigns + rebuilds
    /// `gpu_uniform_bg`.
    uniform_slot: Option<u32>,
    gpu_uniform_bg: Option<gpu::BindGroup>,
    /// Transient: set by `prepare()` based on the camera frustum, read
    /// by `render()` to skip off-screen nodes. Shadow pass ignores this
    /// flag — off-screen geometry can still cast shadows into view.
    in_view_frustum: bool,
    /// Hidden behind other geometry per the Hi-Z occlusion grid (one
    /// frame of latency, conservative). Only gates the main camera
    /// pass — shadows/picking/TLAS never read it.
    occluded: bool,
    /// Material bind group for the scene pipeline — holds base color,
    /// normal, metallic-roughness and emissive texture views in one
    /// group. Rebuilt whenever one of the material texture indices
    /// changes (tracked via `mat_dirty`).
    pub gpu_material_bg: Option<gpu::BindGroup>,
    pub gpu_material_uniform_buf: Option<gpu::Buffer>,
    pub(crate) gpu_refractive_material_bg: Option<gpu::BindGroup>,
    gpu_refractive_uniform_buf: Option<gpu::Buffer>,
    gpu_refractive_layered_uniform_buf: Option<gpu::Buffer>,
    pub(crate) gpu_refractive_layered: bool,
    pub(crate) gpu_refractive_uses_uv1: bool,
    pub(crate) gpu_layered_material_bg: Option<gpu::BindGroup>,
    gpu_layered_uniform_buf: Option<gpu::Buffer>,
    pub(crate) gpu_layered_uses_uv1: bool,
    /// Alpha-tested shadow-caster bind group for MASK materials (base
    /// colour + sampler + cutoff). None for opaque casters. Built with
    /// the material bind group; consumed by the shadow pass's cutout
    /// pipeline so scene-node foliage casts dappled, not solid, shadows.
    pub gpu_shadow_cutout_bg: Option<gpu::BindGroup>,
    pub mat_dirty: bool,
    geo_dirty: bool,
    /// Reduced-detail geometry variants, ordered coarser and coarser
    /// (descending max_coverage). Selected per frame in prepare() by
    /// projected screen coverage; the base geometry above is "LOD 0".
    /// The camera passes and the sun's shadow casters use the active level
    /// (a distant tree cast its full close-up mesh into every cascade);
    /// picking, BLAS and SDF always use the base geometry.
    pub lods: Vec<LodLevel>,
    /// Active LOD this frame: -1 = base geometry, otherwise an index
    /// into `lods`. Driven by prepare(); render() binds accordingly.
    active_lod: i32,
    /// Hidden, but prepared as if it were visible: its vertex and index
    /// buffers, uniform slot and material bind groups are made, so that the
    /// frame it is shown costs nothing. Set by the world streamer for the
    /// nodes of a tile that is coming in; nothing draws a warm node.
    pub(crate) warm: bool,
    /// Frames hidden and not warm in a row, and whether the node gave its
    /// geometry back and has not had its BLAS since (`residency.rs`).
    hidden_frames: u32,
    reshown: bool,
    /// Out of the ray scene: no GI cards, no BLAS, no TLAS instance. Set by
    /// the world streamer for a tile's far stand-in, which lies beyond what
    /// traced light reaches and would otherwise cost card texels and ray
    /// scene entries for every tile of the world.
    pub(crate) no_ray_scene: bool,
    /// A static node drawn in a batch (`SceneGraph::set_static_batch`): it
    /// shares its material bind group with every batched node of the same
    /// material and its uniform slot with every batched node of the same
    /// transform and tint, and the camera passes draw the batched nodes
    /// sorted by material, so that a run of them costs one bind and then a
    /// vertex buffer and a draw each. Set by the world streamer for the
    /// nodes of its tiles (hundreds of pieces of a few dozen materials).
    pub(crate) batched: bool,
    /// The uniform slot is a shared one (`SceneGraph::batch_uniforms`).
    uniform_shared: bool,
    batch_uniform_key: Option<BatchUniformKey>,
    /// Where the node's material comes in the batch order.
    batch_order: u32,
    /// A cross-fade with another level of detail of the same thing
    /// (`SceneGraph::set_dissolve`, the shader's `dissolved`): 0 solid.
    pub(crate) dissolve: f32,
    /// Occlusion of the node's indirect light (`SceneGraph::set_indirect_occlusion`):
    /// 1 none. For an opaque node it goes out as the tint's alpha, which the
    /// scene shader (with set_vertex_occlusion on) multiplies into the vertex
    /// alpha it reads as occlusion: a jar inside a dark room takes that room's
    /// indirect light, not the open sky's. Per node, so per placed instance.
    pub(crate) indirect_occlusion: f32,
}

/// What the frame's scene prepare was made of, for the profiler's hitch line
/// (`BLOOM_HITCH_MS`): meshes given GPU buffers, their bytes, the
/// microseconds that took, and the microseconds of the node pass and of the
/// material pass. Zeroed when read.
pub static PREPARE_DETAIL: [std::sync::atomic::AtomicU64; 5] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// What batched nodes share a uniform slot by: world transform, tint and
/// dissolve.
type BatchUniformKey = ([u32; 16], [u32; 5]);

/// The material bind groups batched nodes of one material share.
struct BatchMaterial {
    bind_group: gpu::BindGroup,
    uniform: gpu::Buffer,
    shadow_cutout: Option<gpu::BindGroup>,
    order: u32,
}

/// One reduced-detail variant for a SceneNode.
pub struct LodLevel {
    /// A model primitive shared with other nodes. When set, the Vec fields
    /// stay empty and the GPU buffers come from the scene's shared-mesh cache.
    shared: Option<Arc<MeshData>>,
    pub vertices: Vec<Vertex3D>,
    secondary_tex_coords: Option<Vec<[f32; 2]>>,
    pub indices: Vec<u32>,
    /// Use this level when the node's projected screen coverage (longest
    /// NDC extent of its world AABB, 0..1) drops below this value.
    pub max_coverage: f32,
    gpu_vb: Option<gpu::Buffer>,
    gpu_vb_layout: VertexLayout,
    gpu_secondary_uv_vb: Option<gpu::Buffer>,
    gpu_ib: Option<gpu::Buffer>,
    gpu_index_count: u32,
    /// This level's slice of the shared static-geometry arena, so a node on a
    /// reduced level stays on the GPU-driven path and in the batched shadow
    /// casters (deduplicated by geometry key, like the base geometry).
    gpu_geometry: Option<GeometrySlice>,
    gpu_geometry_key: Option<SceneGeometryKey>,
    gpu_geometry_refused: bool,
    dirty: bool,
}

impl SceneNode {
    /// The model mesh attached to the node, if any. Unit tests only.
    #[cfg(test)]
    pub(crate) fn shared_model_mesh_for_test(&self) -> Option<&Arc<MeshData>> {
        self.shared_model_mesh.as_ref()
    }

    /// The level of detail drawn this frame: -1 for the base geometry, else an index into `lods`.
    pub fn active_lod(&self) -> i32 {
        self.active_lod
    }
    /// The active level's own GPU geometry (vertex buffer, index buffer, index count, vertex
    /// format), or None when the base geometry is drawn or the level is not uploaded.
    pub fn active_lod_geometry(&self) -> Option<(&gpu::Buffer, &gpu::Buffer, u32, VertexLayout)> {
        if self.active_lod < 0 {
            return None;
        }
        let lod = self.lods.get(self.active_lod as usize)?;
        Some((
            lod.gpu_vb.as_ref()?,
            lod.gpu_ib.as_ref()?,
            lod.gpu_index_count,
            lod.gpu_vb_layout,
        ))
    }
    /// The level `level` (or the coarsest the node has, if it has fewer): its index into
    /// the levels, its GPU geometry as `active_lod_geometry` gives it, and its arena slice.
    /// None for a node with no levels or a level not uploaded (shadow level of detail).
    pub(crate) fn lod_geometry_at(
        &self,
        level: usize,
    ) -> Option<(
        i32,
        &gpu::Buffer,
        &gpu::Buffer,
        u32,
        VertexLayout,
        Option<GeometrySlice>,
    )> {
        if self.lods.is_empty() {
            return None;
        }
        let k = level.min(self.lods.len() - 1);
        let lod = &self.lods[k];
        Some((
            k as i32,
            lod.gpu_vb.as_ref()?,
            lod.gpu_ib.as_ref()?,
            lod.gpu_index_count,
            lod.gpu_vb_layout,
            lod.gpu_geometry,
        ))
    }
    /// The arena slice and index count of the geometry drawn this frame (the
    /// active level, or the base geometry), for the GPU-driven and batched
    /// shadow paths. None when that geometry is not in the arena.
    pub(crate) fn active_gpu_slice(&self) -> Option<(GeometrySlice, u32)> {
        if self.active_lod < 0 {
            return self.gpu_geometry.map(|slice| (slice, self.gpu_index_count));
        }
        let lod = self.lods.get(self.active_lod as usize)?;
        lod.gpu_geometry.map(|slice| (slice, lod.gpu_index_count))
    }
    /// Whether the depth prepass draws this opaque node, so that the main
    /// pass shades it with the depth-equal pipelines. Not with a fractional
    /// opacity: it blends over what lies behind it, and its prepass depth
    /// would reject that. (Non-finite opacity draws as 1, as in the uniforms.)
    pub(crate) fn depth_prepassed(&self) -> bool {
        !self.material.opacity.is_finite() || self.material.opacity >= 1.0
    }
    /// The tint's alpha: the opacity (non-finite draws as 1), or for an
    /// opaque node its indirect occlusion (set_indirect_occlusion). The
    /// routing still reads the opacity, so the occlusion never makes a node
    /// blend.
    pub(crate) fn tint_alpha(&self) -> f32 {
        if self.depth_prepassed() {
            self.indirect_occlusion
        } else {
            self.material.opacity
        }
    }

    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            secondary_tex_coords: None,
            indices: Vec::new(),
            shared_model_mesh: None,
            material: PbrMaterial::default(),
            transform: crate::renderer::IDENTITY_MAT4,
            source_transform: crate::renderer::IDENTITY_MAT4,
            prev_transform: crate::renderer::IDENTITY_MAT4,
            visible: true,
            cast_shadow: true,
            local_cast_shadow: true,
            receive_shadow: true,
            render_layer: 0,
            gi_only: false,
            shadow_proxy: false,
            virtual_link: None,
            parent: 0.0,
            user_data: 0,
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
            world_bounds_min: [f32::MAX; 3],
            world_bounds_max: [f32::MIN; 3],
            gpu_vb: None,
            gpu_vb_layout: VertexLayout::Full96,
            gpu_secondary_uv_vb: None,
            gpu_ib: None,
            gpu_geometry: None,
            gpu_geometry_key: None,
            gpu_geometry_refused: false,
            gpu_resource_key: None,
            gpu_material_id: MaterialId::FALLBACK,
            gpu_material_key: None,
            gpu_index_count: 0,
            gpu_vertex_count: 0,
            blas: None,
            blas_ready: false,
            card_first_slot: None,
            card_dynamic: false,
            mesh_sdf: None,
            mesh_sdf_view: None,
            mesh_hash: None,
            flat_normal_ws: [0.0, 1.0, 0.0],
            flat_albedo: [1.0, 1.0, 1.0],
            uniform_slot: None,
            gpu_uniform_bg: None,
            in_view_frustum: true,
            occluded: false,
            gpu_material_bg: None,
            gpu_material_uniform_buf: None,
            gpu_refractive_material_bg: None,
            gpu_refractive_uniform_buf: None,
            gpu_refractive_layered_uniform_buf: None,
            gpu_refractive_layered: false,
            gpu_refractive_uses_uv1: false,
            gpu_layered_material_bg: None,
            gpu_layered_uniform_buf: None,
            gpu_layered_uses_uv1: false,
            gpu_shadow_cutout_bg: None,
            mat_dirty: true,
            geo_dirty: true,
            lods: Vec::new(),
            active_lod: -1,
            warm: false,
            hidden_frames: 0,
            reshown: false,
            no_ray_scene: false,
            batched: false,
            uniform_shared: false,
            batch_uniform_key: None,
            batch_order: 0,
            dissolve: 0.0,
            indirect_occlusion: 1.0,
        }
    }

    /// Read the node's effective local index payload. Imported geometry may
    /// be backed by an immutable shared model primitive.
    pub fn indices(&self) -> &[u32] {
        self.shared_model_mesh
            .as_ref()
            .map_or(self.indices.as_slice(), |mesh| mesh.indices.as_slice())
    }

    pub(crate) fn secondary_tex_coords(&self) -> Option<&[[f32; 2]]> {
        self.shared_model_mesh
            .as_ref()
            .and_then(|mesh| mesh.secondary_tex_coords.as_deref())
            .or(self.secondary_tex_coords.as_deref())
    }

    /// Visible and inside the camera's frustum as of the last `prepare()`.
    pub(crate) fn shown_on_screen(&self) -> bool {
        self.visible && self.in_view_frustum
    }

    pub(crate) fn shared_geometry_identity(&self) -> Option<usize> {
        self.shared_model_mesh
            .as_ref()
            .map(|mesh| Arc::as_ptr(mesh) as usize)
    }

    pub(crate) fn blas_geometry_key(&self) -> Option<SceneGeometryKey> {
        self.gpu_resource_key
    }

    pub(crate) fn world_transform(&self) -> [[f32; 4]; 4] {
        mat4_mul(&self.transform, &self.source_transform)
    }

    pub(crate) fn previous_world_transform(&self) -> [[f32; 4]; 4] {
        mat4_mul(&self.prev_transform, &self.source_transform)
    }
}

// ============================================================
// Scene Graph
// ============================================================

/// Stride between per-node uniform slots in the shared pool buffer.
/// Must be >= sizeof(NodeUniforms) (224B) and a multiple of the device's
/// `min_uniform_buffer_offset_alignment`. 256 is safe on every platform.
const NODE_UNIFORM_STRIDE: u64 = 256;

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct SceneGeometryKey {
    hash_a: u64,
    hash_b: u64,
    vertex_count: u32,
    index_count: u32,
}

#[derive(Copy, Clone)]
struct SharedSceneGeometry {
    slice: GeometrySlice,
    references: u32,
}

#[derive(Clone)]
struct SharedSceneGpuResources {
    vertex: gpu::Buffer,
    layout: VertexLayout,
    index: gpu::Buffer,
    blas: Option<gpu::Blas>,
    blas_ready: bool,
    mesh_sdf: Option<gpu::Texture>,
    mesh_sdf_view: Option<gpu::TextureView>,
    mesh_hash: Option<crate::sdf_cache::MeshHash>,
    references: u32,
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
struct SceneMaterialKey {
    metal_rough: [u32; 4],
    emissive: [u32; 4],
    spec_gloss: [u32; 4],
    textures: [u32; 5],
    texture_transforms: [u32; StandardMaterialTextureSlot::COUNT * 8],
    texture_strengths: [u32; 3],
}

#[derive(Copy, Clone)]
struct SharedSceneMaterial {
    id: MaterialId,
    references: u32,
}

pub struct SceneGraph {
    pub nodes: HandleRegistry<SceneNode>,
    /// Shared uniform buffer holding one 256B slot per scene node. All
    /// per-node uniforms get written to this buffer in a single
    /// `queue.write_buffer` call per frame, replacing what used to be
    /// one write per node. Grows on demand; bind groups referencing
    /// the old buffer get invalidated when that happens.
    uniform_pool: Option<gpu::Buffer>,
    uniform_pool_capacity: u32,
    /// Next free slot index. Slots are never released — they only grow
    /// with the high-water-mark node count. Sufficient for the current
    /// workload (scenes with < 10k retained nodes).
    next_slot: u32,
    /// Scratch buffer reused across frames for building the packed
    /// uniform payload. Sized to `uniform_pool_capacity * STRIDE`.
    scratch: Vec<u8>,
    /// Monotonic counter bumped whenever a change lands that affects
    /// what gets drawn into the directional shadow map — transform,
    /// cast_shadow toggle, visibility (of a caster), geometry update,
    /// or destruction of a visible caster. The renderer's shadow-map
    /// cache compares this against its last-rendered version to decide
    /// if it can reuse the cached cascades. Writes that can't affect
    /// shadows (materials, user_data, etc.) deliberately don't bump it.
    pub shadow_version: u64,

    /// Ticket 007b — true when the host renderer's device was created
    /// with `Features::EXPERIMENTAL_RAY_QUERY`. Controls whether the
    /// scene bakes `BLAS_INPUT` buffer usage + a per-node BLAS at
    /// `prepare()` time. Off on non-RT adapters (web, most Android,
    /// Intel integrated GPUs) so the cost is never paid there.
    pub hw_rt_enabled: bool,
    /// Monotonic counter bumped when any change that would require a
    /// TLAS rebuild lands — geometry upload, transform, visibility
    /// toggle, node add/destroy. The renderer compares against its
    /// cached `tlas_built_version` and rebuilds TLAS + instance-data
    /// buffer when they differ. Mirror of `shadow_version`'s pattern.
    pub tlas_version: u64,
    /// Bumped when a node's own geometry (vertices, indices, second UVs or shared mesh) is
    /// replaced, and by nothing else: what the path tracer's megabuffers copy from each node
    /// (`Renderer::rebuild_instance_data`), unlike `tlas_version`, which every transform bumps.
    pub geometry_version: u64,
    /// Node handles whose BLAS was (re)created this frame and has not
    /// been built yet. `prepare()` pushes entries; the renderer drains
    /// this list and submits the builds in its main frame encoder via
    /// `CommandEncoder::build_acceleration_structures`.
    pub pending_blas_builds: Vec<f64>,
    /// Ticket 013 — node handles waiting for their mesh card to be
    /// rasterised into the shared atlas. Renderer drains this list
    /// at frame start (via a dedicated capture pass) before the
    /// probe chain runs. Populated alongside BLAS creation so each
    /// new mesh gets exactly one card.
    pub pending_card_captures: Vec<f64>,
    /// Bump allocator for card-atlas slots. Grows monotonically
    /// across the lifetime of the scene — free'd slots aren't
    /// reclaimed in V1 (Sponza fits comfortably in 1024 slots; loop
    /// back when scenes start exceeding capacity).
    pub next_card_slot: u32,
    /// 6-slot card blocks returned by destroyed nodes, reused before
    /// next_card_slot grows — without recycling, create/destroy cycles
    /// exhaust the fixed-size card atlas.
    free_card_blocks: Vec<u32>,
    /// Ticket 014 — node handles whose per-mesh SDF still needs to
    /// be baked. Populated alongside BLAS creation; renderer drains
    /// in a per-frame budget via a compute pass. Static meshes
    /// never re-bake once their SDF lands.
    pub pending_sdf_bakes: Vec<f64>,
    shared_gpu_resources: HashMap<SceneGeometryKey, SharedSceneGpuResources>,
    shared_gpu_geometry: HashMap<SceneGeometryKey, SharedSceneGeometry>,
    shared_mesh_cache: SharedMeshCache,
    retired_gpu_geometry: Vec<GeometrySlice>,
    shared_gpu_materials: HashMap<SceneMaterialKey, SharedSceneMaterial>,
    retired_gpu_materials: Vec<MaterialId>,
    /// True only when the retained scene's opaque subset is both order-safe
    /// and large enough to amortize compute culling plus indirect submission.
    /// Dedicated BLEND nodes are submitted later by the translucent pass and
    /// therefore do not disable acceleration for the opaque subset.
    gpu_driven_scene_active: bool,
    /// Updated while `prepare()` already visits visible nodes, so the
    /// translucent-pass gate remains O(1) on opaque-only scenes.
    has_transparent_nodes: bool,
    has_layered_transparent_nodes: bool,
    has_refractive_nodes: bool,
    /// Visible physical transmission including GI-only proxy nodes. Kept
    /// separate from `has_refractive_nodes`, which gates camera composition.
    has_transmission_gi_nodes: bool,
    imported_refraction_enabled: bool,
    /// Uniform slots given back by destroyed nodes and by nodes that moved
    /// to a shared slot.
    free_slots: Vec<u32>,
    /// Batched nodes (`SceneNode::batched`): the shared uniform slots by
    /// transform and tint, their bind groups by slot, the frame each slot
    /// was last written, the shared materials, and the draw order.
    batch_uniforms: HashMap<BatchUniformKey, u32>,
    batch_uniform_bgs: HashMap<u32, gpu::BindGroup>,
    slot_written: Vec<u64>,
    prepare_serial: u64,
    batch_materials: HashMap<SceneMaterialKey, BatchMaterial>,
    batch_material_serial: u32,
    batch_order: Vec<f64>,
    batch_order_dirty: bool,
    batch_count: u32,
    /// Hidden nodes giving their geometry back, and warm and re-shown nodes'
    /// BLAS builds ahead of the queue (`residency.rs`).
    residency: residency::State,
}

impl SceneGraph {
    pub fn new() -> Self {
        Self {
            nodes: HandleRegistry::new(),
            uniform_pool: None,
            uniform_pool_capacity: 0,
            next_slot: 0,
            scratch: Vec::new(),
            // Start at 1 so the shadow-cache's initial 0 always differs
            // on the first frame and forces an initial render.
            shadow_version: 1,
            hw_rt_enabled: false,
            tlas_version: 1,
            geometry_version: 1,
            pending_blas_builds: Vec::new(),
            pending_card_captures: Vec::new(),
            next_card_slot: 0,
            free_card_blocks: Vec::new(),
            pending_sdf_bakes: Vec::new(),
            shared_gpu_resources: HashMap::new(),
            shared_gpu_geometry: HashMap::new(),
            shared_mesh_cache: SharedMeshCache::default(),
            retired_gpu_geometry: Vec::new(),
            shared_gpu_materials: HashMap::new(),
            retired_gpu_materials: Vec::new(),
            gpu_driven_scene_active: false,
            has_transparent_nodes: false,
            has_layered_transparent_nodes: false,
            has_refractive_nodes: false,
            has_transmission_gi_nodes: false,
            imported_refraction_enabled: false,
            free_slots: Vec::new(),
            batch_uniforms: HashMap::new(),
            batch_uniform_bgs: HashMap::new(),
            slot_written: Vec::new(),
            prepare_serial: 0,
            batch_materials: HashMap::new(),
            batch_material_serial: 0,
            batch_order: Vec::new(),
            batch_order_dirty: false,
            batch_count: 0,
            residency: residency::State::default(),
        }
    }

    /// Occlusion of a node's indirect light, 0 to 1 (1, the default: none):
    /// the probes, the bounce and the sky's diffuse and specular light are
    /// multiplied by it, as by a baked vertex occlusion; direct light is not.
    /// Opt-in with set_vertex_occlusion (the renderer ignores it otherwise);
    /// opaque nodes only. For things placed inside rooms whose walls carry
    /// their occlusion in vertex alpha.
    pub fn set_indirect_occlusion(&mut self, handle: f64, occlusion: f32) {
        if let Some(node) = self.nodes.get_mut(handle) {
            // in steps: batched nodes share a uniform slot per value
            node.indirect_occlusion = if occlusion.is_finite() {
                (occlusion.clamp(0.0, 1.0) * 255.0).round() / 255.0
            } else {
                1.0
            };
        }
    }

    /// Cross-fade a node with another level of detail of the same thing,
    /// by a dither the temporal filter resolves. 0 draws it whole. `d` in
    /// (0, 1]: coming in, the share not drawn yet. `d` in [-1, 0): going
    /// out, minus the share already handed over. A pair at `d` and `d - 1`
    /// draws complementary pixels. Camera passes only: shadows, reflections
    /// and traced light see the node whole.
    pub fn set_dissolve(&mut self, handle: f64, dissolve: f32) {
        if let Some(node) = self.nodes.get_mut(handle) {
            // in steps (the noise hides them): batched nodes share a
            // uniform slot per value
            node.dissolve = if dissolve.is_finite() {
                (dissolve.clamp(-1.0, 1.0) * 32.0).round() / 32.0
            } else {
                0.0
            };
        }
    }

    /// Draw a static node in the batch (see `SceneNode::batched`). For
    /// nodes that do not move and that are many of few materials.
    pub fn set_static_batch(&mut self, handle: f64, batched: bool) {
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.batched != batched {
                node.batched = batched;
                node.mat_dirty = true;
                node.batch_uniform_key = None;
                if batched {
                    self.batch_count += 1;
                } else {
                    self.batch_count = self.batch_count.saturating_sub(1);
                }
                self.batch_order_dirty = true;
            }
        }
    }

    pub(crate) fn reset_motion_history(&mut self) {
        self.nodes
            .iter_mut()
            .for_each(|(_, n)| n.prev_transform = n.transform);
    }

    /// Publish one completed BLAS batch to every instance sharing those
    /// compatibility resources. GPU queue ordering makes the matching TLAS
    /// build in the same submission safe before the next frame observes this.
    pub(crate) fn mark_blas_ready(&mut self, keys: &HashSet<SceneGeometryKey>) {
        for key in keys {
            if let Some(resources) = self.shared_gpu_resources.get_mut(key) {
                resources.blas_ready = true;
            }
        }
        for (_, node) in self.nodes.iter_mut() {
            if node.gpu_resource_key.is_some_and(|key| keys.contains(&key)) {
                node.blas_ready = true;
            }
        }
    }

    /// The geometry key of `mesh`, as the scene would hash it the first frame
    /// a node shows it. A loader takes it off the frame (megabytes of
    /// vertices, byte by byte) and hands it over with `note_geometry_key`.
    pub(crate) fn geometry_key_of(vertices: &[Vertex3D], indices: &[u32]) -> SceneGeometryKey {
        scene_geometry_key(vertices, indices)
    }

    /// `key` is the geometry key of `mesh` (`geometry_key_of`): the scene
    /// does not hash the mesh again.
    pub(crate) fn note_geometry_key(&mut self, mesh: &Arc<MeshData>, key: SceneGeometryKey) {
        self.shared_mesh_cache.note_key(mesh, key);
    }

    /// Prepare a hidden node as if it were visible (see `SceneNode::warm`).
    pub fn set_warm(&mut self, handle: f64, warm: bool) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.warm = warm;
        }
    }

    /// Whether everything the node draws with is on the GPU: true for a node
    /// with no geometry, and for one that `prepare` and `prepare_materials`
    /// have been through since its geometry and material last changed.
    pub fn node_gpu_ready(&self, handle: f64) -> bool {
        self.nodes.get(handle).is_none_or(|node| {
            node.indices().is_empty()
                || (node.gpu_vb.is_some()
                    && node.gpu_ib.is_some()
                    && !node.geo_dirty
                    && !node.mat_dirty)
        })
    }

    /// Bytes of vertex and index data the node uploads when first prepared.
    pub fn node_upload_bytes(&self, handle: f64) -> usize {
        self.nodes.get(handle).map_or(0, |node| {
            node.vertex_count() * 96 + node.indices().len() * 4
        })
    }

    /// A node that starts hidden. Unlike `create_node` followed by
    /// `set_visible(false)`, the scene's shadow and TLAS versions do not
    /// move: nothing that is drawn has changed, so the cached shadow depth
    /// stays. The world streamer builds a tile's nodes this way.
    /// Keep a node out of the ray scene (see `SceneNode::no_ray_scene`).
    /// Call before the node is first prepared.
    pub fn set_no_ray_scene(&mut self, handle: f64, out: bool) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.no_ray_scene = out;
        }
    }

    pub fn create_node_hidden(&mut self) -> f64 {
        let mut node = SceneNode::new();
        node.visible = false;
        self.nodes.alloc(node)
    }

    pub fn create_node(&mut self) -> f64 {
        self.shadow_version = self.shadow_version.wrapping_add(1);
        self.tlas_version = self.tlas_version.wrapping_add(1);
        self.nodes.alloc(SceneNode::new())
    }

    pub fn destroy_node(&mut self, handle: f64) {
        let mut geometry_key = None;
        let mut lod_geometry_keys: Vec<SceneGeometryKey> = Vec::new();
        let mut resource_key = None;
        let mut material_key = None;
        if let Some(node) = self.nodes.get(handle) {
            if node.visible && node.cast_shadow {
                self.shadow_version = self.shadow_version.wrapping_add(1);
            }
            if node.visible {
                self.tlas_version = self.tlas_version.wrapping_add(1);
            }
            // Recycle its card block; owned GPU resources drop with the node.
            if let Some(first) = node.card_first_slot {
                self.free_card_blocks.push(first);
            }
            geometry_key = node.gpu_geometry_key;
            lod_geometry_keys = node
                .lods
                .iter()
                .filter_map(|lod| lod.gpu_geometry_key)
                .collect();
            resource_key = node.gpu_resource_key;
            material_key = node.gpu_material_key;
            if let (Some(slot), false) = (node.uniform_slot, node.uniform_shared) {
                self.free_slots.push(slot);
            }
            if node.batched {
                self.batch_count = self.batch_count.saturating_sub(1);
                self.batch_order_dirty = true;
            }
        }
        for key in geometry_key.into_iter().chain(lod_geometry_keys) {
            release_scene_geometry(
                &mut self.shared_gpu_geometry,
                &mut self.retired_gpu_geometry,
                key,
            );
        }
        if let Some(key) = resource_key {
            release_scene_gpu_resources(&mut self.shared_gpu_resources, key);
        }
        if let Some(key) = material_key {
            release_scene_material(
                &mut self.shared_gpu_materials,
                &mut self.retired_gpu_materials,
                key,
            );
        }
        self.nodes.free(handle);
    }

    /// Attach one immutable model primitive and copy its authored material
    /// contract onto a retained node. Both the scalar-node FFI and native
    /// instance-batch ingestion use this path so their results stay identical.
    /// What an attach of a model mesh sets on a node that the game may also
    /// set itself: its material and whether it casts shadows.
    pub(crate) fn attach_state(&self, node: f64) -> Option<(PbrMaterial, bool)> {
        self.nodes
            .get(node)
            .map(|n| (n.material.clone(), n.cast_shadow))
    }

    /// An attach made late (a model that was loading, `models_async`) keeps what
    /// the game set on the node after asking for it: every material field, and
    /// the shadow flag, that changed from `asked` (the node then) to `before` (the
    /// node just before the attach) is put back over what the attach set.
    pub(crate) fn keep_changes_since(
        &mut self,
        node: f64,
        asked: &(PbrMaterial, bool),
        before: &(PbrMaterial, bool),
    ) {
        let Some(n) = self.nodes.get_mut(node) else {
            return;
        };
        let (was, now, into) = (&asked.0, &before.0, &mut n.material);
        macro_rules! keep {
            ($($field:ident),*) => {$(
                if was.$field != now.$field {
                    into.$field = now.$field.clone();
                }
            )*};
        }
        keep!(
            color,
            roughness,
            metalness,
            opacity,
            emissive,
            double_sided,
            alpha_mode,
            transmission,
            layered_pbr,
            alpha_cutoff,
            alpha_coverage_mips,
            texture_idx,
            normal_texture_idx,
            metallic_roughness_texture_idx,
            specular_glossiness_factor,
            emissive_texture_idx,
            occlusion_texture_idx,
            texture_transforms,
            normal_scale,
            occlusion_strength
        );
        n.mat_dirty = true;
        if asked.1 != before.1 {
            self.set_cast_shadow(node, before.1);
        }
    }

    pub fn attach_model_mesh(
        &mut self,
        node_handle: f64,
        mesh: Arc<MeshData>,
        source_transform: [[f32; 4]; 4],
        source_cast_shadow: bool,
    ) {
        let mut transmission = mesh.transmission;
        let axis_length = |column: usize| {
            let x = source_transform[column][0];
            let y = source_transform[column][1];
            let z = source_transform[column][2];
            (x * x + y * y + z * z).sqrt()
        };
        transmission.baked_thickness_scale *=
            (axis_length(0) + axis_length(1) + axis_length(2)) / 3.0;

        let base_color_tex = mesh.texture_idx;
        let normal_tex = mesh.normal_texture_idx;
        let mr_tex = mesh.metallic_roughness_texture_idx;
        let emissive_tex = mesh.emissive_texture_idx;
        let occlusion_tex = mesh.occlusion_texture_idx;
        let specular_glossiness_factor = mesh.specular_glossiness_factor;
        let emissive_factor = mesh.emissive_factor;
        let roughness_factor = mesh.roughness_factor;
        let metallic_factor = mesh.metallic_factor;
        let alpha_mode = mesh.alpha_mode;
        let alpha_cutoff = mesh.alpha_cutoff;
        let alpha_coverage_mips = mesh.alpha_coverage_mips;
        let double_sided = mesh.double_sided;
        let layered_pbr = mesh.layered_pbr;

        // An ordinary attach over a node that stood in for a virtual model
        // makes it an ordinary drawn node again.
        if let Some(node) = self.nodes.get_mut(node_handle) {
            if node.shadow_proxy {
                node.shadow_proxy = false;
                node.gi_only = false;
                node.virtual_link = None;
                self.shadow_version = self.shadow_version.wrapping_add(1);
            }
        }
        self.update_shared_model_geometry(node_handle, mesh, source_transform);
        self.set_cast_shadow(node_handle, source_cast_shadow);
        if let Some(tex_idx) = base_color_tex {
            self.set_material_texture(node_handle, tex_idx);
        }
        if let Some(tex_idx) = normal_tex {
            self.set_material_normal_texture(node_handle, tex_idx);
        }
        if let Some(tex_idx) = mr_tex {
            self.set_material_metallic_roughness_texture(node_handle, tex_idx);
        }
        if let Some(tex_idx) = emissive_tex {
            self.set_material_emissive_texture(node_handle, tex_idx);
        }
        if let Some(tex_idx) = occlusion_tex {
            self.set_material_occlusion_texture(node_handle, tex_idx);
        }
        self.set_material_specular_glossiness_factor(node_handle, specular_glossiness_factor);
        self.set_material_emissive_factor(
            node_handle,
            emissive_factor[0],
            emissive_factor[1],
            emissive_factor[2],
        );
        self.set_material_pbr(node_handle, roughness_factor, metallic_factor);
        self.set_material_gltf_alpha(node_handle, alpha_mode, alpha_cutoff, double_sided);
        self.set_material_alpha_coverage_mips(node_handle, alpha_coverage_mips);
        self.set_material_transmission(node_handle, transmission);
        self.set_material_layered_pbr(node_handle, layered_pbr);
    }

    /// Attach the stand-in mesh of a virtual model placement: it feeds GI
    /// and casts sun shadows but is never drawn to the camera, where the
    /// virtual path owns the model's pixels. `link` is set on the node that
    /// submits the placement's virtual instance.
    pub fn attach_virtual_proxy(
        &mut self,
        node_handle: f64,
        mesh: Arc<MeshData>,
        source_transform: [[f32; 4]; 4],
        source_cast_shadow: bool,
        link: Option<VirtualNodeLink>,
    ) {
        self.attach_model_mesh(node_handle, mesh, source_transform, source_cast_shadow);
        if let Some(node) = self.nodes.get_mut(node_handle) {
            node.gi_only = true;
            node.shadow_proxy = true;
            node.virtual_link = link;
            self.shadow_version = self.shadow_version.wrapping_add(1);
        }
    }

    /// Position + Y-rotation + uniform-scale convenience setter. Exists
    /// because the full-matrix `set_transform` crosses the FFI as an
    /// i64 pointer parameter, which Perry 0.5.x rejects for JS arrays;
    /// six f64 scalars stay register-friendly on every ABI. The yaw
    /// convention matches `draw_model_rotated`:
    /// world.x = c·x + s·z, world.z = −s·x + c·z.
    pub fn set_trs(&mut self, handle: f64, px: f32, py: f32, pz: f32, yaw: f32, scale: f32) {
        let (s, c) = yaw.sin_cos();
        let m = [
            [c * scale, 0.0, -s * scale, 0.0],
            [0.0, scale, 0.0, 0.0],
            [s * scale, 0.0, c * scale, 0.0],
            [px, py, pz, 1.0],
        ];
        self.set_transform(handle, m);
    }

    pub fn set_transform(&mut self, handle: f64, matrix: [[f32; 4]; 4]) {
        if let Some(node) = self.nodes.get_mut(handle) {
            // Only dirty shadows when the transform actually changed on
            // a shadow-casting node. Skeletal animation leaves the node
            // transform untouched (joints drive the mesh), so static
            // scenes with animated characters still cache well.
            let changed = node.transform != matrix;
            if changed && node.cast_shadow && node.visible {
                self.shadow_version = self.shadow_version.wrapping_add(1);
            }
            if changed && node.visible {
                self.tlas_version = self.tlas_version.wrapping_add(1);
            }
            node.transform = matrix;
        }
    }

    pub fn set_visible(&mut self, handle: f64, visible: bool) {
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.visible != visible {
                self.tlas_version = self.tlas_version.wrapping_add(1);
            }
            if node.cast_shadow && node.visible != visible {
                self.shadow_version = self.shadow_version.wrapping_add(1);
            }
            node.visible = visible;
        }
    }

    pub fn set_gi_only(&mut self, handle: f64, gi_only: bool) {
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.gi_only != gi_only {
                // Raster participation changes: the shadow map must
                // re-render without (or with) this caster.
                if node.cast_shadow && node.visible {
                    self.shadow_version = self.shadow_version.wrapping_add(1);
                }
                node.gi_only = gi_only;
            }
        }
    }

    pub fn set_cast_shadow(&mut self, handle: f64, cast: bool) {
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.visible && node.cast_shadow != cast {
                self.shadow_version = self.shadow_version.wrapping_add(1);
            }
            node.cast_shadow = cast;
        }
    }

    /// Keep a node in the sun's shadows but out of the local lights' shadow
    /// cubes (a car's wheels and loose parts: from a street lamp their shadow
    /// falls inside the body's, and every moving caster near a lamp is
    /// redrawn into up to six cube faces).
    pub fn set_local_cast_shadow(&mut self, handle: f64, cast: bool) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.local_cast_shadow = cast;
        }
    }

    pub fn set_receive_shadow(&mut self, handle: f64, receive: bool) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.receive_shadow = receive;
        }
    }

    pub fn set_render_layer(&mut self, handle: f64, layer: u32) {
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.render_layer != layer {
                if node.cast_shadow && node.visible {
                    self.shadow_version = self.shadow_version.wrapping_add(1);
                }
                self.tlas_version = self.tlas_version.wrapping_add(1);
                node.render_layer = layer;
            }
        }
    }

    /// Ticket 013 V3 — mark a mesh as dynamic so its card atlas slots
    /// get re-captured every frame. Off by default; call once per
    /// skeletal / morph-target / procedurally-animated node so its
    /// indirect-bounce contribution tracks the animation.
    pub fn set_mesh_dynamic(&mut self, handle: f64, dynamic: bool) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.card_dynamic = dynamic;
        }
    }

    /// Ticket 014 V2 — gather every visible mesh's triangles into a
    /// single world-space buffer so the scene-wide SDF clipmap bake
    /// can treat them as one big mesh. Vertex layout matches the
    /// shader's hard-coded 12-f32 Vertex3D stride; only position is
    /// meaningful for the UDF (normals/colour/UV are left zero).
    /// Returns (vertex_buf, index_buf, total_triangle_count).
    pub fn build_world_triangles(&self) -> (Vec<f32>, Vec<u32>, u32) {
        self.build_world_triangles_for_gi(false)
    }

    /// World-space triangle soup for the scene SDF. Physical transmission is
    /// optionally omitted because the transparent-GI specialization traces the
    /// opaque field and represents one glass layer separately in instance
    /// metadata. The legacy wrapper above deliberately includes every surface.
    pub(crate) fn build_world_triangles_for_gi(
        &self,
        exclude_physical_transmission: bool,
    ) -> (Vec<f32>, Vec<u32>, u32) {
        let mut vbuf: Vec<f32> = Vec::new();
        let mut ibuf: Vec<u32> = Vec::new();
        let (_, tri_count, _) = self.append_world_triangles_for_gi(
            exclude_physical_transmission,
            0,
            usize::MAX,
            0.0,
            None,
            &mut vbuf,
            &mut ibuf,
        );
        (vbuf, ibuf, tri_count)
    }

    /// Resumable form of `build_world_triangles_for_gi`: appends nodes from
    /// the `first_node`-th live node onward and stops once `max_vertices`
    /// vertices have been appended in this call. Returns the node to resume
    /// from, the triangles appended, and whether every node has been visited.
    /// A scene SDF rebake uses it to spread the gather over several frames.
    /// `min_feature` thins sub-voxel triangles (see `scene_gi_soup`); 0 keeps all.
    /// `region` (world-space min and max) leaves out every node whose bounds
    /// lie wholly outside it: the field covers a few tens of metres round the
    /// camera, and a large world gathered whole is hundreds of megabytes that
    /// the bake then discards. A node without valid world bounds is kept.
    pub(crate) fn append_world_triangles_for_gi(
        &self,
        exclude_physical_transmission: bool,
        first_node: usize,
        max_vertices: usize,
        min_feature: f32,
        region: Option<([f32; 3], [f32; 3])>,
        vbuf: &mut Vec<f32>,
        ibuf: &mut Vec<u32>,
    ) -> (usize, u32, bool) {
        let mut next_node = first_node;
        let mut appended = 0usize;
        let mut tri_count: u32 = 0;
        for (_, node) in self.nodes.iter().skip(first_node) {
            if appended >= max_vertices {
                return (next_node, tri_count, false);
            }
            next_node += 1;
            if !node.visible
                || node.vertex_count() == 0
                || node.indices().is_empty()
                || (exclude_physical_transmission && node.material.has_gi_transmission())
            {
                continue;
            }
            let before = vbuf.len();
            tri_count += crate::scene_gi_soup::append_node_triangles_in(
                &node.positions(),
                node.indices(),
                &node.world_transform(),
                min_feature,
                region,
                (node.world_bounds_min, node.world_bounds_max),
                vbuf,
                ibuf,
            );
            // The budget counts the vertices that went into the soup.
            appended += (vbuf.len() - before) / crate::scene_gi_soup::STRIDE;
        }
        (next_node, tri_count, true)
    }

    pub fn set_parent(&mut self, handle: f64, parent: f64) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.parent = parent;
        }
    }

    /// Set (or replace) a reduced-detail variant. `lod_index` is 0-based
    /// into the reduced set (the node's base geometry is implicitly the
    /// finest level). `max_coverage` is the screen-coverage threshold
    /// below which this level is used; give coarser levels smaller
    /// thresholds. Pass empty vertices to remove the level.
    pub fn set_lod_geometry(
        &mut self,
        handle: f64,
        lod_index: usize,
        vertices: Vec<Vertex3D>,
        indices: Vec<u32>,
        max_coverage: f32,
    ) {
        self.set_lod_geometry_with_secondary_uv(
            handle,
            lod_index,
            vertices,
            None,
            indices,
            max_coverage,
        );
    }

    pub fn set_lod_geometry_with_secondary_uv(
        &mut self,
        handle: f64,
        lod_index: usize,
        vertices: Vec<Vertex3D>,
        secondary_tex_coords: Option<Vec<[f32; 2]>>,
        indices: Vec<u32>,
        max_coverage: f32,
    ) {
        let Some(node) = self.nodes.get_mut(handle) else {
            return;
        };
        if vertices.is_empty() {
            if lod_index < node.lods.len() {
                let removed = node.lods.remove(lod_index);
                if let Some(key) = removed.gpu_geometry_key {
                    release_scene_geometry(
                        &mut self.shared_gpu_geometry,
                        &mut self.retired_gpu_geometry,
                        key,
                    );
                }
            }
            return;
        }
        while node.lods.len() <= lod_index {
            node.lods.push(LodLevel {
                shared: None,
                vertices: Vec::new(),
                secondary_tex_coords: None,
                indices: Vec::new(),
                max_coverage: 0.0,
                gpu_vb: None,
                gpu_vb_layout: VertexLayout::Full96,
                gpu_secondary_uv_vb: None,
                gpu_ib: None,
                gpu_index_count: 0,
                gpu_geometry: None,
                gpu_geometry_key: None,
                gpu_geometry_refused: false,
                dirty: true,
            });
        }
        let lod = &mut node.lods[lod_index];
        let secondary_tex_coords =
            secondary_tex_coords.filter(|coords| coords.len() == vertices.len());
        lod.shared = None;
        lod.vertices = vertices;
        lod.secondary_tex_coords = secondary_tex_coords;
        lod.indices = indices;
        lod.max_coverage = max_coverage;
        lod.dirty = true;
    }

    /// Set (or replace) a reduced-detail variant with a model primitive. The
    /// primitive is not copied: every node that uses it shares one pair of
    /// GPU buffers.
    pub fn set_lod_model_mesh(
        &mut self,
        handle: f64,
        lod_index: usize,
        mesh: Arc<MeshData>,
        max_coverage: f32,
    ) {
        if mesh.vertices.is_empty() {
            self.set_lod_geometry(handle, lod_index, Vec::new(), Vec::new(), max_coverage);
            return;
        }
        // An empty placeholder creates the level; the shared mesh replaces it.
        self.set_lod_geometry(
            handle,
            lod_index,
            vec![Vertex3D::default()],
            Vec::new(),
            max_coverage,
        );
        if let Some(lod) = self
            .nodes
            .get_mut(handle)
            .and_then(|node| node.lods.get_mut(lod_index))
        {
            lod.vertices = Vec::new();
            lod.shared = Some(mesh);
        }
    }

    pub fn update_geometry(&mut self, handle: f64, vertices: Vec<Vertex3D>, indices: Vec<u32>) {
        self.update_geometry_with_secondary_uv(handle, vertices, None, indices);
    }

    pub fn update_geometry_with_secondary_uv(
        &mut self,
        handle: f64,
        vertices: Vec<Vertex3D>,
        secondary_tex_coords: Option<Vec<[f32; 2]>>,
        indices: Vec<u32>,
    ) {
        if let Some(node) = self.nodes.get_mut(handle) {
            let secondary_tex_coords =
                secondary_tex_coords.filter(|coords| coords.len() == vertices.len());
            // Recompute bounds from vertex positions (Q5).
            let mut bmin = [f32::MAX; 3];
            let mut bmax = [f32::MIN; 3];
            for v in &vertices {
                for k in 0..3 {
                    if v.position[k] < bmin[k] {
                        bmin[k] = v.position[k];
                    }
                    if v.position[k] > bmax[k] {
                        bmax[k] = v.position[k];
                    }
                }
            }
            if vertices.is_empty() {
                bmin = [0.0; 3];
                bmax = [0.0; 3];
            }
            node.bounds_min = bmin;
            node.bounds_max = bmax;
            if node.secondary_tex_coords.is_some() != secondary_tex_coords.is_some() {
                node.mat_dirty = true;
                node.gpu_refractive_material_bg = None;
                node.gpu_refractive_uniform_buf = None;
                node.gpu_refractive_layered_uniform_buf = None;
                node.gpu_refractive_layered = false;
                node.gpu_refractive_uses_uv1 = false;
                node.gpu_layered_material_bg = None;
                node.gpu_layered_uniform_buf = None;
                node.gpu_layered_uses_uv1 = false;
            }
            node.vertices = vertices;
            node.secondary_tex_coords = secondary_tex_coords;
            node.indices = indices;
            node.shared_model_mesh = None;
            node.source_transform = crate::renderer::IDENTITY_MAT4;
            node.geo_dirty = true;
            self.geometry_version = self.geometry_version.wrapping_add(1);
            if node.cast_shadow && node.visible {
                self.shadow_version = self.shadow_version.wrapping_add(1);
            }
            if node.visible {
                self.tlas_version = self.tlas_version.wrapping_add(1);
            }
        }
    }

    /// Attach immutable imported geometry without copying its vertex/index
    /// payload. The source transform remains separate from the public node
    /// transform, so subsequent `set_transform` calls place the complete
    /// imported primitive while retaining the source-authored placement.
    pub fn update_shared_model_geometry(
        &mut self,
        handle: f64,
        mesh: Arc<MeshData>,
        source_transform: [[f32; 4]; 4],
    ) {
        let Some(node) = self.nodes.get_mut(handle) else {
            return;
        };
        let mut bmin = [f32::MAX; 3];
        let mut bmax = [f32::MIN; 3];
        for position in mesh.vertices.positions() {
            for axis in 0..3 {
                bmin[axis] = bmin[axis].min(position[axis]);
                bmax[axis] = bmax[axis].max(position[axis]);
            }
        }
        if mesh.vertices.is_empty() {
            bmin = [0.0; 3];
            bmax = [0.0; 3];
        }
        let had_secondary = node.secondary_tex_coords().is_some();
        let has_secondary = mesh.secondary_tex_coords.is_some();
        if had_secondary != has_secondary {
            node.mat_dirty = true;
            node.gpu_refractive_material_bg = None;
            node.gpu_refractive_uniform_buf = None;
            node.gpu_refractive_layered_uniform_buf = None;
            node.gpu_refractive_layered = false;
            node.gpu_refractive_uses_uv1 = false;
            node.gpu_layered_material_bg = None;
            node.gpu_layered_uniform_buf = None;
            node.gpu_layered_uses_uv1 = false;
        }
        node.vertices.clear();
        node.indices.clear();
        node.secondary_tex_coords = None;
        node.shared_model_mesh = Some(mesh);
        node.source_transform = source_transform;
        node.bounds_min = bmin;
        node.bounds_max = bmax;
        node.geo_dirty = true;
        self.geometry_version = self.geometry_version.wrapping_add(1);
        if node.cast_shadow && node.visible {
            self.shadow_version = self.shadow_version.wrapping_add(1);
        }
        if node.visible {
            self.tlas_version = self.tlas_version.wrapping_add(1);
        }
    }

    // ---- Q4: transform read-back -------------------------------------------

    /// Read back the current 4x4 transform matrix of a scene node.
    pub fn get_transform(&self, handle: f64) -> [[f32; 4]; 4] {
        match self.nodes.get(handle) {
            Some(node) => node.transform,
            None => crate::renderer::IDENTITY_MAT4,
        }
    }

    // ---- Q5: world-space bounds query --------------------------------------

    /// Return the cached AABB of a scene node's geometry (local space).
    pub fn get_bounds(&self, handle: f64) -> ([f32; 3], [f32; 3]) {
        match self.nodes.get(handle) {
            Some(node) => (node.bounds_min, node.bounds_max),
            None => ([0.0; 3], [0.0; 3]),
        }
    }

    /// World-space AABB of every visible, shadow-casting node.
    /// Used to auto-fit the directional shadow ortho volume — no
    /// scene-specific magic numbers, works for Sponza / Bistro /
    /// anything a user loads.
    ///
    /// Returns `None` if the scene is empty (caller should fall back
    /// to a safe default).
    pub fn compute_shadow_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        self.compute_shadow_bounds_with_refraction(false)
    }

    pub(crate) fn compute_shadow_bounds_with_refraction(
        &self,
        imported_refraction_enabled: bool,
    ) -> Option<([f32; 3], [f32; 3])> {
        let mut bmin = [f32::MAX; 3];
        let mut bmax = [f32::MIN; 3];
        let mut any = false;
        for (_h, node) in self.nodes.iter() {
            if !node.visible {
                continue;
            }
            // gi_only proxies never render into the cascades themselves
            // (see the shadow pass), but they stand in for material-path
            // geometry that DOES cast — so their bounds must extend the
            // pancake Z-range. Without this, casters behind the camera's
            // cascade slice clip out of the ortho volume and their
            // shadows flicker with camera movement.
            if !node.gi_only && !node.cast_shadow {
                continue;
            }
            if !node.gi_only && node.material.alpha_mode == MaterialAlphaMode::Blend {
                continue;
            }
            if !node.gi_only
                && imported_refraction_enabled
                && node.material.transmission.is_active()
            {
                continue;
            }
            if node.bounds_min[0] > node.bounds_max[0] {
                continue; // empty bounds
            }
            // Transform the 8 local-AABB corners by the node's world matrix
            // and union into the running bounds.
            let world_transform = node.world_transform();
            let t = &world_transform;
            for ix in 0..2 {
                for iy in 0..2 {
                    for iz in 0..2 {
                        let lx = if ix == 0 {
                            node.bounds_min[0]
                        } else {
                            node.bounds_max[0]
                        };
                        let ly = if iy == 0 {
                            node.bounds_min[1]
                        } else {
                            node.bounds_max[1]
                        };
                        let lz = if iz == 0 {
                            node.bounds_min[2]
                        } else {
                            node.bounds_max[2]
                        };
                        // column-major mat4 * vec4(x,y,z,1)
                        let wx = t[0][0] * lx + t[1][0] * ly + t[2][0] * lz + t[3][0];
                        let wy = t[0][1] * lx + t[1][1] * ly + t[2][1] * lz + t[3][1];
                        let wz = t[0][2] * lx + t[1][2] * ly + t[2][2] * lz + t[3][2];
                        if wx < bmin[0] {
                            bmin[0] = wx;
                        }
                        if wy < bmin[1] {
                            bmin[1] = wy;
                        }
                        if wz < bmin[2] {
                            bmin[2] = wz;
                        }
                        if wx > bmax[0] {
                            bmax[0] = wx;
                        }
                        if wy > bmax[1] {
                            bmax[1] = wy;
                        }
                        if wz > bmax[2] {
                            bmax[2] = wz;
                        }
                        any = true;
                    }
                }
            }
        }
        if any {
            Some((bmin, bmax))
        } else {
            None
        }
    }

    // ---- Q7: user data -----------------------------------------------------

    pub fn set_user_data(&mut self, handle: f64, data: i64) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.user_data = data;
        }
    }

    pub fn get_user_data(&self, handle: f64) -> i64 {
        match self.nodes.get(handle) {
            Some(node) => node.user_data,
            None => 0,
        }
    }

    pub fn set_material_color(&mut self, handle: f64, r: f32, g: f32, b: f32, a: f32) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.color = [r, g, b];
            node.material.opacity = a;
        }
    }

    pub fn set_material_pbr(&mut self, handle: f64, roughness: f32, metalness: f32) {
        let mut changed_visible_transmission = false;
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.roughness == roughness && node.material.metalness == metalness {
                return;
            }
            changed_visible_transmission = node.visible
                && node.material.transmission.is_active()
                && node.material.metalness != metalness;
            node.material.roughness = roughness;
            node.material.metalness = metalness;
            // Factors live in the material uniform, which is only rebuilt
            // together with the bind group — without dirtying, factor
            // changes after the first render never applied.
            node.mat_dirty = true;
        }
        if changed_visible_transmission {
            // Metallic suppression changes transparent-GI transport and can
            // move the instance between the glass and opaque TLAS/SDF masks.
            self.tlas_version = self.tlas_version.wrapping_add(1);
        }
    }

    /// glTF MASK alpha cutoff for the node's material (0 = opaque).
    /// Routes the node through the scene shader's alpha-cutout path.
    pub fn set_material_alpha_cutoff(&mut self, handle: f64, cutoff: f32) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.alpha_cutoff = cutoff;
            node.material.alpha_mode = if cutoff > 0.0 {
                MaterialAlphaMode::Mask
            } else {
                MaterialAlphaMode::Opaque
            };
            node.mat_dirty = true;
        }
    }

    pub fn set_material_gltf_alpha(
        &mut self,
        handle: f64,
        alpha_mode: MaterialAlphaMode,
        cutoff: f32,
        double_sided: bool,
    ) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.alpha_mode = alpha_mode;
            node.material.alpha_cutoff = cutoff;
            node.material.double_sided = double_sided;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_alpha_coverage_mips(&mut self, handle: f64, enabled: bool) {
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.alpha_coverage_mips == enabled {
                return;
            }
            node.material.alpha_coverage_mips = enabled;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_transmission(&mut self, handle: f64, transmission: MaterialTransmission) {
        let mut changed_visible = false;
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.transmission == transmission {
                return;
            }
            node.material.transmission = transmission;
            node.mat_dirty = true;
            changed_visible = node.visible;
        }
        if changed_visible {
            // Transmission changes the TLAS instance mask/transport metadata
            // and whether this mesh belongs in the opaque SDF clipmap.
            self.tlas_version = self.tlas_version.wrapping_add(1);
        }
    }

    pub fn set_material_layered_pbr(&mut self, handle: f64, layered_pbr: MaterialLayeredPbr) {
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.layered_pbr == layered_pbr {
                return;
            }
            node.material.layered_pbr = layered_pbr;
            node.mat_dirty = true;
        }
    }

    /// Q8: Set a water-like material on a scene node. The actual animated
    /// wave shader requires a dedicated WGSL pipeline pass (deferred).
    /// For now, this sets a translucent tinted material that approximates water.
    pub fn set_material_water(
        &mut self,
        handle: f64,
        _wave_amp: f32,
        _wave_speed: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.color = [r, g, b];
            node.material.opacity = a;
            node.material.roughness = 0.1;
            node.material.metalness = 0.3;
        }
    }

    pub fn set_material_texture(&mut self, handle: f64, texture_idx: u32) {
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.texture_idx == texture_idx {
                return;
            }
            node.material.texture_idx = texture_idx;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_normal_texture(&mut self, handle: f64, texture_idx: u32) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.normal_texture_idx = texture_idx;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_metallic_roughness_texture(&mut self, handle: f64, texture_idx: u32) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.metallic_roughness_texture_idx = texture_idx;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_specular_glossiness_factor(
        &mut self,
        handle: f64,
        factor: Option<[f32; 4]>,
    ) {
        if let Some(node) = self.nodes.get_mut(handle) {
            if node.material.specular_glossiness_factor == factor {
                return;
            }
            node.material.specular_glossiness_factor = factor;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_emissive_texture(&mut self, handle: f64, texture_idx: u32) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.emissive_texture_idx = texture_idx;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_occlusion_texture(&mut self, handle: f64, texture_idx: u32) {
        if let Some(node) = self.nodes.get_mut(handle) {
            node.material.occlusion_texture_idx = texture_idx;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_texture_transform(
        &mut self,
        handle: f64,
        slot: StandardMaterialTextureSlot,
        transform: MaterialTextureAffineTransform,
    ) {
        if let Some(node) = self.nodes.get_mut(handle) {
            let target = &mut node.material.texture_transforms[slot.index()];
            if *target == transform {
                return;
            }
            *target = transform;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_texture_strengths(
        &mut self,
        handle: f64,
        normal_scale: [f32; 2],
        occlusion_strength: f32,
    ) {
        if let Some(node) = self.nodes.get_mut(handle) {
            let finite_or = |value: f32, fallback: f32| {
                if value.is_finite() {
                    value
                } else {
                    fallback
                }
            };
            let normal_scale = [
                finite_or(normal_scale[0], 1.0),
                finite_or(normal_scale[1], 1.0),
            ];
            let occlusion_strength = finite_or(occlusion_strength, 1.0).max(0.0);
            if node.material.normal_scale == normal_scale
                && node.material.occlusion_strength == occlusion_strength
            {
                return;
            }
            node.material.normal_scale = normal_scale;
            node.material.occlusion_strength = occlusion_strength;
            node.mat_dirty = true;
        }
    }

    pub fn set_material_emissive_factor(&mut self, handle: f64, r: f32, g: f32, b: f32) {
        if let Some(node) = self.nodes.get_mut(handle) {
            let emissive = [r, g, b];
            if node.material.emissive == emissive {
                return;
            }
            node.material.emissive = emissive;
            node.mat_dirty = true;
        }
    }

    /// Prepare GPU resources for all visible nodes. Must be called before render().
    /// Creates/updates vertex buffers, index buffers, and uniform bind groups.
    /// `prev_vp_matrix` is the previous frame's view-projection — used together
    /// with each node's `prev_transform` to compute `prev_mvp` for the velocity
    /// buffer (motion blur + TAA per-object reprojection).
    pub fn prepare(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        vp_matrix: &[[f32; 4]; 4],
        prev_vp_matrix: &[[f32; 4]; 4],
        uniform_layout: &gpu::BindGroupLayout,
        occlusion: Option<&crate::renderer::OcclusionCuller>,
        gpu_driven: &mut crate::renderer::gpu_driven::GpuDrivenRenderer,
    ) {
        self.prepare_with_refraction(
            device,
            queue,
            vp_matrix,
            prev_vp_matrix,
            uniform_layout,
            occlusion,
            gpu_driven,
            false,
        );
    }

    pub(crate) fn prepare_with_refraction(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        vp_matrix: &[[f32; 4]; 4],
        prev_vp_matrix: &[[f32; 4]; 4],
        uniform_layout: &gpu::BindGroupLayout,
        occlusion: Option<&crate::renderer::OcclusionCuller>,
        gpu_driven: &mut crate::renderer::gpu_driven::GpuDrivenRenderer,
        imported_refraction_enabled: bool,
    ) {
        self.imported_refraction_enabled = imported_refraction_enabled;
        let frustum = extract_frustum_planes(vp_matrix);
        let order_safe =
            retained_order_is_gpu_safe(&self.nodes, gpu_driven.visibility_routing_enabled());
        let candidate_count = self
            .nodes
            .iter()
            .filter(|(_, node)| {
                node.visible
                    && !node.gi_only
                    && node.render_layer == 0
                    && !node.indices().is_empty()
                    && node.material.alpha_cutoff <= 0.0
                    && node.material.alpha_mode != MaterialAlphaMode::Blend
                    && !(imported_refraction_enabled && node.material.transmission.is_active())
                    && !node.material.layered_pbr.is_active()
                    && (!node.material.opacity.is_finite() || node.material.opacity >= 1.0)
            })
            .count();
        self.gpu_driven_scene_active =
            order_safe && candidate_count >= crate::renderer::gpu_driven::GPU_DRIVEN_MIN_DRAWS;
        gpu_driven.retire_shared(queue, self.retired_gpu_geometry.drain(..));

        // Phase 1: upload geometry for any freshly-added or dirty nodes,
        // assign uniform slots, and count how many nodes we'll draw.
        // Borrow splits so we can push to `pending_blas_builds` while
        // iterating `nodes` mutably.
        let hw_rt = self.hw_rt_enabled;
        let pending_blas = &mut self.pending_blas_builds;
        let pending_cards = &mut self.pending_card_captures;
        let pending_sdf = &mut self.pending_sdf_bakes;
        let next_card_slot = &mut self.next_card_slot;
        let free_card_blocks = &mut self.free_card_blocks;
        let shared_gpu_resources = &mut self.shared_gpu_resources;
        let shared_gpu_geometry = &mut self.shared_gpu_geometry;
        let retired_gpu_geometry = &mut self.retired_gpu_geometry;
        let shared_mesh_cache = &mut self.shared_mesh_cache;
        let gpu_driven_scene_active = self.gpu_driven_scene_active;
        let hidden_residency = self.residency.hidden_frames;
        let mut reshow = residency::Reshow::for_frame(&self.residency);
        let mut visible_count: u32 = 0;
        self.has_transparent_nodes = false;
        self.has_layered_transparent_nodes = false;
        self.has_refractive_nodes = false;
        self.has_transmission_gi_nodes = false;
        for (handle, node) in self.nodes.iter_mut() {
            if !gpu_driven_scene_active {
                if let Some(old_key) = node.gpu_geometry_key.take() {
                    release_scene_geometry(shared_gpu_geometry, retired_gpu_geometry, old_key);
                }
                node.gpu_geometry = None;
                for lod in &mut node.lods {
                    if let Some(old_key) = lod.gpu_geometry_key.take() {
                        release_scene_geometry(shared_gpu_geometry, retired_gpu_geometry, old_key);
                    }
                    lod.gpu_geometry = None;
                }
            }
            if node.indices().is_empty() {
                if let Some(old_key) = node.gpu_geometry_key.take() {
                    release_scene_geometry(shared_gpu_geometry, retired_gpu_geometry, old_key);
                }
                node.gpu_geometry = None;
            }
            if residency::hidden_and_due(node, hidden_residency) {
                residency::release(node, shared_gpu_resources);
            }
            if !(node.visible || node.warm) || node.indices().is_empty() {
                continue;
            }
            if !reshow.admit_upload(node) {
                continue;
            }
            if !node.visible
                && !node.geo_dirty
                && node.gpu_vb.is_some()
                && node.gpu_uniform_bg.is_some()
                && node.lods.is_empty()
            {
                // warm and already prepared: nothing to do until it is
                // shown or its geometry changes (or its BLAS is built)
                reshow.note(handle, node);
                continue;
            }
            if node.visible && !node.gi_only && node.material.alpha_mode == MaterialAlphaMode::Blend
            {
                self.has_transparent_nodes = true;
                self.has_layered_transparent_nodes |= node.material.layered_pbr.is_active();
            }
            if node.visible && node.material.transmission.is_active() {
                if node.material.has_gi_transmission() {
                    self.has_transmission_gi_nodes = true;
                }
                if !node.gi_only {
                    self.has_refractive_nodes = true;
                }
            }
            // Frustum cull against world-space AABB. Transform the local
            // bounds into world space by applying the node's transform
            // to the 8 corners; use the min/max of the result.
            if !node.visible {
                // warm (hidden, being prepared): nothing draws it, so
                // there is nothing to cull; it is culled the frame it shows
            } else if node.bounds_min[0] <= node.bounds_max[0] {
                let world_transform = node.world_transform();
                let t = &world_transform;
                let mut wmin = [f32::MAX; 3];
                let mut wmax = [f32::MIN; 3];
                for ix in 0..2 {
                    for iy in 0..2 {
                        for iz in 0..2 {
                            let lx = if ix == 0 {
                                node.bounds_min[0]
                            } else {
                                node.bounds_max[0]
                            };
                            let ly = if iy == 0 {
                                node.bounds_min[1]
                            } else {
                                node.bounds_max[1]
                            };
                            let lz = if iz == 0 {
                                node.bounds_min[2]
                            } else {
                                node.bounds_max[2]
                            };
                            let wx = t[0][0] * lx + t[1][0] * ly + t[2][0] * lz + t[3][0];
                            let wy = t[0][1] * lx + t[1][1] * ly + t[2][1] * lz + t[3][1];
                            let wz = t[0][2] * lx + t[1][2] * ly + t[2][2] * lz + t[3][2];
                            if wx < wmin[0] {
                                wmin[0] = wx;
                            }
                            if wy < wmin[1] {
                                wmin[1] = wy;
                            }
                            if wz < wmin[2] {
                                wmin[2] = wz;
                            }
                            if wx > wmax[0] {
                                wmax[0] = wx;
                            }
                            if wy > wmax[1] {
                                wmax[1] = wy;
                            }
                            if wz > wmax[2] {
                                wmax[2] = wz;
                            }
                        }
                    }
                }
                node.in_view_frustum = !aabb_outside_frustum(&frustum, wmin, wmax);
                node.world_bounds_min = wmin;
                node.world_bounds_max = wmax;
                // Hi-Z occlusion: only worth testing what survived the
                // frustum; every uncertain case inside test_aabb
                // resolves to visible.
                node.occluded = node.in_view_frustum
                    && occlusion.is_some_and(|o| !o.test_aabb(wmin, wmax, vp_matrix));

                // LOD selection by projected screen coverage: longest
                // NDC extent of the world AABB. Corners at/behind the
                // near plane force the base level (huge on screen).
                if !node.lods.is_empty() && node.in_view_frustum && !node.occluded {
                    let coverage = aabb_screen_coverage(vp_matrix, wmin, wmax);
                    let current = node.active_lod;
                    let mut chosen: i32 = -1;
                    for (i, lod) in node.lods.iter().enumerate() {
                        // 10% hysteresis: stepping coarser needs coverage
                        // clearly below the threshold, stepping finer
                        // clearly above — kills boundary flicker.
                        let t = if current >= i as i32 {
                            lod.max_coverage * 1.05
                        } else {
                            lod.max_coverage * 0.95
                        };
                        if coverage < t {
                            chosen = i as i32;
                        }
                    }
                    node.active_lod = chosen;
                } else if node.lods.is_empty() || node.active_lod >= node.lods.len() as i32 {
                    node.active_lod = -1;
                }
                // Out of view or occluded, a node keeps the level it was last drawn at: it still
                // casts into the shadow cascades, and resetting it to the base geometry made
                // the casters' keys flip with every Hi-Z result, redrawing every cascade each frame.
            } else {
                // Empty or uninitialized bounds — can't cull, play safe.
                node.in_view_frustum = true;
                node.occluded = false;
                node.world_bounds_min = [f32::MAX; 3];
                node.world_bounds_max = [f32::MIN; 3];
            }
            // Upload any dirty LOD variants (plain vertex/index buffers —
            // LODs never feed BLAS/SDF, those read the base geometry).
            let needs_secondary_uv = node.material.transmission.has_resolved_tex_coord(1)
                || node.material.layered_pbr.has_resolved_tex_coord(1);
            for lod in &mut node.lods {
                if lod.dirty {
                    if let Some(old_key) = lod.gpu_geometry_key.take() {
                        release_scene_geometry(shared_gpu_geometry, retired_gpu_geometry, old_key);
                    }
                    lod.gpu_geometry = None;
                    lod.gpu_geometry_refused = false;
                    if let Some(mesh) = lod.shared.as_ref() {
                        let (vertex, index, layout) = shared_mesh_cache.lod_buffers(device, mesh);
                        lod.gpu_vb = Some(vertex);
                        lod.gpu_vb_layout = layout;
                        lod.gpu_ib = Some(index);
                        lod.gpu_index_count = mesh.indices.len() as u32;
                    } else {
                        let layout = VertexLayout::for_vertices(&lod.vertices);
                        lod.gpu_vb_layout = layout;
                        lod.gpu_vb =
                            Some(device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                                label: Some("scene_node_lod_vb"),
                                contents: &layout.encode(&lod.vertices),
                                usage: gpu::BufferUsages::VERTEX,
                            }));
                        lod.gpu_ib =
                            Some(device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                                label: Some("scene_node_lod_ib"),
                                contents: bytemuck::cast_slice(&lod.indices),
                                usage: gpu::BufferUsages::INDEX,
                            }));
                        lod.gpu_index_count = lod.indices.len() as u32;
                    }
                    lod.dirty = false;
                }
                let lod_uv1 = match lod.shared.as_ref() {
                    Some(mesh) => mesh.secondary_tex_coords.as_ref(),
                    None => lod.secondary_tex_coords.as_ref(),
                };
                if needs_secondary_uv && lod.gpu_secondary_uv_vb.is_none() {
                    lod.gpu_secondary_uv_vb = lod_uv1.map(|coords| {
                        device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                            label: Some("scene_node_lod_refractive_uv1_vb"),
                            contents: bytemuck::cast_slice(coords),
                            usage: gpu::BufferUsages::VERTEX,
                        })
                    });
                } else if !needs_secondary_uv {
                    lod.gpu_secondary_uv_vb = None;
                }
                // The level's slice of the shared arena (see `LodLevel::gpu_geometry`).
                if gpu_driven.enabled()
                    && gpu_driven_scene_active
                    && lod.gpu_geometry.is_none()
                    && !lod.gpu_geometry_refused
                {
                    let (vertex_count, indices) = match lod.shared.as_ref() {
                        Some(mesh) => (mesh.vertices.len(), &mesh.indices[..]),
                        None => (lod.vertices.len(), &lod.indices[..]),
                    };
                    if vertex_count != 0 && !indices.is_empty() {
                        let key = match lod.shared.as_ref() {
                            Some(mesh) => shared_mesh_cache.key(mesh),
                            None => scene_geometry_key(&lod.vertices, indices),
                        };
                        let slice = if let Some(cached) = shared_gpu_geometry.get_mut(&key) {
                            cached.references = cached.references.saturating_add(1);
                            Some(cached.slice)
                        } else {
                            // whole vertices only for the upload itself
                            let vertices = match lod.shared.as_ref() {
                                Some(mesh) => std::borrow::Cow::Owned(mesh.vertices.to_vertices()),
                                None => std::borrow::Cow::Borrowed(&lod.vertices[..]),
                            };
                            let slice = gpu_driven.upload_static(device, queue, &vertices, indices);
                            if let Some(slice) = slice {
                                shared_gpu_geometry.insert(
                                    key,
                                    SharedSceneGeometry {
                                        slice,
                                        references: 1,
                                    },
                                );
                            }
                            slice
                        };
                        match slice {
                            Some(slice) => {
                                lod.gpu_geometry = Some(slice);
                                lod.gpu_geometry_key = Some(key);
                            }
                            None => lod.gpu_geometry_refused = true,
                        }
                    }
                }
            }

            let geometry_changed = node.geo_dirty;
            // Hashed at most once per node per prepare: the resource and the GPU-driven
            // geometry below share it.
            let mut node_key: Option<SceneGeometryKey> = None;
            if geometry_changed || node.gpu_vb.is_none() {
                let resource_key =
                    (node.vertex_count() != 0 && !node.indices().is_empty()).then(|| {
                        *node_key.get_or_insert_with(|| node_geometry_key(node, shared_mesh_cache))
                    });
                if node.gpu_resource_key != resource_key {
                    if let Some(old_key) = node.gpu_resource_key.take() {
                        release_scene_gpu_resources(shared_gpu_resources, old_key);
                    }
                    // A queued BLAS belongs to the exact geometry key that
                    // created it. Never expose it after geometry replacement,
                    // and make empty geometry release its compatibility
                    // buffers instead of retaining a stale draw/build input.
                    node.blas = None;
                    node.blas_ready = false;
                    node.mesh_sdf = None;
                    node.mesh_sdf_view = None;
                    node.mesh_hash = None;
                    if resource_key.is_none() {
                        node.gpu_vb = None;
                        node.gpu_ib = None;
                    }
                }
                let mut reused_resources = false;
                if let Some(key) = resource_key {
                    if let Some(cached) = shared_gpu_resources.get_mut(&key) {
                        if node.gpu_resource_key != Some(key) {
                            cached.references = cached.references.saturating_add(1);
                        }
                        node.gpu_vb = Some(cached.vertex.clone());
                        node.gpu_vb_layout = cached.layout;
                        node.gpu_ib = Some(cached.index.clone());
                        node.blas = cached.blas.clone();
                        node.blas_ready = cached.blas_ready;
                        node.mesh_sdf = cached.mesh_sdf.clone();
                        node.mesh_sdf_view = cached.mesh_sdf_view.clone();
                        node.mesh_hash = cached.mesh_hash;
                        node.gpu_resource_key = Some(key);
                        reused_resources = true;
                    }
                }
                // Ticket 007b: widen buffer usage when HW RT is on so
                // the same buffer can back both the raster draw and
                // the BLAS build. Cheap — no measurable cost when RT
                // is off.
                // Ticket 014 V3 — STORAGE is unconditional now so the
                // scene-wide SDF clipmap can be baked on SW-only
                // adapters too (web, older Android, Intel iGPUs). The
                // cost is a buffer-usage-flag bit — no runtime
                // overhead on non-RT adapters that don't read it.
                // BLAS_INPUT stays gated on `hw_rt` since it's wgpu-29
                // ray-tracing-only.
                let vb_usage = if hw_rt {
                    gpu::BufferUsages::VERTEX
                        | gpu::BufferUsages::BLAS_INPUT
                        | gpu::BufferUsages::STORAGE
                } else {
                    gpu::BufferUsages::VERTEX | gpu::BufferUsages::STORAGE
                };
                let ib_usage = if hw_rt {
                    gpu::BufferUsages::INDEX
                        | gpu::BufferUsages::BLAS_INPUT
                        | gpu::BufferUsages::STORAGE
                } else {
                    gpu::BufferUsages::INDEX | gpu::BufferUsages::STORAGE
                };
                if !reused_resources && resource_key.is_some() {
                    let build_started = crate::Instant::now();
                    let layout = node.vertex_layout();
                    node.gpu_vb_layout = layout;
                    let (vertex_buffer, vertex_bytes) = {
                        let vertices = node.vertices();
                        let encoded = layout.encode(&vertices);
                        (
                            device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                                label: Some("scene_shared_vb"),
                                contents: &encoded,
                                usage: vb_usage,
                            }),
                            encoded.len(),
                        )
                    };
                    node.gpu_vb = Some(vertex_buffer);
                    node.gpu_ib =
                        Some(device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                            label: Some("scene_shared_ib"),
                            contents: bytemuck::cast_slice(node.indices()),
                            usage: ib_usage,
                        }));
                    use std::sync::atomic::Ordering::Relaxed;
                    PREPARE_DETAIL[0].fetch_add(1, Relaxed);
                    PREPARE_DETAIL[1]
                        .fetch_add((vertex_bytes + node.indices().len() * 4) as u64, Relaxed);
                    PREPARE_DETAIL[2]
                        .fetch_add(build_started.elapsed().as_micros() as u64, Relaxed);
                }
                node.gpu_index_count = node.indices().len() as u32;
                node.gpu_vertex_count = node.vertex_count() as u32;
                node.geo_dirty = false;
                residency::note_reupload(node, reused_resources);

                // Ticket 014 V4 — flat normal/albedo + card-slot
                // allocation now happen regardless of `hw_rt`. The SW
                // SDF sphere-trace's broad-phase hit uses these same
                // per-instance fields to sample the card radiance
                // atlas, so they need to be populated even when no
                // BLAS / TLAS is built. BLAS + per-mesh SDF bake
                // remain hw-rt-gated because only the HW trace reads
                // those (and the per-mesh SDFs are currently dormant).
                if !node.indices().is_empty() {
                    let n_sum = node.normal_sum();
                    let world_transform = node.world_transform();
                    let t = &world_transform;
                    let nx = t[0][0] * n_sum[0] + t[1][0] * n_sum[1] + t[2][0] * n_sum[2];
                    let ny = t[0][1] * n_sum[0] + t[1][1] * n_sum[1] + t[2][1] * n_sum[2];
                    let nz = t[0][2] * n_sum[0] + t[1][2] * n_sum[1] + t[2][2] * n_sum[2];
                    let len = (nx * nx + ny * ny + nz * nz).sqrt();
                    if len > 1e-4 {
                        node.flat_normal_ws = [nx / len, ny / len, nz / len];
                    } else {
                        // Radially symmetric — fall back to world-up.
                        node.flat_normal_ws = [0.0, 1.0, 0.0];
                    }
                    node.flat_albedo = node.material.color;

                    // Ticket 013 V2 — allocate 6 consecutive slots per
                    // signed AABB axis and schedule the capture pass.
                    // Runs on both HW and SW paths so the SDF trace's
                    // broad-phase hit can sample textured radiance.
                    if node.render_layer == 0
                        && !node.no_ray_scene
                        && node.card_first_slot.is_none()
                    {
                        let first = match free_card_blocks.pop() {
                            Some(reused) => reused,
                            None => {
                                let fresh = *next_card_slot;
                                *next_card_slot += crate::renderer::CARD_AXES_PER_MESH;
                                fresh
                            }
                        };
                        if first + crate::renderer::CARD_AXES_PER_MESH
                            <= crate::renderer::CARD_MAX_SLOTS
                        {
                            node.card_first_slot = Some(first);
                            pending_cards.push(handle);
                        }
                    }

                    if node.render_layer == 0 && !node.no_ray_scene && hw_rt && !reused_resources {
                        // BLAS creation only on HW-RT adapters.
                        let size_desc = gpu::BlasTriangleGeometrySizeDescriptor {
                            vertex_format: gpu::VertexFormat::Float32x3,
                            vertex_count: node.gpu_vertex_count,
                            index_format: Some(gpu::IndexFormat::Uint32),
                            index_count: Some(node.gpu_index_count),
                            flags: gpu::AccelerationStructureGeometryFlags::OPAQUE,
                        };
                        node.blas = Some(device.create_blas(
                            &gpu::CreateBlasDescriptor {
                                label: Some("scene_node_blas"),
                                flags: gpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                                update_mode: gpu::AccelerationStructureUpdateMode::Build,
                            },
                            gpu::BlasGeometrySizeDescriptors::Triangles {
                                descriptors: vec![size_desc],
                            },
                        ));
                        node.blas_ready = false;
                        pending_blas.push(handle);

                        // Per-mesh SDF textures are not sampled by any
                        // shipping trace path. Keep the implementation for
                        // the future dynamic-scene merge, but do not allocate
                        // and brute-force bake hundreds of dormant volumes.
                        let mesh_sdf_consumed = false;
                        if mesh_sdf_consumed
                            && node.mesh_sdf.is_none()
                            && node.bounds_min[0] < node.bounds_max[0]
                            && node.bounds_min[1] < node.bounds_max[1]
                            && node.bounds_min[2] < node.bounds_max[2]
                        {
                            let (sdf_tex, sdf_view) =
                                crate::renderer::create_mesh_sdf_texture_public(
                                    device,
                                    "scene_node_sdf",
                                );

                            // Ticket 022 — content-hash the geometry and
                            // try the on-disk SDF cache before scheduling
                            // a GPU bake. Vertex layout is interleaved;
                            // pull the position prefix out as a
                            // [[f32; 3]] slice so the hash only sees
                            // geometry-relevant bytes.
                            let positions: Vec<[f32; 3]> = node.positions().into_owned();
                            let hash =
                                crate::sdf_cache::compute_mesh_hash(&positions, node.indices());
                            node.mesh_hash = Some(hash);

                            if let Some(bytes) = crate::sdf_cache::load(hash) {
                                // Cache hit — pad the tightly-packed
                                // 128 B/row payload to 256 B/row so it
                                // clears wgpu's COPY_BYTES_PER_ROW
                                // alignment, then upload directly and
                                // skip the bake. Native cache size
                                // stays compact (128 KB/mesh on disk);
                                // the 128 KB padding allocation is
                                // free'd immediately after the call.
                                const RES: u32 = crate::sdf_cache::VOXEL_RES;
                                let row_tight = (RES * 4) as usize;
                                let row_padded = ((row_tight + 255) & !255) as u32;
                                let mut padded =
                                    vec![
                                        0u8;
                                        (row_padded as usize) * (RES as usize) * (RES as usize)
                                    ];
                                for z in 0..RES as usize {
                                    for y in 0..RES as usize {
                                        let src_off = (z * RES as usize + y) * row_tight;
                                        let dst_off = (z * RES as usize + y) * row_padded as usize;
                                        padded[dst_off..dst_off + row_tight]
                                            .copy_from_slice(&bytes[src_off..src_off + row_tight]);
                                    }
                                }
                                queue.write_texture(
                                    gpu::TexelCopyTextureInfo {
                                        texture: &sdf_tex,
                                        mip_level: 0,
                                        origin: gpu::Origin3d::ZERO,
                                        aspect: gpu::TextureAspect::All,
                                    },
                                    &padded,
                                    gpu::TexelCopyBufferLayout {
                                        offset: 0,
                                        bytes_per_row: Some(row_padded),
                                        rows_per_image: Some(RES),
                                    },
                                    gpu::Extent3d {
                                        width: RES,
                                        height: RES,
                                        depth_or_array_layers: RES,
                                    },
                                );
                            } else {
                                pending_sdf.push(handle);
                            }

                            node.mesh_sdf = Some(sdf_tex);
                            node.mesh_sdf_view = Some(sdf_view);
                        }
                    }
                }
                if !reused_resources {
                    if let (Some(key), Some(vertex), Some(index)) =
                        (resource_key, node.gpu_vb.as_ref(), node.gpu_ib.as_ref())
                    {
                        shared_gpu_resources.insert(
                            key,
                            SharedSceneGpuResources {
                                vertex: vertex.clone(),
                                layout: node.gpu_vb_layout,
                                index: index.clone(),
                                blas: node.blas.clone(),
                                blas_ready: node.blas_ready,
                                mesh_sdf: node.mesh_sdf.clone(),
                                mesh_sdf_view: node.mesh_sdf_view.clone(),
                                mesh_hash: node.mesh_hash,
                                references: 1,
                            },
                        );
                        node.gpu_resource_key = Some(key);
                    }
                }
            }
            reshow.note(handle, node);
            if needs_secondary_uv && node.gpu_secondary_uv_vb.is_none() {
                node.gpu_secondary_uv_vb = node.secondary_tex_coords().map(|coords| {
                    device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                        label: Some("scene_node_refractive_uv1_vb"),
                        contents: bytemuck::cast_slice(coords),
                        usage: gpu::BufferUsages::VERTEX,
                    })
                });
            } else if !needs_secondary_uv {
                node.gpu_secondary_uv_vb = None;
            }
            // Main/depth GPU submission uses one deduplicated arena slice.
            // The legacy buffers above deliberately stay alive for secondary
            // passes, which makes this an additive and reversible fast path.
            if geometry_changed && (node.vertex_count() == 0 || node.indices().is_empty()) {
                if let Some(old_key) = node.gpu_geometry_key.take() {
                    release_scene_geometry(shared_gpu_geometry, retired_gpu_geometry, old_key);
                }
                node.gpu_geometry = None;
            }
            if geometry_changed {
                node.gpu_geometry_refused = false;
            }
            if gpu_driven.enabled()
                && gpu_driven_scene_active
                && (geometry_changed || (node.gpu_geometry.is_none() && !node.gpu_geometry_refused))
                && node.vertex_count() != 0
                && !node.indices().is_empty()
            {
                let key =
                    *node_key.get_or_insert_with(|| node_geometry_key(node, shared_mesh_cache));
                if node.gpu_geometry_key != Some(key) {
                    if let Some(old_key) = node.gpu_geometry_key.take() {
                        release_scene_geometry(shared_gpu_geometry, retired_gpu_geometry, old_key);
                    }
                    node.gpu_geometry = None;
                    let slice = if let Some(cached) = shared_gpu_geometry.get_mut(&key) {
                        cached.references = cached.references.saturating_add(1);
                        Some(cached.slice)
                    } else {
                        let slice = gpu_driven.upload_static(
                            device,
                            queue,
                            &node.vertices(),
                            node.indices(),
                        );
                        if let Some(slice) = slice {
                            shared_gpu_geometry.insert(
                                key,
                                SharedSceneGeometry {
                                    slice,
                                    references: 1,
                                },
                            );
                        }
                        slice
                    };
                    match slice {
                        Some(slice) => {
                            node.gpu_geometry = Some(slice);
                            node.gpu_geometry_key = Some(key);
                        }
                        // Arena full: the node keeps its own buffers.
                        None => node.gpu_geometry_refused = true,
                    }
                }
            }
            if node.batched {
                // a batched node takes the slot of its transform and tint
                let world = node.world_transform();
                let mut bits = [0u32; 16];
                for (i, value) in world.iter().flatten().enumerate() {
                    bits[i] = value.to_bits();
                }
                let opacity = node.tint_alpha();
                let key: BatchUniformKey = (
                    bits,
                    [
                        node.material.color[0].to_bits(),
                        node.material.color[1].to_bits(),
                        node.material.color[2].to_bits(),
                        opacity.to_bits(),
                        node.dissolve.to_bits(),
                    ],
                );
                if node.batch_uniform_key != Some(key) || !node.uniform_shared {
                    if let (Some(own), false) = (node.uniform_slot, node.uniform_shared) {
                        self.free_slots.push(own);
                    }
                    let slot = match self.batch_uniforms.get(&key) {
                        Some(&slot) => slot,
                        None => {
                            let slot = self.free_slots.pop().unwrap_or_else(|| {
                                self.next_slot += 1;
                                self.next_slot - 1
                            });
                            self.batch_uniforms.insert(key, slot);
                            slot
                        }
                    };
                    node.uniform_slot = Some(slot);
                    node.uniform_shared = true;
                    node.batch_uniform_key = Some(key);
                    node.gpu_uniform_bg = None;
                    self.batch_order_dirty = true;
                }
            } else if node.uniform_slot.is_none() || node.uniform_shared {
                node.uniform_slot = Some(self.free_slots.pop().unwrap_or_else(|| {
                    self.next_slot += 1;
                    self.next_slot - 1
                }));
                node.uniform_shared = false;
                node.batch_uniform_key = None;
                node.gpu_uniform_bg = None;
            }

            // Ticket 013 V3 — re-queue dynamic meshes every frame so
            // their card atlas slots get re-captured to track
            // animated geometry. Static meshes (default) stay out of
            // the queue after their one-shot first-frame capture.
            if node.render_layer == 0 && node.card_dynamic && node.card_first_slot.is_some() {
                pending_cards.push(handle);
            }

            visible_count += 1;
        }

        let nodes = &self.nodes;
        residency::finish_frame(
            &mut self.pending_blas_builds,
            &mut self.residency,
            reshow,
            |h| nodes.get(h).and_then(|n| n.gpu_resource_key),
        );

        // Phase 2: ensure pool is large enough. Grow with 2x + padding
        // so this branch is rare once the scene has stabilized.
        let needed_capacity = self.next_slot.max(32);
        if needed_capacity > self.uniform_pool_capacity {
            let new_cap = needed_capacity.next_power_of_two().max(64);
            let byte_size = (new_cap as u64) * NODE_UNIFORM_STRIDE;
            self.uniform_pool = Some(device.create_buffer(&gpu::BufferDescriptor {
                label: Some("scene_node_uniform_pool"),
                size: byte_size,
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.uniform_pool_capacity = new_cap;
            self.scratch.resize(byte_size as usize, 0);
            // Invalidate every per-node bind group — they reference
            // the old buffer.
            for (_handle, node) in self.nodes.iter_mut() {
                node.gpu_uniform_bg = None;
            }
            self.batch_uniform_bgs.clear();
        }
        self.prepare_serial += 1;
        let serial = self.prepare_serial;
        if self.slot_written.len() < self.uniform_pool_capacity as usize {
            self.slot_written
                .resize(self.uniform_pool_capacity as usize, 0);
        }

        let Some(pool_buf) = self.uniform_pool.as_ref() else {
            return;
        };
        let uniform_size = std::mem::size_of::<NodeUniforms>();
        let stride = NODE_UNIFORM_STRIDE as usize;

        // Phase 3: build the packed payload + create any missing bind
        // groups. Bind-group creation is rare (only on first sight of
        // a slot or after pool grow); the hot per-frame path is just
        // the memcpy into scratch.
        let mut max_byte_offset: usize = 0;
        for (_handle, node) in self.nodes.iter_mut() {
            if !(node.visible || node.warm) || node.indices().is_empty() {
                continue;
            }
            if !node.visible && node.gpu_uniform_bg.is_some() {
                continue; // warm: its uniforms are written the frame it shows
            }
            let Some(slot) = node.uniform_slot else {
                continue;
            };
            let off = (slot as usize) * stride;
            if node.uniform_shared {
                // one of many on this slot: written once a frame
                max_byte_offset = max_byte_offset.max(off + stride);
                if node.gpu_uniform_bg.is_none() {
                    let shared = self.batch_uniform_bgs.entry(slot).or_insert_with(|| {
                        device.create_bind_group(&gpu::BindGroupDescriptor {
                            label: Some("scene_batch_uniform_bg"),
                            layout: uniform_layout,
                            entries: &[gpu::BindGroupEntry {
                                binding: 0,
                                resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                                    buffer: pool_buf,
                                    offset: (slot as u64) * NODE_UNIFORM_STRIDE,
                                    size: std::num::NonZeroU64::new(uniform_size as u64),
                                }),
                            }],
                        })
                    });
                    node.gpu_uniform_bg = Some(shared.clone());
                }
                if self.slot_written[slot as usize] == serial {
                    continue;
                }
                self.slot_written[slot as usize] = serial;
            }

            let world_transform = node.world_transform();
            let previous_world_transform = node.previous_world_transform();
            let mvp = mat4_mul(vp_matrix, &world_transform);
            let prev_mvp = mat4_mul(prev_vp_matrix, &previous_world_transform);
            // Guard against NaN/Inf opacity (Perry TS passes NaN
            // when a default-arg alpha isn't provided) — a single
            // NaN in model_tint.w propagates through every shader
            // output.
            let opacity = node.tint_alpha();
            let tint = [
                node.material.color[0],
                node.material.color[1],
                node.material.color[2],
                opacity,
            ];
            let uniforms = NodeUniforms {
                mvp,
                model: world_transform,
                prev_mvp,
                model_tint: tint,
                misc: [node.dissolve, 0.0, 0.0, 0.0],
            };
            node.prev_transform = node.transform;

            self.scratch[off..off + uniform_size].copy_from_slice(bytemuck::bytes_of(&uniforms));
            max_byte_offset = max_byte_offset.max(off + stride);

            if node.gpu_uniform_bg.is_none() {
                node.gpu_uniform_bg = Some(device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("scene_node_uniform_bg"),
                    layout: uniform_layout,
                    entries: &[gpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                            buffer: pool_buf,
                            offset: (slot as u64) * NODE_UNIFORM_STRIDE,
                            size: std::num::NonZeroU64::new(uniform_size as u64),
                        }),
                    }],
                }));
            }
        }

        // Phase 4: single write — replaces what used to be N per-node
        // queue.write_buffer calls. On sponza (68 nodes) this cut
        // scene_prepare from ~1.7 ms to ~0.3 ms.
        if visible_count > 0 && max_byte_offset > 0 {
            queue.write_buffer(pool_buf, 0, &self.scratch[..max_byte_offset]);
        }
        gpu_driven.retire_shared(queue, self.retired_gpu_geometry.drain(..));
    }

    /// Build / refresh per-node material bind groups for the scene
    /// pipeline. Must be called every frame after `prepare` and before
    /// `render`. Only rebuilds when a material changed (mat_dirty).
    pub fn prepare_materials(&mut self, renderer: &mut crate::renderer::Renderer) {
        renderer.retire_scene_gpu_materials(self.retired_gpu_materials.drain(..));
        let shared_gpu_materials = &mut self.shared_gpu_materials;
        let retired_gpu_materials = &mut self.retired_gpu_materials;
        // Texture streaming put other textures in these slots: the bind
        // groups of the nodes that show them hold the old views.
        let replaced = renderer.take_replaced_textures();
        let layered_scene_available = renderer.scene_layered_pbr_available();
        let batch_materials = &mut self.batch_materials;
        let batch_material_serial = &mut self.batch_material_serial;
        let batch_order_dirty = &mut self.batch_order_dirty;
        if !replaced.is_empty() {
            // their bind groups hold the old views
            batch_materials.retain(|key, _| !key.textures.iter().any(|t| replaced.contains(t)));
        }
        for (_handle, node) in self.nodes.iter_mut() {
            if !replaced.is_empty() && node.material.shows_any_texture(&replaced) {
                node.mat_dirty = true;
            }
            if !(node.visible || node.warm) || node.indices().is_empty() {
                continue;
            }
            let material_changed = node.mat_dirty;
            let needs_refractive =
                renderer.imported_refraction_enabled() && node.material.transmission.is_active();
            let needs_layered = node.material.layered_pbr.is_active();
            let needs_layered_scene = needs_layered && !needs_refractive;
            if (needs_refractive || needs_layered) && node.gpu_material_bg.is_none() {
                let m = &node.material;
                renderer.pin_special_material_textures(
                    [
                        m.texture_idx,
                        m.normal_texture_idx,
                        m.metallic_roughness_texture_idx,
                        m.emissive_texture_idx,
                        m.occlusion_texture_idx,
                    ],
                    &m.transmission,
                    &m.layered_pbr,
                );
            }
            if material_changed
                || node.gpu_material_bg.is_none()
                || (needs_refractive && node.gpu_refractive_material_bg.is_none())
                // On devices using base PBR, the missing layered group is intentional.
                || (needs_layered_scene
                    && layered_scene_available
                    && node.gpu_layered_material_bg.is_none())
            {
                if node.batched && !needs_refractive && !needs_layered {
                    // One bind group for every batched node of this material.
                    let key = scene_material_key(&node.material);
                    let shared = batch_materials.entry(key).or_insert_with(|| {
                        let uniform = renderer.create_scene_material_uniform(
                            node.material.metalness,
                            node.material.roughness,
                            node.material.emissive,
                            node.material.metallic_roughness_texture_idx != 0,
                            node.material.specular_glossiness_factor,
                            node.material
                                .alpha_mode
                                .shader_alpha_value(node.material.alpha_cutoff),
                            node.material.alpha_coverage_mips,
                            node.material.texture_transforms,
                            node.material.normal_scale,
                            node.material.occlusion_strength,
                        );
                        let bind_group = renderer.create_scene_material_bg(
                            node.material.texture_idx,
                            node.material.normal_texture_idx,
                            node.material.metallic_roughness_texture_idx,
                            node.material.emissive_texture_idx,
                            node.material.occlusion_texture_idx,
                            &uniform,
                        );
                        let shadow_cutout = (node.material.alpha_cutoff > 0.0).then(|| {
                            renderer.create_shadow_cutout_bg(
                                node.material.texture_idx,
                                node.material.alpha_cutoff,
                                node.material.alpha_coverage_mips,
                                node.material.texture_transforms
                                    [StandardMaterialTextureSlot::BaseColor.index()],
                            )
                        });
                        *batch_material_serial += 1;
                        BatchMaterial {
                            bind_group,
                            uniform,
                            shadow_cutout,
                            order: *batch_material_serial,
                        }
                    });
                    node.gpu_material_bg = Some(shared.bind_group.clone());
                    node.gpu_material_uniform_buf = Some(shared.uniform.clone());
                    node.gpu_shadow_cutout_bg = shared.shadow_cutout.clone();
                    node.gpu_refractive_uniform_buf = None;
                    node.gpu_refractive_layered_uniform_buf = None;
                    node.gpu_refractive_material_bg = None;
                    node.gpu_layered_uniform_buf = None;
                    node.gpu_layered_material_bg = None;
                    if node.batch_order != shared.order {
                        node.batch_order = shared.order;
                        *batch_order_dirty = true;
                    }
                } else {
                    // Allocate or reuse the per-material uniform buffer.
                    // (Could be updated in place when factors change, but
                    // the current path always rebuilds together with the
                    // bind group — cheap and simpler.)
                    let uniform = renderer.create_scene_material_uniform(
                        node.material.metalness,
                        node.material.roughness,
                        node.material.emissive,
                        node.material.metallic_roughness_texture_idx != 0,
                        node.material.specular_glossiness_factor,
                        // MASK cutoff from the node material (0 = opaque).
                        // attach_model carries it over from the glTF mesh so
                        // foliage cards keep their cutout + two-sided shading
                        // + wind sway on the scene-graph path.
                        node.material
                            .alpha_mode
                            .shader_alpha_value(node.material.alpha_cutoff),
                        node.material.alpha_coverage_mips,
                        node.material.texture_transforms,
                        node.material.normal_scale,
                        node.material.occlusion_strength,
                    );
                    let bg = renderer.create_scene_material_bg(
                        node.material.texture_idx,
                        node.material.normal_texture_idx,
                        node.material.metallic_roughness_texture_idx,
                        node.material.emissive_texture_idx,
                        node.material.occlusion_texture_idx,
                        &uniform,
                    );
                    let combined_refractive = renderer.create_scene_layered_refractive_material_bg(
                        node.material.texture_idx,
                        node.material.normal_texture_idx,
                        node.material.metallic_roughness_texture_idx,
                        node.material.emissive_texture_idx,
                        node.material.occlusion_texture_idx,
                        &uniform,
                        node.material.transmission,
                        node.material.layered_pbr,
                        node.secondary_tex_coords().is_some(),
                    );
                    let refractive = combined_refractive.is_none().then(|| {
                        renderer.create_scene_refractive_material_bg(
                            node.material.texture_idx,
                            node.material.normal_texture_idx,
                            node.material.metallic_roughness_texture_idx,
                            node.material.emissive_texture_idx,
                            node.material.occlusion_texture_idx,
                            &uniform,
                            node.material.transmission,
                            node.secondary_tex_coords().is_some(),
                        )
                    });
                    let layered = needs_layered_scene.then(|| {
                        renderer.create_scene_layered_pbr_material_bg(
                            node.material.texture_idx,
                            node.material.normal_texture_idx,
                            node.material.metallic_roughness_texture_idx,
                            node.material.emissive_texture_idx,
                            node.material.occlusion_texture_idx,
                            &uniform,
                            node.material.layered_pbr,
                            node.secondary_tex_coords().is_some(),
                        )
                    });
                    node.gpu_material_bg = Some(bg);
                    node.gpu_material_uniform_buf = Some(uniform);
                    let (
                        physical_uniform,
                        refractive_layered_uniform,
                        physical_bg,
                        refractive_uses_uv1,
                        refractive_layered,
                    ) = if let Some((physical, layered, bind_group, uses_uv1)) = combined_refractive
                    {
                        (
                            Some(physical),
                            Some(layered),
                            Some(bind_group),
                            uses_uv1,
                            true,
                        )
                    } else {
                        refractive
                            .flatten()
                            .map(|(uniform, bind_group, uses_uv1)| {
                                (Some(uniform), None, Some(bind_group), uses_uv1, false)
                            })
                            .unwrap_or((None, None, None, false, false))
                    };
                    node.gpu_refractive_uniform_buf = physical_uniform;
                    node.gpu_refractive_layered_uniform_buf = refractive_layered_uniform;
                    node.gpu_refractive_material_bg = physical_bg;
                    node.gpu_refractive_uses_uv1 = refractive_uses_uv1;
                    node.gpu_refractive_layered = refractive_layered;
                    let (layered_uniform, layered_bg, layered_uses_uv1) = layered
                        .flatten()
                        .map(|(uniform, bind_group, uses_uv1)| {
                            (Some(uniform), Some(bind_group), uses_uv1)
                        })
                        .unwrap_or((None, None, false));
                    node.gpu_layered_uniform_buf = layered_uniform;
                    node.gpu_layered_material_bg = layered_bg;
                    node.gpu_layered_uses_uv1 = layered_uses_uv1;
                    // MASK materials also get an alpha-tested shadow-caster
                    // bind group so foliage casts dappled shadows on the
                    // scene-graph path (mirrors the cached-model path).
                    node.gpu_shadow_cutout_bg = if node.material.alpha_cutoff > 0.0 {
                        Some(renderer.create_shadow_cutout_bg(
                            node.material.texture_idx,
                            node.material.alpha_cutoff,
                            node.material.alpha_coverage_mips,
                            node.material.texture_transforms
                                [StandardMaterialTextureSlot::BaseColor.index()],
                        ))
                    } else {
                        None
                    };
                }
            }
            if !self.gpu_driven_scene_active || needs_refractive || needs_layered {
                if let Some(old_key) = node.gpu_material_key.take() {
                    release_scene_material(shared_gpu_materials, retired_gpu_materials, old_key);
                }
                node.gpu_material_id = MaterialId::FALLBACK;
            } else if renderer.gpu_driven_enabled()
                && (material_changed || node.gpu_material_id == MaterialId::FALLBACK)
            {
                let key = scene_material_key(&node.material);
                if node.gpu_material_key != Some(key) {
                    if let Some(old_key) = node.gpu_material_key.take() {
                        release_scene_material(
                            shared_gpu_materials,
                            retired_gpu_materials,
                            old_key,
                        );
                    }
                    let id = if let Some(cached) = shared_gpu_materials.get_mut(&key) {
                        cached.references = cached.references.saturating_add(1);
                        cached.id
                    } else {
                        let id = renderer.allocate_scene_gpu_material(&node.material);
                        if id != MaterialId::FALLBACK {
                            shared_gpu_materials
                                .insert(key, SharedSceneMaterial { id, references: 1 });
                        }
                        id
                    };
                    node.gpu_material_id = id;
                    node.gpu_material_key = (id != MaterialId::FALLBACK).then_some(key);
                }
            }
            node.mat_dirty = false;
        }
        renderer.retire_scene_gpu_materials(self.retired_gpu_materials.drain(..));
        self.refresh_batch_order();
    }

    /// The batched nodes in the order the camera passes draw them: by vertex
    /// format, then material, then uniform slot. Rebuilt when the set or a
    /// node's material changed; every so often the shared materials nobody
    /// uses any more are let go.
    fn refresh_batch_order(&mut self) {
        if self.batch_count == 0 && self.batch_materials.is_empty() {
            if !self.batch_order.is_empty() {
                self.batch_order.clear();
            }
            self.batch_order_dirty = false;
            return;
        }
        if self.batch_order_dirty {
            self.batch_order_dirty = false;
            let mut keyed: Vec<(bool, u32, u32, f64)> = self
                .nodes
                .iter()
                .filter(|(_, node)| node.batched)
                .map(|(handle, node)| {
                    (
                        node.gpu_vb_layout == VertexLayout::Static64,
                        node.batch_order,
                        node.uniform_slot.unwrap_or(0),
                        handle,
                    )
                })
                .collect();
            keyed.sort_by(|a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)));
            self.batch_order.clear();
            self.batch_order.extend(keyed.iter().map(|entry| entry.3));
        }
        if self.prepare_serial % 512 == 0 && !self.batch_materials.is_empty() {
            let used: HashSet<u32> = self
                .nodes
                .iter()
                .filter(|(_, node)| node.batched)
                .map(|(_, node)| node.batch_order)
                .collect();
            self.batch_materials
                .retain(|_, material| used.contains(&material.order));
            // ... and the shared uniform slots (a cross-fade leaves one
            // behind for every step it went through)
            let held: HashSet<u32> = self
                .nodes
                .iter()
                .filter(|(_, node)| node.uniform_shared)
                .filter_map(|(_, node)| node.uniform_slot)
                .collect();
            let (free_slots, bind_groups) = (&mut self.free_slots, &mut self.batch_uniform_bgs);
            self.batch_uniforms.retain(|_, slot| {
                let keep = held.contains(slot);
                if !keep {
                    free_slots.push(*slot);
                    bind_groups.remove(slot);
                }
                keep
            });
        }
    }

    /// The opaque retained nodes of the world layer, shaded with
    /// `base_pipeline` (the scene pipelines), the layered-material ones, and
    /// for the nodes the depth prepass drew `prepassed_pipeline`. Each node
    /// takes the pipeline of its vertex format; `skin_zero` is the zero
    /// joints/weights stream of the 64-byte one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_with_material_specializations<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        gpu_driven_enabled: bool,
        imported_refraction_enabled: bool,
        base_pipeline: &'a crate::renderer::vertex_formats::MeshPipelines,
        layered: Option<&'a crate::renderer::layered_pbr_scene::SceneLayeredPbrResources>,
        prepassed_pipeline: Option<&'a crate::renderer::vertex_formats::MeshPipelines>,
        skin_zero: &'a gpu::Buffer,
    ) {
        self.render_with_material_pipeline_selection(
            pass,
            gpu_driven_enabled,
            imported_refraction_enabled,
            base_pipeline,
            layered,
            0,
            prepassed_pipeline,
            skin_zero,
        );
    }

    pub(crate) fn render_layer_with_material_specializations<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        render_layer: u32,
        imported_refraction_enabled: bool,
        base_pipeline: &'a crate::renderer::vertex_formats::MeshPipelines,
        layered: Option<&'a crate::renderer::layered_pbr_scene::SceneLayeredPbrResources>,
        skin_zero: &'a gpu::Buffer,
    ) {
        self.render_with_material_pipeline_selection(
            pass,
            false,
            imported_refraction_enabled,
            base_pipeline,
            layered,
            render_layer,
            None,
            skin_zero,
        );
    }

    /// The opaque retained nodes one camera pass draws in `render_layer`, with
    /// the vertex/index buffers of each node's active LOD. The depth prepass
    /// and the main pass both draw exactly this set, so every main-pass
    /// fragment finds the depth the prepass wrote for it.
    fn opaque_node_draws<'a>(
        &'a self,
        gpu_driven_enabled: bool,
        imported_refraction_enabled: bool,
        render_layer: u32,
    ) -> impl Iterator<
        Item = (
            &'a SceneNode,
            Option<&'a LodLevel>,
            &'a gpu::Buffer,
            &'a gpu::Buffer,
            u32,
            VertexLayout,
        ),
    > + 'a {
        // Batched nodes come after the others, in their own order (by
        // material: see `SceneNode::batched`).
        let unbatched = self
            .nodes
            .iter()
            .map(|(_handle, node)| node)
            .filter(|node| !node.batched);
        let batched = self
            .batch_order
            .iter()
            .filter_map(move |&handle| self.nodes.get(handle))
            .filter(|node| node.batched);
        unbatched.chain(batched).filter_map(move |node| {
            if !node.visible
                || node.render_layer != render_layer
                || node.gi_only
                || node.indices().is_empty()
                // Retained culling is prepared from the world depth/Hi-Z
                // history. Camera-space overlays use an independent depth
                // attachment and must not inherit those world-only results.
                || (render_layer == 0 && (!node.in_view_frustum || node.occluded))
            {
                return None;
            }
            if gpu_driven_enabled
                && self.gpu_driven_scene_active
                && scene_node_gpu_driven_ready(node, imported_refraction_enabled)
            {
                return None;
            }
            if node.material.alpha_mode == MaterialAlphaMode::Blend {
                return None;
            }
            if imported_refraction_enabled && node.material.transmission.is_active() {
                return None;
            }
            // Active LOD overrides the base buffers for the camera pass
            // (shadows/picking/BLAS keep using the base geometry).
            let active_lod = node
                .lods
                .get(node.active_lod.max(0) as usize)
                .filter(|_| node.active_lod >= 0);
            let (vb, ib, index_count, layout) = match active_lod {
                Some(lod) => (
                    lod.gpu_vb.as_ref()?,
                    lod.gpu_ib.as_ref()?,
                    lod.gpu_index_count,
                    lod.gpu_vb_layout,
                ),
                None => (
                    node.gpu_vb.as_ref()?,
                    node.gpu_ib.as_ref()?,
                    node.gpu_index_count,
                    node.gpu_vb_layout,
                ),
            };
            node.gpu_uniform_bg.as_ref()?;
            node.gpu_material_bg.as_ref()?;
            Some((node, active_lod, vb, ib, index_count, layout))
        })
    }

    /// Depth-only draws of the opaque retained nodes in the world layer, into
    /// the depth prepass with `depth_pipeline` of each node's vertex format
    /// (the caller binds lighting and joints). The main pass then shades each of their pixels once, with the
    /// depth-equal `prepassed` pipelines, instead of every overlapping
    /// fragment; on a tiler (Adreno) a depth-tested opaque prepass is also what
    /// keeps early-Z working for the rest of the pass. The base material bind
    /// group serves layered materials too: the depth stage reads only the
    /// cutout.
    pub(crate) fn render_depth_prepass<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        gpu_driven_enabled: bool,
        imported_refraction_enabled: bool,
        depth_pipeline: &'a crate::renderer::vertex_formats::MeshPipelines,
        skin_zero: &'a gpu::Buffer,
    ) {
        let mut current_layout = None;
        for (node, _lod, vb, ib, index_count, layout) in
            self.opaque_node_draws(gpu_driven_enabled, imported_refraction_enabled, 0)
        {
            if !node.depth_prepassed() {
                continue;
            }
            let (Some(bg), Some(material)) = (&node.gpu_uniform_bg, &node.gpu_material_bg) else {
                continue;
            };
            if current_layout != Some(layout) {
                pass.set_pipeline(depth_pipeline.get(layout));
                current_layout = Some(layout);
            }
            pass.set_bind_group(0, bg, &[]);
            pass.set_bind_group(2, material, &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            crate::renderer::vertex_formats::bind_skin_zero(pass, layout, 1, skin_zero);
            pass.set_index_buffer(ib.slice(..), gpu::IndexFormat::Uint32);
            pass.draw_indexed(0..index_count, 0, 0..1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_with_material_pipeline_selection<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        gpu_driven_enabled: bool,
        imported_refraction_enabled: bool,
        base_pipeline: &'a crate::renderer::vertex_formats::MeshPipelines,
        layered: Option<&'a crate::renderer::layered_pbr_scene::SceneLayeredPbrResources>,
        render_layer: u32,
        prepassed_pipeline: Option<&'a crate::renderer::vertex_formats::MeshPipelines>,
        skin_zero: &'a gpu::Buffer,
    ) {
        // With `prepassed_pipeline`, the nodes the depth prepass drew
        // (`SceneNode::depth_prepassed`) take it, or the layered prepassed one;
        // the rest keep the depth-writing pipelines. Every choice is per
        // vertex format (vertex_formats.rs).
        let mut current_pipeline = None;
        for (node, active_lod, vb, ib, index_count, layout) in self.opaque_node_draws(
            gpu_driven_enabled,
            imported_refraction_enabled,
            render_layer,
        ) {
            let (Some(bg), Some(base_material)) = (&node.gpu_uniform_bg, &node.gpu_material_bg)
            else {
                continue;
            };
            let layered_material = layered.and_then(|_| node.gpu_layered_material_bg.as_ref());
            let uses_uv1 = layered_material.is_some() && node.gpu_layered_uses_uv1;
            let secondary_uv = if uses_uv1 {
                active_lod
                    .and_then(|lod| lod.gpu_secondary_uv_vb.as_ref())
                    .or(node.gpu_secondary_uv_vb.as_ref())
            } else {
                None
            };
            if uses_uv1 && secondary_uv.is_none() {
                continue;
            }
            let prepassed = prepassed_pipeline.is_some() && node.depth_prepassed();
            let key = (layered_material.is_some(), uses_uv1, prepassed, layout);
            if current_pipeline != Some(key) {
                if let (Some(layered), Some(_)) = (layered, layered_material) {
                    pass.set_pipeline(layered.opaque_pipeline(uses_uv1, prepassed, layout));
                } else if let (true, Some(prepassed_pipeline)) = (prepassed, prepassed_pipeline) {
                    pass.set_pipeline(prepassed_pipeline.get(layout));
                } else {
                    pass.set_pipeline(base_pipeline.get(layout));
                }
                current_pipeline = Some(key);
            }
            pass.set_bind_group(0, bg, &[]);
            pass.set_bind_group(2, layered_material.unwrap_or(base_material), &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            if let Some(secondary_uv) = secondary_uv {
                pass.set_vertex_buffer(1, secondary_uv.slice(..));
            }
            crate::renderer::vertex_formats::bind_skin_zero(
                pass,
                layout,
                crate::renderer::vertex_formats::zero_slot(u32::from(secondary_uv.is_some())),
                skin_zero,
            );
            pass.set_index_buffer(ib.slice(..), gpu::IndexFormat::Uint32);
            pass.draw_indexed(0..index_count, 0, 0..1);
        }
    }
}

pub(crate) mod cull_stats;
mod draw_lists;
mod helpers;
mod node_vertices;
mod residency;
mod shared_mesh;
use helpers::*;
pub(crate) use helpers::{aabb_outside_frustum, extract_frustum_planes};
pub use residency::residency_metric;
use shared_mesh::{node_geometry_key, SharedMeshCache};
