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
    ImportedIridescenceDrawRef, ImportedRefractiveDrawRef, ImportedTransparentDrawRef, IndexBuffer,
    MeshDrawRef, Uniforms3D, Vertex3D, VertexLayout,
};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

type NodeUniforms = Uniforms3D;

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
    /// A moving glTF node's joint, which places `source_transform` each frame (scene/node_motion.rs).
    pub(crate) motion: Option<Box<node_motion::Motion>>,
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
    /// The format `gpu_vb` holds (vertex_formats.rs).
    pub(crate) gpu_vb_layout: VertexLayout,
    pub(crate) gpu_secondary_uv_vb: Option<gpu::Buffer>,
    pub gpu_ib: Option<IndexBuffer>,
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
    /// The material's colour times the mean vertex colour (no picture), cached with `flat_normal_ws`.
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
    /// Held hidden and warm while its `loadModelAsync` model's geometry goes up (scene/load_hold.rs).
    pub(crate) load_hold: Option<load_hold::Held>,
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
    gpu_ib: Option<IndexBuffer>,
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
    /// The model mesh attached to the node, if any (tests, debug logs).
    pub(crate) fn shared_model_mesh(&self) -> Option<&Arc<MeshData>> {
        self.shared_model_mesh.as_ref()
    }

    /// The level of detail drawn this frame: -1 for the base geometry, else an index into `lods`.
    pub fn active_lod(&self) -> i32 {
        self.active_lod
    }
    /// The active level's own GPU geometry (vertex buffer, index buffer, index count, vertex
    /// format), or None when the base geometry is drawn or the level is not uploaded.
    pub fn active_lod_geometry(&self) -> Option<(&gpu::Buffer, &IndexBuffer, u32, VertexLayout)> {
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
        &IndexBuffer,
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
            motion: None,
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
            load_hold: None,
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

    #[cfg(all(test, feature = "models3d", not(target_arch = "wasm32")))]
    pub(crate) fn set_in_view_for_test(&mut self, shown: bool) {
        self.in_view_frustum = shown;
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
        mat4_mul(&self.prev_transform, &self.previous_source())
    }
}

// ============================================================
// Scene Graph
// ============================================================

/// Stride between per-node uniform slots in the shared pool buffer.
/// Must be >= sizeof(NodeUniforms) (240B) and a multiple of the device's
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
    index: IndexBuffer,
    blas: Option<gpu::Blas>,
    blas_ready: bool,
    compaction: blas_compaction::Compaction,
    mesh_sdf: Option<gpu::Texture>,
    mesh_sdf_view: Option<gpu::TextureView>,
    mesh_hash: Option<crate::sdf_cache::MeshHash>,
    references: u32,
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
    /// Whether meshes get BLASes now (scene/ray_scene.rs).
    pub(crate) ray_scene: bool,
    /// Nodes that follow a joint (scene/node_motion.rs).
    moving_nodes: Vec<f64>,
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
    blas_compaction: blas_compaction::State,
    /// Held nodes' geometry uploads a frame (scene/load_hold.rs).
    pub(crate) load_hold: load_hold::Budget,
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
    /// What the game sets on nodes whose attach waits (`late_attach.rs`).
    set_watch: late_attach::SetWatch,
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
            ray_scene: true,
            moving_nodes: Vec::new(),
            tlas_version: 1,
            geometry_version: 1,
            pending_blas_builds: Vec::new(),
            blas_compaction: Default::default(),
            load_hold: load_hold::Budget::default(),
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
            set_watch: Default::default(),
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
        self.blas_compaction.built(keys, &self.shared_gpu_resources);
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
        if load_hold::keep(self.nodes.get_mut(handle), None, Some(warm)) {
            return;
        }
        if let Some(node) = self.nodes.get_mut(handle) {
            node.warm = warm;
        }
    }

    /// Whether everything the node draws with is on the GPU: true for a node
    /// with no geometry, and for one that `prepare` and `prepare_materials`
    /// have been through since its geometry and material last changed.
    pub fn node_gpu_ready(&self, handle: f64) -> bool {
        self.nodes.get(handle).is_none_or(|node| {
            node.index_count() == 0
                || (node.gpu_vb.is_some()
                    && node.gpu_ib.is_some()
                    && !node.geo_dirty
                    && !node.mat_dirty)
        })
    }

    /// Bytes of vertex and index data the node uploads when first prepared.
    pub fn node_upload_bytes(&self, handle: f64) -> usize {
        self.nodes
            .get(handle)
            .map_or(0, |node| node.vertex_count() * 96 + node.index_count() * 4)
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
        let texture_params = mesh.texture_params;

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
        self.set_material_texture_params(node_handle, texture_params);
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
        if load_hold::keep(self.nodes.get_mut(handle), Some(visible), None) {
            return;
        }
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
        self.set_watch.note(handle, late_attach::CAST_SHADOW);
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
                || node.index_count() == 0
                || !node.readable("bounced light without ray queries (the software light field)")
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
            node.motion = None;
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
        let (bmin, bmax) = mesh.vertices.bounds();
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
        node.motion = None; // (sceneAttachModel gives a moving placement its joint)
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
}

mod blas_compaction;
pub(crate) mod cull_stats;
mod draw_lists;
mod helpers;
mod late_attach;
pub(crate) mod load_hold;
mod materials;
mod node_motion;
mod node_vertices;
mod pbr_material;
mod prepare;
mod ray_scene;
mod render;
mod residency;
mod shared_mesh;
pub use blas_compaction::StaticBlasMemory;
use helpers::*;
pub(crate) use helpers::{aabb_outside_frustum, extract_frustum_planes};
pub use pbr_material::PbrMaterial;
pub use residency::residency_metric;
use shared_mesh::{node_geometry_key, SharedMeshCache};
