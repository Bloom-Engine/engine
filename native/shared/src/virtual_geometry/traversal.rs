use super::hiz::{
    GpuVirtualHiZ, VirtualGeometryHiZFrame, VIRTUAL_HIZ_MIP_COUNT,
    VIRTUAL_HIZ_SELECTION_PARAMS_BYTES,
};
use super::{
    GpuVirtualGeometryPool, VirtualGeometryGpuError, VirtualMeshId,
    GPU_VIRTUAL_MESH_MATERIALS_BOUND,
};
use crate::gpu;
use std::sync::atomic::{AtomicU64, Ordering};

#[path = "traversal_error.rs"]
mod error_impl;
pub use error_impl::VirtualGeometryTraversalError;
#[path = "traversal_math.rs"]
mod math_impl;
use math_impl::{dot3, finite_affine, normal_rows_and_cone_safety};
#[path = "traversal_shader.rs"]
mod shader_impl;
use shader_impl::TRAVERSAL_SHADER;

#[cfg(test)]
use super::gpu_pool::MAX_GPU_HIERARCHY_LEVELS;

const WORKGROUP_SIZE: u32 = 64;
const INSTANCE_CONE_CULL_SAFE: u32 = 1 << 0;
const INSTANCE_NEGATIVE_DETERMINANT: u32 = 1 << 1;
const INSTANCE_PREVIOUS_HIZ_ELIGIBLE: u32 = 1 << 2;
const INSTANCE_NO_SHADOW: u32 = 1 << 3;
const INSTANCE_SHADOW_MOVING: u32 = 1 << 4;
/// `TraversalParams::limits[3]`: the selection is for a shadow view...
const VIEW_MODE_SHADOW: u32 = 1;
/// ...of the instances that hold still only...
const VIEW_MODE_STATIC_ONLY: u32 = 2;
/// ...or of those that move only.
const VIEW_MODE_MOVING_ONLY: u32 = 4;
/// ...for a light's whole shadow cube (`VirtualGeometryView::for_shadow_cube`).
const VIEW_MODE_CUBE: u32 = 8;
/// ...that writes no feedback even with a budget (`request_pages == false`).
const VIEW_MODE_NO_FEEDBACK: u32 = 16;
/// ...for several pages of one page grid (`VirtualGeometryView::for_shadow_pages`).
const VIEW_MODE_PAGES: u32 = 32;
/// Selected-record flag bit of cube face 0 (+X); faces 1-5 follow.
pub const VIRTUAL_CUBE_FACE_FLAG_SHIFT: u32 = 20;
/// First selected-record flag bit of a page-grid selection's page range:
/// the first and last column, then the first and last row, of the pages a
/// cluster can reach, 5 bits each (bits 4-23; a view is never a cube and a
/// page grid at once, so the range shares bits with the cube faces).
pub const VIRTUAL_PAGE_RANGE_FLAG_SHIFT: u32 = 4;
/// Pages per axis a page-grid selection can address (5 bits).
pub const VIRTUAL_PAGE_GRID_MAX: u32 = 32;
/// Parameter slots for shadow views, after the camera's slot 0. Every view of
/// a frame has its own slot: queue writes all land before the frame's first
/// command, so views that shared one would all select with the last one's.
/// The renderer's shadow passes divide them (`shadow_virtual_casters.rs`):
/// the sun's cascades, the character shadow tiles, the virtual shadow pages,
/// then the local lights' cubes. A slot costs 256 bytes of parameters here
/// and 256 in the shadow raster.
pub const VIRTUAL_SHADOW_VIEW_SLOTS: u32 = 128;

/// Which instances a shadow view selects. A shadow map caches its static
/// casters and draws the moving ones over that cache each frame; the two
/// halves are separate views.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum VirtualShadowCasters {
    #[default]
    All,
    /// Instances not marked `with_shadow_moving(true)`.
    Static,
    /// Instances marked `with_shadow_moving(true)`.
    Moving,
}

impl VirtualShadowCasters {
    const fn view_mode(self) -> u32 {
        match self {
            Self::All => 0,
            Self::Static => VIEW_MODE_STATIC_ONLY,
            Self::Moving => VIEW_MODE_MOVING_ONLY,
        }
    }
}
/// Bytes between two parameter slots (at least the device's uniform offset alignment).
const PARAMS_SLOT_BYTES: u64 = 256;
const SELECTED_VERTEX_ENCODING_SHIFT: u32 = 28;
const SELECTED_VERTEX_ENCODING_MASK: u32 = 3;
const ID_SLOT_MASK: u32 = (1 << 20) - 1;
const ALL_SOURCE_MESHES: u32 = u32::MAX;
#[cfg(test)]
const TRAVERSAL_GROUP_STACK_CAPACITY: usize = 32;
/// Levels of the breadth-first hand-off queue and groups each can hold. One
/// invocation walks one queued group; children go to the next level. A full
/// level is not an error: the group that could not queue its children walks
/// them itself, as every group did before the queue existed.
const TRAVERSAL_QUEUE_LEVELS: u32 = 12;
const TRAVERSAL_QUEUE_GROUPS_PER_LEVEL: u32 = 65_536;
const TRAVERSAL_QUEUE_HEADER_BYTES: u64 = TRAVERSAL_QUEUE_LEVELS as u64 * 4;
const TRAVERSAL_QUEUE_ITEM_BYTES: u64 = 16;
/// Pass labels of the selection's dispatches when timed one by one.
const LEVEL_LABELS: [&str; 13] = [
    "vg_select_roots",
    "vg_select_level_0",
    "vg_select_level_1",
    "vg_select_level_2",
    "vg_select_level_3",
    "vg_select_level_4",
    "vg_select_level_5",
    "vg_select_level_6",
    "vg_select_level_7",
    "vg_select_level_8",
    "vg_select_level_9",
    "vg_select_level_10",
    "vg_select_level_11",
];
/// Byte ranges of the counters (and the queue's level counts after them)
/// other than the feedback ones: `page_request_count` (word 1),
/// `request_overflow` (9), `page_use_count` (14), `page_use_overflow` (15).
const COUNTERS_BESIDES_FEEDBACK: [(u64, u64); 4] = [
    (0, 4),
    (8, 28),
    (40, 16),
    (64, TRAVERSAL_QUEUE_HEADER_BYTES),
];
/// A queued group packs its cluster count under its depth.
const TRAVERSAL_QUEUE_MAX_GROUP_CLUSTERS: u32 = 0xf_ffff;
static NEXT_SELECTOR_ID: AtomicU64 = AtomicU64::new(1);

/// Fixed GPU input record for one virtual-geometry instance (224 bytes).
///
/// The first 128 bytes are the traversal-hot current transform, normal rows,
/// and identity. Previous transform and tint are an appended render prefix so
/// later visibility/PBR work can reproduce the established velocity and color
/// contract without making hierarchy selection fetch a separate record.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVirtualInstance {
    model: [[f32; 4]; 4],
    normal_rows: [[f32; 4]; 3],
    /// mesh ID, caller-stable instance ID, flags, source glTF mesh filter.
    /// `u32::MAX` admits every source mesh for single-mesh/procedural assets.
    instance_info: [u32; 4],
    /// Runtime-populated root-table start/count, followed by reserved words.
    root_span: [u32; 4],
    previous_model: [[f32; 4]; 4],
    model_tint: [f32; 4],
}

impl GpuVirtualInstance {
    pub fn new(
        mesh: VirtualMeshId,
        instance_id: u32,
        model: [[f32; 4]; 4],
    ) -> Result<Self, VirtualGeometryTraversalError> {
        Self::with_render_state(mesh, instance_id, model, model, [1.0; 4])
    }

    pub fn with_render_state(
        mesh: VirtualMeshId,
        instance_id: u32,
        model: [[f32; 4]; 4],
        previous_model: [[f32; 4]; 4],
        model_tint: [f32; 4],
    ) -> Result<Self, VirtualGeometryTraversalError> {
        Self::with_source_mesh_render_state(
            mesh,
            ALL_SOURCE_MESHES,
            instance_id,
            model,
            previous_model,
            model_tint,
        )
    }

    /// Create one placement of a specific source glTF mesh within a shared
    /// multi-mesh `.bgeo` archive. Traversal admits only clusters whose cooked
    /// `mesh_index` matches `source_mesh_index`; compatibility primitives from
    /// that source mesh remain owned by the ordinary renderer.
    pub fn for_source_mesh(
        mesh: VirtualMeshId,
        source_mesh_index: u32,
        instance_id: u32,
        model: [[f32; 4]; 4],
    ) -> Result<Self, VirtualGeometryTraversalError> {
        Self::with_source_mesh_render_state(
            mesh,
            source_mesh_index,
            instance_id,
            model,
            model,
            [1.0; 4],
        )
    }

    /// Source-mesh-filtered form with the complete temporal/material state.
    pub fn with_source_mesh_render_state(
        mesh: VirtualMeshId,
        source_mesh_index: u32,
        instance_id: u32,
        model: [[f32; 4]; 4],
        previous_model: [[f32; 4]; 4],
        model_tint: [f32; 4],
    ) -> Result<Self, VirtualGeometryTraversalError> {
        let (normal_rows, cone_safe, negative_determinant) = normal_rows_and_cone_safety(model)
            .ok_or(VirtualGeometryTraversalError::InvalidInstanceTransform {
                instance: instance_id,
            })?;
        if !finite_affine(previous_model) || !model_tint.iter().all(|value| value.is_finite()) {
            return Err(VirtualGeometryTraversalError::InvalidInstanceTransform {
                instance: instance_id,
            });
        }
        Ok(Self {
            model,
            normal_rows,
            instance_info: [
                mesh.raw(),
                instance_id,
                (u32::from(cone_safe) * INSTANCE_CONE_CULL_SAFE)
                    | (u32::from(negative_determinant) * INSTANCE_NEGATIVE_DETERMINANT),
                source_mesh_index,
            ],
            root_span: [0; 4],
            previous_model,
            model_tint,
        })
    }

    pub fn identity(mesh: VirtualMeshId, instance_id: u32) -> Self {
        Self::new(
            mesh,
            instance_id,
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        )
        .expect("identity is an invertible cone-safe transform")
    }

    pub const fn mesh_id(self) -> VirtualMeshId {
        VirtualMeshId::from_raw(self.instance_info[0])
    }

    pub const fn instance_id(self) -> u32 {
        self.instance_info[1]
    }

    /// The selected source glTF mesh, or `None` when this instance admits the
    /// complete archive (the established single-mesh/procedural behavior).
    pub const fn source_mesh_index(self) -> Option<u32> {
        if self.instance_info[3] == ALL_SOURCE_MESHES {
            None
        } else {
            Some(self.instance_info[3])
        }
    }

    pub const fn cone_cull_safe(self) -> bool {
        self.instance_info[2] & INSTANCE_CONE_CULL_SAFE != 0
    }

    pub const fn negative_determinant(self) -> bool {
        self.instance_info[2] & INSTANCE_NEGATIVE_DETERMINANT != 0
    }

    pub const fn model(self) -> [[f32; 4]; 4] {
        self.model
    }

    pub const fn normal_rows(self) -> [[f32; 4]; 3] {
        self.normal_rows
    }

    pub const fn previous_model(self) -> [[f32; 4]; 4] {
        self.previous_model
    }

    pub const fn model_tint(self) -> [f32; 4] {
        self.model_tint
    }

    pub(crate) const fn history_identity(self) -> [u32; 3] {
        [
            self.instance_info[0],
            self.instance_info[1],
            self.instance_info[3],
        ]
    }

    /// Whether shadow views select this instance (true unless switched off).
    pub const fn casts_shadow(self) -> bool {
        self.instance_info[2] & INSTANCE_NO_SHADOW == 0
    }

    /// Leave this instance out of shadow views (`false`), or put it back.
    /// The camera view draws it either way.
    #[must_use]
    pub const fn with_shadow_casting(mut self, cast: bool) -> Self {
        self.instance_info[2] = if cast {
            self.instance_info[2] & !INSTANCE_NO_SHADOW
        } else {
            self.instance_info[2] | INSTANCE_NO_SHADOW
        };
        self
    }

    /// Whether shadow views treat this instance as moving this frame.
    pub const fn shadow_moving(self) -> bool {
        self.instance_info[2] & INSTANCE_SHADOW_MOVING != 0
    }

    /// Mark the instance as moving (drawn over shadow caches each frame) or
    /// holding still (drawn into them). The camera view ignores the mark.
    #[must_use]
    pub const fn with_shadow_moving(mut self, moving: bool) -> Self {
        self.instance_info[2] = if moving {
            self.instance_info[2] | INSTANCE_SHADOW_MOVING
        } else {
            self.instance_info[2] & !INSTANCE_SHADOW_MOVING
        };
        self
    }

    pub(crate) fn set_previous_hiz_eligible(&mut self, eligible: bool) {
        self.instance_info[2] = (self.instance_info[2] & !INSTANCE_PREVIOUS_HIZ_ELIGIBLE)
            | u32::from(eligible) * INSTANCE_PREVIOUS_HIZ_ELIGIBLE;
    }

    fn set_root_span(&mut self, start: u32, count: u32) {
        self.root_span = [start, count, 0, 0];
    }
}

const _: () = assert!(std::mem::size_of::<GpuVirtualInstance>() == 224);

/// Camera data for projected-error hierarchy selection.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VirtualGeometryView {
    /// World-space inward-facing planes. Plane normals need not be normalized.
    pub frustum_planes: [[f32; 4]; 6],
    /// Column-major world-to-clip transform.
    pub view_projection: [[f32; 4]; 4],
    pub camera_position: [f32; 3],
    /// Pixels per unit at clip `w == 1` (normally half the render height times
    /// the absolute vertical projection scale).
    pub projection_scale: f32,
    pub target_error_pixels: f32,
}

impl VirtualGeometryView {
    /// The selection view of a shadow map: `view_projection` is the map's
    /// (orthographic for a sun cascade, perspective for a light's face),
    /// `resolution` its size in texels, `eye` the light's position (any point
    /// for an orthographic map). Error is measured in shadow texels, so a
    /// map with fewer texels over the same area takes coarser clusters.
    pub fn for_shadow_map(
        view_projection: [[f32; 4]; 4],
        eye: [f32; 3],
        resolution: u32,
        target_error_texels: f32,
    ) -> Self {
        let row = |r: usize| {
            (view_projection[0][r] * view_projection[0][r]
                + view_projection[1][r] * view_projection[1][r]
                + view_projection[2][r] * view_projection[2][r])
                .sqrt()
        };
        Self {
            frustum_planes: crate::scene::extract_frustum_planes(&view_projection),
            view_projection,
            camera_position: eye,
            // Clip units per world unit (at w = 1) times texels per clip unit.
            projection_scale: 0.5 * resolution as f32 * row(0).max(row(1)),
            target_error_pixels: target_error_texels,
        }
    }
}

impl VirtualGeometryView {
    /// The selection view of a light's whole shadow cube: six faces of
    /// `resolution` texels whose projections scale lateral offsets by
    /// `face_scale` (a little under 1: a face sees a little more than 90
    /// degrees), from `near` to `range` around `position`. Culled against
    /// the light's reach; error by the distance along the nearest axis, as
    /// each face measures it. Selected clusters carry the faces they reach.
    pub fn for_shadow_cube(
        position: [f32; 3],
        range: f32,
        near: f32,
        face_scale: f32,
        resolution: u32,
        target_error_texels: f32,
    ) -> Self {
        let [x, y, z] = position;
        let mut carried = [[0.0; 4]; 4];
        // (the cube mode reads these two in place of a projection)
        carried[0][0] = 1.0 / face_scale.max(1.0e-3);
        carried[1][1] = near.max(1.0e-4);
        carried[3][3] = 1.0;
        Self {
            frustum_planes: [
                [1.0, 0.0, 0.0, range - x],
                [-1.0, 0.0, 0.0, range + x],
                [0.0, 1.0, 0.0, range - y],
                [0.0, -1.0, 0.0, range + y],
                [0.0, 0.0, 1.0, range - z],
                [0.0, 0.0, -1.0, range + z],
            ],
            view_projection: carried,
            camera_position: position,
            projection_scale: 0.5 * resolution as f32 * face_scale,
            target_error_pixels: target_error_texels,
        }
    }
}

impl VirtualGeometryView {
    /// The selection view of several pages of one orthographic map, drawn
    /// one after another from the same selection. `grid_from_world` maps a
    /// world point to the map's page grid: x and y in pages (page `(i, j)`
    /// covers `i..i + 1` and `j..j + 1`, at most [`VIRTUAL_PAGE_GRID_MAX`]
    /// a side), w the orthographic 1. `planes` cull to the pages' union,
    /// `page_reach` is how far a page's texels reach past its square, in
    /// pages (its border), and `page_texels` (texels across a page's
    /// square, without the border) and `target_error_texels` set the error
    /// as [`Self::for_shadow_map`] does for one page. Selected
    /// clusters carry the range of pages they reach (flag bits from
    /// [`VIRTUAL_PAGE_RANGE_FLAG_SHIFT`]), and each page's raster drops the
    /// others.
    pub fn for_shadow_pages(
        grid_from_world: [[f32; 4]; 4],
        planes: [[f32; 4]; 6],
        page_reach: f32,
        page_texels: u32,
        target_error_texels: f32,
    ) -> Self {
        let row = |r: usize| {
            (grid_from_world[0][r] * grid_from_world[0][r]
                + grid_from_world[1][r] * grid_from_world[1][r]
                + grid_from_world[2][r] * grid_from_world[2][r])
                .sqrt()
        };
        Self {
            frustum_planes: planes,
            view_projection: grid_from_world,
            // (the page mode reads the reach here; an orthographic view has
            // no eye)
            camera_position: [page_reach, 0.0, 0.0],
            // Texels per world unit: texels a page times pages a world unit.
            projection_scale: page_texels as f32 * row(0).max(row(1)),
            target_error_pixels: target_error_texels,
        }
    }
}

/// One fixed-size selected cluster record consumed by later indirect emission.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct GpuSelectedVirtualCluster {
    pub mesh_id: u32,
    /// Dense index into the exact instance buffer used for this dispatch.
    pub instance_index: u32,
    /// Absolute index into the pool's GPU cluster table.
    pub cluster_table_index: u32,
    /// Absolute byte base of the selected resident physical page.
    pub physical_page_base: u32,
    pub lod_level: u32,
    pub triangle_count: u32,
    /// Generation-safe renderer material ID; admitted selections never use zero.
    pub material_id: u32,
    /// Low bits retain cooked cluster flags; high bits carry vertex encoding.
    pub flags: u32,
}

impl GpuSelectedVirtualCluster {
    /// Cooked vertex encoding packed into the render-ready selection record.
    pub const fn vertex_encoding(self) -> u32 {
        self.flags >> SELECTED_VERTEX_ENCODING_SHIFT & SELECTED_VERTEX_ENCODING_MASK
    }
}

/// A bounded request for a logical page that prevented hierarchy refinement.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct GpuVirtualPageRequest {
    pub mesh_id: u32,
    pub page_index: u32,
    /// Non-negative projected-error bits. IEEE-754 bit order matches numeric order.
    pub priority_bits: u32,
    pub source_cluster: u32,
}

/// One selected atomic group whose resident pages were consumed by the current frame.
/// Streaming uses this bounded feedback to protect visible pages from eviction churn.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, Eq, Ord, PartialEq, PartialOrd, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct GpuVirtualPageUse {
    pub mesh_id: u32,
    pub source_cluster: u32,
    /// Non-negative projected-error bits. IEEE-754 bit order matches numeric order.
    pub priority_bits: u32,
}

/// GPU-written traversal telemetry. Attempted counts can exceed output
/// capacities; consumers must use the corresponding overflow fields.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVirtualTraversalCounters {
    pub selected_count: u32,
    pub page_request_count: u32,
    pub visible_groups: u32,
    pub frustum_culled_groups: u32,
    pub cone_culled_clusters: u32,
    pub refined_groups: u32,
    pub fallback_groups: u32,
    pub missing_current_pages: u32,
    pub selected_overflow: u32,
    pub request_overflow: u32,
    pub invalid_records: u32,
    pub depth_limit_fallbacks: u32,
    pub occlusion_culled_groups: u32,
    pub occlusion_uncertain_groups: u32,
    pub page_use_count: u32,
    pub page_use_overflow: u32,
}

const _: () = assert!(std::mem::size_of::<GpuSelectedVirtualCluster>() == 32);
const _: () = assert!(std::mem::size_of::<GpuVirtualPageRequest>() == 16);
const _: () = assert!(std::mem::size_of::<GpuVirtualPageUse>() == 12);
const _: () = assert!(std::mem::size_of::<GpuVirtualTraversalCounters>() == 64);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct GpuVirtualTraversalConfig {
    pub max_instances: u32,
    pub max_selected_clusters: u32,
    pub max_page_requests: u32,
}

impl Default for GpuVirtualTraversalConfig {
    fn default() -> Self {
        Self {
            max_instances: 65_535,
            max_selected_clusters: 1_048_576,
            max_page_requests: 65_536,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct VirtualGeometryTraversalDispatch {
    pub instance_count: u32,
    pub maximum_root_clusters: u32,
    pub workgroups_x: u32,
    pub workgroups_y: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct TraversalParams {
    planes: [[f32; 4]; 6],
    view_projection: [[f32; 4]; 4],
    camera_projection: [f32; 4],
    thresholds: [f32; 4],
    dispatch: [u32; 4],
    limits: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<TraversalParams>() == 224);

/// Explicit GPU hierarchy selector with fixed-capacity transient buffers.
/// `Renderer` owns it only after virtual geometry is explicitly enabled, so an
/// ordinary renderer retains no selector cost or pixel effect.
pub struct GpuVirtualHierarchySelector {
    id: u64,
    config: GpuVirtualTraversalConfig,
    pool_id: u64,
    instance_buffer: gpu::Buffer,
    selected_buffer: gpu::Buffer,
    request_buffer: gpu::Buffer,
    page_use_buffer: gpu::Buffer,
    counter_buffer: gpu::Buffer,
    params_buffer: gpu::Buffer,
    bind_group: gpu::BindGroup,
    hiz: GpuVirtualHiZ,
    pipeline: gpu::ComputePipeline,
    /// One pipeline per queue level; empty when the queue is not used.
    queue_pipelines: Vec<gpu::ComputePipeline>,
    queue_groups_per_level: u32,
    max_workgroups_per_dimension: u32,
    params_slot_bytes: u64,
    /// Page requests (and page uses) a frame's shadow views may write, ahead
    /// of the camera's; 0, none.
    shadow_feedback_budget: u32,
    /// Shadow views have written feedback the camera's selection must keep
    /// (cleared by the camera, which closes the frame's feedback, and by
    /// `begin_feedback_frame`).
    feedback_open: std::cell::Cell<bool>,
}

impl GpuVirtualHierarchySelector {
    pub fn new(
        device: &gpu::Device,
        pool: &GpuVirtualGeometryPool,
        config: GpuVirtualTraversalConfig,
    ) -> Result<Self, VirtualGeometryTraversalError> {
        validate_selector_config(device, config)?;
        // The queue rides behind the counters in their buffer: the traversal
        // layout already uses every storage binding a stage may have.
        let queue_bytes = traversal_counter_buffer_bytes(TRAVERSAL_QUEUE_GROUPS_PER_LEVEL);
        let limits = device.limits();
        let queue_groups_per_level = if pool.config().max_clusters_per_group
            <= TRAVERSAL_QUEUE_MAX_GROUP_CLUSTERS
            && queue_bytes <= limits.max_buffer_size
            && queue_bytes <= limits.max_storage_buffer_binding_size as u64
        {
            TRAVERSAL_QUEUE_GROUPS_PER_LEVEL
        } else {
            0
        };
        let instance_buffer = create_buffer(
            device,
            "virtual_geometry_instances",
            buffer_bytes::<GpuVirtualInstance>(config.max_instances),
            gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST,
        );
        let selected_buffer = create_buffer(
            device,
            "virtual_geometry_selected_clusters",
            buffer_bytes::<GpuSelectedVirtualCluster>(config.max_selected_clusters),
            gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
        );
        let request_buffer = create_buffer(
            device,
            "virtual_geometry_page_requests",
            buffer_bytes::<GpuVirtualPageRequest>(config.max_page_requests),
            gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
        );
        let page_use_buffer = create_buffer(
            device,
            "virtual_geometry_page_uses",
            buffer_bytes::<GpuVirtualPageUse>(config.max_page_requests),
            gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
        );
        let counter_buffer = create_buffer(
            device,
            "virtual_geometry_traversal_counters",
            traversal_counter_buffer_bytes(queue_groups_per_level),
            gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_DST | gpu::BufferUsages::COPY_SRC,
        );
        let params_slot_bytes =
            PARAMS_SLOT_BYTES.max(u64::from(limits.min_uniform_buffer_offset_alignment));
        let params_buffer = create_buffer(
            device,
            "virtual_geometry_traversal_params",
            params_slot_bytes * u64::from(1 + VIRTUAL_SHADOW_VIEW_SLOTS),
            gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        );
        let hiz = GpuVirtualHiZ::new(device);
        let layout = create_layout(device);
        let bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("virtual_geometry_traversal_bind_group"),
            layout: &layout,
            entries: &[
                binding(0, pool.mesh_table_buffer()),
                binding(1, pool.page_table_buffer()),
                binding(2, pool.cluster_table_buffer()),
                binding(3, &instance_buffer),
                binding(4, &selected_buffer),
                binding(5, &request_buffer),
                binding(6, &counter_buffer),
                binding(7, &page_use_buffer),
                gpu::BindGroupEntry {
                    binding: 8,
                    resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                        buffer: &params_buffer,
                        offset: 0,
                        size: gpu::BufferSize::new(std::mem::size_of::<TraversalParams>() as u64),
                    }),
                },
            ],
        });
        let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("virtual_geometry_traversal_shader"),
            source: gpu::ShaderSource::Wgsl(TRAVERSAL_SHADER.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("virtual_geometry_traversal_pipeline_layout"),
            bind_group_layouts: &[Some(&layout), Some(hiz.sample_layout())],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
            label: Some("virtual_geometry_traversal_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("select_virtual_clusters"),
            compilation_options: Default::default(),
            cache: None,
        });
        let queue_pipelines = if queue_groups_per_level == 0 {
            Vec::new()
        } else {
            (0..TRAVERSAL_QUEUE_LEVELS)
                .map(|level| {
                    let source = TRAVERSAL_SHADER.replace(
                        "const PASS_LEVEL: u32 = 0u;",
                        &format!("const PASS_LEVEL: u32 = {level}u;"),
                    );
                    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
                        label: Some("virtual_geometry_traversal_queue_shader"),
                        source: gpu::ShaderSource::Wgsl(source.into()),
                    });
                    device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
                        label: Some("virtual_geometry_traversal_queue_pipeline"),
                        layout: Some(&pipeline_layout),
                        module: &module,
                        entry_point: Some(queue_entry_point()),
                        compilation_options: Default::default(),
                        cache: None,
                    })
                })
                .collect()
        };
        Ok(Self {
            id: NEXT_SELECTOR_ID.fetch_add(1, Ordering::Relaxed),
            config,
            pool_id: pool.id(),
            instance_buffer,
            selected_buffer,
            request_buffer,
            page_use_buffer,
            counter_buffer,
            params_buffer,
            bind_group,
            hiz,
            pipeline,
            queue_pipelines,
            queue_groups_per_level,
            max_workgroups_per_dimension: device.limits().max_compute_workgroups_per_dimension,
            params_slot_bytes,
            shadow_feedback_budget: 0,
            feedback_open: std::cell::Cell::new(false),
        })
    }

    pub fn record(
        &self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        pool: &GpuVirtualGeometryPool,
        instances: &[GpuVirtualInstance],
        view: VirtualGeometryView,
    ) -> Result<VirtualGeometryTraversalDispatch, VirtualGeometryTraversalError> {
        self.record_internal(queue, encoder, pool, instances, view, None, None)
    }

    /// Let shadow views request pages and protect the pages they draw: up to
    /// `budget` records a frame, ahead of the camera's in the tables the
    /// streamer reads back (so keep it well under its readback capacity).
    /// Their requests never count as overflow. 0 (the default) turns it off.
    pub fn set_shadow_feedback_budget(&mut self, budget: u32) {
        self.shadow_feedback_budget = budget;
    }

    pub const fn shadow_feedback_budget(&self) -> u32 {
        self.shadow_feedback_budget
    }

    /// Start a frame's feedback: the next selection clears it whatever came
    /// before (a frame whose camera selected nothing leaves it open).
    pub fn begin_feedback_frame(&self) {
        self.feedback_open.set(false);
    }

    /// Select clusters for shadow view `slot` (below
    /// [`VIRTUAL_SHADOW_VIEW_SLOTS`]): a sun cascade or a light's face. The
    /// same hierarchy, cut by projected error in the shadow map's texels
    /// (`view.projection_scale`, see [`VirtualGeometryView::for_shadow_map`]),
    /// and culled against the shadow frustum. Both faces cast, as with the
    /// ordinary shadow pipelines, so normal cones reject nothing; the
    /// camera's occlusion history is not used; instances made with
    /// `with_shadow_casting(false)` are skipped. The selection replaces the
    /// previous one in this selector's buffers, in command order: record a
    /// view's emission and draw before the next view's selection.
    #[allow(clippy::too_many_arguments)]
    pub fn record_shadow_view(
        &self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        pool: &GpuVirtualGeometryPool,
        instances: &[GpuVirtualInstance],
        view: VirtualGeometryView,
        slot: u32,
        casters: VirtualShadowCasters,
        request_pages: bool,
        profiler: Option<&mut crate::profiler::Profiler>,
    ) -> Result<VirtualGeometryTraversalDispatch, VirtualGeometryTraversalError> {
        if slot >= VIRTUAL_SHADOW_VIEW_SLOTS {
            return Err(VirtualGeometryTraversalError::ShadowViewSlotOutOfRange {
                slot,
                capacity: VIRTUAL_SHADOW_VIEW_SLOTS,
            });
        }
        // GPU time only: a frame selects for several shadow views, and a CPU
        // sample per view would split the label's GPU total between them.
        const LABEL: &str = "virtual_geometry_shadow_selection";
        let mut profiler = profiler;
        let timestamp_writes = profiler
            .as_deref_mut()
            .and_then(|profiler| profiler.compute_pass_timestamp_writes(LABEL));
        let result = self.record_view(
            queue,
            encoder,
            pool,
            instances,
            view,
            None,
            timestamp_writes,
            1 + slot,
            VIEW_MODE_SHADOW
                | casters.view_mode()
                | if request_pages {
                    0
                } else {
                    VIEW_MODE_NO_FEEDBACK
                },
            None,
        );
        result
    }

    /// [`Self::record_shadow_view`] for a light's whole cube (a view from
    /// [`VirtualGeometryView::for_shadow_cube`]): one selection for its six
    /// faces, each selected cluster tagged with the faces it reaches
    /// (flag bits from [`VIRTUAL_CUBE_FACE_FLAG_SHIFT`]).
    #[allow(clippy::too_many_arguments)]
    pub fn record_shadow_cube(
        &self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        pool: &GpuVirtualGeometryPool,
        instances: &[GpuVirtualInstance],
        view: VirtualGeometryView,
        slot: u32,
        casters: VirtualShadowCasters,
        request_pages: bool,
        profiler: Option<&mut crate::profiler::Profiler>,
    ) -> Result<VirtualGeometryTraversalDispatch, VirtualGeometryTraversalError> {
        if slot >= VIRTUAL_SHADOW_VIEW_SLOTS {
            return Err(VirtualGeometryTraversalError::ShadowViewSlotOutOfRange {
                slot,
                capacity: VIRTUAL_SHADOW_VIEW_SLOTS,
            });
        }
        let timestamp_writes = profiler.and_then(|profiler| {
            profiler.compute_pass_timestamp_writes("virtual_geometry_shadow_selection")
        });
        self.record_view(
            queue,
            encoder,
            pool,
            instances,
            view,
            None,
            timestamp_writes,
            1 + slot,
            VIEW_MODE_SHADOW
                | VIEW_MODE_CUBE
                | casters.view_mode()
                | if request_pages {
                    0
                } else {
                    VIEW_MODE_NO_FEEDBACK
                },
            None,
        )
    }

    /// [`Self::record_shadow_view`] for several pages of one map (a view
    /// from [`VirtualGeometryView::for_shadow_pages`]): one selection for
    /// all of them, each selected cluster tagged with the pages it reaches.
    #[allow(clippy::too_many_arguments)]
    pub fn record_shadow_pages(
        &self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        pool: &GpuVirtualGeometryPool,
        instances: &[GpuVirtualInstance],
        view: VirtualGeometryView,
        slot: u32,
        casters: VirtualShadowCasters,
        request_pages: bool,
        profiler: Option<&mut crate::profiler::Profiler>,
    ) -> Result<VirtualGeometryTraversalDispatch, VirtualGeometryTraversalError> {
        if slot >= VIRTUAL_SHADOW_VIEW_SLOTS {
            return Err(VirtualGeometryTraversalError::ShadowViewSlotOutOfRange {
                slot,
                capacity: VIRTUAL_SHADOW_VIEW_SLOTS,
            });
        }
        let timestamp_writes = profiler.and_then(|profiler| {
            profiler.compute_pass_timestamp_writes("virtual_geometry_shadow_page_selection")
        });
        self.record_view(
            queue,
            encoder,
            pool,
            instances,
            view,
            None,
            timestamp_writes,
            1 + slot,
            VIEW_MODE_SHADOW
                | VIEW_MODE_PAGES
                | casters.view_mode()
                | if request_pages {
                    0
                } else {
                    VIEW_MODE_NO_FEEDBACK
                },
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn record_with_previous_hiz(
        &self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        pool: &GpuVirtualGeometryPool,
        instances: &[GpuVirtualInstance],
        view: VirtualGeometryView,
        hiz_frame: VirtualGeometryHiZFrame,
    ) -> Result<VirtualGeometryTraversalDispatch, VirtualGeometryTraversalError> {
        self.record_internal(queue, encoder, pool, instances, view, Some(hiz_frame), None)
    }

    pub(crate) fn record_with_previous_hiz_profiled(
        &self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        pool: &GpuVirtualGeometryPool,
        instances: &[GpuVirtualInstance],
        view: VirtualGeometryView,
        hiz_frame: VirtualGeometryHiZFrame,
        profiler: &mut crate::profiler::Profiler,
    ) -> Result<VirtualGeometryTraversalDispatch, VirtualGeometryTraversalError> {
        const LABEL: &str = "virtual_geometry_hierarchy_selection";
        if std::env::var_os("BLOOM_VG_LEVEL_TIMING").is_some() {
            return self.record_view(
                queue,
                encoder,
                pool,
                instances,
                view,
                Some(hiz_frame),
                None,
                0,
                0,
                Some(profiler),
            );
        }
        profiler.begin(LABEL);
        let timestamp_writes = profiler.compute_pass_timestamp_writes(LABEL);
        let result = self.record_internal(
            queue,
            encoder,
            pool,
            instances,
            view,
            Some(hiz_frame),
            timestamp_writes,
        );
        profiler.end(LABEL);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn record_internal(
        &self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        pool: &GpuVirtualGeometryPool,
        instances: &[GpuVirtualInstance],
        view: VirtualGeometryView,
        hiz_frame: Option<VirtualGeometryHiZFrame>,
        timestamp_writes: Option<gpu::ComputePassTimestampWrites<'_>>,
    ) -> Result<VirtualGeometryTraversalDispatch, VirtualGeometryTraversalError> {
        self.record_view(
            queue,
            encoder,
            pool,
            instances,
            view,
            hiz_frame,
            timestamp_writes,
            0,
            0,
            None,
        )
    }

    /// Slot 0 is the camera; a higher slot is a shadow view.
    #[allow(clippy::too_many_arguments)]
    fn record_view(
        &self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        pool: &GpuVirtualGeometryPool,
        instances: &[GpuVirtualInstance],
        view: VirtualGeometryView,
        hiz_frame: Option<VirtualGeometryHiZFrame>,
        timestamp_writes: Option<gpu::ComputePassTimestampWrites<'_>>,
        slot: u32,
        view_mode: u32,
        levels: Option<&mut crate::profiler::Profiler>,
    ) -> Result<VirtualGeometryTraversalDispatch, VirtualGeometryTraversalError> {
        let shadow = slot != 0;
        if pool.id() != self.pool_id {
            return Err(VirtualGeometryTraversalError::PoolMismatch);
        }
        validate_view(view)?;
        if instances.len() > self.config.max_instances as usize {
            return Err(VirtualGeometryTraversalError::TooManyInstances {
                requested: instances.len(),
                capacity: self.config.max_instances,
            });
        }

        let mut maximum_root_clusters = 0;
        let mut prepared_instances = Vec::with_capacity(instances.len());
        for instance in instances {
            validate_instance(*instance)?;
            let (root_start, root_count) = instance_root_span(pool, *instance)?;
            let mesh = pool.mesh_entry(instance.mesh_id())?;
            if mesh.flags & GPU_VIRTUAL_MESH_MATERIALS_BOUND == 0 {
                return Err(VirtualGeometryTraversalError::UnboundMaterials {
                    mesh: instance.mesh_id(),
                });
            }
            maximum_root_clusters = maximum_root_clusters.max(root_count);
            let mut prepared = *instance;
            prepared.set_root_span(root_start, root_count);
            prepared_instances.push(prepared);
        }
        let workgroups_x = maximum_root_clusters.div_ceil(WORKGROUP_SIZE);
        if workgroups_x > self.max_workgroups_per_dimension {
            return Err(VirtualGeometryTraversalError::DispatchLimitExceeded {
                requested: workgroups_x,
                maximum: self.max_workgroups_per_dimension,
            });
        }

        // Cleared in command order, not by a queue write: a frame can select
        // for several views (shadows, then the camera) one after another.
        // The feedback counters (requests, page uses) are cleared once a
        // frame: shadow views that write feedback append to the same tables
        // as the camera, which reads them back after its own selection.
        let shadow_feedback =
            shadow && view_mode & VIEW_MODE_NO_FEEDBACK == 0 && self.shadow_feedback_budget != 0;
        if self.feedback_open.get() {
            for (offset, bytes) in COUNTERS_BESIDES_FEEDBACK {
                encoder.clear_buffer(&self.counter_buffer, offset, Some(bytes));
            }
        } else {
            encoder.clear_buffer(
                &self.counter_buffer,
                0,
                Some(
                    std::mem::size_of::<GpuVirtualTraversalCounters>() as u64
                        + TRAVERSAL_QUEUE_HEADER_BYTES,
                ),
            );
        }
        if shadow_feedback {
            self.feedback_open.set(true);
        } else if !shadow {
            self.feedback_open.set(false);
        }
        let params = TraversalParams {
            planes: view.frustum_planes,
            view_projection: view.view_projection,
            camera_projection: [
                view.camera_position[0],
                view.camera_position[1],
                view.camera_position[2],
                view.projection_scale,
            ],
            thresholds: [
                view.target_error_pixels,
                1.0e-5,
                lateral_frustum_guard_w(view),
                0.0,
            ],
            dispatch: [
                instances.len() as u32,
                maximum_root_clusters,
                self.config.max_selected_clusters,
                if shadow_feedback {
                    self.shadow_feedback_budget
                        .min(self.config.max_page_requests)
                } else if shadow {
                    0
                } else {
                    self.config.max_page_requests
                },
            ],
            limits: [
                pool.config().max_hierarchy_levels,
                pool.config().max_clusters_per_group,
                self.queue_groups_per_level,
                view_mode,
            ],
        };
        let params_offset = u64::from(slot) * self.params_slot_bytes;
        queue.write_buffer(
            &self.params_buffer,
            params_offset,
            bytemuck::bytes_of(&params),
        );
        let fallback_hiz_frame = VirtualGeometryHiZFrame {
            frame_index: 0,
            view_projection: view.view_projection,
            view: identity_matrix(),
            render_extent: (1, 1),
            camera_cut: true,
        };
        let hiz_frame = hiz_frame.unwrap_or(fallback_hiz_frame);
        // A shadow view ignores the camera's occlusion history (the shader
        // checks the view mode), so it leaves the camera's HiZ setup alone.
        if !shadow {
            self.hiz.prepare_selection(
                queue,
                hiz_frame,
                hiz_frame.frame_index != 0 && self.hiz.history_valid_for(hiz_frame),
            );
        }

        if !prepared_instances.is_empty() {
            queue.write_buffer(
                &self.instance_buffer,
                0,
                bytemuck::cast_slice(&prepared_instances),
            );
        }
        if let (Some(profiler), true) = (levels, workgroups_x != 0 && !instances.is_empty()) {
            // Each dispatch in a pass of its own, timed (measurement only:
            // `BLOOM_VG_LEVEL_TIMING`).
            let queue_workgroups = queued_level_workgroups(self.queue_groups_per_level);
            for (level, pipeline) in std::iter::once(&self.pipeline)
                .chain(&self.queue_pipelines)
                .enumerate()
            {
                let label = LEVEL_LABELS[level.min(LEVEL_LABELS.len() - 1)];
                let timestamp_writes = profiler.compute_pass_timestamp_writes(label);
                let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.bind_group, &[params_offset as u32]);
                pass.set_bind_group(1, self.hiz.sample_bind_group(), &[]);
                if level == 0 {
                    pass.dispatch_workgroups(workgroups_x, instances.len() as u32, 1);
                } else {
                    pass.dispatch_workgroups(queue_workgroups, 1, 1);
                }
            }
        } else if workgroups_x != 0 && !instances.is_empty() {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("virtual_geometry_hierarchy_selection"),
                timestamp_writes,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[params_offset as u32]);
            pass.set_bind_group(1, self.hiz.sample_bind_group(), &[]);
            pass.dispatch_workgroups(workgroups_x, instances.len() as u32, 1);
            // Each level's dispatch covers the whole level; invocations past
            // the queued count return at once.
            let queue_workgroups = queued_level_workgroups(self.queue_groups_per_level);
            for pipeline in &self.queue_pipelines {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(queue_workgroups, 1, 1);
            }
        }

        Ok(VirtualGeometryTraversalDispatch {
            instance_count: instances.len() as u32,
            maximum_root_clusters,
            workgroups_x,
            workgroups_y: instances.len() as u32,
        })
    }

    pub(crate) fn previous_hiz_history_valid(&self, frame: VirtualGeometryHiZFrame) -> bool {
        self.hiz.history_valid_for(frame)
    }

    pub(crate) fn previous_hiz_contains(&self, instance: GpuVirtualInstance) -> bool {
        self.hiz.instance_was_captured(instance)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_previous_hiz_capture(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        source: &gpu::TextureView,
        source_size: (u32, u32),
        frame: VirtualGeometryHiZFrame,
        instances: &[GpuVirtualInstance],
    ) {
        self.hiz.record_capture(
            device,
            queue,
            encoder,
            source,
            source_size,
            frame,
            instances,
        );
    }

    pub(crate) fn after_submit_previous_hiz(&mut self) {
        self.hiz.after_submit();
    }

    pub(crate) fn invalidate_previous_hiz(&mut self, source_recreated: bool) {
        self.hiz.invalidate(source_recreated);
    }

    pub fn previous_hiz_telemetry(&self) -> super::GpuVirtualHiZTelemetry {
        self.hiz.telemetry()
    }

    pub const fn config(&self) -> GpuVirtualTraversalConfig {
        self.config
    }

    pub fn selected_buffer(&self) -> &gpu::Buffer {
        &self.selected_buffer
    }

    pub fn instance_buffer(&self) -> &gpu::Buffer {
        &self.instance_buffer
    }

    pub fn page_request_buffer(&self) -> &gpu::Buffer {
        &self.request_buffer
    }

    pub fn page_use_buffer(&self) -> &gpu::Buffer {
        &self.page_use_buffer
    }

    pub fn counter_buffer(&self) -> &gpu::Buffer {
        &self.counter_buffer
    }

    pub(super) const fn id(&self) -> u64 {
        self.id
    }

    pub(super) const fn pool_id(&self) -> u64 {
        self.pool_id
    }
}

fn binding(binding: u32, buffer: &gpu::Buffer) -> gpu::BindGroupEntry<'_> {
    gpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn create_layout(device: &gpu::Device) -> gpu::BindGroupLayout {
    let storage = |binding, read_only| gpu::BindGroupLayoutEntry {
        binding,
        visibility: gpu::ShaderStages::COMPUTE,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let mut entries = (0..8)
        .map(|binding| storage(binding, binding < 4))
        .collect::<Vec<_>>();
    entries.push(gpu::BindGroupLayoutEntry {
        binding: 8,
        visibility: gpu::ShaderStages::COMPUTE,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: gpu::BufferSize::new(std::mem::size_of::<TraversalParams>() as u64),
        },
        count: None,
    });
    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("virtual_geometry_traversal_layout"),
        entries: &entries,
    })
}

fn create_buffer(
    device: &gpu::Device,
    label: &'static str,
    size: u64,
    usage: gpu::BufferUsages,
) -> gpu::Buffer {
    device.create_buffer(&gpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// Counters, then the queue's per-level counts, then its items. With no queue
/// one item is still allocated so the shader's runtime array is never empty.
/// The queued levels' kernel: a workgroup a group
/// (`select_queued_groups_wide`), or with `BLOOM_VG_NARROW_QUEUE=1` an
/// invocation a group (`select_queued_groups`, the kernel before it), to
/// compare the two.
fn queue_entry_point() -> &'static str {
    static NARROW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *NARROW.get_or_init(|| {
        !cfg!(target_arch = "wasm32") && std::env::var_os("BLOOM_VG_NARROW_QUEUE").is_some()
    }) {
        "select_queued_groups"
    } else {
        "select_queued_groups_wide"
    }
}

/// Workgroups a queued level dispatches. The one-invocation kernel covers the
/// level's capacity; the workgroup-a-group kernel strides its workgroups over
/// the queue, and 256 of them (16,384 invocations) keep the GPU busy while an
/// empty level costs little.
fn queued_level_workgroups(queue_groups_per_level: u32) -> u32 {
    const WIDE_QUEUE_WORKGROUPS: u32 = 256;
    if queue_entry_point() == "select_queued_groups" {
        queue_groups_per_level.div_ceil(WORKGROUP_SIZE)
    } else {
        queue_groups_per_level.min(WIDE_QUEUE_WORKGROUPS)
    }
}

const fn traversal_counter_buffer_bytes(queue_groups_per_level: u32) -> u64 {
    let items = if queue_groups_per_level == 0 {
        1
    } else {
        TRAVERSAL_QUEUE_LEVELS as u64 * queue_groups_per_level as u64
    };
    std::mem::size_of::<GpuVirtualTraversalCounters>() as u64
        + TRAVERSAL_QUEUE_HEADER_BYTES
        + items * TRAVERSAL_QUEUE_ITEM_BYTES
}

const fn buffer_bytes<T>(records: u32) -> u64 {
    records as u64 * std::mem::size_of::<T>() as u64
}

fn validate_selector_config(
    device: &gpu::Device,
    config: GpuVirtualTraversalConfig,
) -> Result<(), VirtualGeometryTraversalError> {
    if config.max_instances == 0
        || config.max_selected_clusters == 0
        || config.max_page_requests == 0
    {
        return Err(VirtualGeometryTraversalError::InvalidConfig);
    }
    let limits = device.limits();
    if limits.max_storage_buffers_per_shader_stage < 8
        || limits.max_bind_groups < 2
        || limits.max_sampled_textures_per_shader_stage < VIRTUAL_HIZ_MIP_COUNT
        || limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE
        || limits.max_compute_workgroup_size_x < WORKGROUP_SIZE
        || limits.max_uniform_buffer_binding_size
            < (std::mem::size_of::<TraversalParams>() as u64)
                .max(VIRTUAL_HIZ_SELECTION_PARAMS_BYTES)
        || config.max_instances > limits.max_compute_workgroups_per_dimension
    {
        return Err(VirtualGeometryTraversalError::DeviceUnsupported);
    }
    for (resource, bytes) in [
        (
            "instance table",
            buffer_bytes::<GpuVirtualInstance>(config.max_instances),
        ),
        (
            "selected cluster table",
            buffer_bytes::<GpuSelectedVirtualCluster>(config.max_selected_clusters),
        ),
        (
            "page request table",
            buffer_bytes::<GpuVirtualPageRequest>(config.max_page_requests),
        ),
        (
            "page use table",
            buffer_bytes::<GpuVirtualPageUse>(config.max_page_requests),
        ),
    ] {
        if bytes > limits.max_buffer_size || bytes > limits.max_storage_buffer_binding_size {
            return Err(VirtualGeometryTraversalError::DeviceLimitExceeded {
                resource,
                requested_bytes: bytes,
                maximum_bytes: limits
                    .max_buffer_size
                    .min(limits.max_storage_buffer_binding_size),
            });
        }
    }
    Ok(())
}

fn validate_view(view: VirtualGeometryView) -> Result<(), VirtualGeometryTraversalError> {
    let finite = view
        .frustum_planes
        .iter()
        .flatten()
        .chain(view.view_projection.iter().flatten())
        .chain(view.camera_position.iter())
        .chain([view.projection_scale, view.target_error_pixels].iter())
        .all(|value| value.is_finite());
    if !finite || view.projection_scale <= 0.0 || view.target_error_pixels < 0.0 {
        return Err(VirtualGeometryTraversalError::InvalidView);
    }
    Ok(())
}

fn lateral_frustum_guard_w(view: VirtualGeometryView) -> f32 {
    const MINIMUM_GUARD_W: f32 = 1.0e-5;
    let near = view.frustum_planes[4];
    let near_normal = [near[0], near[1], near[2]];
    let near_normal_length = dot3(near_normal, near_normal).sqrt();
    let w_gradient = [
        view.view_projection[0][3],
        view.view_projection[1][3],
        view.view_projection[2][3],
    ];
    let w_gradient_length = dot3(w_gradient, w_gradient).sqrt();
    if near_normal_length <= MINIMUM_GUARD_W || w_gradient_length <= MINIMUM_GUARD_W {
        return MINIMUM_GUARD_W;
    }
    let camera_near_signed_distance =
        (dot3(near_normal, view.camera_position) + near[3]) / near_normal_length;
    (-camera_near_signed_distance * w_gradient_length).max(MINIMUM_GUARD_W)
}

fn validate_instance(instance: GpuVirtualInstance) -> Result<(), VirtualGeometryTraversalError> {
    let finite = instance
        .model
        .iter()
        .flatten()
        .chain(instance.normal_rows.iter().flatten())
        .chain(instance.previous_model.iter().flatten())
        .chain(instance.model_tint.iter())
        .all(|value| value.is_finite());
    let Some((expected_normal_rows, expected_cone_safe, expected_negative_determinant)) =
        normal_rows_and_cone_safety(instance.model)
    else {
        return Err(VirtualGeometryTraversalError::InvalidInstanceTransform {
            instance: instance.instance_id(),
        });
    };
    let expected_flags = (u32::from(expected_cone_safe) * INSTANCE_CONE_CULL_SAFE)
        | (u32::from(expected_negative_determinant) * INSTANCE_NEGATIVE_DETERMINANT);
    if !finite
        || instance.instance_info[0] & ID_SLOT_MASK == 0
        || instance.normal_rows != expected_normal_rows
        || instance.instance_info[2]
            & !(INSTANCE_PREVIOUS_HIZ_ELIGIBLE | INSTANCE_NO_SHADOW | INSTANCE_SHADOW_MOVING)
            != expected_flags
        || !finite_affine(instance.previous_model)
    {
        return Err(VirtualGeometryTraversalError::InvalidInstanceTransform {
            instance: instance.instance_id(),
        });
    }
    Ok(())
}

const fn identity_matrix() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn validate_source_mesh_filter(
    pool: &GpuVirtualGeometryPool,
    instance: GpuVirtualInstance,
) -> Result<(), VirtualGeometryTraversalError> {
    let mesh = instance.mesh_id();
    let archive = pool.asset(mesh)?.archive();
    match instance.source_mesh_index() {
        Some(source_mesh_index) => {
            if archive
                .clusters
                .iter()
                .any(|cluster| cluster.mesh_index == source_mesh_index)
            {
                Ok(())
            } else {
                Err(VirtualGeometryTraversalError::SourceMeshNotVirtual {
                    mesh,
                    source_mesh_index,
                })
            }
        }
        None => {
            let first_source_mesh = archive
                .clusters
                .first()
                .map(|cluster| cluster.mesh_index)
                .unwrap_or(0);
            if archive
                .clusters
                .iter()
                .any(|cluster| cluster.mesh_index != first_source_mesh)
            {
                Err(VirtualGeometryTraversalError::SourceMeshFilterRequired { mesh })
            } else {
                Ok(())
            }
        }
    }
}

fn instance_root_span(
    pool: &GpuVirtualGeometryPool,
    instance: GpuVirtualInstance,
) -> Result<(u32, u32), VirtualGeometryTraversalError> {
    validate_source_mesh_filter(pool, instance)?;
    let mesh = pool.mesh_entry(instance.mesh_id())?;
    match instance.source_mesh_index() {
        Some(source_mesh_index) => {
            let span = pool
                .asset(instance.mesh_id())?
                .source_root_span(source_mesh_index)
                .ok_or(VirtualGeometryTraversalError::SourceMeshNotVirtual {
                    mesh: instance.mesh_id(),
                    source_mesh_index,
                })?;
            Ok((span.start, span.end - span.start))
        }
        None => Ok((0, mesh.root_cluster_count)),
    }
}

#[cfg(test)]
#[path = "traversal_cpu_reference.rs"]
mod cpu_reference;
#[cfg(test)]
pub(super) use cpu_reference::select_cpu_reference;

#[cfg(test)]
#[path = "traversal_shader_tests.rs"]
mod shader_tests;
