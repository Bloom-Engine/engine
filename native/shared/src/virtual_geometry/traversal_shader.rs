//! WGSL for the GPU virtual-geometry hierarchy traversal. Split from traversal.rs.

pub(super) const TRAVERSAL_SHADER: &str = r#"
const NO_RELATION: u32 = 0xffffffffu;
const ALL_SOURCE_MESHES: u32 = 0xffffffffu;
// Keep private per-invocation storage bounded tightly enough to remain in fast
// GPU local storage. Overflow retains the complete resident parent, so this is
// a quality fallback rather than a coverage failure.
const TRAVERSAL_GROUP_STACK_CAPACITY: u32 = 32u;
// Breadth-first hand-off. A group's children go to the shared queue of the
// next level and are each walked by their own invocation in the next
// dispatch, so one large mesh is no longer walked by a single invocation.
// PASS_LEVEL is rewritten per pipeline; the last level walks depth-first.
const TRAVERSAL_QUEUE_LEVELS: u32 = 12u;
const PASS_LEVEL: u32 = 0u;
const QUEUE_COUNT_MASK: u32 = 0xfffffu;
const QUEUE_DEPTH_SHIFT: u32 = 20u;
const VIRTUAL_CLUSTER_UNIFORM_CHILD_RANGE: u32 = 0x08000000u;
const VIRTUAL_CLUSTER_UNIFORM_GROUP_BOUNDS: u32 = 0x04000000u;
const INSTANCE_CONE_CULL_SAFE: u32 = 1u;
const INSTANCE_PREVIOUS_HIZ_ELIGIBLE: u32 = 4u;
const INSTANCE_NO_SHADOW: u32 = 8u;
const INSTANCE_SHADOW_MOVING: u32 = 16u;
// params.limits.w: what kind of view this selection is for, and for a shadow
// view whether it takes only the instances that hold still or only movers.
const VIEW_MODE_SHADOW: u32 = 1u;
const VIEW_MODE_STATIC_ONLY: u32 = 2u;
const VIEW_MODE_MOVING_ONLY: u32 = 4u;
// A light's whole shadow cube in one view: culled against the light's reach,
// error by the distance along the nearest cube axis, and every selected
// cluster tagged with the faces it can reach (selected flags bits 20-25,
// +X -X +Y -Y +Z -Z). The face's slope and near distance ride in
// view_projection[0].x and [1].y, unused by this mode otherwise.
const VIEW_MODE_CUBE: u32 = 8u;
const CUBE_FACE_SHIFT: u32 = 20u;
// Several pages of one orthographic map in one view: view_projection maps
// to the page grid (x and y in pages), the planes cull to the pages' union,
// and every selected cluster carries the range of pages it reaches (selected
// flags bits 4-23: first and last column, first and last row, 5 bits each).
// How far a page reaches past its square (its border, in pages) rides in
// camera_projection.x, unused by this mode otherwise.
const VIEW_MODE_PAGES: u32 = 32u;
const PAGE_RANGE_SHIFT: u32 = 4u;
const PAGE_GRID_LAST: f32 = 31.0;

struct GpuVirtualMeshEntry {
    mesh_id: u32,
    page_table_base: u32,
    page_count: u32,
    cluster_table_base: u32,
    cluster_count: u32,
    root_cluster_count: u32,
    page_stride_bytes: u32,
    vertex_encoding: u32,
    format_version: u32,
    flags: u32,
    reserved: vec2<u32>,
};
struct GpuVirtualPageEntry {
    slot_plus_one: u32,
    payload_bytes: u32,
    mesh_id: u32,
    flags: u32,
};
struct GpuVirtualClusterEntry {
    aabb_min_error: vec4<f32>,
    aabb_max_radius: vec4<f32>,
    sphere: vec4<f32>,
    normal_cone: vec4<f32>,
    identity: vec4<u32>,
    page_lod_counts: vec4<u32>,
    payload: vec4<u32>,
    relations: vec4<u32>,
};
struct GpuVirtualInstance {
    model: mat4x4<f32>,
    normal_rows: array<vec4<f32>, 3>,
    instance_info: vec4<u32>,
    root_span: vec4<u32>,
    previous_model: mat4x4<f32>,
    model_tint: vec4<f32>,
};
struct GpuSelectedVirtualCluster {
    mesh_id: u32,
    instance_index: u32,
    cluster_table_index: u32,
    physical_page_base: u32,
    lod_level: u32,
    triangle_count: u32,
    material_id: u32,
    flags: u32,
};
struct GpuVirtualPageRequest {
    mesh_id: u32,
    page_index: u32,
    priority_bits: u32,
    source_cluster: u32,
};
struct GpuVirtualPageUse {
    mesh_id: u32,
    source_cluster: u32,
    priority_bits: u32,
};
struct MeshTable { records: array<GpuVirtualMeshEntry>, };
struct PageTable { records: array<GpuVirtualPageEntry>, };
struct ClusterTable { records: array<GpuVirtualClusterEntry>, };
struct InstanceTable { records: array<GpuVirtualInstance>, };
struct SelectedTable { records: array<GpuSelectedVirtualCluster>, };
struct RequestTable { records: array<GpuVirtualPageRequest>, };
struct PageUseTable { records: array<GpuVirtualPageUse>, };
struct TraversalCounters {
    selected_count: atomic<u32>,
    page_request_count: atomic<u32>,
    visible_groups: atomic<u32>,
    frustum_culled_groups: atomic<u32>,
    cone_culled_clusters: atomic<u32>,
    refined_groups: atomic<u32>,
    fallback_groups: atomic<u32>,
    missing_current_pages: atomic<u32>,
    selected_overflow: atomic<u32>,
    request_overflow: atomic<u32>,
    invalid_records: atomic<u32>,
    depth_limit_fallbacks: atomic<u32>,
    occlusion_culled_groups: atomic<u32>,
    occlusion_uncertain_groups: atomic<u32>,
    page_use_count: atomic<u32>,
    page_use_overflow: atomic<u32>,
    // Groups queued for each level this frame, then the queued groups:
    // (instance, first cluster, count | depth << 20, priority bits). Level l
    // owns the slice [l * capacity, (l + 1) * capacity); capacity is
    // params.limits.z. A count may exceed the capacity; readers clamp.
    queue_counts: array<atomic<u32>, 12>,
    queue: array<vec4<u32>>,
};
struct TraversalParams {
    planes: array<vec4<f32>, 6>,
    view_projection: mat4x4<f32>,
    camera_projection: vec4<f32>,
    thresholds: vec4<f32>,
    dispatch: vec4<u32>,
    limits: vec4<u32>,
};
struct WorldSphere {
    center: vec3<f32>,
    radius: f32,
};
struct HiZParams {
    previous_view_projection: mat4x4<f32>,
    previous_view: mat4x4<f32>,
    current_view_projection: mat4x4<f32>,
    current_view: mat4x4<f32>,
    extent: vec4<u32>,
    thresholds: vec4<f32>,
};
struct ProjectedBounds {
    uv_min: vec2<f32>,
    uv_max: vec2<f32>,
    nearest_depth: f32,
    valid: u32,
};

@group(0) @binding(0) var<storage, read> meshes: MeshTable;
@group(0) @binding(1) var<storage, read> pages: PageTable;
@group(0) @binding(2) var<storage, read> clusters: ClusterTable;
@group(0) @binding(3) var<storage, read> instances: InstanceTable;
@group(0) @binding(4) var<storage, read_write> selected: SelectedTable;
@group(0) @binding(5) var<storage, read_write> requests: RequestTable;
@group(0) @binding(6) var<storage, read_write> counters: TraversalCounters;
@group(0) @binding(7) var<storage, read_write> page_uses: PageUseTable;
@group(0) @binding(8) var<uniform> params: TraversalParams;
@group(1) @binding(0) var<uniform> hiz_params: HiZParams;
@group(1) @binding(1) var hiz_0: texture_2d<f32>;
@group(1) @binding(2) var hiz_1: texture_2d<f32>;
@group(1) @binding(3) var hiz_2: texture_2d<f32>;
@group(1) @binding(4) var hiz_3: texture_2d<f32>;
@group(1) @binding(5) var hiz_4: texture_2d<f32>;
@group(1) @binding(6) var hiz_5: texture_2d<f32>;
@group(1) @binding(7) var hiz_6: texture_2d<f32>;
@group(1) @binding(8) var hiz_7: texture_2d<f32>;
@group(1) @binding(9) var hiz_8: texture_2d<f32>;

fn valid_cluster(mesh: GpuVirtualMeshEntry, local_index: u32) -> bool {
    return local_index < mesh.cluster_count
        && mesh.cluster_table_base + local_index < arrayLength(&clusters.records);
}

fn valid_page(mesh: GpuVirtualMeshEntry, local_index: u32) -> bool {
    return local_index < mesh.page_count
        && mesh.page_table_base + local_index < arrayLength(&pages.records);
}

fn scale_bound(model: mat4x4<f32>) -> f32 {
    let c0 = model[0].xyz;
    let c1 = model[1].xyz;
    let c2 = model[2].xyz;
    let g0 = vec3<f32>(dot(c0, c0), dot(c0, c1), dot(c0, c2));
    let g1 = vec3<f32>(g0.y, dot(c1, c1), dot(c1, c2));
    let g2 = vec3<f32>(g0.z, g1.z, dot(c2, c2));
    let eigen_upper = max(
        dot(abs(g0), vec3<f32>(1.0)),
        max(dot(abs(g1), vec3<f32>(1.0)), dot(abs(g2), vec3<f32>(1.0)))
    );
    return sqrt(max(eigen_upper, 0.0));
}

fn world_sphere(
    cluster: GpuVirtualClusterEntry,
    instance: GpuVirtualInstance,
    scale: f32,
) -> WorldSphere {
    return WorldSphere(
        (instance.model * vec4<f32>(cluster.sphere.xyz, 1.0)).xyz,
        cluster.aabb_max_radius.w * scale
    );
}

fn project_hiz_bounds(
    local_min: vec3<f32>,
    local_max: vec3<f32>,
    model: mat4x4<f32>,
    view_projection: mat4x4<f32>,
    view: mat4x4<f32>,
) -> ProjectedBounds {
    var uv_min = vec2<f32>(1.0e30);
    var uv_max = vec2<f32>(-1.0e30);
    var nearest_depth = 1.0e30;
    for (var corner = 0u; corner < 8u; corner++) {
        let local = vec3<f32>(
            select(local_min.x, local_max.x, (corner & 1u) != 0u),
            select(local_min.y, local_max.y, (corner & 2u) != 0u),
            select(local_min.z, local_max.z, (corner & 4u) != 0u)
        );
        let world = model * vec4<f32>(local, 1.0);
        let clip = view_projection * world;
        if (clip.w <= 0.05 || clip.w != clip.w || any(abs(clip.xyz) > vec3<f32>(1.0e30))) {
            return ProjectedBounds(uv_min, uv_max, 0.0, 0u);
        }
        let ndc = clip.xy / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        uv_min = min(uv_min, uv);
        uv_max = max(uv_max, uv);
        nearest_depth = min(nearest_depth, -(view * world).z);
    }
    if (nearest_depth != nearest_depth || nearest_depth <= 0.0) {
        return ProjectedBounds(uv_min, uv_max, nearest_depth, 0u);
    }
    return ProjectedBounds(uv_min, uv_max, nearest_depth, 1u);
}

fn hiz_depth(mip: u32, coordinate: vec2<i32>) -> f32 {
    switch mip {
        case 0u: { return textureLoad(hiz_0, coordinate, 0).r; }
        case 1u: { return textureLoad(hiz_1, coordinate, 0).r; }
        case 2u: { return textureLoad(hiz_2, coordinate, 0).r; }
        case 3u: { return textureLoad(hiz_3, coordinate, 0).r; }
        case 4u: { return textureLoad(hiz_4, coordinate, 0).r; }
        case 5u: { return textureLoad(hiz_5, coordinate, 0).r; }
        case 6u: { return textureLoad(hiz_6, coordinate, 0).r; }
        case 7u: { return textureLoad(hiz_7, coordinate, 0).r; }
        default: { return textureLoad(hiz_8, coordinate, 0).r; }
    }
}

// 0 = proven occluded, 1 = sampled and visible, 2 = uncertain/visible.
fn previous_hiz_group_result(
    local_min: vec3<f32>,
    local_max: vec3<f32>,
    instance: GpuVirtualInstance,
) -> u32 {
    if (hiz_params.extent.w == 0u
        || (instance.instance_info.z & INSTANCE_PREVIOUS_HIZ_ELIGIBLE) == 0u) {
        return 2u;
    }
    let previous = project_hiz_bounds(
        local_min,
        local_max,
        instance.previous_model,
        hiz_params.previous_view_projection,
        hiz_params.previous_view
    );
    let current = project_hiz_bounds(
        local_min,
        local_max,
        instance.model,
        hiz_params.current_view_projection,
        hiz_params.current_view
    );
    if (previous.valid == 0u || current.valid == 0u) { return 2u; }
    if (previous.uv_max.x <= 0.0 || previous.uv_min.x >= 1.0
        || previous.uv_max.y <= 0.0 || previous.uv_min.y >= 1.0
        || current.uv_max.x <= 0.0 || current.uv_min.x >= 1.0
        || current.uv_max.y <= 0.0 || current.uv_min.y >= 1.0) {
        return 2u;
    }
    let minimum_delta = abs(previous.uv_min - current.uv_min);
    let maximum_delta = abs(previous.uv_max - current.uv_max);
    let screen_delta = max(
        max(minimum_delta.x, minimum_delta.y),
        max(maximum_delta.x, maximum_delta.y)
    );
    if (screen_delta > max(hiz_params.thresholds.x, hiz_params.thresholds.y)) {
        return 2u;
    }

    let expansion = hiz_params.thresholds.xy * 2.0;
    let uv_min = clamp(min(previous.uv_min, current.uv_min) - expansion, vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_max = clamp(max(previous.uv_max, current.uv_max) + expansion, vec2<f32>(0.0), vec2<f32>(1.0));
    let base_span = max(
        (uv_max.x - uv_min.x) * f32(hiz_params.extent.x),
        (uv_max.y - uv_min.y) * f32(hiz_params.extent.y)
    );
    var mip = 0u;
    var span = base_span;
    while (span > 2.0 && mip + 1u < hiz_params.extent.z) {
        span *= 0.5;
        mip++;
    }
    let divisor = 1u << mip;
    let dimensions = max(
        vec2<u32>(1u),
        (hiz_params.extent.xy + vec2<u32>(divisor - 1u)) / divisor
    );
    let maximum_coordinate = vec2<i32>(dimensions - vec2<u32>(1u));
    let first = clamp(vec2<i32>(floor(uv_min * vec2<f32>(dimensions))), vec2<i32>(0), maximum_coordinate);
    let last = clamp(vec2<i32>(floor(uv_max * vec2<f32>(dimensions))), vec2<i32>(0), maximum_coordinate);
    var maximum_depth = 0.0;
    for (var y = first.y; y <= last.y; y++) {
        for (var x = first.x; x <= last.x; x++) {
            maximum_depth = max(maximum_depth, hiz_depth(mip, vec2<i32>(x, y)));
        }
    }
    let nearest_depth = min(previous.nearest_depth, current.nearest_depth);
    let occluded = nearest_depth
        > maximum_depth * (1.0 + hiz_params.thresholds.z) + hiz_params.thresholds.w;
    return select(1u, 0u, occluded);
}

fn cluster_frustum_outside_mask(
    cluster: GpuVirtualClusterEntry,
    instance: GpuVirtualInstance,
    sphere: WorldSphere,
) -> u32 {
    let local_center = (cluster.aabb_min_error.xyz + cluster.aabb_max_radius.xyz) * 0.5;
    let local_extent = (cluster.aabb_max_radius.xyz - cluster.aabb_min_error.xyz) * 0.5;
    let world_center = (instance.model * vec4<f32>(local_center, 1.0)).xyz;
    var outside_mask = 0u;
    for (var plane_index = 0u; plane_index < 6u; plane_index++) {
        let plane = params.planes[plane_index];
        let projected_radius = dot(
            abs(vec3<f32>(
                dot(plane.xyz, instance.model[0].xyz),
                dot(plane.xyz, instance.model[1].xyz),
                dot(plane.xyz, instance.model[2].xyz)
            )),
            local_extent
        );
        if (dot(plane.xyz, world_center) + plane.w < -projected_radius) {
            outside_mask |= 1u << plane_index;
        }
    }
    if (cube_view()) {
        return outside_mask;
    }
    let clip = params.view_projection * vec4<f32>(sphere.center, 1.0);
    let w_gradient = vec3<f32>(
        params.view_projection[0].w,
        params.view_projection[1].w,
        params.view_projection[2].w
    );
    let nearest_w = clip.w - sphere.radius * length(w_gradient);
    if (nearest_w <= params.thresholds.z) {
        outside_mask &= 0x30u;
    }
    return outside_mask;
}

fn projected_error(
    cluster: GpuVirtualClusterEntry,
    sphere: WorldSphere,
    scale: f32,
) -> f32 {
    let world_error = cluster.aabb_min_error.w * scale;
    if (world_error <= 0.0) {
        return 0.0;
    }
    if (cube_view()) {
        // A cube face's w is the distance along its axis, the largest
        // component of the offset from the light for a point in that face.
        let offset = abs(sphere.center - params.camera_projection.xyz);
        let nearest = max(max(offset.x, offset.y), offset.z) - sphere.radius;
        return world_error * params.camera_projection.w
            / max(nearest, params.view_projection[1].y);
    }
    let clip = params.view_projection * vec4<f32>(sphere.center, 1.0);
    let clip_w_gradient = vec3<f32>(
        params.view_projection[0].w,
        params.view_projection[1].w,
        params.view_projection[2].w
    );
    let nearest_w = clip.w - sphere.radius * length(clip_w_gradient);
    // Preserve refinement at the near plane without collapsing every
    // near-intersecting group onto one source-order tie.
    return world_error * params.camera_projection.w / max(nearest_w, params.thresholds.z);
}

// A shadow view (a sun cascade, a light's face) draws both faces of every
// caster, as the ordinary shadow pipelines do, and has no camera history.
fn shadow_view() -> bool {
    return (params.limits.w & VIEW_MODE_SHADOW) != 0u;
}

fn cube_view() -> bool {
    return (params.limits.w & VIEW_MODE_CUBE) != 0u;
}

fn pages_view() -> bool {
    return (params.limits.w & VIEW_MODE_PAGES) != 0u;
}

// The pages of the grid a world sphere can reach: page i spans
// i - reach .. i + 1 + reach, so the sphere reaches columns
// ceil(x - r - 1) ..= floor(x + r), with r widened by the reach.
fn page_range(sphere: WorldSphere) -> u32 {
    let grid = params.view_projection * vec4<f32>(sphere.center, 1.0);
    let reach = params.camera_projection.x + 1.0e-3;
    let rx = sphere.radius * length(vec3<f32>(
        params.view_projection[0].x,
        params.view_projection[1].x,
        params.view_projection[2].x
    )) + reach;
    let ry = sphere.radius * length(vec3<f32>(
        params.view_projection[0].y,
        params.view_projection[1].y,
        params.view_projection[2].y
    )) + reach;
    let x0 = u32(clamp(ceil(grid.x - rx - 1.0), 0.0, PAGE_GRID_LAST));
    let x1 = u32(clamp(floor(grid.x + rx), 0.0, PAGE_GRID_LAST));
    let y0 = u32(clamp(ceil(grid.y - ry - 1.0), 0.0, PAGE_GRID_LAST));
    let y1 = u32(clamp(floor(grid.y + ry), 0.0, PAGE_GRID_LAST));
    return x0 | (x1 << 5u) | (y0 << 10u) | (y1 << 15u);
}

// The cube faces a world sphere can reach: per face, inside all four side
// planes of its pyramid (x * slope >= |y| and >= |z| for +X), widened by the
// radius.
fn cube_face_mask(sphere: WorldSphere) -> u32 {
    let c = sphere.center - params.camera_projection.xyz;
    let slope = params.view_projection[0].x;
    let reach = -sphere.radius * sqrt(slope * slope + 1.0);
    var mask = 0u;
    for (var axis = 0u; axis < 3u; axis++) {
        let along = c[axis];
        let a = c[(axis + 1u) % 3u];
        let b = c[(axis + 2u) % 3u];
        for (var side = 0u; side < 2u; side++) {
            let d = select(along, -along, side == 1u) * slope;
            if (d - a >= reach && d + a >= reach && d - b >= reach && d + b >= reach) {
                mask |= 1u << (axis * 2u + side);
            }
        }
    }
    return mask;
}

fn cone_culled(
    cluster: GpuVirtualClusterEntry,
    instance: GpuVirtualInstance,
    sphere: WorldSphere,
) -> bool {
    let cutoff = cluster.normal_cone.w;
    if (cutoff <= 0.0 || (instance.instance_info.z & INSTANCE_CONE_CULL_SAFE) == 0u
        || shadow_view()) {
        return false;
    }
    var axis = vec3<f32>(
        dot(instance.normal_rows[0].xyz, cluster.normal_cone.xyz),
        dot(instance.normal_rows[1].xyz, cluster.normal_cone.xyz),
        dot(instance.normal_rows[2].xyz, cluster.normal_cone.xyz)
    );
    let axis_length = length(axis);
    let to_camera = params.camera_projection.xyz - sphere.center;
    let distance = length(to_camera);
    if (axis_length <= 1.0e-8 || distance <= sphere.radius || distance <= 1.0e-8) {
        return false;
    }
    axis /= axis_length;
    let view_direction = to_camera / distance;
    let sin_theta = sqrt(max(1.0 - cutoff * cutoff, 0.0));
    let sin_phi = clamp(sphere.radius / distance, 0.0, 1.0);
    let cos_phi = sqrt(max(1.0 - sin_phi * sin_phi, 0.0));
    let conservative_threshold = -(sin_theta * cos_phi + cutoff * sin_phi);
    return dot(axis, view_direction) <= conservative_threshold;
}

fn cluster_is_resident(mesh: GpuVirtualMeshEntry, local_cluster: u32) -> bool {
    if (!valid_cluster(mesh, local_cluster)) {
        return false;
    }
    let cluster = clusters.records[mesh.cluster_table_base + local_cluster];
    let page_index = cluster.page_lod_counts.x;
    if (!valid_page(mesh, page_index)) {
        return false;
    }
    let page = pages.records[mesh.page_table_base + page_index];
    return page.slot_plus_one != 0u && page.mesh_id == mesh.mesh_id && (page.flags & 1u) != 0u;
}

fn group_is_resident(mesh: GpuVirtualMeshEntry, first: u32, count: u32) -> bool {
    for (var offset = 0u; offset < count; offset++) {
        if (!cluster_is_resident(mesh, first + offset)) {
            return false;
        }
    }
    return true;
}

fn emit_missing_requests(
    mesh: GpuVirtualMeshEntry,
    first: u32,
    count: u32,
    priority_bits: u32,
) {
    if (shadow_view()) {
        emit_shadow_request(mesh, first, count, priority_bits);
        return;
    }
    // One request per missing group: the streamer loads a group whole from
    // any page of it (its key is the group's first cluster), so the first
    // missing page says it all. Asking for every missing page, with a scan
    // of the group for repeats, cost the camera most of its selection time
    // low over dense ground (12.6 ms on the 10M scene at the low class).
    for (var offset = 0u; offset < count; offset++) {
        let local_cluster = first + offset;
        if (!valid_cluster(mesh, local_cluster)) {
            atomicAdd(&counters.invalid_records, 1u);
            continue;
        }
        let cluster = clusters.records[mesh.cluster_table_base + local_cluster];
        let page_index = cluster.page_lod_counts.x;
        if (!valid_page(mesh, page_index)) {
            atomicAdd(&counters.invalid_records, 1u);
            continue;
        }
        let page = pages.records[mesh.page_table_base + page_index];
        if (page.slot_plus_one != 0u && page.mesh_id == mesh.mesh_id && (page.flags & 1u) != 0u) {
            continue;
        }
        let output_index = atomicAdd(&counters.page_request_count, 1u);
        if (output_index < params.dispatch.w) {
            requests.records[output_index] = GpuVirtualPageRequest(
                mesh.mesh_id,
                page_index,
                priority_bits,
                first
            );
        } else {
            atomicAdd(&counters.request_overflow, 1u);
        }
        return;
    }
}

// The head of the request table a frame's shadow views share: up to
// params.dispatch.w records, ahead of the camera's, which follow (feedback
// counters are cleared once a frame, not per view). A shadow view asks for
// one page per missing group (the streamer loads whole groups from any of
// their pages), skips the work once the budget is spent, and never counts as
// overflow; a slot claimed past the budget by a racing invocation is written
// empty (mesh 0, which the streamer ignores), so the camera's records that
// follow stay contiguous.
fn shadow_feedback_slot(index: u32) -> bool {
    return index < params.dispatch.w;
}

fn emit_shadow_request(
    mesh: GpuVirtualMeshEntry,
    first: u32,
    count: u32,
    priority_bits: u32,
) {
    if (atomicLoad(&counters.page_request_count) >= params.dispatch.w) {
        return;
    }
    for (var offset = 0u; offset < count; offset++) {
        let local_cluster = first + offset;
        if (!valid_cluster(mesh, local_cluster)) {
            continue;
        }
        let page_index = clusters.records[mesh.cluster_table_base + local_cluster].page_lod_counts.x;
        if (!valid_page(mesh, page_index)) {
            continue;
        }
        let page = pages.records[mesh.page_table_base + page_index];
        if (page.slot_plus_one != 0u && page.mesh_id == mesh.mesh_id && (page.flags & 1u) != 0u) {
            continue;
        }
        let output_index = atomicAdd(&counters.page_request_count, 1u);
        if (shadow_feedback_slot(output_index)) {
            requests.records[output_index] =
                GpuVirtualPageRequest(mesh.mesh_id, page_index, priority_bits, first);
        } else if (output_index < arrayLength(&requests.records)) {
            requests.records[output_index] = GpuVirtualPageRequest(0u, 0u, 0u, 0u);
        }
        return;
    }
}

fn select_group(
    mesh: GpuVirtualMeshEntry,
    instance_index: u32,
    instance: GpuVirtualInstance,
    first: u32,
    count: u32,
    scale: f32,
    priority_bits: u32,
) {
    record_page_use(mesh, first, priority_bits);
    for (var offset = 0u; offset < count; offset++) {
        select_cluster(mesh, instance_index, instance, first + offset, scale, priority_bits);
    }
}

fn record_page_use(mesh: GpuVirtualMeshEntry, first: u32, priority_bits: u32) {
    // One final group identifies the entire selected hierarchy path. The CPU
    // owns the validated archive metadata and protects this group plus every
    // ancestor, avoiding an atomic feedback write for every intermediate group.
    // (Not for a shadow view: as with requests, its feedback is not read.)
    if (!shadow_view()) {
        let page_use_index = atomicAdd(&counters.page_use_count, 1u);
        if (page_use_index < params.dispatch.w) {
            page_uses.records[page_use_index] = GpuVirtualPageUse(
                mesh.mesh_id,
                first,
                priority_bits
            );
        } else {
            atomicAdd(&counters.page_use_overflow, 1u);
        }
    } else if (atomicLoad(&counters.page_use_count) < params.dispatch.w) {
        // A shadow view protects what it draws from eviction too, within the
        // same budget (see emit_shadow_request).
        let page_use_index = atomicAdd(&counters.page_use_count, 1u);
        if (shadow_feedback_slot(page_use_index)) {
            page_uses.records[page_use_index] = GpuVirtualPageUse(mesh.mesh_id, first, priority_bits);
        } else if (page_use_index < arrayLength(&page_uses.records)) {
            page_uses.records[page_use_index] = GpuVirtualPageUse(0u, 0u, 0u);
        }
    }
}

// Cull, check and emit one cluster of a selected group.
fn select_cluster(
    mesh: GpuVirtualMeshEntry,
    instance_index: u32,
    instance: GpuVirtualInstance,
    local_cluster: u32,
    scale: f32,
    priority_bits: u32,
) {
    if (!valid_cluster(mesh, local_cluster)) {
        atomicAdd(&counters.invalid_records, 1u);
        return;
    }
    let cluster = clusters.records[mesh.cluster_table_base + local_cluster];
    let sphere = world_sphere(cluster, instance, scale);
    if (cluster_frustum_outside_mask(cluster, instance, sphere) != 0u) {
        return;
    }
    if (cone_culled(cluster, instance, sphere)) {
        atomicAdd(&counters.cone_culled_clusters, 1u);
        return;
    }
    let page_index = cluster.page_lod_counts.x;
    if (!valid_page(mesh, page_index)) {
        atomicAdd(&counters.invalid_records, 1u);
        return;
    }
    let page = pages.records[mesh.page_table_base + page_index];
    if (page.slot_plus_one == 0u || page.mesh_id != mesh.mesh_id || (page.flags & 1u) == 0u) {
        atomicAdd(&counters.missing_current_pages, 1u);
        emit_missing_requests(mesh, local_cluster, 1u, priority_bits);
        return;
    }
    var face_bits = 0u;
    if (cube_view()) {
        face_bits = cube_face_mask(sphere) << CUBE_FACE_SHIFT;
    } else if (pages_view()) {
        face_bits = page_range(sphere) << PAGE_RANGE_SHIFT;
    }
    let output_index = atomicAdd(&counters.selected_count, 1u);
    if (output_index < params.dispatch.z) {
        selected.records[output_index] = GpuSelectedVirtualCluster(
            mesh.mesh_id,
            instance_index,
            mesh.cluster_table_base + local_cluster,
            (page.slot_plus_one - 1u) * mesh.page_stride_bytes,
            cluster.page_lod_counts.y,
            cluster.page_lod_counts.w,
            cluster.identity.z,
            (cluster.identity.w
                & ~(VIRTUAL_CLUSTER_UNIFORM_CHILD_RANGE | VIRTUAL_CLUSTER_UNIFORM_GROUP_BOUNDS))
                | (mesh.vertex_encoding << 28u)
                | face_bits
        );
    } else {
        atomicAdd(&counters.selected_overflow, 1u);
    }
}

@compute @workgroup_size(64)
fn select_virtual_clusters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let instance_index = gid.y;
    let root_ordinal = gid.x;
    if (instance_index >= params.dispatch.x || root_ordinal >= params.dispatch.y) {
        return;
    }
    if (instance_index >= arrayLength(&instances.records)) {
        atomicAdd(&counters.invalid_records, 1u);
        return;
    }
    let instance = instances.records[instance_index];
    if (root_ordinal >= instance.root_span.y) {
        return;
    }
    if (shadow_view()) {
        let flags = instance.instance_info.z;
        let moving = (flags & INSTANCE_SHADOW_MOVING) != 0u;
        if ((flags & INSTANCE_NO_SHADOW) != 0u
            || (moving && (params.limits.w & VIEW_MODE_STATIC_ONLY) != 0u)
            || (!moving && (params.limits.w & VIEW_MODE_MOVING_ONLY) != 0u)) {
            return;
        }
    }
    let root_index = instance.root_span.x + root_ordinal;
    let descriptor_index = instance.instance_info.x & 0xfffffu;
    if (descriptor_index == 0u || descriptor_index - 1u >= arrayLength(&meshes.records)) {
        atomicAdd(&counters.invalid_records, 1u);
        return;
    }
    let mesh = meshes.records[descriptor_index - 1u];
    if (mesh.mesh_id != instance.instance_info.x || root_index >= mesh.root_cluster_count) {
        return;
    }
    if (!valid_cluster(mesh, root_index)) {
        atomicAdd(&counters.invalid_records, 1u);
        return;
    }

    let root = clusters.records[mesh.cluster_table_base + root_index];
    let source_mesh_filter = instance.instance_info.w;
    if (source_mesh_filter != ALL_SOURCE_MESHES && root.identity.x != source_mesh_filter) {
        return;
    }
    var root_group_first = root_index;
    var root_group_count = 1u;
    if (root.relations.w != 0u && valid_cluster(mesh, root.relations.z)) {
        let first_child = clusters.records[mesh.cluster_table_base + root.relations.z];
        if (first_child.relations.x != NO_RELATION && first_child.relations.y != 0u) {
            root_group_first = first_child.relations.x;
            root_group_count = first_child.relations.y;
        }
    }
    if (root_index != root_group_first) {
        return;
    }
    traverse_groups(
        mesh,
        instance_index,
        instance,
        root_group_first,
        root_group_count,
        bitcast<u32>(1.0e30),
        0u,
        0u,
        params.limits.z != 0u
    );
}

// Queue every child group of one refined group for `level`, all or none.
// Returns false when the level is full; the caller then walks them itself.
fn queue_reserve(level: u32, group_count: u32) -> u32 {
    let capacity = params.limits.z;
    let first = atomicAdd(&counters.queue_counts[level], group_count);
    if (first + group_count > capacity || first + group_count < first) {
        // The reservation cannot be returned (others may have reserved after
        // it): blank the part of it that exists so no reader walks garbage.
        for (var slot = first; slot < min(first + group_count, capacity); slot++) {
            counters.queue[level * capacity + slot] = vec4<u32>(0u);
        }
        return NO_RELATION;
    }
    return level * capacity + first;
}

// Walk one group and everything below it. With `spill`, child groups are
// handed to the queue of `spill_level` instead of this invocation's stack.
fn traverse_groups(
    mesh: GpuVirtualMeshEntry,
    instance_index: u32,
    instance: GpuVirtualInstance,
    first_group: u32,
    first_group_count: u32,
    first_priority_bits: u32,
    first_depth: u32,
    spill_level: u32,
    spill: bool,
) {
    // Hierarchies branch whenever one coarse group replaces several lower
    // atomic ranges. A bounded depth-first stack follows every branch in this
    // invocation. Stack overflow fails closed to the complete resident parent,
    // preserving coverage without another pass or allocation.
    var group_stack: array<vec4<u32>, TRAVERSAL_GROUP_STACK_CAPACITY>;
    group_stack[0] = vec4<u32>(first_group, first_group_count, first_priority_bits, first_depth);
    traverse_stack(mesh, instance_index, instance, &group_stack, 1u, spill_level, spill);
}

// Walk the groups on `group_stack` (`initial_count` of them) and everything
// below them, depth-first in this invocation.
fn traverse_stack(
    mesh: GpuVirtualMeshEntry,
    instance_index: u32,
    instance: GpuVirtualInstance,
    group_stack: ptr<function, array<vec4<u32>, TRAVERSAL_GROUP_STACK_CAPACITY>>,
    initial_count: u32,
    spill_level: u32,
    spill: bool,
) {
    let scale = scale_bound(instance.model);
    var stack_count = initial_count;
    loop {
        if (stack_count == 0u) {
            break;
        }
        stack_count -= 1u;
        let pending = (*group_stack)[stack_count];
        let group_first = pending.x;
        let group_count = pending.y;
        let group_priority_bits = pending.z;
        let depth = pending.w;
        if (depth >= params.limits.x) {
            atomicAdd(&counters.depth_limit_fallbacks, 1u);
            select_group(
                mesh,
                instance_index,
                instance,
                group_first,
                group_count,
                scale,
                group_priority_bits
            );
            continue;
        }
        if (group_count == 0u || group_count > params.limits.y
            || group_first + group_count > mesh.cluster_count) {
            atomicAdd(&counters.invalid_records, 1u);
            continue;
        }

        var common_outside_mask = 0x3fu;
        var has_intersecting_cluster = false;
        let occlusion_test = hiz_params.extent.w != 0u && !shadow_view();
        var occlusion_visible = !occlusion_test;
        var occlusion_uncertain = false;
        var intersecting_error = 0.0;
        var group_error = 0.0;
        var intersecting_min = vec3<f32>(1.0e30);
        var intersecting_max = vec3<f32>(-1.0e30);
        // A group whose clusters share bounds and error is judged from its
        // first cluster: the others would only repeat the same numbers.
        var judged_count = group_count;
        if (valid_cluster(mesh, group_first)
            && (clusters.records[mesh.cluster_table_base + group_first].identity.w
                & VIRTUAL_CLUSTER_UNIFORM_GROUP_BOUNDS) != 0u) {
            judged_count = 1u;
        }
        for (var offset = 0u; offset < judged_count; offset++) {
            let local_cluster = group_first + offset;
            if (!valid_cluster(mesh, local_cluster)) {
                atomicAdd(&counters.invalid_records, 1u);
                continue;
            }
            let cluster = clusters.records[mesh.cluster_table_base + local_cluster];
            let sphere = world_sphere(cluster, instance, scale);
            let outside_mask = cluster_frustum_outside_mask(cluster, instance, sphere);
            let error = projected_error(cluster, sphere, scale);
            common_outside_mask &= outside_mask;
            group_error = max(group_error, error);
            if (outside_mask == 0u) {
                has_intersecting_cluster = true;
                intersecting_error = max(intersecting_error, error);
                intersecting_min = min(intersecting_min, cluster.aabb_min_error.xyz);
                intersecting_max = max(intersecting_max, cluster.aabb_max_radius.xyz);
            }
        }
        if (common_outside_mask != 0u) {
            atomicAdd(&counters.frustum_culled_groups, 1u);
            continue;
        }
        let maximum_error = select(group_error, intersecting_error, has_intersecting_cluster);
        let refinement_priority_bits = bitcast<u32>(max(maximum_error, 0.0));
        if (occlusion_test) {
            if (has_intersecting_cluster) {
                let hiz_result = previous_hiz_group_result(
                    intersecting_min,
                    intersecting_max,
                    instance
                );
                occlusion_visible = hiz_result != 0u;
                occlusion_uncertain = hiz_result == 2u;
            } else {
                occlusion_visible = true;
                occlusion_uncertain = true;
            }
        }
        if (!occlusion_visible) {
            atomicAdd(&counters.occlusion_culled_groups, 1u);
            continue;
        }
        if (occlusion_uncertain) {
            atomicAdd(&counters.occlusion_uncertain_groups, 1u);
        }
        atomicAdd(&counters.visible_groups, 1u);
        let first_cluster = clusters.records[mesh.cluster_table_base + group_first];
        let uniform_child_range =
            (first_cluster.identity.w & VIRTUAL_CLUSTER_UNIFORM_CHILD_RANGE) != 0u;
        var child_group_count = 0u;
        var previous_child_first = NO_RELATION;
        var previous_child_count = 0u;
        var has_children = false;
        var has_terminal_clusters = false;
        var children_valid = true;
        var children_resident = true;
        if (uniform_child_range) {
            let child_first = first_cluster.relations.z;
            let child_count = first_cluster.relations.w;
            if (child_first == NO_RELATION || child_count == 0u) {
                has_terminal_clusters = true;
            } else if (child_count > params.limits.y
                || child_first + child_count > mesh.cluster_count) {
                children_valid = false;
            } else {
                has_children = true;
                child_group_count += 1u;
                children_resident = group_is_resident(mesh, child_first, child_count);
                previous_child_first = child_first;
                previous_child_count = child_count;
            }
        } else {
            for (var offset = 0u; offset < group_count; offset++) {
                let cluster = clusters.records[mesh.cluster_table_base + group_first + offset];
                let child_first = cluster.relations.z;
                let child_count = cluster.relations.w;
                if (child_first == NO_RELATION || child_count == 0u) {
                    has_terminal_clusters = true;
                    continue;
                }
                has_children = true;
                if (child_count > params.limits.y
                    || child_first + child_count > mesh.cluster_count) {
                    children_valid = false;
                    continue;
                }
                if (child_first != previous_child_first || child_count != previous_child_count) {
                    child_group_count += 1u;
                    children_resident = children_resident
                        && group_is_resident(mesh, child_first, child_count);
                    previous_child_first = child_first;
                    previous_child_count = child_count;
                }
            }
        }
        if (!children_valid || (has_children && has_terminal_clusters)) {
            atomicAdd(&counters.invalid_records, 1u);
            select_group(
                mesh,
                instance_index,
                instance,
                group_first,
                group_count,
                scale,
                group_priority_bits
            );
            continue;
        }
        let wants_refinement = maximum_error > params.thresholds.x && has_children;
        if (!wants_refinement) {
            select_group(
                mesh,
                instance_index,
                instance,
                group_first,
                group_count,
                scale,
                group_priority_bits
            );
            continue;
        }
        if (!children_resident) {
            atomicAdd(&counters.fallback_groups, 1u);
            if (uniform_child_range) {
                emit_missing_requests(
                    mesh,
                    first_cluster.relations.z,
                    first_cluster.relations.w,
                    refinement_priority_bits
                );
            } else {
                previous_child_first = NO_RELATION;
                previous_child_count = 0u;
                for (var offset = 0u; offset < group_count; offset++) {
                    let cluster = clusters.records[mesh.cluster_table_base + group_first + offset];
                    let child_first = cluster.relations.z;
                    let child_count = cluster.relations.w;
                    if (child_first != NO_RELATION && child_count != 0u
                        && (child_first != previous_child_first
                            || child_count != previous_child_count)) {
                        emit_missing_requests(
                            mesh,
                            child_first,
                            child_count,
                            refinement_priority_bits
                        );
                        previous_child_first = child_first;
                        previous_child_count = child_count;
                    }
                }
            }
            select_group(
                mesh,
                instance_index,
                instance,
                group_first,
                group_count,
                scale,
                group_priority_bits
            );
            continue;
        }
        var queue_slot = NO_RELATION;
        if (spill && depth + 1u < params.limits.x) {
            queue_slot = queue_reserve(spill_level, child_group_count);
        }
        if (queue_slot != NO_RELATION) {
            atomicAdd(&counters.refined_groups, 1u);
            let packed_depth = (depth + 1u) << QUEUE_DEPTH_SHIFT;
            if (uniform_child_range) {
                counters.queue[queue_slot] = vec4<u32>(
                    instance_index,
                    first_cluster.relations.z,
                    first_cluster.relations.w | packed_depth,
                    refinement_priority_bits
                );
            } else {
                previous_child_first = NO_RELATION;
                previous_child_count = 0u;
                for (var offset = 0u; offset < group_count; offset++) {
                    let cluster = clusters.records[mesh.cluster_table_base + group_first + offset];
                    let child_first = cluster.relations.z;
                    let child_count = cluster.relations.w;
                    if (child_first != NO_RELATION && child_count != 0u
                        && (child_first != previous_child_first
                            || child_count != previous_child_count)) {
                        counters.queue[queue_slot] = vec4<u32>(
                            instance_index,
                            child_first,
                            child_count | packed_depth,
                            refinement_priority_bits
                        );
                        queue_slot += 1u;
                        previous_child_first = child_first;
                        previous_child_count = child_count;
                    }
                }
            }
            continue;
        }
        if (stack_count + child_group_count > TRAVERSAL_GROUP_STACK_CAPACITY) {
            atomicAdd(&counters.depth_limit_fallbacks, 1u);
            select_group(
                mesh,
                instance_index,
                instance,
                group_first,
                group_count,
                scale,
                group_priority_bits
            );
            continue;
        }
        atomicAdd(&counters.refined_groups, 1u);
        if (uniform_child_range) {
            (*group_stack)[stack_count] = vec4<u32>(
                first_cluster.relations.z,
                first_cluster.relations.w,
                refinement_priority_bits,
                depth + 1u
            );
            stack_count += 1u;
        } else {
            previous_child_first = NO_RELATION;
            previous_child_count = 0u;
            for (var offset = 0u; offset < group_count; offset++) {
                let cluster = clusters.records[mesh.cluster_table_base + group_first + offset];
                let child_first = cluster.relations.z;
                let child_count = cluster.relations.w;
                if (child_first != NO_RELATION && child_count != 0u
                    && (child_first != previous_child_first
                        || child_count != previous_child_count)) {
                    (*group_stack)[stack_count] = vec4<u32>(
                        child_first,
                        child_count,
                        refinement_priority_bits,
                        depth + 1u
                    );
                    stack_count += 1u;
                    previous_child_first = child_first;
                    previous_child_count = child_count;
                }
            }
        }
    }
}

// One invocation per group queued for PASS_LEVEL. Its children go to the
// next level's queue, or, on the last level, are walked here depth-first.
@compute @workgroup_size(64)
fn select_queued_groups(@builtin(global_invocation_id) gid: vec3<u32>) {
    let capacity = params.limits.z;
    let queued = min(atomicLoad(&counters.queue_counts[PASS_LEVEL]), capacity);
    if (gid.x >= queued) {
        return;
    }
    let item = counters.queue[PASS_LEVEL * capacity + gid.x];
    let group_count = item.z & QUEUE_COUNT_MASK;
    if (group_count == 0u) {
        return;
    }
    let instance_index = item.x;
    if (instance_index >= params.dispatch.x || instance_index >= arrayLength(&instances.records)) {
        atomicAdd(&counters.invalid_records, 1u);
        return;
    }
    let instance = instances.records[instance_index];
    let descriptor_index = instance.instance_info.x & 0xfffffu;
    if (descriptor_index == 0u || descriptor_index - 1u >= arrayLength(&meshes.records)) {
        atomicAdd(&counters.invalid_records, 1u);
        return;
    }
    let mesh = meshes.records[descriptor_index - 1u];
    if (mesh.mesh_id != instance.instance_info.x) {
        return;
    }
    traverse_groups(
        mesh,
        instance_index,
        instance,
        item.y,
        group_count,
        item.w,
        item.z >> QUEUE_DEPTH_SHIFT,
        PASS_LEVEL + 1u,
        PASS_LEVEL + 1u < TRAVERSAL_QUEUE_LEVELS
    );
}

// ---------------------------------------------------------------------------
// Queued levels, one workgroup a group. A group of a few hundred clusters
// walked by one invocation (select_queued_groups) keeps the GPU mostly idle:
// a level holds a few hundred groups, so a few hundred invocations each loop
// over hundreds of clusters. Here the 64 invocations of a workgroup share one
// group: they judge its clusters, scan its children, check their residency
// and emit its clusters in parallel, and the group's decision is made once
// from workgroup reductions. Workgroups stride over the level's queue. The
// counters and the output are those of select_queued_groups (the CPU
// reference checks both); only the order of records differs. Rare paths (a
// full queue, the depth limit, more than WIDE_CHILD_GROUPS child groups) fall
// back to the one-invocation walk in invocation 0.

const WIDE_LANES: u32 = 64u;
const WIDE_CHILD_GROUPS: u32 = 64u;
// wide_plan.x: what the group needs after its item is read
const WIDE_SKIP: u32 = 0u;
const WIDE_JUDGE: u32 = 1u;
const WIDE_SELECT: u32 = 2u;
const WIDE_CHECK_RESIDENCY: u32 = 3u;
// wide_child_flags
const WIDE_HAS_CHILDREN: u32 = 1u;
const WIDE_HAS_TERMINAL: u32 = 2u;
const WIDE_CHILD_INVALID: u32 = 4u;
const WIDE_CHILD_OVERFLOW: u32 = 8u;
const WIDE_CHILD_MISSING: u32 = 16u;

var<workgroup> wide_queued: u32;
var<workgroup> wide_item: vec4<u32>;
// x: WIDE_* step, y: clusters to judge (child groups to check after
// wide_decide), z: uniform child range (0/1), w: refinement priority
var<workgroup> wide_plan: vec4<u32>;
var<workgroup> wide_outside: atomic<u32>;
var<workgroup> wide_group_error: atomic<u32>;
var<workgroup> wide_intersecting_error: atomic<u32>;
var<workgroup> wide_has_intersecting: atomic<u32>;
var<workgroup> wide_bounds: array<atomic<u32>, 6>;
var<workgroup> wide_invalid: atomic<u32>;
var<workgroup> wide_child_flags: atomic<u32>;
var<workgroup> wide_child_count: atomic<u32>;
var<workgroup> wide_children: array<vec2<u32>, WIDE_CHILD_GROUPS>;

// Floats as unsigned integers of the same order, for atomicMin/atomicMax.
fn wide_ordered(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    return select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

fn wide_unordered(ordered: u32) -> f32 {
    return bitcast<f32>(select(~ordered, ordered & 0x7fffffffu, (ordered & 0x80000000u) != 0u));
}

// The mesh of an instance, as select_queued_groups finds it; mesh_id 0 when
// there is none.
fn wide_mesh(instance: GpuVirtualInstance) -> GpuVirtualMeshEntry {
    var mesh: GpuVirtualMeshEntry;
    mesh.mesh_id = 0u;
    let descriptor_index = instance.instance_info.x & 0xfffffu;
    if (descriptor_index == 0u || descriptor_index - 1u >= arrayLength(&meshes.records)) {
        return mesh;
    }
    return meshes.records[descriptor_index - 1u];
}

fn wide_select_group(
    mesh: GpuVirtualMeshEntry,
    instance_index: u32,
    instance: GpuVirtualInstance,
    first: u32,
    count: u32,
    scale: f32,
    priority_bits: u32,
    lane: u32,
) {
    if (lane == 0u) {
        record_page_use(mesh, first, priority_bits);
    }
    for (var offset = lane; offset < count; offset += WIDE_LANES) {
        select_cluster(mesh, instance_index, instance, first + offset, scale, priority_bits);
    }
}

// Invocation 0: read the queued item and decide what the group needs first.
fn wide_begin(item_index: u32) {
    let item = counters.queue[PASS_LEVEL * params.limits.z + item_index];
    wide_item = item;
    wide_plan = vec4<u32>(WIDE_SKIP, 0u, 0u, 0u);
    atomicStore(&wide_outside, 0x3fu);
    atomicStore(&wide_group_error, wide_ordered(0.0));
    atomicStore(&wide_intersecting_error, wide_ordered(0.0));
    atomicStore(&wide_has_intersecting, 0u);
    for (var axis = 0u; axis < 3u; axis++) {
        atomicStore(&wide_bounds[axis], 0xffffffffu);
        atomicStore(&wide_bounds[axis + 3u], 0u);
    }
    atomicStore(&wide_invalid, 0u);
    atomicStore(&wide_child_flags, 0u);
    atomicStore(&wide_child_count, 0u);
    let group_count = item.z & QUEUE_COUNT_MASK;
    if (group_count == 0u) {
        return;
    }
    let instance_index = item.x;
    if (instance_index >= params.dispatch.x || instance_index >= arrayLength(&instances.records)) {
        atomicAdd(&counters.invalid_records, 1u);
        return;
    }
    let instance = instances.records[instance_index];
    let descriptor_index = instance.instance_info.x & 0xfffffu;
    if (descriptor_index == 0u || descriptor_index - 1u >= arrayLength(&meshes.records)) {
        atomicAdd(&counters.invalid_records, 1u);
        return;
    }
    let mesh = meshes.records[descriptor_index - 1u];
    if (mesh.mesh_id != instance.instance_info.x) {
        return;
    }
    let group_first = item.y;
    let depth = item.z >> QUEUE_DEPTH_SHIFT;
    if (depth >= params.limits.x) {
        atomicAdd(&counters.depth_limit_fallbacks, 1u);
        wide_plan = vec4<u32>(WIDE_SELECT, 0u, 0u, 0u);
        return;
    }
    if (group_count > params.limits.y || group_first + group_count > mesh.cluster_count) {
        atomicAdd(&counters.invalid_records, 1u);
        return;
    }
    var judged_count = group_count;
    if (valid_cluster(mesh, group_first)
        && (clusters.records[mesh.cluster_table_base + group_first].identity.w
            & VIRTUAL_CLUSTER_UNIFORM_GROUP_BOUNDS) != 0u) {
        judged_count = 1u;
    }
    let first_cluster = clusters.records[mesh.cluster_table_base + group_first];
    let uniform_child_range =
        (first_cluster.identity.w & VIRTUAL_CLUSTER_UNIFORM_CHILD_RANGE) != 0u;
    if (uniform_child_range) {
        let child_first = first_cluster.relations.z;
        let child_count = first_cluster.relations.w;
        if (child_first == NO_RELATION || child_count == 0u) {
            atomicStore(&wide_child_flags, WIDE_HAS_TERMINAL);
        } else if (child_count > params.limits.y
            || child_first + child_count > mesh.cluster_count) {
            atomicStore(&wide_child_flags, WIDE_HAS_CHILDREN | WIDE_CHILD_INVALID);
        } else {
            atomicStore(&wide_child_flags, WIDE_HAS_CHILDREN);
            atomicStore(&wide_child_count, 1u);
            wide_children[0] = vec2<u32>(child_first, child_count);
        }
    }
    wide_plan = vec4<u32>(WIDE_JUDGE, judged_count, u32(uniform_child_range), 0u);
}

// One lane's share of judging the group and scanning its children.
fn wide_judge(
    mesh: GpuVirtualMeshEntry,
    instance: GpuVirtualInstance,
    scale: f32,
    group_first: u32,
    group_count: u32,
    plan: vec4<u32>,
    lane: u32,
) {
    for (var offset = lane; offset < plan.y; offset += WIDE_LANES) {
        let local_cluster = group_first + offset;
        if (!valid_cluster(mesh, local_cluster)) {
            atomicAdd(&wide_invalid, 1u);
            continue;
        }
        let cluster = clusters.records[mesh.cluster_table_base + local_cluster];
        let sphere = world_sphere(cluster, instance, scale);
        let outside_mask = cluster_frustum_outside_mask(cluster, instance, sphere);
        let error = wide_ordered(projected_error(cluster, sphere, scale));
        atomicAnd(&wide_outside, outside_mask);
        atomicMax(&wide_group_error, error);
        if (outside_mask == 0u) {
            atomicStore(&wide_has_intersecting, 1u);
            atomicMax(&wide_intersecting_error, error);
            for (var axis = 0u; axis < 3u; axis++) {
                atomicMin(&wide_bounds[axis], wide_ordered(cluster.aabb_min_error[axis]));
                atomicMax(&wide_bounds[axis + 3u], wide_ordered(cluster.aabb_max_radius[axis]));
            }
        }
    }
    if (plan.z != 0u) {
        return;
    }
    // Distinct child ranges: a cluster starts one where its range differs
    // from the cluster before it. (A group mixing terminal clusters, or with
    // an invalid range, is invalid as a whole, so "before it" is enough.)
    for (var offset = lane; offset < group_count; offset += WIDE_LANES) {
        let cluster = clusters.records[mesh.cluster_table_base + group_first + offset];
        let child_first = cluster.relations.z;
        let child_count = cluster.relations.w;
        if (child_first == NO_RELATION || child_count == 0u) {
            atomicOr(&wide_child_flags, WIDE_HAS_TERMINAL);
            continue;
        }
        atomicOr(&wide_child_flags, WIDE_HAS_CHILDREN);
        if (child_count > params.limits.y || child_first + child_count > mesh.cluster_count) {
            atomicOr(&wide_child_flags, WIDE_CHILD_INVALID);
            continue;
        }
        var starts = offset == 0u;
        if (!starts) {
            let before = clusters.records[mesh.cluster_table_base + group_first + offset - 1u];
            starts = before.relations.z != child_first || before.relations.w != child_count;
        }
        if (starts) {
            let slot = atomicAdd(&wide_child_count, 1u);
            if (slot < WIDE_CHILD_GROUPS) {
                wide_children[slot] = vec2<u32>(child_first, child_count);
            } else {
                atomicOr(&wide_child_flags, WIDE_CHILD_OVERFLOW);
            }
        }
    }
}

// Invocation 0, after judging: cull, count, and decide the group's fate.
// Returns the next step (WIDE_SKIP, WIDE_SELECT or WIDE_CHECK_RESIDENCY).
fn wide_decide(
    mesh: GpuVirtualMeshEntry,
    instance_index: u32,
    instance: GpuVirtualInstance,
    item: vec4<u32>,
) -> u32 {
    let group_first = item.y;
    let group_count = item.z & QUEUE_COUNT_MASK;
    let depth = item.z >> QUEUE_DEPTH_SHIFT;
    let flags = atomicLoad(&wide_child_flags);
    if ((flags & WIDE_CHILD_OVERFLOW) != 0u) {
        // Too many child groups to hold: the one-invocation walk, from the
        // start (nothing of this group has been counted yet).
        traverse_groups(
            mesh,
            instance_index,
            instance,
            group_first,
            group_count,
            item.w,
            depth,
            PASS_LEVEL + 1u,
            PASS_LEVEL + 1u < TRAVERSAL_QUEUE_LEVELS
        );
        return WIDE_SKIP;
    }
    let invalid = atomicLoad(&wide_invalid);
    if (invalid != 0u) {
        atomicAdd(&counters.invalid_records, invalid);
    }
    if (atomicLoad(&wide_outside) != 0u) {
        atomicAdd(&counters.frustum_culled_groups, 1u);
        return WIDE_SKIP;
    }
    let has_intersecting_cluster = atomicLoad(&wide_has_intersecting) != 0u;
    let maximum_error = wide_unordered(select(
        atomicLoad(&wide_group_error),
        atomicLoad(&wide_intersecting_error),
        has_intersecting_cluster
    ));
    let occlusion_test = hiz_params.extent.w != 0u && !shadow_view();
    var occlusion_visible = !occlusion_test;
    var occlusion_uncertain = false;
    if (occlusion_test) {
        if (has_intersecting_cluster) {
            let hiz_result = previous_hiz_group_result(
                vec3<f32>(
                    wide_unordered(atomicLoad(&wide_bounds[0])),
                    wide_unordered(atomicLoad(&wide_bounds[1])),
                    wide_unordered(atomicLoad(&wide_bounds[2]))
                ),
                vec3<f32>(
                    wide_unordered(atomicLoad(&wide_bounds[3])),
                    wide_unordered(atomicLoad(&wide_bounds[4])),
                    wide_unordered(atomicLoad(&wide_bounds[5]))
                ),
                instance
            );
            occlusion_visible = hiz_result != 0u;
            occlusion_uncertain = hiz_result == 2u;
        } else {
            occlusion_visible = true;
            occlusion_uncertain = true;
        }
    }
    if (!occlusion_visible) {
        atomicAdd(&counters.occlusion_culled_groups, 1u);
        return WIDE_SKIP;
    }
    if (occlusion_uncertain) {
        atomicAdd(&counters.occlusion_uncertain_groups, 1u);
    }
    atomicAdd(&counters.visible_groups, 1u);
    let has_children = (flags & WIDE_HAS_CHILDREN) != 0u;
    if ((flags & WIDE_CHILD_INVALID) != 0u
        || (has_children && (flags & WIDE_HAS_TERMINAL) != 0u)) {
        atomicAdd(&counters.invalid_records, 1u);
        return WIDE_SELECT;
    }
    if (!(maximum_error > params.thresholds.x && has_children)) {
        return WIDE_SELECT;
    }
    // Refinement wanted: the children's residency decides. wide_plan.y
    // carries how many child groups to check, .w their priority.
    wide_plan.y = min(atomicLoad(&wide_child_count), WIDE_CHILD_GROUPS);
    wide_plan.w = bitcast<u32>(max(maximum_error, 0.0));
    return WIDE_CHECK_RESIDENCY;
}

// Invocation 0, after the residency check: ask for missing children and
// select the group, or queue its children (or walk them here when the queue
// is full or the depth limit is near). Returns WIDE_SELECT or WIDE_SKIP.
fn wide_refine(
    mesh: GpuVirtualMeshEntry,
    instance_index: u32,
    instance: GpuVirtualInstance,
    item: vec4<u32>,
    refinement_priority_bits: u32,
) -> u32 {
    let depth = item.z >> QUEUE_DEPTH_SHIFT;
    let child_group_count = min(atomicLoad(&wide_child_count), WIDE_CHILD_GROUPS);
    if ((atomicLoad(&wide_child_flags) & WIDE_CHILD_MISSING) != 0u) {
        atomicAdd(&counters.fallback_groups, 1u);
        for (var child = 0u; child < child_group_count; child++) {
            emit_missing_requests(
                mesh,
                wide_children[child].x,
                wide_children[child].y,
                refinement_priority_bits
            );
        }
        return WIDE_SELECT;
    }
    let spill = PASS_LEVEL + 1u < TRAVERSAL_QUEUE_LEVELS;
    var queue_slot = NO_RELATION;
    if (spill && depth + 1u < params.limits.x) {
        queue_slot = queue_reserve(PASS_LEVEL + 1u, child_group_count);
    }
    if (queue_slot != NO_RELATION) {
        atomicAdd(&counters.refined_groups, 1u);
        let packed_depth = (depth + 1u) << QUEUE_DEPTH_SHIFT;
        for (var child = 0u; child < child_group_count; child++) {
            counters.queue[queue_slot + child] = vec4<u32>(
                instance_index,
                wide_children[child].x,
                wide_children[child].y | packed_depth,
                refinement_priority_bits
            );
        }
        return WIDE_SKIP;
    }
    if (child_group_count > TRAVERSAL_GROUP_STACK_CAPACITY) {
        atomicAdd(&counters.depth_limit_fallbacks, 1u);
        return WIDE_SELECT;
    }
    atomicAdd(&counters.refined_groups, 1u);
    var group_stack: array<vec4<u32>, TRAVERSAL_GROUP_STACK_CAPACITY>;
    for (var child = 0u; child < child_group_count; child++) {
        group_stack[child] = vec4<u32>(
            wide_children[child].x,
            wide_children[child].y,
            refinement_priority_bits,
            depth + 1u
        );
    }
    traverse_stack(
        mesh,
        instance_index,
        instance,
        &group_stack,
        child_group_count,
        PASS_LEVEL + 1u,
        spill
    );
    return WIDE_SKIP;
}

@compute @workgroup_size(64)
fn select_queued_groups_wide(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(num_workgroups) workgroups: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if (lane == 0u) {
        wide_queued = min(atomicLoad(&counters.queue_counts[PASS_LEVEL]), params.limits.z);
    }
    let queued = workgroupUniformLoad(&wide_queued);
    for (var item_index = workgroup.x; item_index < queued; item_index += workgroups.x) {
        // Every lane is done with the last group's shared state.
        workgroupBarrier();
        if (lane == 0u) {
            wide_begin(item_index);
        }
        let plan = workgroupUniformLoad(&wide_plan);
        if (plan.x == WIDE_SKIP) {
            continue;
        }
        let item = workgroupUniformLoad(&wide_item);
        let instance_index = item.x;
        let instance = instances.records[instance_index];
        let mesh = wide_mesh(instance);
        let scale = scale_bound(instance.model);
        let group_first = item.y;
        let group_count = item.z & QUEUE_COUNT_MASK;
        var step = plan.x;
        if (step == WIDE_JUDGE) {
            wide_judge(mesh, instance, scale, group_first, group_count, plan, lane);
            workgroupBarrier();
            if (lane == 0u) {
                wide_plan.x = wide_decide(mesh, instance_index, instance, item);
            }
            let decided = workgroupUniformLoad(&wide_plan);
            step = decided.x;
            if (step == WIDE_CHECK_RESIDENCY) {
                for (var child = 0u; child < decided.y; child++) {
                    let range = wide_children[child];
                    for (var offset = lane; offset < range.y; offset += WIDE_LANES) {
                        if (!cluster_is_resident(mesh, range.x + offset)) {
                            atomicOr(&wide_child_flags, WIDE_CHILD_MISSING);
                        }
                    }
                }
                workgroupBarrier();
                if (lane == 0u) {
                    wide_plan.x = wide_refine(mesh, instance_index, instance, item, decided.w);
                }
                step = workgroupUniformLoad(&wide_plan).x;
            }
        }
        if (step == WIDE_SELECT) {
            wide_select_group(
                mesh,
                instance_index,
                instance,
                group_first,
                group_count,
                scale,
                item.w,
                lane
            );
        }
    }
}
"#;
