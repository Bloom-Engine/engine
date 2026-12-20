//! The CPU reference for the GPU hierarchy selection: the same walk,
//! judged and emitted on the CPU, which the parity tests compare the
//! selector's output against. Test-only.

use super::*;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(in crate::virtual_geometry) struct CpuTraversalResult {
    pub selected: Vec<GpuSelectedVirtualCluster>,
    pub requests: Vec<GpuVirtualPageRequest>,
    pub counters: GpuVirtualTraversalCounters,
}

pub(in crate::virtual_geometry) fn select_cpu_reference(
    pool: &GpuVirtualGeometryPool,
    config: GpuVirtualTraversalConfig,
    instances: &[GpuVirtualInstance],
    view: VirtualGeometryView,
) -> Result<CpuTraversalResult, VirtualGeometryTraversalError> {
    validate_view(view)?;
    if instances.len() > config.max_instances as usize {
        return Err(VirtualGeometryTraversalError::TooManyInstances {
            requested: instances.len(),
            capacity: config.max_instances,
        });
    }
    let mut result = CpuTraversalResult::default();
    for (instance_index, instance) in instances.iter().enumerate() {
        validate_instance(*instance)?;
        let (root_start, root_count) = instance_root_span(pool, *instance)?;
        let mesh_id = instance.mesh_id();
        let mesh_entry = pool.mesh_entry(mesh_id)?;
        if mesh_entry.flags & GPU_VIRTUAL_MESH_MATERIALS_BOUND == 0 {
            return Err(VirtualGeometryTraversalError::UnboundMaterials { mesh: mesh_id });
        }
        let archive = pool.asset(mesh_id)?.archive();
        for root_index in root_start..root_start + root_count {
            let root = &archive.clusters[root_index as usize];
            if instance
                .source_mesh_index()
                .is_some_and(|source_mesh| root.mesh_index != source_mesh)
            {
                continue;
            }
            let (mut group_first, mut group_count) = (root_index, 1u32);
            if root.child_count != 0 {
                let first_child = &archive.clusters[root.first_child as usize];
                if first_child.parent != bloom_geometry_format::NO_RELATION
                    && first_child.parent_count != 0
                {
                    group_first = first_child.parent;
                    group_count = first_child.parent_count;
                }
            }
            if root_index != group_first {
                continue;
            }

            let scale = cpu_scale_bound(instance.model);
            // A cooked group can replace several independently refinable child
            // ranges. Keep those branches on a bounded local stack instead of
            // following the first sibling's child range and silently dropping
            // every other branch.
            //
            // The GPU hands a refined group's children to the next level's
            // queue, where each is walked by an invocation of its own with
            // an empty stack; only below the last queued level do children
            // share one invocation's stack. `invocations` models that: an
            // entry is one invocation's first group, the level it spills to,
            // and whether it may spill at all.
            let queue_enabled =
                pool.config().max_clusters_per_group <= TRAVERSAL_QUEUE_MAX_GROUP_CLUSTERS;
            let mut invocations = std::collections::VecDeque::from([(
                group_first,
                group_count,
                1.0e30f32.to_bits(),
                0u32,
                0u32,
                queue_enabled,
            )]);
            while let Some((first, count, priority_bits, first_depth, spill_level, spill)) =
                invocations.pop_front()
            {
                let mut stack = vec![(first, count, priority_bits, first_depth)];
                while let Some((group_first, group_count, group_priority_bits, depth)) = stack.pop()
                {
                    if depth >= pool.config().max_hierarchy_levels {
                        result.counters.depth_limit_fallbacks += 1;
                        cpu_select_group(
                            pool,
                            config,
                            mesh_id,
                            instance_index as u32,
                            *instance,
                            group_first,
                            group_count,
                            scale,
                            view,
                            group_priority_bits,
                            &mut result,
                        )?;
                        continue;
                    }
                    let range = group_first as usize..(group_first + group_count) as usize;
                    let mut common_outside_mask = (1u32 << view.frustum_planes.len()) - 1;
                    let mut intersecting_error = 0.0f32;
                    let mut group_error = 0.0f32;
                    let mut has_intersecting_cluster = false;
                    for cluster in &archive.clusters[range.clone()] {
                        let sphere = cpu_world_sphere(cluster, *instance, scale);
                        let outside_mask =
                            cpu_cluster_frustum_outside_mask(cluster, *instance, sphere, view);
                        let error = cpu_projected_error(cluster, sphere, scale, view);
                        common_outside_mask &= outside_mask;
                        group_error = group_error.max(error);
                        if outside_mask == 0 {
                            has_intersecting_cluster = true;
                            intersecting_error = intersecting_error.max(error);
                        }
                    }
                    if common_outside_mask != 0 {
                        result.counters.frustum_culled_groups += 1;
                        continue;
                    }
                    let maximum_error = if has_intersecting_cluster {
                        intersecting_error
                    } else {
                        group_error
                    };
                    result.counters.visible_groups += 1;
                    let mut child_groups = Vec::<(u32, u32)>::new();
                    let mut terminal_clusters = false;
                    for cluster in &archive.clusters[range] {
                        if cluster.first_child == bloom_geometry_format::NO_RELATION
                            || cluster.child_count == 0
                        {
                            terminal_clusters = true;
                            continue;
                        }
                        let relation = (cluster.first_child, cluster.child_count);
                        if child_groups.last().copied() != Some(relation) {
                            child_groups.push(relation);
                        }
                    }
                    let mixed_replacement = terminal_clusters && !child_groups.is_empty();
                    let wants_refinement = maximum_error > view.target_error_pixels
                        && !child_groups.is_empty()
                        && !mixed_replacement;
                    if mixed_replacement {
                        result.counters.invalid_records += 1;
                    }
                    if !wants_refinement {
                        cpu_select_group(
                            pool,
                            config,
                            mesh_id,
                            instance_index as u32,
                            *instance,
                            group_first,
                            group_count,
                            scale,
                            view,
                            group_priority_bits,
                            &mut result,
                        )?;
                        continue;
                    }
                    let children_resident = child_groups.iter().try_fold(
                        true,
                        |resident, &(child_first, child_count)| {
                            Ok::<_, VirtualGeometryTraversalError>(
                                resident
                                    && cpu_group_is_resident(
                                        pool,
                                        mesh_id,
                                        child_first,
                                        child_count,
                                    )?,
                            )
                        },
                    )?;
                    if !children_resident {
                        result.counters.fallback_groups += 1;
                        for &(child_first, child_count) in &child_groups {
                            cpu_emit_missing_requests(
                                pool,
                                config,
                                mesh_id,
                                child_first,
                                child_count,
                                maximum_error.max(0.0).to_bits(),
                                &mut result,
                            )?;
                        }
                        cpu_select_group(
                            pool,
                            config,
                            mesh_id,
                            instance_index as u32,
                            *instance,
                            group_first,
                            group_count,
                            scale,
                            view,
                            group_priority_bits,
                            &mut result,
                        )?;
                        continue;
                    }
                    if spill && depth + 1 < pool.config().max_hierarchy_levels {
                        result.counters.refined_groups += 1;
                        let child_priority_bits = maximum_error.max(0.0).to_bits();
                        for &(child_first, child_count) in &child_groups {
                            invocations.push_back((
                                child_first,
                                child_count,
                                child_priority_bits,
                                depth + 1,
                                spill_level + 1,
                                spill_level + 1 < TRAVERSAL_QUEUE_LEVELS,
                            ));
                        }
                        continue;
                    }
                    if stack.len() + child_groups.len() > TRAVERSAL_GROUP_STACK_CAPACITY {
                        result.counters.depth_limit_fallbacks += 1;
                        cpu_select_group(
                            pool,
                            config,
                            mesh_id,
                            instance_index as u32,
                            *instance,
                            group_first,
                            group_count,
                            scale,
                            view,
                            group_priority_bits,
                            &mut result,
                        )?;
                        continue;
                    }
                    result.counters.refined_groups += 1;
                    let child_priority_bits = maximum_error.max(0.0).to_bits();
                    for &(child_first, child_count) in child_groups.iter().rev() {
                        stack.push((child_first, child_count, child_priority_bits, depth + 1));
                    }
                }
            }
        }
    }
    Ok(result)
}

fn cpu_group_is_resident(
    pool: &GpuVirtualGeometryPool,
    mesh_id: VirtualMeshId,
    first: u32,
    count: u32,
) -> Result<bool, VirtualGeometryTraversalError> {
    let archive = pool.asset(mesh_id)?.archive();
    for cluster in &archive.clusters[first as usize..(first + count) as usize] {
        let page = pool.page_entry(crate::virtual_geometry::VirtualPageId {
            mesh: mesh_id,
            page_index: cluster.page_index,
        })?;
        if page.slot_plus_one == 0
            || page.mesh_id != mesh_id.raw()
            || page.flags & crate::virtual_geometry::GPU_VIRTUAL_PAGE_RESIDENT == 0
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn cpu_emit_missing_requests(
    pool: &GpuVirtualGeometryPool,
    config: GpuVirtualTraversalConfig,
    mesh_id: VirtualMeshId,
    first: u32,
    count: u32,
    priority_bits: u32,
    result: &mut CpuTraversalResult,
) -> Result<(), VirtualGeometryTraversalError> {
    // One request per missing group: its first missing page (the streamer
    // loads groups whole), as the shader does.
    let archive = pool.asset(mesh_id)?.archive();
    for cluster in &archive.clusters[first as usize..(first + count) as usize] {
        let page = pool.page_entry(crate::virtual_geometry::VirtualPageId {
            mesh: mesh_id,
            page_index: cluster.page_index,
        })?;
        if page.slot_plus_one != 0
            && page.mesh_id == mesh_id.raw()
            && page.flags & crate::virtual_geometry::GPU_VIRTUAL_PAGE_RESIDENT != 0
        {
            continue;
        }
        let output_index = result.counters.page_request_count;
        result.counters.page_request_count += 1;
        if output_index < config.max_page_requests {
            result.requests.push(GpuVirtualPageRequest {
                mesh_id: mesh_id.raw(),
                page_index: cluster.page_index,
                priority_bits,
                source_cluster: first,
            });
        } else {
            result.counters.request_overflow += 1;
        }
        return Ok(());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cpu_select_group(
    pool: &GpuVirtualGeometryPool,
    config: GpuVirtualTraversalConfig,
    mesh_id: VirtualMeshId,
    instance_index: u32,
    instance: GpuVirtualInstance,
    first: u32,
    count: u32,
    scale: f32,
    view: VirtualGeometryView,
    priority_bits: u32,
    result: &mut CpuTraversalResult,
) -> Result<(), VirtualGeometryTraversalError> {
    let archive = pool.asset(mesh_id)?.archive();
    let page_use_index = result.counters.page_use_count;
    result.counters.page_use_count += 1;
    if page_use_index >= config.max_page_requests {
        result.counters.page_use_overflow += 1;
    }
    for (offset, cluster) in archive.clusters[first as usize..(first + count) as usize]
        .iter()
        .enumerate()
    {
        let sphere = cpu_world_sphere(cluster, instance, scale);
        if cpu_cluster_frustum_outside_mask(cluster, instance, sphere, view) != 0 {
            continue;
        }
        if cpu_cone_culled(cluster, instance, sphere, view.camera_position) {
            result.counters.cone_culled_clusters += 1;
            continue;
        }
        let page = pool.page_entry(crate::virtual_geometry::VirtualPageId {
            mesh: mesh_id,
            page_index: cluster.page_index,
        })?;
        if page.slot_plus_one == 0
            || page.mesh_id != mesh_id.raw()
            || page.flags & crate::virtual_geometry::GPU_VIRTUAL_PAGE_RESIDENT == 0
        {
            result.counters.missing_current_pages += 1;
            cpu_emit_missing_requests(
                pool,
                config,
                mesh_id,
                first + offset as u32,
                1,
                priority_bits,
                result,
            )?;
            continue;
        }
        let output_index = result.counters.selected_count;
        result.counters.selected_count += 1;
        if output_index < config.max_selected_clusters {
            let material_id = pool.bound_material_id(mesh_id, cluster.material_index)?;
            let mesh = pool.mesh_entry(mesh_id)?;
            result.selected.push(GpuSelectedVirtualCluster {
                mesh_id: mesh_id.raw(),
                instance_index,
                cluster_table_index: mesh.cluster_table_base + first + offset as u32,
                physical_page_base: (page.slot_plus_one - 1) * mesh.page_stride_bytes,
                lod_level: cluster.lod_level,
                triangle_count: cluster.triangle_count,
                material_id,
                flags: cluster.flags | mesh.vertex_encoding << SELECTED_VERTEX_ENCODING_SHIFT,
            });
        } else {
            result.counters.selected_overflow += 1;
        }
    }
    Ok(())
}

#[derive(Copy, Clone)]
struct CpuWorldSphere {
    center: [f32; 3],
    radius: f32,
}

fn cpu_world_sphere(
    cluster: &bloom_geometry_format::ClusterRecord,
    instance: GpuVirtualInstance,
    scale: f32,
) -> CpuWorldSphere {
    let p = cluster.sphere_center;
    let model = instance.model;
    CpuWorldSphere {
        center: [
            model[0][0] * p[0] + model[1][0] * p[1] + model[2][0] * p[2] + model[3][0],
            model[0][1] * p[0] + model[1][1] * p[1] + model[2][1] * p[2] + model[3][1],
            model[0][2] * p[0] + model[1][2] * p[1] + model[2][2] * p[2] + model[3][2],
        ],
        radius: cluster.sphere_radius * scale,
    }
}

fn cpu_scale_bound(model: [[f32; 4]; 4]) -> f32 {
    let columns = [
        [model[0][0], model[0][1], model[0][2]],
        [model[1][0], model[1][1], model[1][2]],
        [model[2][0], model[2][1], model[2][2]],
    ];
    let gram = [
        [
            dot3(columns[0], columns[0]),
            dot3(columns[0], columns[1]),
            dot3(columns[0], columns[2]),
        ],
        [
            dot3(columns[1], columns[0]),
            dot3(columns[1], columns[1]),
            dot3(columns[1], columns[2]),
        ],
        [
            dot3(columns[2], columns[0]),
            dot3(columns[2], columns[1]),
            dot3(columns[2], columns[2]),
        ],
    ];
    gram.map(|row| row.into_iter().map(f32::abs).sum::<f32>())
        .into_iter()
        .fold(0.0, f32::max)
        .max(0.0)
        .sqrt()
}

fn cpu_cluster_frustum_outside_mask(
    cluster: &bloom_geometry_format::ClusterRecord,
    instance: GpuVirtualInstance,
    sphere: CpuWorldSphere,
    view: VirtualGeometryView,
) -> u32 {
    let local_center: [f32; 3] =
        std::array::from_fn(|axis| (cluster.aabb_min[axis] + cluster.aabb_max[axis]) * 0.5);
    let local_extent: [f32; 3] =
        std::array::from_fn(|axis| (cluster.aabb_max[axis] - cluster.aabb_min[axis]) * 0.5);
    let model = instance.model();
    let world_center = [
        model[0][0] * local_center[0]
            + model[1][0] * local_center[1]
            + model[2][0] * local_center[2]
            + model[3][0],
        model[0][1] * local_center[0]
            + model[1][1] * local_center[1]
            + model[2][1] * local_center[2]
            + model[3][1],
        model[0][2] * local_center[0]
            + model[1][2] * local_center[1]
            + model[2][2] * local_center[2]
            + model[3][2],
    ];
    let outside_mask =
        view.frustum_planes
            .into_iter()
            .enumerate()
            .fold(0u32, |mask, (plane_index, plane)| {
                let normal = [plane[0], plane[1], plane[2]];
                let projected_radius =
                    (dot3(normal, [model[0][0], model[0][1], model[0][2]]).abs() * local_extent[0])
                        + (dot3(normal, [model[1][0], model[1][1], model[1][2]]).abs()
                            * local_extent[1])
                        + (dot3(normal, [model[2][0], model[2][1], model[2][2]]).abs()
                            * local_extent[2]);
                mask | (u32::from(dot3(normal, world_center) + plane[3] < -projected_radius)
                    << plane_index)
            });

    // Hardware clips a primitive that crosses the near plane before rasterization. Its
    // un-clipped cluster bound can simultaneously classify outside a lateral homogeneous plane,
    // so rejecting it here can punch camera-adjacent holes. Fail open only for the four lateral
    // planes when the conservative sphere reaches the view's actual near-clip distance; near and
    // far rejection remain active.
    let clip_w = view.view_projection[0][3] * sphere.center[0]
        + view.view_projection[1][3] * sphere.center[1]
        + view.view_projection[2][3] * sphere.center[2]
        + view.view_projection[3][3];
    let w_gradient = [
        view.view_projection[0][3],
        view.view_projection[1][3],
        view.view_projection[2][3],
    ];
    let nearest_w = clip_w - sphere.radius * dot3(w_gradient, w_gradient).sqrt();
    if nearest_w <= lateral_frustum_guard_w(view) {
        outside_mask & !0x0f
    } else {
        outside_mask
    }
}

fn cpu_projected_error(
    cluster: &bloom_geometry_format::ClusterRecord,
    sphere: CpuWorldSphere,
    scale: f32,
    view: VirtualGeometryView,
) -> f32 {
    let world_error = cluster.geometric_error * scale;
    if world_error <= 0.0 {
        return 0.0;
    }
    let p = sphere.center;
    let m = view.view_projection;
    let clip_w = m[0][3] * p[0] + m[1][3] * p[1] + m[2][3] * p[2] + m[3][3];
    let clip_w_gradient = [m[0][3], m[1][3], m[2][3]];
    let nearest_w = clip_w - sphere.radius * dot3(clip_w_gradient, clip_w_gradient).sqrt();
    // Near-intersecting groups all need refinement, but assigning every one
    // the same sentinel priority makes pool admission depend on source order.
    // Clamp at the actual near plane so projected error stays conservative,
    // finite, and proportional to the group's authored geometric error.
    world_error * view.projection_scale / nearest_w.max(lateral_frustum_guard_w(view))
}

fn cpu_cone_culled(
    cluster: &bloom_geometry_format::ClusterRecord,
    instance: GpuVirtualInstance,
    sphere: CpuWorldSphere,
    camera: [f32; 3],
) -> bool {
    let cutoff = cluster.normal_cone_cutoff;
    if cutoff <= 0.0 || !instance.cone_cull_safe() {
        return false;
    }
    let axis = [
        dot3(
            [
                instance.normal_rows[0][0],
                instance.normal_rows[0][1],
                instance.normal_rows[0][2],
            ],
            cluster.normal_cone_axis,
        ),
        dot3(
            [
                instance.normal_rows[1][0],
                instance.normal_rows[1][1],
                instance.normal_rows[1][2],
            ],
            cluster.normal_cone_axis,
        ),
        dot3(
            [
                instance.normal_rows[2][0],
                instance.normal_rows[2][1],
                instance.normal_rows[2][2],
            ],
            cluster.normal_cone_axis,
        ),
    ];
    let axis_length = dot3(axis, axis).sqrt();
    let to_camera = [
        camera[0] - sphere.center[0],
        camera[1] - sphere.center[1],
        camera[2] - sphere.center[2],
    ];
    let distance = dot3(to_camera, to_camera).sqrt();
    if axis_length <= 1.0e-8 || distance <= sphere.radius || distance <= 1.0e-8 {
        return false;
    }
    let axis = axis.map(|component| component / axis_length);
    let view_direction = to_camera.map(|component| component / distance);
    let sin_theta = (1.0 - cutoff * cutoff).max(0.0).sqrt();
    let sin_phi = (sphere.radius / distance).clamp(0.0, 1.0);
    let cos_phi = (1.0 - sin_phi * sin_phi).max(0.0).sqrt();
    let threshold = -(sin_theta * cos_phi + cutoff * sin_phi);
    dot3(axis, view_direction) <= threshold
}
