//! Per-frame GPU preparation of the scene: buffers, uniforms and the
//! GPU-driven arena for the nodes the passes will draw.

use super::*;

impl SceneGraph {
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
        // over the streaming budget: hidden nodes give their geometry back first
        self.evict_over_budget();
        self.imported_refraction_enabled = imported_refraction_enabled;
        let frustum = extract_frustum_planes(vp_matrix);
        let order_safe =
            retained_order_is_gpu_safe(&self.nodes, gpu_driven.visibility_routing_enabled());
        let candidate_count = self
            .nodes
            .iter()
            .filter(|(_, node)| {
                // a held node counts as shown: its GPU-driven geometry goes up while held (load_hold.rs)
                (node.visible || node.load_hold.is_some_and(|held| held.visible))
                    && !node.gi_only
                    && node.render_layer == 0
                    && node.index_count() != 0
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
        let build_blas = hw_rt && self.ray_scene;
        let pending_blas = &mut self.pending_blas_builds;
        let compaction = self.blas_compaction.of_new();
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
        let counting_hidden = self.residency.budget != 0;
        let mut reshow = residency::Reshow::for_frame(&self.residency);
        let load_hold_budget = &mut self.load_hold;
        load_hold_budget.begin_prepare();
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
            if node.index_count() == 0 {
                if let Some(old_key) = node.gpu_geometry_key.take() {
                    release_scene_geometry(shared_gpu_geometry, retired_gpu_geometry, old_key);
                }
                node.gpu_geometry = None;
            }
            if residency::hidden_and_due(node, hidden_residency, counting_hidden) {
                residency::release(node, shared_gpu_resources);
            }
            if !(node.visible || node.warm) || node.index_count() == 0 {
                continue;
            }
            if !reshow.admit_upload(node, device, queue) {
                continue;
            }
            if !load_hold_budget.admit(node) {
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
                        lod.gpu_index_count = mesh.index_count() as u32;
                    } else {
                        let layout = VertexLayout::for_vertices(&lod.vertices);
                        lod.gpu_vb_layout = layout;
                        lod.gpu_vb =
                            Some(device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                                label: Some("scene_node_lod_vb"),
                                contents: &layout.encode(&lod.vertices),
                                usage: gpu::BufferUsages::VERTEX,
                            }));
                        lod.gpu_ib = Some(IndexBuffer::new(
                            device,
                            "scene_node_lod_ib",
                            &lod.indices,
                            gpu::BufferUsages::INDEX,
                        ));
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
                    // (geometry on the GPU alone stays in its own buffers: no indices here)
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
                    (node.vertex_count() != 0 && node.index_count() != 0).then(|| {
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
                if let Some(geometry) = node.gpu_only().filter(|_| !reused_resources).cloned() {
                    node.gpu_vb_layout = geometry.layout;
                    node.gpu_vb = Some(geometry.vertex.clone());
                    node.gpu_ib = Some(geometry.index.clone());
                } else if !reused_resources && resource_key.is_some() {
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
                    let index_buffer =
                        IndexBuffer::new(device, "scene_shared_ib", node.indices(), ib_usage);
                    let index_bytes = node.index_count() as u64 * index_buffer.width();
                    node.gpu_ib = Some(index_buffer);
                    use std::sync::atomic::Ordering::Relaxed;
                    PREPARE_DETAIL[0].fetch_add(1, Relaxed);
                    PREPARE_DETAIL[1].fetch_add(vertex_bytes as u64 + index_bytes, Relaxed);
                    PREPARE_DETAIL[2]
                        .fetch_add(build_started.elapsed().as_micros() as u64, Relaxed);
                }
                node.gpu_index_count = node.index_count() as u32;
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
                if node.index_count() != 0 {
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
                    node.flat_albedo = node.mean_color();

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

                    if node.render_layer == 0
                        && !node.no_ray_scene
                        && build_blas
                        && (!reused_resources || node.blas.is_none())
                    {
                        node.blas = Some(ray_scene::node_blas(device, node, compaction));
                        node.blas_ready = false;
                        pending_blas.push(handle);
                        // shared geometry kept while the ray scene was off has none yet
                        if let Some(cached) = node
                            .gpu_resource_key
                            .filter(|_| reused_resources)
                            .and_then(|key| shared_gpu_resources.get_mut(&key))
                        {
                            cached.blas = node.blas.clone();
                            cached.compaction = compaction;
                            cached.blas_ready = false;
                        }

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
                                compaction,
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
            if geometry_changed && (node.vertex_count() == 0 || node.index_count() == 0) {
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
                && node.gpu_only().is_none()
                && node.vertex_count() != 0
                && node.index_count() != 0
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
            if !(node.visible || node.warm) || node.index_count() == 0 {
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
                fade: [0.0; 4],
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
}
