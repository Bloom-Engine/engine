//! Cascaded shadow-map pass: cascade fitting from the primary
//! directional light, the ticket-004 cache-hit skip, and the per-cascade
//! depth renders. Split from end_frame_with_scene (2000-line file policy
//! + render-graph migration prep).

use super::*;
use crate::gpu;

/// One shadow caster of this frame, shared by the cascade pass, the virtual
/// shadow pages and the local-light shadow maps.
#[derive(Clone)]
pub(crate) struct ShadowDrawEntry {
    pub(crate) vb_idx: usize,
    /// The vertex format of `vb_idx`'s buffer: picks the pipeline variant.
    pub(crate) layout: VertexLayout,
    pub(crate) ib_idx: usize,
    pub(crate) index_start: u32,
    pub(crate) index_count: u32,
    pub(crate) base_vertex: i32,
    pub(crate) transform: [[f32; 4]; 4],
    pub(crate) wmin: [f32; 3],
    pub(crate) wmax: [f32; 3],
    // Index into `cutout_bgs` for an alpha-tested caster (cutout
    // foliage), or -1 for an opaque caster (plain depth pipeline).
    pub(crate) cutout_idx: i32,
    // Immediate-mode segment containing skinned characters —
    // rendered with the skinning-aware shadow pipeline so animated
    // player/enemies cast a posed shadow instead of a rest pose at
    // the origin. (Mixed segments: non-skinned verts still
    // transform by the model matrix via the shader's weight branch.)
    pub(crate) skinned: bool,
    // Content identity for the per-cascade cache: stable across
    // frames for static casters, salted with `frame_nonce` for
    // animated ones so their cascades re-render every frame.
    pub(crate) sig: u64,
    // Immediate-batch content (animated characters, per-frame
    // primitives). Dynamic casters render into the live cascade
    // texture every frame on top of the cached static depth;
    // they never invalidate the static cache.
    pub(crate) dynamic: bool,
    // Base slot of a skinned cached draw's pose in the shared
    // joint buffer (the cached VB keeps RAW joint indices, so
    // vs_shadow_skinned adds this via ShadowUniforms.misc.x).
    // 0.0 for everything else — including immediate-batch
    // skinned segments, whose vertex joints are pre-offset.
    pub(crate) joint_offset: f32,
    // Foliage wind amount for this caster (0 = rigid). Non-zero makes the
    // caster MOVE, which is why it also forces `dynamic` — a swaying tree
    // cannot reuse its cached static shadow depth.
    pub(crate) foliage: f32,
    // Rigid opaque geometry resident in the shared arena can use
    // the workload-gated per-page indirect path.
    pub(crate) gpu_opaque_shared: bool,
    pub(crate) gpu_index_start: u32,
    pub(crate) gpu_base_vertex: i32,
    // EN-043 — stable identity (NOT including the transform), so a caster
    // that moved can be told apart from a caster that appeared.
    pub(crate) key: u64,
    /// Casts into the local lights' shadow cubes (`local_light_shadows`);
    /// false keeps it in the sun's shadows only.
    pub(crate) local_cast: bool,
}

/// Cosine of the angle a light may turn before staggered shadow cascades are
/// redrawn from its new direction (0.15 degrees).
const STAGGER_LIGHT_HOLD_COS: f64 = 0.999_996_573;

impl Renderer {
    /// The shadow pipeline of a caster of `kind` (0 opaque, 1 cutout, 2
    /// skinned) whose vertex buffer holds `layout`. Skinned casters are
    /// always 96-byte.
    fn shadow_caster_pipeline(&self, kind: u8, layout: VertexLayout) -> &gpu::RenderPipeline {
        match kind {
            1 => self.shadow_map.pipeline_cutout.get(layout),
            2 => {
                debug_assert_eq!(layout, VertexLayout::Full96);
                &self.shadow_map.pipeline_skinned
            }
            _ => self.shadow_map.pipeline.get(layout),
        }
    }

    pub(super) fn record_shadow_pass(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
        scene: &mut crate::scene::SceneGraph,
    ) {
        // Shadow pass: render scene nodes from light's perspective into
        // cascaded shadow maps (3 cascades).
        //
        // Cache hit path (ticket 004): if no caster moved, the light
        // didn't move, and the freshly-computed cascade VPs match the
        // ones the cached depth textures were rendered with, we skip
        // the whole pass. The depth textures retain their content and
        // the main pass samples from them as if we had redrawn.
        profiler.begin("shadow_pass");
        if self.shadow_map.enabled {
            // EN-043 — take last frame's caster transforms out of `self` up front: the
            // caster lists below hold immutable borrows of self.model_gpu_cache for the
            // rest of the function, so this map cannot be touched through `self` again
            // until they are dead.
            let prev_caster_ids = std::mem::take(&mut self.shadow_caster_tf);
            let mut caster_ids_now: std::collections::HashSet<u64> =
                std::collections::HashSet::with_capacity(prev_caster_ids.len() + 64);
            // Compute cascade VPs from the primary directional light and camera.
            let mut light_dir = [
                self.lighting_uniforms.light_dir[0],
                self.lighting_uniforms.light_dir[1],
                self.lighting_uniforms.light_dir[2],
            ];
            // With staggered cascades (`set_shadow_cascade_stagger`) the maps
            // keep the direction they were last drawn from until the light
            // has turned `STAGGER_LIGHT_HOLD_COS` (0.15 degrees) away from it.
            // A light that turns a little every frame (a sun or moon through
            // a day) otherwise changes every frame: no cascade could be held,
            // and the static casters' cached depth was never reused. Shading
            // keeps the true direction; a shadow is at most that angle off
            // (2.6 mm per metre of its length).
            // Without stagger the same hold applies at `light_hold_degrees` (0.02 by
            // default, issue 375): a light that creeps a little every frame redraws
            // the cascades once it has turned that far from where they were drawn.
            let hold_degrees = if self.shadow_map.stagger {
                0.0
            } else {
                f64::from(self.shadow_map.light_hold_degrees)
            };
            if (self.shadow_map.stagger || hold_degrees > 0.0) && !self.shadow_map.always_fresh {
                if let Some(held) = self.shadow_map.rendered_light_dir {
                    let (h, l) = (held.map(f64::from), light_dir.map(f64::from));
                    let dot = h[0] * l[0] + h[1] * l[1] + h[2] * l[2];
                    let len2 = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2])
                        * (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]);
                    let hold = if self.shadow_map.stagger {
                        dot * dot > STAGGER_LIGHT_HOLD_COS * STAGGER_LIGHT_HOLD_COS * len2
                    } else {
                        // The angle from the cross product: at hundredths of a
                        // degree 1 - cos is the size of f32 rounding.
                        let c = [
                            h[1] * l[2] - h[2] * l[1],
                            h[2] * l[0] - h[0] * l[2],
                            h[0] * l[1] - h[1] * l[0],
                        ];
                        let sin = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
                        sin.atan2(dot).to_degrees() <= hold_degrees
                    };
                    if len2 > 0.0 && dot > 0.0 && hold {
                        light_dir = held;
                    }
                }
            }
            // Auto-fit: compute world-space AABB across every visible,
            // cast-shadow node so the ortho volume always covers the
            // scene regardless of what's loaded. No per-scene magic
            // numbers.
            let scene_bounds =
                scene.compute_shadow_bounds_with_refraction(self.imported_refraction_enabled);
            crate::far_shadow::follow_camera(&mut self.shadow_map, self.current_camera_pos);
            self.shadow_map.compute_cascade_vps(
                light_dir,
                self.current_camera_pos,
                self.current_view_matrix,
                // Use the pre-jitter projection so the cascade VPs
                // stay byte-stable when the camera is actually
                // stationary (the shadow cache compares them exactly).
                self.current_proj_matrix_unjittered,
                0.5,                      // near — start cascades slightly past the camera
                self.shadow_map.distance, // far — shadow coverage range
                scene_bounds,
            );

            // The static far layer (`crate::far_shadow`): redrawn at most once per refresh
            // interval, in parts over frames; receivers sample the map as it was last drawn.
            let far_cascade = crate::shadows::NUM_CASCADES - 1;
            let far_on = self.shadow_map.far.is_some();
            let far_due = crate::far_shadow::frame_due(&mut self.shadow_map, far_cascade);

            // Staggered cascades (`set_shadow_cascade_stagger`): on its off
            // frames a cascade beyond the first keeps the projection it was
            // last drawn with, so receivers sample the depth it still holds,
            // and its casters are not redrawn. A light change, a reset or a
            // cascade that has never been drawn redraws at once.
            let stagger_frame = self.shadow_map.stagger_frame;
            self.shadow_map.stagger_frame = stagger_frame.wrapping_add(1);
            let mut stagger_skip = [false; crate::shadows::NUM_CASCADES];
            if self.shadow_map.stagger
                && !self.shadow_map.always_fresh
                && !self.shadow_map.dirty
                && self.shadow_map.rendered_light_dir == Some(light_dir)
            {
                if let Some(rendered) = self.shadow_map.rendered_light_vps {
                    for cascade in 1..crate::shadows::NUM_CASCADES {
                        if far_on && cascade == far_cascade {
                            continue;
                        }
                        // (period 2: alternate frames, as before; a longer period
                        // gives each far cascade one frame in `period` of its own)
                        let period = self.shadow_map.stagger_period.max(2);
                        let skip = if period == 2 {
                            (stagger_frame + cascade as u32) % 2 == 1
                        } else {
                            stagger_frame % period != cascade as u32 % period
                        };
                        if skip {
                            self.shadow_map.light_vps[cascade] = rendered[cascade];
                            stagger_skip[cascade] = true;
                        }
                    }
                }
            }

            // Re-upload lighting uniforms with cascade VPs and splits.
            // Always write these — even on a cache hit the cascade
            // split distances and view matrix track camera movement
            // (they drive per-pixel cascade selection in the main
            // shader), which is independent of shadow texture content.
            self.lighting_uniforms.shadow_cascade_vps = self.shadow_map.light_vps;
            self.lighting_uniforms.shadow_cascade_splits = [
                self.shadow_map.cascade_splits[0],
                self.shadow_map.cascade_splits[1],
                self.shadow_map.cascade_splits[2],
                // .w = mip-LOD bias for material textures. Bias finer
                // by log2(render_scale) — recovers -1.0 at 0.5 (one
                // mip finer to offset hardware's coarser selection
                // at half-res), ~-0.42 at 0.75, 0 at native.
                if self.render_scale < 0.999 {
                    self.render_scale.log2()
                } else {
                    0.0
                },
            ];
            self.lighting_uniforms.shadow_view_matrix = self.current_view_matrix;
            // Shadow-flicker fix: the material system's PerView buffer was
            // uploaded before this fit ran and still carries LAST frame's
            // cascade VPs. Patch its shadow fields so material-path
            // receivers sample the depth maps with the same matrices the
            // maps are rendered with this frame. Keep .w at 0.0 — that slot
            // is the TSR mip-LOD bias, which the material path historically
            // never received (begin_mode_3d resets it before the material
            // PerView upload); delivering -1.0 here makes hardware mip
            // selection flip per-panel under TAA jitter (visible texture
            // detail popping).
            let mut splits = self.lighting_uniforms.shadow_cascade_splits;
            splits[3] = 0.0;
            self.material_system.refresh_shadow_uniforms(
                &self.queue,
                splits,
                self.lighting_uniforms.shadow_view_matrix,
                self.shadow_map.light_vps,
            );

            // Cache gate, stage 1 — whole-pass invalidators. Per-cascade
            // staleness (VP compare + caster-content signature) is decided
            // after the caster lists are built. Texel-snap + radius
            // quantization + re-fit slack in `compute_cascade_vps` make the
            // per-cascade VP compare exact, so a kept VP + unchanged content
            // means the cascade's cached depth texture is still valid.
            let scene_ver = scene.shadow_version;
            let light_changed = self
                .shadow_map
                .rendered_light_dir
                .map(|cached| cached != light_dir)
                .unwrap_or(true);
            let force_all = self.shadow_map.always_fresh
                || self.shadow_map.dirty
                || light_changed
                || self.shadow_map.rendered_light_vps.is_none()
                || self.shadow_map.rendered_scene_version != scene_ver;

            // Receiver-driven VSM marking is opt-in with VSM itself. The
            // default CSM path keeps an empty Option, so it performs neither
            // heap allocation nor receiver transforms/frustum tests.
            let vsm_requested = self.shadow_map.virtual_map.requested();
            let vsm_projection = if vsm_requested {
                Some(crate::virtual_shadows::directional_clipmap_projection(
                    light_dir,
                    self.current_camera_pos,
                    self.shadow_map.cascade_splits,
                    scene_bounds,
                ))
            } else {
                None
            };
            let vsm_level_vps = vsm_projection
                .map(|projection| projection.level_vps)
                .unwrap_or(self.shadow_map.light_vps);
            let camera_planes = vsm_requested.then(|| {
                crate::scene::extract_frustum_planes(&mat4_multiply(
                    self.current_proj_matrix_unjittered,
                    self.current_view_matrix,
                ))
            });
            let mut vsm_receiver_bounds: Option<Vec<([f32; 3], [f32; 3])>> =
                vsm_requested.then(Vec::new);
            fn push_vsm_receiver(
                receivers: &mut Vec<([f32; 3], [f32; 3])>,
                camera_planes: &[[f32; 4]; 6],
                wmin: [f32; 3],
                wmax: [f32; 3],
            ) {
                if wmin[0] > wmax[0]
                    || wmin
                        .iter()
                        .chain(wmax.iter())
                        .any(|value| !value.is_finite())
                    || crate::scene::aabb_outside_frustum(camera_planes, wmin, wmax)
                {
                    return;
                }
                receivers.push((wmin, wmax));
            }

            // Build a shared caster list + buffer-ref vectors, then
            // filter per cascade against that cascade's ortho frustum.
            // A caster outside cascade N's frustum can't write pixels
            // into cascade N; near/far pancaking already covers
            // behind-camera casters via the cascade's own far plane.
            fn entry_sig(kind: u8, id: u64, idx: u64, transform: &[[f32; 4]; 4]) -> u64 {
                let mut h = FNV_OFFSET;
                h = fnv1a_bytes(h, &[kind]);
                h = fnv1a_bytes(h, &id.to_le_bytes());
                h = fnv1a_bytes(h, &idx.to_le_bytes());
                fnv1a_bytes(h, bytemuck::bytes_of(transform))
            }
            // EN-043 — "was this exact caster, at this exact transform, here last frame?"
            //
            // One combined hash of identity AND transform, looked up in a SET. If it is
            // in last frame's set, the caster has not moved and stays static. If it is
            // not, it either moved or is new — either way it goes in the dynamic set,
            // where it draws on top of the cached static depth instead of invalidating it.
            //
            // ORDER-INDEPENDENT, and that is the whole point of the rewrite. The first
            // version keyed on "the Nth draw of this model handle", which was fine until
            // the game started drawing its forest FRONT-TO-BACK: the sort order changes
            // as the camera moves, so occurrence N became a different tree every frame,
            // dozens of perfectly stationary trees were misread as movers, and the
            // dynamic set blew past 32 casters in combat. A set membership test does not
            // care what order the draws arrive in.
            fn caster_id(kind: u8, id: u64, idx: u64, transform: &[[f32; 4]; 4]) -> u64 {
                let mut h = FNV_OFFSET;
                h = fnv1a_bytes(h, &[kind]);
                h = fnv1a_bytes(h, &id.to_le_bytes());
                h = fnv1a_bytes(h, &idx.to_le_bytes());
                fnv1a_bytes(h, bytemuck::bytes_of(transform))
            }
            // Per-frame nonce for animated casters' signatures. Bumped
            // whenever shadows render — skinned CACHED model draws need it
            // even when the immediate batch is empty, which is the norm now
            // that skinned models draw through the cache.
            self.shadow_map.frame_nonce = self.shadow_map.frame_nonce.wrapping_add(1);
            let nonce = self.shadow_map.frame_nonce;

            let mut shadow_nodes: Vec<ShadowDrawEntry> = Vec::new();
            let mut shadow_vbs: Vec<&gpu::Buffer> = Vec::new();
            let immediate_ib = IndexBuffer::wide(self.persistent_ib_3d.clone());
            let mut shadow_ibs: Vec<&IndexBuffer> = Vec::new();
            let mut cutout_bgs: Vec<&gpu::BindGroup> = Vec::new();
            // Shadow level of detail (light_config 8/9, default off): (entry drawn in the
            // cascades before `lod_from`, entry with the coarse level drawn from it on).
            let lod_from = self.shadow_map.lod_from.min(crate::shadows::NUM_CASCADES);
            let lod_level = self.shadow_map.lod_level;
            let mut lod_pairs: Vec<(usize, usize)> = Vec::new();
            for (i, (_handle, node)) in scene.nodes.iter().enumerate() {
                // gi_only proxies duplicate geometry that already casts through
                // the material-command path below — including them would
                // double-render every caster.
                if !node.visible
                    || (node.gi_only && !node.shadow_proxy)
                    || !node.cast_shadow
                    || node.material.alpha_mode == MaterialAlphaMode::Blend
                    || (self.imported_refraction_enabled && node.material.transmission.is_active())
                    || node.index_count() == 0
                {
                    continue;
                }
                // A node drawn at a simpler level of detail casts with that level too: the full
                // mesh of a distant tree went into every cascade at its close-up triangle count.
                let lod = node.active_lod_geometry();
                let (vb, ib, index_count, vb_layout) = match lod {
                    Some((vb, ib, count, layout)) => (vb, ib, count, layout),
                    None => {
                        let Some(vb) = &node.gpu_vb else { continue };
                        let Some(ib) = &node.gpu_ib else { continue };
                        (vb, ib, node.gpu_index_count, node.gpu_vb_layout)
                    }
                };
                let vb_idx = shadow_vbs.len();
                shadow_vbs.push(vb);
                shadow_ibs.push(ib);
                // MASK-material nodes carry an alpha-test shadow bind group so
                // foliage casts dappled shadows (same as the cached-model path).
                let cutout_idx = match &node.gpu_shadow_cutout_bg {
                    Some(bg) => {
                        let i = cutout_bgs.len();
                        cutout_bgs.push(bg);
                        i as i32
                    }
                    None => -1,
                };
                // The arena slice of the same geometry (active level or base) batches the caster.
                let gpu_shared_draw = node
                    .active_gpu_slice()
                    .filter(|(_, count)| *count == index_count)
                    .map(|(slice, _)| (slice.first_index, slice.base_vertex));
                let world_transform = node.world_transform();
                shadow_nodes.push(ShadowDrawEntry {
                    vb_idx,
                    layout: vb_layout,
                    ib_idx: vb_idx,
                    index_start: 0,
                    index_count,
                    base_vertex: 0,
                    transform: world_transform,
                    wmin: node.world_bounds_min,
                    wmax: node.world_bounds_max,
                    cutout_idx,
                    skinned: false,
                    sig: entry_sig(0, i as u64, index_count as u64, &world_transform),
                    dynamic: false,
                    joint_offset: 0.0,
                    foliage: 0.0,
                    gpu_opaque_shared: gpu_shared_draw.is_some() && cutout_idx < 0,
                    gpu_index_start: gpu_shared_draw.map_or(0, |draw| draw.0),
                    gpu_base_vertex: gpu_shared_draw.map_or(0, |draw| draw.1),
                    key: caster_id(0, i as u64, index_count as u64, &world_transform),
                    local_cast: node.local_cast_shadow,
                });
                if lod_from < crate::shadows::NUM_CASCADES && cutout_idx < 0 {
                    if let Some((k, lvb, lib, lcount, llayout, lslice)) =
                        node.lod_geometry_at(lod_level)
                    {
                        if k != node.active_lod() && lcount < index_count {
                            let base_idx = shadow_nodes.len() - 1;
                            let lvb_idx = shadow_vbs.len();
                            shadow_vbs.push(lvb);
                            shadow_ibs.push(lib);
                            let lshared =
                                lslice.map(|slice| (slice.first_index, slice.base_vertex));
                            shadow_nodes.push(ShadowDrawEntry {
                                vb_idx: lvb_idx,
                                layout: llayout,
                                ib_idx: lvb_idx,
                                index_start: 0,
                                index_count: lcount,
                                base_vertex: 0,
                                transform: world_transform,
                                wmin: node.world_bounds_min,
                                wmax: node.world_bounds_max,
                                cutout_idx: -1,
                                skinned: false,
                                sig: entry_sig(0, i as u64, lcount as u64, &world_transform),
                                dynamic: false,
                                joint_offset: 0.0,
                                foliage: 0.0,
                                gpu_opaque_shared: lshared.is_some(),
                                gpu_index_start: lshared.map_or(0, |draw| draw.0),
                                gpu_base_vertex: lshared.map_or(0, |draw| draw.1),
                                key: caster_id(0, i as u64, lcount as u64, &world_transform),
                                local_cast: false,
                            });
                            lod_pairs.push((base_idx, shadow_nodes.len() - 1));
                        }
                    }
                }
            }

            // Immediate-mode 3D batch (drawCube/drawSphere/non-cached models),
            // one entry per segment. These verts are already in WORLD space, so
            // the model matrix is identity. Model draws maintain per-segment
            // bounds inline (skinned via joint-transformed rest AABBs);
            // primitive-only segments are scanned here. Segments with skinned
            // content take a per-frame nonce as their signature (animation
            // means their rendered output changes every frame); static
            // segments hash their vertex positions, so e.g. pickups
            // re-submitted identically each frame don't dirty their cascades.
            if !self.indices_3d.is_empty() {
                self.scan_unbounded_segments_3d();
                let vb_idx = shadow_vbs.len();
                shadow_vbs.push(&self.persistent_vb_3d);
                shadow_ibs.push(&immediate_ib);
                if self.draw_calls_3d.is_empty() {
                    // Fallback: vertices without segment tracking — one
                    // unbounded, always-dirty entry (pre-segmentation shape).
                    shadow_nodes.push(ShadowDrawEntry {
                        vb_idx,
                        layout: VertexLayout::Full96,
                        ib_idx: vb_idx,
                        index_start: 0,
                        index_count: self.indices_3d.len() as u32,
                        base_vertex: 0,
                        transform: IDENTITY_MAT4,
                        wmin: [1.0, 1.0, 1.0],
                        wmax: [-1.0, -1.0, -1.0],
                        cutout_idx: -1,
                        skinned: true,
                        sig: nonce,
                        dynamic: true,
                        joint_offset: 0.0,
                        foliage: 0.0,
                        gpu_opaque_shared: false,
                        gpu_index_start: 0,
                        gpu_base_vertex: 0,
                        key: 0,
                        local_cast: true,
                    });
                } else {
                    let num_calls = self.draw_calls_3d.len();
                    for ci in 0..num_calls {
                        let call = &self.draw_calls_3d[ci];
                        let next_start = if ci + 1 < num_calls {
                            self.draw_calls_3d[ci + 1].index_start
                        } else {
                            self.indices_3d.len() as u32
                        };
                        let count = next_start - call.index_start;
                        if count == 0 || !call.cast_shadow {
                            continue;
                        }
                        shadow_nodes.push(ShadowDrawEntry {
                            vb_idx,
                            layout: VertexLayout::Full96,
                            ib_idx: vb_idx,
                            index_start: call.index_start,
                            index_count: count,
                            base_vertex: 0,
                            transform: IDENTITY_MAT4,
                            wmin: call.wmin,
                            wmax: call.wmax,
                            cutout_idx: -1,
                            skinned: call.has_skinned,
                            sig: if call.has_skinned {
                                nonce
                            } else {
                                call.content_hash
                            },
                            dynamic: true,
                            joint_offset: 0.0,
                            foliage: 0.0,
                            gpu_opaque_shared: false,
                            gpu_index_start: 0,
                            gpu_base_vertex: 0,
                            key: 0,
                            local_cast: call.local_cast,
                        });
                    }
                }
            }

            // Foliage promoted to the dynamic set this frame. Capped well below
            // SHADOW_MAX_DYNAMIC so the characters — whose shadows are the ones a
            // player actually looks at — always keep their slots.
            const MAX_FOLIAGE_DYNAMIC: u32 = 24;
            let mut foliage_dynamic: u32 = 0;

            // Cached models (drawModel: trees, characters, etc.) — each is a
            // GpuMesh plus its object→world matrix. World AABB from the
            // cache-time local AABB so per-cascade culling rejects casters
            // outside a cascade's ortho frustum (the forest was previously
            // re-drawn into every cascade every frame). Skinned cached draws
            // render through the skinning pipeline as dynamic casters (pose
            // changes every frame → nonce signature) with the joint-union
            // AABB computed at submit time.
            for cmd in self.model_draw_commands.iter() {
                if !cmd.cast_shadow {
                    continue;
                }
                if let Some(Some(meshes)) = self.model_gpu_cache.get(&cmd.cache_handle) {
                    if cmd.mesh_idx < meshes.len() {
                        let mesh = &meshes[cmd.mesh_idx];
                        if mesh.alpha_mode == MaterialAlphaMode::Blend
                            || (self.imported_refraction_enabled && mesh.transmission.is_active())
                        {
                            continue;
                        }
                        let draw = self.gpu_driven.mesh_draw(&mesh.geometry, mesh.index_count);
                        let draw = self.morph.morph_vertex(draw, cmd);
                        let vb_idx = shadow_vbs.len();
                        shadow_vbs.push(draw.vertex);
                        shadow_ibs.push(draw.index);
                        // Cutout foliage → alpha-tested shadow pipeline.
                        let cutout_idx = match &mesh.shadow_cutout_bg {
                            Some(bg) => {
                                let i = cutout_bgs.len();
                                cutout_bgs.push(bg);
                                i as i32
                            }
                            None => -1,
                        };
                        if cmd.skinned {
                            // Sentinel bounds (min > max) when the submit-time
                            // AABB was empty → uncullable, never lost.
                            let (wmin, wmax) = cmd
                                .bounds_override
                                .unwrap_or(([1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]));
                            shadow_nodes.push(ShadowDrawEntry {
                                vb_idx,
                                layout: draw.layout,
                                ib_idx: vb_idx,
                                index_start: draw.first_index,
                                index_count: draw.index_count,
                                base_vertex: draw.base_vertex,
                                transform: cmd.model,
                                wmin,
                                wmax,
                                cutout_idx,
                                skinned: true,
                                sig: nonce,
                                dynamic: true,
                                joint_offset: cmd.joint_offset,
                                foliage: 0.0,
                                gpu_opaque_shared: false,
                                gpu_index_start: draw.first_index,
                                gpu_base_vertex: draw.base_vertex,
                                key: 0,
                                local_cast: cmd.local_cast,
                            });
                        } else {
                            // Only sway the shadow if the game asked for it AND there is
                            // room in the dynamic-caster budget.
                            //
                            // That second condition is not paranoia. A swaying caster
                            // cannot reuse the cached static depth, so it must move to
                            // the DYNAMIC set — and that set holds SHADOW_MAX_DYNAMIC
                            // (64) entries. The shooter's forest alone is 88 trees x 4
                            // primitives = 352. Marking them all dynamic overflows the
                            // budget, and the overflow is dropped — which does not merely
                            // cost frames, it silently DELETES shadows. Measured: turning
                            // this on removed every tree shadow AND the player's own
                            // shadow from under their feet, while reporting a higher fps.
                            //
                            // So: sway as many as fit, leave the rest rigid. A slightly
                            // stale canopy shadow is invisible; a missing one is not.
                            let fol = if self.foliage_shadow_motion
                                && foliage_dynamic < MAX_FOLIAGE_DYNAMIC
                            {
                                let f = self
                                    .foliage_wind
                                    .get(&cmd.cache_handle)
                                    .copied()
                                    .unwrap_or(0.0);
                                if f > 0.0 {
                                    foliage_dynamic += 1;
                                }
                                f
                            } else {
                                0.0
                            };
                            let (wmin, wmax) =
                                transform_aabb(&cmd.model, mesh.local_min, mesh.local_max);
                            shadow_nodes.push(ShadowDrawEntry {
                                vb_idx,
                                layout: draw.layout,
                                ib_idx: vb_idx,
                                index_start: draw.first_index,
                                index_count: draw.index_count,
                                base_vertex: draw.base_vertex,
                                transform: cmd.model,
                                wmin,
                                wmax,
                                cutout_idx,
                                skinned: false,
                                // A swaying caster changes shape every frame, so it
                                // cannot share the cached static depth: signature goes
                                // to the per-frame nonce and it renders as dynamic.
                                // That is exactly the cost `foliage_shadow_motion`
                                // gates, which is why it defaults off.
                                sig: if fol > 0.0 {
                                    nonce
                                } else {
                                    entry_sig(1, cmd.cache_handle, cmd.mesh_idx as u64, &cmd.model)
                                },
                                dynamic: fol > 0.0,
                                joint_offset: 0.0,
                                foliage: fol,
                                gpu_opaque_shared: fol == 0.0
                                    && cutout_idx < 0
                                    && matches!(
                                        &mesh.geometry,
                                        gpu_driven::MeshGeometry::Shared(_)
                                    ),
                                gpu_index_start: draw.first_index,
                                gpu_base_vertex: draw.base_vertex,
                                key: caster_id(
                                    1,
                                    cmd.cache_handle,
                                    cmd.mesh_idx as u64,
                                    &cmd.model,
                                ),
                                local_cast: cmd.local_cast,
                            });
                        }
                    }
                }
            }

            // Material-system draws (terrain / building / trees rendered through
            // compiled materials). Same GpuMesh cache as drawModel — the command
            // carries a CPU-side copy of its model matrix precisely for this
            // pass. `commands` holds only the opaque + cutout buckets, so water /
            // glass / additive effects never cast. Instanced draws (the 20k-blade
            // grass field) are skipped deliberately: vs_shadow has no instance
            // stream, and per-blade grass shadows are sub-texel noise at these
            // cascade resolutions anyway.
            for cmd in self.material_system.commands.iter() {
                if cmd.instance.is_some() {
                    continue;
                }
                if let Some(Some(meshes)) = self.model_gpu_cache.get(&cmd.mesh_handle) {
                    if cmd.mesh_idx < meshes.len() {
                        let mesh = &meshes[cmd.mesh_idx];
                        let draw = self.gpu_driven.mesh_draw(&mesh.geometry, mesh.index_count);
                        let vb_idx = shadow_vbs.len();
                        shadow_vbs.push(draw.vertex);
                        shadow_ibs.push(draw.index);
                        // MASK-material meshes (leaf cards) keep their dappled
                        // alpha-tested shadows, same as the other two paths.
                        let cutout_idx = match &mesh.shadow_cutout_bg {
                            Some(bg) => {
                                let i = cutout_bgs.len();
                                cutout_bgs.push(bg);
                                i as i32
                            }
                            None => -1,
                        };
                        let (wmin, wmax) =
                            transform_aabb(&cmd.model, mesh.local_min, mesh.local_max);
                        shadow_nodes.push(ShadowDrawEntry {
                            vb_idx,
                            layout: draw.layout,
                            ib_idx: vb_idx,
                            index_start: draw.first_index,
                            index_count: draw.index_count,
                            base_vertex: draw.base_vertex,
                            transform: cmd.model,
                            wmin,
                            wmax,
                            cutout_idx,
                            skinned: false,
                            sig: entry_sig(2, cmd.mesh_handle, cmd.mesh_idx as u64, &cmd.model),
                            dynamic: false,
                            joint_offset: 0.0,
                            foliage: 0.0,
                            gpu_opaque_shared: cutout_idx < 0
                                && matches!(&mesh.geometry, gpu_driven::MeshGeometry::Shared(_)),
                            gpu_index_start: draw.first_index,
                            gpu_base_vertex: draw.base_vertex,
                            key: caster_id(2, cmd.mesh_handle, cmd.mesh_idx as u64, &cmd.model),
                            local_cast: cmd.local_cast,
                        });
                    }
                }
            }

            if let (Some(receivers), Some(camera_planes)) =
                (vsm_receiver_bounds.as_mut(), camera_planes.as_ref())
            {
                // Scene nodes can receive without casting, so gather them
                // independently from the caster list.
                for (i, (_handle, node)) in scene.nodes.iter().enumerate() {
                    if !node.visible
                        || node.gi_only
                        || !node.receive_shadow
                        || node.index_count() == 0
                        || node.gpu_vb.is_none()
                        || node.gpu_ib.is_none()
                    {
                        continue;
                    }
                    let cast_count = node
                        .active_lod_geometry()
                        .map_or(node.gpu_index_count, |g| g.2);
                    if node.cast_shadow
                        && !prev_caster_ids.is_empty()
                        && !prev_caster_ids.contains(&caster_id(
                            0,
                            i as u64,
                            cast_count as u64,
                            &node.world_transform(),
                        ))
                    {
                        continue;
                    }
                    let (wmin, wmax) =
                        transform_aabb(&node.world_transform(), node.bounds_min, node.bounds_max);
                    push_vsm_receiver(receivers, camera_planes, wmin, wmax);
                }
                // Immediate geometry has world-space bounds already.
                for call in self.draw_calls_3d.iter() {
                    if call.has_skinned {
                        continue;
                    }
                    push_vsm_receiver(receivers, camera_planes, call.wmin, call.wmax);
                }
                // Cached-model and material commands are visible main-pass
                // draws and therefore shadow receivers. Recomputing their
                // bounds is confined to the explicitly enabled VSM path.
                for cmd in self.model_draw_commands.iter() {
                    if cmd.skinned
                        || (!prev_caster_ids.is_empty()
                            && !prev_caster_ids.contains(&caster_id(
                                1,
                                cmd.cache_handle,
                                cmd.mesh_idx as u64,
                                &cmd.model,
                            )))
                    {
                        continue;
                    }
                    let Some(Some(meshes)) = self.model_gpu_cache.get(&cmd.cache_handle) else {
                        continue;
                    };
                    let Some(mesh) = meshes.get(cmd.mesh_idx) else {
                        continue;
                    };
                    let (wmin, wmax) = cmd.bounds_override.unwrap_or_else(|| {
                        transform_aabb(&cmd.model, mesh.local_min, mesh.local_max)
                    });
                    push_vsm_receiver(receivers, camera_planes, wmin, wmax);
                }
                for cmd in self.material_system.commands.iter() {
                    if cmd.instance.is_some() {
                        continue;
                    }
                    if !prev_caster_ids.is_empty()
                        && !prev_caster_ids.contains(&caster_id(
                            2,
                            cmd.mesh_handle,
                            cmd.mesh_idx as u64,
                            &cmd.model,
                        ))
                    {
                        continue;
                    }
                    let Some(Some(meshes)) = self.model_gpu_cache.get(&cmd.mesh_handle) else {
                        continue;
                    };
                    let Some(mesh) = meshes.get(cmd.mesh_idx) else {
                        continue;
                    };
                    let (wmin, wmax) = transform_aabb(&cmd.model, mesh.local_min, mesh.local_max);
                    push_vsm_receiver(receivers, camera_planes, wmin, wmax);
                }
            }

            // EN-043 — promote MOVERS to the dynamic set.
            //
            // A non-skinned cached caster whose transform changed since last frame used
            // to stay in the STATIC set with a different content signature. That
            // invalidated the cascade's cached depth, so every tree, wall and terrain
            // tile in the world re-rendered into all three cascades — every frame —
            // because one pickup was bobbing. Measured on the shooter's title screen:
            // shadow_pass GPU 6.0-7.0 ms against the 0.1-1.7 ms the cache was built to
            // deliver.
            //
            // A caster that moves is DYNAMIC, by definition. Dynamic casters draw on
            // top of the cached static depth every frame and never invalidate it, which
            // is exactly what a moving object needs and costs one draw instead of a
            // thousand.
            // (promoted: drawn in the near cascades only, so a far fan or door costs no cascade)
            let mut promoted = vec![false; shadow_nodes.len()];
            for (e, promoted) in shadow_nodes.iter_mut().zip(&mut promoted) {
                if e.dynamic {
                    continue;
                }
                caster_ids_now.insert(e.key);
                // Not here last frame at this exact transform => it moved (or is new).
                // Either way: dynamic. A first-frame caster costs one extra dynamic draw
                // and settles into the static set next frame.
                if !prev_caster_ids.is_empty() && !prev_caster_ids.contains(&e.key) {
                    e.dynamic = true;
                    e.sig = nonce;
                    *promoted = true;
                }
            }

            let cascade_planes: [[[f32; 4]; 6]; crate::shadows::NUM_CASCADES] =
                std::array::from_fn(|c| {
                    crate::scene::extract_frustum_planes(&self.shadow_map.light_vps[c])
                });
            let mut cascade_indices: [Vec<usize>; crate::shadows::NUM_CASCADES] =
                std::array::from_fn(|_| Vec::with_capacity(shadow_nodes.len()));
            // (shadow level of detail: which cascades each entry may go into, one bit each)
            let mut cascade_mask: Vec<u8> = vec![u8::MAX; shadow_nodes.len()];
            for &(b, l) in lod_pairs.iter() {
                cascade_mask[b] = ((1u32 << lod_from) - 1) as u8;
                cascade_mask[l] = !cascade_mask[b];
            }
            for (i, entry) in shadow_nodes.iter().enumerate() {
                let has_bounds = entry.wmin[0] <= entry.wmax[0];
                for c in 0..crate::shadows::NUM_CASCADES {
                    if cascade_mask[i] & (1u8 << c) == 0 {
                        continue;
                    }
                    // Moving casters stay out of the far map: they are near the
                    // camera, in the camera cascades, and drawing them would
                    // refresh the far map every frame.
                    if (far_on && c == far_cascade && entry.dynamic) || (promoted[i] && c >= 2) {
                        continue;
                    }
                    if has_bounds
                        && crate::scene::aabb_outside_frustum(
                            &cascade_planes[c],
                            entry.wmin,
                            entry.wmax,
                        )
                    {
                        continue;
                    }
                    cascade_indices[c].push(i);
                }
            }
            // Per-cascade STATIC content signature: fold every surviving
            // non-dynamic caster's identity, in draw order. The static depth
            // cache re-renders only when its cascade's VP changed, this
            // signature changed, or a whole-pass invalidator fired. Dynamic
            // casters are excluded — they draw on top of the cached static
            // depth every frame and never invalidate it.
            let mut cascade_sigs = [0u64; crate::shadows::NUM_CASCADES];
            let instanced_meshes =
                material_shadow::cached_meshes(&self.model_gpu_cache, &self.gpu_driven);
            let mut instanced_cached = [0usize; crate::shadows::NUM_CASCADES];
            for c in 0..crate::shadows::NUM_CASCADES {
                let mut h = FNV_OFFSET;
                for &ei in cascade_indices[c].iter() {
                    if shadow_nodes[ei].dynamic {
                        continue;
                    }
                    h = fnv1a_bytes(h, &shadow_nodes[ei].sig.to_le_bytes());
                }
                // Instanced materials that cast (material_shadow.rs).
                (cascade_sigs[c], instanced_cached[c]) = self
                    .material_system
                    .cached_shadow_casters(c, &cascade_planes[c], h, instanced_meshes);
            }
            let instanced_moving =
                self.material_system
                    .moving_shadow_casters(0, &cascade_planes[0], instanced_meshes);
            let dynamic_bounds: Vec<([f32; 3], [f32; 3])> = if vsm_requested {
                shadow_nodes
                    .iter()
                    .filter(|entry| entry.dynamic)
                    .map(|entry| (entry.wmin, entry.wmax))
                    .collect()
            } else {
                Vec::new()
            };
            let prepared_local_lights = if let Some(camera_planes) = camera_planes.as_ref() {
                let admitted = self
                    .shadow_map
                    .virtual_map
                    .admit_local_requests(self.current_camera_pos, camera_planes);
                let mut requested = [false; crate::virtual_shadows::VSM_MAX_LOCAL_SHADOW_REQUESTS];
                for request in self.shadow_map.virtual_map.local_requests() {
                    requested[request.light_index as usize] = true;
                }
                let mut shading_indices =
                    [u16::MAX; crate::virtual_shadows::VSM_MAX_LOCAL_SHADOW_REQUESTS];
                let original_count = self.lighting_uniforms.point_light_count[0] as usize;
                let mut compact_count = 0usize;
                for original_index in 0..original_count {
                    if requested[original_index] {
                        let Some(request) = admitted
                            .iter()
                            .find(|request| usize::from(request.light_index) == original_index)
                        else {
                            continue;
                        };
                        let mut light = self.lighting_uniforms.point_lights[original_index];
                        light.color[3] = request.intensity;
                        self.lighting_uniforms.point_lights[compact_count] = light;
                        shading_indices[original_index] = compact_count as u16;
                        compact_count += 1;
                    } else {
                        self.lighting_uniforms.point_lights[compact_count] =
                            self.lighting_uniforms.point_lights[original_index];
                        compact_count += 1;
                    }
                }
                self.lighting_uniforms.point_light_count[0] = compact_count as f32;
                self.refresh_froxel_lights();
                admitted
                    .into_iter()
                    .map(|request| {
                        let shading_index = shading_indices[request.light_index as usize];
                        debug_assert_ne!(shading_index, u16::MAX);
                        let face_vps = crate::virtual_shadows::local_shadow_face_vps(request);
                        let face_signatures = std::array::from_fn(|face| {
                            if face >= request.face_count() as usize {
                                return 0;
                            }
                            let page_planes = crate::scene::extract_frustum_planes(&face_vps[face]);
                            let mut signature =
                                fnv1a_bytes(FNV_OFFSET, bytemuck::bytes_of(&face_vps[face]));
                            for entry in &shadow_nodes {
                                if entry.wmin[0] > entry.wmax[0]
                                    || !crate::scene::aabb_outside_frustum(
                                        &page_planes,
                                        entry.wmin,
                                        entry.wmax,
                                    )
                                {
                                    signature = fnv1a_bytes(signature, &entry.sig.to_le_bytes());
                                }
                            }
                            signature
                        });
                        crate::virtual_shadows::PreparedLocalShadowLight {
                            request,
                            shading_index,
                            face_vps,
                            face_signatures,
                        }
                    })
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            self.shadow_map.virtual_map.prepare(
                &self.device,
                &self.queue,
                encoder,
                vsm_level_vps,
                vsm_projection.map(|projection| projection.cache_keys),
                cascade_sigs,
                vsm_receiver_bounds.as_deref(),
                &dynamic_bounds,
                &prepared_local_lights,
            );

            // Render each cascade. Static casters live in a cached depth
            // texture ("cached whole-scene shadows") re-rendered only when
            // the cascade's VP or static content changes; every frame the
            // live texture is refreshed by copy and the few dynamic casters
            // draw on top with Load. A cascade with no change is skipped
            // entirely. Uniform slots: static casters use the head of the
            // cascade's region, dynamic casters the reserved tail — the
            // ranges are disjoint because every write_buffer lands at
            // submit, before any encoded pass executes.
            for cascade in 0..crate::shadows::NUM_CASCADES {
                let stride = crate::shadows::SHADOW_UNIFORM_STRIDE as usize;
                let max = crate::shadows::SHADOW_MAX_NODES as usize;
                let max_dynamic = crate::shadows::SHADOW_MAX_DYNAMIC as usize;
                let max_static = max - max_dynamic;
                let cascade_base = cascade * stride * max;
                let cascade_vp = self.shadow_map.light_vps[cascade];
                let entries = &cascade_indices[cascade];

                let vp_changed = self
                    .shadow_map
                    .rendered_light_vps
                    .map(|vps| vps[cascade] != self.shadow_map.light_vps[cascade])
                    .unwrap_or(true);
                let is_far = far_on && cascade == far_cascade;
                let static_stale = if is_far {
                    far_due
                } else {
                    force_all
                        || vp_changed
                        || self.shadow_map.rendered_cascade_sig[cascade] != cascade_sigs[cascade]
                };
                let dyn_now = entries.iter().any(|&ei| shadow_nodes[ei].dynamic)
                    || (cascade == 0 && instanced_moving);
                if !static_stale && !dyn_now && !self.shadow_map.had_dynamic[cascade] {
                    // Live texture already holds exactly this content.
                    continue;
                }
                if stagger_skip[cascade] {
                    continue;
                }

                if static_stale {
                    // The far map has its own uniform buffer, sized to its casters.
                    let cap = if is_far { usize::MAX } else { max_static };
                    let static_entries: Vec<usize> = entries
                        .iter()
                        .copied()
                        .filter(|&ei| !shadow_nodes[ei].dynamic)
                        .take(cap)
                        .collect();
                    let mut far_batch = None;
                    if is_far {
                        self.shadow_map.far_state.uniforms_for(
                            &self.device,
                            &self.shadow_map.uniform_layout,
                            static_entries.len(),
                        );
                        let state = &mut self.shadow_map.far_state;
                        far_batch = Some(state.batch(&self.device, static_entries.len()));
                    }
                    // A cache that holds only the clear stays as it is while there is still
                    // nothing to draw into it: no pass (issue 375, the empty cascades under a
                    // full-screen card).
                    let nothing_static =
                        static_entries.is_empty() && instanced_cached[cascade] == 0;
                    let keep_clear = nothing_static
                        && self.shadow_map.static_cache_clear[cascade]
                        && !self.shadow_map.always_fresh
                        && !is_far;
                    if !keep_clear {
                        let (static_buffer, static_bind_group, static_base) =
                            match (is_far, self.shadow_map.far_state.uniforms.as_ref()) {
                                (true, Some(far_uniforms)) => {
                                    (&far_uniforms.0, &far_uniforms.1, 0usize)
                                }
                                _ => (
                                    &self.shadow_map.uniform_buffer,
                                    &self.shadow_map.uniform_bind_group,
                                    cascade_base,
                                ),
                            };
                        let mut uniform_data: Vec<u8> =
                            vec![0u8; stride * static_entries.len().max(1)];
                        for (slot, &ei) in static_entries.iter().enumerate() {
                            let uniforms = crate::shadows::ShadowUniforms {
                                light_vp: far_batch.as_ref().map_or(cascade_vp, |b| b.vp),
                                model: shadow_nodes[ei].transform,
                                misc: [
                                    joint_pages::joint_offset_in_page(
                                        shadow_nodes[ei].joint_offset,
                                    ),
                                    0.0,
                                    shadow_nodes[ei].foliage,
                                    0.0,
                                ],
                                wind: self.lighting_uniforms.wind,
                            };
                            let off = slot * stride;
                            uniform_data
                                [off..off + std::mem::size_of::<crate::shadows::ShadowUniforms>()]
                                .copy_from_slice(bytemuck::bytes_of(&uniforms));
                        }
                        // Each cascade owns its own slice of the uniform buffer —
                        // all write_buffer calls execute at submit, BEFORE any of
                        // the encoded passes run, so sharing one region would
                        // leave every cascade rendering with the last cascade's
                        // matrices (the no-near-shadows bug).
                        if !static_entries.is_empty() {
                            self.queue.write_buffer(
                                static_buffer,
                                static_base as u64,
                                &uniform_data[..static_entries.len() * stride],
                            );
                        }
                        {
                            let shadow_ts = profiler.pass_timestamp_writes("shadow_pass");
                            let mut shadow_pass = encoder.begin_render(&gpu::RenderTargets {
                                label: Some("shadow_pass_static"),
                                color: &[],
                                depth: Some(crate::far_shadow::static_target(
                                    &self.shadow_map,
                                    cascade,
                                    far_batch.as_ref(),
                                )),
                                timestamps: shadow_ts,
                            });

                            // Pipeline kind per caster: 0 opaque, 1 cutout, 2 skinned.
                            // Only switch when the kind changes.
                            let mut cur_kind: Option<(u8, VertexLayout)> = None;
                            for (slot, &ei) in static_entries.iter().enumerate() {
                                if far_batch.as_ref().is_some_and(|b| !b.range.contains(&slot)) {
                                    continue;
                                }
                                let entry = &shadow_nodes[ei];
                                let offset = (static_base + slot * stride) as u32;
                                let kind: u8 = if entry.skinned {
                                    2
                                } else if entry.cutout_idx >= 0 {
                                    1
                                } else {
                                    0
                                };
                                if cur_kind != Some((kind, entry.layout)) {
                                    shadow_pass.set_pipeline(
                                        self.shadow_caster_pipeline(kind, entry.layout),
                                    );
                                    cur_kind = Some((kind, entry.layout));
                                }
                                shadow_pass.set_bind_group(0, static_bind_group, &[offset]);
                                if kind == 1 {
                                    shadow_pass.set_bind_group(
                                        1,
                                        cutout_bgs[entry.cutout_idx as usize],
                                        &[],
                                    );
                                } else if kind == 2 {
                                    shadow_pass.set_bind_group(
                                        1,
                                        self.joint_page_bind_group(joint_pages::joint_page_of(
                                            entry.joint_offset,
                                        )),
                                        &[],
                                    );
                                }
                                shadow_pass
                                    .set_vertex_buffer(0, shadow_vbs[entry.vb_idx].slice(..));
                                bind_skin_zero(
                                    &mut shadow_pass,
                                    entry.layout,
                                    1,
                                    self.gpu_driven.skin_zero(),
                                );
                                shadow_pass.set_index_buffer(
                                    shadow_ibs[entry.ib_idx].slice(..),
                                    shadow_ibs[entry.ib_idx].format(),
                                );
                                shadow_pass.draw_indexed(
                                    entry.index_start..entry.index_start + entry.index_count,
                                    entry.base_vertex,
                                    0..1,
                                );
                            }
                            if far_batch.as_ref().is_none_or(|b| b.last) {
                                self.material_system.draw_shadow_casters(
                                    &self.queue,
                                    &mut shadow_pass,
                                    (cascade, material_shadow::CasterStage::Cached),
                                    far_batch.as_ref().map_or(cascade_vp, |b| b.vp),
                                    instanced_meshes,
                                );
                            }
                        }
                    }
                    self.shadow_map.static_cache_clear[cascade] = nothing_static;
                    self.shadow_map.rendered_cascade_sig[cascade] = cascade_sigs[cascade];
                    if far_batch.as_ref().is_some_and(|b| b.last) {
                        let casters = static_entries.len() + instanced_cached[cascade];
                        crate::far_shadow::finish(
                            &mut self.shadow_map,
                            encoder,
                            far_cascade,
                            casters,
                        );
                    }
                }

                // A live layer that holds only the clear, from a clear cache with no
                // dynamic caster since, needs neither the copy nor a pass.
                if !dyn_now
                    && !self.shadow_map.always_fresh
                    && self.shadow_map.static_cache_clear[cascade]
                    && self.shadow_map.live_layer_clear[cascade]
                {
                    continue;
                }

                // Refresh the live texture from the static cache, then draw
                // dynamic casters on top. With dynamic casters the refresh is
                // the first draw of their pass (`create_static_restore`): the
                // copy and the pass's load of it are both spared.
                let restore_in_pass = dyn_now && super::perf_ab::enabled("shadow_restore");
                if !restore_in_pass {
                    encoder.copy_texture_to_texture(
                        self.shadow_map.static_depth_textures[cascade].as_image_copy(),
                        gpu::TexelCopyTextureInfo {
                            texture: &self.shadow_map.depth_texture,
                            mip_level: 0,
                            origin: gpu::Origin3d {
                                x: 0,
                                y: 0,
                                z: cascade as u32,
                            },
                            aspect: gpu::TextureAspect::All,
                        },
                        gpu::Extent3d {
                            width: crate::shadows::cascade_map_size(),
                            height: crate::shadows::cascade_map_size(),
                            depth_or_array_layers: 1,
                        },
                    );
                }
                if dyn_now {
                    let dyn_base = cascade_base + stride * max_static;
                    // EN-042 — the dynamic budget can overflow, and the overflow IS
                    // dropped. Which caster gets dropped must not be an accident of
                    // queue order. It was, and it cost this project twice: both times
                    // the thing that silently vanished was the player's own shadow, and
                    // both times the frame rate went UP and looked like a win.
                    //
                    // Rank them, so if we must lose a shadow we lose one nobody misses:
                    // characters first (the shadow a player actually looks at), then
                    // other movers, then foliage — a swaying canopy shadow is soft and
                    // dappled and the most forgiving thing in the frame.
                    let mut dyn_entries: Vec<usize> = entries
                        .iter()
                        .copied()
                        .filter(|&ei| shadow_nodes[ei].dynamic)
                        .collect();
                    if dyn_entries.len() > max_dynamic {
                        dyn_entries.sort_by_key(|&ei| {
                            let e = &shadow_nodes[ei];
                            if e.skinned {
                                0u8
                            } else if e.foliage > 0.0 {
                                2u8
                            } else {
                                1u8
                            }
                        });
                        dyn_entries.truncate(max_dynamic);
                    }
                    let mut uniform_data: Vec<u8> = vec![0u8; stride * dyn_entries.len().max(1)];
                    for (slot, &ei) in dyn_entries.iter().enumerate() {
                        let uniforms = crate::shadows::ShadowUniforms {
                            light_vp: cascade_vp,
                            model: shadow_nodes[ei].transform,
                            misc: [
                                joint_pages::joint_offset_in_page(shadow_nodes[ei].joint_offset),
                                0.0,
                                shadow_nodes[ei].foliage,
                                0.0,
                            ],
                            wind: self.lighting_uniforms.wind,
                        };
                        let off = slot * stride;
                        uniform_data
                            [off..off + std::mem::size_of::<crate::shadows::ShadowUniforms>()]
                            .copy_from_slice(bytemuck::bytes_of(&uniforms));
                    }
                    if !dyn_entries.is_empty() {
                        self.queue.write_buffer(
                            &self.shadow_map.uniform_buffer,
                            dyn_base as u64,
                            &uniform_data[..dyn_entries.len() * stride],
                        );
                    }
                    {
                        let shadow_ts = profiler.pass_timestamp_writes("shadow_pass");
                        let mut shadow_pass = encoder.begin_render(&gpu::RenderTargets {
                            label: Some("shadow_pass_dynamic"),
                            color: &[],
                            depth: Some(gpu::DepthTarget::new(
                                &self.shadow_map.depth_views[cascade],
                                // The restore draw below writes
                                // every texel: nothing to load.
                                if restore_in_pass {
                                    gpu::LoadOp::Clear(1.0)
                                } else {
                                    gpu::LoadOp::Load
                                },
                                gpu::StoreOp::Store,
                            )),
                            timestamps: shadow_ts,
                        });
                        // The static depth is the base the casters draw on.
                        if restore_in_pass {
                            shadow_pass.set_pipeline(&self.shadow_map.restore_pipeline);
                            shadow_pass.set_bind_group(
                                0,
                                &self.shadow_map.restore_bind_groups[cascade],
                                &[],
                            );
                            shadow_pass.draw(0..3, 0..1);
                        }
                        let mut cur_kind: Option<(u8, VertexLayout)> = None;
                        for (slot, &ei) in dyn_entries.iter().enumerate() {
                            let entry = &shadow_nodes[ei];
                            let offset = (dyn_base + slot * stride) as u32;
                            let kind: u8 = if entry.skinned {
                                2
                            } else if entry.cutout_idx >= 0 {
                                1
                            } else {
                                0
                            };
                            if cur_kind != Some((kind, entry.layout)) {
                                shadow_pass
                                    .set_pipeline(self.shadow_caster_pipeline(kind, entry.layout));
                                cur_kind = Some((kind, entry.layout));
                            }
                            shadow_pass.set_bind_group(
                                0,
                                &self.shadow_map.uniform_bind_group,
                                &[offset],
                            );
                            if kind == 1 {
                                shadow_pass.set_bind_group(
                                    1,
                                    cutout_bgs[entry.cutout_idx as usize],
                                    &[],
                                );
                            } else if kind == 2 {
                                // Joint matrices for skinning the animated
                                // characters in the immediate-mode batch.
                                shadow_pass.set_bind_group(
                                    1,
                                    self.joint_page_bind_group(joint_pages::joint_page_of(
                                        entry.joint_offset,
                                    )),
                                    &[],
                                );
                            }
                            shadow_pass.set_vertex_buffer(0, shadow_vbs[entry.vb_idx].slice(..));
                            bind_skin_zero(
                                &mut shadow_pass,
                                entry.layout,
                                1,
                                self.gpu_driven.skin_zero(),
                            );
                            shadow_pass.set_index_buffer(
                                shadow_ibs[entry.ib_idx].slice(..),
                                shadow_ibs[entry.ib_idx].format(),
                            );
                            shadow_pass.draw_indexed(
                                entry.index_start..entry.index_start + entry.index_count,
                                entry.base_vertex,
                                0..1,
                            );
                        }
                        if cascade == 0 && instanced_moving {
                            self.material_system.draw_shadow_casters(
                                &self.queue,
                                &mut shadow_pass,
                                (cascade, material_shadow::CasterStage::Moving),
                                cascade_vp,
                                instanced_meshes,
                            );
                        }
                    }
                }
                self.shadow_map.had_dynamic[cascade] = dyn_now;
                self.shadow_map.live_layer_clear[cascade] =
                    self.shadow_map.static_cache_clear[cascade] && !dyn_now;
                self.shadow_map.live_cascade_generation[cascade] =
                    self.shadow_map.live_cascade_generation[cascade].wrapping_add(1);
            }

            // Issue #132 — render a bounded number of dirty directional
            // pages. Static pages persist. Up to four pages touched by bounded
            // dynamic/skinned casters are rebuilt with current-frame geometry;
            // excess work remains dirty and therefore samples live CSM.
            self.vsm_gpu_casters.reset_stats();
            let pending_vsm_pages = self.shadow_map.virtual_map.pending().to_vec();
            if !pending_vsm_pages.is_empty() {
                profiler.begin("virtual_shadow_pages");
                let stride = crate::shadows::SHADOW_UNIFORM_STRIDE as usize;
                let max_entries = crate::shadows::SHADOW_MAX_NODES as usize;
                let max_dynamic = crate::shadows::SHADOW_MAX_DYNAMIC as usize;
                let max_static = max_entries - max_dynamic;
                let page_region = stride * max_entries;
                let mut rendered_vsm_pages = Vec::with_capacity(pending_vsm_pages.len());
                let mut dynamic_overlay_rendered_pages = 0usize;
                let mut dynamic_overlay_draws = 0usize;
                let mut dynamic_overlay_deferred_pages = 0usize;
                let mut page_cutout_draws = 0usize;
                let mut page_skinned_draws = 0usize;

                struct VsmPageWork {
                    request: crate::virtual_shadows::PageRequest,
                    page_vp: [[f32; 4]; 4],
                    page_entries: Vec<usize>,
                    gpu_range: std::ops::Range<u32>,
                    dynamic_overlay: bool,
                    signature: u64,
                }
                let gpu_casters_enabled = self.vsm_gpu_casters.enabled();
                let mut gpu_page_count = 0usize;
                let mut gpu_casters = Vec::new();
                let mut max_gpu_page_candidates = 0usize;
                let mut page_work = Vec::with_capacity(pending_vsm_pages.len());

                for request in pending_vsm_pages.iter() {
                    if let Some(local_light_index) = request.page.local_light_index() {
                        let Some(local) = prepared_local_lights
                            .iter()
                            .find(|local| local.request.light_index == local_light_index)
                        else {
                            continue;
                        };
                        let face = request.page.level as usize;
                        let page_vp = local.face_vps[face];
                        let page_planes = crate::scene::extract_frustum_planes(&page_vp);
                        let page_entries: Vec<_> = shadow_nodes
                            .iter()
                            .enumerate()
                            .filter_map(|(entry_index, entry)| {
                                (entry.wmin[0] > entry.wmax[0]
                                    || !crate::scene::aabb_outside_frustum(
                                        &page_planes,
                                        entry.wmin,
                                        entry.wmax,
                                    ))
                                .then_some(entry_index)
                            })
                            .collect();
                        // Never publish a partial local shadow. The page stays
                        // dirty and the light stays suppressed until its full
                        // caster set fits the fixed per-page draw allocation.
                        if page_entries.len() > max_entries {
                            continue;
                        }
                        page_work.push(VsmPageWork {
                            request: *request,
                            page_vp,
                            page_entries,
                            gpu_range: 0..0,
                            dynamic_overlay: false,
                            signature: local.face_signatures[face],
                        });
                        continue;
                    }
                    let level = request.page.level as usize;
                    let page_vp = crate::virtual_shadows::directional_page_vp(
                        vsm_level_vps[level],
                        request.page,
                    );
                    let page_planes = crate::scene::extract_frustum_planes(&page_vp);
                    let dynamic_overlay = self
                        .shadow_map
                        .virtual_map
                        .dynamic_overlay_contains(request.page);
                    let gpu_scan = gpu_casters_enabled
                        && !dynamic_overlay
                        && cascade_indices[level].len() <= max_entries;
                    let mut gpu_candidate_indices = Vec::new();
                    let mut page_entries = Vec::new();
                    if gpu_scan {
                        gpu_candidate_indices.reserve(cascade_indices[level].len());
                        page_entries.reserve(cascade_indices[level].len());
                        for &entry_index in &cascade_indices[level] {
                            let entry = &shadow_nodes[entry_index];
                            if entry.dynamic
                                || (entry.wmin[0] <= entry.wmax[0]
                                    && crate::scene::aabb_outside_frustum(
                                        &page_planes,
                                        entry.wmin,
                                        entry.wmax,
                                    ))
                            {
                                continue;
                            }
                            if entry.gpu_opaque_shared {
                                gpu_candidate_indices.push(entry_index);
                            }
                            page_entries.push(entry_index);
                        }
                    } else {
                        page_entries.extend(
                            cascade_indices[level]
                                .iter()
                                .copied()
                                .filter(|&entry_index| {
                                    let entry = &shadow_nodes[entry_index];
                                    !entry.dynamic
                                        && (entry.wmin[0] > entry.wmax[0]
                                            || !crate::scene::aabb_outside_frustum(
                                                &page_planes,
                                                entry.wmin,
                                                entry.wmax,
                                            ))
                                })
                                .take(if dynamic_overlay {
                                    max_static
                                } else {
                                    max_entries
                                }),
                        );
                    }
                    let use_gpu =
                        gpu_candidate_indices.len() >= vsm_gpu_casters::VSM_GPU_CASTER_MIN_DRAWS;
                    max_gpu_page_candidates =
                        max_gpu_page_candidates.max(gpu_candidate_indices.len());
                    if use_gpu {
                        page_entries
                            .retain(|&entry_index| !shadow_nodes[entry_index].gpu_opaque_shared);
                    }
                    if dynamic_overlay {
                        let mut dynamic_entries: Vec<usize> = cascade_indices[level]
                            .iter()
                            .copied()
                            .filter(|&entry_index| {
                                let entry = &shadow_nodes[entry_index];
                                entry.dynamic
                                    && (entry.wmin[0] > entry.wmax[0]
                                        || !crate::scene::aabb_outside_frustum(
                                            &page_planes,
                                            entry.wmin,
                                            entry.wmax,
                                        ))
                            })
                            .collect();
                        dynamic_entries.sort_by_key(|&entry_index| {
                            let entry = &shadow_nodes[entry_index];
                            if entry.skinned {
                                0u8
                            } else if entry.foliage > 0.0 {
                                2u8
                            } else {
                                1u8
                            }
                        });
                        dynamic_entries.truncate(max_dynamic);
                        page_entries.extend(dynamic_entries);
                        if dynamic_overlay_draws + page_entries.len()
                            > crate::virtual_shadows::VSM_DYNAMIC_OVERLAY_DRAW_BUDGET
                        {
                            dynamic_overlay_deferred_pages += 1;
                            continue;
                        }
                        dynamic_overlay_draws += page_entries.len();
                    }

                    let mut gpu_range = 0..0;
                    if use_gpu {
                        gpu_page_count += 1;
                        let gpu_start = gpu_casters.len() as u32;
                        for entry_index in gpu_candidate_indices {
                            let entry = &shadow_nodes[entry_index];
                            gpu_casters.push(vsm_gpu_casters::VsmGpuCaster {
                                clip_from_local: mat4_multiply(page_vp, entry.transform),
                                draw: [
                                    entry.index_count,
                                    entry.gpu_index_start,
                                    entry.gpu_base_vertex as u32,
                                    0,
                                ],
                            });
                        }
                        gpu_range = gpu_start..gpu_casters.len() as u32;
                    }
                    page_work.push(VsmPageWork {
                        request: *request,
                        page_vp,
                        page_entries,
                        gpu_range,
                        dynamic_overlay,
                        signature: cascade_sigs[level],
                    });
                }
                if gpu_page_count == 0 {
                    gpu_casters.clear();
                }
                self.vsm_gpu_casters
                    .record_scan(page_work.len(), max_gpu_page_candidates);
                let gpu_active = self.vsm_gpu_casters.prepare(
                    &self.device,
                    &self.queue,
                    gpu_page_count,
                    &gpu_casters,
                );
                debug_assert!(
                    gpu_active || gpu_casters.is_empty(),
                    "qualified VSM GPU caster work must prepare successfully"
                );

                for (page_slot, work) in page_work.iter().enumerate() {
                    let request = &work.request;
                    let page_vp = work.page_vp;
                    let page_entries = &work.page_entries;
                    let mut uniform_data = vec![0u8; stride * page_entries.len().max(1)];
                    for (slot, &entry_index) in page_entries.iter().enumerate() {
                        let entry = &shadow_nodes[entry_index];
                        let uniforms = crate::shadows::ShadowUniforms {
                            light_vp: page_vp,
                            model: entry.transform,
                            misc: [
                                joint_pages::joint_offset_in_page(entry.joint_offset),
                                0.0,
                                entry.foliage,
                                0.0,
                            ],
                            wind: self.lighting_uniforms.wind,
                        };
                        let offset = slot * stride;
                        uniform_data[offset
                            ..offset + std::mem::size_of::<crate::shadows::ShadowUniforms>()]
                            .copy_from_slice(bytemuck::bytes_of(&uniforms));
                    }
                    let page_base = page_slot * page_region;
                    if !page_entries.is_empty() {
                        self.queue.write_buffer(
                            self.shadow_map
                                .virtual_map
                                .render_uniform_buffer()
                                .expect("pending VSM pages require GPU resources"),
                            page_base as u64,
                            &uniform_data[..page_entries.len() * stride],
                        );
                    }

                    {
                        let page_view = self
                            .shadow_map
                            .virtual_map
                            .physical_page_view(request.physical_page)
                            .expect("resident VSM page requires a physical view");
                        let vsm_uniforms = self
                            .shadow_map
                            .virtual_map
                            .render_uniform_bind_group()
                            .expect("pending VSM pages require render uniforms");
                        let shadow_ts = profiler.pass_timestamp_writes("virtual_shadow_pages");
                        let mut page_pass = encoder.begin_render(&gpu::RenderTargets {
                            label: Some("virtual_shadow_page"),
                            color: &[],
                            depth: Some(gpu::DepthTarget::new(
                                page_view,
                                gpu::LoadOp::Clear(1.0),
                                gpu::StoreOp::Store,
                            )),
                            timestamps: shadow_ts,
                        });
                        if gpu_active && !work.gpu_range.is_empty() {
                            let (vertex, index) = self.gpu_driven.shared_geometry();
                            self.vsm_gpu_casters.draw_page(
                                &mut page_pass,
                                work.gpu_range.clone(),
                                vertex,
                                index,
                            );
                        }
                        let mut current_kind: Option<(u8, VertexLayout)> = None;
                        for (slot, &entry_index) in page_entries.iter().enumerate() {
                            let entry = &shadow_nodes[entry_index];
                            let offset = (page_base + slot * stride) as u32;
                            let kind = if entry.skinned {
                                2
                            } else if entry.cutout_idx >= 0 {
                                1
                            } else {
                                0
                            };
                            page_cutout_draws += usize::from(kind == 1);
                            page_skinned_draws += usize::from(kind == 2);
                            if current_kind != Some((kind, entry.layout)) {
                                page_pass
                                    .set_pipeline(self.shadow_caster_pipeline(kind, entry.layout));
                                current_kind = Some((kind, entry.layout));
                            }
                            page_pass.set_bind_group(0, vsm_uniforms, &[offset]);
                            if kind == 1 {
                                page_pass.set_bind_group(
                                    1,
                                    cutout_bgs[entry.cutout_idx as usize],
                                    &[],
                                );
                            } else if kind == 2 {
                                page_pass.set_bind_group(
                                    1,
                                    self.joint_page_bind_group(joint_pages::joint_page_of(
                                        entry.joint_offset,
                                    )),
                                    &[],
                                );
                            }
                            page_pass.set_vertex_buffer(0, shadow_vbs[entry.vb_idx].slice(..));
                            bind_skin_zero(
                                &mut page_pass,
                                entry.layout,
                                1,
                                self.gpu_driven.skin_zero(),
                            );
                            page_pass.set_index_buffer(
                                shadow_ibs[entry.ib_idx].slice(..),
                                shadow_ibs[entry.ib_idx].format(),
                            );
                            page_pass.draw_indexed(
                                entry.index_start..entry.index_start + entry.index_count,
                                entry.base_vertex,
                                0..1,
                            );
                        }
                    }
                    rendered_vsm_pages.push((request.page, work.signature));
                    dynamic_overlay_rendered_pages += usize::from(work.dynamic_overlay);
                }
                self.shadow_map
                    .virtual_map
                    .finish_rendered_pages(&self.queue, &rendered_vsm_pages);
                self.shadow_map.virtual_map.record_dynamic_overlay_work(
                    dynamic_overlay_rendered_pages,
                    dynamic_overlay_draws,
                    dynamic_overlay_deferred_pages,
                    page_cutout_draws,
                    page_skinned_draws,
                );
                profiler.end("virtual_shadow_pages");
            }
            // Character shadow tiles (crate::character_shadows): every frame,
            // after joint_flush (this frame's poses), from the whole caster list.
            if let Some(tiles) = self.shadow_map.character.as_ref() {
                profiler.begin("character_shadow_tiles");
                let mut casters = std::mem::take(&mut self.character_shadows.casters);
                casters.clear();
                casters.extend(
                    shadow_nodes
                        .iter()
                        .map(|e| crate::character_shadows::Caster {
                            wmin: e.wmin,
                            wmax: e.wmax,
                            character: (e.skinned && e.wmin[0] <= e.wmax[0])
                                .then(|| e.joint_offset.to_bits()),
                            dynamic: e.dynamic,
                        }),
                );
                // The cascades' light direction (it may hold still while the sun
                // turns a little): the tiles' seed reprojects their static depth,
                // which needs the same direction.
                let cascade_dir =
                    crate::character_shadows::light_dir_of(&self.shadow_map.light_vps[0]);
                let camera_vp = mat4_multiply(
                    self.current_proj_matrix_unjittered,
                    self.current_view_matrix,
                );
                let plans = self.character_shadows.plan(
                    &casters,
                    cascade_dir,
                    self.current_camera_pos,
                    Some(&camera_vp),
                    crate::shadows::cascade_map_size(),
                );
                let stride = crate::shadows::SHADOW_UNIFORM_STRIDE as usize;
                let region = stride * crate::character_shadows::TILE_MAX_CASTERS;
                self.character_shadows.casters = casters;
                // Each tile's seed: the finest cascade that holds the whole tile,
                // not the far layer (drawn with an older projection), not one
                // whose static cache holds only the clear.
                let tile_size = crate::shadows::cascade_map_size();
                let seeds: Vec<Option<usize>> = plans
                    .iter()
                    .enumerate()
                    .map(|(tile, plan)| {
                        (0..crate::shadows::NUM_CASCADES).find_map(|c| {
                            if (far_on && c == crate::shadows::NUM_CASCADES - 1)
                                || self.shadow_map.static_cache_clear[c]
                            {
                                return None;
                            }
                            let seed = crate::character_shadows::seed_params(
                                &plan.params.vp,
                                tile_size,
                                &self.shadow_map.light_vps[c],
                                tile_size,
                            )?;
                            self.queue.write_buffer(
                                &tiles.seed_uniforms,
                                tile as u64 * crate::character_shadows::SEED_STRIDE,
                                bytemuck::bytes_of(&seed),
                            );
                            Some(c)
                        })
                    })
                    .collect();
                let mut uniform_data = std::mem::take(&mut self.character_shadows.uniform_data);
                for (tile, plan) in plans.iter().enumerate() {
                    uniform_data.clear();
                    uniform_data.resize(stride * plan.casters.len().max(1), 0);
                    for (slot, &ei) in plan.casters.iter().enumerate() {
                        let entry = &shadow_nodes[ei];
                        let uniforms = crate::shadows::ShadowUniforms {
                            light_vp: plan.params.vp,
                            model: entry.transform,
                            misc: [
                                joint_pages::joint_offset_in_page(entry.joint_offset),
                                0.0,
                                entry.foliage,
                                0.0,
                            ],
                            wind: self.lighting_uniforms.wind,
                        };
                        let offset = slot * stride;
                        uniform_data[offset
                            ..offset + std::mem::size_of::<crate::shadows::ShadowUniforms>()]
                            .copy_from_slice(bytemuck::bytes_of(&uniforms));
                    }
                    let base = tile * region;
                    if !plan.casters.is_empty() {
                        self.queue.write_buffer(
                            &tiles.caster_uniforms,
                            base as u64,
                            &uniform_data[..plan.casters.len() * stride],
                        );
                    }
                    let tile_ts = profiler.pass_timestamp_writes("character_shadow_tiles");
                    let mut tile_pass = encoder.begin_render(&gpu::RenderTargets {
                        label: Some("character_shadow_tile"),
                        color: &[],
                        depth: Some(gpu::DepthTarget::new(
                            &tiles.tile_views[tile],
                            gpu::LoadOp::Clear(1.0),
                            gpu::StoreOp::Store,
                        )),
                        timestamps: tile_ts,
                    });
                    if let Some(cascade) = seeds[tile] {
                        tile_pass.set_pipeline(&tiles.seed_pipeline);
                        tile_pass.set_bind_group(
                            0,
                            &tiles.seed_bind_groups[cascade],
                            &[(tile as u64 * crate::character_shadows::SEED_STRIDE) as u32],
                        );
                        tile_pass.draw(0..3, 0..1);
                    }
                    let mut current_kind: Option<(u8, VertexLayout)> = None;
                    for (slot, &ei) in plan.casters.iter().enumerate() {
                        let entry = &shadow_nodes[ei];
                        let kind = if entry.skinned {
                            2
                        } else if entry.cutout_idx >= 0 {
                            1
                        } else {
                            0
                        };
                        if current_kind != Some((kind, entry.layout)) {
                            tile_pass.set_pipeline(self.shadow_caster_pipeline(kind, entry.layout));
                            current_kind = Some((kind, entry.layout));
                        }
                        tile_pass.set_bind_group(
                            0,
                            &tiles.caster_bind_group,
                            &[(base + slot * stride) as u32],
                        );
                        if kind == 1 {
                            tile_pass.set_bind_group(1, cutout_bgs[entry.cutout_idx as usize], &[]);
                        } else if kind == 2 {
                            tile_pass.set_bind_group(
                                1,
                                self.joint_page_bind_group(joint_pages::joint_page_of(
                                    entry.joint_offset,
                                )),
                                &[],
                            );
                        }
                        tile_pass.set_vertex_buffer(0, shadow_vbs[entry.vb_idx].slice(..));
                        bind_skin_zero(
                            &mut tile_pass,
                            entry.layout,
                            1,
                            self.gpu_driven.skin_zero(),
                        );
                        tile_pass.set_index_buffer(
                            shadow_ibs[entry.ib_idx].slice(..),
                            shadow_ibs[entry.ib_idx].format(),
                        );
                        tile_pass.draw_indexed(
                            entry.index_start..entry.index_start + entry.index_count,
                            entry.base_vertex,
                            0..1,
                        );
                    }
                }
                self.character_shadows.uniform_data = uniform_data;
                let params = crate::character_shadows::params_for(&plans, self.taa_enabled);
                if self.character_shadows.written != Some(params) {
                    self.queue
                        .write_buffer(&tiles.params_buffer, 0, bytemuck::bytes_of(&params));
                    self.character_shadows.written = Some(params);
                }
                profiler.end("character_shadow_tiles");
            }
            // Shadow cubes of the few local lights a game asked for, drawn
            // from the same caster lists (renderer/local_light_shadows.rs).
            let proxies = Self::lamp_proxies(
                &self.lamp_proxy_draws,
                &self.model_gpu_cache,
                &self.gpu_driven,
            );
            let local_inputs = local_light_shadows::PassInputs {
                queue: &self.queue,
                nodes: &shadow_nodes,
                vbs: &shadow_vbs,
                ibs: &shadow_ibs,
                cutout_bgs: &cutout_bgs,
                pipeline: &self.shadow_map.pipeline,
                pipeline_cutout: &self.shadow_map.pipeline_cutout,
                pipeline_skinned: &self.shadow_map.pipeline_skinned,
                skin_zero: self.gpu_driven.skin_zero(),
                joint_pages: joint_pages::JointPageBindGroups {
                    first: &self.joint_bind_group,
                    extra: &self.joint_extra_pages,
                },
                camera_pos: self.current_camera_pos,
                camera_planes: crate::scene::extract_frustum_planes(&mat4_multiply(
                    self.current_proj_matrix_unjittered,
                    self.current_view_matrix,
                )),
                wind: self.lighting_uniforms.wind,
                proxies: &proxies,
            };
            self.shadow_map
                .local_lights
                .record(encoder, profiler, &local_inputs);
            // Cache bookkeeping — next frame skips every cascade whose VP
            // and caster content stay put.
            self.shadow_caster_tf = caster_ids_now;
            self.shadow_map.rendered_light_vps = Some(self.shadow_map.light_vps);
            self.shadow_map.rendered_light_dir = Some(light_dir);
            self.shadow_map.rendered_scene_version = scene_ver;
            self.shadow_map.dirty = false;
        } else {
            self.shadow_map.local_lights.skip_frame(&self.queue);
        }

        profiler.end("shadow_pass");
    }
}

#[cfg(test)]
#[path = "shadow_empty_cascade_tests.rs"]
mod empty_cascade_tests;
