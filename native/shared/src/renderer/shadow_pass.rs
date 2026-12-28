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
    pub(crate) cor: Option<gpu::BindGroup>,
    pub(crate) skinned: bool,
    // Content identity for the per-cascade cache: stable across
    // frames for static casters, salted with `frame_nonce` for
    // animated ones so their cascades re-render every frame.
    pub(crate) sig: u64,
    /// Which levels of its base texture cut it (`Renderer::shadow_cut`); 0 = solid or never
    /// raised. Beside `sig`: the same caster with another outline.
    pub(crate) cut: u32,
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
    /// Drawn with a pose: a figure's mesh, its rigid ones too (a moving prop is `dynamic`, not this).
    pub(crate) posed: bool,
    // Foliage wind amount for this caster (0 = rigid). Non-zero makes the
    // caster MOVE, which is why it also forces `dynamic` — a swaying tree
    // cannot reuse its cached static shadow depth.
    pub(crate) foliage: f32,
    // The impulse field's bend (amount, height) of a static cached model; 0 = unbent. Like
    // the wind it makes the caster move, so it forces `dynamic` (sun cascades only).
    pub(crate) bend: [f32; 2],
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
    /// What submitted it, for debug logs (`BLOOM_SHADOW_FACELOG`).
    pub(crate) origin: CasterOrigin,
}

/// Where a shadow caster came from: a handle a log can name it by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CasterOrigin {
    /// A scene node, by its handle's bits.
    Node(u64),
    /// A segment of the immediate 3D batch, by its order this frame.
    Immediate(u32),
    /// Mesh `mesh` of the cached model `model` (`drawModel`, material commands).
    Model { model: u64, mesh: u32 },
    /// A figure's proxy, drawn into the lamps' cubes and other figures' shadow tiles only.
    Proxy { model: u64, mesh: u32 },
}

impl ShadowDrawEntry {
    /// `sig` with the cut: what a cache holding this caster was drawn from.
    fn content(&self) -> u64 {
        match self.cut {
            0 => self.sig,
            cut => fnv1a_bytes(self.sig, &cut.to_le_bytes()),
        }
    }

    /// The figure's model this is a moving mesh (or the proxy) of, for the character shadow tiles:
    /// its pose's offset and the model. None without bounds: such a mesh is always drawn itself.
    fn figure(&self) -> Option<(u32, u64)> {
        let (CasterOrigin::Model { model, .. } | CasterOrigin::Proxy { model, .. }) = self.origin
        else {
            return None;
        };
        (self.posed && self.wmin[0] <= self.wmax[0]).then(|| (self.joint_offset.to_bits(), model))
    }

    pub(super) fn cached_skin(
        cmd: &CachedModelDraw,
        mesh: &GpuMesh,
        draw: &MeshDrawRef<'_>,
        vb_idx: usize,
        cutout_idx: i32,
        nonce: u64,
    ) -> Option<Self> {
        if !cmd.skinned {
            return None;
        }
        // Rigid parts can morph too. Packed vertices need the rigid pipeline.
        let (wmin, wmax) = cmd
            .bounds_override
            .unwrap_or(([1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]));
        Some(ShadowDrawEntry {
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
            cor: mesh.skin_group(cmd).cloned(),
            skinned: draw.layout == VertexLayout::Full96,
            sig: nonce,
            cut: 0,
            dynamic: true,
            joint_offset: cmd.joint_offset,
            posed: true,
            foliage: 0.0,
            bend: [0.0; 2],
            gpu_opaque_shared: false,
            gpu_index_start: draw.first_index,
            gpu_base_vertex: draw.base_vertex,
            key: 0,
            local_cast: cmd.local_cast,
            origin: CasterOrigin::Model {
                model: cmd.cache_handle,
                mesh: cmd.mesh_idx as u32,
            },
        })
    }

    /// As [`Self::kind`], with 6 (opaque) and 7 (cutout) for a bent caster: the sun
    /// cascades' bent pipelines (`shadow_bend.rs`) where the shadow map has them.
    pub(super) fn sun_kind(&self, sm: &crate::shadows::ShadowMap) -> u8 {
        self.bent_kind(sm.bend.as_ref())
    }

    /// As [`Self::kind`], 6 or 7 for a bent caster where `bend` has its pipelines.
    pub(super) fn bent_kind(&self, bend: Option<&crate::shadow_bend::ShadowBend>) -> u8 {
        if self.bend[0] > 0.0 && !self.skinned && bend.is_some() {
            6 + u8::from(self.cutout_idx >= 0)
        } else {
            self.kind()
        }
    }

    /// Bind the field for a bent caster of `kind` (after [`Self::bind_caster`]).
    pub(super) fn bind_bend<'a>(
        pass: &mut gpu::RenderPass<'a>,
        bend: Option<&'a crate::shadow_bend::ShadowBend>,
        kind: u8,
    ) {
        if let (6 | 7, Some(bend)) = (kind, bend) {
            pass.set_bind_group(u32::from(kind == 7) + 1, &bend.group, &[]);
        }
    }

    pub(super) fn kind(&self) -> u8 {
        if self.skinned {
            2 + u8::from(self.cor.is_some()) + 2 * u8::from(self.cutout_idx >= 0)
        } else {
            u8::from(self.cutout_idx >= 0)
        }
    }
    pub(super) fn bind_caster<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        pages: joint_pages::JointPageBindGroups<'a>,
        cutouts: &[&'a gpu::BindGroup],
    ) {
        if self.skinned {
            pass.set_bind_group(1, self.joints(pages), &[]);
        }
        if self.cutout_idx >= 0 {
            pass.set_bind_group(
                if self.skinned { 2 } else { 1 },
                cutouts[self.cutout_idx as usize],
                &[],
            );
        }
    }

    pub(super) fn joints<'a>(
        &'a self,
        pages: joint_pages::JointPageBindGroups<'a>,
    ) -> &'a gpu::BindGroup {
        self.cor
            .as_ref()
            .unwrap_or_else(|| pages.get(joint_pages::joint_page_of(self.joint_offset)))
    }
}

/// Cosine of the angle a light may turn before staggered shadow cascades are
/// redrawn from its new direction (0.15 degrees).
const STAGGER_LIGHT_HOLD_COS: f64 = 0.999_996_573;

/// The shadow pipeline of a caster of `kind` (0 opaque, 1 cutout, 2 linear, 3 CoR, 4 and 5 masked, 6 and 7 bent) whose vertex buffer
/// holds `layout`. Skinned casters are always 96-byte.
fn caster_pipeline(
    sm: &crate::shadows::ShadowMap,
    kind: u8,
    layout: VertexLayout,
) -> &gpu::RenderPipeline {
    match (kind, sm.bend.as_ref()) {
        (6, Some(bend)) => return bend.opaque.get(layout),
        (7, Some(bend)) => return bend.cutout.get(layout),
        _ => {}
    }
    match kind {
        1 | 7 => sm.pipeline_cutout.get(layout),
        4 | 5 => sm.pipeline_skinned_cutout.for_skin(kind == 5),
        2 | 3 => {
            debug_assert_eq!(layout, VertexLayout::Full96);
            sm.pipeline_skinned.for_skin(kind == 3)
        }
        _ => sm.pipeline.get(layout),
    }
}

/// What drawing the frame's casters reads from the renderer, borrowed field by field so the
/// passes can hold it while they change the shadow state.
pub(super) struct CasterDraw<'a> {
    pub imposters: Option<&'a imposter::System>,
    pub queue: &'a gpu::Queue,
    pub device: &'a gpu::Device,
    pub material_system: &'a material_system::MaterialSystem,
    pub gpu_driven: &'a gpu_driven::GpuDrivenRenderer,
    pub model_gpu_cache: &'a std::collections::HashMap<u64, Option<Vec<GpuMesh>>>,
    pub joint_pages: joint_pages::JointPageBindGroups<'a>,
    pub wind: [f32; 4],
    pub nodes: &'a [ShadowDrawEntry],
    pub vbs: &'a [&'a gpu::Buffer],
    pub ibs: &'a [&'a IndexBuffer],
    pub cutout_bgs: &'a [&'a gpu::BindGroup],
}

/// The frame's plan the cascades and pages follow, worked out before them.
pub(super) struct Plan<'a> {
    pub cascade_indices: &'a [Vec<usize>; crate::shadows::NUM_CASCADES],
    pub cascade_sigs: [u64; crate::shadows::NUM_CASCADES],
    pub instanced_cached: [usize; crate::shadows::NUM_CASCADES],
    pub instanced_moving: [bool; crate::shadows::NUM_CASCADES],
    pub stagger_skip: [bool; crate::shadows::NUM_CASCADES],
    pub force_all: bool,
    pub far_cascade: usize,
    pub far_on: bool,
    pub far_due: bool,
    pub vsm_level_vps: [[[f32; 4]; 4]; crate::virtual_shadows::VSM_CLIP_LEVELS as usize],
    pub prepared_local_lights: &'a [crate::virtual_shadows::PreparedLocalShadowLight],
    /// Virtual-geometry instances holding still that reach each cascade (0
    /// without any).
    pub virtual_casters: [usize; crate::shadows::NUM_CASCADES],
    /// A virtual-geometry instance that moves this frame reaches the cascade.
    pub virtual_moving: [bool; crate::shadows::NUM_CASCADES],
    /// Entries of virtual models' stand-in meshes that cast nothing this
    /// frame (their clusters do), in order; empty without virtual casting.
    pub stand_ins: &'a [usize],
}

impl Renderer {
    /// The caster pipeline of `kind` and `layout` (for tests that draw a caster themselves).
    #[cfg(test)]
    pub(super) fn shadow_caster_pipeline(
        &self,
        kind: u8,
        layout: VertexLayout,
    ) -> &gpu::RenderPipeline {
        caster_pipeline(&self.shadow_map, kind, layout)
    }

    pub(super) fn cached_cutout<'a>(
        &self,
        cmd: &CachedModelDraw,
        mesh: &'a GpuMesh,
        cutouts: &mut Vec<&'a gpu::BindGroup>,
    ) -> i32 {
        let Some(bg) = &mesh.shadow_cutout_bg else {
            return -1;
        };
        // Ordinary skinned figures have always cast solid silhouettes.
        if cmd.skinned && !self.has_centers(cmd.cache_handle) {
            return -1;
        }
        cutouts.push(bg);
        (cutouts.len() - 1) as i32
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
            // Virtual geometry casts its own clusters into the cascades, the
            // character tiles, the virtual shadow pages and the lights' cubes
            // (virtual_geometry_shadows.rs); its stand-in meshes then stay
            // out of all of them.
            #[cfg(feature = "models3d")]
            let virtual_casting = self.virtual_geometry.as_mut().is_some_and(|state| {
                state.begin_shadow_frame(&self.device, gpu::TextureFormat::Depth32Float)
            });
            #[cfg(not(feature = "models3d"))]
            let virtual_casting = false;
            #[allow(unused_mut)]
            let mut scene_bounds =
                scene.compute_shadow_bounds_with_refraction(self.imported_refraction_enabled);
            // Virtual instances drawn without a scene node (`drawModelVirtual`)
            // have no stand-in to widen the cascades' depth range: theirs does.
            #[cfg(feature = "models3d")]
            if let Some((min, max)) = self
                .virtual_geometry
                .as_ref()
                .filter(|_| virtual_casting)
                .and_then(|state| state.shadow_bounds())
            {
                let (mut bmin, mut bmax) = scene_bounds.unwrap_or((min, max));
                for axis in 0..3 {
                    bmin[axis] = bmin[axis].min(min[axis]);
                    bmax[axis] = bmax[axis].max(max[axis]);
                }
                scene_bounds = Some((bmin, bmax));
            }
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
                && !self.material_system.instance_cull.has_split_casters()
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

            self.material_system.instance_cull.cull_lights(
                encoder,
                &self.queue,
                &self.shadow_map.light_vps,
            );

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
                // .w = the mip bias of material textures (mip_bias.rs).
                self.mip_bias(),
            ];
            self.lighting_uniforms.shadow_view_matrix = self.current_view_matrix;
            // Shadow-flicker fix: the material system's PerView buffer was
            // uploaded before this fit ran and still carries LAST frame's
            // cascade VPs. Patch its shadow fields so material-path
            // receivers sample the depth maps with the same matrices the
            // maps are rendered with this frame. (.w is the mip bias, which
            // a material takes only by asking for it: `bloom_mip_bias()`.)
            self.material_system.refresh_shadow_uniforms(
                &self.queue,
                self.lighting_uniforms.shadow_cascade_splits,
                self.lighting_uniforms.shadow_view_matrix,
                self.shadow_map.light_vps,
            );

            // Cache gate, stage 1 — whole-pass invalidators. A change in the
            // scene is none of them: a caster's signature carries all that its
            // depth is drawn from, so it redraws the cascades it is in, and
            // one node that moves every frame does not redraw them all. Per-cascade
            // staleness (VP compare + caster-content signature) is decided
            // after the caster lists are built. Texel-snap + radius
            // quantization + re-fit slack in `compute_cascade_vps` make the
            // per-cascade VP compare exact, so a kept VP + unchanged content
            // means the cascade's cached depth texture is still valid.
            let light_changed = self
                .shadow_map
                .rendered_light_dir
                .map(|cached| cached != light_dir)
                .unwrap_or(true);
            let force_all = self.shadow_map.always_fresh
                || self.shadow_map.dirty
                || light_changed
                || self.shadow_map.rendered_light_vps.is_none();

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
            // A scene node's: by its handle, not its place in the list (a node made or destroyed
            // before it would rename it), with what else its depth is drawn from.
            fn node_sig(
                handle: f64,
                node: &crate::scene::SceneNode,
                level: i32,
                index_count: u32,
                transform: &[[f32; 4]; 4],
            ) -> u64 {
                let h = entry_sig(0, handle.to_bits(), index_count as u64, transform);
                fnv1a_bytes(h, bytemuck::cast_slice(&node.shadow_content(level)))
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
            self.count_cut_shadows();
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
            // Entries of virtual models' stand-in meshes.
            let mut stand_ins: Vec<usize> = Vec::new();
            for (handle, node) in scene.nodes.iter() {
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
                let base_level = if lod.is_some() { node.active_lod() } else { -1 };
                if node.shadow_proxy {
                    stand_ins.push(shadow_nodes.len());
                }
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
                    cor: None,
                    skinned: false,
                    sig: node_sig(handle, node, base_level, index_count, &world_transform),
                    cut: self.shadow_cut(node.material.texture_idx, cutout_idx),
                    dynamic: false,
                    joint_offset: 0.0,
                    posed: false,
                    foliage: 0.0,
                    bend: [0.0; 2],
                    gpu_opaque_shared: gpu_shared_draw.is_some() && cutout_idx < 0,
                    gpu_index_start: gpu_shared_draw.map_or(0, |draw| draw.0),
                    gpu_base_vertex: gpu_shared_draw.map_or(0, |draw| draw.1),
                    key: caster_id(0, handle.to_bits(), index_count as u64, &world_transform),
                    local_cast: node.local_cast_shadow,
                    origin: CasterOrigin::Node(handle.to_bits()),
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
                            if node.shadow_proxy {
                                stand_ins.push(shadow_nodes.len());
                            }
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
                                cor: None,
                                skinned: false,
                                sig: node_sig(handle, node, k, lcount, &world_transform),
                                cut: 0,
                                dynamic: false,
                                joint_offset: 0.0,
                                posed: false,
                                foliage: 0.0,
                                bend: [0.0; 2],
                                gpu_opaque_shared: lshared.is_some(),
                                gpu_index_start: lshared.map_or(0, |draw| draw.0),
                                gpu_base_vertex: lshared.map_or(0, |draw| draw.1),
                                key: caster_id(
                                    0,
                                    handle.to_bits(),
                                    lcount as u64,
                                    &world_transform,
                                ),
                                local_cast: false,
                                origin: CasterOrigin::Node(handle.to_bits()),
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
                        cor: None,
                        skinned: true,
                        sig: nonce,
                        cut: 0,
                        dynamic: true,
                        joint_offset: 0.0,
                        posed: false,
                        foliage: 0.0,
                        bend: [0.0; 2],
                        gpu_opaque_shared: false,
                        gpu_index_start: 0,
                        gpu_base_vertex: 0,
                        key: 0,
                        local_cast: true,
                        origin: CasterOrigin::Immediate(0),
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
                            cor: None,
                            skinned: call.has_skinned,
                            sig: if call.has_skinned {
                                nonce
                            } else {
                                call.content_hash
                            },
                            cut: 0,
                            dynamic: true,
                            joint_offset: 0.0,
                            posed: false,
                            foliage: 0.0,
                            bend: [0.0; 2],
                            gpu_opaque_shared: false,
                            gpu_index_start: 0,
                            gpu_base_vertex: 0,
                            key: 0,
                            local_cast: call.local_cast,
                            origin: CasterOrigin::Immediate(ci as u32),
                        });
                    }
                }
            }

            // Foliage promoted to the dynamic set this frame. Capped well below
            // SHADOW_MAX_DYNAMIC so the characters — whose shadows are the ones a
            // player actually looks at — always keep their slots.
            const MAX_FOLIAGE_DYNAMIC: u32 = 24;
            let mut foliage_dynamic: u32 = 0;
            // Bent casters in a moving field: their own budget, half the dynamic set.
            const MAX_BEND_DYNAMIC: u32 = crate::shadows::SHADOW_MAX_DYNAMIC / 2;
            let mut bent_dynamic: u32 = 0;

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
                        let cutout_idx = self.cached_cutout(cmd, mesh, &mut cutout_bgs);
                        if let Some(entry) = ShadowDrawEntry::cached_skin(
                            cmd, mesh, &draw, vb_idx, cutout_idx, nonce,
                        ) {
                            shadow_nodes.push(entry);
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
                            // A bent caster leans up to its amount and gives way to bodies:
                            // its box grows by that (and a metre for the bodies) for culling.
                            let bend = self
                                .impulse_bend
                                .get(&cmd.cache_handle)
                                .copied()
                                .unwrap_or([0.0; 2]);
                            let (mut wmin, mut wmax) =
                                transform_aabb(&cmd.model, mesh.local_min, mesh.local_max);
                            if bend[0] > 0.0 {
                                for i in [0, 2] {
                                    wmin[i] -= bend[0] + 1.0;
                                    wmax[i] += bend[0] + 1.0;
                                }
                            }
                            // It moves only while the field around it does
                            // (impulse_activity.rs); otherwise its bent shadow stays in the
                            // cached static depth like any still caster.
                            let bending = bend[0] > 0.0
                                && bent_dynamic < MAX_BEND_DYNAMIC
                                && self
                                    .impulse_field
                                    .activity
                                    .active([wmin[0], wmin[2]], [wmax[0], wmax[2]]);
                            bent_dynamic += u32::from(bending);
                            let moving = fol > 0.0 || bending;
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
                                cor: None,
                                skinned: false,
                                // A swaying caster changes shape every frame, so it
                                // cannot share the cached static depth: signature goes
                                // to the per-frame nonce and it renders as dynamic.
                                // That is exactly the cost `foliage_shadow_motion`
                                // gates, which is why it defaults off.
                                sig: if moving {
                                    nonce
                                } else {
                                    // (with the bend it is drawn at while the field is still)
                                    fnv1a_bytes(
                                        entry_sig(
                                            1,
                                            cmd.cache_handle,
                                            cmd.mesh_idx as u64,
                                            &cmd.model,
                                        ),
                                        bytemuck::bytes_of(&bend),
                                    )
                                },
                                cut: self.shadow_cut(mesh.material_textures[0], cutout_idx),
                                dynamic: moving,
                                joint_offset: 0.0,
                                posed: false,
                                foliage: fol,
                                bend,
                                gpu_opaque_shared: !moving
                                    && bend[0] == 0.0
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
                                origin: CasterOrigin::Model {
                                    model: cmd.cache_handle,
                                    mesh: cmd.mesh_idx as u32,
                                },
                            });
                        }
                    }
                }
            }

            // Instance streams and field deformation need the material's own vertex shader.
            for cmd in self.material_system.commands.iter() {
                if cmd.instance.is_some() || self.material_system.reads_impulse(cmd.material) {
                    continue;
                }
                if let Some(Some(meshes)) = self.model_gpu_cache.get(&cmd.mesh_handle) {
                    if cmd.mesh_idx < meshes.len() {
                        let mesh = &meshes[cmd.mesh_idx];
                        let draw = self.gpu_driven.mesh_draw(&mesh.geometry, mesh.index_count);
                        let vb_idx = shadow_vbs.len();
                        let skin = cmd.skin.as_ref();
                        shadow_vbs
                            .push(skin.and_then(|s| s.vertex.as_ref()).unwrap_or(draw.vertex));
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
                        let (wmin, wmax) = if let Some(skin) = skin {
                            skin.bounds.unwrap_or(([1.; 3], [-1.; 3]))
                        } else {
                            transform_aabb(&cmd.model, mesh.local_min, mesh.local_max)
                        };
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
                            cor: skin
                                .filter(|s| s.cor)
                                .and_then(|s| mesh.cor_group(s.offset))
                                .cloned(),
                            skinned: skin.is_some() && !mesh.joint_bounds.is_empty(),
                            sig: if skin.is_some() {
                                nonce
                            } else {
                                entry_sig(2, cmd.mesh_handle, cmd.mesh_idx as u64, &cmd.model)
                            },
                            cut: self.shadow_cut(mesh.material_textures[0], cutout_idx),
                            dynamic: skin.is_some(),
                            joint_offset: skin.map_or(0.0, |s| s.offset),
                            posed: skin.is_some(),
                            foliage: 0.0,
                            bend: [0.0; 2],
                            gpu_opaque_shared: skin.is_none()
                                && cutout_idx < 0
                                && matches!(&mesh.geometry, gpu_driven::MeshGeometry::Shared(_)),
                            gpu_index_start: draw.first_index,
                            gpu_base_vertex: draw.base_vertex,
                            key: caster_id(2, cmd.mesh_handle, cmd.mesh_idx as u64, &cmd.model),
                            local_cast: cmd.local_cast,
                            origin: CasterOrigin::Model {
                                model: cmd.mesh_handle,
                                mesh: cmd.mesh_idx as u32,
                            },
                        });
                    }
                }
            }

            if let (Some(receivers), Some(camera_planes)) =
                (vsm_receiver_bounds.as_mut(), camera_planes.as_ref())
            {
                // Scene nodes can receive without casting, so gather them
                // independently from the caster list.
                for (handle, node) in scene.nodes.iter() {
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
                            handle.to_bits(),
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
                // Virtual instances receive too: their pixels are shaded with
                // the pages like any other (a virtual model's stand-in node,
                // `gi_only` above, is no receiver; its instance is).
                #[cfg(feature = "models3d")]
                if let Some(state) = self.virtual_geometry.as_mut() {
                    for (wmin, wmax) in state.shadow_receiver_bounds() {
                        push_vsm_receiver(receivers, camera_planes, wmin, wmax);
                    }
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
            if virtual_casting {
                // The clusters cast into the cascades and the lights' cubes
                // themselves; the stand-ins would cast a second time.
                for &i in &stand_ins {
                    cascade_mask[i] = 0;
                    shadow_nodes[i].local_cast = false;
                }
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
            #[allow(unused_mut)] // filled only with models3d
            let mut virtual_casters = [0usize; crate::shadows::NUM_CASCADES];
            #[allow(unused_mut)]
            let mut virtual_moving = [false; crate::shadows::NUM_CASCADES];
            for c in 0..crate::shadows::NUM_CASCADES {
                let mut h = FNV_OFFSET;
                for &ei in cascade_indices[c].iter() {
                    if shadow_nodes[ei].dynamic {
                        continue;
                    }
                    h = fnv1a_bytes(h, &shadow_nodes[ei].content().to_le_bytes());
                }
                // Virtual instances are static casters of the cascade: one
                // that moves redraws the cascades it is in.
                #[cfg(feature = "models3d")]
                if virtual_casting {
                    if let Some(state) = self.virtual_geometry.as_ref() {
                        let (signature, count) = state.shadow_signature(&cascade_planes[c]);
                        h = fnv1a_bytes(h, &signature.to_le_bytes());
                        virtual_casters[c] = count;
                        // Movers stay out of the far map, as other movers do.
                        virtual_moving[c] = !(far_on && c == far_cascade)
                            && state.shadow_moving(&cascade_planes[c]);
                    }
                }
                // Instanced materials that cast (material_shadow.rs).
                (cascade_sigs[c], instanced_cached[c]) = self
                    .material_system
                    .cached_shadow_casters(c, &cascade_planes[c], h, instanced_meshes);
            }
            let instanced_moving = std::array::from_fn(|c| {
                self.material_system
                    .moving_shadow_casters(c, &cascade_planes[c], instanced_meshes)
            });
            #[allow(unused_mut)] // virtual movers only with models3d
            let mut dynamic_bounds: Vec<([f32; 3], [f32; 3])> = if vsm_requested {
                shadow_nodes
                    .iter()
                    .filter(|entry| entry.dynamic)
                    .map(|entry| (entry.wmin, entry.wmax))
                    .collect()
            } else {
                Vec::new()
            };
            // Moving virtual instances redraw the pages they touch every
            // frame, as other movers do; the pages' static content leaves
            // them out (`shadow_signature`).
            #[cfg(feature = "models3d")]
            if vsm_requested && virtual_casting {
                if let Some(state) = self.virtual_geometry.as_ref() {
                    dynamic_bounds.extend(state.shadow_moving_bounds());
                }
            }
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
                            for (index, entry) in shadow_nodes.iter().enumerate() {
                                // (the clusters cast in the stand-ins' place)
                                if virtual_casting && stand_ins.binary_search(&index).is_ok() {
                                    continue;
                                }
                                if entry.wmin[0] > entry.wmax[0]
                                    || !crate::scene::aabb_outside_frustum(
                                        &page_planes,
                                        entry.wmin,
                                        entry.wmax,
                                    )
                                {
                                    signature =
                                        fnv1a_bytes(signature, &entry.content().to_le_bytes());
                                }
                            }
                            // Virtual instances: those holding still as
                            // static casters of the face; one that moves
                            // redraws it every frame, as a moving ordinary
                            // caster (its signature carries the frame).
                            #[cfg(feature = "models3d")]
                            if let Some(state) =
                                self.virtual_geometry.as_ref().filter(|_| virtual_casting)
                            {
                                let (still, _) = state.shadow_signature(&page_planes);
                                signature = fnv1a_bytes(signature, &still.to_le_bytes());
                                if state.shadow_moving(&page_planes) {
                                    signature = fnv1a_bytes(
                                        signature,
                                        &self.shadow_map.frame_nonce.to_le_bytes(),
                                    );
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
            let draw = CasterDraw {
                imposters: self.imposters.as_deref().filter(|s| {
                    s.active() || self.material_system.instance_cull.has_split_casters()
                }),
                queue: &self.queue,
                device: &self.device,
                material_system: &self.material_system,
                gpu_driven: &self.gpu_driven,
                model_gpu_cache: &self.model_gpu_cache,
                joint_pages: joint_pages::JointPageBindGroups {
                    first: &self.joint_bind_group,
                    extra: &self.joint_extra_pages,
                },
                wind: self.lighting_uniforms.wind,
                nodes: &shadow_nodes,
                vbs: &shadow_vbs,
                ibs: &shadow_ibs,
                cutout_bgs: &cutout_bgs,
            };
            let plan = Plan {
                cascade_indices: &cascade_indices,
                cascade_sigs,
                instanced_cached,
                instanced_moving,
                stagger_skip,
                force_all,
                far_cascade,
                far_on,
                far_due,
                vsm_level_vps,
                prepared_local_lights: &prepared_local_lights,
                virtual_casters,
                virtual_moving,
                stand_ins: if virtual_casting { &stand_ins } else { &[] },
            };
            #[cfg(feature = "models3d")]
            let virtual_geometry = self
                .virtual_geometry
                .as_mut()
                .filter(|state| virtual_casting && state.shadows_active());
            #[cfg(not(feature = "models3d"))]
            let virtual_geometry = virtual_casters::NoVirtualCasters;
            // BLOOM_SHADOW_FACELOG="node:<handle>": what each cascade's cache does
            // this frame, worked out before the cascades record it.
            let sun_log = sun_log::wanted().then(|| {
                sun_log::cache_work(
                    &self.shadow_map,
                    force_all,
                    &cascade_sigs,
                    &stagger_skip,
                    far_on.then_some(far_cascade),
                    far_due,
                )
            });
            let mut sun_tiles: Option<Vec<sun_log::Tile>> = None;
            cascades::record(
                &mut self.shadow_map,
                &draw,
                &plan,
                encoder,
                profiler,
                virtual_geometry,
            );

            // Issue #132 — render a bounded number of dirty directional
            // pages. Static pages persist. Up to four pages touched by bounded
            // dynamic/skinned casters are rebuilt with current-frame geometry;
            // excess work remains dirty and therefore samples live CSM.
            #[cfg(feature = "models3d")]
            let page_virtual = self
                .virtual_geometry
                .as_mut()
                .filter(|state| virtual_casting && state.shadows_active());
            #[cfg(not(feature = "models3d"))]
            let page_virtual = virtual_casters::NoVirtualCasters;
            virtual_pages::record(
                &mut self.shadow_map,
                &mut self.vsm_gpu_casters,
                &draw,
                &plan,
                encoder,
                profiler,
                page_virtual,
            );
            // The figures' proxies: casters for the tiles and the lamps' cubes below.
            let proxies = Self::proxy_casters(
                &self.morph,
                &self.proxy_draws,
                &self.model_gpu_cache,
                &self.gpu_driven,
            );
            // Character shadow tiles (crate::character_shadows): every frame,
            // after joint_flush (this frame's poses), from the whole caster list.
            if let Some(tiles) = self.shadow_map.character.as_ref() {
                profiler.begin("character_shadow_tiles");
                // A tile's caster by its index in the plan's list: the frame's, then the proxies.
                let caster_at = |i: usize| match i.checked_sub(shadow_nodes.len()) {
                    None => {
                        let e = &shadow_nodes[i];
                        (e, shadow_vbs[e.vb_idx], shadow_ibs[e.ib_idx])
                    }
                    Some(i) => {
                        let e = &proxies.nodes[i];
                        (e, proxies.vbs[e.vb_idx], proxies.ibs[e.ib_idx])
                    }
                };
                let mut casters = std::mem::take(&mut self.character_shadows.casters);
                casters.clear();
                // (with no tile in use the plan is empty: nothing to list)
                if self.character_shadows.active > 0 {
                    casters.extend(shadow_nodes.iter().enumerate().map(|(i, e)| {
                        // Where the clusters cast, a stand-in is in no tile.
                        if virtual_casting && stand_ins.binary_search(&i).is_ok() {
                            return crate::character_shadows::Caster::NONE;
                        }
                        crate::character_shadows::Caster {
                            wmin: e.wmin,
                            wmax: e.wmax,
                            character: (e.skinned && e.wmin[0] <= e.wmax[0])
                                .then(|| e.joint_offset.to_bits()),
                            figure: e.figure(),
                            stand_in: false,
                            dynamic: e.dynamic,
                            triangles: e.index_count / 3,
                        }
                    }));
                    casters.extend(proxies.nodes.iter().map(|e| {
                        crate::character_shadows::Caster {
                            wmin: e.wmin,
                            wmax: e.wmax,
                            character: None,
                            figure: e.figure(),
                            stand_in: true,
                            dynamic: true,
                            triangles: e.index_count / 3,
                        }
                    }));
                }
                // The cascades' light direction (it may hold still while the sun
                // turns a little): the tiles' seed reprojects their static depth,
                // which needs the same direction.
                let cascade_dir =
                    crate::character_shadows::light_dir_of(&self.shadow_map.light_vps[0]);
                let camera_vp = mat4_multiply(
                    self.current_proj_matrix_unjittered,
                    self.current_view_matrix,
                );
                // the picture's pixels a metre at 1 m (its output height: TAA resolves to it)
                let output_h = self.render_extent().1 as f32 / self.render_scale.max(0.01);
                let pixels_per_m = 0.5 * output_h * self.current_proj_matrix_unjittered[1][1].abs();
                let plans = self.character_shadows.plan(
                    &casters,
                    cascade_dir,
                    self.current_camera_pos,
                    Some(&camera_vp),
                    crate::shadows::cascade_map_size(),
                    Some(pixels_per_m),
                );
                // No character in range: no tile pass below, and the scene pass keeps the
                // characters on their own pipelines, without the tiles' lookup.
                self.character_shadows.assigned = plans.len() as u32;
                let stride = crate::shadows::SHADOW_UNIFORM_STRIDE as usize;
                let region = stride * crate::character_shadows::TILE_MAX_CASTERS;
                self.character_shadows.casters = casters;
                // Each tile's seed: the finest cascade that holds the whole tile,
                // not the far layer (drawn with an older projection), not one
                // whose static cache holds only the clear.
                let tile_size = crate::shadows::cascade_map_size();
                // (cascade, and the instances of a seed by cells: 0 for the full-tile triangle)
                let seeds: Vec<Option<(usize, u32)>> = plans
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
                                plan.res,
                                &self.shadow_map.light_vps[c],
                                tile_size,
                            )?;
                            self.queue.write_buffer(
                                &tiles.seed_uniforms,
                                tile as u64 * crate::character_shadows::SEED_STRIDE,
                                bytemuck::bytes_of(&seed),
                            );
                            Some((c, seed.cell_instances(plan.res)))
                        })
                    })
                    .collect();
                if sun_log.is_some() {
                    sun_tiles = Some(sun_log::tiles(&plans, &seeds, |i| caster_at(i).0));
                }
                let mut uniform_data = std::mem::take(&mut self.character_shadows.uniform_data);
                // Virtual geometry in a tile, as ordinary casters are: still
                // instances near the character at the tile's texels (the rest
                // come with the seed), movers anywhere in the tile; two views
                // a tile, culled to those parts, error in the tile's texels.
                #[cfg(feature = "models3d")]
                let mut tile_virtual = self
                    .virtual_geometry
                    .as_mut()
                    .filter(|state| virtual_casting && state.shadows_active());
                #[cfg(not(feature = "models3d"))]
                let mut tile_virtual = virtual_casters::NoVirtualCasters;
                for (tile, plan) in plans.iter().enumerate() {
                    let tile_planes = crate::scene::extract_frustum_planes(&plan.params.vp);
                    let near_planes = virtual_casters::tile_near_planes(
                        &plan.params.vp,
                        cascade_dir,
                        [plan.params.lo[0], plan.params.lo[1], plan.params.lo[2]],
                        [plan.params.hi[0], plan.params.hi[1], plan.params.hi[2]],
                        crate::character_shadows::NEAR_STATIC_REACH,
                    );
                    let virtual_slot = virtual_casters::FIRST_TILE_SLOT + 2 * tile as u32;
                    let virtual_still = virtual_casters::signature(&tile_virtual, &near_planes)
                        .is_some()
                        && virtual_casters::record_view(
                            &mut tile_virtual,
                            &self.queue,
                            encoder,
                            profiler,
                            virtual_slot,
                            plan.params.vp,
                            &near_planes,
                            [0.0; 3],
                            plan.res,
                            virtual_casters::ViewKind::Sun,
                            virtual_casters::Which::Still,
                        );
                    uniform_data.clear();
                    uniform_data.resize(stride * plan.casters.len().max(1), 0);
                    for (slot, &ei) in plan.casters.iter().enumerate() {
                        let entry = caster_at(ei).0;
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
                    // (the tile's corner of the layer: its size follows the character's on screen)
                    let res = plans[tile].res as f32;
                    tile_pass.set_viewport(0.0, 0.0, res, res, 0.0, 1.0);
                    if let Some((cascade, cells)) = seeds[tile] {
                        tile_pass.set_pipeline(if cells > 0 {
                            &tiles.seed_cells_pipeline
                        } else {
                            &tiles.seed_pipeline
                        });
                        tile_pass.set_bind_group(
                            0,
                            &tiles.seed_bind_groups[cascade],
                            &[(tile as u64 * crate::character_shadows::SEED_STRIDE) as u32],
                        );
                        // (one quad a cascade texel, or the full-tile triangle)
                        match cells {
                            0 => tile_pass.draw(0..3, 0..1),
                            n => tile_pass.draw(0..6, 0..n),
                        }
                    }
                    let mut current_kind: Option<(u8, VertexLayout)> = None;
                    for (slot, &ei) in plan.casters.iter().enumerate() {
                        let (entry, vertices, indices) = caster_at(ei);
                        let kind = entry.kind();
                        if current_kind != Some((kind, entry.layout)) {
                            tile_pass.set_pipeline(caster_pipeline(
                                &self.shadow_map,
                                kind,
                                entry.layout,
                            ));
                            current_kind = Some((kind, entry.layout));
                        }
                        tile_pass.set_bind_group(
                            0,
                            &tiles.caster_bind_group,
                            &[(base + slot * stride) as u32],
                        );
                        entry.bind_caster(
                            &mut tile_pass,
                            joint_pages::JointPageBindGroups {
                                first: &self.joint_bind_group,
                                extra: &self.joint_extra_pages,
                            },
                            &cutout_bgs,
                        );
                        tile_pass.set_vertex_buffer(0, vertices.slice(..));
                        bind_skin_zero(
                            &mut tile_pass,
                            entry.layout,
                            1,
                            self.gpu_driven.skin_zero(),
                        );
                        tile_pass.set_index_buffer(indices.slice(..), indices.format());
                        tile_pass.draw_indexed(
                            entry.index_start..entry.index_start + entry.index_count,
                            entry.base_vertex,
                            0..1,
                        );
                    }
                    if virtual_still {
                        virtual_casters::draw(&tile_virtual, &mut tile_pass, virtual_slot);
                    }
                    drop(tile_pass);
                    // The movers' selection replaces the still one: over the
                    // finished tile, in a pass of their own.
                    if virtual_casters::moving(&tile_virtual, &tile_planes)
                        && virtual_casters::record_view(
                            &mut tile_virtual,
                            &self.queue,
                            encoder,
                            profiler,
                            virtual_slot + 1,
                            plan.params.vp,
                            &tile_planes,
                            [0.0; 3],
                            plan.res,
                            virtual_casters::ViewKind::Sun,
                            virtual_casters::Which::Moving,
                        )
                    {
                        let mut moving_pass = encoder.begin_render(&gpu::RenderTargets {
                            label: Some("character_shadow_tile_virtual_movers"),
                            color: &[],
                            depth: Some(gpu::DepthTarget::new(
                                &tiles.tile_views[tile],
                                gpu::LoadOp::Load,
                                gpu::StoreOp::Store,
                            )),
                            timestamps: profiler.pass_timestamp_writes("character_shadow_tiles"),
                        });
                        let res = plan.res as f32;
                        moving_pass.set_viewport(0.0, 0.0, res, res, 0.0, 1.0);
                        virtual_casters::draw(&tile_virtual, &mut moving_pass, virtual_slot + 1);
                    }
                }
                self.character_shadows.uniform_data = uniform_data;
                self.character_shadows.drawn_sizes.clear();
                self.character_shadows
                    .drawn_sizes
                    .extend(plans.iter().map(|plan| plan.res));
                self.character_shadows.seed_cells.clear();
                (self.character_shadows.seed_cells)
                    .extend(seeds.iter().map(|seed| seed.map_or(0, |(_, cells)| cells)));
                self.character_shadows.drawn_load.clear();
                self.character_shadows
                    .drawn_load
                    .extend(plans.iter().map(|plan| {
                        plan.casters.iter().fold([0u32; 4], |mut load, &i| {
                            let e = caster_at(i).0;
                            let k = if e.dynamic { 0 } else { 2 };
                            load[k] += 1;
                            load[k + 1] = load[k + 1].saturating_add(e.index_count / 3);
                            load
                        })
                    }));
                self.character_shadows.drawn_figures.clear();
                (self.character_shadows.drawn_figures).extend(plans.iter().map(|p| p.figures));
                let params =
                    crate::character_shadows::params_for(&plans, self.taa_enabled, tile_size);
                if self.character_shadows.written != Some(params) {
                    self.queue
                        .write_buffer(&tiles.params_buffer, 0, bytemuck::bytes_of(&params));
                    self.character_shadows.written = Some(params);
                }
                profiler.end("character_shadow_tiles");
            }
            // Shadow cubes of the few local lights a game asked for, drawn
            // from the same caster lists (renderer/local_light_shadows.rs).
            let local_inputs = local_light_shadows::PassInputs {
                queue: &self.queue,
                nodes: &shadow_nodes,
                vbs: &shadow_vbs,
                ibs: &shadow_ibs,
                cutout_bgs: &cutout_bgs,
                pipeline: &self.shadow_map.pipeline,
                pipeline_cutout: &self.shadow_map.pipeline_cutout,
                bend: self.shadow_map.bend.as_ref(),
                pipeline_skinned: &self.shadow_map.pipeline_skinned,
                pipeline_skinned_cutout: &self.shadow_map.pipeline_skinned_cutout,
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
                names: local_light_shadows::CasterNames {
                    scene,
                    models: &self.model_gpu_cache,
                },
            };
            // The cubes' static faces take the virtual clusters too.
            #[cfg(feature = "models3d")]
            let virtual_geometry = self
                .virtual_geometry
                .as_mut()
                .filter(|state| virtual_casting && state.shadows_active());
            #[cfg(not(feature = "models3d"))]
            let virtual_geometry = virtual_casters::NoVirtualCasters;
            self.shadow_map
                .local_lights
                .record(encoder, profiler, &local_inputs, virtual_geometry);
            if let Some(cache) = sun_log {
                sun_log::log(&sun_log::SunFrame {
                    frame: self.shadow_map.local_lights.frame(),
                    nodes: &shadow_nodes,
                    names: &local_inputs.names,
                    cascade_indices: &cascade_indices,
                    cache,
                    light_vps: &self.shadow_map.light_vps,
                    splits: self.shadow_map.cascade_splits,
                    map_size: crate::shadows::cascade_map_size(),
                    view: self.current_view_matrix,
                    camera_pos: self.current_camera_pos,
                    light_size: self.lighting_uniforms.light_color[3],
                    tent4: self.lighting_uniforms.dir_light_count[3] > 0.5,
                    portrait: self.weather_params[3] > 0.0,
                    tiles: self.shadow_map.character.as_ref().and(sun_tiles.as_deref()),
                    tiles_active: self.character_shadows.active,
                    tile_range: self.character_shadows.range,
                });
            }
            // Cache bookkeeping — next frame skips every cascade whose VP
            // and caster content stay put.
            self.shadow_caster_tf = caster_ids_now;
            self.shadow_map.rendered_light_vps = Some(self.shadow_map.light_vps);
            self.shadow_map.rendered_light_dir = Some(light_dir);
            self.shadow_map.dirty = false;
        } else {
            self.shadow_map.local_lights.skip_frame(&self.queue);
            // (no sun shadow, no tile)
            self.character_shadows.draw_none();
        }

        profiler.end("shadow_pass");
    }
}

#[path = "shadow_cascades.rs"]
mod cascades;
use super::local_light_shadows::face_log::sun_log;
#[path = "shadow_virtual_casters.rs"]
pub(crate) mod virtual_casters;
#[path = "shadow_virtual_pages.rs"]
mod virtual_pages;

#[cfg(test)]
#[path = "shadow_empty_cascade_tests.rs"]
mod empty_cascade_tests;
#[cfg(test)]
#[path = "shadow_signature_tests.rs"]
mod signature_tests;
