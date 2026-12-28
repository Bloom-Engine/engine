//! Model draw submission: cached-model draw commands and the
//! immediate-mode mesh path (incl. GPU-skinning joint-pose plumbing).
//! Split from renderer/mod.rs (2000-line file policy — same pattern as
//! shadow_pass.rs).

use super::skin_lod::PoseKey;
use super::weighted_transparency::BlendPlacement;
use super::*;
use crate::gpu;

/// What popping the staged-pose queue gave a draw.
pub(super) enum StagedSkin {
    /// No pose was staged for this draw.
    Nothing,
    /// The pose is in the frame's palette at this absolute offset.
    At(f32),
    /// A pose was staged but the palette has no room for it. The draw must
    /// be skipped: no slot holds its matrices.
    Dropped,
}

/// Previous transform for one ordinary cached-model instance. Calls are paired
/// by stable submission slot, with the handle preventing a newly spawned
/// different model from inheriting the departed instance's velocity.
#[derive(Clone, Copy)]
struct CachedModelMotionEntry {
    handle_bits: u64,
    model: [[f32; 4]; 4],
}

#[derive(Default)]
pub(super) struct CachedModelMotionHistory {
    // CPU metadata only: feeds the existing prev_mvp uniform and adds no GPU
    // allocation or pass. Skinned draws own keyed palette history instead.
    previous: Vec<CachedModelMotionEntry>,
    current: Vec<CachedModelMotionEntry>,
    slot: usize,
}

pub(super) fn cached_model_subset_is_canonical<I>(mesh_count: usize, mesh_indices: I) -> bool
where
    I: Iterator<Item = usize>,
{
    let mut previous = None;
    for mesh_index in mesh_indices {
        if mesh_index >= mesh_count || previous.is_some_and(|value| mesh_index <= value) {
            return false;
        }
        previous = Some(mesh_index);
    }
    true
}

impl Renderer {
    /// A posed skinned model's world bounds from its meshes' per-joint rest
    /// bounds (`GpuMesh::joint_bounds`), padded for the wind's sway, or None
    /// when a mesh names a joint past the model's palette (the rest-box union
    /// is used then). The palette is `frame_joint_data[jstart..]`.
    pub(super) fn skinned_bounds(
        &self,
        handle_bits: u64,
        model_matrix: &[[f32; 4]; 4],
        range: std::ops::Range<usize>,
        flagged: bool,
        selection: &skin_lod::Selection,
    ) -> Option<([f32; 3], [f32; 3])> {
        const SWAY_PAD: f32 = 0.1;
        let meshes = self.model_gpu_cache.get(&handle_bits)?.as_ref()?;
        let palette = &self.frame_joint_data[range];
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        let mut grow = |(m0, m1): ([f32; 3], [f32; 3])| {
            for a in 0..3 {
                lo[a] = lo[a].min(m0[a]);
                hi[a] = hi[a].max(m1[a]);
            }
        };
        for ((lo, hi), joints, rigid, centers) in selection.base_bounds(meshes) {
            if lo[0] > hi[0] {
                continue;
            }
            if (joints.is_empty() && !flagged) || joints.len() > palette.len() {
                return None;
            }
            for (j, &(b0, b1)) in joints.iter().enumerate() {
                if b0[0] <= b1[0] {
                    grow(super::transform_aabb(&palette[j], b0, b1));
                }
            }
            for (center, matrix) in centers.iter().zip(palette) {
                if let Some(bounds) = center.posed(matrix) {
                    grow(bounds);
                }
            }
            let (r0, r1) = rigid;
            if r0[0] <= r1[0] {
                grow(super::transform_aabb(model_matrix, r0, r1));
            }
        }
        if lo[0] > hi[0] {
            return None;
        }
        Some((lo.map(|v| v - SWAY_PAD), hi.map(|v| v + SWAY_PAD)))
    }

    pub(super) fn begin_skin_motion_frame(&mut self) {
        self.skin_motion_epoch = self.skin_motion_epoch.wrapping_add(1);
        std::mem::swap(
            &mut self.skin_unkeyed_previous,
            &mut self.skin_unkeyed_current,
        );
        self.skin_unkeyed_previous_count = self.skin_unkeyed_slot;
        self.skin_unkeyed_slot = 0;
    }

    pub(super) fn begin_cached_model_frame(&mut self) {
        self.model_draw_commands.clear();
        self.proxy_draws.clear();
        self.character_shadows.poses.clear();
        self.strand_light.levels.begin_frame();
        std::mem::swap(
            &mut self.cached_model_motion.previous,
            &mut self.cached_model_motion.current,
        );
        self.cached_model_motion.current.clear();
        self.cached_model_motion.slot = 0;
    }

    /// Drop what is kept per animation handle (`key`, as passed to
    /// `set_joint_matrices_scaled`): its last pose for motion vectors, its
    /// last morph weights and its morphed vertex buffers. For an animation
    /// that is freed; a handle used again starts with no history.
    pub fn forget_animation(&mut self, key: u64) {
        self.skin_prev_palettes.remove(&key);
        self.morph.forget_animation(key);
        self.skin_lod.forget_animation(key);
    }

    /// How many animation handles have a kept pose and how many morphed
    /// vertex buffers are live (for leak checks).
    pub fn animation_history_counts(&self) -> (usize, usize) {
        (self.skin_prev_palettes.len(), self.morph.instance_count())
    }

    pub(super) fn reset_model_motion_history(&mut self) {
        self.material_system.reset_motion_history();
        self.cached_model_motion.previous.clear();
        self.skin_unkeyed_previous.clear();
        self.skin_unkeyed_current.clear();
        self.skin_unkeyed_previous_count = 0;
        self.skin_unkeyed_slot = 0;
        self.skin_prev_palettes.clear();
        self.morph.reset_history();
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
    pub(super) fn cached_model_motion_stats(&self) -> (usize, usize) {
        let history = &self.cached_model_motion;
        let bytes = (history.previous.capacity() + history.current.capacity())
            * std::mem::size_of::<CachedModelMotionEntry>();
        (history.current.len(), bytes)
    }

    #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
    pub(super) fn unkeyed_skin_motion_stats(&self) -> (usize, usize) {
        let palettes = [&self.skin_unkeyed_previous, &self.skin_unkeyed_current];
        let outer = palettes
            .iter()
            .map(|values| {
                values
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Vec<[[f32; 4]; 4]>>())
            })
            .sum::<usize>();
        let inner = palettes
            .iter()
            .flat_map(|values| values.iter())
            .map(|palette| {
                palette
                    .capacity()
                    .saturating_mul(std::mem::size_of::<[[f32; 4]; 4]>())
            })
            .sum::<usize>();
        (self.skin_unkeyed_slot, outer.saturating_add(inner))
    }

    /// Set a single joint matrix for testing (joint_index 0-127).
    pub fn set_joint_test(&mut self, joint_index: usize, angle: f32) {
        if joint_index >= 128 {
            return;
        }
        let c = angle.cos();
        let s = angle.sin();
        let mat: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c, s, 0.0],
            [0.0, -s, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        self.queue.write_buffer(
            &self.joint_buffer,
            (joint_index * 64) as u64,
            bytemuck::cast_slice(&mat),
        );
    }

    /// Stage a skin pose using stable submission order as its identity.
    pub fn set_joint_matrices(&mut self, matrices: &[[[f32; 4]; 4]]) {
        let slot = self.skin_unkeyed_slot;
        self.skin_unkeyed_slot += 1;
        let previous = self
            .skin_unkeyed_previous
            .get(slot)
            .filter(|palette| {
                slot < self.skin_unkeyed_previous_count && palette.len() == matrices.len()
            })
            .cloned()
            .unwrap_or_else(|| matrices.to_vec());
        if let Some(current) = self.skin_unkeyed_current.get_mut(slot) {
            current.clear();
            current.extend_from_slice(matrices);
        } else {
            self.skin_unkeyed_current.push(matrices.to_vec());
        }
        self.pending_skin_groups_prev.push(previous);
        self.pending_skin_groups.push(matrices.to_vec());
        self.morph.note_group(PoseKey::Slot(slot));
    }

    pub fn set_model_skin_scale(&mut self, scale: f32) {
        self.model_skin_scale = scale;
    }

    /// `key` pairs this pose with the same model's pose in the immediately
    /// preceding frame. World placement is baked into each matrix, so the
    /// previous palette captures both skeletal deformation and locomotion.
    pub fn set_joint_matrices_scaled(
        &mut self,
        key: u64,
        matrices: &[[[f32; 4]; 4]],
        scale: f32,
        position: [f32; 3],
        rot_sin: f32,
        rot_cos: f32,
    ) {
        let mut scaled = Vec::with_capacity(matrices.len());
        for matrix in matrices {
            let mut transformed = *matrix;
            for col in 0..4 {
                transformed[col][0] *= scale;
                transformed[col][1] *= scale;
                transformed[col][2] *= scale;
            }
            for col in 0..4 {
                let x = transformed[col][0];
                let z = transformed[col][2];
                transformed[col][0] = rot_cos * x + rot_sin * z;
                transformed[col][2] = -rot_sin * x + rot_cos * z;
            }
            transformed[3][0] += position[0];
            transformed[3][1] += position[1];
            transformed[3][2] += position[2];
            scaled.push(transformed);
        }

        let previous = match self.skin_prev_palettes.get(&key) {
            Some((epoch, palette))
                if epoch.wrapping_add(1) == self.skin_motion_epoch
                    && palette.len() == scaled.len() =>
            {
                palette.clone()
            }
            _ => scaled.clone(),
        };
        self.pending_skin_groups_prev.push(previous);
        self.skin_prev_palettes
            .insert(key, (self.skin_motion_epoch, scaled.clone()));
        self.pending_skin_groups.push(scaled);
        self.morph.note_group(PoseKey::Animation(key));
    }

    /// `set_joint_matrices_scaled` for a character carried by something that
    /// pitches and rolls (a driver in a car, a rider): every joint matrix is
    /// placed by one full column-major model matrix instead of scale, position
    /// and a turn about Y.
    pub fn set_joint_matrices_transformed(
        &mut self,
        key: u64,
        matrices: &[[[f32; 4]; 4]],
        model: [[f32; 4]; 4],
    ) {
        let mut placed = Vec::with_capacity(matrices.len());
        for matrix in matrices {
            let mut out = [[0.0f32; 4]; 4];
            for col in 0..4 {
                for row in 0..4 {
                    out[col][row] = model[0][row] * matrix[col][0]
                        + model[1][row] * matrix[col][1]
                        + model[2][row] * matrix[col][2]
                        + model[3][row] * matrix[col][3];
                }
            }
            placed.push(out);
        }
        let previous = match self.skin_prev_palettes.get(&key) {
            Some((epoch, palette))
                if epoch.wrapping_add(1) == self.skin_motion_epoch
                    && palette.len() == placed.len() =>
            {
                palette.clone()
            }
            _ => placed.clone(),
        };
        self.pending_skin_groups_prev.push(previous);
        self.skin_prev_palettes
            .insert(key, (self.skin_motion_epoch, placed.clone()));
        self.pending_skin_groups.push(placed);
        self.morph.note_group(PoseKey::Animation(key));
    }

    /// Pair an ordinary cached instance with the same submission slot from the
    /// prior frame. A missing/mismatched slot is a spawn and therefore seeds
    /// with the current transform (zero object velocity).
    fn track_cached_model_motion(
        &mut self,
        handle_bits: u64,
        model: [[f32; 4]; 4],
    ) -> [[f32; 4]; 4] {
        let slot = self.cached_model_motion.slot;
        self.cached_model_motion.slot += 1;
        let previous = self
            .cached_model_motion
            .previous
            .get(slot)
            .filter(|entry| entry.handle_bits == handle_bits)
            .map(|entry| entry.model)
            .unwrap_or(model);
        self.cached_model_motion
            .current
            .push(CachedModelMotionEntry { handle_bits, model });
        previous
    }

    /// Record a cached model draw command. The actual rendering happens in end_frame().
    pub fn draw_model_cached(
        &mut self,
        handle_bits: u64,
        position: [f32; 3],
        scale: f32,
        tint: [f32; 4],
    ) {
        self.has_blend_model_draws |= self.model_blended.contains(&handle_bits);
        self.has_layered_blend_model_draws |= self.model_layered_blended.contains(&handle_bits);
        self.has_refractive_model_draws |=
            self.imported_refraction_enabled && self.model_refractive.contains(&handle_bits);
        let mesh_count = match self.model_gpu_cache.get(&handle_bits) {
            Some(Some(meshes)) => meshes.len(),
            _ => return,
        };
        // Foliage wind amount for this model (0 = not a plant). Rides in misc.z.
        let foliage = self.foliage_wind.get(&handle_bits).copied().unwrap_or(0.0);
        // The impulse field's bend (amount, height): rides in fade.zw.
        let bend = self
            .impulse_bend
            .get(&handle_bits)
            .copied()
            .unwrap_or([0.0; 2]);
        let sheet = self
            .sheet_transmission
            .get(&handle_bits)
            .copied()
            .unwrap_or(0.0);
        let model_matrix = mat4_multiply(
            mat4_translate(IDENTITY_MAT4, position),
            mat4_scale(IDENTITY_MAT4, [scale, scale, scale]),
        );
        let previous_model = self.track_cached_model_motion(handle_bits, model_matrix);
        let rigid = self.take_rigid_pose(handle_bits);

        for mesh_idx in 0..mesh_count {
            let source_transform = self
                .model_gpu_cache
                .get(&handle_bits)
                .and_then(Option::as_ref)
                .map(|meshes| meshes[mesh_idx].source_transform)
                .unwrap_or(IDENTITY_MAT4);
            // a mesh on a moving glTF node: its joint's posed matrix (model_rigid.rs)
            let (mesh_model, previous_mesh_model) = rigid
                .as_ref()
                .and_then(|pose| pose.mesh(mesh_idx))
                .unwrap_or_else(|| {
                    (
                        mat4_multiply(model_matrix, source_transform),
                        mat4_multiply(previous_model, source_transform),
                    )
                });
            let model_mvp = mat4_multiply(self.current_vp_matrix, mesh_model);
            let previous_mvp = mat4_multiply(self.velocity_ref_vp, previous_mesh_model);
            let slot = self.next_model_uniform_slot;
            self.next_model_uniform_slot += 1;

            // Grow uniform pool if needed
            self.ensure_model_uniform_slot(slot);

            // Stage uniform for this draw (flushed in one write at end-frame)
            self.stage_model_uniform(
                slot,
                &Uniforms3D {
                    mvp: model_mvp,
                    model: mesh_model,
                    prev_mvp: previous_mvp,
                    model_tint: tint,
                    misc: [self.immediate_dissolve, 0.0, foliage, sheet],
                    fade: [0.0, 0.0, bend[0], bend[1]],
                },
            );

            self.push_model_draw(CachedModelDraw {
                uniform_slot: slot,
                cache_handle: handle_bits,
                mesh_idx,
                model: mesh_model,
                tint,
                cor: false,
                skinned: false,
                fading: false,
                blend_placement: BlendPlacement::Single,
                joint_offset: 0.0,
                bounds_override: None,
                cast_shadow: self.immediate_cast_shadows,
                local_cast: self.immediate_local_cast,
            });
        }
    }

    /// Record only a canonical subset of one cached model. This is the
    /// established renderer path for primitives that a mixed `.bgeo` archive
    /// explicitly retained as compatibility geometry. The ordinary
    /// `draw_model_cached` path remains unchanged and allocation-free.
    ///
    /// Returns `false` without recording anything when the cache is absent or
    /// the indices are out of range, duplicated, or unordered. An empty subset
    /// is a successful no-op.
    pub fn draw_model_cached_meshes(
        &mut self,
        handle_bits: u64,
        position: [f32; 3],
        scale: f32,
        tint: [f32; 4],
        mesh_indices: &[usize],
    ) -> bool {
        self.draw_model_cached_mesh_subset(
            handle_bits,
            position,
            scale,
            tint,
            mesh_indices.iter().copied(),
        )
    }

    /// Full-transform form of `draw_model_cached_meshes` for rotated, pitched,
    /// or otherwise authored placements.
    pub fn draw_model_cached_meshes_transform(
        &mut self,
        handle_bits: u64,
        model_matrix: [[f32; 4]; 4],
        tint: [f32; 4],
        mesh_indices: &[usize],
    ) -> bool {
        self.draw_model_cached_mesh_subset_transform(
            handle_bits,
            model_matrix,
            tint,
            mesh_indices.iter().copied(),
        )
    }

    /// Allocation-free bridge from the model/archive ownership route to the
    /// compatibility renderer. Virtual placements from the same route are
    /// submitted separately through `submit_virtual_geometry`. A compact
    /// compatibility cache that contains skin weights consumes the staged
    /// joint palette through the established cached-skinned path; a full-model
    /// subset cannot do that without also drawing virtual-owned primitives and
    /// therefore fails closed.
    #[cfg(feature = "models3d")]
    pub fn draw_model_cached_compatibility(
        &mut self,
        handle_bits: u64,
        position: [f32; 3],
        scale: f32,
        tint: [f32; 4],
        route: &crate::models::ModelVirtualGeometryRoute,
    ) -> bool {
        if let Some(source_indices) = self.model_virtual_compatibility_sources.get(&handle_bits) {
            if source_indices.len() != route.compatibility_placements.len()
                || source_indices.iter().copied().ne(route
                    .compatibility_placements
                    .iter()
                    .map(|placement| placement.model_mesh_index))
            {
                return false;
            }
            if source_indices.is_empty() {
                return true;
            }
            if self.is_model_skinned(handle_bits) {
                self.draw_model_cached_skinned(handle_bits, position, scale, tint);
            } else {
                self.draw_model_cached(handle_bits, position, scale, tint);
            }
            return true;
        }
        if self.is_model_skinned(handle_bits) {
            return false;
        }
        self.draw_model_cached_mesh_subset(
            handle_bits,
            position,
            scale,
            tint,
            route
                .compatibility_placements
                .iter()
                .map(|placement| placement.model_mesh_index),
        )
    }

    /// Full-transform form of `draw_model_cached_compatibility`.
    /// Skinned palettes already own world placement, so callers must use the
    /// position/scale form after staging the palette instead of supplying a
    /// second arbitrary transform here.
    #[cfg(feature = "models3d")]
    pub fn draw_model_cached_compatibility_transform(
        &mut self,
        handle_bits: u64,
        model_matrix: [[f32; 4]; 4],
        tint: [f32; 4],
        route: &crate::models::ModelVirtualGeometryRoute,
    ) -> bool {
        if let Some(source_indices) = self.model_virtual_compatibility_sources.get(&handle_bits) {
            if source_indices.len() != route.compatibility_placements.len()
                || source_indices.iter().copied().ne(route
                    .compatibility_placements
                    .iter()
                    .map(|placement| placement.model_mesh_index))
            {
                return false;
            }
            if source_indices.is_empty() {
                return true;
            }
            if self.is_model_skinned(handle_bits) {
                return false;
            }
            self.draw_model_cached_transform(handle_bits, model_matrix, tint);
            return true;
        }
        if self.is_model_skinned(handle_bits) {
            return false;
        }
        self.draw_model_cached_mesh_subset_transform(
            handle_bits,
            model_matrix,
            tint,
            route
                .compatibility_placements
                .iter()
                .map(|placement| placement.model_mesh_index),
        )
    }

    fn draw_model_cached_mesh_subset<I>(
        &mut self,
        handle_bits: u64,
        position: [f32; 3],
        scale: f32,
        tint: [f32; 4],
        mesh_indices: I,
    ) -> bool
    where
        I: Iterator<Item = usize> + Clone,
    {
        let model_matrix = mat4_multiply(
            mat4_translate(IDENTITY_MAT4, position),
            mat4_scale(IDENTITY_MAT4, [scale, scale, scale]),
        );
        self.draw_model_cached_mesh_subset_transform(handle_bits, model_matrix, tint, mesh_indices)
    }

    fn draw_model_cached_mesh_subset_transform<I>(
        &mut self,
        handle_bits: u64,
        model_matrix: [[f32; 4]; 4],
        tint: [f32; 4],
        mesh_indices: I,
    ) -> bool
    where
        I: Iterator<Item = usize> + Clone,
    {
        let mesh_count = match self.model_gpu_cache.get(&handle_bits) {
            Some(Some(meshes)) => meshes.len(),
            _ => return false,
        };
        if !cached_model_subset_is_canonical(mesh_count, mesh_indices.clone()) {
            return false;
        }
        if mesh_indices.clone().next().is_none() {
            return true;
        }

        self.has_blend_model_draws |= self.model_blended.contains(&handle_bits);
        self.has_layered_blend_model_draws |= self.model_layered_blended.contains(&handle_bits);
        self.has_refractive_model_draws |=
            self.imported_refraction_enabled && self.model_refractive.contains(&handle_bits);
        let foliage = self.foliage_wind.get(&handle_bits).copied().unwrap_or(0.0);
        // The impulse field's bend (amount, height): rides in fade.zw.
        let bend = self
            .impulse_bend
            .get(&handle_bits)
            .copied()
            .unwrap_or([0.0; 2]);
        let sheet = self
            .sheet_transmission
            .get(&handle_bits)
            .copied()
            .unwrap_or(0.0);
        let previous_model = self.track_cached_model_motion(handle_bits, model_matrix);

        for mesh_idx in mesh_indices {
            let source_transform = self
                .model_gpu_cache
                .get(&handle_bits)
                .and_then(Option::as_ref)
                .map(|meshes| meshes[mesh_idx].source_transform)
                .unwrap_or(IDENTITY_MAT4);
            let mesh_model = mat4_multiply(model_matrix, source_transform);
            let previous_mesh_model = mat4_multiply(previous_model, source_transform);
            let model_mvp = mat4_multiply(self.current_vp_matrix, mesh_model);
            let previous_mvp = mat4_multiply(self.velocity_ref_vp, previous_mesh_model);
            let slot = self.next_model_uniform_slot;
            self.next_model_uniform_slot += 1;
            self.ensure_model_uniform_slot(slot);
            self.stage_model_uniform(
                slot,
                &Uniforms3D {
                    mvp: model_mvp,
                    model: mesh_model,
                    prev_mvp: previous_mvp,
                    model_tint: tint,
                    misc: [self.immediate_dissolve, 0.0, foliage, sheet],
                    fade: [0.0, 0.0, bend[0], bend[1]],
                },
            );
            self.push_model_draw(CachedModelDraw {
                uniform_slot: slot,
                cache_handle: handle_bits,
                mesh_idx,
                model: mesh_model,
                tint,
                cor: false,
                skinned: false,
                fading: false,
                blend_placement: BlendPlacement::Single,
                joint_offset: 0.0,
                bounds_override: None,
                cast_shadow: self.immediate_cast_shadows,
                local_cast: self.immediate_local_cast,
            });
        }
        true
    }

    /// `draw_model_cached` with a Y-axis rotation folded into the model
    /// matrix (translate ∘ rotY ∘ scale). Backs `bloom_draw_model_rotated`
    /// for static models — previously that FFI only had the immediate-mode
    /// vertex path, which bypasses the scene pipeline entirely (no alpha
    /// cutout, no normal/MR maps, no foliage wind or transmission, no
    /// cutout shadows) and re-transforms every vertex on the CPU each
    /// frame. Alpha-cutout foliage drawn through it rendered its cards'
    /// transparent texels as opaque.
    pub fn draw_model_cached_rotated(
        &mut self,
        handle_bits: u64,
        position: [f32; 3],
        scale: f32,
        rot_y: f32,
        tint: [f32; 4],
    ) {
        self.has_blend_model_draws |= self.model_blended.contains(&handle_bits);
        self.has_layered_blend_model_draws |= self.model_layered_blended.contains(&handle_bits);
        self.has_refractive_model_draws |=
            self.imported_refraction_enabled && self.model_refractive.contains(&handle_bits);
        let mesh_count = match self.model_gpu_cache.get(&handle_bits) {
            Some(Some(meshes)) => meshes.len(),
            _ => return,
        };

        let foliage = self.foliage_wind.get(&handle_bits).copied().unwrap_or(0.0);
        // The impulse field's bend (amount, height): rides in fade.zw.
        let bend = self
            .impulse_bend
            .get(&handle_bits)
            .copied()
            .unwrap_or([0.0; 2]);
        let sheet = self
            .sheet_transmission
            .get(&handle_bits)
            .copied()
            .unwrap_or(0.0);
        let (s, c) = rot_y.sin_cos();
        // Column-major rotY (matches mat4_translate / mat4_scale layout).
        let rot: [[f32; 4]; 4] = [
            [c, 0.0, -s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let model_matrix = mat4_multiply(
            mat4_translate(IDENTITY_MAT4, position),
            mat4_multiply(rot, mat4_scale(IDENTITY_MAT4, [scale, scale, scale])),
        );
        let previous_model = self.track_cached_model_motion(handle_bits, model_matrix);
        let rigid = self.take_rigid_pose(handle_bits);

        for mesh_idx in 0..mesh_count {
            let source_transform = self
                .model_gpu_cache
                .get(&handle_bits)
                .and_then(Option::as_ref)
                .map(|meshes| meshes[mesh_idx].source_transform)
                .unwrap_or(IDENTITY_MAT4);
            // a mesh on a moving glTF node: its joint's posed matrix (model_rigid.rs)
            let (mesh_model, previous_mesh_model) = rigid
                .as_ref()
                .and_then(|pose| pose.mesh(mesh_idx))
                .unwrap_or_else(|| {
                    (
                        mat4_multiply(model_matrix, source_transform),
                        mat4_multiply(previous_model, source_transform),
                    )
                });
            let model_mvp = mat4_multiply(self.current_vp_matrix, mesh_model);
            let previous_mvp = mat4_multiply(self.velocity_ref_vp, previous_mesh_model);
            let slot = self.next_model_uniform_slot;
            self.next_model_uniform_slot += 1;
            self.ensure_model_uniform_slot(slot);

            self.stage_model_uniform(
                slot,
                &Uniforms3D {
                    mvp: model_mvp,
                    model: mesh_model,
                    prev_mvp: previous_mvp,
                    model_tint: tint,
                    misc: [self.immediate_dissolve, 0.0, foliage, sheet],
                    fade: [0.0, 0.0, bend[0], bend[1]],
                },
            );

            self.push_model_draw(CachedModelDraw {
                uniform_slot: slot,
                cache_handle: handle_bits,
                mesh_idx,
                model: mesh_model,
                tint,
                cor: false,
                skinned: false,
                fading: false,
                blend_placement: BlendPlacement::Single,
                joint_offset: 0.0,
                bounds_override: None,
                cast_shadow: self.immediate_cast_shadows,
                local_cast: self.immediate_local_cast,
            });
        }
    }

    /// EN-039 — `draw_model_cached` taking the model matrix WHOLE, instead of
    /// composing it from a position/scale/yaw. `draw_model_cached_rotated` above
    /// can only express a Y rotation, so an immediate-mode caller could not
    /// pitch or roll: the shooter's weapon stays level while the camera looks up
    /// or down, and the same wall hits any held prop, thrown object or debris
    /// chunk. Everything downstream (alpha cutout, normal/MR maps, foliage wind,
    /// cutout shadows, planar reflections) is identical — this only skips the
    /// composition step and trusts the caller's matrix.
    pub fn draw_model_cached_transform(
        &mut self,
        handle_bits: u64,
        model_matrix: [[f32; 4]; 4],
        tint: [f32; 4],
    ) {
        self.has_blend_model_draws |= self.model_blended.contains(&handle_bits);
        self.has_layered_blend_model_draws |= self.model_layered_blended.contains(&handle_bits);
        self.has_refractive_model_draws |=
            self.imported_refraction_enabled && self.model_refractive.contains(&handle_bits);
        let mesh_count = match self.model_gpu_cache.get(&handle_bits) {
            Some(Some(meshes)) => meshes.len(),
            _ => return,
        };

        let foliage = self.foliage_wind.get(&handle_bits).copied().unwrap_or(0.0);
        // The impulse field's bend (amount, height): rides in fade.zw.
        let bend = self
            .impulse_bend
            .get(&handle_bits)
            .copied()
            .unwrap_or([0.0; 2]);
        let sheet = self
            .sheet_transmission
            .get(&handle_bits)
            .copied()
            .unwrap_or(0.0);
        let previous_model = self.track_cached_model_motion(handle_bits, model_matrix);
        let rigid = self.take_rigid_pose(handle_bits);

        for mesh_idx in 0..mesh_count {
            let source_transform = self
                .model_gpu_cache
                .get(&handle_bits)
                .and_then(Option::as_ref)
                .map(|meshes| meshes[mesh_idx].source_transform)
                .unwrap_or(IDENTITY_MAT4);
            // a mesh on a moving glTF node: its joint's posed matrix (model_rigid.rs)
            let (mesh_model, previous_mesh_model) = rigid
                .as_ref()
                .and_then(|pose| pose.mesh(mesh_idx))
                .unwrap_or_else(|| {
                    (
                        mat4_multiply(model_matrix, source_transform),
                        mat4_multiply(previous_model, source_transform),
                    )
                });
            let model_mvp = mat4_multiply(self.current_vp_matrix, mesh_model);
            let previous_mvp = mat4_multiply(self.velocity_ref_vp, previous_mesh_model);
            let slot = self.next_model_uniform_slot;
            self.next_model_uniform_slot += 1;
            self.ensure_model_uniform_slot(slot);

            self.stage_model_uniform(
                slot,
                &Uniforms3D {
                    mvp: model_mvp,
                    model: mesh_model,
                    prev_mvp: previous_mvp,
                    model_tint: tint,
                    misc: [self.immediate_dissolve, 0.0, foliage, sheet],
                    fade: [0.0, 0.0, bend[0], bend[1]],
                },
            );

            self.push_model_draw(CachedModelDraw {
                uniform_slot: slot,
                cache_handle: handle_bits,
                mesh_idx,
                model: mesh_model,
                tint,
                cor: false,
                skinned: false,
                fading: false,
                blend_placement: BlendPlacement::Single,
                joint_offset: 0.0,
                bounds_override: None,
                cast_shadow: self.immediate_cast_shadows,
                local_cast: self.immediate_local_cast,
            });
        }
    }

    /// Cached-path draw for a SKINNED model: the bind-pose VB/IB stay
    /// GPU-resident (raw joint indices) and the scene VS skins from the
    /// shared joint buffer — replacing the immediate path's per-frame
    /// CPU re-transform + whole-batch vertex re-upload. Consumes the
    /// staged pose ONCE for the whole model and shares its joint-buffer
    /// offset across every primitive via the per-draw uniform's misc.x
    /// (per-primitive pops starved multi-primitive models onto offset 0
    /// — the marauder/tyrant blob; see `take_staged_skin_offset`).
    ///
    /// Rotation-less by design: joint matrices already bake the model's
    /// world orientation (same contract as the old immediate path).
    pub fn draw_model_cached_skinned(
        &mut self,
        handle_bits: u64,
        position: [f32; 3],
        scale: f32,
        tint: [f32; 4],
    ) {
        let mesh_count = self
            .model_gpu_cache
            .get(&handle_bits)
            .and_then(Option::as_ref)
            .map_or(0, Vec::len);
        let flagged = self.has_centers(handle_bits);
        let scoped = if flagged {
            let Ok(pose) = self.scoped_model_pose(handle_bits, mesh_count) else {
                return;
            };
            pose
        } else {
            None
        };
        // A scoped probe already shares the figure's pose.
        if scale == 0.0 || mesh_count == 0 {
            if scoped.is_none() {
                self.morph.pop_group();
                drop_staged_pose(
                    &mut self.pending_skin_groups,
                    &mut self.pending_skin_groups_prev,
                );
            }
            return;
        }
        let (joint_offset, end, pose_key, bases) = if let Some((figure, key, bases)) = scoped {
            (figure.offset, figure.end, key, Some(bases))
        } else {
            let key = self.morph.next_pose_key();
            let (offset, end) = match self.take_staged_skin_offset() {
                StagedSkin::Dropped => return,
                StagedSkin::Nothing if flagged => {
                    if let Some(previous) = self.last_figure(handle_bits) {
                        (previous.offset, previous.end)
                    } else {
                        // Allocate bindings without adopting another model's joints.
                        self.cor.as_mut().unwrap().record_pose(handle_bits, 0, 0);
                        (0., 0)
                    }
                }
                StagedSkin::Nothing => (0., self.frame_joint_data.len()),
                StagedSkin::At(offset) => {
                    let end = self.frame_joint_data.len();
                    if flagged {
                        self.cor
                            .as_mut()
                            .unwrap()
                            .record_pose(handle_bits, offset as usize, end);
                    }
                    (offset, end)
                }
            };
            (offset, end, key, None)
        };
        let rays = self.ray_scene_wants_skins();
        let selection = if bases.is_some() {
            self.scoped_selection(handle_bits, position, rays)
        } else {
            self.select_skin_lod(handle_bits, position, pose_key, rays)
        };
        let morph_bases = bases
            .unwrap_or_else(|| self.morph_draw(handle_bits, joint_offset, mesh_count, &selection));

        // Model matrix places the rare rigid (weightless) verts; weighted
        // verts get their world placement from the joint matrices.
        let model_matrix = mat4_multiply(
            mat4_translate(IDENTITY_MAT4, position),
            mat4_scale(IDENTITY_MAT4, [scale, scale, scale]),
        );

        // Linear blends stay inside the joint union. CoR also needs room for the rotated offset.
        let jstart = (joint_offset.max(0.0) as usize).min(self.frame_joint_data.len());
        let (wmin, wmax) =
            match self.skinned_bounds(handle_bits, &model_matrix, jstart..end, flagged, &selection)
            {
                Some(tight) => tight,
                None => {
                    let mut rest_min = [f32::MAX; 3];
                    let mut rest_max = [f32::MIN; 3];
                    let meshes = self.model_gpu_cache[&handle_bits].as_ref().unwrap();
                    for ((lo, hi), _, _, _) in selection.base_bounds(meshes) {
                        if lo[0] <= hi[0] {
                            for a in 0..3 {
                                rest_min[a] = rest_min[a].min(lo[a]);
                                rest_max[a] = rest_max[a].max(hi[a]);
                            }
                        }
                    }
                    let (mut wmin, mut wmax) =
                        super::transform_aabb(&model_matrix, rest_min, rest_max);
                    for j in jstart..end {
                        let (m0, m1) =
                            super::transform_aabb(&self.frame_joint_data[j], rest_min, rest_max);
                        for a in 0..3 {
                            if m0[a] < wmin[a] {
                                wmin[a] = m0[a];
                            }
                            if m1[a] > wmax[a] {
                                wmax[a] = m1[a];
                            }
                        }
                    }
                    (wmin, wmax)
                }
            };
        // Sentinel (min > max) → no bounds; the passes treat the draw as
        // uncullable rather than culling it away.
        let bounds_override = if wmin[0] <= wmax[0] {
            Some((wmin, wmax))
        } else {
            None
        };
        self.texture_streaming_observe_figure(
            handle_bits,
            &model_matrix,
            jstart..end,
            bounds_override,
            &selection,
        );

        // PT-6 — the model's palette for the ray scene's pre-skin, kept past the frame's joint
        // upload so a mesh that did not move can keep last frame's geometry (pt_dyn_still.rs).
        let pose = if rays {
            self.pt_dyn_still
                .add_pose(&self.frame_joint_data[jstart..end])
        } else {
            (0, 0)
        };

        // A mesh whose material is `RAY_PROXY_MATERIAL` is a coarse copy of the figure for the ray
        // scene alone: never drawn, and with one the figure's own meshes stay out of the ray
        // scene (its refit costs per triangle, ~30 ns on an M1 Max).
        let proxy =
            |renderer: &Self, mesh_idx: usize| match renderer.model_gpu_cache.get(&handle_bits) {
                Some(Some(meshes)) => meshes.get(mesh_idx).is_some_and(|mesh| {
                    mesh.profile_name.as_deref() == Some(super::RAY_PROXY_MATERIAL)
                }),
                _ => false,
            };
        let has_proxy = (0..mesh_count).any(|mesh_idx| proxy(self, mesh_idx));
        let vp = self.current_vp_matrix;
        let figure = self.next_model_uniform_slot;
        let mut needs_rotations = false;
        for mesh_idx in 0..mesh_count {
            // The ray scene keeps a stable set of placements across raster switches; a model's
            // proxy, if it has one, stands in for all of them at every level.
            let is_proxy = has_proxy && proxy(self, mesh_idx);
            let in_rays = if has_proxy {
                is_proxy && rays
            } else {
                selection.ray(mesh_idx)
            };
            if in_rays {
                let cor =
                    selection.cor(&self.model_gpu_cache[&handle_bits].as_ref().unwrap()[mesh_idx]);
                needs_rotations |= cor;
                let (wmin, wmax) = bounds_override.unwrap_or(([0.0; 3], [-1.0; 3]));
                self.pt_dynamic_draws.push(super::PtDynamicDraw {
                    cache_handle: handle_bits,
                    mesh_idx,
                    joint_offset,
                    model: model_matrix,
                    wmin,
                    wmax,
                    pose,
                    cor,
                    morphed: morph_bases.get(mesh_idx).copied().unwrap_or(0.0) > 0.0,
                });
            }
            // (and the lamps' cubes, which then take it in its figure's stead, as the shadow tiles
            // of other figures do)
            // (not once the game has dissolved the figure away)
            let casts = self.immediate_local_cast
                || self.immediate_cast_shadows && self.character_shadows.active > 0;
            if is_proxy && casts && self.immediate_dissolve.abs() < 1.0 {
                let (wmin, wmax) = bounds_override.unwrap_or(([0.0; 3], [-1.0; 3]));
                self.proxy_draws
                    .push(super::local_light_shadows::ProxyDraw {
                        lamps: self.immediate_local_cast,
                        draw: super::PtDynamicDraw {
                            cache_handle: handle_bits,
                            mesh_idx,
                            joint_offset,
                            model: model_matrix,
                            wmin,
                            wmax,
                            pose,
                            cor: false,
                            morphed: false,
                        },
                    });
            }
            if is_proxy {
                continue;
            }
            let Some(raster) = selection.raster(mesh_idx) else {
                continue;
            };
            let casts = raster.casts && self.immediate_dissolve.abs() < 1.0;
            let slot = self.next_model_uniform_slot;
            self.next_model_uniform_slot += 1;
            self.ensure_model_uniform_slot(slot);

            let mesh = &self.model_gpu_cache[&handle_bits].as_ref().unwrap()[mesh_idx];
            let blend = mesh.alpha_mode == MaterialAlphaMode::Blend;
            self.has_blend_model_draws |= blend;
            self.has_layered_blend_model_draws |= blend && mesh.layered_pbr.is_active();
            self.has_refractive_model_draws |=
                self.imported_refraction_enabled && mesh.transmission.is_active();
            let use_cor = selection.raster_cor(mesh_idx, mesh);
            needs_rotations |= use_cor;
            let cloth = mesh
                .fabric
                .as_ref()
                .and_then(|fabric| fabric.repeat(&self.fabric_layer));
            let fine = self.fabric_draw_fine(slot, cloth, bounds_override);

            // Skinned draws: mvp is the BARE view-projection — the
            // joint matrices bake world placement, so the VS goes
            // joint-space → world → clip without a model term.
            // prev_mvp is the EN-022 velocity-reference VP (previous
            // frame, jitter-cancelled): with the previous palette in
            // the VS this yields REAL skeletal+locomotion velocity
            // (it used to be the current VP -> exactly zero velocity,
            // which is why enemies ghosted under TAA/TSR).
            self.stage_model_uniform(
                slot,
                &Uniforms3D {
                    mvp: vp,
                    model: model_matrix,
                    prev_mvp: self.velocity_ref_vp,
                    model_tint: tint,
                    fade: [raster.dissolve, self.immediate_dissolve, 0.0, 0.0],
                    misc: [
                        joint_pages::joint_offset_in_page(joint_offset),
                        1.0,
                        if cloth.is_some() { fine } else { 0.0 },
                        morph_bases.get(mesh_idx).copied().unwrap_or(0.0),
                    ],
                },
            );

            self.push_model_draw(CachedModelDraw {
                uniform_slot: slot,
                cache_handle: handle_bits,
                mesh_idx,
                model: model_matrix,
                tint,
                cor: use_cor,
                skinned: true,
                blend_placement: BlendPlacement::skinned(
                    figure,
                    raster.dissolve,
                    self.immediate_dissolve,
                ),
                fading: raster.dissolve != 0.0 || self.immediate_dissolve != 0.0,
                joint_offset,
                bounds_override,
                cast_shadow: self.immediate_cast_shadows && casts,
                local_cast: self.immediate_local_cast && casts && !has_proxy,
            });
        }
        if needs_rotations {
            self.cor
                .as_mut()
                .unwrap()
                .need_rotations(handle_bits, jstart);
        }
    }

    /// Bind group for one 256 B slot of the pooled model uniform buffer.
    pub(super) fn model_uniform_bg_for_slot(
        device: &gpu::Device,
        layout: &gpu::BindGroupLayout,
        pool: &gpu::Buffer,
        slot: usize,
    ) -> gpu::BindGroup {
        device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("model_uniform_bg"),
            layout,
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                    buffer: pool,
                    offset: (slot * MODEL_UNIFORM_STRIDE) as u64,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<Uniforms3D>() as u64),
                }),
            }],
        })
    }

    /// Pack a draw's uniforms into the CPU scratch; `flush_model_uniforms`
    /// uploads the whole used range in one `write_buffer` at end-frame.
    fn stage_model_uniform(&mut self, slot: usize, uniforms: &Uniforms3D) {
        self.ensure_model_uniform_slot(slot);
        let off = slot * MODEL_UNIFORM_STRIDE;
        if self.model_uniform_scratch.len() < off + MODEL_UNIFORM_STRIDE {
            self.model_uniform_scratch
                .resize(off + MODEL_UNIFORM_STRIDE, 0);
        }
        self.model_uniform_scratch[off..off + std::mem::size_of::<Uniforms3D>()]
            .copy_from_slice(bytemuck::bytes_of(uniforms));
    }

    /// Upload every staged cached-model uniform in one write. Called once
    /// per frame from the end-frame paths, before passes execute (queued
    /// writes land at submit, ahead of all encoded passes).
    pub(super) fn flush_model_uniforms(&mut self) {
        if self.next_model_uniform_slot == 0 {
            return;
        }
        let used = (self.next_model_uniform_slot * MODEL_UNIFORM_STRIDE)
            .min(self.model_uniform_scratch.len());
        if used > 0 {
            self.queue.write_buffer(
                &self.model_uniform_pool,
                0,
                &self.model_uniform_scratch[..used],
            );
        }
    }

    fn ensure_model_uniform_slot(&mut self, slot: usize) {
        if slot < self.model_uniform_pool_capacity {
            return;
        }
        // Grow by doubling: new pool + rebuild every slot bind group
        // (rare — only when a scene exceeds the previous high-water mark).
        let new_cap = (slot + 1)
            .next_power_of_two()
            .max(self.model_uniform_pool_capacity * 2);
        self.model_uniform_pool = self.device.create_buffer(&gpu::BufferDescriptor {
            label: Some("model_uniform_pool"),
            size: (new_cap * MODEL_UNIFORM_STRIDE) as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.model_uniform_bind_groups = (0..new_cap)
            .map(|s| {
                Self::model_uniform_bg_for_slot(
                    &self.device,
                    &self.uniform_3d_layout,
                    &self.model_uniform_pool,
                    s,
                )
            })
            .collect();
        self.model_uniform_pool_capacity = new_cap;
    }

    pub fn draw_model_mesh(
        &mut self,
        vertices: &[Vertex3D],
        indices: &[u32],
        position: [f32; 3],
        scale: f32,
    ) {
        self.draw_model_mesh_tinted(vertices, indices, position, scale, [1.0, 1.0, 1.0, 1.0], 0);
    }

    /// True if any vertex carries skin weights (same test the cache and
    /// the per-vertex draw loops use).
    fn mesh_has_skin(vertices: &[Vertex3D]) -> bool {
        vertices
            .iter()
            .any(|v| v.weights[0] + v.weights[1] + v.weights[2] + v.weights[3] > 0.01)
    }

    /// Pop the next staged skin pose (FIFO) and pack it into the frame
    /// joint accumulator, returning the base slot offset its matrices
    /// were packed at (absolute: see `joint_pages.rs`).
    ///
    /// drawModel-level callers must call this ONCE per model and share
    /// the offset across every primitive: when each primitive popped its
    /// own entry, the second primitive of a multi-primitive skinned model
    /// (marauder, tyrant) found the FIFO empty, fell back to offset 0 and
    /// got skinned by whatever pose lives at the start of the joint
    /// buffer — the player's — rendering as a giant mangled blob glued to
    /// the player's position.
    pub(super) fn take_staged_skin_offset(&mut self) -> StagedSkin {
        let staged = self.morph.next_pose_key();
        let key = match staged {
            Some(PoseKey::Animation(key)) => Some(key),
            _ => None,
        };
        // The morph state staged with this pose (none when nothing is staged).
        self.morph.pop_group();
        if self.pending_skin_groups.is_empty() {
            return StagedSkin::Nothing;
        }
        let group = self.pending_skin_groups.remove(0);
        // PT-7 — the prev-palette queue moves in lockstep so both
        // arenas assign the SAME offset to this draw. A length
        // mismatch (or an unpaired group from a legacy caller) falls
        // back to the current pose = zero skeletal velocity.
        let prev_group = if !self.pending_skin_groups_prev.is_empty() {
            let p = self.pending_skin_groups_prev.remove(0);
            if p.len() == group.len() {
                p
            } else {
                group.clone()
            }
        } else {
            group.clone()
        };
        match self.place_staged_joint_group(&group, &prev_group) {
            Some(offset) => {
                self.character_shadows.note_pose(offset.to_bits(), key);
                self.strand_light.levels.note_pose(offset.to_bits(), staged);
                StagedSkin::At(offset)
            }
            None => StagedSkin::Dropped,
        }
    }

    /// A staged pose for the immediate-mode mesh path, whose vertices carry
    /// their joint indices pre-offset and whose pipeline binds the palette's
    /// first page only. `Err(())` = do not draw this mesh: its pose was
    /// dropped, or lies past the first page (cached models, the `drawModel`
    /// path, have no such limit).
    fn take_staged_skin_offset_immediate(&mut self) -> Result<Option<f32>, ()> {
        match self.take_staged_skin_offset() {
            StagedSkin::Nothing => Ok(None),
            StagedSkin::At(offset) if joint_pages::joint_page_of(offset) == 0 => Ok(Some(offset)),
            StagedSkin::At(_) => {
                static WARNED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!(
                        "bloom: an immediate-mode skinned mesh was staged past the first {} joints of the frame and is not drawn. Draw it as a cached model.",
                        joint_pages::JOINTS_PER_PAGE
                    );
                }
                Err(())
            }
            StagedSkin::Dropped => Err(()),
        }
    }

    /// Same as `draw_model_mesh_tinted` but applies a Y-axis rotation
    /// (radians) to the mesh local space before scale + translate.
    /// Skinned meshes ignore the rotation here — pose joints already
    /// drive their orientation. CPU-side baking mirrors the unrotated
    /// path so callers can mix rotated and unrotated draws freely
    /// without extra GPU state.
    pub fn draw_model_mesh_tinted_rotated(
        &mut self,
        vertices: &[Vertex3D],
        indices: &[u32],
        position: [f32; 3],
        scale: f32,
        tint: [f32; 4],
        texture_idx: u32,
        rot_y: f32,
    ) {
        // Mirror the joint-pose plumbing in the non-rotated path so a
        // skinned mesh drawn here still consumes its pending pose.
        let joint_offset = if Self::mesh_has_skin(vertices) {
            let Ok(offset) = self.take_staged_skin_offset_immediate() else {
                return;
            };
            offset
        } else {
            None
        };
        self.draw_model_mesh_tinted_rotated_with_joints(
            vertices,
            indices,
            position,
            scale,
            tint,
            texture_idx,
            rot_y,
            joint_offset,
        );
    }

    /// Rotated-path body with an explicit joint-buffer offset. Callers
    /// that draw multiple primitives of ONE skinned model pop the staged
    /// pose once (`take_staged_skin_offset`) and pass the same offset to
    /// every primitive.
    pub fn draw_model_mesh_tinted_rotated_with_joints(
        &mut self,
        vertices: &[Vertex3D],
        indices: &[u32],
        position: [f32; 3],
        scale: f32,
        tint: [f32; 4],
        texture_idx: u32,
        rot_y: f32,
        joint_offset: Option<f32>,
    ) {
        // Own bounded segment (even if the texture matches) so the shadow
        // pass can cull + cache this draw independently of neighbours.
        self.push_draw_call_3d(texture_idx, true);
        let joint_offset: f32 = joint_offset.unwrap_or(0.0);

        let cos_y = rot_y.cos();
        let sin_y = rot_y.sin();
        let base = self.vertices_3d.len() as u32;
        let mut seg = SegBounds::new();
        for v in vertices {
            let is_skinned = v.weights[0] + v.weights[1] + v.weights[2] + v.weights[3] > 0.01;
            let pos = if is_skinned {
                v.position
            } else {
                // Rotate local-space position around Y, then scale + translate.
                let lx = v.position[0];
                let ly = v.position[1];
                let lz = v.position[2];
                let rx = cos_y * lx + sin_y * lz;
                let rz = -sin_y * lx + cos_y * lz;
                [
                    rx * scale + position[0],
                    ly * scale + position[1],
                    rz * scale + position[2],
                ]
            };
            // Rotate the surface normal too so lighting matches the new
            // orientation. Y-axis rotation leaves normal.y untouched.
            let n = v.normal;
            let normal = if is_skinned {
                n
            } else {
                [
                    cos_y * n[0] + sin_y * n[2],
                    n[1],
                    -sin_y * n[0] + cos_y * n[2],
                ]
            };
            // Rotate tangent.xyz the same way; preserve handedness in w.
            let t = v.tangent;
            let tangent = if is_skinned {
                t
            } else {
                [
                    cos_y * t[0] + sin_y * t[2],
                    t[1],
                    -sin_y * t[0] + cos_y * t[2],
                    t[3],
                ]
            };
            let joints_out = if is_skinned {
                [
                    v.joints[0] + joint_offset,
                    v.joints[1] + joint_offset,
                    v.joints[2] + joint_offset,
                    v.joints[3] + joint_offset,
                ]
            } else {
                v.joints
            };
            seg.note(is_skinned, if is_skinned { v.position } else { pos });
            self.vertices_3d.push(Vertex3D {
                position: pos,
                normal,
                color: [
                    v.color[0] * tint[0],
                    v.color[1] * tint[1],
                    v.color[2] * tint[2],
                    v.color[3] * tint[3],
                ],
                uv: v.uv,
                joints: joints_out,
                weights: v.weights,
                tangent,
            });
        }
        for &idx in indices {
            self.indices_3d.push(base + idx);
        }
        self.finish_model_segment(seg, joint_offset);
    }

    pub fn draw_model_mesh_tinted(
        &mut self,
        vertices: &[Vertex3D],
        indices: &[u32],
        position: [f32; 3],
        scale: f32,
        tint: [f32; 4],
        texture_idx: u32,
    ) {
        // If this mesh is skinned, consume the next pending pose
        // (FIFO) and pack its matrices into the frame accumulator at
        // the current cursor. Each vertex's joint indices then get
        // shifted by that cursor so the shader samples this mesh's
        // slice of the shared joint buffer. With a 1024-slot buffer,
        // multiple skinned models can coexist in one frame.
        let joint_offset = if Self::mesh_has_skin(vertices) {
            let Ok(offset) = self.take_staged_skin_offset_immediate() else {
                return;
            };
            offset
        } else {
            None
        };
        self.draw_model_mesh_tinted_with_joints(
            vertices,
            indices,
            position,
            scale,
            tint,
            texture_idx,
            joint_offset,
        );
    }

    /// Body of `draw_model_mesh_tinted` with an explicit joint-buffer
    /// offset. Callers that draw multiple primitives of ONE skinned model
    /// pop the staged pose once (`take_staged_skin_offset`) and pass the
    /// same offset to every primitive.
    pub fn draw_model_mesh_tinted_with_joints(
        &mut self,
        vertices: &[Vertex3D],
        indices: &[u32],
        position: [f32; 3],
        scale: f32,
        tint: [f32; 4],
        texture_idx: u32,
        joint_offset: Option<f32>,
    ) {
        // Own bounded segment — see the rotated variant.
        self.push_draw_call_3d(texture_idx, true);
        let joint_offset: f32 = joint_offset.unwrap_or(0.0);

        let base = self.vertices_3d.len() as u32;
        let mut seg = SegBounds::new();
        for v in vertices {
            // Check if vertex is skinned (has non-zero weights)
            let is_skinned = v.weights[0] + v.weights[1] + v.weights[2] + v.weights[3] > 0.01;
            let pos = if is_skinned {
                // Skinned: pass raw bind-pose positions — joint matrices handle transform
                v.position
            } else {
                // Unskinned: apply CPU-side position + scale
                [
                    v.position[0] * scale + position[0],
                    v.position[1] * scale + position[1],
                    v.position[2] * scale + position[2],
                ]
            };
            let joints_out = if is_skinned {
                [
                    v.joints[0] + joint_offset,
                    v.joints[1] + joint_offset,
                    v.joints[2] + joint_offset,
                    v.joints[3] + joint_offset,
                ]
            } else {
                v.joints
            };
            seg.note(is_skinned, if is_skinned { v.position } else { pos });
            self.vertices_3d.push(Vertex3D {
                position: pos,
                normal: v.normal,
                color: [
                    v.color[0] * tint[0],
                    v.color[1] * tint[1],
                    v.color[2] * tint[2],
                    v.color[3] * tint[3],
                ],
                uv: v.uv,
                joints: joints_out,
                weights: v.weights,
                tangent: v.tangent,
            });
        }
        for &idx in indices {
            self.indices_3d.push(base + idx);
        }
        self.finish_model_segment(seg, joint_offset);
    }

    /// Fold a model draw's accumulated bounds into its (freshly-pushed)
    /// segment. Skinned content is bounded by the union of its joint
    /// matrices applied to the rest-pose AABB — rigorous, because a
    /// skinned vertex is a convex combination of its per-joint
    /// transforms of one rest position, and a convex combination of
    /// points inside a set of AABBs stays inside their union AABB.
    fn finish_model_segment(&mut self, seg: SegBounds, joint_offset: f32) {
        let mut wmin = seg.world_min;
        let mut wmax = seg.world_max;
        if seg.any_skinned && seg.rest_min[0] <= seg.rest_max[0] {
            // The model's joints occupy frame_joint_data[joint_offset..len]
            // at this point: its group was staged immediately before its
            // primitives and the next model's group hasn't been staged yet.
            let jstart = (joint_offset.max(0.0) as usize).min(self.frame_joint_data.len());
            for j in jstart..self.frame_joint_data.len() {
                let (m0, m1) =
                    super::transform_aabb(&self.frame_joint_data[j], seg.rest_min, seg.rest_max);
                for a in 0..3 {
                    if m0[a] < wmin[a] {
                        wmin[a] = m0[a];
                    }
                    if m1[a] > wmax[a] {
                        wmax[a] = m1[a];
                    }
                }
            }
        }
        let call = self
            .draw_calls_3d
            .last_mut()
            .expect("finish_model_segment: segment was pushed at fn start");
        call.has_skinned = seg.any_skinned;
        call.content_hash = seg.hash;
        // Sentinel stays (min > max) when nothing contributed bounds —
        // the shadow pass then treats the segment as uncullable.
        if wmin[0] <= wmax[0] {
            call.wmin = wmin;
            call.wmax = wmax;
        }
    }
}

/// Take the front pose off the staged-skin queues without placing it,
/// as `take_staged_skin_offset` takes it: the previous-pose queue moves
/// only with a current pose, so both stay paired for the draws after.
fn drop_staged_pose<T>(groups: &mut Vec<T>, prev: &mut Vec<T>) {
    if groups.is_empty() {
        return;
    }
    groups.remove(0);
    if !prev.is_empty() {
        prev.remove(0);
    }
}

#[cfg(test)]
mod staged_pose_tests {
    use super::drop_staged_pose;

    #[test]
    fn a_dropped_pose_leaves_the_next_draw_its_own_pose() {
        // A probe's pose staged before a person's: dropping the probe's
        // leaves the person's (and its previous pose) at the front.
        let mut groups = vec!["probe", "person"];
        let mut prev = vec!["probe_prev", "person_prev"];
        drop_staged_pose(&mut groups, &mut prev);
        assert_eq!(groups, ["person"]);
        assert_eq!(prev, ["person_prev"]);
    }

    #[test]
    fn nothing_staged_moves_neither_queue() {
        let mut groups: Vec<&str> = Vec::new();
        let mut prev = vec!["stray_prev"];
        drop_staged_pose(&mut groups, &mut prev);
        assert!(groups.is_empty());
        assert_eq!(prev, ["stray_prev"]);
    }

    #[test]
    fn a_pose_without_a_previous_one_drops_alone() {
        let mut groups = vec!["probe", "person"];
        let mut prev: Vec<&str> = Vec::new();
        drop_staged_pose(&mut groups, &mut prev);
        assert_eq!(groups, ["person"]);
        assert!(prev.is_empty());
    }
}

#[cfg(test)]
mod subset_tests {
    use super::cached_model_subset_is_canonical;

    #[test]
    fn cached_model_subset_preflight_is_atomic_and_canonical() {
        assert!(cached_model_subset_is_canonical(5, [].into_iter()));
        assert!(cached_model_subset_is_canonical(5, [0, 2, 4].into_iter()));
        assert!(!cached_model_subset_is_canonical(5, [0, 5].into_iter()));
        assert!(!cached_model_subset_is_canonical(5, [2, 2].into_iter()));
        assert!(!cached_model_subset_is_canonical(5, [3, 1].into_iter()));
    }
}

/// Per-model-draw bounds accumulator: world AABB + content hash for the
/// non-skinned verts (already world-space at append time), rest-pose
/// AABB for the skinned ones (their world placement lives in the joint
/// matrices — see `finish_model_segment`).
struct SegBounds {
    world_min: [f32; 3],
    world_max: [f32; 3],
    rest_min: [f32; 3],
    rest_max: [f32; 3],
    any_skinned: bool,
    hash: u64,
}

impl SegBounds {
    fn new() -> Self {
        SegBounds {
            world_min: [f32::MAX; 3],
            world_max: [f32::MIN; 3],
            rest_min: [f32::MAX; 3],
            rest_max: [f32::MIN; 3],
            any_skinned: false,
            hash: super::types::FNV_OFFSET,
        }
    }

    #[inline]
    fn note(&mut self, is_skinned: bool, pos: [f32; 3]) {
        if is_skinned {
            self.any_skinned = true;
            for a in 0..3 {
                if pos[a] < self.rest_min[a] {
                    self.rest_min[a] = pos[a];
                }
                if pos[a] > self.rest_max[a] {
                    self.rest_max[a] = pos[a];
                }
            }
        } else {
            for a in 0..3 {
                if pos[a] < self.world_min[a] {
                    self.world_min[a] = pos[a];
                }
                if pos[a] > self.world_max[a] {
                    self.world_max[a] = pos[a];
                }
            }
            self.hash = super::types::fnv1a_bytes(self.hash, bytemuck::bytes_of(&pos));
        }
    }
}
