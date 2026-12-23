//! Per-node material bind groups, the batch order and the scene's draw
//! submission for the camera and depth passes.

use super::*;

impl SceneGraph {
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
            let swapped = !replaced.is_empty() && node.material.shows_any_texture(&replaced);
            if swapped {
                node.mat_dirty = true;
            }
            if !(node.visible || node.warm) || node.index_count() == 0 {
                if swapped {
                    // Not made again before it is shown: until then its bind
                    // groups would keep the old textures in memory.
                    node.gpu_material_bg = None;
                    node.gpu_shadow_cutout_bg = None;
                    node.gpu_refractive_material_bg = None;
                    node.gpu_layered_material_bg = None;
                }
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
                            node.material.leaf_through,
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
                        node.material.leaf_through,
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
                        node.gpu_vb_layout == VertexLayout::Static,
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
    /// joints/weights stream of the static one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_with_material_specializations<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        gpu_driven_enabled: bool,
        imported_refraction_enabled: bool,
        base_pipeline: &'a crate::renderer::vertex_formats::LeafPipelines,
        layered: Option<&'a crate::renderer::layered_pbr_scene::SceneLayeredPbrResources>,
        prepassed_pipeline: Option<&'a crate::renderer::vertex_formats::LeafPipelines>,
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
        base_pipeline: &'a crate::renderer::vertex_formats::LeafPipelines,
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
    pub(super) fn opaque_node_draws<'a>(
        &'a self,
        gpu_driven_enabled: bool,
        imported_refraction_enabled: bool,
        render_layer: u32,
    ) -> impl Iterator<
        Item = (
            &'a SceneNode,
            Option<&'a LodLevel>,
            &'a gpu::Buffer,
            &'a IndexBuffer,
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
                || node.index_count() == 0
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
            pass.set_index_buffer(ib.slice(..), ib.format());
            pass.draw_indexed(0..index_count, 0, 0..1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_with_material_pipeline_selection<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        gpu_driven_enabled: bool,
        imported_refraction_enabled: bool,
        base_pipeline: &'a crate::renderer::vertex_formats::LeafPipelines,
        layered: Option<&'a crate::renderer::layered_pbr_scene::SceneLayeredPbrResources>,
        render_layer: u32,
        prepassed_pipeline: Option<&'a crate::renderer::vertex_formats::LeafPipelines>,
        skin_zero: &'a gpu::Buffer,
    ) {
        // With `prepassed_pipeline`, the nodes the depth prepass drew (`SceneNode::depth_prepassed`)
        // take it, or the layered prepassed one; the rest keep the depth-writing pipelines. Every
        // choice is per vertex format, and a cut-out's the leaf twin (vertex_formats.rs).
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
            let at = (layout, node.material.alpha_mode == MaterialAlphaMode::Mask);
            let key = (layered_material.is_some(), uses_uv1, prepassed, at);
            if current_pipeline != Some(key) {
                if let (Some(layered), Some(_)) = (layered, layered_material) {
                    pass.set_pipeline(layered.opaque_pipeline(uses_uv1, prepassed, layout));
                } else if let (true, Some(prepassed_pipeline)) = (prepassed, prepassed_pipeline) {
                    pass.set_pipeline(prepassed_pipeline.get_leaf(layout, at.1));
                } else {
                    pass.set_pipeline(base_pipeline.get_leaf(layout, at.1));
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
            pass.set_index_buffer(ib.slice(..), ib.format());
            pass.draw_indexed(0..index_count, 0, 0..1);
        }
    }
}
