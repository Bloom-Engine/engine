//! The sun's cascades: per cascade, the static casters into the cache when they are stale, then
//! the moving ones over a copy of it into the live map (split from shadow_pass.rs).

use super::super::*;
use super::{caster_pipeline, CasterDraw, Plan};
use crate::gpu;

/// The frame's virtual-geometry casters, when they cast into the cascades.
#[cfg(feature = "models3d")]
pub(super) type VirtualCasters<'a> =
    Option<&'a mut super::super::virtual_geometry_integration::RendererVirtualGeometry>;
#[cfg(not(feature = "models3d"))]
pub(super) type VirtualCasters<'a> = NoVirtualCasters;
#[cfg(not(feature = "models3d"))]
pub(super) struct NoVirtualCasters;

/// Select and emit cascade `cascade`'s virtual clusters ahead of its pass.
#[cfg(feature = "models3d")]
fn record_virtual(
    casters: &mut VirtualCasters<'_>,
    draw: &CasterDraw<'_>,
    encoder: &mut gpu::CommandEncoder,
    profiler: &mut crate::profiler::Profiler,
    cascade: usize,
    vp: [[f32; 4]; 4],
    resolution: u32,
) -> bool {
    casters.as_deref_mut().is_some_and(|state| {
        state.record_shadow_view(
            draw.queue,
            encoder,
            vp,
            [0.0; 3],
            resolution,
            cascade as u32,
            profiler,
        )
    })
}

#[cfg(not(feature = "models3d"))]
fn record_virtual(
    _: &mut VirtualCasters<'_>,
    _: &CasterDraw<'_>,
    _: &mut gpu::CommandEncoder,
    _: &mut crate::profiler::Profiler,
    _: usize,
    _: [[f32; 4]; 4],
    _: u32,
) -> bool {
    false
}

#[cfg(feature = "models3d")]
fn draw_virtual<'a>(
    casters: &'a VirtualCasters<'_>,
    pass: &mut gpu::RenderPass<'a>,
    cascade: usize,
) {
    if let Some(state) = casters.as_deref() {
        state.draw_shadow_view(pass, cascade as u32);
    }
}

#[cfg(not(feature = "models3d"))]
fn draw_virtual(_: &VirtualCasters<'_>, _: &mut gpu::RenderPass<'_>, _: usize) {}

pub(super) fn record(
    sm: &mut crate::shadows::ShadowMap,
    draw: &CasterDraw<'_>,
    plan: &Plan<'_>,
    encoder: &mut gpu::CommandEncoder,
    profiler: &mut crate::profiler::Profiler,
    mut virtual_casters: VirtualCasters<'_>,
) {
    let instanced_meshes = material_shadow::cached_meshes(draw.model_gpu_cache, draw.gpu_driven);
    for cascade in 0..crate::shadows::NUM_CASCADES {
        let stride = crate::shadows::SHADOW_UNIFORM_STRIDE as usize;
        let max = crate::shadows::SHADOW_MAX_NODES as usize;
        let max_dynamic = crate::shadows::SHADOW_MAX_DYNAMIC as usize;
        let max_static = max - max_dynamic;
        let cascade_base = cascade * stride * max;
        let cascade_vp = sm.light_vps[cascade];
        let entries = &plan.cascade_indices[cascade];

        let vp_changed = sm
            .rendered_light_vps
            .map(|vps| vps[cascade] != sm.light_vps[cascade])
            .unwrap_or(true);
        let is_far = plan.far_on && cascade == plan.far_cascade;
        let static_stale = if is_far {
            plan.far_due
        } else {
            plan.force_all
                || vp_changed
                || sm.rendered_cascade_sig[cascade] != plan.cascade_sigs[cascade]
        };
        let dyn_now = entries.iter().any(|&ei| draw.nodes[ei].dynamic)
            || plan.instanced_moving[cascade]
            || draw.imposters.is_some();
        if !static_stale && !dyn_now && !sm.had_dynamic[cascade] {
            // Live texture already holds exactly this content.
            continue;
        }
        if plan.stagger_skip[cascade] {
            continue;
        }

        if static_stale {
            // The far map has its own uniform buffer, sized to its casters.
            let cap = if is_far { usize::MAX } else { max_static };
            let static_entries: Vec<usize> = entries
                .iter()
                .copied()
                .filter(|&ei| !draw.nodes[ei].dynamic)
                .take(cap)
                .collect();
            let mut far_batch = None;
            if is_far {
                sm.far_state
                    .uniforms_for(&draw.device, &sm.uniform_layout, static_entries.len());
                let state = &mut sm.far_state;
                far_batch = Some(state.batch(&draw.device, static_entries.len()));
            }
            // A cache that holds only the clear stays as it is while there is still
            // nothing to draw into it: no pass (issue 375, the empty cascades under a
            // full-screen card).
            let nothing_static = static_entries.is_empty()
                && plan.instanced_cached[cascade] == 0
                && plan.virtual_casters[cascade] == 0;
            let keep_clear =
                nothing_static && sm.static_cache_clear[cascade] && !sm.always_fresh && !is_far;
            if !keep_clear {
                let (static_buffer, static_bind_group, static_base) =
                    match (is_far, sm.far_state.uniforms.as_ref()) {
                        (true, Some(far_uniforms)) => (&far_uniforms.0, &far_uniforms.1, 0usize),
                        _ => (&sm.uniform_buffer, &sm.uniform_bind_group, cascade_base),
                    };
                let mut uniform_data: Vec<u8> = vec![0u8; stride * static_entries.len().max(1)];
                for (slot, &ei) in static_entries.iter().enumerate() {
                    let uniforms = crate::shadows::ShadowUniforms {
                        light_vp: far_batch.as_ref().map_or(cascade_vp, |b| b.vp),
                        model: draw.nodes[ei].transform,
                        misc: [
                            joint_pages::joint_offset_in_page(draw.nodes[ei].joint_offset),
                            0.0,
                            draw.nodes[ei].foliage,
                            0.0,
                        ],
                        wind: draw.wind,
                    };
                    let off = slot * stride;
                    uniform_data[off..off + std::mem::size_of::<crate::shadows::ShadowUniforms>()]
                        .copy_from_slice(bytemuck::bytes_of(&uniforms));
                }
                // Each cascade owns its own slice of the uniform buffer —
                // all write_buffer calls execute at submit, BEFORE any of
                // the encoded passes run, so sharing one region would
                // leave every cascade rendering with the last cascade's
                // matrices (the no-near-shadows bug).
                if !static_entries.is_empty() {
                    draw.queue.write_buffer(
                        static_buffer,
                        static_base as u64,
                        &uniform_data[..static_entries.len() * stride],
                    );
                }
                // Virtual clusters go in with the static casters, on the far
                // map's last batch like the instanced ones. Their selection
                // is a compute pass, so it is recorded ahead of the depth pass.
                let virtual_drawn = plan.virtual_casters[cascade] != 0
                    && far_batch.as_ref().is_none_or(|b| b.last)
                    && record_virtual(
                        &mut virtual_casters,
                        draw,
                        encoder,
                        profiler,
                        cascade,
                        far_batch.as_ref().map_or(cascade_vp, |b| b.vp),
                        if is_far {
                            sm.far_state
                                .staging_size()
                                .unwrap_or_else(crate::shadows::cascade_map_size)
                        } else {
                            crate::shadows::cascade_map_size()
                        },
                    );
                {
                    let shadow_ts = profiler.pass_timestamp_writes("shadow_pass");
                    let mut shadow_pass = encoder.begin_render(&gpu::RenderTargets {
                        label: Some("shadow_pass_static"),
                        color: &[],
                        depth: Some(crate::far_shadow::static_target(
                            &sm,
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
                        let entry = &draw.nodes[ei];
                        let offset = (static_base + slot * stride) as u32;
                        let kind: u8 = entry.kind();
                        if cur_kind != Some((kind, entry.layout)) {
                            shadow_pass.set_pipeline(caster_pipeline(sm, kind, entry.layout));
                            cur_kind = Some((kind, entry.layout));
                        }
                        shadow_pass.set_bind_group(0, static_bind_group, &[offset]);
                        entry.bind_caster(&mut shadow_pass, draw.joint_pages, &draw.cutout_bgs);
                        shadow_pass.set_vertex_buffer(0, draw.vbs[entry.vb_idx].slice(..));
                        bind_skin_zero(
                            &mut shadow_pass,
                            entry.layout,
                            1,
                            draw.gpu_driven.skin_zero(),
                        );
                        shadow_pass.set_index_buffer(
                            draw.ibs[entry.ib_idx].slice(..),
                            draw.ibs[entry.ib_idx].format(),
                        );
                        shadow_pass.draw_indexed(
                            entry.index_start..entry.index_start + entry.index_count,
                            entry.base_vertex,
                            0..1,
                        );
                    }
                    if virtual_drawn {
                        draw_virtual(&virtual_casters, &mut shadow_pass, cascade);
                    }
                    if far_batch.as_ref().is_none_or(|b| b.last) {
                        draw.material_system.draw_shadow_casters(
                            &draw.queue,
                            &mut shadow_pass,
                            (cascade, material_shadow::CasterStage::Cached),
                            far_batch.as_ref().map_or(cascade_vp, |b| b.vp),
                            instanced_meshes,
                        );
                    }
                }
            }
            sm.static_cache_clear[cascade] = nothing_static;
            sm.rendered_cascade_sig[cascade] = plan.cascade_sigs[cascade];
            if far_batch.as_ref().is_some_and(|b| b.last) {
                let casters = static_entries.len()
                    + plan.instanced_cached[cascade]
                    + plan.virtual_casters[cascade];
                crate::far_shadow::finish(sm, encoder, plan.far_cascade, casters);
            }
        }

        // A live layer that holds only the clear, from a clear cache with no
        // dynamic caster since, needs neither the copy nor a pass.
        if !dyn_now
            && !sm.always_fresh
            && sm.static_cache_clear[cascade]
            && sm.live_layer_clear[cascade]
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
                sm.static_depth_textures[cascade].as_image_copy(),
                gpu::TexelCopyTextureInfo {
                    texture: &sm.depth_texture,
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
                .filter(|&ei| draw.nodes[ei].dynamic)
                .collect();
            if dyn_entries.len() > max_dynamic {
                dyn_entries.sort_by_key(|&ei| {
                    let e = &draw.nodes[ei];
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
                    model: draw.nodes[ei].transform,
                    misc: [
                        joint_pages::joint_offset_in_page(draw.nodes[ei].joint_offset),
                        0.0,
                        draw.nodes[ei].foliage,
                        0.0,
                    ],
                    wind: draw.wind,
                };
                let off = slot * stride;
                uniform_data[off..off + std::mem::size_of::<crate::shadows::ShadowUniforms>()]
                    .copy_from_slice(bytemuck::bytes_of(&uniforms));
            }
            if !dyn_entries.is_empty() {
                draw.queue.write_buffer(
                    &sm.uniform_buffer,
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
                        &sm.depth_views[cascade],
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
                    shadow_pass.set_pipeline(&sm.restore_pipeline);
                    shadow_pass.set_bind_group(0, &sm.restore_bind_groups[cascade], &[]);
                    shadow_pass.draw(0..3, 0..1);
                }
                let mut cur_kind: Option<(u8, VertexLayout)> = None;
                for (slot, &ei) in dyn_entries.iter().enumerate() {
                    let entry = &draw.nodes[ei];
                    let offset = (dyn_base + slot * stride) as u32;
                    let kind: u8 = entry.kind();
                    if cur_kind != Some((kind, entry.layout)) {
                        shadow_pass.set_pipeline(caster_pipeline(sm, kind, entry.layout));
                        cur_kind = Some((kind, entry.layout));
                    }
                    shadow_pass.set_bind_group(0, &sm.uniform_bind_group, &[offset]);
                    entry.bind_caster(&mut shadow_pass, draw.joint_pages, &draw.cutout_bgs);
                    shadow_pass.set_vertex_buffer(0, draw.vbs[entry.vb_idx].slice(..));
                    bind_skin_zero(
                        &mut shadow_pass,
                        entry.layout,
                        1,
                        draw.gpu_driven.skin_zero(),
                    );
                    shadow_pass.set_index_buffer(
                        draw.ibs[entry.ib_idx].slice(..),
                        draw.ibs[entry.ib_idx].format(),
                    );
                    shadow_pass.draw_indexed(
                        entry.index_start..entry.index_start + entry.index_count,
                        entry.base_vertex,
                        0..1,
                    );
                }
                if let Some(s) = draw.imposters {
                    s.shadow(&mut shadow_pass, draw.queue, cascade, cascade_vp);
                    s.split_shadow(
                        &mut shadow_pass,
                        &draw.material_system.instance_cull,
                        draw.queue,
                        cascade,
                        cascade_vp,
                    );
                }
                if plan.instanced_moving[cascade] {
                    draw.material_system.draw_shadow_casters(
                        &draw.queue,
                        &mut shadow_pass,
                        (cascade, material_shadow::CasterStage::Moving),
                        cascade_vp,
                        instanced_meshes,
                    );
                }
            }
        }
        sm.had_dynamic[cascade] = dyn_now;
        sm.live_layer_clear[cascade] = sm.static_cache_clear[cascade] && !dyn_now;
        sm.live_cascade_generation[cascade] = sm.live_cascade_generation[cascade].wrapping_add(1);
    }
}
