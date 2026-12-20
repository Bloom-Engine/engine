//! The virtual shadow map's dirty pages, a bounded number a frame (split from shadow_pass.rs).
//!
//! Virtual geometry draws its own clusters into each page, as into the
//! cascades: a selection per page from the page's view (error in the page's
//! texels, the sun's or the local lights' threshold, culled against the
//! page), its instances holding still as static content of the page (in its
//! signature), and the movers only into the pages redrawn every frame (the
//! dynamic overlay, and a local face a mover reaches). The stand-in meshes
//! cast nothing into the pages meanwhile.

use super::super::*;
use super::virtual_casters::{self, VirtualCasters, Which};
use super::{caster_pipeline, CasterDraw, Plan};
use crate::gpu;

/// A page's virtual-geometry view: its culling planes, the light's position
/// (a local face's) and kind, and which instances it draws.
struct PageVirtualView {
    planes: [[f32; 4]; 6],
    eye: [f32; 3],
    kind: virtual_casters::ViewKind,
    which: Which,
}

/// The page's view, if any virtual instance reaches it: the still ones, and
/// with `movers` those that move.
fn virtual_view_of(
    casters: &VirtualCasters<'_>,
    planes: [[f32; 4]; 6],
    eye: [f32; 3],
    kind: virtual_casters::ViewKind,
    movers: bool,
) -> Option<PageVirtualView> {
    let still = virtual_casters::signature(casters, &planes).is_some();
    let moving = movers && virtual_casters::moving(casters, &planes);
    let which = match (still, moving) {
        (false, false) => return None,
        (true, false) => Which::Still,
        (false, true) => Which::Moving,
        (true, true) => Which::Both,
    };
    Some(PageVirtualView {
        planes,
        eye,
        kind,
        which,
    })
}

pub(super) fn record(
    sm: &mut crate::shadows::ShadowMap,
    vsm_gpu_casters: &mut super::super::vsm_gpu_casters::VsmGpuCasters,
    draw: &CasterDraw<'_>,
    plan: &Plan<'_>,
    encoder: &mut gpu::CommandEncoder,
    profiler: &mut crate::profiler::Profiler,
    mut virtual_geometry: VirtualCasters<'_>,
) {
    vsm_gpu_casters.reset_stats();
    let pending_vsm_pages = sm.virtual_map.pending().to_vec();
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
            virtual_view: Option<PageVirtualView>,
        }
        let gpu_casters_enabled = vsm_gpu_casters.enabled();
        let mut gpu_page_count = 0usize;
        let mut gpu_casters = Vec::new();
        let mut max_gpu_page_candidates = 0usize;
        let mut page_work = Vec::with_capacity(pending_vsm_pages.len());

        for request in pending_vsm_pages.iter() {
            if let Some(local_light_index) = request.page.local_light_index() {
                let Some(local) = plan
                    .prepared_local_lights
                    .iter()
                    .find(|local| local.request.light_index == local_light_index)
                else {
                    continue;
                };
                let face = request.page.level as usize;
                let page_vp = local.face_vps[face];
                let page_planes = crate::scene::extract_frustum_planes(&page_vp);
                let page_entries: Vec<_> = draw
                    .nodes
                    .iter()
                    .enumerate()
                    .filter_map(|(entry_index, entry)| {
                        (plan.stand_ins.binary_search(&entry_index).is_err()
                            && (entry.wmin[0] > entry.wmax[0]
                                || !crate::scene::aabb_outside_frustum(
                                    &page_planes,
                                    entry.wmin,
                                    entry.wmax,
                                )))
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
                    // (a face a mover reaches is redrawn every frame: its
                    // signature carries the frame)
                    virtual_view: virtual_view_of(
                        &virtual_geometry,
                        page_planes,
                        local.request.position,
                        virtual_casters::ViewKind::Local,
                        true,
                    ),
                });
                continue;
            }
            let level = request.page.level as usize;
            let page_vp = crate::virtual_shadows::directional_page_vp(
                plan.vsm_level_vps[level],
                request.page,
            );
            let page_planes = crate::scene::extract_frustum_planes(&page_vp);
            let dynamic_overlay = sm.virtual_map.dynamic_overlay_contains(request.page);
            let gpu_scan = gpu_casters_enabled
                && !dynamic_overlay
                && plan.cascade_indices[level].len() <= max_entries;
            let mut gpu_candidate_indices = Vec::new();
            let mut page_entries = Vec::new();
            if gpu_scan {
                gpu_candidate_indices.reserve(plan.cascade_indices[level].len());
                page_entries.reserve(plan.cascade_indices[level].len());
                for &entry_index in &plan.cascade_indices[level] {
                    let entry = &draw.nodes[entry_index];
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
                    plan.cascade_indices[level]
                        .iter()
                        .copied()
                        .filter(|&entry_index| {
                            let entry = &draw.nodes[entry_index];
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
            let use_gpu = gpu_candidate_indices.len() >= vsm_gpu_casters::VSM_GPU_CASTER_MIN_DRAWS;
            max_gpu_page_candidates = max_gpu_page_candidates.max(gpu_candidate_indices.len());
            if use_gpu {
                page_entries.retain(|&entry_index| !draw.nodes[entry_index].gpu_opaque_shared);
            }
            if dynamic_overlay {
                let mut dynamic_entries: Vec<usize> = plan.cascade_indices[level]
                    .iter()
                    .copied()
                    .filter(|&entry_index| {
                        let entry = &draw.nodes[entry_index];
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
                    let entry = &draw.nodes[entry_index];
                    if entry.skinned {
                        0u8
                    } else if entry.foliage > 0.0 || entry.bend[0] > 0.0 {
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
                    let entry = &draw.nodes[entry_index];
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
                signature: plan.cascade_sigs[level],
                virtual_view: virtual_view_of(
                    &virtual_geometry,
                    page_planes,
                    [0.0; 3],
                    virtual_casters::ViewKind::Sun,
                    dynamic_overlay,
                ),
            });
        }
        if gpu_page_count == 0 {
            gpu_casters.clear();
        }
        vsm_gpu_casters.record_scan(page_work.len(), max_gpu_page_candidates);
        let gpu_active =
            vsm_gpu_casters.prepare(&draw.device, &draw.queue, gpu_page_count, &gpu_casters);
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
                let entry = &draw.nodes[entry_index];
                let uniforms = crate::shadows::ShadowUniforms {
                    light_vp: page_vp,
                    model: entry.transform,
                    misc: [
                        joint_pages::joint_offset_in_page(entry.joint_offset),
                        entry.bend[0],
                        entry.foliage,
                        entry.bend[1],
                    ],
                    wind: draw.wind,
                };
                let offset = slot * stride;
                uniform_data
                    [offset..offset + std::mem::size_of::<crate::shadows::ShadowUniforms>()]
                    .copy_from_slice(bytemuck::bytes_of(&uniforms));
            }
            let page_base = page_slot * page_region;
            if !page_entries.is_empty() {
                draw.queue.write_buffer(
                    sm.virtual_map
                        .render_uniform_buffer()
                        .expect("pending VSM pages require GPU resources"),
                    page_base as u64,
                    &uniform_data[..page_entries.len() * stride],
                );
            }

            // The page's clusters, selected ahead of its pass. A page that
            // cannot have them this frame is not drawn: it stays dirty, and
            // its receivers keep the cascades meanwhile.
            let virtual_slot = virtual_casters::FIRST_PAGE_SLOT + page_slot as u32;
            let virtual_drawn = match &work.virtual_view {
                None => false,
                Some(_) if page_slot as u32 >= virtual_casters::PAGE_SLOTS => continue,
                Some(view) => {
                    if !virtual_casters::record_view(
                        &mut virtual_geometry,
                        draw.queue,
                        encoder,
                        profiler,
                        virtual_slot,
                        page_vp,
                        &view.planes,
                        view.eye,
                        u32::from(crate::virtual_shadows::VSM_PHYSICAL_PAGE_SIZE),
                        view.kind,
                        view.which,
                    ) {
                        continue;
                    }
                    true
                }
            };
            {
                let page_view = sm
                    .virtual_map
                    .physical_page_view(request.physical_page)
                    .expect("resident VSM page requires a physical view");
                let vsm_uniforms = sm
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
                    let (vertex, index) = draw.gpu_driven.shared_geometry();
                    vsm_gpu_casters.draw_page(
                        &mut page_pass,
                        work.gpu_range.clone(),
                        vertex,
                        index,
                    );
                }
                let mut current_kind: Option<(u8, VertexLayout)> = None;
                for (slot, &entry_index) in page_entries.iter().enumerate() {
                    let entry = &draw.nodes[entry_index];
                    let offset = (page_base + slot * stride) as u32;
                    let kind = entry.sun_kind(sm);
                    page_cutout_draws += usize::from(entry.cutout_idx >= 0);
                    page_skinned_draws += usize::from(kind >= 2);
                    if current_kind != Some((kind, entry.layout)) {
                        page_pass.set_pipeline(caster_pipeline(sm, kind, entry.layout));
                        current_kind = Some((kind, entry.layout));
                    }
                    page_pass.set_bind_group(0, vsm_uniforms, &[offset]);
                    entry.bind_caster(&mut page_pass, draw.joint_pages, &draw.cutout_bgs);
                    super::ShadowDrawEntry::bind_bend(&mut page_pass, sm.bend.as_ref(), kind);
                    page_pass.set_vertex_buffer(0, draw.vbs[entry.vb_idx].slice(..));
                    bind_skin_zero(&mut page_pass, entry.layout, 1, draw.gpu_driven.skin_zero());
                    page_pass.set_index_buffer(
                        draw.ibs[entry.ib_idx].slice(..),
                        draw.ibs[entry.ib_idx].format(),
                    );
                    page_pass.draw_indexed(
                        entry.index_start..entry.index_start + entry.index_count,
                        entry.base_vertex,
                        0..1,
                    );
                }
                if virtual_drawn {
                    virtual_casters::draw(&virtual_geometry, &mut page_pass, virtual_slot);
                }
            }
            rendered_vsm_pages.push((request.page, work.signature));
            dynamic_overlay_rendered_pages += usize::from(work.dynamic_overlay);
        }
        sm.virtual_map
            .finish_rendered_pages(&draw.queue, &rendered_vsm_pages);
        sm.virtual_map.record_dynamic_overlay_work(
            dynamic_overlay_rendered_pages,
            dynamic_overlay_draws,
            dynamic_overlay_deferred_pages,
            page_cutout_draws,
            page_skinned_draws,
        );
        profiler.end("virtual_shadow_pages");
    }
}
