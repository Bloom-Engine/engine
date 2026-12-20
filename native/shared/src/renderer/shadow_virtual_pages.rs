//! The virtual shadow map's dirty pages, a bounded number a frame (split from shadow_pass.rs).
//!
//! Virtual geometry draws its own clusters into each page, as into the
//! cascades: error in the page's texels (the sun's or the local lights'
//! threshold), its instances holding still as static content of the page (in
//! its signature), and the movers only into the pages redrawn every frame
//! (the dynamic overlay, and a local face a mover reaches). The pages of a
//! clipmap level rendered in the same frame share one selection, culled to
//! their union, each cluster tagged with the range of pages it reaches; so
//! do the faces of a point light's cube (tagged with its faces). Each page
//! then draws its part of that selection. The stand-in meshes cast nothing
//! into the pages meanwhile.

use super::super::*;
use super::virtual_casters::{self, PageGroup, PagePart, VirtualCasters, Which};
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

/// What a page shares its selection with: the pages of its clipmap level
/// (`Grid`, with the level's projection), or the faces of its point light's
/// cube. A spot light's page has its own.
#[derive(Clone, Copy)]
enum PageShare {
    Grid([[f32; 4]; 4]),
    Cube(virtual_casters::CubeView),
    Alone,
}

/// The most pages the rectangle round a level's pages that share a selection
/// may span: a quarter of a 2048-texel cascade's texels.
const MAX_SHARED_AREA: u32 = 64;

/// The page grid of a clipmap level: x and y in pages (page `(i, j)` spans
/// `i..i + 1` and `j..j + 1`) from the level's projection.
fn grid_from_world(level_vp: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let half = f32::from(crate::virtual_shadows::VSM_VIRTUAL_PAGES_PER_AXIS) * 0.5;
    let grid = [
        [half, 0.0, 0.0, 0.0],
        [0.0, -half, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [half, half, 0.0, 1.0],
    ];
    mat4_multiply(grid, level_vp)
}

/// How far a directional page's texels reach past its square, in pages:
/// half its border on each side.
fn page_reach() -> f32 {
    let physical = f32::from(crate::virtual_shadows::VSM_PHYSICAL_PAGE_SIZE);
    let interior = f32::from(crate::virtual_shadows::VSM_PAGE_INTERIOR);
    (physical / interior - 1.0) * 0.5
}

#[cfg(feature = "models3d")]
const _: () = assert!(
    crate::virtual_shadows::VSM_VIRTUAL_PAGES_PER_AXIS as u32
        <= crate::virtual_geometry::VIRTUAL_PAGE_GRID_MAX
);

/// The culling planes of the union of `pages` (column, row) of the level
/// `level_vp`, each widened by its border as `directional_page_vp` draws it.
fn union_planes(level_vp: [[f32; 4]; 4], pages: impl Iterator<Item = [u16; 2]>) -> [[f32; 4]; 6] {
    let (mut lo, mut hi) = ([u16::MAX; 2], [0u16; 2]);
    for page in pages {
        for axis in 0..2 {
            lo[axis] = lo[axis].min(page[axis]);
            hi[axis] = hi[axis].max(page[axis]);
        }
    }
    let per_page = 2.0 / f32::from(crate::virtual_shadows::VSM_VIRTUAL_PAGES_PER_AXIS);
    let reach = page_reach() * per_page;
    // Normalized device x grows with the column, y falls with the row.
    let x0 = f32::from(lo[0]) * per_page - 1.0 - reach;
    let x1 = f32::from(hi[0] + 1) * per_page - 1.0 + reach;
    let y0 = 1.0 - f32::from(hi[1] + 1) * per_page - reach;
    let y1 = 1.0 - f32::from(lo[1]) * per_page + reach;
    let (sx, sy) = (2.0 / (x1 - x0), 2.0 / (y1 - y0));
    let crop = [
        [sx, 0.0, 0.0, 0.0],
        [0.0, sy, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [-(x0 + x1) * 0.5 * sx, -(y0 + y1) * 0.5 * sy, 0.0, 1.0],
    ];
    crate::scene::extract_frustum_planes(&mat4_multiply(crop, level_vp))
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
            /// The level, or the local light after the levels: pages of one
            /// can share a selection (see `PageShare`)...
            share_base: u32,
            /// ...and those with the same key do.
            share_key: u32,
            share: PageShare,
        }
        let gpu_casters_enabled = vsm_gpu_casters.enabled();
        let mut gpu_page_count = 0usize;
        let mut gpu_casters = Vec::new();
        let mut max_gpu_page_candidates = 0usize;
        let mut page_work = Vec::with_capacity(pending_vsm_pages.len());
        let page_selection = virtual_casters::page_selection(&virtual_geometry);
        // (measurement switches: a selection a page, or no clusters at all)
        let shares = |share: PageShare| match page_selection {
            virtual_casters::PageSelection::Shared => share,
            _ => PageShare::Alone,
        };
        let page_view = |view: Option<PageVirtualView>| {
            view.filter(|_| page_selection != virtual_casters::PageSelection::Off)
        };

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
                    virtual_view: page_view(virtual_view_of(
                        &virtual_geometry,
                        page_planes,
                        local.request.position,
                        virtual_casters::ViewKind::Local,
                        true,
                    )),
                    share_base: u32::from(crate::virtual_shadows::VSM_CLIP_LEVELS)
                        + u32::from(local_light_index),
                    share_key: 0,
                    share: shares(match local.request.projection {
                        crate::virtual_shadows::LocalShadowProjection::PointCube => {
                            PageShare::Cube(virtual_casters::CubeView {
                                position: local.request.position,
                                range: local.request.range,
                                near: crate::virtual_shadows::local_shadow_near(local.request),
                                face_scale: 1.0,
                                resolution: u32::from(
                                    crate::virtual_shadows::VSM_PHYSICAL_PAGE_SIZE,
                                ),
                            })
                        }
                        crate::virtual_shadows::LocalShadowProjection::Spot { .. } => {
                            PageShare::Alone
                        }
                    }),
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
                virtual_view: page_view(virtual_view_of(
                    &virtual_geometry,
                    page_planes,
                    [0.0; 3],
                    virtual_casters::ViewKind::Sun,
                    dynamic_overlay,
                )),
                share_base: level as u32,
                share_key: 0,
                share: shares(PageShare::Grid(plan.vsm_level_vps[level])),
            });
        }
        // The pages that share a selection are drawn one after another, with
        // no other selection between them. A level's pages share in runs, by
        // row then column, while the rectangle round a run's pages (which its
        // selection covers) stays within `MAX_SHARED_AREA` pages: scattered
        // pages do not select the whole level between them.
        page_work.sort_by_key(|work| (work.share_base, work.request.page.y, work.request.page.x));
        let mut run: Option<(u32, [u16; 2], [u16; 2])> = None;
        let mut key = 0;
        for work in &mut page_work {
            let page = [work.request.page.x, work.request.page.y];
            let joined = match run {
                Some((base, lo, hi)) if base == work.share_base => {
                    if work.virtual_view.is_none() || !matches!(work.share, PageShare::Grid(_)) {
                        Some((base, lo, hi))
                    } else {
                        let lo = [lo[0].min(page[0]), lo[1].min(page[1])];
                        let hi = [hi[0].max(page[0]), hi[1].max(page[1])];
                        let area = u32::from(hi[0] - lo[0] + 1) * u32::from(hi[1] - lo[1] + 1);
                        (area <= MAX_SHARED_AREA).then_some((base, lo, hi))
                    }
                }
                _ => None,
            };
            run = Some(joined.unwrap_or_else(|| {
                key += 1;
                (work.share_base, page, page)
            }));
            work.share_key = key;
        }
        // The selection last made, for the pages of this key; `None` when it
        // could not be made (its pages are not drawn this frame).
        let mut shared: Option<(u32, Option<Which>)> = None;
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

            // The page's clusters, selected ahead of its pass (once for the
            // pages that share a selection). A page that cannot have them
            // this frame is not drawn: it stays dirty, and its receivers keep
            // the cascades meanwhile.
            let virtual_slot = virtual_casters::FIRST_PAGE_SLOT + page_slot as u32;
            let virtual_drawn = match (&work.virtual_view, work.share) {
                (None, _) => false,
                (Some(_), _) if page_slot as u32 >= virtual_casters::PAGE_SLOTS => continue,
                (Some(view), PageShare::Alone) => {
                    // (a selection of its own ends any shared one)
                    shared = None;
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
                (Some(view), share) => {
                    if shared.is_none_or(|(key, _)| key != work.share_key) {
                        let group: Vec<&VsmPageWork> = page_work[page_slot..]
                            .iter()
                            .take_while(|other| other.share_key == work.share_key)
                            .filter(|other| other.virtual_view.is_some())
                            .collect();
                        let which = group
                            .iter()
                            .filter_map(|other| other.virtual_view.as_ref())
                            .fold(view.which, |which, other| which.union(other.which));
                        let group_view = match share {
                            PageShare::Grid(level_vp) => PageGroup::Grid {
                                grid_from_world: grid_from_world(level_vp),
                                planes: union_planes(
                                    level_vp,
                                    group
                                        .iter()
                                        .map(|other| [other.request.page.x, other.request.page.y]),
                                ),
                                page_reach: page_reach(),
                                page_texels: u32::from(crate::virtual_shadows::VSM_PAGE_INTERIOR),
                            },
                            PageShare::Cube(cube) => PageGroup::Cube(cube),
                            PageShare::Alone => unreachable!("a page alone has its own view"),
                        };
                        let recorded = virtual_casters::record_page_group(
                            &mut virtual_geometry,
                            draw.queue,
                            encoder,
                            profiler,
                            virtual_slot,
                            group_view,
                            which,
                        );
                        shared = Some((work.share_key, recorded.then_some(which)));
                    }
                    let Some((_, Some(group_which))) = shared else {
                        continue;
                    };
                    let part = match share {
                        PageShare::Cube(_) => PagePart::Face(u32::from(request.page.level)),
                        _ => PagePart::Grid([u32::from(request.page.x), u32::from(request.page.y)]),
                    };
                    if !virtual_casters::prepare_page(
                        &mut virtual_geometry,
                        draw.queue,
                        virtual_slot,
                        page_vp,
                        part,
                        view.which,
                        group_which,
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
