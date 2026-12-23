//! The frame's virtual-geometry casters as the shadow passes see them: the
//! sun's cascades, the character shadow tiles, the virtual shadow pages and
//! the local lights' cube faces. Each shadow view selects its clusters into
//! the shared selector ahead of its depth pass (a compute pass cannot run
//! inside it) and then draws them there. Without the `models3d` feature
//! there are none.

use crate::gpu;

/// Shadow-view parameter slots: the cascades' static halves take the first,
/// their moving halves the next, then two a character tile (its still
/// casters near the character, its movers), one a virtual shadow page, and
/// the local lights' faces the rest (`VIRTUAL_SHADOW_VIEW_SLOTS` in all).
pub(crate) const FIRST_MOVING_CASCADE_SLOT: u32 = crate::shadows::NUM_CASCADES as u32;
pub(crate) const FIRST_TILE_SLOT: u32 = 2 * crate::shadows::NUM_CASCADES as u32;
pub(crate) const FIRST_PAGE_SLOT: u32 = FIRST_TILE_SLOT + 2 * crate::character_shadows::MAX_TILES;
/// Pages a frame can draw clusters into: every page a frame renders.
pub(crate) const PAGE_SLOTS: u32 = crate::virtual_shadows::VSM_MAX_PAGE_RENDER_BUDGET as u32;
pub(crate) const FIRST_LOCAL_SLOT: u32 = FIRST_PAGE_SLOT + PAGE_SLOTS;
#[cfg(feature = "models3d")]
const _: () = assert!(FIRST_LOCAL_SLOT + 32 <= SLOTS);

#[cfg(feature = "models3d")]
pub(crate) type VirtualCasters<'a> =
    Option<&'a mut super::virtual_geometry_integration::RendererVirtualGeometry>;
#[cfg(not(feature = "models3d"))]
pub(crate) type VirtualCasters<'a> = NoVirtualCasters;
#[cfg(not(feature = "models3d"))]
pub(crate) struct NoVirtualCasters;

/// Parameter slots a frame has for shadow views.
#[cfg(feature = "models3d")]
pub(crate) const SLOTS: u32 = crate::virtual_geometry::VIRTUAL_SHADOW_VIEW_SLOTS;
#[cfg(not(feature = "models3d"))]
pub(crate) const SLOTS: u32 = 0;

/// Select and emit shadow view `slot`'s clusters: the instances that move
/// this frame (`moving`), or those that hold still. False when there are
/// none to draw (no virtual casters, or the view was suppressed).
#[cfg(feature = "models3d")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    casters: &mut VirtualCasters<'_>,
    queue: &gpu::Queue,
    encoder: &mut gpu::CommandEncoder,
    profiler: &mut crate::profiler::Profiler,
    slot: u32,
    view_projection: [[f32; 4]; 4],
    eye: [f32; 3],
    resolution: u32,
    moving: bool,
) -> bool {
    casters.as_deref_mut().is_some_and(|state| {
        state.record_shadow_view(
            queue,
            encoder,
            view_projection,
            eye,
            resolution,
            slot,
            if moving {
                crate::virtual_geometry::VirtualShadowCasters::Moving
            } else {
                crate::virtual_geometry::VirtualShadowCasters::Static
            },
            profiler,
        )
    })
}

#[cfg(not(feature = "models3d"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    _: &mut VirtualCasters<'_>,
    _: &gpu::Queue,
    _: &mut gpu::CommandEncoder,
    _: &mut crate::profiler::Profiler,
    _: u32,
    _: [[f32; 4]; 4],
    _: [f32; 3],
    _: u32,
    _: bool,
) -> bool {
    false
}

/// Draw what [`record`] selected for `slot`, inside the view's depth pass.
#[cfg(feature = "models3d")]
pub(crate) fn draw<'a>(casters: &'a VirtualCasters<'_>, pass: &mut gpu::RenderPass<'a>, slot: u32) {
    if let Some(state) = casters.as_deref() {
        state.draw_shadow_view(pass, slot);
    }
}

#[cfg(not(feature = "models3d"))]
pub(crate) fn draw(_: &VirtualCasters<'_>, _: &mut gpu::RenderPass<'_>, _: u32) {}

/// The casting instances that hold still and reach `planes`, for a view's
/// static cache:
/// `None` when none does, else their signature.
#[cfg(feature = "models3d")]
pub(crate) fn signature(casters: &VirtualCasters<'_>, planes: &[[f32; 4]; 6]) -> Option<u64> {
    let (signature, count) = casters.as_deref()?.shadow_signature(planes);
    (count != 0).then_some(signature)
}

#[cfg(not(feature = "models3d"))]
pub(crate) fn signature(_: &VirtualCasters<'_>, _: &[[f32; 4]; 6]) -> Option<u64> {
    None
}

/// Whether a virtual instance that moves this frame reaches `planes`.
#[cfg(feature = "models3d")]
pub(crate) fn moving(casters: &VirtualCasters<'_>, planes: &[[f32; 4]; 6]) -> bool {
    casters
        .as_deref()
        .is_some_and(|state| state.shadow_moving(planes))
}

#[cfg(not(feature = "models3d"))]
pub(crate) fn moving(_: &VirtualCasters<'_>, _: &[[f32; 4]; 6]) -> bool {
    false
}

/// A light's whole cube in one selection, in selection slot `slot`
/// (`VirtualGeometryView::for_shadow_cube`): its movers, or those holding
/// still. Its faces are then drawn with [`prepare_face`] and [`draw`].
#[cfg(feature = "models3d")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_cube(
    casters: &mut VirtualCasters<'_>,
    queue: &gpu::Queue,
    encoder: &mut gpu::CommandEncoder,
    profiler: &mut crate::profiler::Profiler,
    slot: u32,
    cube: CubeView,
    moving: bool,
) -> bool {
    casters.as_deref_mut().is_some_and(|state| {
        let error = state.cube_shadow_error_texels();
        state.record_shadow_cube(
            queue,
            encoder,
            crate::virtual_geometry::VirtualGeometryView::for_shadow_cube(
                cube.position,
                cube.range,
                cube.near,
                cube.face_scale,
                cube.resolution,
                error,
            ),
            slot,
            if moving {
                crate::virtual_geometry::VirtualShadowCasters::Moving
            } else {
                crate::virtual_geometry::VirtualShadowCasters::Static
            },
            profiler,
        )
    })
}

#[cfg(not(feature = "models3d"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_cube(
    _: &mut VirtualCasters<'_>,
    _: &gpu::Queue,
    _: &mut gpu::CommandEncoder,
    _: &mut crate::profiler::Profiler,
    _: u32,
    _: CubeView,
    _: bool,
) -> bool {
    false
}

/// A light's shadow cube as one selection view sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CubeView {
    pub position: [f32; 3],
    pub range: f32,
    pub near: f32,
    pub face_scale: f32,
    pub resolution: u32,
}

/// Raster slot `slot` draws face `face` (+X -X +Y -Y +Z -Z) of the cube
/// [`record_cube`] last selected.
#[cfg(feature = "models3d")]
pub(crate) fn prepare_face(
    casters: &mut VirtualCasters<'_>,
    queue: &gpu::Queue,
    slot: u32,
    view_projection: [[f32; 4]; 4],
    face: u32,
) -> bool {
    casters
        .as_deref_mut()
        .is_some_and(|state| state.prepare_shadow_face(queue, slot, view_projection, face))
}

#[cfg(not(feature = "models3d"))]
pub(crate) fn prepare_face(
    _: &mut VirtualCasters<'_>,
    _: &gpu::Queue,
    _: u32,
    _: [[f32; 4]; 4],
    _: u32,
) -> bool {
    false
}

/// The kind of shadow map a view draws into: its error and page requests
/// follow the sun's cascades or the local lights' cubes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewKind {
    Sun,
    Local,
}

/// Select and emit the clusters of a view of `resolution` texels through
/// `view_projection`, culled against `planes` (the view's own frustum, or a
/// part of it), into slot `slot`; then draw them with [`draw`] in the view's
/// depth pass. False when there is nothing to draw.
#[cfg(feature = "models3d")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_view(
    casters: &mut VirtualCasters<'_>,
    queue: &gpu::Queue,
    encoder: &mut gpu::CommandEncoder,
    profiler: &mut crate::profiler::Profiler,
    slot: u32,
    view_projection: [[f32; 4]; 4],
    planes: &[[f32; 4]; 6],
    eye: [f32; 3],
    resolution: u32,
    kind: ViewKind,
    which: Which,
) -> bool {
    let Some(state) = casters.as_deref_mut() else {
        return false;
    };
    let (error, request) = match kind {
        ViewKind::Sun => (state.shadow_error_texels(), state.shadow_requests().0),
        ViewKind::Local => (state.cube_shadow_error_texels(), state.shadow_requests().1),
    };
    let mut view = crate::virtual_geometry::VirtualGeometryView::for_shadow_map(
        view_projection,
        eye,
        resolution,
        error,
    );
    view.frustum_planes = *planes;
    let drawn =
        state.record_shadow_selection(queue, encoder, view, slot, which.into(), request, profiler);
    if drawn {
        state.count_extra_view(slot >= FIRST_PAGE_SLOT);
    }
    drawn
}

#[cfg(not(feature = "models3d"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_view(
    _: &mut VirtualCasters<'_>,
    _: &gpu::Queue,
    _: &mut gpu::CommandEncoder,
    _: &mut crate::profiler::Profiler,
    _: u32,
    _: [[f32; 4]; 4],
    _: &[[f32; 4]; 6],
    _: [f32; 3],
    _: u32,
    _: ViewKind,
    _: Which,
) -> bool {
    false
}

/// The pages of one map a frame renders, selected together: those of a
/// level of the sun's clipmap through the level's page grid, culled to their
/// union (`grid_from_world` maps to the grid in pages, see
/// `VirtualGeometryView::for_shadow_pages`); or the faces of a point light's
/// cube.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PageGroup {
    Grid {
        grid_from_world: [[f32; 4]; 4],
        planes: [[f32; 4]; 6],
        page_reach: f32,
        page_texels: u32,
    },
    Cube(CubeView),
}

/// Select and emit the clusters of a group of pages once, into slot `slot`
/// (the slot of its first page): `which` the instances any of them draws.
/// Each page then draws its part with [`prepare_page`] and [`draw`], while
/// no other view has been selected since. False when there is nothing to
/// draw.
#[cfg(feature = "models3d")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_page_group(
    casters: &mut VirtualCasters<'_>,
    queue: &gpu::Queue,
    encoder: &mut gpu::CommandEncoder,
    profiler: &mut crate::profiler::Profiler,
    slot: u32,
    group: PageGroup,
    which: Which,
) -> bool {
    match group {
        PageGroup::Cube(cube) => {
            let Some(state) = casters.as_deref_mut() else {
                return false;
            };
            let error = state.cube_shadow_error_texels();
            state.record_shadow_cube(
                queue,
                encoder,
                crate::virtual_geometry::VirtualGeometryView::for_shadow_cube(
                    cube.position,
                    cube.range,
                    cube.near,
                    cube.face_scale,
                    cube.resolution,
                    error,
                ),
                slot,
                which.into(),
                profiler,
            )
        }
        PageGroup::Grid {
            grid_from_world,
            planes,
            page_reach,
            page_texels,
        } => {
            let Some(state) = casters.as_deref_mut() else {
                return false;
            };
            let view = crate::virtual_geometry::VirtualGeometryView::for_shadow_pages(
                grid_from_world,
                planes,
                page_reach,
                page_texels,
                state.shadow_error_texels(),
            );
            let request = state.shadow_requests().0;
            state.record_shadow_pages(queue, encoder, view, slot, which.into(), request, profiler)
        }
    }
}

#[cfg(not(feature = "models3d"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_page_group(
    _: &mut VirtualCasters<'_>,
    _: &gpu::Queue,
    _: &mut gpu::CommandEncoder,
    _: &mut crate::profiler::Profiler,
    _: u32,
    _: PageGroup,
    _: Which,
) -> bool {
    false
}

/// How the virtual shadow pages select their clusters this frame.
#[cfg(feature = "models3d")]
pub(crate) fn page_selection(casters: &VirtualCasters<'_>) -> PageSelection {
    casters
        .as_deref()
        .map_or(PageSelection::Shared, |state| state.page_selection())
}

#[cfg(not(feature = "models3d"))]
pub(crate) fn page_selection(_: &VirtualCasters<'_>) -> PageSelection {
    PageSelection::Shared
}

#[cfg(feature = "models3d")]
pub(crate) use crate::renderer::virtual_geometry_integration::PageSelection;

/// How the virtual shadow pages select their clusters.
#[cfg(not(feature = "models3d"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PageSelection {
    #[default]
    Shared,
    PerPage,
    Off,
}

/// Which part of its group's selection a page draws: a face of the cube,
/// or a page (column, row) of the grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PagePart {
    Face(u32),
    Grid([u32; 2]),
}

/// Raster slot `slot` draws page `part` through `view_projection` from the
/// selection [`record_page_group`] last made, the instances `which` (of
/// those the group selected, `group_which`).
#[cfg(feature = "models3d")]
pub(crate) fn prepare_page(
    casters: &mut VirtualCasters<'_>,
    queue: &gpu::Queue,
    slot: u32,
    view_projection: [[f32; 4]; 4],
    part: PagePart,
    which: Which,
    group_which: Which,
) -> bool {
    let Some(state) = casters.as_deref_mut() else {
        return false;
    };
    let (face, page) = match part {
        PagePart::Face(face) => (Some(face), None),
        PagePart::Grid(page) => (None, Some(page)),
    };
    let filter = crate::virtual_geometry::VirtualShadowRasterFilter {
        face,
        page,
        casters: if which == group_which {
            crate::virtual_geometry::VirtualShadowCasters::All
        } else {
            which.into()
        },
    };
    let prepared = state.prepare_shadow_filtered(queue, slot, view_projection, filter);
    if prepared {
        state.count_extra_view(true);
    }
    prepared
}

#[cfg(not(feature = "models3d"))]
pub(crate) fn prepare_page(
    _: &mut VirtualCasters<'_>,
    _: &gpu::Queue,
    _: u32,
    _: [[f32; 4]; 4],
    _: PagePart,
    _: Which,
    _: Which,
) -> bool {
    false
}

/// Which casters a view draws: those holding still, the movers, or both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Which {
    Still,
    Moving,
    Both,
}

impl Which {
    /// What a selection shared by views drawing `self` and `other` takes.
    pub(crate) fn union(self, other: Self) -> Self {
        if self == other {
            self
        } else {
            Self::Both
        }
    }
}

#[cfg(feature = "models3d")]
impl From<Which> for crate::virtual_geometry::VirtualShadowCasters {
    fn from(which: Which) -> Self {
        match which {
            Which::Still => Self::Static,
            Which::Moving => Self::Moving,
            Which::Both => Self::All,
        }
    }
}

/// The part of a character's tile (`tile_vp`, orthographic along
/// `light_dir`, which points toward the light) whose still casters it draws
/// itself: its own sides, and in depth the character's bounds `lo`..`hi`
/// widened by `reach` (`character_shadows::NEAR_STATIC_REACH`). The rest of
/// the still casters come from the cascades' static depth (the tile's seed).
pub(crate) fn tile_near_planes(
    tile_vp: &[[f32; 4]; 4],
    light_dir: [f32; 3],
    lo: [f32; 3],
    hi: [f32; 3],
    reach: f32,
) -> [[f32; 4]; 6] {
    let mut planes = crate::scene::extract_frustum_planes(tile_vp);
    let (mut near, mut far) = (f32::MIN, f32::MAX);
    for corner in 0..8 {
        let p: [f32; 3] = std::array::from_fn(|a| {
            if corner >> a & 1 == 1 {
                hi[a] + reach
            } else {
                lo[a] - reach
            }
        });
        let t = p[0] * light_dir[0] + p[1] * light_dir[1] + p[2] * light_dir[2];
        near = near.max(t);
        far = far.min(t);
    }
    // (near: toward the light; inside where far <= p . d <= near)
    planes[4] = [-light_dir[0], -light_dir[1], -light_dir[2], near];
    planes[5] = [light_dir[0], light_dir[1], light_dir[2], -far];
    planes
}
