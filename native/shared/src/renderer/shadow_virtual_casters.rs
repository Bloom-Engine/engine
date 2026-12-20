//! The frame's virtual-geometry casters as the shadow passes see them: the
//! sun's cascades and the local lights' cube faces. Each shadow view selects
//! its clusters into the shared selector ahead of its depth pass (a compute
//! pass cannot run inside it) and then draws them there. Without the
//! `models3d` feature there are none.

use crate::gpu;

/// Shadow-view parameter slots: the cascades' static halves take the first,
/// their moving halves the next, the local lights' faces the rest
/// (`VIRTUAL_SHADOW_VIEW_SLOTS` in all).
pub(crate) const FIRST_MOVING_CASCADE_SLOT: u32 = crate::shadows::NUM_CASCADES as u32;
pub(crate) const FIRST_LOCAL_SLOT: u32 = 2 * crate::shadows::NUM_CASCADES as u32;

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
