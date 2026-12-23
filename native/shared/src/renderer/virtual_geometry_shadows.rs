//! Shadows from virtual geometry: the frame's virtual instances cast into the
//! sun's cascades through the same cluster hierarchy as the camera, selected
//! by projected error in shadow-map texels and culled against each cascade.
//!
//! The work stays on the GPU: per cascade whose static depth is redrawn, one
//! selection and one emission are recorded ahead of its depth pass, which
//! then draws the clusters with one indirect call. The selector, emitter and
//! instance table are the camera's own; views run one after another in
//! command order (counters are cleared in the encoder, each view has its own
//! parameter slot), and the shadow pass is recorded before the camera's
//! selection, so the camera's selection, which later passes read, is the last
//! one in the buffers.
//!
//! The same views draw into the character shadow tiles and the virtual
//! shadow pages (`BLOOM_VSM`); see `shadow_virtual_casters.rs`. Shadow views
//! request pages within a budget (docs/virtualized-geometry.md), and refine
//! as far as the resident pages allow (the coarse roots are always
//! resident, so a view never draws a hole).

use super::RendererVirtualGeometry;
use crate::gpu;
use crate::renderer::types::{fnv1a_bytes, FNV_OFFSET};
use crate::virtual_geometry::{
    GpuVirtualShadowRaster, VirtualGeometryView, VirtualShadowCasters, VirtualShadowRasterFilter,
};
use std::collections::HashMap;

/// Shadow-texel error below which a coarser cluster stands in (see
/// `Renderer::set_virtual_geometry_shadow_error`).
const DEFAULT_SHADOW_ERROR_TEXELS: f32 = 1.0;
/// The same for a local light's cube (the device class sets it; see
/// `VirtualGeometryBudget::shadow_cube_error_texels`).
const DEFAULT_CUBE_SHADOW_ERROR_TEXELS: f32 = 2.0;

/// What the game itself chose for virtual-geometry shadows (`None`: what its
/// device class sets). Kept on the renderer, so a choice made before virtual
/// geometry is enabled holds when it is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ShadowChoices {
    /// (cascades, cubes) request pages.
    pub requests: Option<(bool, bool)>,
    /// (cascades, cubes) error in texels.
    pub errors: Option<(f32, f32)>,
}

/// The shadow settings in force: the game's choice where it made one (its
/// knob is pinned), else its device class's (`budget`). Returns (cascades
/// request, cubes request, cascades' error, cubes' error).
pub(crate) fn resolve_shadow_settings(
    budget: &crate::device_class::VirtualGeometryBudget,
    pins: &crate::quality_pins::Pins,
    game: &ShadowChoices,
) -> (bool, bool, f32, f32) {
    use crate::quality_pins::Knob;
    let (cascades, cubes) = game
        .requests
        .filter(|_| pins.is_pinned(Knob::VirtualGeometryShadowRequests))
        .unwrap_or((budget.shadow_cascade_requests, false));
    let (sun, cube) = game
        .errors
        .filter(|_| pins.is_pinned(Knob::VirtualGeometryShadowError))
        .unwrap_or((DEFAULT_SHADOW_ERROR_TEXELS, budget.shadow_cube_error_texels));
    (cascades, cubes, sun, cube)
}

type Bounds = ([f32; 3], [f32; 3]);

pub(crate) struct VirtualShadowState {
    raster: Option<GpuVirtualShadowRaster>,
    raster_failed: bool,
    enabled: bool,
    /// The sun's cascades' error, in shadow texels.
    error_texels: f32,
    /// The local lights' cubes' error, in cube texels.
    cube_error_texels: f32,
    /// Object-space bounds of (mesh, source mesh filter), from the archive.
    local_bounds: HashMap<(u32, u32), Option<Bounds>>,
    /// World bounds of each instance of this frame's submission that casts.
    world_bounds: Vec<Option<Bounds>>,
    active: bool,
    last_failure: Option<String>,
    /// Shadow views that request the pages they want and protect those they
    /// draw (`Renderer::set_virtual_geometry_shadow_requests`).
    request_cascades: bool,
    request_cubes: bool,
    /// Views drawn into the character shadow tiles and the virtual shadow
    /// pages since the renderer started (`Renderer::virtual_geometry_shadow_views`).
    views_drawn: [u64; 2],
    /// How the virtual shadow pages select their clusters (a measurement
    /// switch, `Renderer::set_virtual_shadow_page_selection`).
    page_selection: PageSelection,
}

/// How the virtual shadow pages select their clusters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PageSelection {
    /// The pages of a level (and a point light's faces) share a selection.
    #[default]
    Shared,
    /// A selection a page, as before the pages shared them.
    PerPage,
    /// No clusters in the pages at all (their cost left out).
    Off,
}

impl Default for VirtualShadowState {
    fn default() -> Self {
        Self {
            raster: None,
            raster_failed: false,
            enabled: true,
            error_texels: DEFAULT_SHADOW_ERROR_TEXELS,
            cube_error_texels: DEFAULT_CUBE_SHADOW_ERROR_TEXELS,
            local_bounds: HashMap::new(),
            world_bounds: Vec::new(),
            active: false,
            last_failure: None,
            request_cascades: true,
            request_cubes: false,
            views_drawn: [0; 2],
            page_selection: PageSelection::Shared,
        }
    }
}

fn transform_bounds(model: &[[f32; 4]; 4], (min, max): Bounds) -> Bounds {
    let mut out_min = [model[3][0], model[3][1], model[3][2]];
    let mut out_max = out_min;
    for axis in 0..3 {
        for column in 0..3 {
            let a = model[column][axis] * min[column];
            let b = model[column][axis] * max[column];
            out_min[axis] += a.min(b);
            out_max[axis] += a.max(b);
        }
    }
    (out_min, out_max)
}

/// Object-space bounds of `instance`'s mesh (its source mesh's clusters
/// only, for a source-filtered instance), cached per (mesh, filter).
fn local_bounds_of(
    cache: &mut HashMap<(u32, u32), Option<Bounds>>,
    pool: &crate::virtual_geometry::GpuVirtualGeometryPool,
    instance: &crate::virtual_geometry::GpuVirtualInstance,
) -> Option<Bounds> {
    let mesh = instance.mesh_id();
    let filter = instance.source_mesh_index().unwrap_or(u32::MAX);
    *cache.entry((mesh.raw(), filter)).or_insert_with(|| {
        let asset = pool.asset(mesh).ok()?;
        let mut bounds: Option<Bounds> = None;
        for cluster in &asset.archive().clusters {
            if filter != u32::MAX && cluster.mesh_index != filter {
                continue;
            }
            let (min, max) = bounds.get_or_insert((cluster.aabb_min, cluster.aabb_max));
            for axis in 0..3 {
                min[axis] = min[axis].min(cluster.aabb_min[axis]);
                max[axis] = max[axis].max(cluster.aabb_max[axis]);
            }
        }
        bounds
    })
}

impl RendererVirtualGeometry {
    /// World bounds of this frame's virtual instances as shadow receivers:
    /// the virtual shadow pages mark the pages they cover, as they do for
    /// ordinary receivers (`BLOOM_VSM`). A virtual model's stand-in node is
    /// no receiver; its instance is. Casting instances that move this frame
    /// are left out, as moving ordinary casters are.
    pub(crate) fn shadow_receiver_bounds(&mut self) -> Vec<Bounds> {
        let Some(submission) = self.submission.as_ref() else {
            return Vec::new();
        };
        let cache = &mut self.shadows.local_bounds;
        submission
            .instances
            .iter()
            .filter(|instance| !(instance.casts_shadow() && instance.shadow_moving()))
            .filter_map(|instance| {
                local_bounds_of(cache, &self.pool, instance)
                    .map(|local| transform_bounds(&instance.model(), local))
            })
            .collect()
    }

    /// Ready this frame's shadow casting: true when the submitted instances
    /// will cast into the cascades (enabled, something casts, and the depth
    /// raster exists on this device). Called once per shadow pass.
    pub(crate) fn begin_shadow_frame(
        &mut self,
        device: &gpu::Device,
        depth_format: gpu::TextureFormat,
    ) -> bool {
        let shadows = &mut self.shadows;
        shadows.active = false;
        shadows.world_bounds.clear();
        let Some(submission) = self.submission.as_mut() else {
            return false;
        };
        // An instance whose transform changed since last frame moves: shadow
        // maps draw it over their cached static depth every frame instead of
        // redrawing that cache (and it holds still again, and goes into the
        // cache, the first frame it does not move).
        for instance in &mut submission.instances {
            *instance = instance.with_shadow_moving(instance.model() != instance.previous_model());
        }
        if !shadows.enabled || !submission.instances.iter().any(|i| i.casts_shadow()) {
            return false;
        }
        if shadows.raster.is_none() && !shadows.raster_failed {
            match GpuVirtualShadowRaster::new(
                device,
                &self.pool,
                &self.selector,
                &self.emitter,
                depth_format,
            ) {
                Ok(raster) => shadows.raster = Some(raster),
                Err(error) => {
                    log::warn!("bloom: virtual geometry casts no shadow on this device: {error}");
                    shadows.raster_failed = true;
                }
            }
        }
        if shadows.raster.is_none() {
            return false;
        }
        for instance in &submission.instances {
            if !instance.casts_shadow() {
                shadows.world_bounds.push(None);
                continue;
            }
            let local = local_bounds_of(&mut shadows.local_bounds, &self.pool, instance);
            // No bounds (an archive gone since): it cannot be ruled out of any cascade.
            shadows
                .world_bounds
                .push(Some(local.map_or(([1.0; 3], [-1.0; 3]), |b| {
                    transform_bounds(&instance.model(), b)
                })));
        }
        shadows.active = true;
        true
    }

    /// The union of this frame's casting instances' world bounds, if any
    /// has bounds.
    pub(crate) fn shadow_bounds(&self) -> Option<Bounds> {
        let mut union: Option<Bounds> = None;
        for &(min, max) in self.shadows.world_bounds.iter().flatten() {
            if min[0] > max[0] {
                continue;
            }
            let (umin, umax) = union.get_or_insert((min, max));
            for axis in 0..3 {
                umin[axis] = umin[axis].min(min[axis]);
                umax[axis] = umax[axis].max(max[axis]);
            }
        }
        union
    }

    /// Whether a casting instance that moves this frame reaches `planes`.
    pub(crate) fn shadow_moving(&self, planes: &[[f32; 4]; 6]) -> bool {
        let Some(submission) = self.submission.as_ref().filter(|_| self.shadows.active) else {
            return false;
        };
        submission
            .instances
            .iter()
            .zip(&self.shadows.world_bounds)
            .any(|(instance, bounds)| {
                instance.shadow_moving()
                    && bounds.is_some_and(|(min, max)| {
                        min[0] > max[0] || !crate::scene::aabb_outside_frustum(planes, min, max)
                    })
            })
    }

    /// Content of a shadow view for its static cache: the casting instances
    /// that hold still and whose bounds reach `planes`, with their
    /// transforms, and the pool's upload count (newly resident pages let the
    /// view refine). Returns the signature and how many instances reach the
    /// view.
    pub(crate) fn shadow_signature(&self, planes: &[[f32; 4]; 6]) -> (u64, usize) {
        let Some(submission) = self.submission.as_ref().filter(|_| self.shadows.active) else {
            return (FNV_OFFSET, 0);
        };
        let mut hash = FNV_OFFSET;
        let mut count = 0;
        for (instance, bounds) in submission.instances.iter().zip(&self.shadows.world_bounds) {
            let Some((min, max)) = *bounds else { continue };
            if instance.shadow_moving() {
                continue;
            }
            if min[0] <= max[0] && crate::scene::aabb_outside_frustum(planes, min, max) {
                continue;
            }
            count += 1;
            hash = fnv1a_bytes(hash, &instance.mesh_id().raw().to_le_bytes());
            let filter = instance.source_mesh_index().unwrap_or(u32::MAX);
            hash = fnv1a_bytes(hash, &filter.to_le_bytes());
            hash = fnv1a_bytes(hash, bytemuck::bytes_of(&instance.model()));
        }
        if count != 0 {
            hash = fnv1a_bytes(hash, &self.pool.telemetry().uploads.to_le_bytes());
        }
        (hash, count)
    }

    /// Record shadow view `slot`'s selection and emission. Call it before
    /// the depth pass that draws the view with [`Self::draw_shadow_view`],
    /// and after the previous view's draw has been recorded.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_shadow_view(
        &mut self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        view_projection: [[f32; 4]; 4],
        eye: [f32; 3],
        resolution: u32,
        slot: u32,
        casters: VirtualShadowCasters,
        profiler: &mut crate::profiler::Profiler,
    ) -> bool {
        let view = VirtualGeometryView::for_shadow_map(
            view_projection,
            eye,
            resolution,
            self.shadows.error_texels,
        );
        let request = self.shadows.request_cascades;
        self.record_shadow_selection(queue, encoder, view, slot, casters, request, profiler)
    }

    /// [`Self::record_shadow_view`] for any view: its own culling planes,
    /// error and page requests (`request`). The view's projection is what
    /// the raster draws with.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_shadow_selection(
        &mut self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        view: VirtualGeometryView,
        slot: u32,
        casters: VirtualShadowCasters,
        request: bool,
        profiler: &mut crate::profiler::Profiler,
    ) -> bool {
        let (Some(submission), Some(raster)) = (
            self.submission.as_ref().filter(|_| self.shadows.active),
            self.shadows.raster.as_ref(),
        ) else {
            return false;
        };
        let view_projection = view.view_projection;
        let result = self
            .selector
            .record_shadow_view(
                queue,
                encoder,
                &self.pool,
                &submission.instances,
                view,
                slot,
                casters,
                request,
                Some(&mut *profiler),
            )
            .map_err(|error| error.to_string())
            .and_then(|_| {
                self.emitter
                    .record_labeled(
                        queue,
                        encoder,
                        &self.selector,
                        profiler,
                        "virtual_geometry_shadow_emission",
                    )
                    .map_err(|error| error.to_string())
            })
            .and_then(|()| {
                raster
                    .prepare_view(queue, slot, view_projection)
                    .map_err(|error| error.to_string())
            });
        self.shadow_result(result)
    }

    /// One selection and emission for a light's whole cube, its parameters
    /// in shadow-view slot `slot`. Each face then needs only
    /// [`Self::prepare_shadow_face`] and [`Self::draw_shadow_view`] while
    /// no other view has been selected since.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_shadow_cube(
        &mut self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        view: VirtualGeometryView,
        slot: u32,
        casters: VirtualShadowCasters,
        profiler: &mut crate::profiler::Profiler,
    ) -> bool {
        let Some(submission) = self.submission.as_ref().filter(|_| self.shadows.active) else {
            return false;
        };
        if self.shadows.raster.is_none() {
            return false;
        }
        let result = self
            .selector
            .record_shadow_cube(
                queue,
                encoder,
                &self.pool,
                &submission.instances,
                view,
                slot,
                casters,
                self.shadows.request_cubes,
                Some(&mut *profiler),
            )
            .map_err(|error| error.to_string())
            .and_then(|_| {
                self.emitter
                    .record_labeled(
                        queue,
                        encoder,
                        &self.selector,
                        profiler,
                        "virtual_geometry_shadow_emission",
                    )
                    .map_err(|error| error.to_string())
            });
        self.shadow_result(result)
    }

    /// One selection and emission for several pages of one map (a view
    /// from `VirtualGeometryView::for_shadow_pages`), its parameters in
    /// shadow-view slot `slot`. Each page then needs only
    /// [`Self::prepare_shadow_filtered`] and [`Self::draw_shadow_view`]
    /// while no other view has been selected since.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_shadow_pages(
        &mut self,
        queue: &gpu::Queue,
        encoder: &mut gpu::CommandEncoder,
        view: VirtualGeometryView,
        slot: u32,
        casters: VirtualShadowCasters,
        request: bool,
        profiler: &mut crate::profiler::Profiler,
    ) -> bool {
        let Some(submission) = self.submission.as_ref().filter(|_| self.shadows.active) else {
            return false;
        };
        if self.shadows.raster.is_none() {
            return false;
        }
        let result = self
            .selector
            .record_shadow_pages(
                queue,
                encoder,
                &self.pool,
                &submission.instances,
                view,
                slot,
                casters,
                request,
                Some(&mut *profiler),
            )
            .map_err(|error| error.to_string())
            .and_then(|_| {
                self.emitter
                    .record_labeled(
                        queue,
                        encoder,
                        &self.selector,
                        profiler,
                        "virtual_geometry_shadow_page_emission",
                    )
                    .map_err(|error| error.to_string())
            });
        self.shadow_result(result)
    }

    /// Set raster slot `slot` to draw part of the selection last made: a
    /// face of a cube, a page of a page grid, the instances holding still
    /// or the movers.
    pub(crate) fn prepare_shadow_filtered(
        &mut self,
        queue: &gpu::Queue,
        slot: u32,
        view_projection: [[f32; 4]; 4],
        filter: VirtualShadowRasterFilter,
    ) -> bool {
        let Some(raster) = self.shadows.raster.as_ref() else {
            return false;
        };
        let result = raster
            .prepare_view_filtered(queue, slot, view_projection, filter)
            .map_err(|error| error.to_string());
        self.shadow_result(result)
    }

    /// Set raster slot `slot` to face `face` of the cube last selected.
    pub(crate) fn prepare_shadow_face(
        &mut self,
        queue: &gpu::Queue,
        slot: u32,
        view_projection: [[f32; 4]; 4],
        face: u32,
    ) -> bool {
        let Some(raster) = self.shadows.raster.as_ref() else {
            return false;
        };
        let result = raster
            .prepare_view_of_face(queue, slot, view_projection, Some(face))
            .map_err(|error| error.to_string());
        self.shadow_result(result)
    }

    fn shadow_result(&mut self, result: Result<(), String>) -> bool {
        match result {
            Ok(()) => true,
            Err(message) => {
                if self.shadows.last_failure.as_deref() != Some(message.as_str()) {
                    log::error!("bloom: virtual-geometry shadow view suppressed: {message}");
                    self.shadows.last_failure = Some(message);
                }
                false
            }
        }
    }

    /// Draw the clusters [`Self::record_shadow_view`] selected for `slot`.
    pub(crate) fn draw_shadow_view<'a>(&'a self, pass: &mut gpu::RenderPass<'a>, slot: u32) {
        let Some(raster) = self.shadows.raster.as_ref() else {
            return;
        };
        if let Err(error) = raster.draw(pass, &self.emitter, slot) {
            log::error!("bloom: virtual-geometry shadow draw suppressed: {error}");
        }
    }

    pub(crate) fn set_shadows(&mut self, enabled: bool) {
        self.shadows.enabled = enabled;
    }

    pub(crate) fn apply_shadow_settings(
        &mut self,
        (cascades, cubes, sun, cube): (bool, bool, f32, f32),
    ) {
        self.shadows.request_cascades = cascades;
        self.shadows.request_cubes = cubes;
        if sun.is_finite() && sun >= 0.0 {
            self.shadows.error_texels = sun;
        }
        if cube.is_finite() && cube >= 0.0 {
            self.shadows.cube_error_texels = cube;
        }
    }

    pub(crate) fn cube_shadow_error_texels(&self) -> f32 {
        self.shadows.cube_error_texels
    }

    /// The sun's cascades' error in texels (the character tiles and the
    /// directional shadow pages take it too).
    pub(crate) fn shadow_error_texels(&self) -> f32 {
        self.shadows.error_texels
    }

    /// Whether (sun views, local lights' views) request pages.
    pub(crate) fn shadow_requests(&self) -> (bool, bool) {
        (self.shadows.request_cascades, self.shadows.request_cubes)
    }

    /// World bounds of this frame's casting instances that move: the
    /// virtual shadow pages redraw the pages they touch every frame, as
    /// those of other moving casters.
    pub(crate) fn shadow_moving_bounds(&self) -> Vec<Bounds> {
        let Some(submission) = self.submission.as_ref().filter(|_| self.shadows.active) else {
            return Vec::new();
        };
        submission
            .instances
            .iter()
            .zip(&self.shadows.world_bounds)
            .filter(|(instance, _)| instance.shadow_moving())
            .filter_map(|(_, bounds)| *bounds)
            .collect()
    }

    /// Count a view drawn into a character tile (`page` false) or a virtual
    /// shadow page.
    pub(crate) fn count_extra_view(&mut self, page: bool) {
        self.shadows.views_drawn[usize::from(page)] += 1;
    }

    pub(crate) fn page_selection(&self) -> PageSelection {
        self.shadows.page_selection
    }

    pub(crate) fn shadows_active(&self) -> bool {
        self.shadows.active
    }
}

impl super::Renderer {
    /// Virtual-geometry shadow views drawn so far into the character shadow
    /// tiles and into the virtual shadow pages (`BLOOM_VSM`), in that order.
    pub fn virtual_geometry_shadow_views(&self) -> [u64; 2] {
        self.virtual_geometry
            .as_ref()
            .map_or([0; 2], |state| state.shadows.views_drawn)
    }

    /// How the virtual shadow pages select their clusters, for measuring
    /// them: 0 (the default) the pages of a level share a selection, 1 a
    /// selection a page (as before they shared), 2 no clusters in the pages
    /// (their shadows go missing). False while virtual geometry is not
    /// enabled or `mode` is none of these.
    #[doc(hidden)]
    pub fn set_virtual_shadow_page_selection(&mut self, mode: u8) -> bool {
        let selection = match mode {
            0 => PageSelection::Shared,
            1 => PageSelection::PerPage,
            2 => PageSelection::Off,
            _ => return false,
        };
        let Some(state) = self.virtual_geometry.as_mut() else {
            return false;
        };
        state.shadows.page_selection = selection;
        true
    }

    /// Whether virtual geometry casts its own shadows (default on). Off, the
    /// stand-in mesh of each scene node casts into the sun's cascades as
    /// before. Returns false while virtual geometry is not enabled.
    pub fn set_virtual_geometry_shadows(&mut self, enabled: bool) -> bool {
        let Some(state) = self.virtual_geometry.as_mut() else {
            return false;
        };
        state.set_shadows(enabled);
        self.shadow_map.dirty = true;
        true
    }

    /// Whether shadow views ask for the pages they want (and protect the
    /// pages they draw from eviction), so they can refine past what the
    /// camera has loaded: the sun's cascades and the local lights' cubes.
    /// The device class decides unless the game calls this (the setting is
    /// then pinned, for the rest of the process): cascades on desktop and
    /// high, off on mid and low; cubes off everywhere (on the 10M stress
    /// scene a lamp moving every frame whose cube requested filled the page
    /// pool and cost 18 ms a frame at a 1-texel error). Shadow requests come
    /// out of a fixed share of each frame's feedback, ahead of the camera's.
    /// Holds from now, or from when virtual geometry is enabled; true when
    /// it is enabled already.
    pub fn set_virtual_geometry_shadow_requests(&mut self, cascades: bool, cubes: bool) -> bool {
        crate::quality_pins::pin(crate::quality_pins::Knob::VirtualGeometryShadowRequests);
        self.virtual_models.shadow_choices.requests = Some((cascades, cubes));
        self.apply_virtual_shadow_settings()
    }

    /// The error, in shadow-map texels, at which a shadow view takes a
    /// coarser cluster, the same for the sun's cascades and the local
    /// lights' cubes. See [`Self::set_virtual_geometry_shadow_errors`].
    pub fn set_virtual_geometry_shadow_error(&mut self, texels: f32) -> bool {
        self.set_virtual_geometry_shadow_errors(texels, texels)
    }

    /// The error, in texels, at which the sun's cascades and the local
    /// lights' cubes take coarser clusters. The device class decides unless
    /// the game calls this (then pinned): 1 for the cascades and 2 for the
    /// cubes on every class. Holds from now, or from when virtual geometry
    /// is enabled; true when it is enabled already.
    pub fn set_virtual_geometry_shadow_errors(&mut self, cascades: f32, cubes: f32) -> bool {
        crate::quality_pins::pin(crate::quality_pins::Knob::VirtualGeometryShadowError);
        self.virtual_models.shadow_choices.errors = Some((cascades, cubes));
        self.apply_virtual_shadow_settings()
    }

    /// Put the shadow settings in force (the game's choices over its
    /// class's) on the enabled virtual geometry; false when it is not.
    pub(crate) fn apply_virtual_shadow_settings(&mut self) -> bool {
        let settings = resolve_shadow_settings(
            &crate::device_class::decided_virtual_geometry_budget(),
            crate::quality_pins::pins(),
            &self.virtual_models.shadow_choices,
        );
        let Some(state) = self.virtual_geometry.as_mut() else {
            return false;
        };
        state.apply_shadow_settings(settings);
        self.shadow_map.dirty = true;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_class::{virtual_geometry_budget, DeviceClass};
    use crate::quality_pins::{Knob, Pins};

    #[test]
    fn each_class_sets_its_shadow_requests_and_errors() {
        let unset = ShadowChoices::default();
        let pins = Pins::new();
        for (class, cascades) in [
            (DeviceClass::Desktop, true),
            (DeviceClass::MobileHigh, true),
            (DeviceClass::MobileMid, false),
            (DeviceClass::MobileLow, false),
        ] {
            assert_eq!(
                resolve_shadow_settings(&virtual_geometry_budget(class), &pins, &unset),
                (cascades, false, 1.0, 2.0),
                "{class:?}"
            );
        }
    }

    #[test]
    fn a_game_set_shadow_choice_wins_over_the_class_and_only_that_one() {
        let low = virtual_geometry_budget(DeviceClass::MobileLow);
        let desktop = virtual_geometry_budget(DeviceClass::Desktop);
        let game = ShadowChoices {
            requests: Some((true, true)),
            errors: Some((0.5, 0.5)),
        };
        // Chosen but not pinned (not through the setter): the class's.
        assert_eq!(
            resolve_shadow_settings(&low, &Pins::new(), &game),
            (false, false, 1.0, 2.0)
        );
        // The requests pinned: the game's requests, the class's errors.
        let pins = Pins::new();
        pins.pin(Knob::VirtualGeometryShadowRequests);
        assert_eq!(
            resolve_shadow_settings(&low, &pins, &game),
            (true, true, 1.0, 2.0)
        );
        // Both pinned: the game's everywhere, whatever the class.
        pins.pin(Knob::VirtualGeometryShadowError);
        for budget in [low, desktop] {
            assert_eq!(
                resolve_shadow_settings(&budget, &pins, &game),
                (true, true, 0.5, 0.5)
            );
        }
        // A game that turns requests off on desktop keeps them off.
        let off = ShadowChoices {
            requests: Some((false, false)),
            errors: None,
        };
        let pins = Pins::new();
        pins.pin(Knob::VirtualGeometryShadowRequests);
        assert_eq!(
            resolve_shadow_settings(&desktop, &pins, &off),
            (false, false, 1.0, 2.0)
        );
    }
}
