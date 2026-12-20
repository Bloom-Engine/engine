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
//! Shadow views do not request pages: the camera's feedback decides
//! residency, and a shadow view refines as far as the resident pages allow
//! (the coarse roots are always resident, so it never draws a hole).

use super::RendererVirtualGeometry;
use crate::gpu;
use crate::renderer::types::{fnv1a_bytes, FNV_OFFSET};
use crate::virtual_geometry::{GpuVirtualShadowRaster, VirtualGeometryView, VirtualShadowCasters};
use std::collections::HashMap;

/// Shadow-texel error below which a coarser cluster stands in (see
/// `Renderer::set_virtual_geometry_shadow_error`).
const DEFAULT_SHADOW_ERROR_TEXELS: f32 = 1.0;

type Bounds = ([f32; 3], [f32; 3]);

pub(crate) struct VirtualShadowState {
    raster: Option<GpuVirtualShadowRaster>,
    raster_failed: bool,
    enabled: bool,
    error_texels: f32,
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
}

impl Default for VirtualShadowState {
    fn default() -> Self {
        Self {
            raster: None,
            raster_failed: false,
            enabled: true,
            error_texels: DEFAULT_SHADOW_ERROR_TEXELS,
            local_bounds: HashMap::new(),
            world_bounds: Vec::new(),
            active: false,
            last_failure: None,
            request_cascades: true,
            request_cubes: false,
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

impl RendererVirtualGeometry {
    /// Ready this frame's shadow casting: true when the submitted instances
    /// will cast into the cascades (enabled, something casts, and the depth
    /// raster exists on this device). Called once per shadow pass.
    pub(crate) fn begin_shadow_frame(
        &mut self,
        device: &gpu::Device,
        depth_format: gpu::TextureFormat,
        allowed: bool,
    ) -> bool {
        let shadows = &mut self.shadows;
        shadows.active = false;
        shadows.world_bounds.clear();
        if !allowed {
            return false;
        }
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
            let mesh = instance.mesh_id();
            let filter = instance.source_mesh_index().unwrap_or(u32::MAX);
            let local = *shadows
                .local_bounds
                .entry((mesh.raw(), filter))
                .or_insert_with(|| {
                    let asset = self.pool.asset(mesh).ok()?;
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
                });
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
        let (Some(submission), Some(raster)) = (
            self.submission.as_ref().filter(|_| self.shadows.active),
            self.shadows.raster.as_ref(),
        ) else {
            return false;
        };
        let view = VirtualGeometryView::for_shadow_map(
            view_projection,
            eye,
            resolution,
            self.shadows.error_texels,
        );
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
                self.shadows.request_cascades,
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

    pub(crate) fn set_shadow_error_texels(&mut self, texels: f32) {
        if texels.is_finite() && texels >= 0.0 {
            self.shadows.error_texels = texels;
        }
    }

    pub(crate) fn shadow_error_texels(&self) -> f32 {
        self.shadows.error_texels
    }

    pub(crate) fn shadows_active(&self) -> bool {
        self.shadows.active
    }
}

impl super::Renderer {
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
    /// camera has loaded: the sun's cascades (default on) and the local
    /// lights' cubes (default off: on the 10M stress scene a lamp moving
    /// every frame with requests on filled the page pool and cost 18 ms a
    /// frame at a 1-texel error, 6 ms at 4, 2 ms at 8). Their requests come
    /// out of a fixed share of each frame's feedback, ahead of the camera's.
    /// Returns false while virtual geometry is not enabled.
    pub fn set_virtual_geometry_shadow_requests(&mut self, cascades: bool, cubes: bool) -> bool {
        let Some(state) = self.virtual_geometry.as_mut() else {
            return false;
        };
        state.shadows.request_cascades = cascades;
        state.shadows.request_cubes = cubes;
        true
    }

    /// The error, in shadow-map texels, at which a shadow view takes a
    /// coarser cluster (default 1). Returns false while virtual geometry is
    /// not enabled.
    pub fn set_virtual_geometry_shadow_error(&mut self, texels: f32) -> bool {
        let Some(state) = self.virtual_geometry.as_mut() else {
            return false;
        };
        state.set_shadow_error_texels(texels);
        self.shadow_map.dirty = true;
        true
    }
}
