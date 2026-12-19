//! Opaque user-material recording inside the compiled `hdr_scene` node.

use super::*;
use crate::gpu;

#[cfg(test)]
#[path = "opaque_material_pass_tests.rs"]
mod opaque_material_pass_tests;

impl Renderer {
    /// Fallback for frames whose main HDR pass did not draw them
    /// (`main_pass_draws_opaque_materials`, or a diagnostic skip of that pass):
    /// the same draws in a pass of their own.
    pub(super) fn record_opaque_material_pass(
        &self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
    ) {
        if !self.has_opaque_material_draws() {
            return;
        }
        profiler.begin("material_pass");
        {
            let timestamp_writes = profiler.pass_timestamp_writes("material_pass");
            #[cfg(lean_mrt)]
            let attachments: &[Option<gpu::ColorTarget<'_>>] = &[
                Some(gpu::ColorTarget::new(
                    &self.hdr_rt_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                )),
                None,
                Some(gpu::ColorTarget::new(
                    &self.velocity_rt_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                )),
                None,
            ];
            #[cfg(not(lean_mrt))]
            let attachments: &[Option<gpu::ColorTarget<'_>>] = &[
                Some(gpu::ColorTarget::new(
                    &self.hdr_rt_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                )),
                Some(gpu::ColorTarget::new(
                    &self.material_rt_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                )),
                Some(gpu::ColorTarget::new(
                    &self.velocity_rt_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                )),
                Some(gpu::ColorTarget::new(
                    &self.albedo_rt_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                )),
            ];
            let attachments = super::skin_scattering::main_attachments(
                attachments,
                self.skin_scattering.target(),
                // (bound to match the pipelines' targets; none here writes it and
                // the passes that read it have run)
                gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                gpu::StoreOp::Discard,
            );
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("bloom_material_pass"),
                color: &attachments,
                depth: Some(gpu::DepthTarget::new(
                    &self.depth_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                )),
                timestamps: timestamp_writes,
            });
            self.dispatch_opaque_materials(&mut pass);
        }
        profiler.end("material_pass");
    }

    /// True when game-compiled opaque materials have draws queued this frame.
    pub(super) fn has_opaque_material_draws(&self) -> bool {
        !self.material_system.commands.is_empty() && !self.dbg_skip("material_pass")
    }

    /// Whether the main HDR pass draws the opaque materials: whenever there are any. (The planar
    /// probes used to be drawn after it, so a frame with only materials kept a pass of their own
    /// after the probes while a probe existed; the probes now come first, issue 640.)
    pub(super) fn main_pass_draws_opaque_materials(&self) -> bool {
        self.has_opaque_material_draws()
    }

    /// Draw the queued opaque material commands into an open pass that has
    /// the G-buffer attachments and the world depth buffer bound.
    ///
    /// The main HDR pass calls this before it ends, so custom materials cost
    /// no extra render pass. A second pass over the same targets is free on
    /// an immediate-mode GPU, but a tile-based one reloads and stores all
    /// four targets and depth for it: 10 ms a frame on an A12Z at 2049x1536.
    pub(super) fn dispatch_opaque_materials<'a>(&'a self, pass: &mut gpu::RenderPass<'a>) {
        if let Some(sys) = self.imposters.as_ref() {
            sys.split_draw(
                pass,
                &self.material_system.instance_cull,
                0,
                Some(&self.lighting_bind_group),
            );
        }
        let camera_planes = crate::scene::extract_frustum_planes(&mat4_multiply(
            self.current_proj_matrix_unjittered,
            self.current_view_matrix,
        ));
        // EN-060: the eye the per-view UBO carries (`view.camera_pos`), so the
        // engine's per-tile thinning and the material's per-instance one agree.
        let lod_eye = Some(self.current_camera_pos).filter(|_| !self.dbg_skip("instance_lod"));
        self.material_system
            .dispatch(pass, Some(&camera_planes), lod_eye, |handle, mesh_index| {
                let mesh = self
                    .model_gpu_cache
                    .get(&handle)?
                    .as_ref()?
                    .get(mesh_index)?;
                Some((
                    self.gpu_driven.mesh_draw(&mesh.geometry, mesh.index_count),
                    mesh.local_min,
                    mesh.local_max,
                ))
            });
    }
}
