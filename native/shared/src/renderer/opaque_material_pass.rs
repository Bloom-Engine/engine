//! Opaque user-material recording inside the compiled `hdr_scene` node.

use super::*;
use crate::gpu;

impl Renderer {
    /// Fallback for frames whose main HDR pass did not run (diagnostic skip):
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
            let attachments: &[Option<gpu::RenderPassColorAttachment<'_>>] = &[
                Some(gpu::RenderPassColorAttachment {
                    view: &self.hdr_rt_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Load,
                        store: gpu::StoreOp::Store,
                    },
                }),
                None,
                Some(gpu::RenderPassColorAttachment {
                    view: &self.velocity_rt_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Load,
                        store: gpu::StoreOp::Store,
                    },
                }),
                None,
            ];
            #[cfg(not(lean_mrt))]
            let attachments: &[Option<gpu::RenderPassColorAttachment<'_>>] = &[
                Some(gpu::RenderPassColorAttachment {
                    view: &self.hdr_rt_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Load,
                        store: gpu::StoreOp::Store,
                    },
                }),
                Some(gpu::RenderPassColorAttachment {
                    view: &self.material_rt_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Load,
                        store: gpu::StoreOp::Store,
                    },
                }),
                Some(gpu::RenderPassColorAttachment {
                    view: &self.velocity_rt_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Load,
                        store: gpu::StoreOp::Store,
                    },
                }),
                Some(gpu::RenderPassColorAttachment {
                    view: &self.albedo_rt_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Load,
                        store: gpu::StoreOp::Store,
                    },
                }),
            ];
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("bloom_material_pass"),
                color_attachments: attachments,
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Load,
                        store: gpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.dispatch_opaque_materials(&mut pass);
        }
        profiler.end("material_pass");
    }

    /// True when game-compiled opaque materials have draws queued this frame.
    pub(super) fn has_opaque_material_draws(&self) -> bool {
        !self.material_system.commands.is_empty() && !self.dbg_skip("material_pass")
    }

    /// Draw the queued opaque material commands into an open pass that has
    /// the G-buffer attachments and the world depth buffer bound.
    ///
    /// The main HDR pass calls this before it ends, so custom materials cost
    /// no extra render pass. A second pass over the same targets is free on
    /// an immediate-mode GPU, but a tile-based one reloads and stores all
    /// four targets and depth for it: 10 ms a frame on an A12Z at 2049x1536.
    pub(super) fn dispatch_opaque_materials<'a>(&'a self, pass: &mut gpu::RenderPass<'a>) {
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
