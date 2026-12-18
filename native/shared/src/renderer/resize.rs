//! Making the size-dependent targets again for a new window, output scale or render scale (moved
//! from mod.rs).

use super::*;
use crate::gpu;

impl Renderer {
    /// Rebuild for a window of this size, unconditionally. Records the native
    /// size, then applies `output_scale` on top of it.
    pub fn resize(&mut self, width: u32, height: u32, logical_width: u32, logical_height: u32) {
        let sized = |t: &gpu::Texture, w: u32, h: u32| t.width() == w && t.height() == h;
        if width > 0 && height > 0 {
            self.native_width = width;
            self.native_height = height;
        }
        let s = self.output_scale.clamp(0.25, 1.0);
        let width = (((width as f32) * s).round() as u32).max(1);
        let height = (((height as f32) * s).round() as u32).max(1);
        if width > 0 && height > 0 {
            // A change of the render scale alone (the governor's) keeps the surface and the
            // output-size targets: only the render-resolution ones are made again.
            let same_surface =
                (width, height) == (self.surface_config.width, self.surface_config.height);
            // Cascade fit depends on the projection aspect ratio, so a
            // resize can shift the VPs even with the camera stationary.
            // Force a re-render next frame. (Not when only the render scale changed: the
            // aspect is the surface's, and every cascade, page and far map redrawn cost the
            // frame after a governor step most of its time.)
            if !same_surface {
                self.shadow_map.invalidate();
            }
            // A size/aspect transition also invalidates the coordinate domain
            // of every motion producer. TAA images were already recreated
            // below, but retaining immediate previous positions made the seed
            // frame report false velocity and select a different native
            // reconstruction phase. Treat resize as a temporal camera cut:
            // immediate vertices seed now; retained/skinned owners are pinned
            // when begin_mode_3d consumes this pending cut.
            self.immediate_motion.reset();
            self.temporal_camera_cut_pending = true;
            self.surface_config.width = width;
            self.surface_config.height = height;
            self.logical_width = logical_width.max(1);
            self.logical_height = logical_height.max(1);
            match &self.surface {
                Some(_) if same_surface => {}
                Some(surface) => surface.configure(&self.device, &self.surface_config),
                None if same_surface && self.headless_target.is_some() => {}
                None => {
                    // Recreate the offscreen target at the new size.
                    self.headless_target =
                        Some(self.device.create_texture(&gpu::TextureDescriptor {
                            label: Some("headless_swapchain"),
                            size: gpu::Extent3d {
                                width: self.surface_config.width,
                                height: self.surface_config.height,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: gpu::TextureDimension::D2,
                            format: self.output_format,
                            usage: gpu::TextureUsages::RENDER_ATTACHMENT
                                | gpu::TextureUsages::COPY_SRC
                                | gpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                        }));
                }
            }

            // Split screen: the output-resolution targets below are one
            // view's size (the surface itself stays the window's).
            let (width, height) = self.pipeline_size();

            // Render-resolution RTs (G-buffer + composed), sized to
            // `surface * render_scale`. TAA (or the upscale pass)
            // brings the composed_rt back to full surface; the rest
            // of the post-FX chain (DoF/MB/SSS) and composite stay
            // at full surface.
            let (rw, rh) = self.render_extent();

            // Drop every cache that owns a render-target view before replacing
            // those views. Source/history indices select distinct cache slots.
            self.composite_bind_group_cache = std::array::from_fn(|_| None);
            self.exposure_bind_group_cache = std::array::from_fn(|_| None);
            self.scene_compose_bind_group_cache = std::array::from_fn(|_| None);
            self.volumetric_fog.drop_target_bindings();
            self.skin_scattering.drop_target_bindings();
            self.ssr_temporal_bind_group_cache = [None, None];
            self.taa_bind_group_cache = [None, None];
            self.taa_reactive_bind_group_cache = [None, None];
            self.taa_reactive_bind_group_cache_keys = [None, None];
            self.upscale_bind_group_cache = [None, None, None];
            self.dof_bind_group_cache = std::array::from_fn(|_| None);
            self.motion_blur_bind_group_cache = std::array::from_fn(|_| None);
            self.sss_bind_group_cache = std::array::from_fn(|_| None);
            self.cas_bind_group_cache = std::array::from_fn(|_| None);
            for post_pass in self.post_passes.iter_mut() {
                post_pass.bind_group_cache = [None, None];
            }

            let (dt, dv) = create_depth_texture(&self.device, rw, rh);
            self.depth_texture = dt;
            self.depth_view = dv;
            let (overlay_dt, overlay_dv) = create_depth_texture(&self.device, rw, rh);
            self.overlay_depth_texture = overlay_dt;
            self.overlay_depth_view = overlay_dv;
            let (hdr_t, hdr_v) = create_hdr_rt(&self.device, rw, rh);
            self.hdr_rt_texture = hdr_t;
            self.hdr_rt_view = hdr_v;
            self.skin_scattering.resize(&self.device, rw, rh);
            let (mat_t, mat_v) = create_material_rt(&self.device, rw, rh);
            self.material_rt_texture = mat_t;
            self.material_rt_view = mat_v;
            let (alb_t, alb_v) = create_albedo_rt(&self.device, rw, rh);
            let (cmp_t, cmp_v) = create_composed_rt(&self.device, rw, rh);
            self.composed_rt_texture = cmp_t;
            self.composed_rt_view = cmp_v;
            self.albedo_rt_texture = alb_t;
            self.albedo_rt_view = alb_v;
            // The screen-space stack (bloom, GTAO, HiZ pyramid, SSR, SSGI,
            // probe grid) reads render-resolution inputs (depth/normals/HDR)
            // and is consumed by UV sampling, so it lives at RENDER
            // resolution too. Building it surface-sized (the old behaviour)
            // made GTAO/bloom cost the same at render_scale 0.5 as at 1.0 —
            // ~4 ms/frame of pure waste at 4K output.
            let (bt, bm, bf) = create_bloom_chain(&self.device, rw, rh, BLOOM_MIP_COUNT);
            self.bloom_chain_textures = bt;
            self.bloom_mip_views = bm;
            self.bloom_full_view = bf;
            self.rebuild_bloom_pass_resources();
            let (st, sv) = create_ssao_rt(&self.device, rw, rh);
            self.ssao_rt_texture = st;
            self.ssao_rt_view = sv;
            let (sht, shv) = create_ssao_history_textures(&self.device, rw, rh);
            self.ssao_history_textures = sht;
            self.ssao_history_views = shv;
            self.ssao_history_idx = 0;
            self.ssao_history_frame = 0;
            let (sbt, sbv) = create_ssao_blur_rt(&self.device, rw, rh);
            self.ssao_blur_rt_texture = sbt;
            self.ssao_blur_rt_view = sbv;
            let (hiz_t, hiz_v) = create_linear_depth_hiz_chain(&self.device, rw, rh);
            self.hiz_textures = hiz_t;
            self.hiz_views = hiz_v;
            #[cfg(feature = "models3d")]
            self.invalidate_registered_virtual_hiz(true);
            self.rebuild_platform_upscaler(width, height, rw, rh);
            self.recreate_taa_targets(width, height, rw, rh);
            let (sr_t, sr_v) = create_ssr_rt(&self.device, rw, rh);
            self.ssr_rt_texture = sr_t;
            self.ssr_rt_view = sr_v;
            let (ssr_ht, ssr_hv) = create_ssr_history_textures(&self.device, rw, rh);
            self.ssr_history_textures = ssr_ht;
            self.ssr_history_views = ssr_hv;
            self.ssr_history_idx = 0;
            self.ssr_history_valid = false;
            let (ssgi_t, ssgi_v) = create_ssgi_rt(&self.device, rw, rh);
            self.ssgi_rt_textures = ssgi_t;
            self.ssgi_rt_views = ssgi_v;
            // Ticket 007a: rebuild the probe grid + 3D radiance textures
            // whenever the render size changes. Probe count scales with
            // half-res resolution, so the header buffer is resized too.
            let (pg_w, pg_h) = probe_grid_dims(rw, rh);
            self.probe_grid_w = pg_w;
            self.probe_grid_h = pg_h;
            let (ptr, pvr) = create_probe_trace_tex(&self.device, rw, rh);
            self.probe_trace_tex = ptr;
            self.probe_trace_view = pvr;
            let (pht, phv) = create_probe_history_textures(&self.device, rw, rh);
            self.probe_history_textures = pht;
            self.probe_history_views = phv;
            self.probe_history_idx = 0;
            self.probe_frame_index = 0;
            self.probe_history_valid = false;
            let (_, probe_world_cache_offset, probe_world_cache_bytes, _) =
                probe_storage_buffer_layout(pg_w * pg_h, self.hw_rt_enabled);
            self.probe_header_buffer = self.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("probe_header_buffer"),
                size: probe_world_cache_offset + probe_world_cache_bytes,
                // COPY_SRC is capture/diagnostic-only.
                usage: gpu::BufferUsages::STORAGE
                    | gpu::BufferUsages::COPY_DST
                    | gpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.probe_world_cache_signature = 0;
            // (A target an effect reads is 1x1 while the effect is off: target_demand.rs.)
            let (dof_w, dof_h) = target_demand::demand_size(self.dof_on(), width, height);
            if !sized(&self.dof_rt_texture, dof_w, dof_h) {
                let (dof_t, dof_v) = create_dof_rt(&self.device, dof_w, dof_h);
                self.dof_rt_texture = dof_t;
                self.dof_rt_view = dof_v;
            }
            // velocity is the 3rd MRT of main_hdr — must match the
            // render-resolution RTs above.
            let (vel_t, vel_v) = create_velocity_rt(&self.device, rw, rh);
            self.velocity_rt_texture = vel_t;
            self.velocity_rt_view = vel_v;
            let (mb_w, mb_h) = target_demand::demand_size(self.motion_blur_on(), width, height);
            if !sized(&self.motion_blur_rt_texture, mb_w, mb_h) {
                let (mb_t, mb_v) = create_dof_rt(&self.device, mb_w, mb_h);
                self.motion_blur_rt_texture = mb_t;
                self.motion_blur_rt_view = mb_v;
            }
            let (sss_w, sss_h) = target_demand::demand_size(self.sss_on(), width, height);
            if !sized(&self.sss_rt_texture, sss_w, sss_h) {
                let (sss_t, sss_v) = create_sss_rt(&self.device, sss_w, sss_h);
                self.sss_rt_texture = sss_t;
                self.sss_rt_view = sss_v;
            }
            let (up_t, up_v) = self.create_upscale_rt(width, height);
            self.upscale_rt_texture = up_t;
            self.upscale_rt_view = up_v;
            let (cas_w, cas_h) = target_demand::demand_size(self.cas_on(), width, height);
            if !sized(&self.cas_rt_texture, cas_w, cas_h) {
                let (cas_t, cas_v) = create_dof_rt(&self.device, cas_w, cas_h);
                self.cas_rt_texture = cas_t;
                self.cas_rt_view = cas_v;
            }

            // Invalidate bind-group caches that reference any of the
            // RT views we just recreated.
            self.ssao_bg_cache = [None, None];
            self.ssao_blur_bg_cache = None;
            self.ssr_bg_cache = None;
            self.ssr_layered_bg_cache = None;
            self.scene_iridescence_ssr_resources = None;
            self.iridescence_ssr_active = false;
            self.probe_place_bg_cache = None;
            self.probe_trace_bg_cache = [None, None];
            // V3 — HW + SDF trace BGs reference the prev-frame
            // probe history view too, so invalidate on history
            // resize.
            self.probe_trace_hw_bg_cache = [None, None];
            self.probe_trace_sdf_bg_cache = [None, None];
            self.probe_temporal_bg_cache = [None, None];
            self.probe_resolve_bg_cache = [None, None];
            // PT-1 — the BGs reference hdr_rt/depth views and the
            // accumulation buffers are per-pixel-sized; both die with
            // the old extent. Same for the à-trous scratch + bgs.
            self.pt_bg = [None, None];
            self.pt_accum_buffers = [None, None];
            self.pt_moments_buffers = [None, None];
            self.pt_resv_buffers = [None, None];
            self.pt_accum_count = 0;
            self.pt_atrous_scratch = None;
            self.pt_atrous_scratch2 = None;
            self.pt_atrous_bgs = [
                [None, None, None, None, None, None],
                [None, None, None, None, None, None],
            ];
            if let Some(resources) = self.transmitted_shadow_resources.as_mut() {
                resources.invalidate_resolve_bind_group();
            }
            self.hiz_linearize_bg_cache = None;
            self.occlusion.invalidate_bindings();
            for slot in self.hiz_downsample_bg_cache.iter_mut() {
                *slot = None;
            }

            // EN-017 V2 — keep both LDR ping-pong intermediates in
            // lockstep with the swapchain. Each slot is allocated
            // lazily (A on first add, B on the second), so titles
            // without a post-pass pay zero memory and titles with one
            // pass only pay for slot A.
            if self
                .composite_ldr_rt_a
                .as_ref()
                .is_some_and(|t| !sized(t, width, height))
            {
                let (t, v) = post_pass::create_composite_ldr_rt(
                    &self.device,
                    width,
                    height,
                    self.output_format,
                );
                self.composite_ldr_rt_a = Some(t);
                self.composite_ldr_rt_a_view = Some(v);
            }
            if self
                .composite_ldr_rt_b
                .as_ref()
                .is_some_and(|t| !sized(t, width, height))
            {
                let (t, v) = post_pass::create_composite_ldr_rt(
                    &self.device,
                    width,
                    height,
                    self.output_format,
                );
                self.composite_ldr_rt_b = Some(t);
                self.composite_ldr_rt_b_view = Some(v);
            }
        }
    }
}
