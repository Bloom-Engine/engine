//! Targets made only while their effect is on (TV memory plan, A1, A2 and A5).
//!
//! Depth of field, motion blur, subsurface scattering, contrast-adaptive sharpening and TAA's colour
//! and depth history are each a surface-sized RGBA16F (TAA: two of each) that nothing reads while the
//! effect is off. Off, each is 1x1; the frame the effect is on, `ensure_postfx_targets` makes it at
//! its size before the chain reads it, so a picture with the effect on is the one it always was.
//! About 320 MB at 3200x1800 with all of them off.
//!
//! The screen-space effects (`ensure_screen_targets`, before the frame's passes): SSAO's targets,
//! SSR's and SSGI's with its probes. Off, the compose and composite still sample a stand-in, by
//! texture coordinate, which a 1x1 serves as well: SSAO's blur target is cleared white every frame
//! it is off (no occlusion), SSR's target transparent, and SSGI's is weighted 0.

use super::*;

/// The size a target that is only read while `on` should have.
pub(super) fn demand_size(on: bool, width: u32, height: u32) -> (u32, u32) {
    if on {
        (width, height)
    } else {
        (1, 1)
    }
}

impl Renderer {
    pub(super) fn dof_on(&self) -> bool {
        self.dof_enabled && self.dof_aperture > 0.0
    }

    pub(super) fn motion_blur_on(&self) -> bool {
        self.motion_blur_enabled && self.motion_blur_strength > 0.0
    }

    pub(super) fn sss_on(&self) -> bool {
        self.sss_enabled && self.sss_strength > 0.0
    }

    pub(super) fn cas_on(&self) -> bool {
        self.cas_strength > 0.0
    }

    /// TAA's targets' size: 1x1 while TAA is off or the platform upscaler stands in for it, the
    /// surface's when TAA also upscales, else the render resolution.
    pub(super) fn taa_target_size(&self, width: u32, height: u32, rw: u32, rh: u32) -> (u32, u32) {
        if !self.taa_enabled || self.platform_upscale.is_active() {
            (1, 1)
        } else if self.taa_upscales() {
            (width, height)
        } else {
            (rw, rh)
        }
    }

    /// Once a frame, before the post-effect chain: each target the size its effect wants now
    /// (`demand_size`). A target made again drops the bind groups that may show it.
    pub(super) fn ensure_postfx_targets(&mut self) {
        let (width, height) = self.pipeline_size();
        let (rw, rh) = self.render_extent();
        let sized = |t: &gpu::Texture, (w, h): (u32, u32)| t.width() == w && t.height() == h;
        let mut remade = false;
        self.ensure_bokeh_targets(width, height);
        let want = demand_size(self.dof_on(), width, height);
        if !sized(&self.dof_rt_texture, want) {
            (self.dof_rt_texture, self.dof_rt_view) = create_dof_rt(&self.device, want.0, want.1);
            remade = true;
        }
        let want = demand_size(self.motion_blur_on(), width, height);
        if !sized(&self.motion_blur_rt_texture, want) {
            (self.motion_blur_rt_texture, self.motion_blur_rt_view) =
                create_dof_rt(&self.device, want.0, want.1);
            remade = true;
        }
        let want = demand_size(self.sss_on(), width, height);
        if !sized(&self.sss_rt_texture, want) {
            (self.sss_rt_texture, self.sss_rt_view) = create_sss_rt(&self.device, want.0, want.1);
            remade = true;
        }
        let want = demand_size(self.cas_on(), width, height);
        if !sized(&self.cas_rt_texture, want) {
            (self.cas_rt_texture, self.cas_rt_view) = create_dof_rt(&self.device, want.0, want.1);
            remade = true;
        }
        let want = self.taa_target_size(width, height, rw, rh);
        if !sized(&self.taa_textures[0], want) {
            (self.taa_textures, self.taa_views) = create_taa_textures(&self.device, want.0, want.1);
            (
                self.taa_depth_history_textures,
                self.taa_depth_history_views,
            ) = create_taa_depth_history_textures(&self.device, want.0, want.1);
            // New history: not blended from. (The jitter sequence goes on: this frame's
            // projection already used it.)
            self.taa_history_valid = false;
            self.taa_history_written = false;
            remade = true;
        }
        if remade {
            self.drop_postfx_bind_groups();
        }
    }

    /// Once a frame, before its passes: SSAO's, SSR's and SSGI's targets the size their effect wants
    /// now (render resolution, or 1x1 while it is off). A target made again starts its history again
    /// and drops the bind groups that may show it.
    pub(super) fn ensure_screen_targets(&mut self) {
        let (rw, rh) = self.render_extent();
        let full = |t: &gpu::Texture| t.width() > 1 || t.height() > 1;
        if self.contact_occlusion.ensure_targets(&self.device, rw, rh) {
            self.scene_compose_bind_group_cache = std::array::from_fn(|_| None);
        }
        let mut remade = false;
        if full(&self.ssao_blur_rt_texture) != self.ssao_enabled {
            self.make_ssao_targets(demand_size(self.ssao_enabled, rw, rh));
            remade = true;
        }
        if full(&self.ssr_rt_texture) != self.ssr_enabled {
            self.make_ssr_targets(demand_size(self.ssr_enabled, rw, rh));
            remade = true;
        }
        if full(&self.ssgi_rt_textures[0]) != self.ssgi_enabled {
            self.make_ssgi_targets(demand_size(self.ssgi_enabled, rw, rh));
            remade = true;
        }
        if remade {
            self.drop_screen_bind_groups();
            self.drop_postfx_bind_groups();
            self.scene_compose_bind_group_cache = std::array::from_fn(|_| None);
        }
    }

    /// SSAO's targets for a render extent of `w` x `h` (each at the AO's own fraction of it).
    pub(super) fn make_ssao_targets(&mut self, (w, h): (u32, u32)) {
        (self.ssao_rt_texture, self.ssao_rt_view) = create_ssao_rt(&self.device, w, h);
        (self.ssao_history_textures, self.ssao_history_views) =
            create_ssao_history_textures(&self.device, w, h);
        self.ssao_history_idx = 0;
        self.ssao_history_frame = 0;
        (self.ssao_blur_rt_texture, self.ssao_blur_rt_view) =
            create_ssao_blur_rt(&self.device, w, h);
        // Group 1 and both SSR variants hold the filtered view.
        if self.lighting_bg_is_procedural {
            self.swap_lighting_bg_to_procedural();
        } else {
            self.swap_lighting_bg_to_panorama();
        }
    }

    /// SSR's target and history for a render extent of `w` x `h`.
    pub(super) fn make_ssr_targets(&mut self, (w, h): (u32, u32)) {
        (self.ssr_rt_texture, self.ssr_rt_view) = create_ssr_rt(&self.device, w, h);
        (self.ssr_history_textures, self.ssr_history_views) =
            create_ssr_history_textures(&self.device, w, h);
        self.ssr_history_idx = 0;
        self.ssr_history_valid = false;
    }

    /// SSGI's targets and its probes' trace and history for a render extent of `w` x `h`. (The
    /// probe grid's own size and its header buffer follow the render extent alone: resize.rs.)
    pub(super) fn make_ssgi_targets(&mut self, (w, h): (u32, u32)) {
        (self.ssgi_rt_textures, self.ssgi_rt_views) = create_ssgi_rt(&self.device, w, h);
        (self.probe_trace_tex, self.probe_trace_view) = create_probe_trace_tex(&self.device, w, h);
        (self.probe_history_textures, self.probe_history_views) =
            create_probe_history_textures(&self.device, w, h);
        self.probe_history_idx = 0;
        self.probe_frame_index = 0;
        self.probe_history_valid = false;
    }

    /// The bind groups of the screen-space passes and of the path tracer, which may show their
    /// targets (the list resize.rs drops for them).
    pub(super) fn drop_screen_bind_groups(&mut self) {
        self.ssao_bg_cache = [None, None];
        self.ssao_blur_bg_cache = None;
        self.ssr_bg_cache = None;
        self.ssr_layered_bg_cache = None;
        self.ssr_temporal_bind_group_cache = [None, None];
        self.scene_iridescence_ssr_resources = None;
        self.iridescence_ssr_active = false;
        self.probe_place_bg_cache = None;
        self.probe_trace_bg_cache = [None, None];
        self.probe_trace_hw_bg_cache = [None, None];
        self.probe_trace_sdf_bg_cache = [None, None];
        self.probe_temporal_bg_cache = [None, None];
        self.probe_resolve_bg_cache = [None, None];
        self.pt_bg = [None, None];
        self.pt_bg_gi = None;
        self.pt_atrous_bgs = Default::default();
    }

    /// The bind groups of the post-effect chain, which may show any of its targets.
    pub(super) fn drop_postfx_bind_groups(&mut self) {
        self.composite_bind_group_cache = std::array::from_fn(|_| None);
        self.exposure_bind_group_cache = std::array::from_fn(|_| None);
        self.taa_bind_group_cache = [None, None];
        self.taa_reactive_bind_group_cache = [None, None];
        self.taa_reactive_bind_group_cache_keys = [None, None];
        self.upscale_bind_group_cache = [None, None, None];
        self.bokeh.invalidate();
        self.dof_bind_group_cache = std::array::from_fn(|_| None);
        self.motion_blur_bind_group_cache = std::array::from_fn(|_| None);
        self.sss_bind_group_cache = std::array::from_fn(|_| None);
        self.cas_bind_group_cache = std::array::from_fn(|_| None);
        for post_pass in self.post_passes.iter_mut() {
            post_pass.bind_group_cache = [None, None];
        }
    }
}

#[cfg(test)]
#[path = "target_demand_tests.rs"]
mod target_demand_tests;

#[cfg(test)]
mod tests {
    use super::demand_size;

    #[test]
    fn a_target_is_its_size_only_while_its_effect_is_on() {
        assert_eq!(demand_size(true, 3200, 1800), (3200, 1800));
        assert_eq!(demand_size(false, 3200, 1800), (1, 1));
    }
}
