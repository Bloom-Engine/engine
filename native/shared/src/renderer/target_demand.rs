//! Post-effect targets made only while their effect is on (TV memory plan, A1 and A2): depth of
//! field, motion blur, subsurface scattering, contrast-adaptive sharpening and TAA's colour and depth
//! history are each a surface-sized RGBA16F (TAA: two of each) that nothing reads while the effect is
//! off. Off, each is 1x1; the frame the effect is on, `ensure_postfx_targets` makes it at its size
//! before the chain reads it, so a picture with the effect on is the one it always was. About 320 MB
//! at 3200x1800 with all of them off.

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

    /// The bind groups of the post-effect chain, which may show any of its targets.
    pub(super) fn drop_postfx_bind_groups(&mut self) {
        self.composite_bind_group_cache = std::array::from_fn(|_| None);
        self.exposure_bind_group_cache = std::array::from_fn(|_| None);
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
