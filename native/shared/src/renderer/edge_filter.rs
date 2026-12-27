//! Scene compose's edge filter: each pixel at a depth edge mixed with its four neighbours, before
//! TAA or an upscaler (`SCENE_COMPOSE_SHADER_WGSL`). `set_cutout_reconstruction` switches it
//! together with the MASK cards' coverage; `set_scene_edge_filter` sets it alone.

use super::Renderer;

#[derive(Default)]
pub(super) struct EdgeFilter {
    /// None: as `set_cutout_reconstruction` says.
    choice: Option<bool>,
    /// Whether `scene_compose_pipeline` is the one that holds the filter.
    in_pass: bool,
}

impl EdgeFilter {
    /// `Renderer::set_scene_edge_filter`'s values; false for any other, which changes nothing.
    fn set(&mut self, mode: f64) -> bool {
        self.choice = if mode == -1.0 {
            None
        } else if mode == 0.0 {
            Some(false)
        } else if mode == 1.0 {
            Some(true)
        } else {
            return false;
        };
        true
    }

    fn on(&self, cutout_reconstruction: bool) -> bool {
        self.choice.unwrap_or(cutout_reconstruction)
    }
}

impl Renderer {
    /// Scene compose's edge filter: -1 (the default) follows `set_cutout_reconstruction`, 0 is off
    /// and 1 on whatever that says. The MASK cards' coverage keeps following it. Nothing else
    /// switches the filter, TAA and the upscalers included. Any other value changes nothing and
    /// returns false.
    pub fn set_scene_edge_filter(&mut self, mode: f64) -> bool {
        self.edge_filter.set(mode)
    }

    pub(super) fn scene_edge_filter_on(&self) -> bool {
        self.edge_filter.on(self.weather_params[2] > 0.0)
    }

    /// Scene compose with the filter in it only while it is on. Apart from the surface passes, so
    /// that the filter alone does not bring in the detailed surface shaders.
    pub(super) fn select_edge_filter_pass(&mut self) {
        let on = self.scene_edge_filter_on();
        if self.edge_filter.in_pass == on {
            return;
        }
        std::mem::swap(
            &mut self.scene_compose_pipeline,
            &mut self.alternate_surface_passes.compose,
        );
        self.edge_filter.in_pass = on;
        self.prewarm_signature = u64::MAX;
    }
}

#[cfg(test)]
#[path = "edge_filter_tests.rs"]
mod tests;
