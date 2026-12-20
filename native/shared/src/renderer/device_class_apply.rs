//! The renderer's side of the device class (`crate::device_class`, issue #769): the settings a
//! class makes go through the renderer's own setters, the same ones a game calls.

use super::Renderer;
use crate::device_class::QualitySink;

impl QualitySink for Renderer {
    fn surface_size(&self) -> (u32, u32) {
        self.native_size()
    }
    fn set_output_scale(&mut self, scale: f32) {
        Renderer::set_output_scale(self, scale);
    }
    fn apply_quality_preset(&mut self, preset: u32) {
        Renderer::apply_quality_preset(self, preset);
    }
    fn set_shadows_enabled(&mut self, on: bool) {
        Renderer::set_shadows_enabled(self, on);
    }
    fn set_shadow_distance(&mut self, metres: f32) {
        Renderer::set_shadow_distance(self, metres);
    }
    fn set_shadow_cascade_stagger(&mut self, on: bool) {
        Renderer::set_shadow_cascade_stagger(self, on);
    }
    fn set_skin_lod_bias(&mut self, bias: f32) {
        Renderer::set_skin_lod_bias(self, bias);
    }
    fn set_chromatic_aberration(&mut self, strength: f32) {
        Renderer::set_chromatic_aberration(self, strength);
    }
    fn set_motion_blur_enabled(&mut self, on: bool) {
        Renderer::set_motion_blur_enabled(self, on);
    }
    fn set_film_grain(&mut self, strength: f32) {
        Renderer::set_film_grain(self, strength);
    }
    fn set_volumetric_cloud_reflections(&mut self, on: bool) {
        Renderer::set_volumetric_cloud_reflections(self, on);
    }
    fn set_virtual_geometry_error_pixels(&mut self, pixels: f32) {
        #[cfg(feature = "models3d")]
        Renderer::set_virtual_model_error_pixels(self, pixels);
        #[cfg(not(feature = "models3d"))]
        let _ = pixels;
    }
}
