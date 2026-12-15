//! Which environment the lighting reads: the loaded panorama or the procedural sky. Its bind
//! group is rebuilt when the source swaps, and so are the bind groups that hold an env view.
//! Moved out of mod.rs unchanged.

use super::*;
use crate::gpu;

impl Renderer {
    /// EN-005 Phase 3 — restore `lighting_bind_group` to the
    /// panorama path. Called when the user disables procedural sky.
    /// Falls back to the 1×1 default env if no HDR was ever loaded.
    pub(super) fn swap_lighting_bg_to_panorama(&mut self) {
        let env_view = self
            .sky_texture
            .as_ref()
            .map(|t| t.create_view(&gpu::TextureViewDescriptor::default()))
            .unwrap_or_else(|| {
                self._scene_env_default_texture
                    .create_view(&gpu::TextureViewDescriptor::default())
            });
        let diffuse_view = self
            .env_diffuse_texture
            .as_ref()
            .map(|t| t.create_view(&gpu::TextureViewDescriptor::default()))
            .unwrap_or_else(|| {
                self._scene_env_default_texture
                    .create_view(&gpu::TextureViewDescriptor::default())
            });
        let new_bg =
            self.make_lighting_bind_group("lighting_bg_panorama", &env_view, &diffuse_view);
        self.lighting_bind_group = new_bg;
        self.lighting_bg_is_procedural = false;
        // The hardware trace's bind group holds the env view (traced room light's sky).
        self.probe_trace_hw_bg_cache = [None, None];
        self.pt_bg = [None, None];
        // EN-021 — the SSR bind group holds an env view; rebuild it when
        // the env source swaps.
        self.ssr_bg_cache = None;
        self.ssr_layered_bg_cache = None;
    }

    /// EN-005 Phase 3 — rebuild `lighting_bind_group` so PBR materials
    /// sample the procedural sky for IBL specular + diffuse instead of
    /// whatever panorama was last loaded. Called once on first
    /// procedural bake; the textures themselves are re-written on
    /// every sun-move and the bind group's TextureView references
    /// remain valid.
    pub(super) fn swap_lighting_bg_to_procedural(&mut self) {
        let new_bg = self.make_lighting_bind_group(
            "lighting_bg_procedural",
            &self.procedural_sky_equirect_full_view,
            &self.procedural_env_diffuse_view,
        );
        self.lighting_bind_group = new_bg;
        self.lighting_bg_is_procedural = true;
        self.probe_trace_hw_bg_cache = [None, None];
        self.pt_bg = [None, None];
        // EN-021 — the SSR env-fallback binding should track the active
        // env source. (SSR keeps sampling sky_texture today; nulling the
        // cache here at least rebuilds against the current state on the
        // next frame.)
        self.ssr_bg_cache = None;
        self.ssr_layered_bg_cache = None;
    }
}
