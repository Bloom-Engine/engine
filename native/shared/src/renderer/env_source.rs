//! Which environment the lighting reads: the loaded panorama or the procedural sky. Its bind
//! group is rebuilt when the source swaps, and so are the bind groups that hold an env view.
//! Moved out of mod.rs unchanged.

use super::*;
use crate::gpu;

impl Renderer {
    /// Custom materials sample the procedural sky's environment while it lights the scene, as the
    /// built-in ones do, or (off, the default) the loaded panorama or a flat grey as ever.
    ///
    /// The views are the bake's own textures, written in place when the sun moves, so the bind
    /// groups stay valid from bake to bake; they are made again when the source swaps.
    pub fn set_material_env_procedural(&mut self, on: bool) {
        if self.material_env_procedural != on {
            self.material_env_procedural = on;
            self.drop_material_env_groups();
        }
    }

    /// The environment and its diffuse map for the custom materials' per-view groups, the main
    /// view's and the planar probes'.
    pub(super) fn material_env_views(&self) -> (gpu::TextureView, gpu::TextureView) {
        if self.material_env_procedural
            && self.lighting_bg_is_procedural
            && !self.env_loaded_over_procedural
        {
            return (
                self.procedural_sky_equirect_full_view.clone(),
                self.procedural_env_diffuse_view.clone(),
            );
        }
        let view = |texture: Option<&gpu::Texture>| {
            texture.map_or_else(
                || self.scene_env_default_view.clone(),
                |t| t.create_view(&Default::default()),
            )
        };
        (
            view(self.sky_texture.as_ref()),
            view(self.env_diffuse_texture.as_ref()),
        )
    }

    /// `load_env_from_hdr` put the loaded panorama into the lighting's bind group: the custom
    /// materials take it too, whichever source the lighting had before.
    ///
    /// Over the procedural sky's, `lighting_bg_is_procedural` stays set, as ever: SSR, SSGI and the
    /// clouds go by it, and the next bake would swap the lighting back. So the materials' side has
    /// a mark of its own, until the source next swaps.
    pub(super) fn lighting_reads_loaded_env(&mut self) {
        self.env_loaded_over_procedural = true;
        self.drop_material_env_groups();
    }

    /// The first procedural bake swaps the source inside a frame, after the frame's check of the
    /// main materials' group: checked again, so that this frame's materials see the sky already.
    pub(super) fn refresh_materials_after_bake(&mut self) {
        if self.material_env_procedural {
            self.keep_material_views_live();
        }
    }

    /// The lighting's source swapped: the custom materials' groups follow it if they are to.
    fn follow_env_source_in_materials(&mut self) {
        if self.material_env_procedural {
            self.drop_material_env_groups();
        }
    }

    fn drop_material_env_groups(&mut self) {
        self.material_per_view_bg_live = false;
        self.planar_probe_view_bgs.fill_with(|| None);
    }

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
        self.env_loaded_over_procedural = false;
        self.follow_env_source_in_materials();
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
        self.env_loaded_over_procedural = false;
        self.follow_env_source_in_materials();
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
