//! The mesh-card atlases only where something reads them (TV memory plan, A4): the albedo and
//! emissive atlases (4096² RGBA8 each) and the radiance atlas are read by SSGI's probe trace and
//! card lighting, and on a device with ray queries by the path tracer and the radiance cache's bake.
//! Elsewhere, with SSGI off, they are 1x1: about 136 MB. The frame SSGI comes on they are made
//! again at their size, and every card the scene placed is captured again (what the old atlases
//! held is gone).

use super::*;

impl Renderer {
    /// Whether the card atlases are read: SSGI is on, or the device has ray queries (the path
    /// tracer and the radiance cache's bake, which can start any frame, read them there).
    pub(super) fn card_atlases_wanted(&self) -> bool {
        self.ssgi_enabled || self.hw_rt_enabled
    }

    /// Once a frame, before the passes: the card atlases the size `card_atlases_wanted` asks for.
    pub(super) fn ensure_card_atlases(&mut self, scene: &mut crate::scene::SceneGraph) {
        let wanted = self.card_atlases_wanted();
        let full = self.mesh_card_atlas.width() > 1;
        if wanted == full {
            return;
        }
        if wanted {
            (self.mesh_card_atlas, self.mesh_card_atlas_view) =
                create_mesh_card_atlas(&self.device);
            (self.mesh_card_emissive_tex, self.mesh_card_emissive_view) =
                create_mesh_card_emissive_atlas(&self.device);
            (self.mesh_card_radiance_tex, self.mesh_card_radiance_view) =
                create_mesh_card_radiance_atlas(&self.device);
            requeue_card_captures(scene);
        } else {
            let captured = gpu::TextureUsages::RENDER_ATTACHMENT
                | gpu::TextureUsages::TEXTURE_BINDING
                | gpu::TextureUsages::COPY_DST;
            let lit = gpu::TextureUsages::STORAGE_BINDING | gpu::TextureUsages::TEXTURE_BINDING;
            (self.mesh_card_atlas, self.mesh_card_atlas_view) =
                stand_in_atlas(&self.device, &self.mesh_card_atlas, captured);
            (self.mesh_card_emissive_tex, self.mesh_card_emissive_view) =
                stand_in_atlas(&self.device, &self.mesh_card_emissive_tex, captured);
            (self.mesh_card_radiance_tex, self.mesh_card_radiance_view) =
                stand_in_atlas(&self.device, &self.mesh_card_radiance_tex, lit);
        }
        // The relight gate runs again, and nothing keeps a view of the old atlases.
        self.card_content_version = self.card_content_version.wrapping_add(1);
        self.card_light_bg_cache = None;
        self.card_light_hw_bg_cache = None;
        self.probe_trace_hw_bg_cache = [None, None];
        self.probe_trace_sdf_bg_cache = [None, None];
        self.wsrc_bake_hw_bg_cache = None;
        self.pt_bg = [None, None];
    }
}

/// A 1x1 atlas in the format and with the usages of `like` (formats.rs), for the bind groups'
/// layouts while nothing reads it.
fn stand_in_atlas(
    device: &gpu::Device,
    like: &gpu::Texture,
    usage: gpu::TextureUsages,
) -> (gpu::Texture, gpu::TextureView) {
    let texture = device.create_texture(&gpu::TextureDescriptor {
        label: Some("mesh_card_atlas_stand_in"),
        size: gpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: like.format(),
        usage,
        view_formats: &[],
    });
    let view = texture.create_view(&gpu::TextureViewDescriptor::default());
    (texture, view)
}

/// Every card the scene placed, to be captured again (once each).
fn requeue_card_captures(scene: &mut crate::scene::SceneGraph) {
    let queued: std::collections::HashSet<u64> = scene
        .pending_card_captures
        .iter()
        .map(|handle| handle.to_bits())
        .collect();
    let again: Vec<f64> = scene
        .nodes
        .iter()
        .filter(|(handle, node)| {
            node.render_layer == 0
                && node.card_first_slot.is_some()
                && !queued.contains(&handle.to_bits())
        })
        .map(|(handle, _)| handle)
        .collect();
    scene.pending_card_captures.extend(again);
}
