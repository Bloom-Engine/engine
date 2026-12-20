//! The GPU memory of the renderer's features one by one, for the `BLOOM_MEM_STATS` line
//! (app_services/memory_figures.rs). Counted from what each feature made, on every backend: the
//! backend's own counters (`gpu::memory`) say only what kind the memory is.

use super::Renderer;
use crate::app_services::memory_figures::{texture_bytes, FEATURES};

impl Renderer {
    /// Bytes each feature of `memory_figures::FEATURES` holds on the GPU now, in that order:
    /// - shadow cascades: the sun's cascade layers and their static caches;
    /// - character tiles: their layers of the cascade array and their buffers
    ///   (`setCharacterShadowCapacity`);
    /// - lamp shadows: the shadowed lamps' cubes and static caches (`setLocalLightShadows`);
    /// - virtual shadow pages: the sun's virtual shadow map, pages and tables;
    /// - virtual geometry: the cluster pool and its tables (`enableVirtualGeometry`);
    /// - impulse field: its four textures;
    /// - clouds: the volumetric clouds' noise and targets.
    ///
    /// It looks at a few dozen objects: for a once-a-second log, not for every frame.
    pub fn gpu_bytes_by_feature(&self) -> [u64; FEATURES.len()] {
        let map = &self.shadow_map;
        let array = texture_bytes(&map.depth_texture);
        let layers = u64::from(map.depth_texture.size().depth_or_array_layers.max(1));
        // (the tiles are the array's last layers)
        let tile_layers = map
            .character
            .as_ref()
            .map_or(0, |tiles| array / layers * tiles.tile_views.len() as u64);
        let tiles = tile_layers
            + map
                .character
                .as_ref()
                .map_or(0, |tiles| tiles.buffer_bytes());
        let cascades = array - tile_layers
            + map
                .static_depth_textures
                .iter()
                .map(texture_bytes)
                .sum::<u64>();
        #[cfg(feature = "models3d")]
        let virtual_geometry = self
            .virtual_geometry
            .as_ref()
            .map_or(0, |state| state.pool_telemetry().total_gpu_bytes);
        #[cfg(not(feature = "models3d"))]
        let virtual_geometry = 0;
        [
            cascades,
            tiles,
            map.local_lights.gpu_bytes(),
            map.virtual_map.gpu_bytes(),
            virtual_geometry,
            self.impulse_field.gpu_bytes(),
            self.volumetric_clouds.gpu_bytes(),
        ]
    }
}
