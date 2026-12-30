use super::*;
use crate::gpu;

/// Suffix overrides for skinned cached draws. Each channel occupies the padding
/// of one base-color UV transform row.
#[derive(Default)]
pub(super) struct Profiles(HashMap<String, f32>);

impl Profiles {
    /// The longest suffix of `name` with a profile decides.
    pub(super) fn matching(&self, name: &str) -> Option<f32> {
        self.0
            .iter()
            .filter(|(s, _)| name.ends_with(s.as_str()))
            .max_by_key(|(s, _)| s.len())
            .map(|(_, v)| *v)
    }

    pub(super) fn write(
        &self,
        queue: &gpu::Queue,
        uniform: &gpu::Buffer,
        name: &str,
        row: usize,
        clear: bool,
    ) {
        let matched = self.matching(name);
        if matched.is_none() && !clear {
            return;
        }
        let strength = matched.unwrap_or(0.);
        let offset = std::mem::offset_of!(SceneMaterialUniforms, uv_transforms) + 16 * row + 12;
        queue.write_buffer(uniform, offset as u64, bytemuck::bytes_of(&strength));
    }
}

impl Renderer {
    pub fn set_fiber_material_profile(&mut self, suffix: &str, strength: f32) -> bool {
        self.set_surface_profile(0, suffix, strength)
    }

    pub fn set_eye_material_profile(&mut self, suffix: &str, strength: f32) -> bool {
        self.set_surface_profile(1, suffix, strength)
    }

    fn set_surface_profile(&mut self, row: usize, suffix: &str, strength: f32) -> bool {
        let profiles = &mut self.surface_profiles[row];
        let fiber_mode = row == 0 && (strength == 2.0 || strength == -2.0 || strength == -3.0);
        if suffix.is_empty() || (!fiber_mode && !(-1.0..=1.0).contains(&strength)) {
            return false;
        }
        if strength == 0. {
            if profiles.0.remove(suffix).is_none() {
                return true;
            }
        } else if profiles.0.insert(suffix.to_owned(), strength) == Some(strength) {
            return true;
        }
        self.models_seen.changed();
        for mesh in self.model_gpu_cache.values().flatten().flatten() {
            if let Some(name) = mesh.profile_name.as_deref().filter(|s| s.ends_with(suffix)) {
                profiles.write(&self.queue, &mesh._material_uniform, name, row, true);
            }
        }
        true
    }

    pub fn set_portrait_shadow_range(&mut self, meters: f32) {
        if !meters.is_finite() {
            return;
        }
        let range = meters.max(0.);
        if range != self.shadow_map.portrait_range {
            self.shadow_map.portrait_range = range;
            self.shadow_map.local_lights.portrait = range > 0.;
            self.weather_params[3] = range;
            self.shadow_map.invalidate();
        }
    }

    /// MASK cards' coverage by the texture's footprint, and scene compose's edge filter unless
    /// `set_scene_edge_filter` decides that.
    pub fn set_cutout_reconstruction(&mut self, enabled: bool) {
        self.weather_params[2] = enabled as u8 as f32;
    }
}

/// Keep the lightweight and full versions of the same descriptor. Both are lazy.
pub(super) fn variants<T>(
    device: &gpu::Device,
    descriptor: &gpu::RenderPipelineDescriptor<'_>,
    build: impl Fn(&gpu::Device, &gpu::RenderPipelineDescriptor<'_>) -> T,
) -> (T, T) {
    let full = build(device, descriptor);
    let mut lean = descriptor.clone();
    lean.fragment
        .as_mut()
        .expect("surface fragment")
        .compilation_options
        .constants = &[("BLOOM_DETAILED_SURFACE", 0.0)];
    (build(device, &lean), full)
}

pub(super) struct SurfacePasses {
    pub(super) opaque: super::vertex_formats::LeafPipelines,
    pub(super) prepassed: super::vertex_formats::LeafPipelines,
    pub(super) transparent: MeshPipelines,
    pub(super) double_sided: MeshPipelines,
    /// Swapped with the edge filter alone (edge_filter.rs), not with the rest.
    pub(super) compose: LazyRenderPipeline,
    pub(super) composite: LazyRenderPipeline,
}

impl Renderer {
    pub(super) fn select_surface_passes(&mut self) {
        if self.character_shadows.active > 0 {
            self.ensure_character_tile_pipelines();
            // (that returns early once its own exist: a coated character loaded since then)
            self.ensure_layered_tile_pipelines();
        }
        self.select_edge_filter_pass();
        // (the tiles' pipelines are their own, detailed always: the rest of the scene does not
        // switch to the detailed surface for them)
        let detailed = self.weather_params[2] > 0.
            || self.weather_params[3] > 0.
            || self.lighting_uniforms.irradiance_contact() > 0.
            || self
                .surface_profiles
                .iter()
                .any(|channel| !channel.0.is_empty());
        if self.detailed_surface == detailed {
            return;
        }
        let other = &mut self.alternate_surface_passes;
        std::mem::swap(&mut self.scene_pipeline, &mut other.opaque);
        std::mem::swap(&mut self.scene_pipeline_prepassed, &mut other.prepassed);
        std::mem::swap(&mut self.scene_transparent_pipeline, &mut other.transparent);
        std::mem::swap(
            &mut self.scene_transparent_double_sided_pipeline,
            &mut other.double_sided,
        );
        std::mem::swap(&mut self.composite_pipeline, &mut other.composite);
        self.detailed_surface = detailed;
        self.prewarm_signature = u64::MAX;
    }

    /// Use `count` of the character shadow tiles reserved before the window
    /// (`crate::character_shadows::store_capacity`), for the nearest characters
    /// within `range` metres of the camera. 0 turns them off. False where fewer
    /// tiles exist than asked for (none reserved, or the device or the reduced
    /// scene shading has none).
    pub fn set_character_shadows(&mut self, count: u32, range: f32) -> bool {
        let capacity = self
            .shadow_map
            .character
            .as_ref()
            .map_or(0, |tiles| tiles.tile_views.len() as u32);
        if count > capacity || range.is_nan() || range < 0.0 {
            return false;
        }
        self.character_shadows.active = count;
        self.character_shadows.range = range;
        self.select_surface_passes();
        true
    }

    /// How many character shadow tiles the last frame drew: 0 while no character was within the
    /// range, and then the tiles cost no GPU work.
    pub fn character_shadow_tiles_drawn(&self) -> u32 {
        self.character_shadows.assigned
    }

    /// The texels a side of each tile the last frame drew: the layer's size in a close-up, less as
    /// the character's share of the picture shrinks (`character_shadows::tile_resolution`).
    pub fn character_shadow_tile_sizes(&self) -> &[u32] {
        &self.character_shadows.drawn_sizes
    }

    /// What each tile the last frame drew holds: [moving casters, their triangles, still
    /// casters, their triangles] (ordinary casters; virtual clusters are not counted).
    pub fn character_shadow_tile_load(&self) -> &[[u32; 4]] {
        &self.character_shadows.drawn_load
    }

    /// The figures in each tile the last frame drew, in triangles: [its own, other figures' full
    /// meshes, other figures' proxies]. Another figure without a proxy (`RAY_PROXY_MATERIAL`) is
    /// drawn whole into every tile it shadows.
    pub fn character_shadow_tile_figures(&self) -> &[[u32; 3]] {
        &self.character_shadows.drawn_figures
    }

    /// The cascade texels each tile the last frame drew was seeded with, one quad each
    /// (`character_shadows::SeedParams::cell_instances`); 0 where the full-tile triangle seeded it.
    pub fn character_shadow_seed_cells(&self) -> &[u32] {
        &self.character_shadows.seed_cells
    }
}
