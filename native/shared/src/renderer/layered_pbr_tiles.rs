//! Coated (layered) characters and the character shadow tiles: the opaque layered pipelines once
//! more, with the tiles' lookup in their shader (`crate::character_shadows::scene_shader`).
//!
//! Built only once tiles are in use and a skinned mesh with a layered material is loaded (one
//! loaded while they are switched off waits for the switch), kept from then on, and only for the
//! texture coordinates such a mesh reads. Everything else (scenery with a coat, a game without
//! tiles) keeps the pipelines of `layered_pbr_scene.rs`.
use super::layered_pbr_scene::{
    layered_opaque_source, layered_pipeline_layout, opaque_material_pipeline,
    strip_prepassed_discard, SceneLayeredPbrResources,
};
use super::*;
use crate::gpu;

/// Both arrays go by whether the mesh reads TEXCOORD_1; the pipelines then by (plain, prepassed).
#[derive(Default)]
pub(super) struct LayeredTilePipelines {
    wanted: [bool; 2],
    pipelines: [Option<[MeshPipelines; 2]>; 2],
}

impl SceneLayeredPbrResources {
    /// The layered pipeline with the tiles' lookup, or None where none was built.
    pub(super) fn tile_pipeline(
        &self,
        secondary_uv: bool,
        prepassed: bool,
        layout: VertexLayout,
    ) -> Option<&LazyRenderPipeline> {
        self.tiles.pipelines[usize::from(secondary_uv)]
            .as_ref()
            .map(|pipelines| pipelines[usize::from(prepassed)].get(layout))
    }
}

/// The opaque layered scene shader with the tiles' lookup.
fn layered_tile_source(clustered: bool, virtual_shadows: bool, secondary_uv: bool) -> String {
    crate::character_shadows::scene_shader(&layered_opaque_source(
        clustered,
        virtual_shadows,
        secondary_uv,
    ))
}

impl Renderer {
    /// A skinned mesh with an opaque layered material was loaded: from now on its kind has
    /// pipelines with the tiles' lookup, as soon as tiles are in use.
    #[cfg(feature = "models3d")]
    pub(super) fn note_layered_character(&mut self, secondary_uv: bool) {
        if let Some(resources) = self.scene_layered_pbr_resources.as_mut() {
            resources.tiles.wanted[usize::from(secondary_uv)] = true;
        }
        self.ensure_layered_tile_pipelines();
    }

    /// After the layered pipelines were built again: the tiles' ones for the same meshes.
    pub(super) fn refresh_layered_tile_pipelines(&mut self, old: &LayeredTilePipelines) {
        if let Some(resources) = self.scene_layered_pbr_resources.as_mut() {
            resources.tiles.wanted = old.wanted;
        }
        self.ensure_layered_tile_pipelines();
    }

    /// Build what is wanted and missing, while tiles are switched on and the plain characters'
    /// pipelines with the lookup exist. Called at each step that can complete this: such a mesh
    /// loaded, the tiles switched on, the scene pipelines built again.
    pub(super) fn ensure_layered_tile_pipelines(&mut self) {
        if self.character_shadows.active == 0 || self.character_tile_pipelines.is_none() {
            return;
        }
        for secondary_uv in [false, true] {
            let at = usize::from(secondary_uv);
            let missing = self
                .scene_layered_pbr_resources
                .as_ref()
                .is_some_and(|r| r.tiles.wanted[at] && r.tiles.pipelines[at].is_none());
            if !missing {
                continue;
            }
            let pipelines = self.create_layered_tile_pipelines(secondary_uv);
            // Compiled now, in the background, as the plain characters' (skin_profile.rs): the
            // first frame with a character in range must not wait. Skinned meshes have the
            // 96-byte vertex format only.
            let warm = pipelines
                .iter()
                .map(|pipelines| pipelines.get(VertexLayout::Full96).warm_handle())
                .collect();
            if let Some(resources) = self.scene_layered_pbr_resources.as_mut() {
                resources.tiles.pipelines[at] = Some(pipelines);
            }
            self.created_pipelines(2);
            lazy_pipeline::prewarm(&mut self.prewarming, warm);
        }
    }

    fn create_layered_tile_pipelines(&self, secondary_uv: bool) -> [MeshPipelines; 2] {
        let layout = layered_pipeline_layout(self, "layered_character_tile_layout");
        let source = layered_tile_source(
            self.froxel.is_some(),
            self.shadow_map.virtual_map.requested(),
            secondary_uv,
        );
        [false, true].map(|prepassed| {
            let code = if prepassed {
                strip_prepassed_discard(&source)
            } else {
                source.clone()
            };
            let shader = cor_pipeline::shader(
                &self.device,
                self.material_system
                    .centers_enabled
                    .then_some(cor_pipeline::Vertex::Layered(secondary_uv)),
                gpu::ShaderModuleDescriptor {
                    label: Some("layered_character_tile_shader"),
                    source: gpu::ShaderSource::Wgsl(code.into()),
                },
            );
            opaque_material_pipeline(
                &self.device,
                &layout,
                &shader,
                &shader,
                secondary_uv.then(secondary_uv_desc),
                prepassed,
                // (the faces the layered pipelines without the lookup draw)
                Some(gpu::Face::Back),
                false,
                "layered_character_tile_material",
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every composed source has the lookup once, parses and validates: with and without
    /// TEXCOORD_1, plain and prepassed, on every scene variant.
    #[test]
    fn character_shadow_tiles_reach_every_layered_variant() {
        for clustered in [false, true] {
            for virtual_shadows in [false, true] {
                for secondary_uv in [false, true] {
                    let source = layered_tile_source(clustered, virtual_shadows, secondary_uv);
                    let prepassed = strip_prepassed_discard(&source);
                    assert_ne!(source, prepassed, "the prepassed twin keeps the discard");
                    for code in [source, prepassed] {
                        assert_eq!(
                            code.matches("sample_character_shadow(world_pos, geo_n, frag_xy)")
                                .count(),
                            1
                        );
                        assert_eq!(code.matches("fn shade_layered_pbr(").count(), 1);
                        assert_eq!(code.contains("@location(7) secondary_uv"), secondary_uv);
                        let module = gpu::naga::front::wgsl::parse_str(&code)
                            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
                        gpu::naga::valid::Validator::new(
                            gpu::naga::valid::ValidationFlags::all(),
                            gpu::naga::valid::Capabilities::all(),
                        )
                        .validate(&module)
                        .expect("validates");
                    }
                }
            }
        }
    }
}
