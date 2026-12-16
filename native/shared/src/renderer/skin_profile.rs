//! Opt-in forward shading for opaque, skinned glTF primitives. Substituting
//! the direct BRDF keeps light selection, attenuation, shadows and IBL in the
//! scene shader. No additional pass, textures, or ordinary-shader instructions.
use super::*;
use crate::gpu;

pub(super) fn candidate(
    mesh: &crate::models::MeshData,
    skinned: bool,
) -> Option<std::sync::Arc<str>> {
    if skinned
        && !mesh.vertices.is_empty()
        && mesh.alpha_mode == MaterialAlphaMode::Opaque
        && !mesh.transmission.is_active()
        && !mesh.layered_pbr.is_active()
        && mesh.specular_glossiness_factor.is_none()
    {
        mesh.material_name.clone()
    } else {
        None
    }
}

#[derive(Default)]
pub(super) struct SkinProfiles {
    widths: HashMap<String, [f32; 3]>,
    pipelines: Option<[MeshPipelines; 2]>,
}

impl SkinProfiles {
    pub(super) fn pipeline(&self, prepassed: bool) -> &MeshPipelines {
        &self.pipelines.as_ref().expect("registered skin profile")[prepassed as usize]
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind(
        &self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        name: Option<&str>,
        uniform: &gpu::Buffer,
        vertices: &[Vertex3D],
        indices: &[u32],
        previous: Option<gpu::Buffer>,
    ) -> Option<gpu::Buffer> {
        use crate::gpu::util::DeviceExt;
        let name = name?;
        let (_, width) = self
            .widths
            .iter()
            .filter(|(suffix, _)| name.ends_with(suffix.as_str()))
            .max_by_key(|(suffix, _)| suffix.len())?;
        queue.write_buffer(
            uniform,
            std::mem::offset_of!(SceneMaterialUniforms, spec_gloss) as u64,
            bytemuck::bytes_of(width),
        );
        Some(previous.unwrap_or_else(|| {
            let weights = skin_boundary::weights(vertices, indices);
            device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("skin_boundary_weights"),
                contents: bytemuck::cast_slice(&weights),
                usage: gpu::BufferUsages::VERTEX,
            })
        }))
    }
}

impl Renderer {
    pub fn set_skin_material_profile(&mut self, suffix: &str, width: [f32; 3]) -> bool {
        if suffix.is_empty() || width.iter().any(|w| !(0.0..=1.0).contains(w)) {
            return false;
        }
        if width == [0.0; 3] {
            if self.skin_profiles.widths.remove(suffix).is_none() {
                return true;
            }
        } else {
            if self.skin_profiles.widths.get(suffix) == Some(&width) {
                return true;
            }
            if self.skin_profiles.pipelines.is_none() {
                self.skin_profiles.pipelines = Some(self.create_skin_pipelines());
            }
            self.skin_profiles.widths.insert(suffix.to_owned(), width);
        }
        for mesh in self.model_gpu_cache.values_mut().flatten().flatten() {
            mesh.skin_mask = self.skin_profiles.bind(
                &self.device,
                &self.queue,
                mesh.skin_candidate.as_deref(),
                &mesh._material_uniform,
                mesh.cpu_vertices.as_deref().unwrap_or_default(),
                mesh.cpu_indices.as_deref().unwrap_or_default(),
                mesh.skin_mask.take(),
            );
        }
        true
    }

    fn create_skin_pipelines(&self) -> [MeshPipelines; 2] {
        let base = specialized_scene_shader_source_from(
            mobile_shading::scene_shader(SCENE_SHADER),
            self.froxel.is_some(),
            self.shadow_map.virtual_map.requested(),
        );
        // (skin is always a character's: with tiles reserved, its shader has the lookup)
        let base: std::borrow::Cow<'static, str> = if crate::character_shadows::decided() > 0 {
            crate::character_shadows::scene_shader(&base).into()
        } else {
            base
        };
        let source = skin_shader_source(&base);
        let layout = self
            .device
            .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("skin_material_layout"),
                bind_group_layouts: &[
                    Some(&self.uniform_3d_layout),
                    Some(&self.lighting_layout),
                    Some(&self.scene_material_layout),
                    Some(&self.joint_layout),
                ],
                immediate_size: 0,
            });
        [false, true].map(|prepassed| {
            let code = if prepassed {
                layered_pbr_scene::strip_prepassed_discard(&source)
            } else {
                source.clone()
            };
            let shader = self
                .device
                .create_shader_module(gpu::ShaderModuleDescriptor {
                    label: Some("skin_material_shader"),
                    source: gpu::ShaderSource::Wgsl(code.into()),
                });
            layered_pbr_scene::opaque_material_pipeline(
                &self.device,
                &layout,
                &shader,
                &shader,
                Some(gpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: gpu::VertexStepMode::Vertex,
                    attributes: &gpu::vertex_attr_array![7 => Float32x2],
                }),
                prepassed,
                if prepassed {
                    None
                } else {
                    Some(gpu::Face::Back)
                },
                "skin_material",
            )
        })
    }
}

impl Renderer {
    /// The skinned cached-model pipelines with the character shadow tiles' lookup
    /// (`character_tile_pipelines`), built on first use.
    pub(super) fn ensure_character_tile_pipelines(&mut self) {
        if self.character_tile_pipelines.is_some() || crate::character_shadows::decided() == 0 {
            return;
        }
        let base = specialized_scene_shader_source_from(
            mobile_shading::scene_shader(SCENE_SHADER),
            self.froxel.is_some(),
            self.shadow_map.virtual_map.requested(),
        );
        let source = crate::character_shadows::scene_shader(&base);
        let layout = self
            .device
            .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("character_tile_layout"),
                bind_group_layouts: &[
                    Some(&self.uniform_3d_layout),
                    Some(&self.lighting_layout),
                    Some(&self.scene_material_layout),
                    Some(&self.joint_layout),
                ],
                immediate_size: 0,
            });
        self.character_tile_pipelines = Some([false, true].map(|prepassed| {
            let code = if prepassed {
                layered_pbr_scene::strip_prepassed_discard(&source)
            } else {
                source.clone()
            };
            let shader = self
                .device
                .create_shader_module(gpu::ShaderModuleDescriptor {
                    label: Some("character_tile_shader"),
                    source: gpu::ShaderSource::Wgsl(code.into()),
                });
            layered_pbr_scene::opaque_material_pipeline(
                &self.device,
                &layout,
                &shader,
                &shader,
                None,
                prepassed,
                if prepassed {
                    None
                } else {
                    Some(gpu::Face::Back)
                },
                "character_tile_material",
            )
        }));
    }
}

/// Replace `from` with `to`, which must occur exactly once: a renamed anchor in
/// the scene shader would otherwise drop the skin profile without a word.
fn replace_once(source: &str, from: &str, to: &str) -> String {
    let count = source.matches(from).count();
    assert_eq!(
        count, 1,
        "skin profile: shader anchor {from:?} found {count} times"
    );
    source.replacen(from, to, 1)
}

/// The skin variant of a specialised scene shader: the per-vertex skin buffer
/// (location 7: x the boundary weight, y the bind-pose curvature, divided by
/// the draw's scale, which the un-normalized transformed normal carries; under
/// non-uniform scale that length depends on the normal's direction, which is
/// accepted for characters) and
/// the profile's direct BRDF in place of the ordinary one.
fn skin_shader_source(base: &str) -> String {
    const EDITS: [(&str, &str); 6] = [
        ("struct VertexInputScene {", "struct VertexInputScene {\n    @location(7) skin_weight: vec2<f32>,"),
        ("struct VertexOutputScene {", "struct VertexOutputScene {\n    @location(7) skin_weight: vec2<f32>,"),
        ("o.uv = in.uv;", "o.uv = in.uv; o.skin_weight = vec2<f32>(in.skin_weight.x, in.skin_weight.y / max(length(nrm4.xyz), 1e-6));"),
        ("out.uv = in.uv;", "out.uv = in.uv; out.skin_weight = vec2<f32>(in.skin_weight.x, in.skin_weight.y / max(length((u.model * vec4<f32>(in.normal, 0.0)).xyz), 1e-6));"),
        ("fn shade_pbr_f0(", "fn skin_base_brdf("),
        ("fn shade_main_scene(in: VertexOutputScene, front_facing: bool) -> SceneOut {",
         "fn shade_main_scene(in: VertexOutputScene, front_facing: bool) -> SceneOut {\n    skin_weight = in.skin_weight.x; skin_curvature = in.skin_weight.y;"),
    ];
    let source = EDITS.iter().fold(base.to_owned(), |source, (from, to)| {
        replace_once(&source, from, to)
    });
    format!(
        "{}\n{}",
        source,
        include_str!("../../shaders/common/skin_profile.wgsl")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_skin_anchor_matches_once_in_every_scene_variant() {
        for clustered in [false, true] {
            for virtual_shadows in [false, true] {
                let base = specialized_scene_shader_source_from(
                    mobile_shading::scene_shader(SCENE_SHADER),
                    clustered,
                    virtual_shadows,
                );
                let skin = skin_shader_source(&base);
                assert!(skin.contains("skin_curvature = in.skin_weight.y;"));
                let module = gpu::naga::front::wgsl::parse_str(&skin).expect("skin shader parses");
                gpu::naga::valid::Validator::new(
                    gpu::naga::valid::ValidationFlags::all(),
                    gpu::naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .expect("skin shader validates");
            }
        }
    }

    /// With character shadow tiles the scene variants and the skin variant
    /// built on them (faces are what the tiles are for) parse and validate.
    #[test]
    fn character_shadow_tiles_reach_every_scene_variant_and_the_skin_variant() {
        for clustered in [false, true] {
            for virtual_shadows in [false, true] {
                let base = specialized_scene_shader_source_from(
                    mobile_shading::scene_shader(SCENE_SHADER),
                    clustered,
                    virtual_shadows,
                );
                let tiles = crate::character_shadows::scene_shader(&base);
                for source in [tiles.clone(), skin_shader_source(&tiles)] {
                    assert_eq!(
                        source
                            .matches("sample_character_shadow(world_pos, geo_n, frag_xy)")
                            .count(),
                        1
                    );
                    let module = gpu::naga::front::wgsl::parse_str(&source)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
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
