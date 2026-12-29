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

/// What the log says goes without, for a figure whose vertices are gone.
pub(super) const LATE_PROFILE: &str = "a skin profile registered after its figures loaded";

#[derive(Default)]
pub(super) struct SkinProfiles {
    widths: HashMap<String, [f32; 3]>,
    pipelines: Option<[MeshPipelines; 2]>,
    /// The same, writing the light entering the skin to the main pass's fifth
    /// target (skin_scattering.rs); built with the first profile where that
    /// target exists.
    scattering_pipelines: Option<[MeshPipelines; 2]>,
}

/// The second vertex stream of a mesh a profile matches (skin_boundary.rs).
pub(super) fn mask_buffer(
    device: &gpu::Device,
    vertices: &[Vertex3D],
    indices: &[u32],
) -> gpu::Buffer {
    use crate::gpu::util::DeviceExt;
    device.create_buffer_init(&gpu::util::BufferInitDescriptor {
        label: Some("skin_boundary_weights"),
        contents: bytemuck::cast_slice(&skin_boundary::weights(vertices, indices)),
        usage: gpu::BufferUsages::VERTEX,
    })
}

impl SkinProfiles {
    /// The width of the profile for material `name`: the longest suffix's.
    fn width(&self, name: &str) -> Option<[f32; 3]> {
        self.widths
            .iter()
            .filter(|(suffix, _)| name.ends_with(suffix.as_str()))
            .max_by_key(|(suffix, _)| suffix.len())
            .map(|(_, width)| *width)
    }

    /// Whether a profile is registered for material `name`.
    pub(super) fn matches(&self, name: &str) -> bool {
        self.width(name).is_some()
    }

    pub(super) fn pipeline(&self, prepassed: bool, scattering: bool) -> &MeshPipelines {
        let pipelines = if scattering {
            self.scattering_pipelines.as_ref()
        } else {
            self.pipelines.as_ref()
        };
        &pipelines.expect("registered skin profile")[prepassed as usize]
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind(
        &self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        scattering_scale: f32,
        name: Option<&str>,
        uniform: &gpu::Buffer,
        vertices: &[Vertex3D],
        indices: &[u32],
        previous: Option<gpu::Buffer>,
    ) -> Option<gpu::Buffer> {
        let width = self.width(name?)?;
        queue.write_buffer(
            uniform,
            std::mem::offset_of!(SceneMaterialUniforms, spec_gloss) as u64,
            // (the fourth lane: the mean scattering distance in metres the scattering
            // variant fades the wrap by; 0 without scattering)
            bytemuck::bytes_of(&[width[0], width[1], width[2], scattering_scale]),
        );
        Some(previous.unwrap_or_else(|| mask_buffer(device, vertices, indices)))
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
                self.skin_profiles.pipelines = Some(self.create_skin_pipelines(false));
                if super::skin_scattering::decided() {
                    self.skin_profiles.scattering_pipelines =
                        Some(self.create_skin_pipelines(true));
                }
            }
            self.skin_profiles.widths.insert(suffix.to_owned(), width);
        }
        self.rebind_skin_profiles();
        true
    }

    /// Match every cached mesh against the profiles again and write its widths
    /// (after a profile or the scattering's scale changed).
    pub(super) fn rebind_skin_profiles(&mut self) {
        let scattering_scale = self.skin_scattering.shader_scale();
        for mesh in self.model_gpu_cache.values_mut().flatten().flatten() {
            let previous = mesh.skin_mask.take().or_else(|| mesh.loaded_skin_mask());
            // A figure loaded without its CPU copy (renderer/mod.rs, `keep_cpu_copy`) has no
            // vertices to weigh a new mask by: it goes without, and the log says so once.
            if previous.is_none() && mesh.skin_candidate.is_some() && mesh.cpu_vertices.is_none() {
                if (mesh.skin_candidate.as_deref()).is_some_and(|n| self.skin_profiles.matches(n)) {
                    crate::models::warn_gone(LATE_PROFILE);
                }
                continue;
            }
            mesh.skin_mask = self.skin_profiles.bind(
                &self.device,
                &self.queue,
                scattering_scale,
                mesh.skin_candidate.as_deref(),
                &mesh._material_uniform,
                mesh.cpu_vertices.as_deref().unwrap_or_default(),
                mesh.cpu_indices.as_deref().unwrap_or_default(),
                previous,
            );
        }
    }

    /// The scattering pipelines again, for a changed profile (its transmission
    /// is compiled in).
    pub(super) fn rebuild_skin_scattering_pipelines(&mut self) {
        if self.skin_profiles.scattering_pipelines.is_some() {
            self.skin_profiles.scattering_pipelines = Some(self.create_skin_pipelines(true));
        }
    }

    pub(super) fn refresh_skin_profiles(&mut self) {
        if self.skin_profiles.pipelines.is_some() {
            self.skin_profiles.pipelines = Some(self.create_skin_pipelines(false));
            self.rebuild_skin_scattering_pipelines();
        }
    }

    fn create_skin_pipelines(&self, scattering: bool) -> [MeshPipelines; 2] {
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
        let source = if scattering {
            skin_scattering_shader_source(
                &source,
                self.skin_scattering
                    .transmission()
                    .filter(|_| crate::character_shadows::decided() > 0),
                (crate::character_shadows::decided() > 0)
                    .then(|| self.skin_scattering.contact_taps()),
            )
        } else {
            source
        };
        let layout = cor_pipeline::layout(
            &self.device,
            &gpu::PipelineLayoutDescriptor {
                label: Some("skin_material_layout"),
                bind_group_layouts: &[
                    Some(&self.uniform_3d_layout),
                    Some(&self.lighting_layout),
                    Some(&self.scene_material_layout),
                    Some(&self.joint_layout),
                ],
                immediate_size: 0,
            },
        );
        [false, true].map(|prepassed| {
            let code = if prepassed {
                layered_pbr_scene::strip_prepassed_discard(&source)
            } else {
                source.clone()
            };
            let shader = cor_pipeline::shader(
                &self.device,
                self.material_system
                    .centers_enabled
                    .then_some(cor_pipeline::Vertex::Skin),
                gpu::ShaderModuleDescriptor {
                    label: Some("skin_material_shader"),
                    source: gpu::ShaderSource::Wgsl(code.into()),
                },
            );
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
                // Keep the same faces when a fade bypasses the prepass.
                (!scene_pass::depth_prepass_draws_default()).then_some(gpu::Face::Back),
                scattering,
                if scattering {
                    "skin_scattering_material"
                } else {
                    "skin_material"
                },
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
        let layout = cor_pipeline::layout(
            &self.device,
            &gpu::PipelineLayoutDescriptor {
                label: Some("character_tile_layout"),
                bind_group_layouts: &[
                    Some(&self.uniform_3d_layout),
                    Some(&self.lighting_layout),
                    Some(&self.scene_material_layout),
                    Some(&self.joint_layout),
                ],
                immediate_size: 0,
            },
        );
        self.character_tile_pipelines = Some([false, true].map(|prepassed| {
            let code = if prepassed {
                layered_pbr_scene::strip_prepassed_discard(&source)
            } else if scene_shading_reduced() && scene_pass::depth_prepass_draws_default() {
                mobile_shading::fade_shader(&source)
            } else {
                source.clone()
            };
            let shader = cor_pipeline::shader(
                &self.device,
                self.material_system
                    .centers_enabled
                    .then_some(cor_pipeline::Vertex::Scene),
                gpu::ShaderModuleDescriptor {
                    label: Some("character_tile_shader"),
                    source: gpu::ShaderSource::Wgsl(code.into()),
                },
            );
            layered_pbr_scene::opaque_material_pipeline(
                &self.device,
                &layout,
                &shader,
                &shader,
                None,
                prepassed,
                // Keep the same faces when a fade bypasses the prepass.
                (!scene_pass::depth_prepass_draws_default()).then_some(gpu::Face::Back),
                false,
                "character_tile_material",
            )
        }));
        // Compiled now, in the background: a character's draws take them only from the frame it
        // first comes within range (`CharacterShadows::assigned`), which must not wait for them.
        let warm = self
            .character_tile_pipelines
            .iter()
            .flatten()
            .flat_map(|pipelines| pipelines.warm_handles())
            .collect();
        super::lazy_pipeline::prewarm(&mut self.prewarming, warm);
        self.ensure_layered_tile_pipelines();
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
pub(super) fn skin_shader_source(base: &str) -> String {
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

/// The scattering variant of a skin shader (skin_scattering.rs): the light
/// entering the skin, without its albedo, and the view depth go to a fifth
/// colour target. Direct light adds itself in `shade_pbr_f0` (the sun's shadow
/// is handed to it); the indirect diffuse light is what `lit` holds before the
/// direct lights, and the diffuse environment.
///
/// Screen-space ambient occlusion is not told what the contact term
/// (skin_contact.wgsl) found: where both see the same cloth the sky is taken
/// twice. The albedo target's alpha, which weights that occlusion, is also the
/// sun's visibility to the transmitted-shadow resolve and an input of the
/// traced and screen-space bounce passes, so it stays what it is.
fn skin_scattering_shader_source(
    skin: &str,
    transmission: Option<super::skin_scattering::Transmission>,
    contact_taps: Option<u32>,
) -> String {
    const EDITS: [(&str, &str); 6] = [
        ("    @location(3) albedo: vec4<f32>,\n};",
         "    @location(3) albedo: vec4<f32>,\n    @location(4) skin_light: vec4<f32>,\n};"),
        ("skin_weight = in.skin_weight.x; skin_curvature = in.skin_weight.y;",
         "skin_weight = in.skin_weight.x; skin_curvature = in.skin_weight.y; skin_wrap_scale = skin_wrap_fade(in.world_pos);"),
        ("    let shadow_factor = sample_shadow(in.world_pos, normalize(in.normal), in.clip_position.xy);",
         "    let skin_near = skin_contact(in.world_pos, normalize(in.normal), in.clip_position.xy);\n    lit *= skin_near.x;\n    let skin_indirect = lit;\n    let shadow_factor = sample_shadow(in.world_pos, normalize(in.normal), in.clip_position.xy);"),
        ("    let indirect_shadow = indirect_shadow_factor(shadow_factor);",
         "    let indirect_shadow = skin_indirect_shadow(shadow_factor, skin_near);"),
        ("        lit += shade_pbr_f0(n, v, legacy_dir, lighting.light_color.rgb,",
         "        skin_light_scale = direct_shadow;\n        lit += skin_transmission(in.world_pos, normalize(in.normal)) * lighting.light_color.rgb * lighting.light_dir.w;\n        lit += shade_pbr_f0(n, v, legacy_dir, lighting.light_color.rgb,"),
        ("            1.0 - shadow_factor,\n        ),\n    );",
         "            1.0 - shadow_factor,\n        ),\n        skin_light_out(skin_indirect + ibl_diffuse * indirect_shadow, base_color, in.curr_clip.w),\n    );"),
    ];
    let source = EDITS.iter().fold(skin.to_owned(), |source, (from, to)| {
        replace_once(&source, from, to)
    });
    let vec3 = |v: [f32; 3]| format!("vec3<f32>({:e}, {:e}, {:e})", v[0], v[1], v[2]);
    let transmission = match transmission {
        Some(t) => include_str!("../../shaders/common/skin_transmission.wgsl")
            .replace("SKIN_INV_LENGTH", &vec3(t.inv_length))
            .replace("SKIN_KM_A", &vec3(t.a))
            .replace("SKIN_KM_B", &vec3(t.b)),
        // (no character tiles, so no thickness)
        None => "fn skin_transmission(world_pos: vec3<f32>, geo_n: vec3<f32>) -> vec3<f32> { return vec3<f32>(0.0); }\n"
            .to_owned(),
    };
    // (and no height field of what lies over the skin: the forward guess as it was)
    let contact = if let Some(taps) = contact_taps {
        include_str!("../../shaders/common/skin_contact.wgsl").replace(
            "const SKIN_CONTACT_TAPS: i32 = 24;",
            &format!("const SKIN_CONTACT_TAPS: i32 = {taps};"),
        )
    } else {
        "fn skin_contact(world_pos: vec3<f32>, geo_n: vec3<f32>, frag_xy: vec2<f32>) -> vec2<f32> { return vec2<f32>(1.0, 1.0); }\nfn skin_indirect_shadow(shadow_factor: f32, contact: vec2<f32>) -> f32 { return indirect_shadow_factor(shadow_factor); }\n"
            .to_owned()
    };
    format!("{source}\n{transmission}\n{contact}")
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

    /// The scattering variant, with and without transmission (which needs the
    /// character tiles' bindings), parses and validates on every scene variant.
    #[test]
    fn the_scattering_variant_validates_on_every_scene_variant() {
        let transmission = crate::renderer::skin_scattering::Transmission {
            inv_length: [534.0, 6000.0, 12000.0],
            a: [1.025, 1.2215, 1.4005],
            b: [0.225, 0.7015, 0.9805],
        };
        for clustered in [false, true] {
            for virtual_shadows in [false, true] {
                let base = specialized_scene_shader_source_from(
                    mobile_shading::scene_shader(SCENE_SHADER),
                    clustered,
                    virtual_shadows,
                );
                let tiles = crate::character_shadows::scene_shader(&base);
                for (source, transmission, tiles, taps) in [
                    (base.to_string(), None, false, 24),
                    (tiles.clone(), None, true, 12),
                    (tiles, Some(transmission), true, 24),
                ] {
                    let skin = skin_scattering_shader_source(
                        &skin_shader_source(&source),
                        transmission,
                        tiles.then_some(taps),
                    );
                    assert!(skin.contains("@location(4) skin_light: vec4<f32>,"));
                    for code in [
                        skin.clone(),
                        layered_pbr_scene::strip_prepassed_discard(&skin),
                    ] {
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
