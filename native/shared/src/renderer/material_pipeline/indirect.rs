//! The scene's lighting block for custom materials: one more binding in the view group, only for
//! materials that include `common/indirect_light.wgsl`. It is the block the built-in material
//! reads, so nothing is uploaded or copied for them, and it holds nothing of the view: a planar
//! probe, a split view and the shadow pass bind the same one.

use super::{entry_ubo, gpu, view_entries, MaterialAbiLayouts, MaterialCompileError};

/// `common/indirect_light.wgsl` as the include preprocessor marks it in the expanded source.
const INCLUDED: &str = "// --- begin include: common/indirect_light.wgsl ---";

/// Free in every view layout (`view_entries`); `common/indirect_light.wgsl` declares it.
pub(in crate::renderer) const LIGHTING_BINDING: u32 = 19;

/// Which of the view layouts a material is compiled for.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(in crate::renderer) struct ViewKind {
    pub impulse: bool,
    pub indirect: bool,
}

/// The view layouts with the lighting block, made for the first material that reads it.
pub(in crate::renderer) struct IndirectViews {
    pub ordinary: gpu::BindGroupLayout,
    pub impulse: gpu::BindGroupLayout,
}

pub(super) fn reads_indirect(expanded: &str) -> bool {
    expanded.lines().any(|line| line == INCLUDED)
}

pub(super) fn entry() -> gpu::BindGroupLayoutEntry {
    entry_ubo(
        LIGHTING_BINDING,
        gpu::ShaderStages::VERTEX | gpu::ShaderStages::FRAGMENT,
    )
}

impl MaterialAbiLayouts {
    /// The view layout of a material that reads the lighting block.
    pub(super) fn indirect_view(
        &self,
        device: &gpu::Device,
        impulse: bool,
    ) -> Result<&gpu::BindGroupLayout, MaterialCompileError> {
        if self.lighting.is_none() {
            return Err(MaterialCompileError::Wgpu(
                "common/indirect_light.wgsl needs the renderer's lighting block".into(),
            ));
        }
        let views = self.indirect.get_or_init(|| {
            let create = |impulse| {
                let mut entries = view_entries(impulse, self.shadows);
                entries.push(entry());
                device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                    label: Some("abi_per_view_indirect"),
                    entries: &entries,
                })
            };
            IndirectViews {
                ordinary: create(false),
                impulse: create(true),
            }
        });
        Ok(if impulse {
            &views.impulse
        } else {
            &views.ordinary
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use crate::renderer::{shaders::SCENE_SHADER, types::LightingUniforms};
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    const EVERY_COMMON_FILE: &str = r#"
#include "common/pbr.wgsl"
#include "common/shadows.wgsl"
#include "common/fog.wgsl"
#include "common/tonemap.wgsl"
#include "common/sky.wgsl"
#include "common/clouds.wgsl"
#include "common/instance_lod.wgsl"
#include "common/grass_ground.wgsl"
#include "common/local_shadows.wgsl"
"#;

    fn source(impulse: bool, scene: bool, instanced: bool) -> String {
        let at = if instanced {
            ", @location(7) at: vec3<f32>"
        } else {
            ""
        };
        let root = if instanced { "at" } else { "draw.model[3].xyz" };
        let push = if impulse {
            "impulse_at(root.xz)"
        } else {
            "0.0"
        };
        let behind = if scene {
            "textureSampleLevel(scene_color_tex, scene_color_samp, vec2<f32>(0.5), 0.0).rgb"
        } else {
            "vec3<f32>(0.0)"
        };
        format!(
            "#include \"material_abi.wgsl\"
#include \"common/indirect_light.wgsl\"{EVERY_COMMON_FILE}
struct VsOut {{
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) vertex_light: vec3<f32>,
}};
@vertex fn vs_main(in: VertexInput{at}) -> VsOut {{
  let root = {root};
  let world = in.position + root + {push};
  return VsOut(view.view_proj * vec4<f32>(world, 1.0), world,
    indirect_diffuse_irradiance(world, in.normal));
}}
@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {{
  let n = vec3<f32>(0.0, 1.0, 0.0);
  let sun = sample_sun_shadow_n(in.world, n);
  let env = sample_env_diffuse(n) * indirect_shadow_factor(sun);
  let leaf = indirect_diffuse_irradiance_both_sides(in.world, n);
  let light = indirect_diffuse_irradiance(in.world, n) + leaf.front + leaf.back;
  return vec4<f32>(light + in.vertex_light + env + {behind}, 1.0);
}}"
        )
    }

    fn each_shadows() -> [Shadows; 4] {
        [(false, false), (false, true), (true, false), (true, true)]
            .map(|(vsm, local)| Shadows { vsm, local })
    }

    fn module(source: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        // (unpack2x16float is core WGSL; naga has a flag for it because of Mesa's software Vulkan)
        let core = Capabilities::SHADER_FLOAT16_IN_FLOAT32;
        Validator::new(ValidationFlags::all(), core)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        module
    }

    /// Every combination that compiles today, beside every common file.
    #[test]
    fn the_include_validates_in_every_combination() {
        for shadows in each_shadows() {
            for (impulse, scene) in [(false, false), (true, false), (false, true)] {
                for instanced in [false, true] {
                    let source = source(impulse, scene, instanced);
                    let expanded =
                        expand_for("lit", &[("lit", &source)], impulse, scene, shadows).unwrap();
                    assert!(reads_indirect(&expanded));
                    let module = module(&expanded);
                    // One declaration each for the group's bindings: none is taken twice.
                    let mut bindings: Vec<_> = module
                        .global_variables
                        .iter()
                        .filter_map(|(_, global)| global.binding)
                        .map(|b| (b.group, b.binding))
                        .collect();
                    let declared = bindings.len();
                    bindings.sort_unstable();
                    bindings.dedup();
                    assert_eq!(bindings.len(), declared, "{impulse} {scene}");
                    assert!(bindings.contains(&(1, LIGHTING_BINDING)));
                }
            }
        }
    }

    /// The block the shader reads is the block the renderer uploads.
    #[test]
    fn the_lighting_block_has_the_uploaded_layout() {
        let source = source(false, false, false);
        let shadows = Shadows {
            vsm: false,
            local: false,
        };
        let expanded = expand_for("lit", &[("lit", &source)], false, false, shadows).unwrap();
        for module in [module(&expanded), module(SCENE_SHADER)] {
            let members = module
                .types
                .iter()
                .find_map(|(_, ty)| match &ty.inner {
                    naga::TypeInner::Struct { members, span }
                        if ty.name.as_deref() == Some("Lighting") =>
                    {
                        assert_eq!(*span as usize, std::mem::size_of::<LightingUniforms>());
                        // What every device has to bind at once (WebGPU's guarantee).
                        assert!(*span <= 64 << 10, "{span}");
                        Some(members.clone())
                    }
                    _ => None,
                })
                .expect("the lighting block");
            macro_rules! same_place {
                ($($field:ident),*) => {$(
                    let member = members
                        .iter()
                        .find(|m| m.name.as_deref() == Some(stringify!($field)))
                        .expect(stringify!($field));
                    assert_eq!(
                        member.offset as usize,
                        std::mem::offset_of!(LightingUniforms, $field),
                        stringify!($field)
                    );
                )*};
            }
            same_place!(
                ambient,
                light_dir,
                probe_origin,
                probe_step,
                probe_sh,
                bounce,
                bounce_terms,
                bounce_origin,
                bounce_cells,
                specular_history,
                irradiance_state,
                irradiance_boxes,
                irradiance_validity,
                irradiance_probes
            );
        }
    }

    /// The built-in material has the maths from the shared file and no copy of it.
    #[test]
    fn the_built_in_material_shares_the_source() {
        let shared = include_str!("../../../shaders/common/indirect_diffuse.wgsl");
        assert!(SCENE_SHADER.contains(shared));
        assert!(SCENE_SHADER.contains(include_str!("../../../shaders/common/lighting_block.wgsl")));
        for shading in [
            SCENE_SHADER,
            include_str!("../shaders/scene_mobile.wgsl"),
            include_str!("../shaders/scene_lowtier.wgsl"),
        ] {
            assert!(
                shading.contains("let indirect_shadow = indirect_shadow_factor(shadow_factor);")
            );
        }
        for name in [
            "irradiance_grid",
            "irradiance_box",
            "indirect_irradiance",
            "bounce_irradiance",
            "indirect_shadow_factor",
            "traced_light_carries_diffuse",
        ] {
            let definition = format!("fn {name}(");
            assert_eq!(SCENE_SHADER.matches(&definition).count(), 1, "{name}");
        }
    }

    #[test]
    fn a_material_without_the_include_keeps_its_layout() {
        let minimal = "#include \"material_abi.wgsl\"\n#include \"common/pbr.wgsl\"\n\
                       // common/indirect_light.wgsl is only named here";
        for impulse in [false, true] {
            let mut bindings: Vec<u32> = (0..=9).collect();
            if impulse {
                bindings.extend([10, 11, 17, 18]);
            }
            for shadows in each_shadows() {
                let expanded =
                    expand_for("plain", &[("plain", minimal)], impulse, false, shadows).unwrap();
                assert!(!reads_indirect(&expanded));
                assert!(!expanded.contains("struct Lighting"));
                assert!(!expanded.contains("@group(1) @binding(19)"));

                let mut expected = bindings.clone();
                if shadows.vsm {
                    expected.extend(if impulse { [15, 16, 12] } else { [10, 11, 12] });
                }
                let entries = view_entries(impulse, shadows);
                let actual: Vec<u32> = entries.iter().map(|e| e.binding).collect();
                assert_eq!(actual[..expected.len()], expected[..]);
                // (the rest is the local light shadows' own)
                assert_eq!(actual.len() > expected.len(), shadows.local);
                assert!(!actual.contains(&LIGHTING_BINDING));
            }
        }
    }

    /// One uniform buffer more a stage: within the 12 that WebGPU and Vulkan guarantee with
    /// every shadow path and the impulse field on. Past a device's limit the message names it.
    #[test]
    fn the_lighting_block_fits_the_guaranteed_limits() {
        for shadows in each_shadows() {
            for (impulse, scene) in [(false, false), (true, false), (false, true)] {
                let kind = ViewKind {
                    impulse,
                    indirect: true,
                };
                let frame = [entry_ubo(
                    0,
                    gpu::ShaderStages::VERTEX | gpu::ShaderStages::FRAGMENT,
                )];
                let mut counts = Counts::from_groups(&[
                    &frame,
                    &view_entries(impulse, shadows),
                    &material_entries(),
                    &draw_entries(),
                    &[entry()],
                ]);
                if scene {
                    counts.add(&scene_entries(0));
                }
                // (textures are the shadow paths' and the scene inputs' affair, as before)
                let mut limits = gpu::Limits {
                    max_sampled_textures_per_shader_stage: 32,
                    max_uniform_buffers_per_shader_stage: 12,
                    ..Default::default()
                };
                counts.check(&limits, shadows, kind, scene, false).unwrap();
                limits.max_uniform_buffers_per_shader_stage = 5;
                let Err(MaterialCompileError::ResourceLimit(message)) =
                    counts.check(&limits, shadows, kind, scene, false)
                else {
                    panic!("no error past the limit");
                };
                assert!(message.contains("indirect light"), "{message}");
            }
        }
    }
}
