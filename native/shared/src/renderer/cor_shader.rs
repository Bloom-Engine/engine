//! Specialize after the material and pass edits, so their anchors stay unchanged.
const COMMON: &str = include_str!("../../shaders/common/cor_skin.wgsl");

fn wrap(source: &mut String, start: &str, end: &str, replacement: &str) {
    let begin = source
        .find(start)
        .unwrap_or_else(|| panic!("missing CoR anchor {start}"));
    let stop = begin + source[begin..].find(end).expect("CoR blend end") + end.len();
    let code = format!("{replacement} else {{\n{}\n}}", &source[begin..stop]);
    source.replace_range(begin..stop, &code);
}

const CURRENT: &str =
    "let posed = cor_skin(in.vertex_index, in.position, vec4<u32>(j0,j1,j2,j3), in.weights, 0u,
    joints.matrices[j0], joints.matrices[j1], joints.matrices[j2], joints.matrices[j3]);";

fn scene(source: &mut String) {
    wrap(
        source,
        "world4 = joints.matrices[j0]",
        "pos4l * in.weights.w;",
        &format!("{CURRENT}\nif (posed.position.w > 0.0) {{ world4 = posed.position; }}"),
    );
    wrap(source, "prev_world4 = joints_prev.matrices[j0]", "prev_pos4l * in.weights.w;", "
        let prior = cor_skin(in.vertex_index, prev_pos4l.xyz, vec4<u32>(j0,j1,j2,j3), in.weights, 1u,
            joints_prev.matrices[j0], joints_prev.matrices[j1], joints_prev.matrices[j2], joints_prev.matrices[j3]);
        if (prior.position.w > 0.0) { prev_world4 = prior.position; }");
    wrap(
        source,
        "nrm4 = joints.matrices[j0]",
        "tan4l * in.weights.w;",
        "
        if (posed.position.w > 0.0) {
            nrm4 = vec4<f32>(posed.scale * cor_rotate(posed.rotation, nrm4l.xyz), 0.0);
            tan4 = vec4<f32>(cor_rotate(posed.rotation, tan4l.xyz), 0.0);
        }",
    );
}

#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Scene,
    Shadow,
    Transmitted,
    Ray,
    MaterialPose,
}

fn declarations(group: u32, binding: u32) -> String {
    format!(
        "
@group({group}) @binding({binding}) var<storage, read> cor_centers: array<vec4<f32>>;
@group({group}) @binding({}) var<storage, read> cor_joints: array<CorPair>;
{COMMON}",
        binding + 1
    )
}

// The ABI can be constructed by a material. Leave its fields alone.
pub(super) fn material(base: &str) -> Option<String> {
    #[cfg(test)]
    super::cor_skin::count(5);
    use super::material_pipeline::wgsl_tokens;
    let module = naga::front::wgsl::parse_str(base).ok()?;
    let entry = module.entry_points.iter().find(|e| e.name == "vs_main")?;
    let vertex_index = |b: &Option<naga::Binding>| {
        matches!(b, Some(naga::Binding::BuiltIn(naga::BuiltIn::VertexIndex)))
    };
    let existing = entry.function.arguments.iter().find_map(|arg| {
        let name = arg.name.as_ref()?;
        if vertex_index(&arg.binding) {
            return Some(name.clone());
        }
        if let naga::TypeInner::Struct { members, .. } = &module.types[arg.ty].inner {
            let field = members.iter().find(|f| vertex_index(&f.binding))?;
            return Some(format!("{name}.{}", field.name.as_ref()?));
        }
        None
    });
    let tokens = wgsl_tokens(base);
    let at = |s: &str| s.as_ptr() as usize - base.as_ptr() as usize;
    let function = |name: &str| tokens.windows(3).position(|w| w == ["fn", name, "("]);
    let vs = function("vs_main")?;
    let body = tokens[vs..].iter().find(|&&s| s == "{")?;
    let helper = &tokens[function("world_position_from_skinned")?..];
    let begin = helper
        .windows(7)
        .position(|w| w == ["pos", "=", "joints", ".", "matrices", "[", "j0"])?;
    let end = helper[begin..].iter().find(|&&s| s == ";")?;
    let range = at(helper[begin])..at(end) + 1;
    let mut prefix = "bloomCor".to_string();
    while base.contains(&prefix) {
        prefix.push('X');
    }
    let id = existing.clone().unwrap_or_else(|| format!("{prefix}Id"));
    let call = CURRENT
        .replace("in.position", "local_pos")
        .replace("in.weights", "vertex.weights")
        .replace("in.vertex_index", "cor_vertex_index")
        .replace("posed", "cor_posed");
    let rename = |s: &str| {
        s.replace("Cor", &format!("{prefix}Type"))
            .replace("cor_", &format!("{prefix}_"))
    };
    let mut edits = vec![
        (
            range.clone(),
            format!(
                "{} else {{ {} }}",
                rename(&format!(
                    "{call} if (cor_posed.position.w > 0.0) {{ pos = cor_posed.position; }}"
                )),
                &base[range]
            ),
        ),
        (
            at(body) + 1..at(body) + 1,
            format!(" {prefix}_vertex_index = {id}; "),
        ),
    ];
    if existing.is_none() {
        let open = at(tokens[vs + 2]) + 1;
        edits.push((open..open, format!("@builtin(vertex_index) {id}: u32, ")));
    }
    edits.sort_by_key(|e| std::cmp::Reverse(e.0.start));
    let mut source = base.to_owned();
    for (range, replacement) in edits {
        source.replace_range(range, &replacement);
    }
    // Append declarations so module directives still come first.
    source.push_str(&rename(&format!(
        "\nvar<private> cor_vertex_index: u32;{}",
        declarations(3, 3)
    )));
    let module = naga::front::wgsl::parse_str(&source).ok()?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .ok()?;
    Some(source)
}

pub(super) fn specialize(base: &str, kind: Kind) -> String {
    #[cfg(test)]
    super::cor_skin::count(5);
    let mut source = base.to_owned();
    let (group, binding) = match kind {
        Kind::Ray | Kind::MaterialPose => {
            source = source
                .replace(
                    "var wp: vec3<f32>;",
                    "
                var wp: vec3<f32>;
                let t=vec4<f32>(src_v[s+20u],src_v[s+21u],src_v[s+22u],0.0);
                var wt:vec3<f32>;",
                )
                .replace(
                    "wn = (sp.model * nrm).xyz;",
                    "wn = (sp.model * nrm).xyz; wt = (sp.model * t).xyz;",
                )
                .replace(
                    "let ln = length(wn);",
                    "
                let l2 = dot(wt,wt);
                let tangent = select(vec3<f32>(0.0), wt * inverseSqrt(max(l2,1e-20)), l2 > 1e-8);
                dst_v[d+20u]=tangent.x;
                dst_v[d+21u]=tangent.y;
                dst_v[d+22u]=tangent.z;
                dst_v[d+23u]=src_v[s+23u];
                let ln = length(wn);",
                )
                .replace(
                    "nrm) * w.w).xyz;",
                    "nrm) * w.w).xyz;
                wt = ((m0*t)*w.x + (m1*t)*w.y + (m2*t)*w.z + (m3*t)*w.w).xyz;",
                );
            wrap(
                &mut source,
                "wp = ((m0 * pos)",
                "(m3*t)*w.w).xyz;",
                "
                let posed = cor_skin(i, pos.xyz, vec4<u32>(j0,j1,j2,j3), w, 0u, m0,m1,m2,m3);
                if (posed.position.w > 0.0) {
                    wp = posed.position.xyz;
                    wn = cor_rotate(posed.rotation, nrm.xyz);
                    wt = cor_rotate(posed.rotation, t.xyz);
                }",
            );
            if matches!(kind, Kind::MaterialPose) {
                // Leave unweighted vertices for the material's own model transform.
                let start = source.find("let l2 = dot(wt,wt);").unwrap();
                let end = source.rfind('}').unwrap();
                source.replace_range(
                    start..end,
                    "
                    for (var k = 0u; k < 24u; k++) { dst_v[d+k] = src_v[s+k]; }
                    let sum = dot(w,vec4<f32>(1.0));
                    if (sum > 0.01) {
                        dst_v[d] = wp.x / sum;
                        dst_v[d+1u] = wp.y / sum;
                        dst_v[d+2u] = wp.z / sum;
                    }
                ",
                );
            }
            (0, 4)
        }
        Kind::Scene => {
            scene(&mut source);
            (3, 3)
        }
        Kind::Shadow | Kind::Transmitted => {
            let (input, v, p, start, end, group) = if matches!(kind, Kind::Shadow) {
                (
                    "ShadowVertexInput",
                    "in",
                    "pos",
                    "pos = joints.matrices[j0]",
                    "pos * in.weights.w;",
                    1,
                )
            } else {
                (
                    "VertexIn",
                    "v",
                    "world",
                    "world =\n            joints.matrices[j0]",
                    "local * v.weights.w;",
                    3,
                )
            };
            let call = CURRENT.replace("in.", &format!("{v}."));
            let anchor = format!("struct {input} {{");
            source = source.replacen(
                &anchor,
                &format!("{anchor}\n    @builtin(vertex_index) vertex_index: u32,"),
                1,
            );
            wrap(
                &mut source,
                start,
                end,
                &format!("{call}\nif (posed.position.w > 0.0) {{ {p} = posed.position; }}"),
            );
            (group, 3)
        }
    };
    source.push_str(&declarations(group, binding));
    source
}

#[cfg(test)]
#[test]
fn cor_shader_variants_validate() {
    use super::*;
    let validate = |base: &str, kind| {
        assert!(!base.contains("cor_skin("));
        let code = specialize(base, kind);
        let module = naga::front::wgsl::parse_str(&code)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
    };
    let check = |base: &str| validate(base, Kind::Scene);
    for scene in mobile_shading::every_scene_shader(SCENE_SHADER) {
        check(&scene);
        let fabric = fabric_layer::fabric_shader_source(&scene, true, 2);
        check(&fabric);
        check(&layered_pbr_scene::strip_prepassed_discard(&fabric));
    }
    validate(crate::shadows::SHADOW_SHADER_SKINNED, Kind::Shadow);
    let masked = crate::shadows::skinned_cutout_shader();
    assert!(masked.contains("in.uv, in.color.a") && masked.contains("discard;"));
    validate(&masked, Kind::Shadow);
    validate(shaders::PT_SKIN_WGSL, Kind::Ray);
    for extra in ["", ", @builtin(vertex_index) id: u32"] {
        let abi = include_str!("../../shaders/material_abi.wgsl");
        material(&format!(
            "diagnostic(off, derivative_uniformity);\n// fn cs_skin( \n/* pos = joints.matrices[j0] */\nconst cor_id=1u; const bloomCorId=0u;\n{abi}\n@vertex fn vs_main(v: VertexInput{extra}) -> @builtin(position) vec4<f32> {{
            return world_position_from_skinned(v.position, v, true);
        }}"
        )).expect("valid custom shader");
    }
    let profile = skin_profile::skin_shader_source(SCENE_SHADER);
    check(&profile);
    let code = specialize(&profile, Kind::Scene);
    assert!(code.contains("nrm4 = vec4<f32>(posed.scale * cor_rotate("));
    assert!(code.contains("in.skin_weight.y / max(length(nrm4.xyz)"));
    check(&strand_light::light_shader(SCENE_SHADER));
    check(&strand_light::hair_shader(SCENE_SHADER));
    for uv in [true, false] {
        validate(
            &transmitted_shadows::transmitted_shadow_caster_shader_source(uv),
            Kind::Transmitted,
        );
        let layered = layered_pbr_scene::scene_layered_shader_source(SCENE_SHADER, uv);
        check(&layered);
        check(&shaders::scene_weighted_transparency_shader_source(
            &layered,
        ));
        check(&temporal_reactive::scene_transparent_reactive_shader_source(&layered));
        for web in [true, false] {
            check(&shaders::scene_refractive_shader_source(
                SCENE_SHADER,
                web,
                false,
                uv,
            ));
        }
    }
}
