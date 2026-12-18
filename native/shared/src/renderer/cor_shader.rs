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
            nrm4 = vec4<f32>(cor_rotate(posed.rotation, nrm4l.xyz), 0.0);
            tan4 = vec4<f32>(cor_rotate(posed.rotation, tan4l.xyz), 0.0);
        }",
    );
}

// Keep the ABI struct intact for materials that construct it from instance attributes.
fn material_index(source: &mut String) {
    let tokens = super::material_pipeline::wgsl_tokens(source);
    let entry = tokens
        .windows(3)
        .position(|w| w == ["fn", "vs_main", "("])
        .unwrap();
    let args = &tokens[entry + 3..];
    let body = args.iter().position(|&s| s == "{").unwrap();
    let offset = |s: &str| s.as_ptr() as usize - source.as_ptr() as usize + 1;
    let open = offset(tokens[entry + 2]);
    let begin = offset(args[body]);
    let builtin = |parts: &[&str]| {
        parts
            .windows(6)
            .find(|w| w[..5] == ["@", "builtin", "(", "vertex_index", ")"])
            .map(|w| w[5].to_owned())
    };
    let existing = builtin(&args[..body]).or_else(|| {
        for arg in args[..body].windows(3).filter(|a| a[1] == ":") {
            if let Some(i) = tokens.windows(3).position(|w| w == ["struct", arg[2], "{"]) {
                let fields = &tokens[i + 3..];
                let end = fields.iter().position(|&s| s == "}")?;
                if let Some(field) = builtin(&fields[..end]) {
                    return Some(format!("{}.{field}", arg[0]));
                }
            }
        }
        None
    });
    let id = existing.as_deref().unwrap_or("cor_id");
    source.insert_str(begin, &format!("\n    cor_vertex_index = {id};\n"));
    if existing.is_none() {
        source.insert_str(open, "@builtin(vertex_index) cor_id: u32, ");
    }
    source.insert_str(0, "var<private> cor_vertex_index: u32;\n");
}

pub(super) fn specialize(base: &str) -> String {
    let mut source = base.to_owned();
    let (group, binding) = if base.contains("fn cs_skin(") {
        wrap(&mut source, "wp = ((m0 * pos)", "nrm) * w.w).xyz;", "
            let posed = cor_skin(i, pos.xyz, vec4<u32>(j0,j1,j2,j3), w, 0u, m0,m1,m2,m3);
            if (posed.position.w > 0.0) {
                wp = posed.position.xyz;
                wn = cor_rotate(posed.rotation, nrm.xyz);
                let tangent = cor_rotate(posed.rotation, vec3<f32>(src_v[s+20u], src_v[s+21u], src_v[s+22u]));
                dst_v[d+20u] = tangent.x;
                dst_v[d+21u] = tangent.y;
                dst_v[d+22u] = tangent.z;
                dst_v[d+23u] = src_v[s+23u];
            }");
        (0, 4)
    } else if base.contains("fn vs_main_scene(") {
        scene(&mut source);
        (3, 3)
    } else {
        let (input, v, p, start, end, group) = if base.contains("fn vs_shadow_skinned(") {
            (
                "ShadowVertexInput",
                "in",
                "pos",
                "pos = joints.matrices[j0]",
                "pos * in.weights.w;",
                1,
            )
        } else if base.contains("fn world_position_from_skinned(") {
            (
                "VertexInput",
                "vertex",
                "pos",
                "pos = joints.matrices[j0]",
                "pos * vertex.weights.w;",
                3,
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
        let mut call = CURRENT.replace("in.", &format!("{v}."));
        if v == "vertex" {
            material_index(&mut source);
            call = call
                .replace("vertex.position", "local_pos")
                .replace("vertex.vertex_index", "cor_vertex_index");
        } else {
            let anchor = format!("struct {input} {{");
            source = source.replacen(
                &anchor,
                &format!("{anchor}\n    @builtin(vertex_index) vertex_index: u32,"),
                1,
            );
        }
        wrap(
            &mut source,
            start,
            end,
            &format!("{call}\nif (posed.position.w > 0.0) {{ {p} = posed.position; }}"),
        );
        (group, 3)
    };
    format!(
        "@group({group}) @binding({binding}) var<storage, read> cor_centers: array<vec4<f32>>;
@group({group}) @binding({}) var<storage, read> cor_joints: array<CorPair>;
{COMMON}\n{source}",
        binding + 1
    )
}

#[cfg(test)]
#[test]
fn cor_shader_variants_validate() {
    use super::*;
    let check = |base: &str| {
        assert!(!base.contains("cor_skin("));
        let code = specialize(base);
        let module = naga::front::wgsl::parse_str(&code)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
    };
    for scene in mobile_shading::every_scene_shader(SCENE_SHADER) {
        check(&scene);
        let fabric = fabric_layer::fabric_shader_source(&scene, true, 2);
        check(&fabric);
        check(&layered_pbr_scene::strip_prepassed_discard(&fabric));
    }
    check(crate::shadows::SHADOW_SHADER_SKINNED);
    check(shaders::PT_SKIN_WGSL);
    for extra in ["", ", @builtin(vertex_index) id: u32"] {
        let abi = include_str!("../../shaders/material_abi.wgsl");
        check(&format!(
            "{abi}\n@vertex fn vs_main(v: VertexInput{extra}) -> @builtin(position) vec4<f32> {{
            return world_position_from_skinned(v.position, v, true);
        }}"
        ));
    }
    check(&strand_light::light_shader(SCENE_SHADER));
    check(&strand_light::hair_shader(SCENE_SHADER));
    for uv in [true, false] {
        check(&transmitted_shadows::transmitted_shadow_caster_shader_source(uv));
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
