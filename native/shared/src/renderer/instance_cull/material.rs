//! A camera-only material variant. Leave the authored shader and its shadow
//! and reflection pipelines alone. Only specialize the usual material ABI:
//! one vertex input struct and a shared varyings struct (or position alone).
use crate::gpu;
use crate::renderer::{
    cor_pipeline,
    material_pipeline::{expand_material_source, wgsl_tokens, Bucket, MaterialPipeline},
    skin_scattering,
    types::{InstanceData3D, Vertex3D},
    vertex_formats::MeshPipelinePair,
    DEPTH_FORMAT,
};
use std::sync::OnceLock;

pub(crate) struct Recipe {
    source: String,
    compact: bool,
    compiled: OnceLock<Option<MeshPipelinePair>>,
}

impl Recipe {
    pub(crate) fn new(user: Option<&str>, expanded: &str) -> Self {
        Self {
            source: user.unwrap_or(expanded).to_owned(),
            compact: user.is_some(),
            compiled: OnceLock::new(),
        }
    }
}
pub(super) fn prepare(mat: &MaterialPipeline, device: &gpu::Device) -> bool {
    let Some(recipe) = mat.split.as_ref() else {
        return false;
    };
    recipe
        .compiled
        .get_or_init(|| {
            let layout = &mat.shadow_recipe.as_ref()?.layout;
            let expanded;
            let source = if recipe.compact {
                expanded = expand_material_source(
                    "__user_material.wgsl",
                    &[("__user_material.wgsl", &recipe.source)],
                    false,
                    false,
                )
                .ok()?;
                &expanded
            } else {
                &recipe.source
            };
            let code = variant(source)?;
            let shader = cor_pipeline::shader(
                device,
                None,
                gpu::ShaderModuleDescriptor {
                    label: Some("split material"),
                    source: gpu::ShaderSource::Wgsl(code.into()),
                },
            );
            let mut targets = skin_scattering::main_pass_targets(None);
            if cfg!(lean_mrt) {
                targets[1] = None;
                targets[3] = None;
            }
            Some(MeshPipelinePair::new(
                device,
                &shader,
                layout,
                &gpu::RenderPipelineDescriptor {
                    label: Some("split material"),
                    layout: Some(layout),
                    vertex: gpu::VertexState {
                        module: &shader,
                        entry_point: Some("bloom_split_vs"),
                        buffers: &[
                            Vertex3D::desc(),
                            InstanceData3D::desc(),
                            super::fade_layout(),
                        ],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(gpu::FragmentState {
                        module: &shader,
                        entry_point: Some("bloom_split_fs"),
                        targets: &targets,
                        compilation_options: Default::default(),
                    }),
                    primitive: gpu::PrimitiveState {
                        cull_mode: (mat.bucket != Bucket::Cutout).then_some(gpu::Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: Some(gpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(gpu::CompareFunction::Less),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                },
            ))
        })
        .is_some()
}
pub(crate) fn pipeline(mat: &MaterialPipeline) -> &MeshPipelinePair {
    mat.split
        .as_ref()
        .and_then(|r| r.compiled.get()?.as_ref())
        .expect("split prepared before culling")
}

fn variant(src: &str) -> Option<String> {
    use naga::{Binding, BuiltIn, TypeInner};
    let module = naga::front::wgsl::parse_str(src).ok()?;
    let entry = |name: &str| {
        module
            .entry_points
            .iter()
            .find(|e| e.name == name)
            .map(|e| &e.function)
    };
    let vs = entry("vs_main")?;
    let fs = entry("fs_main")?;
    let [input] = vs.arguments.as_slice() else {
        return None;
    };
    let TypeInner::Struct { members, .. } = &module.types[input.ty].inner else {
        return None;
    };
    // The quad uses the standard position, yaw and uniform scale.
    for index in 7..=9 {
        if !members
            .iter()
            .any(|m| matches!(m.binding,Some(Binding::Location{location,..}) if location==index))
        {
            return None;
        }
    }
    let input = module.types[input.ty].name.as_ref()?;
    let result = vs.result.as_ref()?;
    let ts = wgsl_tokens(src);
    let find = |pat: &[&str]| ts.windows(pat.len()).position(|w| w == pat);
    let offset = |i: usize| ts[i].as_ptr() as usize - src.as_ptr() as usize;
    let v = find(&["@", "vertex", "fn", "vs_main"])?;
    let f = find(&["@", "fragment", "fn", "fs_main", "("])?;
    let body = f + ts[f..].iter().position(|&t| t == "{")?;
    let arrow = f + ts[f..body].iter().position(|&t| t == "->")?;
    fs.result.as_ref()?;
    // The material's own fs_main stays as authored, minus its stage: the split
    // test runs after it, in a wrapper, so it is not ahead of the material's
    // own discards (a Metal compiler loses those when one comes first).
    let ret = src[offset(arrow + 1)..offset(body)].trim();
    let mut edits = vec![
        (offset(v), offset(v + 2), String::new()),
        (offset(f), offset(f + 2), String::new()),
    ];
    // How the wrapper takes and passes on the fragment inputs.
    let mut params = String::new();
    let mut args = Vec::new();
    let mut has_struct = false;
    let mut coord = None;
    for (i, a) in fs.arguments.iter().enumerate() {
        if a.ty == result.ty && a.binding.is_none() {
            if has_struct {
                return None;
            }
            has_struct = true;
            args.push(None);
            continue;
        }
        let (builtin, ty) = match a.binding {
            Some(Binding::BuiltIn(BuiltIn::FrontFacing)) => ("front_facing", "bool"),
            Some(Binding::BuiltIn(BuiltIn::SampleIndex)) => ("sample_index", "u32"),
            Some(Binding::BuiltIn(BuiltIn::SampleMask)) => ("sample_mask", "u32"),
            Some(Binding::BuiltIn(BuiltIn::PrimitiveIndex)) => ("primitive_index", "u32"),
            Some(Binding::BuiltIn(BuiltIn::Position { .. })) => ("position", "vec4<f32>"),
            _ => return None,
        };
        if builtin == "position" {
            coord = Some(format!("bloom_arg{i}"));
        }
        params.push_str(&format!(",@builtin({builtin}) bloom_arg{i}:{ty}"));
        args.push(Some(format!("bloom_arg{i}")));
    }
    let (fields, values, position, whole) = match &module.types[result.ty].inner {
        TypeInner::Struct { members, .. } if has_struct => {
            if coord.is_some() {
                return None;
            }
            let name = module.types[result.ty].name.as_ref()?;
            let start = find(&["struct", name, "{"])? + 3;
            let end = start + ts[start..].iter().position(|&t| t == "}")?;
            let fields = &src[offset(start)..offset(end)];
            let mut values = String::new();
            let mut position = None;
            let mut rebuilt = String::new();
            for m in members {
                let field = m.name.as_ref()?;
                values.push_str(&format!("v.{field},"));
                rebuilt.push_str(&format!("bloom_in.{field},"));
                match m.binding {
                    Some(Binding::BuiltIn(BuiltIn::Position { .. })) => position = Some(field),
                    Some(Binding::Location { location, .. }) if location < 12 => {}
                    _ => return None,
                }
            }
            (
                format!("{fields}{}", if ts[end - 1] == "," { "" } else { "," }),
                values,
                format!("bloom_in.{}", position?),
                Some(format!("{name}({rebuilt})")),
            )
        }
        _ if !has_struct
            && matches!(
                result.binding,
                Some(Binding::BuiltIn(BuiltIn::Position { .. }))
            ) =>
        {
            let vs_arrow = v + ts[v..].iter().position(|&t| t == "->")?;
            let end = vs_arrow + ts[vs_arrow..].iter().position(|&t| t == "{")?;
            edits.push((offset(vs_arrow + 1), offset(end), "vec4<f32>".into()));
            if coord.is_none() {
                params.push_str(",@builtin(position) bloom_coord:vec4<f32>");
                coord = Some("bloom_coord".into());
            }
            (
                "@builtin(position) clip:vec4<f32>,".into(),
                "v,".into(),
                coord?,
                None,
            )
        }
        _ => return None,
    };
    let call: Vec<String> = args
        .into_iter()
        .map(|a| a.or_else(|| whole.clone()))
        .collect::<Option<_>>()?;
    let call = call.join(",");
    let wrapper_in = if has_struct {
        "bloom_in:BloomSplitOut"
    } else {
        "@location(12) @interpolate(flat) bloom_cut:u32"
    };
    let cut = if has_struct {
        "bloom_in.cut"
    } else {
        "bloom_cut"
    };
    edits.sort_by_key(|e| e.0);
    let mut out = src.to_owned();
    for (a, b, text) in edits.into_iter().rev() {
        out.replace_range(a..b, &text);
    }
    out.push_str(include_str!("dither.wgsl"));
    out.push_str(&format!(
        r#"
struct BloomSplitOut {{
    {fields}
    @location(12) @interpolate(flat) cut:u32,
}}
@vertex fn bloom_split_vs(input:{input}, @location(12) cut:f32)->BloomSplitOut {{
    let v=vs_main(input);
    return BloomSplitOut({values}u32(cut));
}}
@fragment fn bloom_split_fs({wrapper_in}{params})->{ret} {{
    let bloom_out=fs_main({call});
    if !bloom_keep_mesh({position}.xy,{cut}) {{discard;}}
    return bloom_out;
}}"#
    ));
    let module = naga::front::wgsl::parse_str(&out).ok()?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .ok()?;
    Some(out)
}
