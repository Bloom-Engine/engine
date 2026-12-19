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
                        entry_point: Some("fs_main"),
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
    let f = find(&["fn", "fs_main", "("])?;
    let body = f + ts[f..].iter().position(|&t| t == "{")?;
    let mut edits = vec![(offset(v), offset(v + 2), String::new())];
    let (fields, values, position) = match &module.types[result.ty].inner {
        TypeInner::Struct { members, .. } => {
            let name = module.types[result.ty].name.as_ref()?;
            let start = find(&["struct", name, "{"])? + 3;
            let end = start + ts[start..].iter().position(|&t| t == "}")?;
            let fields = &src[offset(start)..offset(end)];
            let mut values = String::new();
            let mut position = None;
            for m in members {
                let field = m.name.as_ref()?;
                values.push_str(&format!("v.{field},"));
                match m.binding {
                    Some(Binding::BuiltIn(BuiltIn::Position { .. })) => position = Some(field),
                    Some(Binding::Location { location, .. }) if location < 12 => {}
                    _ => return None,
                }
            }
            let arg = fs.arguments.first()?;
            if arg.ty != result.ty {
                return None;
            }
            (
                format!("{fields}{}", if ts[end - 1] == "," { "" } else { "," }),
                values,
                format!("{}.{}", arg.name.as_ref()?, position?),
            )
        }
        _ if matches!(
            result.binding,
            Some(Binding::BuiltIn(BuiltIn::Position { .. }))
        ) && fs.arguments.is_empty() =>
        {
            let arrow = v + ts[v..].iter().position(|&t| t == "->")?;
            let end = arrow + ts[arrow..].iter().position(|&t| t == "{")?;
            edits.push((offset(arrow + 1), offset(end), "vec4<f32>".into()));
            (
                "@builtin(position) clip:vec4<f32>,".into(),
                "v,".into(),
                "bloom_coord".into(),
            )
        }
        _ => return None,
    };
    let coord = if fs.arguments.is_empty() {
        "@builtin(position) bloom_coord:vec4<f32>"
    } else {
        ""
    };
    edits.push((
        offset(f + 3),
        offset(f + 3),
        format!("@location(12) @interpolate(flat) bloom_cut:u32,{coord}"),
    ));
    edits.push((
        offset(body) + 1,
        offset(body) + 1,
        format!("if !bloom_keep_mesh({position}.xy,bloom_cut) {{discard;}}"),
    ));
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
