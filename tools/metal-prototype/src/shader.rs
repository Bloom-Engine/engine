//! WGSL to MSL with naga, then each bind group's arguments gathered into one
//! argument buffer. naga itself only writes direct bindings.

use naga::back::msl;
use std::collections::BTreeMap;

/// Where group N's argument buffer is bound. Vertex data comes after them.
pub const GROUPS: u8 = 4;
pub const SIZES_SLOT: u8 = 29;
pub const IMMEDIATES_SLOT: u8 = 28;

pub struct Entry {
    pub name: String,
    pub stage: naga::ShaderStage,
    pub source: String,
    /// Per group, the bindings in it in `id` order. Empty for a direct group.
    pub groups: BTreeMap<u32, Vec<u32>>,
    pub direct_groups: Vec<u32>,
    pub sizes_buffer: bool,
}

pub fn parse(wgsl: &str) -> Result<(naga::Module, naga::valid::ModuleInfo), String> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| e.emit_to_string(wgsl))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| format!("{e:?}"))?;
    Ok((module, info))
}

/// Groups a tier 1 argument buffer cannot hold: writable textures and arrays.
fn direct_group(module: &naga::Module, var: &naga::GlobalVariable) -> bool {
    use naga::TypeInner as T;
    matches!(
        module.types[var.ty].inner,
        T::Image {
            class: naga::ImageClass::Storage { .. },
            ..
        } | T::BindingArray { .. }
            | T::AccelerationStructure { .. }
    )
}

pub fn translate(wgsl: &str, argument_buffers: bool) -> Result<Vec<Entry>, String> {
    let (module, info) = parse(wgsl)?;
    let (module, info) = naga::back::pipeline_constants::process_overrides(
        &module,
        &info,
        None,
        &Default::default(),
    )
    .map_err(|e| format!("overrides: {e}"))?;
    let (module, info) = (module.into_owned(), info.into_owned());
    let mut out = Vec::new();
    for (index, ep) in module.entry_points.iter().enumerate() {
        let used = info.get_entry_point(index);
        let mut map = msl::BindingMap::default();
        let mut direct = Vec::new();
        let mut vars = Vec::new();
        let mut unused = Vec::new();
        for (handle, var) in module.global_variables.iter() {
            let Some(binding) = var.binding else { continue };
            if direct_group(&module, var) && !direct.contains(&binding.group) {
                direct.push(binding.group);
            }
            if !used[handle].is_empty() {
                vars.push((binding, var));
            } else {
                let ty = match module.types[var.ty].inner {
                    naga::TypeInner::Image { .. } => "metal::texture2d<float>",
                    naga::TypeInner::Sampler { .. } => "metal::sampler",
                    _ => "constant void*",
                };
                unused.push((binding.group, binding.binding, ty));
            }
        }
        vars.sort_by_key(|(b, _)| (b.group, b.binding));
        // One number per binding and kind is enough to find it again below.
        let (mut buffers, mut textures, mut samplers) = (GROUPS, 0, 0);
        for (binding, var) in &vars {
            let mut target = msl::BindTarget::default();
            match module.types[var.ty].inner {
                naga::TypeInner::Image { class, .. } => {
                    target.texture = Some(textures);
                    textures += 1;
                    target.mutable = matches!(class, naga::ImageClass::Storage { access, .. }
                        if access.contains(naga::StorageAccess::STORE));
                }
                naga::TypeInner::Sampler { .. } => {
                    target.sampler = Some(msl::BindSamplerTarget::Resource(samplers));
                    samplers += 1;
                }
                // naga binds an array as a buffer of handles: an argument buffer of its own,
                // which needs tier 2 as the engine's capability tiers already do.
                naga::TypeInner::BindingArray { .. } => {
                    target.buffer = Some(buffers);
                    buffers += 1;
                }
                _ => {
                    target.buffer = Some(buffers);
                    buffers += 1;
                    target.mutable = matches!(var.space, naga::AddressSpace::Storage { access }
                        if access.contains(naga::StorageAccess::STORE));
                }
            }
            map.insert(*binding, target);
        }
        let options = msl::Options {
            lang_version: (3, 0),
            fake_missing_bindings: false,
            per_entry_point_map: [(
                ep.name.clone(),
                msl::EntryPointResources {
                    resources: map.clone(),
                    immediates_buffer: Some(IMMEDIATES_SLOT),
                    sizes_buffer: Some(SIZES_SLOT),
                },
            )]
            .into(),
            // As wgpu-hal sets them.
            bounds_check_policies: naga::proc::BoundsCheckPolicies {
                index: naga::proc::BoundsCheckPolicy::Restrict,
                buffer: naga::proc::BoundsCheckPolicy::Restrict,
                image_load: naga::proc::BoundsCheckPolicy::Restrict,
                binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
            },
            ..Default::default()
        };
        let (source, names) = msl::write_string(
            &module,
            &info,
            &options,
            &msl::PipelineOptions {
                entry_point: Some((ep.stage, ep.name.clone())),
                ..Default::default()
            },
        )
        .map_err(|e| format!("msl: {e}"))?;
        let name = names.entry_point_names[0]
            .clone()
            .map_err(|e| e.to_string())?;
        let mut entry = Entry {
            sizes_buffer: source.contains(&format!("[[buffer({SIZES_SLOT})]]")),
            name,
            stage: ep.stage,
            source,
            groups: BTreeMap::new(),
            direct_groups: direct.clone(),
        };
        if argument_buffers {
            gather(&mut entry, &map, &direct, &unused)?;
        }
        out.push(entry);
    }
    Ok(out)
}

/// Moves the entry point's arguments of each group into a struct.
///
/// Bindings this entry point does not use stay in the struct: with tier 2 a
/// missing member would move the ones after it. The real thing has to take
/// them from the bind group layout, which can hold more than a module names.
fn gather(
    entry: &mut Entry,
    map: &msl::BindingMap,
    direct: &[u32],
    unused: &[(u32, u32, &str)],
) -> Result<(), String> {
    let source = &entry.source;
    let name_at = source
        .rfind(&format!(" {}(", entry.name))
        .ok_or("entry point not found")?;
    let open = name_at + 1 + entry.name.len();
    let close = matching(source, open).ok_or("unbalanced arguments")?;
    let start = source[..name_at].rfind('\n').map_or(0, |i| i + 1);
    let body = close + source[close..].find('{').ok_or("no body")? + 1;

    let mut kept = Vec::new();
    let mut members: BTreeMap<u32, Vec<(u32, String, String)>> = BTreeMap::new();
    for arg in split(&source[open + 1..close]) {
        let arg = arg.trim();
        let Some((binding, attribute)) = map.iter().find_map(|(binding, target)| {
            let attribute = if let Some(i) = target.buffer {
                format!("[[buffer({i})]]")
            } else if let Some(i) = target.texture {
                format!("[[texture({i})]]")
            } else if let Some(msl::BindSamplerTarget::Resource(i)) = target.sampler {
                format!("[[sampler({i})]]")
            } else {
                return None;
            };
            arg.ends_with(&attribute).then_some((binding, attribute))
        }) else {
            kept.push(arg.to_string());
            continue;
        };
        if direct.contains(&binding.group) {
            kept.push(arg.to_string());
            continue;
        }
        let declaration = arg[..arg.len() - attribute.len()].trim();
        let split = declaration
            .rfind(|c: char| !(c.is_alphanumeric() || c == '_'))
            .ok_or("argument without a type")?;
        let (ty, var) = (declaration[..=split].trim(), &declaration[split + 1..]);
        let (member, local) = match ty.strip_suffix('&') {
            Some(pointee) => (
                format!("{pointee}* {var}"),
                format!("{pointee}& {var} = *group{}.{var};", binding.group),
            ),
            None => (
                format!("{ty} {var}"),
                format!("{ty} {var} = group{}.{var};", binding.group),
            ),
        };
        members
            .entry(binding.group)
            .or_default()
            .push((binding.binding, member, local));
    }

    for (group, binding, ty) in unused {
        if let Some(list) = members.get_mut(group) {
            list.push((*binding, format!("{ty} unused{binding}"), String::new()));
        }
    }

    let (mut structs, mut locals) = (String::new(), String::new());
    for (group, list) in &mut members {
        list.sort();
        structs += &format!("struct BloomGroup{group} {{\n");
        for (binding, member, local) in list.iter() {
            // The id is the binding: every stage's struct fits the same buffer.
            structs += &format!("    {member} [[id({binding})]];\n");
            if !local.is_empty() {
                locals += &format!("\n    {local}");
            }
        }
        structs += "};\n";
        kept.push(format!(
            "constant BloomGroup{group}& group{group} [[buffer({group})]]"
        ));
        entry.groups.insert(
            *group,
            list.iter()
                .filter(|m| !m.2.is_empty())
                .map(|m| m.0)
                .collect(),
        );
    }
    entry.source = format!(
        "{}{structs}{}{}{}{locals}{}",
        &source[..start],
        &source[start..=open],
        kept.join(", "),
        &source[close..body],
        &source[body..]
    );
    Ok(())
}

fn matching(s: &str, open: usize) -> Option<usize> {
    let mut depth = 0;
    for (i, c) in s[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + i);
                }
            }
            _ => {}
        }
    }
    None
}

fn split(s: &str) -> Vec<&str> {
    let (mut depth, mut from, mut out) = (0, 0, Vec::new());
    for (i, c) in s.char_indices() {
        match c {
            '(' | '<' | '[' => depth += 1,
            ')' | '>' | ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(&s[from..i]);
                from = i + 1;
            }
            _ => {}
        }
    }
    if !s[from..].trim().is_empty() {
        out.push(&s[from..]);
    }
    out
}
