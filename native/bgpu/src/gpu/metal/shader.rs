//! WGSL to Metal's language, one entry point at a time. naga writes the code
//! with direct bindings; what belongs to a bind group is then gathered into
//! that group's struct. Today at run time, later when content is cooked.

use super::group::{GroupLayout, Place};
use naga::back::msl;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

const _: () = assert!(DIRECT_TEXTURES[0] == GROUPS * TEXTURES);

/// A simulator's Metal: 31 texture slots a stage (0 to 30), where a direct group's textures
/// are at 30 to 95. There every group is an argument buffer (`group::direct`), so only the
/// writable textures (0 to 29) have slots, and the limits say 31 textures a stage
/// (`native::adapter`). The cfg is the target's: a simulator's `env` on today's Rust,
/// its `abi` on some older releases.
pub const FEW_SLOTS: bool = cfg!(any(target_env = "sim", target_abi = "sim"));
const _: () = assert!(GROUPS * TEXTURES <= 31);

/// Buffer slots. Groups are at their own index, 0 to 4.
pub const GROUPS: usize = 5;
/// The buffer with a dynamic offset of group `g` is at `DYNAMIC + g`.
pub const DYNAMIC: usize = GROUPS;
/// Array `n` of group `g` is at `ARRAYS + 2 * g + n`: its textures, its samplers.
pub const ARRAYS: usize = DYNAMIC + GROUPS;
/// The scene of group `g`, for ray queries, is at `SCENE + g`. Compute only, so
/// the vertex buffers may have the same slots.
pub const SCENE: usize = ARRAYS + 2 * GROUPS;
/// Vertex buffer `n` is at `VERTEX - n`.
pub const VERTEX: usize = 28;
/// The sizes of buffers, for `arrayLength` and bounds checks.
pub const SIZES: usize = 30;
/// Writable texture `n` of group `g` is at `g * TEXTURES + n`.
pub const TEXTURES: usize = 6;
/// What a direct group may have, and where. Its buffers are at `direct_buffer`: these
/// many, and up to two more (`group::direct`).
pub const DIRECT_BUFFERS: usize = 3;
/// The textures of direct group `g` are from the first number to below the next, after the
/// writable ones. Group 2, the material's, has the most. The last is 95; every GPU since
/// the A11 has 96.
pub const DIRECT_TEXTURES: [usize; GROUPS + 1] = [30, 42, 54, 78, 84, 96];
/// How many samplers a direct group may have, and the first one's slot. A pass over
/// the screen has all it reads in group 0, a material has it in group 2, so those two
/// share ten slots and take them from opposite ends. `samplers_meet` finds a
/// pipeline in which they would overlap. Nothing has samplers in group 3.
pub const DIRECT_SAMPLERS: [(usize, usize); GROUPS] = [(8, 9), (3, 10), (10, 0), (0, 16), (3, 13)];

pub fn direct_sampler(group: usize, n: usize) -> usize {
    let first = DIRECT_SAMPLERS[group].1;
    if group == 0 {
        first - n
    } else {
        first + n
    }
}

/// Whether groups 0 and 2 of one pipeline want the same sampler slot.
pub fn samplers_meet(layouts: &[Option<Arc<GroupLayout>>]) -> bool {
    let count = |group: usize| {
        let layout = layouts.get(group).and_then(Option::as_ref);
        layout.map_or(0, |layout| layout.count(group, Place::Sampler))
    };
    count(0) + count(2) > DIRECT_SAMPLERS[2].0
}

/// The slots a group's argument buffer, arrays, dynamic offset and scene would have.
/// Vertex buffers come down to the last of these only if there are more than four.
pub fn direct_buffer(group: usize, n: usize) -> usize {
    match n {
        0 => group,
        1 | 2 => ARRAYS + 2 * group + n - 1,
        3 => DYNAMIC + group,
        _ => SCENE + group,
    }
}

pub fn direct_texture(group: usize, n: usize) -> usize {
    DIRECT_TEXTURES[group] + n
}

// What will be a member of a group gets a number of its own first, to be
// found again in the text. None of these is a slot.
const FIRST_MEMBER: u8 = 128;

/// A module that passed naga's checks, or why it did not.
type Parsed = Result<(naga::Module, naga::valid::ModuleInfo), String>;

#[derive(Debug)]
pub struct ShaderSource {
    wgsl: String,
    parsed: OnceLock<Parsed>,
}

impl ShaderSource {
    pub fn new(wgsl: &str) -> Self {
        Self {
            wgsl: wgsl.to_owned(),
            parsed: OnceLock::new(),
        }
    }

    pub fn parsed(&self) -> Result<&(naga::Module, naga::valid::ModuleInfo), String> {
        let parsed = self.parsed.get_or_init(|| {
            let module = naga::front::wgsl::parse_str(&self.wgsl)
                .map_err(|error| error.emit_to_string(&self.wgsl))?;
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .map_err(|error| error.emit_to_string(&self.wgsl))?;
            Ok((module, info))
        });
        parsed.as_ref().map_err(String::clone)
    }
}

/// The version of Metal's language, the newest the system knows of those naga writes.
/// 3.0 is the first with textures in arrays of handles, and iOS 16's.
pub fn language() -> (u8, u8) {
    if objc2::available!(macos = 15.0, ios = 18.0, tvos = 18.0, visionos = 2.0) {
        (3, 2)
    } else if objc2::available!(macos = 14.0, ios = 17.0, tvos = 17.0, visionos = 1.0) {
        (3, 1)
    } else {
        (3, 0)
    }
}

pub struct Translated {
    pub source: String,
    pub function: String,
    /// Buffer slots whose contents no one changes while a pass runs, a bit each.
    pub constant: u32,
    /// The bindings whose sizes the shader wants, in order.
    pub sizes: Vec<(u32, u32)>,
    /// Of a compute shader: the workgroup, and the bytes of each workgroup variable.
    pub threads: [u32; 3],
    pub memory: Vec<u32>,
}

pub fn translate(
    shader: &ShaderSource,
    stage: naga::ShaderStage,
    entry: Option<&str>,
    constants: &naga::back::PipelineConstants,
    layouts: &[Option<Arc<GroupLayout>>],
    points: bool,
) -> Result<Translated, String> {
    let (module, info) = shader.parsed()?;
    let entry = match entry {
        Some(name) => name.to_owned(),
        None => module
            .entry_points
            .iter()
            .find(|point| point.stage == stage)
            .ok_or("no entry point of this stage")?
            .name
            .clone(),
    };
    let (module, info) = naga::back::pipeline_constants::process_overrides(
        module,
        info,
        Some((stage, &entry)),
        constants,
    )
    .map_err(|error| error.to_string())?;
    let index = module
        .entry_points
        .iter()
        .position(|point| point.stage == stage && point.name == entry)
        .ok_or("no such entry point")?;
    let used = info.get_entry_point(index);

    let layout = |group: u32| layouts.get(group as usize).and_then(Option::as_ref);
    let mut resources = msl::BindingMap::default();
    let mut members = Vec::new();
    let mut sizes = Vec::new();
    let mut memory = Vec::new();
    // The groups' own buffers, the handles of arrays, the vertices and the sizes.
    let mut constant = !0u32;
    for (handle, variable) in module.global_variables.iter() {
        if variable.space == naga::AddressSpace::WorkGroup && !used[handle].is_empty() {
            memory.push(module.types[variable.ty].inner.size(module.to_ctx()));
        }
        let Some(binding) = variable.binding else {
            continue;
        };
        if has_run_time_size(&module, variable.ty) {
            sizes.push((binding.group, binding.binding));
        }
        if used[handle].is_empty() {
            continue;
        }
        let group =
            layout(binding.group).ok_or(format!("no layout for group {}", binding.group))?;
        let declared = group
            .entries
            .iter()
            .find(|entry| entry.binding == binding.binding)
            .ok_or(format!("{binding:?} is not in the layout"))?;
        let mut target = msl::BindTarget {
            mutable: match module.types[variable.ty].inner {
                naga::TypeInner::Image {
                    class: naga::ImageClass::Storage { access, .. },
                    ..
                } => access.contains(naga::StorageAccess::STORE),
                _ => matches!(variable.space, naga::AddressSpace::Storage { access }
                    if access.contains(naga::StorageAccess::STORE)),
            },
            ..Default::default()
        };
        let at = binding.group as usize;
        let before = |kind: Place| {
            let entries = group.entries.iter();
            entries
                .filter(|e| e.binding < binding.binding && group.place(e, at) == kind)
                .count()
        };
        match group.place(declared, at) {
            Place::Member => {
                let number = FIRST_MEMBER + members.len() as u8;
                let attribute = match module.types[variable.ty].inner {
                    naga::TypeInner::Image { .. } => {
                        target.texture = Some(number);
                        "texture"
                    }
                    naga::TypeInner::Sampler { .. } => {
                        target.sampler = Some(msl::BindSamplerTarget::Resource(number));
                        "sampler"
                    }
                    _ => {
                        target.buffer = Some(number);
                        "buffer"
                    }
                };
                members.push((format!("[[{attribute}({number})]]"), binding));
            }
            Place::Dynamic => {
                let slot = DYNAMIC + binding.group as usize;
                target.buffer = Some(slot as u8);
                if target.mutable {
                    constant &= !(1 << slot);
                }
            }
            Place::Buffer => {
                let slot = direct_buffer(binding.group as usize, before(Place::Buffer));
                target.buffer = Some(slot as u8);
                if target.mutable {
                    constant &= !(1 << slot);
                }
            }
            Place::Sampled => {
                let slot = direct_texture(binding.group as usize, before(Place::Sampled));
                target.texture = Some(slot as u8);
            }
            Place::Sampler => {
                let slot = direct_sampler(binding.group as usize, before(Place::Sampler));
                target.sampler = Some(msl::BindSamplerTarget::Resource(slot as u8));
            }
            Place::Array => {
                let before = before(Place::Array);
                assert!(before < 2, "gpu: two arrays per group");
                target.buffer = Some((ARRAYS + 2 * binding.group as usize + before) as u8);
            }
            Place::Scene => target.buffer = Some((SCENE + binding.group as usize) as u8),
            Place::Texture => {
                let before = before(Place::Texture);
                target.texture = Some((binding.group as usize * TEXTURES + before) as u8);
            }
            Place::Missing => return Err(format!("{binding:?} has a kind that is not native yet")),
        }
        resources.insert(binding, target);
    }

    // As wgpu sets them, so that both draw the same.
    let checks = naga::proc::BoundsCheckPolicy::Restrict;
    let options = msl::Options {
        lang_version: language(),
        fake_missing_bindings: false,
        per_entry_point_map: [(
            entry.clone(),
            msl::EntryPointResources {
                resources,
                immediates_buffer: None,
                sizes_buffer: Some(SIZES as u8),
            },
        )]
        .into(),
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            index: checks,
            buffer: checks,
            image_load: checks,
            binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
        },
        ..Default::default()
    };
    let (source, names) = msl::write_string(
        &module,
        &info,
        &options,
        &msl::PipelineOptions {
            entry_point: Some((stage, entry)),
            allow_and_force_point_size: points,
            // Metal fetches vertices itself; wgpu has the shader do it.
            vertex_pulling_transform: false,
            vertex_buffer_mappings: Vec::new(),
        },
    )
    .map_err(|error| error.to_string())?;
    let function = names.entry_point_names[0]
        .clone()
        .map_err(|error| error.to_string())?;
    if !source.contains(&format!("[[buffer({SIZES})]]")) {
        sizes.clear();
    }
    Ok(Translated {
        source: gather(&source, &function, &members, layouts)?,
        function,
        constant,
        sizes,
        threads: module.entry_points[index].workgroup_size,
        memory,
    })
}

fn has_run_time_size(module: &naga::Module, ty: naga::Handle<naga::Type>) -> bool {
    use naga::TypeInner as T;
    let last = match &module.types[ty].inner {
        T::Struct { members, .. } => members.last().map_or(ty, |member| member.ty),
        _ => ty,
    };
    matches!(
        module.types[last].inner,
        T::Array {
            size: naga::ArraySize::Dynamic,
            ..
        }
    )
}

/// Moves the entry point's arguments that belong to a group into the group's
/// struct, with the binding as `[[id]]`. The struct has every binding of the
/// layout, used here or not: with tier 2 it is laid out like a C struct.
fn gather(
    source: &str,
    function: &str,
    members: &[(String, naga::ResourceBinding)],
    layouts: &[Option<Arc<GroupLayout>>],
) -> Result<String, String> {
    let name_at = source
        .rfind(&format!(" {function}("))
        .ok_or("entry point not found")?;
    let open = name_at + 1 + function.len();
    let close = matching(source, open).ok_or("unbalanced arguments")?;
    let start = source[..name_at].rfind('\n').map_or(0, |at| at + 1);
    let body = close + source[close..].find('{').ok_or("no body")? + 1;

    let mut kept = Vec::new();
    let mut named: BTreeMap<u32, BTreeMap<u32, String>> = BTreeMap::new();
    let mut locals = String::new();
    for argument in arguments(&source[open + 1..close]) {
        let argument = argument.trim();
        let Some((attribute, binding)) = members
            .iter()
            .find(|(attribute, _)| argument.ends_with(attribute))
        else {
            kept.push(argument.to_owned());
            continue;
        };
        let declaration = argument[..argument.len() - attribute.len()].trim();
        let split = declaration
            .rfind(|c: char| !(c.is_alphanumeric() || c == '_'))
            .ok_or("argument without a type")?;
        let (ty, name) = (declaration[..=split].trim(), &declaration[split + 1..]);
        let group = binding.group;
        let member = match ty.strip_suffix('&') {
            Some(pointee) => {
                locals += &format!("\n    {pointee}& {name} = *group{group}.{name};");
                format!("{pointee}* {name}")
            }
            None => {
                locals += &format!("\n    {ty} {name} = group{group}.{name};");
                format!("{ty} {name}")
            }
        };
        named
            .entry(group)
            .or_default()
            .insert(binding.binding, member);
    }

    let mut structs = String::new();
    for (group, named) in &named {
        structs += &format!("struct BloomGroup{group} {{\n");
        let layout = layouts[*group as usize].as_ref().expect("looked up above");
        for entry in &layout.entries {
            if layout.place(entry, *group as usize) != Place::Member {
                continue;
            }
            let binding = entry.binding;
            let unused = || {
                let ty = match entry.ty {
                    crate::gpu::BindingType::Texture { .. } => "metal::texture2d<float>",
                    crate::gpu::BindingType::Sampler(_) => "metal::sampler",
                    _ => "constant void*",
                };
                format!("{ty} unused{binding}")
            };
            let member = named.get(&binding).cloned().unwrap_or_else(unused);
            structs += &format!("    {member} [[id({binding})]];\n");
        }
        structs += "};\n";
        kept.push(format!(
            "constant BloomGroup{group}& group{group} [[buffer({group})]]"
        ));
    }
    Ok(format!(
        "{}{structs}{}{}{}{locals}{}",
        &source[..start],
        &source[start..=open],
        kept.join(", "),
        &source[close..body],
        &source[body..]
    ))
}

fn matching(text: &str, open: usize) -> Option<usize> {
    let mut depth = 0;
    for (at, c) in text[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + at);
                }
            }
            _ => {}
        }
    }
    None
}

fn arguments(text: &str) -> Vec<&str> {
    let (mut depth, mut from, mut out) = (0, 0, Vec::new());
    for (at, c) in text.char_indices() {
        match c {
            '(' | '<' | '[' => depth += 1,
            ')' | '>' | ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(&text[from..at]);
                from = at + 1;
            }
            _ => {}
        }
    }
    if !text[from..].trim().is_empty() {
        out.push(&text[from..]);
    }
    out
}
