//! Diagnostic: what one cached model costs, or one glTF material of it, by leaving its draws out.
//! The tags work wherever a custom material's do (material_cost.rs), and the round is the same.
//! They are described in `docs/debug-views.md` ("What a cached model costs"):
//!
//! - `model:<file>`: a model, all its materials.
//! - `model_material:<name>`: a glTF material, in every model that has it;
//!   `model_material:<file>/<name>`: in this model alone.
//!
//! `<file>` is the name of the file the model was loaded from (with or without its extensions).
//! `*` stands for every file or name, and `#` and eight digits for one line of the legend, which
//! names each model and material the first time it draws.
//!
//! Left out are the draws in the colour passes: the main view, the translucent pass, the planar
//! reflections, the upscaler's reactive mask and the metadata of iridescence. Still there are the
//! depth prepass, every shadow, the hair's light map and the ray scene. So where the prepass drew
//! the model, what lies behind it is not shaded in its place. A draw the GPU-driven batches would
//! take goes through the per-mesh loop instead, whose prepass draws it and whose main pass does not.
//!
//! The name of a model's file is kept only while a variable holds one of these tags. With none, a
//! loop over the cached draws asks once for the list of what is left out, and there is none.

use super::gpu_driven::GpuDrivenRenderer;
use super::material_cost::{self, file_forms, Frame, Target};
use super::types::{fnv1a_bytes, FNV_OFFSET};
use super::{perf_ab, CachedModelDraw, GpuMesh, MaterialAlphaMode, Renderer};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

const MODEL: &str = "model:";
const MODEL_MATERIAL: &str = "model_material:";
/// Every file, or every name.
const ANY: &str = "*";

/// Whether `tag` names cached models or their materials.
pub(super) fn is_model_tag(tag: &str) -> bool {
    tag.starts_with(MODEL) || tag.starts_with(MODEL_MATERIAL)
}

/// One tag of a list.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ModelTag {
    /// `model:`, else `model_material:`.
    whole: bool,
    name: String,
}

impl ModelTag {
    fn text(&self) -> String {
        let prefix = if self.whole { MODEL } else { MODEL_MATERIAL };
        format!("{prefix}{}", self.name)
    }

    /// Whether it means the glTF material `material` of the model from `file`.
    fn means(&self, file: Option<&str>, material: Option<&str>) -> bool {
        let name = self.name.as_str();
        if let Some(hash) = name.strip_prefix('#') {
            let ids = Ids::of(file, material);
            let id = if self.whole { ids.model } else { ids.part };
            return u32::from_str_radix(hash, 16) == Ok(id);
        }
        if self.whole {
            return is_file(name, file);
        }
        let is_material = |name: &str| name == ANY || material == Some(name);
        is_material(name)
            || name
                .split_once('/')
                .is_some_and(|(model, name)| is_file(model, file) && is_material(name))
    }
}

/// Whether `name` is the file's, with or without its extensions.
fn is_file(name: &str, file: Option<&str>) -> bool {
    name == ANY || file.is_some_and(|file| file_forms(file).any(|form| form == name))
}

/// The tags of cached models among `tags`, each of which begins with `before`.
pub(super) fn model_tags<'a>(tags: impl Iterator<Item = &'a str>, before: &str) -> Vec<ModelTag> {
    tags.filter_map(|tag| {
        let tag = tag.trim().strip_prefix(before)?;
        let (whole, name) = match tag.strip_prefix(MODEL) {
            Some(name) => (true, name),
            None => (false, tag.strip_prefix(MODEL_MATERIAL)?),
        };
        let name = name.trim().to_string();
        (!name.is_empty()).then_some(ModelTag { whole, name })
    })
    .collect()
}

/// The tags of cached models in the three variables.
#[derive(Clone, Debug, Default)]
pub(super) struct ModelTags {
    /// Left out in every frame.
    pub(super) skip: Vec<ModelTag>,
    /// Left out in the off windows.
    pub(super) alternate: Vec<ModelTag>,
    /// The entries of the round.
    pub(super) round: Vec<ModelTag>,
}

impl ModelTags {
    fn is_empty(&self) -> bool {
        self.skip.is_empty() && self.alternate.is_empty() && self.round.is_empty()
    }
}

/// What stands for a model, and for a material of it, in a `#` name and in the round.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ids {
    model: u32,
    part: u32,
}

impl Ids {
    fn of(file: Option<&str>, material: Option<&str>) -> Self {
        let short = |hash: u64| (hash ^ (hash >> 32)) as u32;
        let model = fnv1a_bytes(FNV_OFFSET, file.unwrap_or_default().as_bytes());
        // (a slash is in no file's name)
        let part = fnv1a_bytes(model, b"/");
        let part = fnv1a_bytes(part, material.unwrap_or_default().as_bytes());
        Self {
            model: short(model),
            part: short(part),
        }
    }
}

/// A glTF material of a model that has drawn, and what the tags say of it.
struct Part {
    file: Option<Arc<str>>,
    material: Option<Arc<str>>,
    model: u32,
    bucket: &'static str,
    skip: bool,
    alternate: bool,
    /// Its model is an entry of the round, all materials together.
    round_model: bool,
    /// It is an entry itself.
    round_part: bool,
}

impl Part {
    fn new(
        tags: &ModelTags,
        file: Option<&Arc<str>>,
        material: Option<&Arc<str>>,
        bucket: &'static str,
    ) -> Self {
        let (name, of) = (file.map(|f| &**f), material.map(|m| &**m));
        let listed = |tags: &[ModelTag]| tags.iter().any(|tag| tag.means(name, of));
        let in_round = |whole: bool| {
            let mut tags = tags.round.iter().filter(|tag| tag.whole == whole);
            tags.any(|tag| tag.means(name, of))
        };
        Self {
            file: file.cloned(),
            material: material.cloned(),
            model: Ids::of(name, of).model,
            bucket,
            skip: listed(&tags.skip),
            alternate: listed(&tags.alternate),
            round_model: in_round(true),
            round_part: in_round(false),
        }
    }

    fn file(&self) -> &str {
        self.file.as_deref().unwrap_or("(no file)")
    }

    fn text(&self) -> String {
        let material = self.material.as_deref().unwrap_or("(no name)");
        format!("{}/{material}", self.file())
    }

    fn legend(&self, id: u32, skinned: bool) -> String {
        let state = match (self.skip, self.alternate) {
            (true, _) => " (left out)",
            (_, true) => " (left out in the off windows)",
            _ => "",
        };
        format!(
            "bloom model_material #{id:08x}: {}, {}, {}, of model #{:08x}{state}",
            self.text(),
            self.bucket,
            if skinned { "skinned" } else { "static" },
            self.model
        )
    }
}

/// The cached draws that are left out of a frame's colour passes: model and mesh.
pub(super) struct ModelsLeftOut(HashSet<(u64, usize)>);

impl ModelsLeftOut {
    pub(super) fn has(&self, command: &CachedModelDraw) -> bool {
        self.0.contains(&(command.cache_handle, command.mesh_idx))
    }
}

/// The renderer's part of the diagnostic.
pub(super) struct ModelCost {
    tags: ModelTags,
    /// The file each model was loaded from. Empty without a tag.
    files: HashMap<u64, Arc<str>>,
    /// What has drawn so far. Empty without a tag.
    parts: BTreeMap<u32, Part>,
    /// For the frame being recorded; `None` (nearly always) if nothing is.
    left_out: Option<ModelsLeftOut>,
    frames: u32,
}

impl Default for ModelCost {
    fn default() -> Self {
        Self::new(material_cost::model_tags_wanted().clone())
    }
}

impl ModelCost {
    pub(super) fn new(tags: ModelTags) -> Self {
        Self {
            tags,
            files: HashMap::new(),
            parts: BTreeMap::new(),
            left_out: None,
            frames: 0,
        }
    }

    /// Whether a variable names a cached model or a material of one.
    pub(super) fn wanted(&self) -> bool {
        !self.tags.is_empty()
    }

    /// What the colour passes leave out.
    #[inline]
    pub(super) fn left_out(&self) -> Option<&ModelsLeftOut> {
        self.left_out.as_ref()
    }

    /// The model's file, which is kept only where cached models are measured.
    pub(super) fn file(&self, handle: u64) -> Option<&str> {
        self.files.get(&handle).map(|file| &**file)
    }

    pub(super) fn forget(&mut self, handle: u64) {
        self.files.remove(&handle);
    }

    /// How many materials of models have drawn.
    pub(super) fn drawn(&self) -> usize {
        self.parts.len()
    }

    /// The tags that mean nothing that has drawn so far.
    fn unknown(&self) -> Vec<String> {
        self.missing().map(ModelTag::text).collect()
    }

    /// The same, each with the name it was meant to be where that is clear.
    pub(super) fn unmatched(&self) -> impl Iterator<Item = String> + '_ {
        self.missing().map(move |tag| {
            let prefix = if tag.whole { MODEL } else { MODEL_MATERIAL };
            let slash = tag.name.contains('/');
            let mut known = Vec::new();
            for part in self.parts.values() {
                let files = part.file.as_deref().into_iter().flat_map(file_forms);
                let material = part.material.as_deref();
                if tag.whole {
                    known.extend(files.map(str::to_string));
                } else if let Some(material) = material {
                    if slash {
                        known.extend(files.map(|file| format!("{file}/{material}")));
                    } else {
                        known.push(material.to_string());
                    }
                }
            }
            material_cost::unmatched(prefix, &tag.name, known.iter().map(String::as_str))
        })
    }

    fn missing(&self) -> impl Iterator<Item = &ModelTag> {
        let lists = [&self.tags.skip, &self.tags.alternate, &self.tags.round];
        let means_one = |tag: &ModelTag| {
            let mut parts = self.parts.values();
            parts.any(|part| tag.means(part.file.as_deref(), part.material.as_deref()))
        };
        lists
            .into_iter()
            .flatten()
            .filter(move |tag| !means_one(tag))
    }

    /// First column, bucket and source of an entry of the round's table.
    pub(super) fn describe(&self, target: Target) -> (String, String, String) {
        let (bucket, source) = match target {
            Target::Material(_) => Default::default(),
            Target::Model(id) => {
                let part = self.parts.values().find(|part| part.model == id);
                let file = part.map(Part::file).unwrap_or_default();
                ("all", format!("{file} #{id:08x}"))
            }
            Target::ModelMaterial(id) => {
                let part = self.parts.get(&id);
                let text = part.map(Part::text).unwrap_or_default();
                let bucket = part.map_or("gone", |part| part.bucket);
                (bucket, format!("{text} #{id:08x}"))
            }
        };
        ("model".to_string(), bucket.to_string(), source)
    }
}

/// The file's name of a model that is read before there is a handle for it (`stageModel`); `None`
/// without a tag. (`pub`: `define_core_ffi` expands a call to it in the platform crates.)
pub fn model_file_to_keep(path: &Path) -> Option<Arc<str>> {
    (!material_cost::model_tags_wanted().is_empty())
        .then(|| file_name(path))
        .flatten()
}

fn file_name(path: &Path) -> Option<Arc<str>> {
    path.file_name()
        .map(|name| Arc::from(name.to_string_lossy().as_ref()))
}

/// A draw that was looked at: model and mesh, and the material's id.
pub(super) type Looked = ((u64, usize), u32);

impl Renderer {
    /// The model `handle` comes from the file `path`.
    pub fn note_model_file(&mut self, handle: f64, path: &Path) {
        if self.model_cost.wanted() {
            self.note_model_file_name(handle, file_name(path));
        }
    }

    /// As [`Self::note_model_file`], with what [`model_file_to_keep`] gave.
    pub fn note_model_file_name(&mut self, handle: f64, file: Option<Arc<str>>) {
        if let Some(file) = file {
            self.model_cost.files.insert(handle.to_bits(), file);
        }
    }

    /// The frame's cached draws, named in the legend the first time, and added to `round` if they
    /// are entries of it.
    pub(super) fn look_at_models(&mut self, round: &mut Frame) -> Vec<Looked> {
        let refraction = self.imported_refraction_enabled;
        let ModelCost {
            tags, files, parts, ..
        } = &mut self.model_cost;
        let mut looked = Vec::with_capacity(self.model_draw_commands.len());
        for command in &self.model_draw_commands {
            let meshes = self.model_gpu_cache.get(&command.cache_handle);
            let Some(mesh) = meshes
                .and_then(Option::as_ref)
                .and_then(|meshes| meshes.get(command.mesh_idx))
            else {
                continue;
            };
            let file = files.get(&command.cache_handle);
            let material = mesh.material_name.as_ref();
            let id = Ids::of(file.map(|f| &**f), material.map(|m| &**m)).part;
            let part = parts.entry(id).or_insert_with(|| {
                let bucket = bucket(mesh, refraction);
                let part = Part::new(tags, file, material, bucket);
                eprintln!("{}", part.legend(id, command.skinned));
                part
            });
            let triangles = u64::from(mesh.index_count / 3);
            let entries = [
                part.round_model.then_some(Target::Model(part.model)),
                part.round_part.then_some(Target::ModelMaterial(id)),
            ];
            for target in entries.into_iter().flatten() {
                round.entry(target).or_default().add(1, triangles);
            }
            looked.push(((command.cache_handle, command.mesh_idx), id));
        }
        self.model_cost.frames += 1;
        if self.model_cost.frames == perf_ab::first_frame().max(1) {
            let unknown = self.model_cost.unknown();
            if !unknown.is_empty() {
                eprintln!(
                    "bloom model-cost: no cached model that has drawn so far is named {}; the names are in the \"bloom model_material\" lines above",
                    unknown.join(", ")
                );
            }
        }
        looked
    }

    /// Settles what the frame leaves out, with the `target` whose turn it is in the round.
    pub(super) fn leave_models_out(&mut self, looked: &[Looked], target: Option<Target>) {
        let off = perf_ab::in_off_window();
        let parts = &self.model_cost.parts;
        let is_out = |id: &u32| {
            parts.get(id).is_some_and(|part| {
                part.skip
                    || part.alternate && off
                    || target == Some(Target::Model(part.model))
                    || target == Some(Target::ModelMaterial(*id))
            })
        };
        let left_out: HashSet<_> = looked
            .iter()
            .filter(|(_, id)| is_out(id))
            .map(|(draw, _)| *draw)
            .collect();
        self.model_cost.left_out = (!left_out.is_empty()).then_some(ModelsLeftOut(left_out));
    }
}

fn bucket(mesh: &GpuMesh, refraction: bool) -> &'static str {
    match mesh.alpha_mode {
        _ if refraction && mesh.transmission.is_active() => "refractive",
        MaterialAlphaMode::Opaque => "opaque",
        MaterialAlphaMode::Mask => "mask",
        MaterialAlphaMode::Blend => "blend",
    }
}

impl GpuDrivenRenderer {
    /// Whether the batches are too few to submit. `held` draws are not in them only because they
    /// are left out: they count, so that the rest is drawn the same way in both states.
    pub(super) fn too_few(&self, held: usize) -> bool {
        self.draw_scratch.len() + held < super::gpu_driven::GPU_DRIVEN_MIN_DRAWS
    }
}

#[cfg(test)]
#[path = "model_cost_tests.rs"]
mod tests;
