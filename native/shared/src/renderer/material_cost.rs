//! Diagnostic: what one custom material costs, by leaving its draws out. The three ways to use
//! it are described in `docs/debug-views.md` ("What a custom material costs"):
//!
//! - `BLOOM_SKIP=material:<name>`: left out for the whole run.
//! - `BLOOM_PERF_AB=skip:material:<name>`: left out in the off windows (perf_ab.rs).
//! - `BLOOM_MATERIAL_COST=1` with `BLOOM_GPU_TIME=1`: every material in its turn, each for one
//!   block of `perf_ab`'s windows, and a table at the end of each round.
//!   `BLOOM_MATERIAL_COST=<name>,<name>`: only these.
//!
//! `<name>` is the material's handle, the name of the file it was compiled from (with or without
//! its extensions), or `#` and the hash of its source. A legend line names each material the
//! first time it draws. A name that means nothing that has drawn is said again with every table
//! and every line of `BLOOM_PERF_AB`.
//!
//! The same three variables take cached models and their glTF materials, as `model:<file>` and
//! `model_material:<name>` (model_cost.rs).
//!
//! Left out are the draws in the colour passes: the main view, the translucent pass, the planar
//! reflections and the upscaler's reactive mask. The shadow maps still hold them. The depth
//! prepass and the ray scene never do, left out or not.
//!
//! The variables are read once. With none set the list of materials left out stays empty: a
//! frame pays one cached check for it, and a dispatch another.

use super::material_pipeline::MaterialPipeline;
use super::material_system::MaterialHandle;
use super::model_cost::{self, ModelTags};
use super::perf_ab::{self, Block, Place};
use super::types::{fnv1a_bytes, FNV_OFFSET};
use super::Renderer;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write;
use std::sync::{Mutex, OnceLock};

/// Before a material's name in `BLOOM_SKIP`, and after `skip:` in `BLOOM_PERF_AB`.
const TAG: &str = "material:";
/// The part of a source's first comment that is printed, in characters.
const COMMENT_CHARS: usize = 60;

struct Config {
    /// Left out in every frame.
    skip: Vec<String>,
    /// Left out in the off windows.
    alternate: Vec<String>,
    /// `BLOOM_MATERIAL_COST` asks for a round, and nothing speaks against it.
    sweep: bool,
    /// Every custom material is in the round.
    all: bool,
    /// The custom materials of the round, if not all.
    only: Vec<String>,
    /// The cached models and their materials, in all three.
    models: ModelTags,
}

/// What `BLOOM_MATERIAL_COST` asks for.
#[derive(Debug, Default, PartialEq)]
struct Asked {
    /// `1`: every custom material.
    all: bool,
    materials: Vec<String>,
    models: Vec<model_cost::ModelTag>,
}

/// `None`: no round.
fn round_of(value: &str) -> Option<Asked> {
    let asked = match value.trim() {
        "" | "0" => return None,
        "1" => Asked {
            all: true,
            ..Default::default()
        },
        list => Asked {
            all: false,
            materials: list
                .split(',')
                .map(str::trim)
                .filter(|name| !model_cost::is_model_tag(name))
                .map(|name| name.trim_start_matches(TAG).trim().to_string())
                .filter(|name| !name.is_empty())
                .collect(),
            models: model_cost::model_tags(list.split(','), ""),
        },
    };
    (asked.all || !asked.materials.is_empty() || !asked.models.is_empty()).then_some(asked)
}

fn config() -> &'static Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let asked = round_of(&std::env::var("BLOOM_MATERIAL_COST").unwrap_or_default());
        let mut sweep = asked.is_some();
        if sweep && !perf_ab::gpu_time_enabled() {
            eprintln!("bloom material-cost: off, it needs BLOOM_GPU_TIME=1");
            sweep = false;
        }
        if sweep && !perf_ab::alternating().is_empty() {
            eprintln!("bloom material-cost: off, BLOOM_PERF_AB uses the same windows");
            sweep = false;
        }
        let asked = asked.filter(|_| sweep).unwrap_or_default();
        let skip = std::env::var("BLOOM_SKIP").unwrap_or_default();
        let alternating = || perf_ab::alternating().iter().map(String::as_str);
        Config {
            skip: names(skip.split(','), TAG),
            alternate: names(alternating(), &format!("skip:{TAG}")),
            sweep,
            all: asked.all,
            only: asked.materials,
            models: ModelTags {
                skip: model_cost::model_tags(skip.split(','), ""),
                alternate: model_cost::model_tags(alternating(), "skip:"),
                round: asked.models,
            },
        }
    })
}

/// What follows `prefix` in the tags that begin with it.
fn names<'a>(tags: impl Iterator<Item = &'a str>, prefix: &str) -> Vec<String> {
    tags.filter_map(|tag| tag.trim().strip_prefix(prefix))
        .map(|name| name.trim().to_string())
        .filter(|name| !name.is_empty())
        .collect()
}

/// Whether any of the variables names a custom material or asks for the round of all.
fn wanted() -> bool {
    let config = config();
    let round = config.all || !config.only.is_empty();
    round || !config.skip.is_empty() || !config.alternate.is_empty()
}

/// The tags of cached models in the variables.
pub(super) fn model_tags_wanted() -> &'static ModelTags {
    &config().models
}

/// Whether `perf_ab`'s windows belong to a round.
pub(super) fn sweeping() -> bool {
    config().sweep
}

/// What there is to know a material by.
#[derive(Default)]
struct Source {
    /// Of the file it was compiled from, if it was one.
    file: Option<String>,
    hash: u32,
    comment: Option<String>,
}

impl Source {
    fn new(wgsl: &str) -> Self {
        let hash = fnv1a_bytes(FNV_OFFSET, wgsl.as_bytes());
        Self {
            file: None,
            hash: (hash ^ (hash >> 32)) as u32,
            comment: first_comment(wgsl),
        }
    }

    fn is(&self, name: &str) -> bool {
        if let Some(hash) = name.strip_prefix('#') {
            return u32::from_str_radix(hash, 16) == Ok(self.hash);
        }
        let file = self.file.as_deref();
        file.is_some_and(|file| file_forms(file).any(|form| form == name))
    }

    fn text(&self) -> String {
        let mut text = String::new();
        if let Some(file) = &self.file {
            let _ = write!(text, "{file} ");
        }
        let _ = write!(text, "#{:08x}", self.hash);
        if let Some(comment) = &self.comment {
            let _ = write!(text, " \"{comment}\"");
        }
        text
    }
}

/// A file's name, and the same with one extension after another dropped: `a.b.c`, `a.b`, `a`.
pub(super) fn file_forms(file: &str) -> impl Iterator<Item = &str> {
    std::iter::successors(Some(file), |form| {
        let shorter = form.rsplit_once('.').map(|(shorter, _)| shorter);
        shorter.filter(|shorter| !shorter.is_empty())
    })
}

/// The first line of comment that says something to a reader.
fn first_comment(wgsl: &str) -> Option<String> {
    wgsl.lines()
        .filter_map(|line| line.trim().strip_prefix("//"))
        .map(|line| line.trim_start_matches(['/', '!']).trim())
        .find(|line| line.chars().any(char::is_alphanumeric) && !line.starts_with("bloom:"))
        .map(|line| line.chars().take(COMMENT_CHARS).collect())
}

/// Whether the tag's `name` means this material.
fn is_named(name: &str, material: MaterialHandle, source: Option<&Source>) -> bool {
    match name.parse::<MaterialHandle>() {
        Ok(handle) => handle == material,
        Err(_) => source.is_some_and(|source| source.is(name)),
    }
}

/// The names that mean none of the materials that `drew`.
fn unknown<'a>(
    names: &'a [String],
    drew: &HashSet<MaterialHandle>,
    sources: &HashMap<MaterialHandle, Source>,
) -> Vec<&'a str> {
    let means_one = |name: &str| {
        drew.iter()
            .any(|material| is_named(name, *material, sources.get(material)))
    };
    names
        .iter()
        .map(String::as_str)
        .filter(|name| !means_one(name))
        .collect()
}

/// The one of the `known` names that `name` was clearly meant to be: one of the two holds the
/// other, and the shorter is at least two thirds of the longer.
fn nearest<'a>(name: &str, known: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let name = name.to_lowercase();
    let close = |known: &&str| {
        let known = known.to_lowercase();
        let (short, long) = if known.len() < name.len() {
            (&known, &name)
        } else {
            (&name, &known)
        };
        short.len() >= 3 && 3 * short.len() >= 2 * long.len() && long.contains(short.as_str())
    };
    known
        .filter(close)
        .min_by_key(|known| (known.len().abs_diff(name.len()), *known))
}

/// A tag that means nothing, as the line of [`unmatched_line`] gives it.
pub(super) fn unmatched<'a>(
    prefix: &str,
    name: &str,
    known: impl Iterator<Item = &'a str>,
) -> String {
    match nearest(name, known) {
        Some(meant) => format!("{prefix}{name} (did you mean {prefix}{meant}?)"),
        None => format!("{prefix}{name}"),
    }
}

/// The line that lists the `missing` tags, each once; `None` without one.
pub(super) fn unmatched_line(missing: impl IntoIterator<Item = String>) -> Option<String> {
    let mut once = Vec::<String>::new();
    for tag in missing {
        if !once.contains(&tag) {
            once.push(tag);
        }
    }
    (!once.is_empty()).then(|| {
        format!(
            "bloom material-cost: NOT MEASURED, no such name has drawn: {}",
            once.join(", ")
        )
    })
}

/// [`unmatched`] for each of the custom materials' `names` that means none that `drew`.
fn unmatched_materials<'a>(
    names: &'a [String],
    drew: &'a HashSet<MaterialHandle>,
    sources: &'a HashMap<MaterialHandle, Source>,
) -> impl Iterator<Item = String> + 'a {
    unknown(names, drew, sources).into_iter().map(move |name| {
        let files = drew
            .iter()
            .filter_map(|of| sources.get(of)?.file.as_deref());
        // (a number means a handle, so it is no file's name to suggest)
        let forms = files.flat_map(file_forms);
        unmatched(
            TAG,
            name,
            forms.filter(|form| form.parse::<MaterialHandle>().is_err()),
        )
    })
}

/// [`unmatched_line`] as of the last material or model that drew for the first time.
static UNMATCHED: Mutex<Option<String>> = Mutex::new(None);

/// Repeats the names that mean nothing, beside the results they are missing from.
pub(super) fn say_unmatched() {
    if let Some(line) = UNMATCHED.lock().unwrap().as_deref() {
        eprintln!("{line}");
    }
}

/// A material system's part of the diagnostic.
#[derive(Default)]
pub struct MaterialCost {
    /// Not drawn in the colour passes of the frame being recorded.
    pub(super) left_out: Vec<MaterialHandle>,
    /// Kept only while the diagnostic is [`wanted`].
    sources: HashMap<MaterialHandle, Source>,
    /// Named in the legend.
    listed: HashSet<MaterialHandle>,
    /// The names of `BLOOM_MATERIAL_COST` were held against the materials that drew.
    names_checked: bool,
    /// How many materials and model materials had drawn when [`UNMATCHED`] was last made.
    held_against: Option<usize>,
    /// Frames of the diagnostic.
    frames: u32,
}

impl MaterialCost {
    /// The materials a colour pass leaves out; `None` (nearly always) if there are none.
    pub(super) fn left_out(&self) -> Option<&[MaterialHandle]> {
        if self.left_out.is_empty() {
            None
        } else {
            Some(&self.left_out)
        }
    }

    pub(super) fn compiled(&mut self, material: MaterialHandle, wgsl: &str) {
        if wanted() {
            self.sources.insert(material, Source::new(wgsl));
        }
    }

    /// The file `material` was compiled from.
    pub(super) fn compiled_from(&mut self, material: MaterialHandle, path: &std::path::Path) {
        if let Some(source) = self.sources.get_mut(&material) {
            source.file = path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned());
        }
    }

    /// `material` was compiled again from its edited file, under the handle `temporary`, and
    /// its new pipeline has moved to its own handle: the source follows, and the legend names
    /// the material again.
    pub(super) fn reloaded(&mut self, material: MaterialHandle, temporary: MaterialHandle) {
        if let Some(mut source) = self.sources.remove(&temporary) {
            source.file = self.sources.remove(&material).and_then(|old| old.file);
            self.sources.insert(material, source);
            self.listed.remove(&material);
            // (the new source may answer to a name that matched nothing)
            self.held_against = None;
        }
    }

    /// `bucket` and source of a material, for the legend and the table.
    fn describe(
        &self,
        pipelines: &[Option<MaterialPipeline>],
        material: MaterialHandle,
    ) -> (String, String) {
        let bucket = (material as usize)
            .checked_sub(1)
            .and_then(|index| pipelines.get(index))
            .and_then(Option::as_ref)
            .map_or_else(
                || "gone".to_string(),
                |pipeline| format!("{:?}", pipeline.bucket).to_lowercase(),
            );
        let source = self.sources.get(&material).map(Source::text);
        (bucket, source.unwrap_or_default())
    }
}

/// What an entry of a round leaves out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Target {
    /// A custom material.
    Material(MaterialHandle),
    /// A cached model, all its materials (model_cost.rs).
    Model(u32),
    /// A glTF material of a cached model.
    ModelMaterial(u32),
}

/// What a material was asked to draw in a frame, before any culling.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Drawn {
    draws: u64,
    instances: u64,
    triangles: u64,
}

impl Drawn {
    /// One more draw, of `instances` times `triangles`.
    pub(super) fn add(&mut self, instances: u64, triangles: u64) {
        self.draws += 1;
        self.instances += instances;
        self.triangles += triangles * instances;
    }

    fn most(self, other: Self) -> Self {
        Self {
            draws: self.draws.max(other.draws),
            instances: self.instances.max(other.instances),
            triangles: self.triangles.max(other.triangles),
        }
    }
}

pub(super) type Frame = BTreeMap<Target, Drawn>;

/// One line of the table.
struct Entry {
    /// `None`: the control, which leaves nothing out.
    target: Option<Target>,
    /// The most in one frame of its block.
    drawn: Drawn,
    /// Its block of windows, once a frame of it counted.
    block: Option<Block>,
}

/// A finished round.
struct Round {
    number: u32,
    entries: Vec<Entry>,
}

/// Round after round over the materials: one block of `perf_ab`'s windows for each entry, the
/// control first.
struct Sweep {
    number: u32,
    /// The block of the round's first entry.
    first_block: u32,
    entries: Vec<Entry>,
    /// Drew something since the round began: the next round's entries.
    seen: BTreeSet<Target>,
}

/// What [`Sweep::frame`] decides.
#[derive(Default)]
struct Step {
    left_out: Option<Target>,
    finished: Option<Round>,
}

impl Sweep {
    const fn new() -> Self {
        Self {
            number: 0,
            first_block: 0,
            entries: Vec::new(),
            seen: BTreeSet::new(),
        }
    }

    fn start(&mut self, block: u32) {
        let targets = std::mem::take(&mut self.seen);
        self.entries = std::iter::once(None)
            .chain(targets.into_iter().map(Some))
            .map(|target| Entry {
                target,
                drawn: Drawn::default(),
                block: None,
            })
            .collect();
        self.number += 1;
        self.first_block = block;
    }

    /// A frame at `place` (`None`: warm-up) is about to be recorded, with what was asked to be
    /// drawn in it.
    fn frame(&mut self, place: Option<Place>, drawn: &Frame) -> Step {
        self.seen.extend(drawn.keys());
        let Some(place) = place else {
            return Step::default();
        };
        let mut finished = None;
        if self.entries.is_empty() {
            self.start(place.block);
        } else if (place.block - self.first_block) as usize >= self.entries.len() {
            finished = Some(Round {
                number: self.number,
                entries: std::mem::take(&mut self.entries),
            });
            self.start(place.block);
        }
        let entry = &mut self.entries[(place.block - self.first_block) as usize];
        if let Some(now) = entry.target.and_then(|target| drawn.get(&target)) {
            entry.drawn = entry.drawn.most(*now);
        }
        Step {
            left_out: entry.target.filter(|_| perf_ab::is_off(place.window)),
            finished,
        }
    }

    /// The times of a frame given to [`Self::frame`], for the entry whose turn it was then. A
    /// frame of a round already printed no longer counts.
    fn record(&mut self, place: Place, gpu_ms: f64, cpu_ms: f64, pass_ms: Option<f64>) {
        let at = place.block.checked_sub(self.first_block);
        if let Some(entry) = at.and_then(|at| self.entries.get_mut(at as usize)) {
            let block = entry.block.get_or_insert(Block::new(place.block));
            block.record(place, gpu_ms, cpu_ms, pass_ms);
        }
    }
}

impl Round {
    /// Whether a pass took any time in the round.
    fn has_pass_time(&self) -> bool {
        let mut blocks = self.entries.iter().filter_map(|entry| entry.block.as_ref());
        blocks.any(Block::has_pass_time)
    }

    /// The printed table, the dearest material first, by the frame. An entry without a time comes
    /// last. With a time of `pass`, three more columns give the same in that pass. `describe` gives
    /// an entry's first column, its bucket and its source.
    fn table(
        &self,
        describe: impl Fn(Target) -> (String, String, String),
        pass: Option<&str>,
    ) -> String {
        let pass = pass.filter(|_| self.has_pass_time());
        let mut rows: Vec<_> = self
            .entries
            .iter()
            .map(|entry| (entry, entry.block.as_ref().and_then(Block::cost_of_on)))
            .collect();
        rows.sort_by(|(_, a), (_, b)| {
            let mean = |cost: &Option<perf_ab::Cost>| cost.map_or(f64::NEG_INFINITY, |c| c.mean);
            mean(b).total_cmp(&mean(a))
        });
        let targets = self.entries.len() - 1;
        let is_model = |entry: &Entry| !matches!(entry.target, None | Some(Target::Material(_)));
        let models = self.entries.iter().any(is_model);
        let what = if models { "entries" } else { "materials" };
        let mut table = format!(
            "bloom material-cost round {}: {targets} {what}, GPU ms saved by leaving each out",
            self.number
        );
        let blocks = self.entries.iter().filter_map(|entry| entry.block.as_ref());
        if let Some(ms) = perf_ab::mean_on_ms(blocks.clone()) {
            let _ = write!(table, " of a frame of {ms:.3}");
        }
        if let (Some(pass), Some(ms)) = (pass, perf_ab::mean_on_pass_ms(blocks)) {
            let _ = write!(table, ", and of its pass {pass} of {ms:.3}");
        }
        let _ = write!(
            table,
            "\n{:>8} {:<11} {:>6} {:>10} {:>11} {:>8} {:>8} {:>8}",
            "material", "bucket", "draws", "instances", "triangles", "mean", "least", "greatest"
        );
        if pass.is_some() {
            let _ = write!(table, " {:>8} {:>8} {:>8}", "pass", "least", "greatest");
        }
        table.push_str("  source");
        for (entry, cost) in rows {
            table.push('\n');
            let source = if let Some(target) = entry.target {
                let (name, bucket, source) = describe(target);
                let Drawn {
                    draws,
                    instances,
                    triangles,
                } = entry.drawn;
                let _ = write!(
                    table,
                    "{name:>8} {bucket:<11} {draws:>6} {instances:>10} {triangles:>11}"
                );
                source
            } else {
                let _ = write!(
                    table,
                    "{:>8} {:<11} {:>6} {:>10} {:>11}",
                    "control", "-", "-", "-", "-"
                );
                "nothing left out: the noise".to_string()
            };
            let mut columns = |cost: Option<perf_ab::Cost>| {
                let _ = match cost {
                    Some(cost) => write!(
                        table,
                        " {:>8.3} {:>8.3} {:>8.3}",
                        cost.mean, cost.least, cost.most
                    ),
                    None => write!(table, " {:>8} {:>8} {:>8}", "-", "-", "-"),
                };
            };
            columns(cost);
            if pass.is_some() {
                columns(entry.block.as_ref().and_then(Block::pass_cost_of_on));
            }
            let _ = write!(table, "  {source}");
        }
        table.push_str(
            "\nLower bounds: what lies behind a material left out is shaded instead. They do not add \
             up, and the CPU waits for the GPU in every frame. Least and greatest: of the pairs of \
             neighbouring windows.",
        );
        if models {
            table.push_str(
                "\nA model left out keeps its depth where the depth prepass draws it: there nothing \
                 behind it is shaded.",
            );
        }
        table
    }
}

static SWEEP: Mutex<Sweep> = Mutex::new(Sweep::new());

/// The times of a frame of the round (`perf_ab::count`).
pub(super) fn record_frame(place: Place, gpu_ms: f64, cpu_ms: f64, pass_ms: Option<f64>) {
    let mut sweep = SWEEP.lock().unwrap();
    sweep.record(place, gpu_ms, cpu_ms, pass_ms);
}

impl Renderer {
    /// Once per frame, after its draws were submitted and before anything is recorded.
    pub(super) fn begin_diagnostic_frame(&mut self) {
        perf_ab::begin_frame();
        let (materials, models) = (wanted(), self.model_cost.wanted());
        if !materials && !models {
            return;
        }
        let mut round = if materials {
            self.leave_materials_out()
        } else {
            Frame::new()
        };
        let looked = models.then(|| self.look_at_models(&mut round));
        self.hold_names_against_drawn();
        let turn = config().sweep.then(|| self.step_round(&round)).flatten();
        if let Some(Target::Material(material)) = turn {
            self.material_system.cost.left_out.push(material);
        }
        if let Some(looked) = looked {
            self.leave_models_out(&looked, turn);
        }
    }

    /// Keeps the line of the names that mean nothing up to date. Where no table and no line of
    /// `BLOOM_PERF_AB` will carry it, it is said here, once a block's length of frames.
    fn hold_names_against_drawn(&mut self) {
        let drawn = self.material_system.cost.listed.len() + self.model_cost.drawn();
        if self.material_system.cost.held_against != Some(drawn) {
            let config = config();
            let cost = &self.material_system.cost;
            let names = [&config.skip, &config.alternate, &config.only];
            let materials = names
                .into_iter()
                .flat_map(|names| unmatched_materials(names, &cost.listed, &cost.sources));
            let line = unmatched_line(materials.chain(self.model_cost.unmatched()));
            *UNMATCHED.lock().unwrap() = line;
            self.material_system.cost.held_against = Some(drawn);
        }
        let cost = &mut self.material_system.cost;
        cost.frames += 1;
        let carried =
            sweeping() || !perf_ab::alternating().is_empty() && perf_ab::gpu_time_enabled();
        let since = cost.frames.saturating_sub(perf_ab::first_frame());
        if !carried && since > 0 && since % perf_ab::BLOCK_FRAMES == 0 {
            say_unmatched();
        }
    }

    /// Settles which custom materials the frame leaves out for a tag, and returns those of the
    /// round.
    fn leave_materials_out(&mut self) -> Frame {
        let config = config();
        let drawn = self.drawn_materials();
        let system = &mut self.material_system;
        let off = perf_ab::in_off_window();
        let is_out = |material: MaterialHandle, cost: &MaterialCost, names: &[String]| {
            let source = cost.sources.get(&material);
            names.iter().any(|name| is_named(name, material, source))
        };
        let mut left_out = Vec::new();
        let mut round = Frame::new();
        for (&material, &drawn) in &drawn {
            let skipped = is_out(material, &system.cost, &config.skip);
            let alternates = is_out(material, &system.cost, &config.alternate);
            if skipped || alternates && off {
                left_out.push(material);
            }
            if config.all || is_out(material, &system.cost, &config.only) {
                round.insert(Target::Material(material), drawn);
            }
            if system.cost.listed.insert(material) {
                let (bucket, source) = system.cost.describe(&system.pipelines, material);
                let state = match (skipped, alternates) {
                    (true, _) => " (left out)",
                    (_, true) => " (left out in the off windows)",
                    _ => "",
                };
                eprintln!("bloom material {material}: {bucket}, {source}{state}");
            }
        }
        if !config.only.is_empty()
            && perf_ab::place_now().is_some()
            && !std::mem::replace(&mut system.cost.names_checked, true)
        {
            let unknown = unknown(&config.only, &system.cost.listed, &system.cost.sources);
            if !unknown.is_empty() {
                eprintln!(
                    "bloom material-cost: no material that has drawn so far is named {}; a name is a handle, a file or a #hash of the \"bloom material\" lines above",
                    unknown.join(", ")
                );
            }
        }
        system.cost.left_out = left_out;
        round
    }

    /// The round's next frame, with what it draws of the round's entries: the one to leave out.
    fn step_round(&self, drawn: &Frame) -> Option<Target> {
        let step = SWEEP.lock().unwrap().frame(perf_ab::place_now(), drawn);
        if let Some(round) = step.finished {
            let system = &self.material_system;
            let describe = |target| match target {
                Target::Material(material) => {
                    let (bucket, source) = system.cost.describe(&system.pipelines, material);
                    (material.to_string(), bucket, source)
                }
                model => self.model_cost.describe(model),
            };
            let pass = perf_ab::timed_pass();
            eprintln!("{}", round.table(describe, pass));
            say_unmatched();
            if let Some(pass) = pass.filter(|_| !round.has_pass_time()) {
                perf_ab::say_pass_missing(pass);
            }
        }
        step.left_out
    }

    /// What each custom material was asked to draw this frame.
    fn drawn_materials(&self) -> BTreeMap<MaterialHandle, Drawn> {
        let system = &self.material_system;
        let mut drawn = BTreeMap::<MaterialHandle, Drawn>::new();
        for command in system.commands.iter().chain(&system.translucent_commands) {
            let triangles = self
                .model_gpu_cache
                .get(&command.mesh_handle)
                .and_then(|meshes| meshes.as_ref())
                .and_then(|meshes| meshes.get(command.mesh_idx))
                .map_or(0, |mesh| u64::from(mesh.index_count / 3));
            let instances = command.instance.map_or(1, |info| u64::from(info.count));
            let sum = drawn.entry(command.material).or_default();
            sum.add(instances, triangles);
        }
        drawn
    }
}

#[cfg(test)]
#[path = "material_cost_tests.rs"]
mod tests;
