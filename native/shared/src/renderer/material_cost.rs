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
//! its extension), or `#` and the hash of its source. A legend line names each material the
//! first time it draws.
//!
//! Left out are the draws in the colour passes: the main view, the translucent pass, the planar
//! reflections and the upscaler's reactive mask. The shadow maps still hold them. The depth
//! prepass and the ray scene never do, left out or not.
//!
//! The variables are read once. With none set the list of materials left out stays empty: a
//! frame pays one cached check for it, and a dispatch another.

use super::material_pipeline::MaterialPipeline;
use super::material_system::MaterialHandle;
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
    /// The materials of the round; empty: all.
    only: Vec<String>,
}

/// The materials `BLOOM_MATERIAL_COST` asks for, none for all of them (`1`). `None`: no round.
fn round_of(value: &str) -> Option<Vec<String>> {
    match value.trim() {
        "" | "0" => None,
        "1" => Some(Vec::new()),
        list => {
            let names: Vec<String> = list
                .split(',')
                .map(|name| name.trim().trim_start_matches(TAG).trim().to_string())
                .filter(|name| !name.is_empty())
                .collect();
            (!names.is_empty()).then_some(names)
        }
    }
}

fn config() -> &'static Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let only = round_of(&std::env::var("BLOOM_MATERIAL_COST").unwrap_or_default());
        let mut sweep = only.is_some();
        if sweep && !perf_ab::gpu_time_enabled() {
            eprintln!("bloom material-cost: off, it needs BLOOM_GPU_TIME=1");
            sweep = false;
        }
        if sweep && !perf_ab::alternating().is_empty() {
            eprintln!("bloom material-cost: off, BLOOM_PERF_AB uses the same windows");
            sweep = false;
        }
        let skip = std::env::var("BLOOM_SKIP").unwrap_or_default();
        Config {
            skip: names(skip.split(','), TAG),
            alternate: names(
                perf_ab::alternating().iter().map(String::as_str),
                &format!("skip:{TAG}"),
            ),
            sweep,
            only: only.unwrap_or_default(),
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

/// Whether any of the variables names a material or asks for the round of all.
fn wanted() -> bool {
    let config = config();
    config.sweep || !config.skip.is_empty() || !config.alternate.is_empty()
}

/// Whether `perf_ab`'s windows belong to the round of all materials.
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
        self.file.as_deref().is_some_and(|file| {
            let stem = file.rsplit_once('.').map_or(file, |(stem, _)| stem);
            name == file || name == stem
        })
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

/// What a material was asked to draw in a frame, before any culling.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Drawn {
    draws: u64,
    instances: u64,
    triangles: u64,
}

impl Drawn {
    fn most(self, other: Self) -> Self {
        Self {
            draws: self.draws.max(other.draws),
            instances: self.instances.max(other.instances),
            triangles: self.triangles.max(other.triangles),
        }
    }
}

type Frame = BTreeMap<MaterialHandle, Drawn>;

/// One line of the table.
struct Entry {
    /// `None`: the control, which leaves nothing out.
    material: Option<MaterialHandle>,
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
    /// Drew something since the round began: the next round's materials.
    seen: BTreeSet<MaterialHandle>,
}

/// What [`Sweep::frame`] decides.
#[derive(Default)]
struct Step {
    left_out: Option<MaterialHandle>,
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
        let materials = std::mem::take(&mut self.seen);
        self.entries = std::iter::once(None)
            .chain(materials.into_iter().map(Some))
            .map(|material| Entry {
                material,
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
        if let Some(now) = entry.material.and_then(|material| drawn.get(&material)) {
            entry.drawn = entry.drawn.most(*now);
        }
        Step {
            left_out: entry.material.filter(|_| perf_ab::is_off(place.window)),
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
    /// last. With a time of `pass`, three more columns give the same in that pass.
    fn table(
        &self,
        describe: impl Fn(MaterialHandle) -> (String, String),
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
        let materials = self.entries.len() - 1;
        let mut table = format!(
            "bloom material-cost round {}: {materials} materials, GPU ms saved by leaving each out",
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
            let source = if let Some(material) = entry.material {
                let (bucket, source) = describe(material);
                let Drawn {
                    draws,
                    instances,
                    triangles,
                } = entry.drawn;
                let _ = write!(
                    table,
                    "{material:>8} {bucket:<11} {draws:>6} {instances:>10} {triangles:>11}"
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
        if wanted() {
            self.leave_materials_out();
        }
    }

    fn leave_materials_out(&mut self) {
        let config = config();
        let drawn = self.drawn_materials();
        let system = &mut self.material_system;
        let off = perf_ab::in_off_window();
        let is_out = |material: MaterialHandle, cost: &MaterialCost, names: &[String]| {
            let source = cost.sources.get(&material);
            names.iter().any(|name| is_named(name, material, source))
        };
        let mut left_out = Vec::new();
        for &material in drawn.keys() {
            let skipped = is_out(material, &system.cost, &config.skip);
            let alternates = is_out(material, &system.cost, &config.alternate);
            if skipped || alternates && off {
                left_out.push(material);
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
        if config.sweep {
            let place = perf_ab::place_now();
            if place.is_some() && !std::mem::replace(&mut system.cost.names_checked, true) {
                let unknown = unknown(&config.only, &system.cost.listed, &system.cost.sources);
                if !unknown.is_empty() {
                    eprintln!(
                        "bloom material-cost: no material that has drawn so far is named {}; a name is a handle, a file or a #hash of the \"bloom material\" lines above",
                        unknown.join(", ")
                    );
                }
            }
            let mut drawn = drawn;
            if !config.only.is_empty() {
                drawn.retain(|material, _| is_out(*material, &system.cost, &config.only));
            }
            let step = SWEEP.lock().unwrap().frame(place, &drawn);
            left_out.extend(step.left_out);
            if let Some(round) = step.finished {
                let describe = |material| system.cost.describe(&system.pipelines, material);
                let pass = perf_ab::timed_pass();
                eprintln!("{}", round.table(describe, pass));
                if let Some(pass) = pass.filter(|_| !round.has_pass_time()) {
                    perf_ab::say_pass_missing(pass);
                }
            }
        }
        system.cost.left_out = left_out;
    }

    /// What each custom material was asked to draw this frame.
    fn drawn_materials(&self) -> Frame {
        let system = &self.material_system;
        let mut drawn = Frame::new();
        for command in system.commands.iter().chain(&system.translucent_commands) {
            let triangles = self
                .model_gpu_cache
                .get(&command.mesh_handle)
                .and_then(|meshes| meshes.as_ref())
                .and_then(|meshes| meshes.get(command.mesh_idx))
                .map_or(0, |mesh| u64::from(mesh.index_count / 3));
            let instances = command.instance.map_or(1, |info| u64::from(info.count));
            let sum = drawn.entry(command.material).or_default();
            sum.draws += 1;
            sum.instances += instances;
            sum.triangles += triangles * instances;
        }
        drawn
    }
}

#[cfg(test)]
#[path = "material_cost_tests.rs"]
mod tests;
