//! What the textures of the game take, by what they are for (`getTextureMemory`), and the budget
//! over all of them (`setTextureBudget`): what can't stream comes off it, and the streamed textures
//! share the rest (budget.rs, ../texture_streaming_plan.rs).
//!
//! In the budget is every texture that holds a picture. What a pass draws into is shown beside it:
//! render targets and shadow maps follow the resolution and the settings, and a change of the render
//! scale must not blur the textures.
//!
//! The textures are counted from what the renderer holds, by their size and format, so the
//! categories are there on every backend. Only Bloom's Metal counts every texture as it is made; there
//! what is left over is `other`. Elsewhere `other` is not known, and the budget is met by what is.

use super::budget::{over, share, Budget, Lowest, COUNT_EVERY};
use super::pressure::{Bytes, Pressure};
use super::{budget_bytes, plan, TextureStreaming, FLOOR_DIM};
use crate::app_services::memory_figures::texture_bytes;
use crate::app_services::memory_warning::{self, MemoryPressure};
use crate::device_class;
use crate::gpu;
use crate::renderer::Renderer;
use std::collections::HashMap;
use std::path::Path;

const MIB: f64 = 1024.0 * 1024.0;

/// `set_texture_budget`: what suits the device (`TEXTURE_BUDGET_AUTO`).
const AUTO: f64 = -1.0;
/// Frames between two looks at the system's memory pressure. (A notification is seen on the next.)
const LOOK_EVERY: u32 = 30;

/// What a texture that doesn't stream is for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Owner {
    /// A model's, or an open world's tile's, in the GPU's compressed blocks.
    ModelBlocks,
    /// A model's, as plain texels: PNG, JPEG, an alpha mask's.
    ModelUncompressed,
    Arrays,
    Fabrics,
    Imposters,
    /// The interface's, the fonts', and those the game loads or makes itself.
    Images,
    /// The sky, its light and the tables of both.
    Environment,
    /// A texture of the game's a pass draws into: beside the budget.
    Target,
}

/// The owners inside the budget, in the order of `Owner`, by their names in the log.
const NAMES: [&str; 7] = [
    "model blocks",
    "model uncompressed",
    "arrays",
    "fabrics",
    "imposters",
    "images",
    "environment",
];

/// Every texture's bytes as the backend counts them.
#[derive(Clone, Copy, Debug)]
pub(super) struct Live {
    /// Of those no pass draws into (`Kind::Texture`).
    pub pictures: u64,
    /// Of those one does (`Kind::RenderTarget`).
    pub targets: u64,
}

fn live() -> Option<Live> {
    use gpu::memory::{counted, live, Kind};
    // The count is the process's, and unit tests share theirs with other renderers: they say what
    // it is (`count_textures`).
    if cfg!(test) || !counted() {
        return None;
    }
    let bytes = |kind| live(kind).max(0) as u64;
    Some(Live {
        pictures: bytes(Kind::Texture),
        targets: bytes(Kind::RenderTarget),
    })
}

/// The budget, and what the textures were last counted at.
#[derive(Default)]
pub(in crate::renderer) struct Memory {
    pub(super) budget: Budget,
    /// The slots of models' textures, each with its file's name where that is known. All others in
    /// the renderer's list are images. (A slot is never used again, so none has to leave.)
    models: HashMap<u32, Option<Box<str>>>,
    /// Bytes in the budget that can't stream.
    fixed: u64,
    other: Lowest,
    /// What there was at the last count, to count again when it changed.
    shape: [usize; 4],
    ticks: u32,
    counted: bool,
    /// The log has said that the budget can't be met.
    over_said: bool,
    /// What a shortage of memory takes off the streamed textures.
    pressure: Pressure,
    /// Since when `pressure` counts its seconds.
    since: Option<crate::Instant>,
    looked: u32,
    /// What `texture_memory_figure` reads.
    figures: TextureMemory,
}

/// What `getTextureMemory` gives (src/textures/budget.ts), in bytes where nothing else is said.
/// `None`: this backend doesn't count it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TextureMemory {
    /// 0: none.
    pub budget: u64,
    /// What of the budget the streamed textures may take, less while memory is short.
    pub share: u64,
    /// All in the budget: `streamed` and `fixed`.
    pub total: u64,
    /// All that can't stream.
    pub fixed: u64,
    /// What the budget can't be met by, with every streamed texture at its small levels.
    pub over: u64,
    /// The streamed textures' levels in place.
    pub streamed: u64,
    /// By owner, in the order of `NAMES`.
    pub owners: [u64; NAMES.len()],
    /// What the engine has no name for.
    pub other: Option<u64>,
    pub render_targets: Option<u64>,
    pub shadow_maps: u64,
    /// What the streamed textures would take at the size the screen and the game ask of them, at the
    /// size the budget lets them have, and whole.
    pub wanted: u64,
    pub due: u64,
    pub whole: u64,
    /// What is missing to what is asked, and of how many textures.
    pub short: u64,
    pub short_textures: u32,
    /// Levels taken off the scene and off the figures to fit; 99: all are at their small levels.
    pub blur_scene: u32,
    pub blur_figures: u32,
    /// Textures of `raiseModelTextures` that are not at the size asked.
    pub held_short: u32,
}

impl TextureMemory {
    /// The figures by number, as `getTextureMemory` reads them: megabytes, or a count.
    fn figure(&self, what: u32) -> Option<f64> {
        let mb = |bytes: u64| Some(bytes as f64 / MIB);
        let known = |bytes: Option<u64>| Some(bytes.map_or(-1.0, |bytes| bytes as f64 / MIB));
        match what {
            0 => mb(self.budget),
            1 => mb(self.share),
            2 => mb(self.total),
            3 => mb(self.fixed),
            4 => mb(self.over),
            5 => mb(self.streamed),
            6..=12 => mb(self.owners[what as usize - 6]),
            13 => known(self.other),
            14 => known(self.render_targets),
            15 => mb(self.shadow_maps),
            16 => mb(self.wanted),
            17 => mb(self.due),
            18 => mb(self.whole),
            19 => mb(self.short),
            20 => Some(f64::from(self.short_textures)),
            21 => Some(f64::from(self.blur_scene)),
            22 => Some(f64::from(self.blur_figures)),
            23 => Some(f64::from(self.held_short)),
            _ => None,
        }
    }
}

impl Memory {
    /// The textures give room to a shortage of memory.
    pub(super) fn pressed(&self) -> bool {
        self.budget.bytes().is_some() && self.pressure.on()
    }
}

impl TextureStreaming {
    #[cfg(test)]
    pub(super) fn memory_figures(&self) -> TextureMemory {
        self.memory.figures
    }

    /// The system's memory pressure at `now`, in seconds.
    pub(super) fn note_pressure(&mut self, pressure: MemoryPressure, now: f64, covered: bool) {
        let bytes = Bytes {
            share: self.uncapped_limit(covered),
            used: self.resident_bytes().0,
        };
        if self.memory.pressure.note(pressure, now, bytes) {
            crate::ffi::log_error(&format!(
                "bloom: memory is short ({pressure:?}): the streamed textures, {:.0} MB now, keep to \
                 {:.0} MB for a while",
                bytes.used as f64 / MIB,
                self.limit(covered) as f64 / MIB
            ));
        }
    }

    /// Every frame with a budget.
    fn watch_pressure(&mut self, covered: bool) {
        // The system's word and the clock are the machine's: unit tests say both themselves
        // (`note_pressure`).
        if cfg!(test) {
            return;
        }
        let memory = &mut self.memory;
        let notice = memory_warning::NOTICE.take();
        memory.looked += 1;
        let look = memory.looked >= LOOK_EVERY;
        if !look && notice == MemoryPressure::Normal {
            return;
        }
        memory.looked = 0;
        let now = memory
            .since
            .get_or_insert_with(crate::Instant::now)
            .elapsed();
        let pressure = notice.max(memory_warning::system_pressure());
        self.note_pressure(pressure, now.as_secs_f64(), covered);
    }

    /// Bytes of the levels that always stay.
    fn floor_bytes(&self) -> u64 {
        self.resident_bytes().1
    }

    /// The streamed textures' part of the figures.
    fn count_streamed(&self, into: &mut TextureMemory) {
        let blur = self.plan_state.blur();
        (into.blur_scene, into.blur_figures) = (blur.0, blur.1);
        for entry in self.entries.values() {
            let at = |level: u32| entry.chain_bytes.get(level as usize).copied().unwrap_or(0);
            let off = match entry.kind {
                plan::Kind::Held => blur.2,
                plan::Kind::Figure => blur.1,
                plan::Kind::Scene => blur.0,
                plan::Kind::Unseen => 0, // (nothing asks: `planned` is its floor)
            };
            let (now, wanted) = (at(entry.resident_level), at(entry.planned));
            into.streamed += now;
            into.wanted += wanted;
            into.due += at((entry.planned + off).min(entry.floor_level));
            into.whole += at(0);
            into.short += wanted.saturating_sub(now);
            into.short_textures += u32::from(entry.resident_level > entry.planned);
            let held_short = entry
                .asked
                .is_some_and(|asked| entry.resident_level > asked);
            into.held_short += u32::from(held_short);
        }
    }
}

impl Renderer {
    /// `slot` was made for a model, from the file `source`.
    pub(crate) fn note_model_texture(&mut self, slot: u32, source: Option<&Path>) {
        let name = source.and_then(Path::file_name);
        let name = name.map(|name| name.to_string_lossy().into());
        let models = &mut self.texture_streaming.memory.models;
        models.entry(slot).or_insert(name);
    }

    /// The textures in `slots` were made for a model (`commitModel`).
    /// (`pub`: `define_core_ffi` expands a call to it in the platform crates.)
    pub fn note_model_textures(&mut self, slots: &[u32]) {
        for &slot in slots {
            self.note_model_texture(slot, None);
        }
    }

    /// A model's import has made every texture from `first` on.
    pub(crate) fn note_imported_textures(&mut self, first: u32) {
        let source = self.texture_streaming.current_source.clone();
        for slot in first..self.textures.len() as u32 {
            self.note_model_texture(slot, source.as_deref());
        }
    }

    /// Every texture the engine has a name for and that doesn't stream.
    fn each_fixed_texture(&self, visit: &mut dyn FnMut(Owner, Option<u32>, &gpu::Texture)) {
        let streaming = &self.texture_streaming;
        for (slot, texture) in self.textures.iter().enumerate() {
            // (an unloaded slot shows slot 0's white texture)
            if slot == 0 || self.texture_sizes.get(slot) == Some(&(0, 0)) {
                continue;
            }
            let at = slot as u32;
            if streaming.entries.contains_key(&at) {
                continue;
            }
            let owner = if is_target(texture) {
                Owner::Target
            } else if !streaming.memory.models.contains_key(&at) {
                Owner::Images
            } else if texture.format().block_dimensions() != (1, 1) {
                Owner::ModelBlocks
            } else {
                Owner::ModelUncompressed
            };
            visit(owner, Some(at), texture);
        }
        for array in self.material_system.texture_arrays.iter().flatten() {
            visit(Owner::Arrays, None, &array.texture);
        }
        for texture in self.fabric_layer.textures() {
            visit(Owner::Fabrics, None, texture);
        }
        for texture in self.imposters.iter().flat_map(|system| system.textures()) {
            visit(Owner::Imposters, None, texture);
        }
        let environment = [
            self.sky_texture.as_ref(),
            self.env_diffuse_texture.as_ref(),
            Some(&self.procedural_sky_equirect_texture),
            Some(&self.procedural_env_diffuse_texture),
            Some(&self._sky_view_lut_texture),
            Some(&self._aerial_perspective_texture),
            Some(&self._scene_env_default_texture),
            Some(&self._brdf_lut_texture),
            Some(&self._atmosphere_transmittance_texture),
            Some(&self._atmosphere_multi_scattering_texture),
        ];
        for texture in environment.into_iter().flatten() {
            visit(Owner::Environment, None, texture);
        }
    }

    /// Count the textures again, `live` being what the backend counts.
    pub(super) fn count_textures(&mut self, live: Option<Live>) {
        let mut figures = TextureMemory::default();
        // of the owners', what the backend counts with the targets: a pass made the sky's light
        let mut drawn = 0;
        self.each_fixed_texture(&mut |owner, _, texture| {
            if owner == Owner::Target {
                return;
            }
            let bytes = texture_bytes(texture);
            figures.owners[owner as usize] += bytes;
            if is_target(texture) {
                drawn += bytes;
            }
        });
        self.texture_streaming.count_streamed(&mut figures);
        // (the first four of the features: cascades, character tiles, lamps, virtual pages)
        figures.shadow_maps = self.gpu_bytes_by_feature()[..4].iter().sum();
        let named: u64 = figures.owners.iter().sum();
        let floors = self.texture_streaming.floor_bytes();
        let shape = self.texture_shape();
        let covered = self.scene_cover.covered();

        let memory = &mut self.texture_streaming.memory;
        if let Some(live) = live {
            let pictures = named - drawn + figures.streamed;
            memory.other.note(live.pictures.saturating_sub(pictures));
            figures.other = Some(memory.other.get());
            figures.render_targets = Some(live.targets.saturating_sub(drawn));
        }
        figures.fixed = named + figures.other.unwrap_or(0);
        figures.total = figures.fixed + figures.streamed;
        if let Some(budget) = memory.budget.bytes() {
            figures.budget = budget;
            figures.over = over(budget, figures.fixed, floors);
        }
        memory.fixed = figures.fixed;
        memory.shape = shape;
        memory.ticks = 0;
        memory.counted = true;
        memory.figures = figures;
        if figures.budget > 0 {
            let share = self.texture_streaming.limit(covered);
            self.texture_streaming.memory.figures.share = share;
        }
        self.say_texture_budget_over();
    }

    /// Once in the log when the budget can't be met, with what holds it.
    fn say_texture_budget_over(&mut self) {
        let memory = &mut self.texture_streaming.memory;
        let figures = &memory.figures;
        if figures.over == 0 {
            memory.over_said = false;
        } else if !memory.over_said {
            memory.over_said = true;
            crate::ffi::log_error(&format!(
                "bloom: setTextureBudget: {:.0} MB can't be met, by {:.0} MB: the textures that \
                 don't stream take {:.0} ({}). The streamed ones keep their small levels only",
                figures.budget as f64 / MIB,
                figures.over as f64 / MIB,
                figures.fixed as f64 / MIB,
                owners_line(figures),
            ));
        }
    }

    /// How many textures of each sort there are: another number, and they are counted again.
    fn texture_shape(&self) -> [usize; 4] {
        [
            self.textures.len(),
            self.material_system.texture_arrays.len(),
            self.fabric_layer.textures().count(),
            self.imposters.iter().map(|s| s.textures().count()).sum(),
        ]
    }

    /// Bytes the streamed textures may take this frame. The rest is counted again when one was made,
    /// and every `COUNT_EVERY` frames; not at all without a budget.
    pub(super) fn streamed_texture_limit(&mut self) -> u64 {
        let covered = self.scene_cover.covered();
        if self.texture_streaming.memory.budget.bytes().is_some() {
            let shape = self.texture_shape();
            self.texture_streaming.watch_pressure(covered);
            let memory = &mut self.texture_streaming.memory;
            memory.ticks += 1;
            if !memory.counted || memory.ticks >= COUNT_EVERY || memory.shape != shape {
                self.count_textures(live());
            }
        }
        self.texture_streaming.limit(covered)
    }

    /// Keep all the game's textures within `megabytes` (0: no budget, the default): what can't stream
    /// is counted, and the streamed ones share the rest. It turns streaming on for the textures loaded
    /// from here on, unless the game turned it off (`set_texture_streaming`). -1 (`AUTO`) takes the
    /// device's (`device_class::auto_texture_budget`). False for what is not a budget, and for `AUTO`
    /// on a system the table has no number for.
    pub fn set_texture_budget(&mut self, megabytes: f64) -> bool {
        let memory = &mut self.texture_streaming.memory;
        let megabytes = if megabytes == AUTO {
            let Some(auto) = device_class::auto_texture_budget() else {
                return false;
            };
            f64::from(auto)
        } else {
            megabytes
        };
        let Some(budget) = Budget::from_megabytes(megabytes, memory.budget) else {
            return false;
        };
        if memory.budget.bytes().is_none() {
            // a notice from before there was a budget is stale
            memory_warning::NOTICE.take();
            memory.pressure = Pressure::default();
        }
        memory.budget = budget;
        memory.counted = false;
        memory.over_said = false;
        true
    }

    /// The figures now. It looks at every texture: for a readout, not for every frame.
    pub fn texture_memory(&mut self) -> TextureMemory {
        self.count_textures(live());
        self.texture_streaming.memory.figures
    }

    /// The figure numbered `what` (`TextureMemory::figure`), -1 for one that is not known. 0 counts
    /// again; the others are of that same count, so that they fit together.
    pub fn texture_memory_figure(&mut self, what: u32) -> f64 {
        if what == 0 {
            self.texture_memory();
        }
        let figures = &self.texture_streaming.memory.figures;
        figures.figure(what).unwrap_or(-1.0)
    }

    /// The `most` largest textures that can't stream: bytes, and what each is.
    fn largest_fixed_textures(&self, most: usize) -> Vec<(u64, String)> {
        let mut all: Vec<Fixed> = Vec::new();
        self.each_fixed_texture(&mut |owner, slot, texture| {
            if owner != Owner::Target {
                let bytes = texture_bytes(texture);
                all.push((bytes, owner, slot, texture.size(), texture.format()));
            }
        });
        all.sort_by_key(|(bytes, ..)| std::cmp::Reverse(*bytes));
        all.truncate(most);
        let models = &self.texture_streaming.memory.models;
        let describe = |(bytes, owner, slot, size, format): Fixed| {
            let (width, height) = (size.width, size.height);
            let layers = match size.depth_or_array_layers {
                1 => String::new(),
                layers => format!("x{layers}"),
            };
            let file = slot
                .and_then(|slot| models.get(&slot)?.as_deref())
                .map(|name| format!(" of {name}"))
                .unwrap_or_default();
            let owner = NAMES[owner as usize];
            let what = format!("{width}x{height}{layers} {format:?} ({owner}{file})");
            (bytes, what)
        };
        all.into_iter().map(describe).collect()
    }

    /// The textures' part of the `BLOOM_MEM_STATS` line.
    pub(crate) fn texture_memory_line(&mut self) -> String {
        let figures = self.texture_memory();
        let mb = |bytes: u64| format!("{:.0}", bytes as f64 / MIB);
        let budget = match figures.budget {
            0 => "no budget".to_owned(),
            budget => format!(
                "budget {}, streamed may take {}, over by {}",
                mb(budget),
                mb(figures.share),
                mb(figures.over)
            ),
        };
        let largest: Vec<String> = (self.largest_fixed_textures(10).into_iter())
            .map(|(bytes, what)| format!("{} {what}", mb(bytes)))
            .collect();
        format!(
            "; textures (MB): {budget}, all {}, streamed {} of {} wanted, {}; short {} in {} \
             textures, blur scene {} figures {}; largest that don't stream: {}",
            mb(figures.total),
            mb(figures.streamed),
            mb(figures.wanted),
            owners_line(&figures),
            mb(figures.short),
            figures.short_textures,
            figures.blur_scene,
            figures.blur_figures,
            largest.join(", "),
        )
    }
}

impl TextureStreaming {
    /// Bytes the streamed textures may take when memory is not short.
    fn uncapped_limit(&self, covered: bool) -> u64 {
        let memory = &self.memory;
        let share = memory.budget.bytes().map_or(0, |budget| {
            share(budget, memory.fixed, self.floor_bytes(), covered)
        });
        memory.budget.limit(share, self.budget, budget_bytes())
    }

    fn limit(&self, covered: bool) -> u64 {
        let limit = self.uncapped_limit(covered);
        if !self.memory.pressed() {
            return limit;
        }
        self.memory.pressure.of(limit, self.floor_bytes())
    }

    /// The larger side of the levels a texture loaded now always keeps; `None` when it is not to
    /// stream.
    pub(super) fn floor_dim(&self) -> Option<u32> {
        let budget = self.memory.budget;
        let on = self
            .enabled
            .unwrap_or_else(|| budget.bytes().is_some() || super::enabled_by_environment());
        on.then(|| budget.floor_dim(FLOOR_DIM))
    }
}

/// A texture that doesn't stream, for the list of the largest.
type Fixed = (u64, Owner, Option<u32>, gpu::Extent3d, gpu::TextureFormat);

/// Whether a pass draws into it, which is how the backend tells its two kinds apart.
fn is_target(texture: &gpu::Texture) -> bool {
    let usage = texture.usage();
    usage.contains(gpu::TextureUsages::RENDER_ATTACHMENT)
}

/// `model blocks 12, ...` in MB.
fn owners_line(figures: &TextureMemory) -> String {
    let mb = |bytes: u64| bytes as f64 / MIB;
    let mut parts: Vec<String> = NAMES
        .iter()
        .zip(figures.owners)
        .map(|(name, bytes)| format!("{name} {:.0}", mb(bytes)))
        .collect();
    if let Some(other) = figures.other {
        parts.push(format!("other {:.0}", mb(other)));
    }
    parts.join(", ")
}
