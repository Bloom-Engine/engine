//! The tiles and their life (see the module's own comment).

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use super::collision::{Collision, TileCollision};
use super::entities::Entities;
use super::loader::{Done, Job, Loader, StagedPart};
use super::textures::{Resolve, SharedTexTable, TexKey, TexTable};
use super::{distance_xz, level_to_show, wanted, Config, Stats, LEVEL_FAR, LEVEL_NEAR};
use crate::models::ModelManager;
use crate::renderer::material_instancing::{InstanceLod, PackedInstances};
use crate::renderer::Renderer;
use crate::scene::SceneGraph;

enum Phase {
    Textures,
    Build,
    Warm,
}

struct Commit {
    parts: VecDeque<StagedPart>,
    /// Instance buffers still to upload: (class, instances).
    instances: Vec<(u32, PackedInstances)>,
    collision: Option<TileCollision>,
    phase: Phase,
    /// Textures phase: the part and texture being resolved, and the slots so far.
    part: usize,
    texture: usize,
    slots: Vec<Vec<u32>>,
    /// Build phase: the next mesh of the front part.
    mesh: usize,
    /// Warm phase: nodes before this one have been told to warm.
    warmed: usize,
}

enum State {
    Absent,
    Reading,
    Committing(Box<Commit>),
    Ready,
}

#[derive(PartialEq)]
enum Step {
    More,
    Wait,
    Done,
}

struct Level {
    parts: Vec<(PathBuf, u32)>,
    state: State,
    generation: u32,
    wanted: bool,
    nodes: Vec<f64>,
    /// Parts the game draws: (class, model handle, mesh count).
    models: Vec<(u32, f64, usize)>,
    textures: Vec<TexKey>,
    triangles: u64,
    /// Bytes of vertex and index data this level holds on the GPU.
    mesh_bytes: u64,
    /// The meshes whose texture density the mip streamer was told.
    density_keys: Vec<usize>,
    /// Instance files of this level: (file, class).
    instance_parts: Vec<(PathBuf, u32)>,
    /// Their buffers once resident: (class, instance buffer, instances).
    instances: Vec<(u32, u32, u32)>,
}

impl Level {
    fn new() -> Self {
        Self {
            parts: Vec::new(),
            state: State::Absent,
            generation: 0,
            wanted: false,
            nodes: Vec::new(),
            models: Vec::new(),
            textures: Vec::new(),
            triangles: 0,
            mesh_bytes: 0,
            density_keys: Vec::new(),
            instance_parts: Vec::new(),
            instances: Vec::new(),
        }
    }
    /// Whether the level has anything to load.
    fn has_parts(&self) -> bool {
        !self.parts.is_empty() || !self.instance_parts.is_empty()
    }
    fn ready(&self) -> bool {
        matches!(self.state, State::Ready)
    }
}

struct Tile {
    min: [f32; 3],
    max: [f32; 3],
    levels: [Level; 2],
    collision: Option<PathBuf>,
    /// The level whose nodes are visible: -1 none, else `LEVEL_*`.
    shown: i8,
    /// A cross-fade in progress: the level going out (-1 none), still
    /// drawn, and how far the fade is (0 to 1).
    fade_from: i8,
    fade: f32,
}

pub struct WorldStream {
    pub open: bool,
    pub config: Config,
    tiles: Vec<Tile>,
    loader: Option<Loader>,
    textures: SharedTexTable,
    focus: [f32; 3],
    velocity: [f32; 3],
    has_focus: bool,
    tick: u64,
    /// Seconds until the allocator is asked for its free pages back (0: not
    /// waiting): `Config::heap_return_seconds` after the last drop.
    heap_return_in: f32,
    reading: u32,
    read_ms_sum: f64,
    read_jobs: u32,
    pub stats: Stats,
    pub collision: Collision,
    pub entities: Entities,
    /// The distance thinning of each instance class (`set_class_lod`).
    class_lod: std::collections::BTreeMap<u32, InstanceLod>,
}

impl Default for WorldStream {
    fn default() -> Self {
        Self {
            open: false,
            config: Config::default(),
            tiles: Vec::new(),
            loader: None,
            textures: Arc::new(Mutex::new(TexTable::default())),
            focus: [0.0; 3],
            velocity: [0.0; 3],
            has_focus: false,
            tick: 0,
            heap_return_in: 0.0,
            reading: 0,
            read_ms_sum: 0.0,
            read_jobs: 0,
            stats: Stats::default(),
            collision: Collision::default(),
            entities: Entities::default(),
            class_lod: std::collections::BTreeMap::new(),
        }
    }
}

fn free_model(renderer: &mut Renderer, models: &mut ModelManager, handle: f64) {
    renderer.detach_model_virtual_geometry(handle.to_bits());
    renderer.evict_model_cache(handle.to_bits());
    models.unload_model(handle);
}

/// Point the meshes of a staged model at their renderer texture slots
/// (`slots[i]` for the 1-based staged index `i + 1`), as `commitModel` does.
fn remap_textures(model: &mut crate::models::ModelData, slots: &[u32]) {
    model.map_texture_indices(|index| {
        if let Some(i) = *index {
            let s = i as usize;
            *index = (s > 0 && s <= slots.len() && slots[s - 1] != 0).then(|| slots[s - 1]);
        }
    });
}

impl WorldStream {
    /// Start a world: the old one, if any, is dropped first.
    pub fn open_world(
        &mut self,
        renderer: &mut Renderer,
        scene: &mut SceneGraph,
        models: &mut ModelManager,
        config: Config,
    ) {
        self.close_world(renderer, scene, models);
        // The stream's budget while it is open, through the game's setter (one path, which a
        // cover of the scene takes: `renderer/ray_scene_budget.rs`).
        renderer
            .set_blas_build_triangle_budget(renderer.blas_budget_game, Some(config.blas_triangles));
        self.config = config;
        self.open = true;
    }

    pub fn close_world(
        &mut self,
        renderer: &mut Renderer,
        scene: &mut SceneGraph,
        models: &mut ModelManager,
    ) {
        for tile in 0..self.tiles.len() {
            for level in 0..2 {
                self.unload_level(renderer, scene, models, tile, level);
            }
        }
        self.tiles.clear();
        // the workers end when their channel closes; a job still running
        // writes into the table, which it shares
        self.loader = None;
        self.textures.lock().unwrap().clear(renderer);
        self.textures = Arc::new(Mutex::new(TexTable::default()));
        self.collision.clear();
        self.entities.clear();
        self.class_lod.clear();
        self.stats = Stats::default();
        self.reading = 0;
        self.read_ms_sum = 0.0;
        self.read_jobs = 0;
        self.has_focus = false;
        self.velocity = [0.0; 3];
        if self.open {
            // The game's budget again (`renderer/ray_scene_budget.rs`), 0 unless it set one,
            // through its setter so that every way it goes in force is one path.
            renderer.set_blas_build_triangle_budget(renderer.blas_budget_game, None);
        }
        self.open = false;
    }

    /// A tile's box; returns its number (1-based), 0 when no world is open.
    pub fn add_tile(&mut self, min: [f32; 3], max: [f32; 3]) -> u32 {
        if !self.open {
            return 0;
        }
        self.tiles.push(Tile {
            min,
            max,
            levels: [Level::new(), Level::new()],
            collision: None,
            shown: -1,
            fade_from: -1,
            fade: 0.0,
        });
        self.tiles.len() as u32
    }

    pub fn add_part(&mut self, tile: u32, level: usize, class: u32, path: PathBuf) -> bool {
        let Some(tile) = (tile as usize)
            .checked_sub(1)
            .and_then(|t| self.tiles.get_mut(t))
        else {
            return false;
        };
        if level > LEVEL_FAR || !matches!(tile.levels[level].state, State::Absent) {
            return false;
        }
        tile.levels[level].parts.push((path, class));
        true
    }

    /// A file of instances (`material_instancing::file::read_instances`) of a tile's level,
    /// which the game draws with `draw_instances(class, ...)`: ground cover,
    /// stones, anything scattered by the thousand. They are thinned with
    /// distance as `set_class_lod` says for the class (set it first). A far
    /// level given the same file as the near one holds only what that
    /// thinning leaves far off, so the change of level shows nothing.
    pub fn add_instances(&mut self, tile: u32, level: usize, class: u32, path: PathBuf) -> bool {
        let Some(tile) = (tile as usize)
            .checked_sub(1)
            .and_then(|t| self.tiles.get_mut(t))
        else {
            return false;
        };
        if level > LEVEL_FAR || class == 0 || !matches!(tile.levels[level].state, State::Absent) {
            return false;
        }
        tile.levels[level].instance_parts.push((path, class));
        true
    }

    /// The distance thinning of instance class `class`, as
    /// `createInstanceBufferLod` takes it: start, end, least fraction, band,
    /// least density. For instance files registered afterwards.
    pub fn set_class_lod(&mut self, class: u32, lod: [f32; 5]) {
        match InstanceLod::new(lod[0], lod[1], lod[2], lod[3], lod[4]) {
            Some(lod) => self.class_lod.insert(class, lod),
            None => self.class_lod.remove(&class),
        };
    }

    pub fn set_tile_collision(&mut self, tile: u32, path: PathBuf) -> bool {
        match (tile as usize)
            .checked_sub(1)
            .and_then(|t| self.tiles.get_mut(t))
        {
            Some(tile) => {
                tile.collision = Some(path);
                true
            }
            None => false,
        }
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// The level tile `tile` (1-based) shows: -1 none, 0 near, 1 far.
    pub fn tile_shown(&self, tile: u32) -> i32 {
        (tile as usize)
            .checked_sub(1)
            .and_then(|t| self.tiles.get(t))
            .map_or(-1, |t| t.shown as i32)
    }

    fn release_textures(&mut self, tile: usize, level: usize) {
        let keys = std::mem::take(&mut self.tiles[tile].levels[level].textures);
        if !keys.is_empty() {
            let mut table = self.textures.lock().unwrap();
            for key in &keys {
                table.release(key, self.tick);
            }
        }
    }

    /// Drop everything a level holds, in whatever state it is.
    fn unload_level(
        &mut self,
        renderer: &mut Renderer,
        scene: &mut SceneGraph,
        models: &mut ModelManager,
        tile: usize,
        level: usize,
    ) {
        let was_ready = self.tiles[tile].levels[level].ready();
        if matches!(self.tiles[tile].levels[level].state, State::Absent) {
            return;
        }
        if self.tiles[tile].fade_from >= 0
            && (self.tiles[tile].fade_from == level as i8 || self.tiles[tile].shown == level as i8)
        {
            // one of a cross-fading pair goes: the other stands alone
            let other = if self.tiles[tile].fade_from == level as i8 {
                self.tiles[tile].shown
            } else {
                self.tiles[tile].fade_from
            };
            self.end_fade(scene, tile, other);
        }
        {
            let entry = &mut self.tiles[tile].levels[level];
            // a read in flight comes back to a newer generation and is discarded
            entry.generation = entry.generation.wrapping_add(1);
            entry.state = State::Absent;
            for node in entry.nodes.drain(..) {
                scene.destroy_node(node);
            }
            for (_, handle, _) in entry.models.drain(..) {
                free_model(renderer, models, handle);
            }
            for (_, buffer, _) in entry.instances.drain(..) {
                renderer.destroy_instance_buffer(buffer);
            }
            entry.triangles = 0;
            entry.mesh_bytes = 0;
            for key in entry.density_keys.drain(..) {
                renderer.forget_uv_density(key);
            }
        }
        self.release_textures(tile, level);
        if level == LEVEL_NEAR {
            self.collision.remove(tile as u32);
        }
        if self.tiles[tile].shown == level as i8 {
            self.tiles[tile].shown = -1;
        }
        if was_ready {
            self.stats.levels_dropped += 1;
            self.heap_return_in = self.config.heap_return_seconds;
        }
    }

    fn take_results(&mut self) {
        let mut arrived: Vec<Done> = Vec::new();
        if let Some(loader) = &self.loader {
            while let Ok(done) = loader.done.try_recv() {
                arrived.push(done);
            }
        }
        for done in arrived {
            self.reading = self.reading.saturating_sub(1);
            self.stats.bytes_read += done.bytes_read;
            self.read_ms_sum += f64::from(done.millis);
            self.read_jobs += 1;
            self.stats.read_ms_max = self.stats.read_ms_max.max(done.millis);
            let keys: Vec<TexKey> = done
                .parts
                .iter()
                .flat_map(|part| part.textures.iter().flatten().cloned())
                .collect();
            let (tile, level) = (done.tile as usize, done.level as usize);
            let current = self.tiles.get(tile).is_some_and(|t| {
                t.levels[level].generation == done.generation
                    && matches!(t.levels[level].state, State::Reading)
            });
            if !current || done.failed {
                // nobody wants it any more (or it is broken): let its holds go
                let mut table = self.textures.lock().unwrap();
                for key in &keys {
                    table.release(key, self.tick);
                }
                if current {
                    // broken: do not ask again every frame
                    let entry = &mut self.tiles[tile].levels[level];
                    entry.state = State::Absent;
                    entry.parts.clear();
                }
                continue;
            }
            let entry = &mut self.tiles[tile].levels[level];
            entry.textures = keys;
            let slots = done.parts.iter().map(|_| Vec::new()).collect();
            entry.state = State::Committing(Box::new(Commit {
                parts: done.parts.into(),
                instances: done.instances,
                collision: done.collision,
                phase: Phase::Textures,
                part: 0,
                texture: 0,
                slots,
                mesh: 0,
                warmed: 0,
            }));
        }
    }

    /// One slice of a level's commit.
    fn commit_step(
        &mut self,
        renderer: &mut Renderer,
        scene: &mut SceneGraph,
        models: &mut ModelManager,
        tile: usize,
        level: usize,
        warm_left: &mut usize,
    ) -> Step {
        let far = level == LEVEL_FAR;
        let entry = &mut self.tiles[tile].levels[level];
        let State::Committing(commit) = &mut entry.state else {
            return Step::Done;
        };
        let commit: &mut Commit = commit;
        match commit.phase {
            Phase::Textures => {
                let parts: Vec<&mut StagedPart> = commit.parts.iter_mut().collect();
                if commit.part >= parts.len() {
                    for (part, slots) in parts.into_iter().zip(&commit.slots) {
                        remap_textures(&mut part.model, slots);
                    }
                    commit.phase = Phase::Build;
                    return Step::More;
                }
                let keys = &parts[commit.part].textures;
                if commit.texture >= keys.len() {
                    commit.part += 1;
                    commit.texture = 0;
                    return Step::More;
                }
                let slot = match &keys[commit.texture] {
                    None => 0,
                    Some(key) => {
                        let (found, bytes) = self.textures.lock().unwrap().resolve(key, renderer);
                        self.stats.texture_bytes_uploaded += bytes as u64;
                        match found {
                            Resolve::Slot(slot) => slot,
                            Resolve::Wait => return Step::Wait,
                        }
                    }
                };
                commit.slots[commit.part].push(slot);
                commit.texture += 1;
                Step::More
            }
            Phase::Build => {
                let Some(part) = commit.parts.front() else {
                    // the instance buffers, one a step
                    if let Some((class, packed)) = commit.instances.pop() {
                        let (count, bytes) = (packed.count, packed.bytes());
                        if count > 0 {
                            let buffer = renderer.create_instance_buffer_packed(packed);
                            entry.instances.push((class, buffer, count));
                            entry.mesh_bytes += bytes as u64;
                            *warm_left = warm_left.saturating_sub(bytes);
                        }
                        return Step::More;
                    }
                    commit.phase = Phase::Warm;
                    return Step::More;
                };
                if part.class != 0 {
                    let part = commit.parts.pop_front().unwrap();
                    let mesh_count = part.model.meshes.len();
                    entry.mesh_bytes += part
                        .model
                        .meshes
                        .iter()
                        .map(|mesh| (mesh.vertices.len() * 40 + mesh.indices.len() * 4) as u64)
                        .sum::<u64>();
                    entry.triangles += part
                        .model
                        .meshes
                        .iter()
                        .map(|mesh| mesh.indices.len() as u64 / 3)
                        .sum::<u64>();
                    let handle = models.models.alloc(part.model);
                    if let Some(model) = models.models.get(handle) {
                        renderer.cache_model_data(handle.to_bits(), model);
                    }
                    entry.models.push((part.class, handle, mesh_count));
                    return Step::More;
                }
                if commit.mesh >= part.model.meshes.len() {
                    commit.parts.pop_front();
                    commit.mesh = 0;
                    return Step::More;
                }
                let index = commit.mesh;
                let mesh = Arc::clone(&part.model.meshes[index]);
                if let Some(&key) = part.geometry_keys.get(index) {
                    scene.note_geometry_key(&mesh, key);
                }
                if let Some(&density) = part.densities.get(index) {
                    let key = Arc::as_ptr(&mesh) as usize;
                    renderer.note_uv_density(key, density);
                    entry.density_keys.push(key);
                }
                entry.triangles += mesh.indices.len() as u64 / 3;
                entry.mesh_bytes += (mesh.vertices.len() * 40 + mesh.indices.len() * 4) as u64;
                let node = scene.create_node_hidden();
                // A stand-in casts the sun's shadow like the level it stands
                // for (the cascades cull what they do not reach): a far wall's
                // shadow neither goes missing nor appears with the switch.
                let far_casts = self.config.far_shadows;
                let casts = part.model.mesh_cast_shadow(index) && (!far || far_casts);
                scene.attach_model_mesh(node, mesh, part.model.mesh_transform(index), casts);
                if far {
                    if !far_casts {
                        scene.set_cast_shadow(node, false);
                    }
                    // ... but is beyond every lamp
                    scene.set_local_cast_shadow(node, false);
                    // ... and beyond what traced light reaches
                    scene.set_no_ray_scene(node, true);
                }
                if self.config.batch {
                    scene.set_static_batch(node, true);
                }
                entry.nodes.push(node);
                commit.mesh += 1;
                Step::More
            }
            Phase::Warm => {
                let budget = self.config.warm_bytes;
                while commit.warmed < entry.nodes.len() {
                    let node = entry.nodes[commit.warmed];
                    let bytes = scene.node_upload_bytes(node);
                    // at least one node a frame, however large
                    if bytes > *warm_left && *warm_left < budget {
                        break;
                    }
                    scene.set_warm(node, true);
                    *warm_left = warm_left.saturating_sub(bytes.max(1));
                    self.stats.warm_bytes_frame += bytes as u32;
                    commit.warmed += 1;
                    if *warm_left == 0 {
                        break;
                    }
                }
                if commit.warmed < entry.nodes.len()
                    || !entry.nodes.iter().all(|&node| scene.node_gpu_ready(node))
                {
                    return Step::Wait;
                }
                if let Some(collision) = commit.collision.take() {
                    self.collision.insert(tile as u32, collision);
                }
                entry.state = State::Ready;
                self.stats.levels_loaded += 1;
                Step::Done
            }
        }
    }

    /// End a tile's cross-fade with `keep` shown whole and the other level
    /// of the pair hidden (kept warm: it may be shown again without a hitch).
    fn end_fade(&mut self, scene: &mut SceneGraph, tile: usize, keep: i8) {
        let (from, to) = (self.tiles[tile].fade_from, self.tiles[tile].shown);
        for level in [from, to] {
            if level < 0 {
                continue;
            }
            for &node in &self.tiles[tile].levels[level as usize].nodes {
                scene.set_dissolve(node, 0.0);
                if level == keep {
                    scene.set_warm(node, false);
                    scene.set_visible(node, true);
                } else {
                    scene.set_visible(node, false);
                    scene.set_warm(node, true);
                }
            }
        }
        self.tiles[tile].shown = keep;
        self.tiles[tile].fade_from = -1;
        self.tiles[tile].fade = 0.0;
    }

    /// Bring `level` in. Where the tile already shows another level and
    /// cross-fades are on, the two are drawn together for `fade_seconds`,
    /// dithered against each other (`SceneGraph::set_dissolve`); otherwise
    /// the switch is one frame.
    fn show(&mut self, scene: &mut SceneGraph, tile: usize, level: i8) {
        let was = self.tiles[tile].shown;
        if was == level {
            return;
        }
        if self.tiles[tile].fade_from >= 0 {
            if self.tiles[tile].fade_from == level {
                // back the way it came: the fade runs the other way from where it is
                let entry = &mut self.tiles[tile];
                entry.fade_from = was;
                entry.shown = level;
                entry.fade = 1.0 - entry.fade;
                self.stats.switches += 1;
                return;
            }
            self.end_fade(scene, tile, was);
        }
        // (a pair of levels fades when both have something to show: nodes,
        // or parts the game draws, which `draw_class` fades)
        let shows = |level: &Level| !level.nodes.is_empty() || !level.models.is_empty();
        let fade = self.config.fade_seconds > 0.0
            && was >= 0
            && level >= 0
            && shows(&self.tiles[tile].levels[was as usize])
            && shows(&self.tiles[tile].levels[level as usize]);
        if level >= 0 {
            for &node in &self.tiles[tile].levels[level as usize].nodes {
                if fade {
                    scene.set_dissolve(node, 1.0);
                }
                scene.set_warm(node, false);
                scene.set_visible(node, true);
            }
        }
        if was >= 0 && !fade {
            for &node in &self.tiles[tile].levels[was as usize].nodes {
                scene.set_visible(node, false);
                // kept warm: it may be shown again without a hitch
                scene.set_warm(node, true);
            }
        }
        self.tiles[tile].shown = level;
        if fade {
            self.tiles[tile].fade_from = was;
            self.tiles[tile].fade = 0.0;
        }
        self.stats.switches += 1;
    }

    /// Move the cross-fades on by `dt` seconds.
    fn advance_fades(&mut self, scene: &mut SceneGraph, dt: f32) {
        let seconds = self.config.fade_seconds.max(1e-3);
        let mut fading = 0;
        for tile in 0..self.tiles.len() {
            let from = self.tiles[tile].fade_from;
            if from < 0 {
                continue;
            }
            let to = self.tiles[tile].shown;
            let progress = self.tiles[tile].fade + dt.clamp(0.0, 0.1) / seconds;
            if progress >= 1.0 || to < 0 {
                self.end_fade(scene, tile, to);
                continue;
            }
            fading += 1;
            self.tiles[tile].fade = progress;
            // complementary: the pair covers every pixel once
            for &node in &self.tiles[tile].levels[to as usize].nodes {
                scene.set_dissolve(node, 1.0 - progress);
            }
            for &node in &self.tiles[tile].levels[from as usize].nodes {
                scene.set_dissolve(node, -progress);
            }
        }
        self.stats.fading = fading;
    }

    /// One frame of the streamer. Returns how many wanted levels are not
    /// ready yet (0: the world round the focus is all there).
    pub fn update(
        &mut self,
        renderer: &mut Renderer,
        scene: &mut SceneGraph,
        models: &mut ModelManager,
        focus: [f32; 3],
        dt: f32,
    ) -> u32 {
        if !self.open {
            return 0;
        }
        self.tick += 1;
        if self.heap_return_in > 0.0 {
            self.heap_return_in -= dt.max(0.0);
            if self.heap_return_in <= 0.0 {
                super::return_free_heap();
            }
        }
        // where the focus is going (a jump of more than 50 m is a cut, not travel)
        if self.has_focus && dt > 1e-4 {
            let step = [
                focus[0] - self.focus[0],
                focus[1] - self.focus[1],
                focus[2] - self.focus[2],
            ];
            let length = (step[0] * step[0] + step[2] * step[2]).sqrt();
            let target = if length > 50.0 {
                [0.0; 3]
            } else {
                [step[0] / dt, 0.0, step[2] / dt]
            };
            let blend = (dt * 2.0).min(1.0);
            for a in 0..3 {
                self.velocity[a] += (target[a] - self.velocity[a]) * blend;
            }
        }
        self.focus = focus;
        self.has_focus = true;
        let lead = [
            focus[0] + self.velocity[0] * self.config.lead_seconds,
            focus[1],
            focus[2] + self.velocity[2] * self.config.lead_seconds,
        ];

        if self.loader.is_none() && !self.tiles.is_empty() {
            self.loader = Loader::start(self.config.readers, self.textures.clone());
        }
        self.take_results();

        // who is wanted
        let config = self.config.clone();
        let mut order: Vec<(f32, usize, usize)> = Vec::new();
        for (index, tile) in self.tiles.iter_mut().enumerate() {
            let distance = distance_xz(focus, tile.min, tile.max);
            let lead_distance = distance_xz(lead, tile.min, tile.max);
            for level in 0..2 {
                let (load, drop) = if level == LEVEL_NEAR {
                    (config.near_load, config.near_drop)
                } else {
                    (config.far_load, config.far_drop)
                };
                // (the near level is decided first: the far one may lean on it)
                let near_alone = level == LEVEL_FAR
                    && !config.far_under_near
                    && tile.levels[LEVEL_NEAR].wanted
                    && tile.levels[LEVEL_NEAR].ready()
                    && tile.shown == LEVEL_NEAR as i8
                    && tile.fade_from < 0;
                let entry = &mut tile.levels[level];
                let was = entry.wanted;
                entry.wanted =
                    entry.has_parts() && wanted(entry.wanted, distance, lead_distance, load, drop);
                if near_alone && entry.wanted {
                    // under a near level shown alone and well inside its
                    // radius the stand-in is not needed: let go inside
                    // FAR_RELEASE of the radius, fetched back beyond FAR_RETURN
                    let share = if was {
                        super::FAR_RELEASE
                    } else {
                        super::FAR_RETURN
                    };
                    if distance.max(lead_distance) < config.near_load * share {
                        entry.wanted = false;
                    }
                }
                if entry.wanted && !entry.ready() {
                    // the stand-in of a tile that shows nothing comes first
                    let urgency = if level == LEVEL_FAR { 0.25 } else { 1.0 };
                    order.push((distance.min(lead_distance) * urgency, index, level));
                }
            }
        }
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

        // let go of what is being read or committed for nobody
        for tile in 0..self.tiles.len() {
            for level in 0..2 {
                let entry = &self.tiles[tile].levels[level];
                if !entry.wanted && matches!(entry.state, State::Reading | State::Committing(_)) {
                    self.unload_level(renderer, scene, models, tile, level);
                }
            }
        }

        // commit, nearest first, inside the frame's slice
        let started = crate::Instant::now();
        let budget = std::time::Duration::from_secs_f32(self.config.commit_ms.max(0.05) / 1000.0);
        let mut warm_left = self.config.warm_bytes;
        self.stats.warm_bytes_frame = 0;
        'commit: for &(_, tile, level) in &order {
            if !matches!(self.tiles[tile].levels[level].state, State::Committing(_)) {
                continue;
            }
            loop {
                match self.commit_step(renderer, scene, models, tile, level, &mut warm_left) {
                    Step::More => {}
                    Step::Wait | Step::Done => break,
                }
                if started.elapsed() >= budget {
                    break 'commit;
                }
            }
            if started.elapsed() >= budget {
                break;
            }
        }
        let spent = started.elapsed().as_secs_f32() * 1000.0;
        self.stats.commit_ms = spent;
        self.stats.commit_ms_max = self.stats.commit_ms_max.max(spent);

        // switch levels (one frame: the new one in, the old one out), then drop
        for tile in 0..self.tiles.len() {
            let (near, far) = (
                &self.tiles[tile].levels[LEVEL_NEAR],
                &self.tiles[tile].levels[LEVEL_FAR],
            );
            let show = level_to_show(near.ready(), near.wanted, far.ready());
            self.show(scene, tile, show);
            let fading = self.tiles[tile].fade_from;
            let (near, far) = (
                &self.tiles[tile].levels[LEVEL_NEAR],
                &self.tiles[tile].levels[LEVEL_FAR],
            );
            // (a level still fading out is dropped when its fade is over)
            let drop_near = near.ready()
                && !near.wanted
                && show != LEVEL_NEAR as i8
                && fading != LEVEL_NEAR as i8;
            let drop_far =
                far.ready() && !far.wanted && show != LEVEL_FAR as i8 && fading != LEVEL_FAR as i8;
            if drop_near {
                self.unload_level(renderer, scene, models, tile, LEVEL_NEAR);
            }
            if drop_far {
                self.unload_level(renderer, scene, models, tile, LEVEL_FAR);
            }
            // nothing wants this tile at all: a far level still shown goes too
            let tile_ref = &self.tiles[tile];
            if !tile_ref.levels[LEVEL_NEAR].wanted && !tile_ref.levels[LEVEL_FAR].wanted {
                for level in 0..2 {
                    if self.tiles[tile].levels[level].ready() {
                        self.unload_level(renderer, scene, models, tile, level);
                    }
                }
            }
        }

        self.advance_fades(scene, dt);

        // ask for what is missing, most urgent first
        for &(_, tile, level) in &order {
            if self.reading as usize >= self.config.in_flight.max(1) {
                break;
            }
            let streaming = renderer.texture_streaming_floor();
            let entry = &mut self.tiles[tile].levels[level];
            if !matches!(entry.state, State::Absent) {
                continue;
            }
            let Some(loader) = &self.loader else {
                break;
            };
            let instances = entry
                .instance_parts
                .iter()
                .map(|(path, class)| {
                    let lod = self.class_lod.get(class).copied();
                    (path.clone(), *class, lod, level == LEVEL_FAR)
                })
                .collect();
            let job = Job {
                tile: tile as u32,
                level: level as u8,
                generation: entry.generation,
                instances,
                parts: entry.parts.clone(),
                collision: (level == LEVEL_NEAR)
                    .then(|| self.tiles[tile].collision.clone())
                    .flatten(),
                streaming,
                texture_cap: crate::models::max_model_texture_size(),
            };
            if loader.submit(job) {
                self.tiles[tile].levels[level].state = State::Reading;
                self.reading += 1;
            }
        }

        if self.tick % 60 == 0 {
            let linger = self.config.texture_linger;
            self.textures
                .lock()
                .unwrap()
                .sweep(self.tick, linger, renderer);
        }

        // the off-screen life
        let collision = &self.collision;
        self.entities.tick(f64::from(dt.max(0.0)), focus, |x, z| {
            collision.ground_coarse(x, z)
        });

        // the numbers
        let stats = &mut self.stats;
        stats.tiles = self.tiles.len() as u32;
        (
            stats.near_shown,
            stats.far_shown,
            stats.committing,
            stats.holes,
        ) = (0, 0, 0, 0);
        (stats.nodes, stats.triangles_shown) = (0, 0);
        stats.mesh_bytes = 0;
        stats.instances = 0;
        let mut pending = 0u32;
        for tile in &self.tiles {
            match tile.shown {
                0 => stats.near_shown += 1,
                1 => stats.far_shown += 1,
                _ => {
                    if tile.levels.iter().any(|level| level.wanted) {
                        stats.holes += 1;
                    }
                }
            }
            if tile.shown >= 0 {
                stats.triangles_shown += tile.levels[tile.shown as usize].triangles;
            }
            for level in &tile.levels {
                stats.mesh_bytes += level.mesh_bytes;
                stats.instances += level.instances.iter().map(|i| u64::from(i.2)).sum::<u64>();
                stats.nodes += level.nodes.len() as u32;
                if matches!(level.state, State::Committing(_)) {
                    stats.committing += 1;
                }
                if level.wanted && !level.ready() {
                    pending += 1;
                }
            }
        }
        stats.reading = self.reading;
        stats.read_ms_mean = if self.read_jobs > 0 {
            (self.read_ms_sum / f64::from(self.read_jobs)) as f32
        } else {
            0.0
        };
        stats.textures_resident = self.textures.lock().unwrap().resident() as u32;
        (stats.texture_bytes, stats.texture_bytes_whole) = renderer.texture_streaming_bytes();
        stats.collision_tiles = self.collision.resident_tiles() as u32;
        pending
    }

    /// Draw, with the game's `material`, the parts of class `class` of every
    /// tile's shown level that the camera can see. Returns the draws made.
    ///
    /// With a `fade_material` (not 0), a tile that is cross-fading between
    /// its levels draws the part of both, each with its share of the dissolve
    /// (`draw_dissolved` in material_abi.wgsl, which `fade_material` discards
    /// by): the game-drawn ground changes level as the tile's nodes do.
    pub fn draw_class(
        &self,
        renderer: &mut Renderer,
        models: &ModelManager,
        class: u32,
        material: u32,
        fade_material: u32,
    ) -> u32 {
        if !self.open || class == 0 {
            return 0;
        }
        let planes = crate::scene::extract_frustum_planes(&renderer.vp_matrix());
        let has = |level: &Level| level.models.iter().any(|part| part.0 == class);
        let mut draws = 0;
        for tile in &self.tiles {
            if tile.shown < 0 {
                continue;
            }
            let level = &tile.levels[tile.shown as usize];
            if level.models.is_empty()
                || crate::scene::aabb_outside_frustum(&planes, tile.min, tile.max)
            {
                continue;
            }
            // the outgoing level of a cross-fade, where both have this class
            let from = (fade_material != 0 && tile.fade_from >= 0)
                .then(|| &tile.levels[tile.fade_from as usize])
                .filter(|from| has(from) && has(level));
            // the same steps as the nodes' (`SceneGraph::set_dissolve`)
            let step = (tile.fade.clamp(0.0, 1.0) * 32.0).round() / 32.0;
            let passes: [Option<(&Level, u32, f32)>; 2] = match from {
                Some(from) => [
                    Some((level, fade_material, 1.0 - step)),
                    Some((from, fade_material, -step)),
                ],
                None => [Some((level, material, 0.0)), None],
            };
            for (level, material, dissolve) in passes.into_iter().flatten() {
                for &(part_class, handle, mesh_count) in &level.models {
                    if part_class != class {
                        continue;
                    }
                    if let Some(model) = models.get(handle) {
                        renderer.cache_model_data(handle.to_bits(), model);
                    }
                    let scoped = renderer.begin_material_figure(handle.to_bits());
                    for mesh in 0..mesh_count {
                        if dissolve == 0.0 {
                            renderer.submit_material_draw(
                                material,
                                handle.to_bits(),
                                mesh,
                                [0.0; 3],
                                1.0,
                                [1.0; 4],
                            );
                        } else {
                            renderer.submit_material_draw_dissolve(
                                material,
                                handle.to_bits(),
                                mesh,
                                dissolve,
                            );
                        }
                        draws += 1;
                    }
                    if scoped {
                        renderer.end_material_figure(handle.to_bits());
                    }
                }
            }
        }
        draws
    }

    /// Draw, with the game's instanced `material` and the mesh `mesh_index`
    /// of the cached model `mesh_handle`, the instances of class `class` of
    /// every tile's shown level that the camera can see and the class's
    /// thinning has not emptied. `keep` is the share of them drawn (a quality
    /// tier's thinning; 1 for all). Returns the draws made.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_instances(
        &self,
        renderer: &mut Renderer,
        class: u32,
        material: u32,
        mesh_handle: u64,
        mesh_index: usize,
        keep: f32,
    ) -> u32 {
        if !self.open || class == 0 {
            return 0;
        }
        let planes = crate::scene::extract_frustum_planes(&renderer.vp_matrix());
        let eye = renderer.camera_pos();
        let scoped = renderer.begin_material_tiles(mesh_handle, class, mesh_index);
        // beyond this the class's thinning leaves nothing of a near level
        let reach = self
            .class_lod
            .get(&class)
            .filter(|lod| lod.min_fraction <= 0.0 && lod.min_density <= 0.0)
            .map(|lod| lod.end);
        let mut draws = 0;
        for tile in &self.tiles {
            if tile.shown < 0 {
                continue;
            }
            let level = &tile.levels[tile.shown as usize];
            if level.instances.is_empty()
                || crate::scene::aabb_outside_frustum(&planes, tile.min, tile.max)
            {
                continue;
            }
            if reach.is_some_and(|reach| distance_xz(eye, tile.min, tile.max) > reach) {
                continue;
            }
            for &(part_class, buffer, count) in &level.instances {
                if part_class != class {
                    continue;
                }
                renderer.submit_material_draw_instanced_kept(
                    material,
                    mesh_handle,
                    mesh_index,
                    buffer,
                    count,
                    keep,
                );
                draws += 1;
            }
        }
        if scoped {
            renderer.end_material_tiles(mesh_handle);
        }
        draws
    }

    pub fn stat(&self, index: u32) -> f64 {
        let s = &self.stats;
        match index {
            0 => f64::from(s.tiles),
            1 => f64::from(s.near_shown),
            2 => f64::from(s.far_shown),
            3 => f64::from(s.reading),
            4 => f64::from(s.committing),
            5 => f64::from(s.commit_ms),
            6 => f64::from(s.commit_ms_max),
            7 => f64::from(s.levels_loaded),
            8 => f64::from(s.levels_dropped),
            9 => s.bytes_read as f64,
            10 => s.texture_bytes_uploaded as f64,
            11 => f64::from(s.textures_resident),
            12 => f64::from(s.nodes),
            13 => f64::from(s.read_ms_mean),
            14 => f64::from(s.read_ms_max),
            15 => f64::from(s.holes),
            16 => f64::from(s.collision_tiles),
            17 => f64::from(s.warm_bytes_frame),
            18 => f64::from(s.switches),
            19 => s.triangles_shown as f64,
            24 => f64::from(s.fading),
            25 => s.mesh_bytes as f64,
            26 => s.texture_bytes as f64,
            27 => s.texture_bytes_whole as f64,
            28 => s.instances as f64,
            20 => self.entities.count() as f64,
            21 => self.entities.awake_count() as f64,
            22 => f64::from(self.entities.moved_last_tick),
            23 => self.entities.pending_events() as f64,
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod remap_tests {
    use super::remap_textures;
    use crate::models::{
        MaterialAlphaMode, MaterialLayeredPbr, MaterialTextureBinding, MaterialTransmission,
        MeshData, ModelData,
    };
    use std::sync::Arc;

    fn binding(staged: u32) -> Option<MaterialTextureBinding> {
        Some(MaterialTextureBinding {
            source_texture_index: 0,
            source_image_index: 0,
            runtime_texture_idx: Some(staged),
            transform: Default::default(),
        })
    }

    /// A staged model's every texture index becomes its renderer slot, the layered-material
    /// ones (clearcoat, specular, sheen, anisotropy, iridescence) as well as the plain maps:
    /// those kept their 1-based staged index and drew whatever texture held that slot.
    #[test]
    fn every_texture_index_is_mapped_to_its_slot() {
        let layered = MaterialLayeredPbr {
            clearcoat_texture: binding(8),
            clearcoat_roughness_texture: binding(9),
            clearcoat_normal_texture: binding(10),
            specular_texture: binding(11),
            specular_color_texture: binding(12),
            sheen_color_texture: binding(13),
            sheen_roughness_texture: binding(14),
            anisotropy_texture: binding(15),
            iridescence_texture: binding(16),
            iridescence_thickness_texture: binding(17),
            ..Default::default()
        };
        let transmission = MaterialTransmission {
            texture: binding(6),
            thickness_texture: binding(7),
            ..Default::default()
        };
        let mesh = MeshData {
            material_name: None,
            vertices: Default::default(),
            secondary_tex_coords: None,
            fabric: None,
            indices: Vec::new(),
            texture_idx: Some(1),
            normal_texture_idx: Some(2),
            metallic_roughness_texture_idx: Some(3),
            specular_glossiness_factor: None,
            emissive_texture_idx: Some(4),
            occlusion_texture_idx: Some(5),
            metallic_factor: 0.0,
            roughness_factor: 1.0,
            emissive_factor: [0.0; 3],
            alpha_mode: MaterialAlphaMode::Opaque,
            alpha_cutoff: 0.0,
            alpha_coverage_mips: false,
            double_sided: false,
            transmission,
            layered_pbr: layered,
            texture_params: Default::default(),
            morph: None,
        };
        let mut model = ModelData {
            meshes: vec![Arc::new(mesh)],
            mesh_transforms: vec![crate::renderer::IDENTITY_MAT4],
            mesh_cast_shadows: vec![true],
            mesh_sources: vec![None],
            mesh_joints: Vec::new(),
            skin_lod: Default::default(),
            source_geometry_sha256: None,
            bbox_min: [0.0; 3],
            bbox_max: [0.0; 3],
        };
        // Staged index i lands in slot 100 + i.
        let slots: Vec<u32> = (1..=17).map(|i| 100 + i).collect();
        remap_textures(&mut model, &slots);
        let mut seen = Vec::new();
        Arc::make_mut(&mut model.meshes[0]).for_each_texture_index(|i| seen.push(*i));
        let want: Vec<Option<u32>> = (1..=17).map(|i| Some(100 + i)).collect();
        assert_eq!(seen, want);
    }
}
