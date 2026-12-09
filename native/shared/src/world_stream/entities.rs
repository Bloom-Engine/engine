//! What lives in a streamed world when nobody is looking, and the save.
//!
//! An *entity* is anything that has to still exist when its tile is dropped
//! and comes back: a person, an animal, a thing someone put down. The engine
//! keeps for each an id that never changes, a kind (the game's number), a
//! place and facing, and a few numbers the game owns (`SLOTS` of them: hunger,
//! nerve, what it carries). The game keeps everything expensive (rigs,
//! animation, the full simulation) only for entities that are *awake*.
//!
//! * **Awake or dormant** is the engine's decision, by distance from the
//!   streamer's focus, with a wake radius and a larger sleep radius. Each
//!   change is an event the game polls (`EV_WOKE`, `EV_SLEPT`).
//! * **A dormant entity still lives, cheaply.** It may have a *course* (a
//!   place to go and a speed); the engine walks it there over the coarse
//!   ground, a few additions per entity per frame. And it has a *next
//!   thought* time. When that comes, or the course ends, the game gets
//!   `EV_THINK` once and answers with a new course or a new thought time:
//!   the rules stay the game's, at a rate it chooses.
//! * **The save** is the world's clock, every entity and a table of named
//!   numbers ("facts"), as text, written to a temporary file and renamed.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

/// Numbers per entity that belong to the game.
pub const SLOTS: usize = 12;

pub const EV_NONE: u32 = 0;
pub const EV_WOKE: u32 = 1;
pub const EV_SLEPT: u32 = 2;
pub const EV_THINK: u32 = 3;

#[derive(Clone, Debug, PartialEq)]
pub struct Entity {
    pub alive: bool,
    pub kind: u32,
    pub pos: [f32; 3],
    pub yaw: f32,
    pub awake: bool,
    pub slots: [f64; SLOTS],
    /// Where it is going while dormant: target x, z and metres a second.
    pub course: Option<[f32; 3]>,
    /// World time of its next thought; infinite when none is due.
    pub next_think: f64,
    /// A thought was asked for and the game has not answered yet.
    think_asked: bool,
    /// World time it last went dormant.
    pub slept_at: f64,
}

pub struct Entities {
    /// Index = id - 1. Ids are never reused within a world.
    list: Vec<Entity>,
    pub time: f64,
    pub wake_radius: f32,
    pub sleep_radius: f32,
    events: VecDeque<(u32, u32)>,
    pub last_event_entity: u32,
    facts: BTreeMap<String, f64>,
    /// Dormant entities moved on their course in the last tick.
    pub moved_last_tick: u32,
}

impl Default for Entities {
    fn default() -> Self {
        Self {
            list: Vec::new(),
            time: 0.0,
            wake_radius: 70.0,
            sleep_radius: 90.0,
            events: VecDeque::new(),
            last_event_entity: 0,
            facts: BTreeMap::new(),
            moved_last_tick: 0,
        }
    }
}

impl Entities {
    pub fn clear(&mut self) {
        let (wake, sleep) = (self.wake_radius, self.sleep_radius);
        *self = Self::default();
        self.wake_radius = wake;
        self.sleep_radius = sleep;
    }

    pub fn create(&mut self, kind: u32, pos: [f32; 3], yaw: f32) -> u32 {
        self.list.push(Entity {
            alive: true,
            kind,
            pos,
            yaw,
            awake: false,
            slots: [0.0; SLOTS],
            course: None,
            next_think: f64::INFINITY,
            think_asked: false,
            slept_at: self.time,
        });
        self.list.len() as u32
    }

    pub fn get(&self, id: u32) -> Option<&Entity> {
        self.list
            .get((id as usize).checked_sub(1)?)
            .filter(|entity| entity.alive)
    }

    pub fn get_mut(&mut self, id: u32) -> Option<&mut Entity> {
        self.list
            .get_mut((id as usize).checked_sub(1)?)
            .filter(|entity| entity.alive)
    }

    pub fn remove(&mut self, id: u32) {
        if let Some(entity) = self.get_mut(id) {
            entity.alive = false;
            entity.awake = false;
        }
    }

    pub fn count(&self) -> usize {
        self.list.iter().filter(|entity| entity.alive).count()
    }

    pub fn awake_count(&self) -> usize {
        self.list
            .iter()
            .filter(|entity| entity.alive && entity.awake)
            .count()
    }

    /// The next live entity after `after` (0 to start) of `kind` (any when
    /// negative) that is awake (`1`), dormant (`0`) or either (negative).
    /// 0 when there is none.
    pub fn next(&self, after: u32, kind: i64, awake: i32) -> u32 {
        for (index, entity) in self.list.iter().enumerate().skip(after as usize) {
            if entity.alive
                && (kind < 0 || entity.kind as i64 == kind)
                && (awake < 0 || entity.awake == (awake == 1))
            {
                return index as u32 + 1;
            }
        }
        0
    }

    /// Give a dormant entity somewhere to go and a time to think again
    /// (`think_in` seconds from now; negative for never). Answers `EV_THINK`.
    pub fn set_course(&mut self, id: u32, target: Option<[f32; 2]>, speed: f32, think_in: f64) {
        let time = self.time;
        if let Some(entity) = self.get_mut(id) {
            entity.course = target.filter(|_| speed > 0.0).map(|t| [t[0], t[1], speed]);
            entity.next_think = if think_in >= 0.0 {
                time + think_in
            } else {
                f64::INFINITY
            };
            entity.think_asked = false;
        }
    }

    /// One step of the world: the clock, who wakes and who sleeps, and the
    /// dormant ones along their courses over `ground`.
    pub fn tick(&mut self, dt: f64, focus: [f32; 3], ground: impl Fn(f32, f32) -> f32) {
        if !(dt >= 0.0) {
            return;
        }
        self.time += dt;
        let time = self.time;
        let (wake2, sleep2) = (
            self.wake_radius * self.wake_radius,
            self.sleep_radius * self.sleep_radius,
        );
        let mut moved = 0u32;
        for (index, entity) in self.list.iter_mut().enumerate() {
            if !entity.alive {
                continue;
            }
            let id = index as u32 + 1;
            let (dx, dz) = (entity.pos[0] - focus[0], entity.pos[2] - focus[2]);
            let d2 = dx * dx + dz * dz;
            if entity.awake {
                if d2 > sleep2 {
                    entity.awake = false;
                    entity.slept_at = time;
                    self.events.push_back((EV_SLEPT, id));
                }
                continue;
            }
            if d2 < wake2 {
                entity.awake = true;
                entity.think_asked = false;
                self.events.push_back((EV_WOKE, id));
                continue;
            }
            let mut arrived = false;
            if let Some([tx, tz, speed]) = entity.course {
                let (cx, cz) = (tx - entity.pos[0], tz - entity.pos[2]);
                let left = (cx * cx + cz * cz).sqrt();
                let step = speed * dt as f32;
                if left <= step || left < 1e-3 {
                    entity.pos[0] = tx;
                    entity.pos[2] = tz;
                    entity.course = None;
                    arrived = true;
                } else {
                    entity.pos[0] += cx / left * step;
                    entity.pos[2] += cz / left * step;
                    entity.yaw = cx.atan2(cz);
                }
                entity.pos[1] = ground(entity.pos[0], entity.pos[2]);
                moved += 1;
            }
            if (arrived || time >= entity.next_think) && !entity.think_asked {
                entity.think_asked = true;
                entity.next_think = f64::INFINITY;
                self.events.push_back((EV_THINK, id));
            }
        }
        self.moved_last_tick = moved;
    }

    /// The next event (`EV_*`), its entity left in `last_event_entity`.
    pub fn poll(&mut self) -> u32 {
        match self.events.pop_front() {
            Some((kind, id)) => {
                self.last_event_entity = id;
                kind
            }
            None => EV_NONE,
        }
    }

    pub fn pending_events(&self) -> usize {
        self.events.len()
    }

    pub fn set_fact(&mut self, key: &str, value: f64) {
        self.facts.insert(key.to_string(), value);
    }

    pub fn fact(&self, key: &str) -> Option<f64> {
        self.facts.get(key).copied()
    }

    /// The save as text. Floats are written so that they read back exactly.
    pub fn to_save(&self) -> String {
        let mut out = String::from("BLOOMWORLD 1\n");
        out.push_str(&format!("time {:?}\n", self.time));
        out.push_str(&format!("ids {}\n", self.list.len()));
        for (key, value) in &self.facts {
            // a key is one word: spaces would split the line
            out.push_str(&format!(
                "fact {} {:?}\n",
                key.replace([' ', '\n'], "_"),
                value
            ));
        }
        for (index, entity) in self.list.iter().enumerate() {
            if !entity.alive {
                continue;
            }
            out.push_str(&format!(
                "e {} {} {:?} {:?} {:?} {:?} {:?} {:?}",
                index + 1,
                entity.kind,
                entity.pos[0],
                entity.pos[1],
                entity.pos[2],
                entity.yaw,
                entity.next_think,
                entity.slept_at,
            ));
            match entity.course {
                Some([tx, tz, speed]) => out.push_str(&format!(" c {tx:?} {tz:?} {speed:?}")),
                None => out.push_str(" -"),
            }
            for slot in &entity.slots {
                out.push_str(&format!(" {slot:?}"));
            }
            out.push('\n');
        }
        out.push_str("end\n");
        out
    }

    /// Replace the store with a save. Everyone comes back dormant: the next
    /// tick wakes whoever is near. `None` (and nothing changed) for text that
    /// is not a whole save.
    pub fn from_save(&mut self, text: &str) -> Option<usize> {
        let mut lines = text.lines();
        if lines.next()? != "BLOOMWORLD 1" {
            return None;
        }
        let mut time = 0.0f64;
        let mut ids = 0usize;
        let mut facts = BTreeMap::new();
        let mut entities: Vec<(usize, Entity)> = Vec::new();
        let mut ended = false;
        for line in lines {
            let mut words = line.split(' ');
            match words.next()? {
                "time" => time = words.next()?.parse().ok()?,
                "ids" => ids = words.next()?.parse().ok()?,
                "fact" => {
                    let key = words.next()?.to_string();
                    facts.insert(key, words.next()?.parse().ok()?);
                }
                "e" => {
                    let id: usize = words.next()?.parse().ok()?;
                    let kind: u32 = words.next()?.parse().ok()?;
                    let mut f32_next = || -> Option<f32> { words.next()?.parse().ok() };
                    let pos = [f32_next()?, f32_next()?, f32_next()?];
                    let yaw = f32_next()?;
                    let next_think: f64 = words.next()?.parse().ok()?;
                    let slept_at: f64 = words.next()?.parse().ok()?;
                    let course = match words.next()? {
                        "c" => {
                            let mut f32_next = || -> Option<f32> { words.next()?.parse().ok() };
                            Some([f32_next()?, f32_next()?, f32_next()?])
                        }
                        _ => None,
                    };
                    let mut slots = [0.0f64; SLOTS];
                    for slot in &mut slots {
                        // a save from an engine with fewer slots reads with the rest at 0
                        if let Some(word) = words.next() {
                            *slot = word.parse().ok()?;
                        }
                    }
                    if id == 0 {
                        return None;
                    }
                    entities.push((
                        id,
                        Entity {
                            alive: true,
                            kind,
                            pos,
                            yaw,
                            awake: false,
                            slots,
                            course,
                            next_think,
                            think_asked: false,
                            slept_at,
                        },
                    ));
                }
                "end" => {
                    ended = true;
                    break;
                }
                _ => {} // a line a later version added
            }
        }
        if !ended {
            return None; // cut short: not a whole save
        }
        let size = entities
            .iter()
            .map(|(id, _)| *id)
            .max()
            .unwrap_or(0)
            .max(ids);
        let dead = Entity {
            alive: false,
            kind: 0,
            pos: [0.0; 3],
            yaw: 0.0,
            awake: false,
            slots: [0.0; SLOTS],
            course: None,
            next_think: f64::INFINITY,
            think_asked: false,
            slept_at: 0.0,
        };
        let mut list = vec![dead; size];
        let count = entities.len();
        for (id, entity) in entities {
            list[id - 1] = entity;
        }
        self.list = list;
        self.time = time;
        self.facts = facts;
        self.events.clear();
        self.last_event_entity = 0;
        Some(count)
    }

    /// Write the save: to a temporary file beside `path`, then renamed over
    /// it, so a crash or a full disk never leaves half a save.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut temporary = path.as_os_str().to_owned();
        temporary.push(".tmp");
        let temporary = std::path::PathBuf::from(temporary);
        std::fs::write(&temporary, self.to_save())?;
        std::fs::rename(&temporary, path)
    }

    pub fn load(&mut self, path: &Path) -> Option<usize> {
        self.from_save(&std::fs::read_to_string(path).ok()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(_: f32, _: f32) -> f32 {
        3.0
    }

    #[test]
    fn entities_wake_near_the_focus_and_sleep_beyond_the_larger_radius() {
        let mut world = Entities::default();
        let sheep = world.create(1, [50.0, 0.0, 0.0], 0.0);
        let wolf = world.create(2, [500.0, 0.0, 0.0], 0.0);
        world.tick(0.1, [0.0, 0.0, 0.0], flat);
        assert_eq!(world.poll(), EV_WOKE);
        assert_eq!(world.last_event_entity, sheep);
        assert_eq!(world.poll(), EV_NONE);
        assert!(world.get(sheep).unwrap().awake && !world.get(wolf).unwrap().awake);
        // between the radii nothing changes (no flicker on the boundary)
        world.tick(0.1, [-30.0, 0.0, 0.0], flat);
        assert_eq!(world.poll(), EV_NONE);
        world.tick(0.1, [-45.0, 0.0, 0.0], flat);
        assert_eq!(world.poll(), EV_SLEPT);
        assert_eq!(world.next(0, 1, 0), sheep);
        assert_eq!(world.next(0, -1, 1), 0);
        assert_eq!(world.next(sheep, -1, -1), wolf);
    }

    #[test]
    fn a_dormant_entity_walks_its_course_and_asks_once_for_a_thought() {
        let mut world = Entities::default();
        let wolf = world.create(2, [500.0, 0.0, 0.0], 0.0);
        world.set_course(wolf, Some([500.0, 30.0]), 3.0, 100.0);
        for _ in 0..50 {
            world.tick(0.1, [0.0, 0.0, 0.0], flat);
        }
        let at = world.get(wolf).unwrap().pos;
        assert!((at[2] - 15.0).abs() < 1e-3 && (at[1] - 3.0).abs() < 1e-6);
        assert_eq!(world.poll(), EV_NONE);
        for _ in 0..60 {
            world.tick(0.1, [0.0, 0.0, 0.0], flat);
        }
        // arrived: exactly one thought is asked for, however long it waits
        assert_eq!(world.get(wolf).unwrap().pos[2], 30.0);
        assert_eq!(world.poll(), EV_THINK);
        assert_eq!(world.last_event_entity, wolf);
        assert_eq!(world.poll(), EV_NONE);
        // the answer: think again in 2 s, standing still
        world.set_course(wolf, None, 0.0, 2.0);
        for _ in 0..19 {
            world.tick(0.1, [0.0, 0.0, 0.0], flat);
        }
        assert_eq!(world.poll(), EV_NONE);
        world.tick(0.2, [0.0, 0.0, 0.0], flat);
        assert_eq!(world.poll(), EV_THINK);
    }

    #[test]
    fn the_save_reads_back_exactly_and_everyone_returns_dormant() {
        let mut world = Entities::default();
        let a = world.create(1, [1.25, -3.5, 1e-7], 0.333);
        let b = world.create(7, [100.0, 2.0, -40.0], -1.0);
        let c = world.create(9, [0.0; 3], 0.0);
        world.remove(b);
        world.get_mut(a).unwrap().slots[3] = 0.1 + 0.2;
        world.get_mut(a).unwrap().awake = true;
        world.set_course(c, Some([9.0, 8.0]), 1.5, 4.0);
        world.set_fact("fire.fuel", 12.5);
        world.tick(1.0 / 3.0, [1e6, 0.0, 0.0], flat);
        let text = world.to_save();

        let mut back = Entities::default();
        assert_eq!(back.from_save(&text), Some(2));
        assert_eq!(back.time, world.time);
        assert_eq!(back.fact("fire.fuel"), Some(12.5));
        assert!(back.get(b).is_none());
        let (was, is) = (world.get(a).unwrap(), back.get(a).unwrap());
        assert_eq!(is.pos, was.pos);
        assert_eq!(is.yaw, was.yaw);
        assert_eq!(is.slots, was.slots);
        assert!(!is.awake);
        assert_eq!(back.get(c).unwrap().course, world.get(c).unwrap().course);
        assert_eq!(
            back.get(c).unwrap().next_think,
            world.get(c).unwrap().next_think
        );
        // ids go on from where they were: a new entity never takes an old id
        assert_eq!(back.create(1, [0.0; 3], 0.0), 4);
        // half a save is no save
        let cut = &text[..text.len() - 5];
        let mut untouched = Entities::default();
        untouched.create(1, [0.0; 3], 0.0);
        assert_eq!(untouched.from_save(cut), None);
        assert_eq!(untouched.count(), 1);
    }

    #[test]
    fn saving_writes_through_a_temporary_file() {
        let dir = std::env::temp_dir().join(format!("bloom-ws-save-{}", std::process::id()));
        let path = dir.join("world.sav");
        let mut world = Entities::default();
        world.create(3, [1.0, 2.0, 3.0], 0.5);
        world.save(&path).unwrap();
        assert!(!dir.join("world.sav.tmp").exists());
        let mut back = Entities::default();
        assert_eq!(back.load(&path), Some(1));
        assert_eq!(back.get(1).unwrap().pos, [1.0, 2.0, 3.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
